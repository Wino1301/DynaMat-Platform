"""
SPARQL-binding lint extractor.

AST-walks every Python file under ``src/dynamat/`` looking for SPARQL
query strings built with f-strings (``query = f'SELECT ... {x} ...'``
or the triple-quoted equivalent), classifies each ``{x}``
interpolation as SAFE or SUSPECT, checks that the matching
``execute_query`` / ``execute_ask_query`` call carries a ``bindings=``
kwarg whenever the function uses ``binding_helpers``, and emits
``tools/kg/out/sparql_bindings.json``.

Companion to the ``project_sparql_fstring_hardening`` migration —
gates future SPARQL strings against re-introducing direct
user-value interpolation.

Classification rules
--------------------
An interpolation ``{X}`` (where X is an arbitrary Python expression
inside an f-string) is SAFE if any of:

1. ``X`` is a Name whose most recent assignment in the enclosing
   function is ``X = bind_uri(...)`` or ``X = bind_literal(...)``
   (the binding-helper output is a reference like ``"?_bN"``).
2. ``X`` is a Name whose assignment is a string-join
   (``X = ' . '.join(clauses)``) — structural assembly of clauses
   that were themselves produced by binding helpers.
3. ``X`` is a Name in a small allow-list of well-known structural
   variables (``filter_clause``, ``filter_clauses``,
   ``optional_clauses``, ``prop_vars``, ``sep``, ``batch_clause``).
4. ``X`` is an attribute access starting with ``self.`` (instance
   attribute — platform-controlled, not direct user input).
5. ``X`` matches an entry in :data:`STRUCTURAL_NAMES_ALLOWLIST`
   (file-global constants such as ``DYN_NS``, ``dyn_namespace``).

Otherwise the interpolation is SUSPECT and emitted as a violation.

In addition, every function containing both a SPARQL query and at
least one ``bind_*`` call must pass ``bindings=`` to its
``execute_query`` / ``execute_ask_query`` invocation; missing kwargs
are reported under ``violations`` as ``missing_bindings_kwarg``.

Usage
-----
.. code-block:: bash

    python tools/kg/extractors/sparql_binding.py            # run + JSON
    python tools/kg/graph/build.py sparql_binding           # via build
    python tools/kg/graph/build.py all                      # all layers
"""

from __future__ import annotations

import ast
import json
import logging
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src" / "dynamat"

# AST-call-name set that produces a SAFE binding reference.  These are
# the public helpers exported from dynamat.ontology.query.binding_helpers.
BIND_HELPER_FUNCS = {"bind_uri", "bind_literal"}

# AST-call-name set for *clause* builders that mutate (clauses, bindings)
# in place without returning a reference.  Their presence in a function
# is evidence that the function is using binding_helpers; combined with
# the bind_* set used to determine whether a function "uses helpers".
CLAUSE_HELPER_FUNCS = {
    "filter_uri",
    "filter_literal",
    "filter_literal_path",
    "filter_date",
    "filter_contains",
}

ALL_HELPER_FUNCS = BIND_HELPER_FUNCS | CLAUSE_HELPER_FUNCS | {"finalize"}

# Names whose interpolation into a SPARQL string is structural and
# treated as SAFE without further analysis.  These are common across
# migrated files.
#
# Entries here should be limited to truly structural variables — clause
# lists, namespace constants, normalised URIs that were just resolved
# via NamespaceManager.  Do NOT add caller-arg names (e.g. ``class_uri``,
# ``prop_uri``) — those belong in ``bind_uri(...)`` calls; the lint
# should fail when they appear bare in a SPARQL string.
STRUCTURAL_NAMES_ALLOWLIST = {
    "filter_clause",
    "filter_clauses",
    "optional_clauses",
    "prop_vars",
    "sep",
    "batch_clause",
    "crystal_clause",
    "dyn_ns",
    "DYN_NS",
    "dyn_namespace",
    "normalized_class",
    "normalized_rel",
    "normalized_prop",
}

SPARQL_KEYWORD_RE = re.compile(
    r"\b(SELECT|CONSTRUCT|ASK|DESCRIBE|INSERT|DELETE)\b",
    re.IGNORECASE,
)

EXECUTE_METHODS = {"execute_query", "execute_ask_query"}

# Some files (notably instance_query_builder.py) bypass SPARQLExecutor
# and call a graph's ``.query(...)`` directly, wrapping the query string
# in ``prepareQuery(...)`` and passing bindings via ``initBindings``.
DIRECT_QUERY_METHODS = {"query"}
DIRECT_BINDINGS_KWARGS = {"bindings", "initBindings"}

EXCLUDE_DIRS = {"__pycache__", ".git", "graphify-out"}


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()[:12]
    except Exception:
        return "unknown"


def _expr_text(node: ast.AST) -> str:
    """Render an AST expression node to source text via ``ast.unparse``."""
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__


def _joined_str_text(node: ast.JoinedStr) -> str:
    """Concatenate the literal portions of a JoinedStr for keyword scanning."""
    parts: List[str] = []
    for v in node.values:
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            parts.append(v.value)
    return "".join(parts)


def _binop_text(node: ast.AST) -> str:
    """Concatenate Constant string operands across a ``BinOp(Add)`` tree."""
    parts: List[str] = []

    def walk(n: ast.AST) -> None:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            parts.append(n.value)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            walk(n.left)
            walk(n.right)

    walk(node)
    return "".join(parts)


def _is_sparql_string(node: ast.AST) -> bool:
    """Return True if *node* looks like an embedded SPARQL query string."""
    if isinstance(node, ast.JoinedStr):
        return bool(SPARQL_KEYWORD_RE.search(_joined_str_text(node)))
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(SPARQL_KEYWORD_RE.search(node.value))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return bool(SPARQL_KEYWORD_RE.search(_binop_text(node)))
    return False


def _extract_interpolations(node: ast.AST) -> List[Tuple[ast.AST, int]]:
    """
    Return ``[(expr_node, line), ...]`` for each interpolation inside a
    SPARQL string expression.

    - ``JoinedStr`` → every ``FormattedValue``.
    - ``BinOp(Add)`` → every non-Constant operand in the flattened tree
      (``"prefix " + var + " suffix"`` produces one interpolation for
      ``var``).
    - ``Constant`` → no interpolations.
    """
    interps: List[Tuple[ast.AST, int]] = []
    if isinstance(node, ast.JoinedStr):
        for piece in node.values:
            if isinstance(piece, ast.FormattedValue):
                interps.append((piece.value, piece.lineno))
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        def walk(n: ast.AST) -> None:
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                walk(n.left)
                walk(n.right)
            elif isinstance(n, ast.Constant):
                pass
            else:
                interps.append((n, n.lineno))

        walk(node)
    return interps


def _collect_helper_assignments(func: ast.AST) -> Dict[str, str]:
    """
    Walk *func*'s body and return ``{var_name: helper_name}`` for every
    ``var = bind_uri(...)`` / ``var = bind_literal(...)`` assignment.

    Returns
    -------
    dict[str, str]
        Variable name → helper name (``"bind_uri"`` / ``"bind_literal"``).
        Only single-target ``Name`` assignments are tracked.
    """
    result: Dict[str, str] = {}
    for child in ast.walk(func):
        if not isinstance(child, ast.Assign):
            continue
        if len(child.targets) != 1 or not isinstance(child.targets[0], ast.Name):
            continue
        value = child.value
        if not isinstance(value, ast.Call):
            continue
        helper = _called_name(value.func)
        if helper in BIND_HELPER_FUNCS:
            result[child.targets[0].id] = helper
    return result


def _collect_join_assignments(func: ast.AST) -> Set[str]:
    """
    Return variable names assigned from a ``"...".join(...)`` expression.

    These are SAFE because the joined parts were built by binding helpers
    or are themselves constant.
    """
    result: Set[str] = set()
    for child in ast.walk(func):
        if not isinstance(child, ast.Assign):
            continue
        if len(child.targets) != 1 or not isinstance(child.targets[0], ast.Name):
            continue
        value = child.value
        # Match: Call(func=Attribute(attr='join', value=Constant(str) | Name))
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
            if value.func.attr == "join":
                result.add(child.targets[0].id)
        # Match: IfExp wrapping a join → still treat the target as join-ish
        elif isinstance(value, ast.IfExp):
            inner = value.body
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Attribute)
                and inner.func.attr == "join"
            ):
                result.add(child.targets[0].id)
    return result


def _called_name(node: ast.AST) -> Optional[str]:
    """Return the bare name of a call target — ``Name(id=)`` or ``Attribute.attr``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _function_uses_helpers(func: ast.AST) -> bool:
    """True if *func* contains at least one call to a binding_helpers function."""
    for child in ast.walk(func):
        if isinstance(child, ast.Call):
            name = _called_name(child.func)
            if name in ALL_HELPER_FUNCS:
                return True
    return False


def _arg_references_query_var(arg: ast.AST, query_var: str) -> bool:
    """
    True if *arg* either *is* the query var or wraps it in a single call
    (e.g. ``prepareQuery(query)`` — the pattern instance_query_builder
    uses to call ``index_graph.query(...)`` directly).
    """
    if isinstance(arg, ast.Name) and arg.id == query_var:
        return True
    if isinstance(arg, ast.Call):
        for inner in arg.args:
            if isinstance(inner, ast.Name) and inner.id == query_var:
                return True
    return False


def _find_execute_call(
    func: ast.AST, query_var: str
) -> Optional[Tuple[ast.Call, int, str]]:
    """
    Return the call that consumes *query_var* plus its line and method
    name.  Matches both the executor-wrapped form
    (``self.sparql.execute_query(query, bindings=...)``) and the
    direct-graph form
    (``self.index_graph.query(prepareQuery(query), initBindings=...)``).

    Returns ``None`` when no matching call appears in *func*.
    """
    for child in ast.walk(func):
        if not isinstance(child, ast.Call):
            continue
        method = _called_name(child.func)
        if method in EXECUTE_METHODS or method in DIRECT_QUERY_METHODS:
            if child.args and _arg_references_query_var(child.args[0], query_var):
                return child, child.lineno, method
    return None


def _has_bindings_kwarg(call: ast.Call) -> bool:
    return any(
        kw.arg in DIRECT_BINDINGS_KWARGS for kw in (call.keywords or [])
    )


def _classify_interpolation(
    expr_node: ast.AST,
    helper_vars: Dict[str, str],
    join_vars: Set[str],
) -> Tuple[str, str]:
    """
    Classify an interpolation expression as SAFE / SUSPECT.

    Returns
    -------
    (classification, reason)
        ``classification`` is ``"safe"`` or ``"suspect"``.  ``reason``
        is a short human-readable string used in the violation report.
    """
    # Bare name: check helper / join / allow-list.
    if isinstance(expr_node, ast.Name):
        name = expr_node.id
        if name in helper_vars:
            return ("safe", f"bound via {helper_vars[name]}()")
        if name in join_vars:
            return ("safe", "assembled via str.join")
        if name in STRUCTURAL_NAMES_ALLOWLIST:
            return ("safe", "structural allow-list")
        return ("suspect", f"bare interpolation of caller-supplied name '{name}'")

    # Attribute access: self.* → SAFE (instance attribute).
    if isinstance(expr_node, ast.Attribute):
        # Walk down to the root of the attribute chain.
        root = expr_node
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and root.id == "self":
            return ("safe", "self.* attribute (platform-controlled)")
        return ("suspect", f"attribute access not on self: {_expr_text(expr_node)}")

    # Call expression: a handful of structural / safe forms.
    if isinstance(expr_node, ast.Call):
        # ``'sep'.join(<list>)`` is structural assembly — the items in
        # <list> were produced by binding helpers (or are platform
        # constants), and the join string is always a literal.
        if isinstance(expr_node.func, ast.Attribute) and expr_node.func.attr == "join":
            return ("safe", "inline str.join (structural assembly)")
        # ``str(self.X)`` is a common pattern for namespace URI casts.
        if (
            isinstance(expr_node.func, ast.Name)
            and expr_node.func.id == "str"
            and expr_node.args
        ):
            inner_cls, inner_reason = _classify_interpolation(
                expr_node.args[0], helper_vars, join_vars
            )
            if inner_cls == "safe":
                return ("safe", f"str(...) of safe value")
        return ("suspect", f"call expression: {_expr_text(expr_node)}")

    # Anything else (Subscript, BinOp, etc.): suspect.
    return ("suspect", f"complex expression: {type(expr_node).__name__}")


def _function_qualname(file_root: ast.Module, func: ast.AST) -> str:
    """
    Build ``ClassName.method_name`` or ``module_function`` for a function.
    """
    target = func
    target_name = getattr(target, "name", "<unknown>")
    for node in ast.walk(file_root):
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                if child is target:
                    return f"{node.name}.{target_name}"
    return target_name


def _build_interpolation_records(
    interps: List[Tuple[ast.AST, int]],
    helper_vars: Dict[str, str],
    join_vars: Set[str],
) -> List[Dict[str, Any]]:
    """Apply :func:`_classify_interpolation` to each ``(expr, line)`` pair."""
    out: List[Dict[str, Any]] = []
    for expr_node, line in interps:
        cls, reason = _classify_interpolation(expr_node, helper_vars, join_vars)
        out.append({
            "expr": _expr_text(expr_node),
            "classification": cls,
            "reason": reason,
            "line": line,
        })
    return out


def _scan_function(
    file_path: Path,
    file_root: ast.Module,
    func: ast.AST,
) -> List[Dict[str, Any]]:
    """
    Inspect a single function for SPARQL queries; return query records.

    Two discovery passes:

    1. **Assigned form** — ``query = f"..."``, ``query = "..."``, or
       ``query = "..." + var + "..."``.  The target Name is the
       ``query_var``; the consuming call is looked up via
       :func:`_find_execute_call`.
    2. **Inline form** — the SPARQL expression appears directly as the
       first positional arg of an ``execute_query`` /
       ``execute_ask_query`` / ``.query(...)`` call, without an
       intermediate assignment.  Records use ``"<inline>"`` as the
       query var; the consuming call is the call itself.

    Each record carries the file path, function qualname, the SPARQL
    query line, the list of classified interpolations, and a summary
    of the matching execute call (if any).
    """
    qualname = _function_qualname(file_root, func)
    helper_vars = _collect_helper_assignments(func)
    join_vars = _collect_join_assignments(func)
    uses_helpers = _function_uses_helpers(func)
    file_rel = str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/")

    records: List[Dict[str, Any]] = []
    assigned_query_vars: Set[str] = set()

    # Pass 1: assigned-form queries.
    for stmt in ast.walk(func):
        if not isinstance(stmt, ast.Assign):
            continue
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            continue
        value = stmt.value
        if not _is_sparql_string(value):
            continue

        query_var = stmt.targets[0].id
        assigned_query_vars.add(query_var)

        interpolations = _build_interpolation_records(
            _extract_interpolations(value), helper_vars, join_vars,
        )

        exec_info: Optional[Dict[str, Any]] = None
        match = _find_execute_call(func, query_var)
        if match is not None:
            call_node, call_line, method = match
            exec_info = {
                "method": method,
                "line": call_line,
                "has_bindings_kwarg": _has_bindings_kwarg(call_node),
            }

        records.append({
            "file": file_rel,
            "function": qualname,
            "query_var": query_var,
            "query_line": stmt.lineno,
            "uses_binding_helpers": uses_helpers,
            "interpolations": interpolations,
            "execute_call": exec_info,
        })

    # Pass 2: inline-form queries — SPARQL string as first positional
    # arg of an execute/.query() call, with no intermediate assignment.
    for call in ast.walk(func):
        if not isinstance(call, ast.Call) or not call.args:
            continue
        method = _called_name(call.func)
        if method not in EXECUTE_METHODS and method not in DIRECT_QUERY_METHODS:
            continue

        first = call.args[0]

        # Skip when the first arg references a query var already handled
        # by Pass 1 (directly or wrapped in prepareQuery(...)).
        if isinstance(first, ast.Name) and first.id in assigned_query_vars:
            continue
        if isinstance(first, ast.Call):
            for inner in first.args:
                if isinstance(inner, ast.Name) and inner.id in assigned_query_vars:
                    break
            else:
                inner = None
            if inner is not None:
                continue

        if not _is_sparql_string(first):
            continue

        interpolations = _build_interpolation_records(
            _extract_interpolations(first), helper_vars, join_vars,
        )

        exec_info = {
            "method": method,
            "line": call.lineno,
            "has_bindings_kwarg": _has_bindings_kwarg(call),
        }

        records.append({
            "file": file_rel,
            "function": qualname,
            "query_var": "<inline>",
            "query_line": call.lineno,
            "uses_binding_helpers": uses_helpers,
            "interpolations": interpolations,
            "execute_call": exec_info,
        })

    return records


def _scan_file(file_path: Path) -> List[Dict[str, Any]]:
    """Return every SPARQL-query record found in *file_path*."""
    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []

    records: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            records.extend(_scan_function(file_path, tree, node))
    return records


def _collect_violations(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Distil ``records`` into a flat list of actionable violations."""
    violations: List[Dict[str, Any]] = []
    for rec in records:
        for interp in rec["interpolations"]:
            if interp["classification"] == "suspect":
                violations.append({
                    "file": rec["file"],
                    "function": rec["function"],
                    "line": interp["line"],
                    "kind": "unbound_interpolation",
                    "detail": f"{{{interp['expr']}}}: {interp['reason']}",
                })

        exec_info = rec["execute_call"]
        # Two missing-bindings cases:
        # 1. Function uses binding helpers but execute call lacks bindings=.
        # 2. Function has at least one safe-via-bind_* interpolation but
        #    execute call lacks bindings=.
        needs_bindings = rec["uses_binding_helpers"] or any(
            i["classification"] == "safe" and i["reason"].startswith("bound via")
            for i in rec["interpolations"]
        )
        if exec_info is None and needs_bindings:
            violations.append({
                "file": rec["file"],
                "function": rec["function"],
                "line": rec["query_line"],
                "kind": "execute_call_not_found",
                "detail": (
                    f"query '{rec['query_var']}' uses binding helpers but no "
                    f"execute_query/execute_ask_query call consumes it in the "
                    f"same function"
                ),
            })
        elif exec_info is not None and needs_bindings and not exec_info["has_bindings_kwarg"]:
            violations.append({
                "file": rec["file"],
                "function": rec["function"],
                "line": exec_info["line"],
                "kind": "missing_bindings_kwarg",
                "detail": (
                    f"function uses binding helpers but "
                    f"{exec_info['method']}(...) call lacks bindings= kwarg"
                ),
            })
    return violations


def extract_sparql_bindings(output_dir: Path) -> Dict[str, Any]:
    """Run the scan over ``src/dynamat`` and write ``sparql_bindings.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict[str, Any]] = []
    files_scanned = 0
    files_with_queries = 0

    for py_file in sorted(SRC_DIR.rglob("*.py")):
        if any(ex in py_file.parts for ex in EXCLUDE_DIRS):
            continue
        files_scanned += 1
        file_records = _scan_file(py_file)
        if file_records:
            files_with_queries += 1
            all_records.extend(file_records)

    violations = _collect_violations(all_records)

    interps_total = sum(len(r["interpolations"]) for r in all_records)
    interps_safe = sum(
        1 for r in all_records for i in r["interpolations"]
        if i["classification"] == "safe"
    )
    interps_suspect = interps_total - interps_safe

    summary = {
        "queries_total": len(all_records),
        "interpolations_total": interps_total,
        "interpolations_safe": interps_safe,
        "interpolations_suspect": interps_suspect,
        "violations_total": len(violations),
        "violations_by_kind": dict(Counter(v["kind"] for v in violations)),
        "files_with_queries": files_with_queries,
    }

    graph_data = {
        "schema_version": "1.0",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "extractor": "sparql_binding",
        "source_files_scanned": files_scanned,
        "summary": summary,
        "queries": all_records,
        "violations": violations,
    }

    output_path = output_dir / "sparql_bindings.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)

    logger.info(
        f"Written to {output_path}: {len(all_records)} queries, "
        f"{len(violations)} violations across {files_with_queries} files"
    )
    return graph_data


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s - %(name)s - %(message)s",
    )

    output_dir = PROJECT_ROOT / "tools" / "kg" / "out"
    data = extract_sparql_bindings(output_dir)

    s = data["summary"]
    print(f"\nSPARQL binding lint:")
    print(f"  queries scanned:       {s['queries_total']}")
    print(f"  files with queries:    {s['files_with_queries']}")
    print(f"  interpolations total:  {s['interpolations_total']}")
    print(f"    safe:    {s['interpolations_safe']}")
    print(f"    suspect: {s['interpolations_suspect']}")
    print(f"  violations:            {s['violations_total']}")
    for kind, count in s["violations_by_kind"].items():
        print(f"    {kind}: {count}")

    if data["violations"]:
        print(f"\nViolations:")
        for v in data["violations"]:
            print(f"  {v['file']}:{v['line']}  {v['function']}")
            print(f"    [{v['kind']}] {v['detail']}")

    # Non-zero exit when violations exist — useful for CI.
    if data["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
