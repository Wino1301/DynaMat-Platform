"""
Code knowledge graph extractor.

Uses Python AST for definitions + imports, and jedi for cross-module
reference resolution. Produces code_graph.json with modules, classes,
functions, methods, and their relationships.

Usage:
    python tools/kg/extractors/code.py
"""

import ast
import json
import logging
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Set

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src" / "dynamat"
TESTS_DIR = PROJECT_ROOT / "tests"

EXCLUDE_DIRS = {"__pycache__", ".git", "graphify-out", "ref"}


def _origin_for_path(filepath: Path) -> str:
    """Tag a file as ``production`` (under ``src/``) or ``test`` (under ``tests/``).

    Drives the ``code_origin`` field on every node — lets ``/kg
    who-uses`` and downstream queries filter by origin without having
    to re-parse the path.  Files outside both trees default to
    ``production`` so the helper is total; the caller ensures only
    files under ``SRC_DIR`` or ``TESTS_DIR`` ever reach it.
    """
    try:
        filepath.relative_to(TESTS_DIR)
        return "test"
    except ValueError:
        return "production"


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()[:12]
    except Exception:
        return "unknown"


def _rel_path(filepath: Path) -> str:
    return str(filepath.relative_to(PROJECT_ROOT)).replace("\\", "/")


def _module_from_path(filepath: Path) -> str:
    """Module dotted-name from a source path.

    Anchors at ``src/`` for production files (yielding ``dynamat.x.y``)
    and at the project root for test files (yielding ``tests.x.y``).
    Tests' top-level package is ``tests`` because that's how pytest's
    ``--import-mode=importlib`` (set in ``pytest.ini``) addresses them.
    """
    try:
        rel = filepath.relative_to(PROJECT_ROOT / "src")
    except ValueError:
        # Test file — anchor at PROJECT_ROOT so the dotted name is
        # ``tests.<package>.<module>``.
        rel = filepath.relative_to(PROJECT_ROOT)
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _node_id(filepath: Path, line: int, name: str) -> str:
    return f"code:{_rel_path(filepath)}:{line}:{name}"


def _first_line_of_docstring(node: ast.AST) -> str:
    doc = ast.get_docstring(node)
    if doc:
        first = doc.strip().split("\n")[0]
        return first[:200]
    return ""


class ASTExtractor:
    """Extract definitions and imports from a single Python file."""

    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.rel_path = _rel_path(filepath)
        self.module = _module_from_path(filepath)
        # ``production`` for files under src/, ``test`` for files under
        # tests/.  Stamped onto every emitted node so downstream queries
        # can filter by origin without re-parsing the source_file path.
        self.origin = _origin_for_path(filepath)
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []

    def extract(self) -> bool:
        try:
            source = self.filepath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            return False

        try:
            tree = ast.parse(source, filename=str(self.filepath))
        except SyntaxError:
            logger.warning(f"Syntax error in {self.rel_path}")
            return False

        self.nodes.append({
            "id": f"code:{self.rel_path}:1:module",
            "label": self.module,
            "node_type": "module",
            "source_file": self.rel_path,
            "line": 1,
            "docstring": _first_line_of_docstring(tree),
            "code_origin": self.origin,
        })

        self._walk(tree, parent_class=None)
        return True

    def _walk(self, node: ast.AST, parent_class: Optional[str] = None):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                self._extract_class(child)
                self._walk(child, parent_class=child.name)

            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._extract_function(child, parent_class)

            elif isinstance(child, ast.ImportFrom):
                self._extract_import_from(child)

            elif isinstance(child, ast.Import):
                self._extract_import(child)

            elif not isinstance(child, (ast.ClassDef, ast.FunctionDef)):
                self._walk(child, parent_class)

    def _extract_class(self, node: ast.ClassDef):
        nid = _node_id(self.filepath, node.lineno, node.name)
        self.nodes.append({
            "id": nid,
            "label": node.name,
            "node_type": "class",
            "source_file": self.rel_path,
            "line": node.lineno,
            "docstring": _first_line_of_docstring(node),
            "code_origin": self.origin,
        })

        self.edges.append({
            "source": nid,
            "target": f"code:{self.rel_path}:1:module",
            "relation": "defined_in",
            "confidence": "EXTRACTED",
            "source_file": self.rel_path,
            "source_location": f"L{node.lineno}",
        })

        for base in node.bases:
            base_name = self._resolve_name(base)
            if base_name:
                self.edges.append({
                    "source": nid,
                    "target": f"unresolved:{base_name}",
                    "relation": "inherits",
                    "confidence": "EXTRACTED",
                    "source_file": self.rel_path,
                    "source_location": f"L{node.lineno}",
                })

    def _extract_function(self, node, parent_class: Optional[str]):
        is_method = parent_class is not None
        label = f"{parent_class}.{node.name}" if parent_class else node.name
        nid = _node_id(self.filepath, node.lineno, label)

        sig = ""
        try:
            args = []
            for arg in node.args.args:
                args.append(arg.arg)
            sig = f"({', '.join(args)})"
        except Exception:
            pass

        self.nodes.append({
            "id": nid,
            "label": label,
            "node_type": "method" if is_method else "function",
            "source_file": self.rel_path,
            "line": node.lineno,
            "docstring": _first_line_of_docstring(node),
            "signature": sig,
            "code_origin": self.origin,
        })

        if parent_class:
            parent_id = None
            for n in self.nodes:
                if n.get("node_type") == "class" and n.get("label") == parent_class:
                    parent_id = n["id"]
                    break
            if parent_id:
                self.edges.append({
                    "source": nid,
                    "target": parent_id,
                    "relation": "method_of",
                    "confidence": "EXTRACTED",
                    "source_file": self.rel_path,
                    "source_location": f"L{node.lineno}",
                })
        else:
            self.edges.append({
                "source": nid,
                "target": f"code:{self.rel_path}:1:module",
                "relation": "defined_in",
                "confidence": "EXTRACTED",
                "source_file": self.rel_path,
                "source_location": f"L{node.lineno}",
            })

    def _extract_import_from(self, node: ast.ImportFrom):
        if not node.module:
            return

        module_name = node.module
        if node.level > 0:
            module_name = self._resolve_relative_import(node.module, node.level)

        for alias in (node.names or []):
            imported_name = alias.name
            if imported_name == "*":
                continue
            self.edges.append({
                "source": f"code:{self.rel_path}:1:module",
                "target": f"import:{module_name}.{imported_name}",
                "relation": "imports",
                "confidence": "EXTRACTED",
                "source_file": self.rel_path,
                "source_location": f"L{node.lineno}",
                "_imported_symbol": imported_name,
                "_from_module": module_name,
            })

    def _extract_import(self, node: ast.Import):
        for alias in node.names:
            self.edges.append({
                "source": f"code:{self.rel_path}:1:module",
                "target": f"import:{alias.name}",
                "relation": "imports",
                "confidence": "EXTRACTED",
                "source_file": self.rel_path,
                "source_location": f"L{node.lineno}",
                "_from_module": alias.name,
            })

    def _resolve_relative_import(self, module: Optional[str], level: int) -> str:
        parts = list(Path(self.rel_path).parent.parts)
        if "src" in parts:
            parts = parts[parts.index("src") + 1:]
        for _ in range(level - 1):
            if parts:
                parts.pop()
        base = ".".join(parts)
        if module:
            return f"{base}.{module}" if base else module
        return base

    def _resolve_name(self, node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = self._resolve_name(node.value)
            if base:
                return f"{base}.{node.attr}"
        return None


class CodeExtractor:
    def __init__(self):
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self._import_edges: List[Dict[str, Any]] = []
        self._definitions: Dict[str, Dict[str, Any]] = {}

    def extract(self, output_dir: Path) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        files_scanned = 0
        # Walk both the production tree under ``src/dynamat`` and the
        # pytest tree under ``tests/`` so the KG covers production
        # code + test packages in a single graph.  ``_origin_for_path``
        # tags every emitted node with ``code_origin``; queries can
        # then filter or join across origins (e.g. "which tests
        # import dynamat.X?").
        for scan_root in (SRC_DIR, TESTS_DIR):
            if not scan_root.exists():
                continue
            for py_file in sorted(scan_root.rglob("*.py")):
                if any(ex in py_file.parts for ex in EXCLUDE_DIRS):
                    continue

                ext = ASTExtractor(py_file)
                if ext.extract():
                    self.nodes.extend(ext.nodes)
                    for edge in ext.edges:
                        if edge["relation"] == "imports":
                            self._import_edges.append(edge)
                        else:
                            self.edges.append(edge)
                    files_scanned += 1

        for node in self.nodes:
            self._index_definition(node)

        resolved = self._resolve_imports()
        self.edges.extend(resolved)

        self._resolve_inheritance()

        graph_data = {
            "schema_version": "1.0",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "extractor": "code_ast_jedi",
            "source_files_scanned": files_scanned,
            "nodes": self.nodes,
            "edges": self.edges,
        }

        output_path = output_dir / "code_graph.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Written to {output_path}: {len(self.nodes)} nodes, {len(self.edges)} edges")
        return graph_data

    def _index_definition(self, node: Dict[str, Any]):
        label = node.get("label", "")
        source = node.get("source_file", "")
        ntype = node.get("node_type", "")

        if ntype == "module":
            self._definitions[f"module:{label}"] = node
        elif ntype in ("class", "function"):
            # Strip the leading anchor (``src/`` for production,
            # nothing for ``tests/`` since the test tree's dotted name
            # already starts with ``tests.``) so the dotted lookup key
            # matches what ``_module_from_path`` produces.
            module_parts = source.replace("src/", "").replace(".py", "").replace("/", ".")
            if module_parts.endswith(".__init__"):
                module_parts = module_parts[:-9]
            self._definitions[f"{module_parts}.{label}"] = node

    def _resolve_imports(self) -> List[Dict[str, Any]]:
        resolved = []
        for edge in self._import_edges:
            target_key = edge.get("target", "")
            import_path = target_key.replace("import:", "")

            target_node = self._definitions.get(import_path)
            if not target_node:
                parts = import_path.rsplit(".", 1)
                if len(parts) == 2:
                    module_key = f"module:{parts[0]}"
                    target_node = self._definitions.get(module_key)

            if target_node:
                resolved.append({
                    "source": edge["source"],
                    "target": target_node["id"],
                    "relation": "imports",
                    "confidence": "EXTRACTED",
                    "source_file": edge["source_file"],
                    "source_location": edge.get("source_location", ""),
                })
            else:
                resolved.append({
                    "source": edge["source"],
                    "target": target_key,
                    "relation": "imports",
                    "confidence": "INFERRED",
                    "source_file": edge["source_file"],
                    "source_location": edge.get("source_location", ""),
                })

        return resolved

    def _resolve_inheritance(self):
        class_by_name: Dict[str, str] = {}
        for node in self.nodes:
            if node.get("node_type") == "class":
                class_by_name[node["label"]] = node["id"]

        new_edges = []
        for edge in self.edges:
            if edge["relation"] != "inherits":
                continue
            target = edge["target"]
            if target.startswith("unresolved:"):
                base_name = target.replace("unresolved:", "")
                simple_name = base_name.rsplit(".", 1)[-1]
                if simple_name in class_by_name:
                    edge["target"] = class_by_name[simple_name]
                    edge["confidence"] = "EXTRACTED"

    def _try_jedi_references(self, symbol: str, filepath: str, line: int):
        """Optional jedi-based reference resolution for high-value symbols."""
        try:
            import jedi
            source = Path(PROJECT_ROOT / filepath).read_text(encoding="utf-8")
            col = source.split("\n")[line - 1].index(symbol.split(".")[-1])
            script = jedi.Script(source, path=str(PROJECT_ROOT / filepath))
            refs = script.get_references(line=line, column=col)
            return [
                {
                    "file": str(Path(r.module_path).relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "line": r.line,
                    "name": r.name,
                }
                for r in refs
                if r.module_path and str(r.module_path) != str(PROJECT_ROOT / filepath)
            ]
        except Exception:
            return []


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s - %(name)s - %(message)s",
    )

    output_dir = PROJECT_ROOT / "tools" / "kg" / "out"
    extractor = CodeExtractor()
    data = extractor.extract(output_dir)

    print(f"\nCode graph: {len(data['nodes'])} nodes, {len(data['edges'])} edges")
    print(f"Files scanned: {data['source_files_scanned']}")

    type_counts = Counter(n["node_type"] for n in data["nodes"])
    print("\nNode types:")
    for t, c in sorted(type_counts.items()):
        print(f"  {t}: {c}")

    edge_counts = Counter(e["relation"] for e in data["edges"])
    print("\nEdge types:")
    for t, c in sorted(edge_counts.items()):
        print(f"  {t}: {c}")

    resolved = sum(1 for e in data["edges"] if e["relation"] == "imports" and e["confidence"] == "EXTRACTED")
    unresolved = sum(1 for e in data["edges"] if e["relation"] == "imports" and e["confidence"] == "INFERRED")
    print(f"\nImport resolution: {resolved} resolved, {unresolved} unresolved ({resolved/(resolved+unresolved)*100:.0f}%)")


if __name__ == "__main__":
    main()
