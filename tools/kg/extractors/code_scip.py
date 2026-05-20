"""
SCIP-based code knowledge graph extractor.

Parses the index.scip produced by scip-python into code_graph.json with
precise cross-module references. Requires:
  - tools/kg/out/index.scip (run scip-python first)
  - tools/kg/proto/scip_pb2.py (compiled from scip.proto)

Usage:
    scip-python index --project-name dynamat --output tools/kg/out/index.scip src/ tests/
    python tools/kg/extractors/code_scip.py

The ``tests/`` argument was added 2026-05-20 so the SCIP layer also
covers the pytest packages.  Older index.scip files (built with just
``src/``) keep working — they just won't carry test nodes.  When the
SCIP index is missing tests, ``code_scip.py`` augments with an AST
top-up pass so the test packages still land in ``code_graph.json``;
SCIP-precision cross-references only apply to whichever trees the
index was built against.
"""

import json
import logging
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Set

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "tools" / "kg" / "proto"))

import scip_pb2

logger = logging.getLogger(__name__)

SRC_PREFIX = "src\\dynamat\\"
SRC_PREFIX_FWD = "src/dynamat/"
TESTS_PREFIX = "tests\\"
TESTS_PREFIX_FWD = "tests/"


def _accepts_path(rel: str) -> bool:
    """Whether a SCIP document's relative_path is in scope.

    Production files under ``src/dynamat/`` and pytest files under
    ``tests/`` both count.  The path comes off ``scip.Document``'s
    forward-slash convention; the backslash variants are kept for
    Windows-built indexes that didn't normalise paths.
    """
    return (
        rel.startswith(SRC_PREFIX_FWD)
        or rel.startswith(SRC_PREFIX.replace("\\", "/"))
        or rel.startswith(TESTS_PREFIX_FWD)
        or rel.startswith(TESTS_PREFIX.replace("\\", "/"))
    )


def _origin_for_rel(rel: str) -> str:
    """Tag a relative path as ``production`` or ``test``.

    Mirrors :func:`code._origin_for_path` so the two extractors emit
    nodes with consistent ``code_origin`` values.
    """
    if rel.startswith(TESTS_PREFIX_FWD) or rel.startswith(TESTS_PREFIX.replace("\\", "/")):
        return "test"
    return "production"

# SCIP SymbolRole bit flags
ROLE_DEFINITION = 0x1
ROLE_IMPORT = 0x2
ROLE_WRITE_ACCESS = 0x4
ROLE_READ_ACCESS = 0x8
ROLE_REFERENCE = 0  # no flags = reference


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()[:12]
    except Exception:
        return "unknown"


def _rel_path(path: str) -> str:
    return path.replace("\\", "/")


def _is_project_symbol(symbol: str) -> bool:
    return "dynamat" in symbol and "scip-python python" in symbol


def _symbol_kind(symbol: str) -> str:
    if symbol.endswith("/__init__:"):
        return "module"
    # Class: ends with # (e.g. /OntologyManager#)
    if symbol.endswith("#"):
        return "class"
    # Method: contains # before () (e.g. /OntologyManager#__init__().)
    if "#" in symbol and "()" in symbol:
        return "method"
    # Class attribute: contains # but no () (e.g. /OntologyManager#loader.)
    if "#" in symbol and "()" not in symbol:
        return "variable"
    # Function parameter: contains ().( (e.g. /__init__().(self))
    if "().(" in symbol:
        return "variable"
    # Module-level function: ends with (). (e.g. /setup_logging().)
    if "()" in symbol:
        return "function"
    return "variable"


def _symbol_label(symbol: str) -> str:
    parts = symbol.rstrip(":.").split("/")
    if not parts:
        return symbol
    last = parts[-1]
    last = last.replace("()", "").rstrip(".")
    if "`" in last:
        last = last.split("`")[-1]
    return last


def _symbol_to_node_id(symbol: str) -> str:
    return f"scip:{symbol.strip()}"


class SCIPExtractor:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.idx = scip_pb2.Index()
        with open(index_path, "rb") as f:
            self.idx.ParseFromString(f.read())

        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self._node_ids: Set[str] = set()
        self._symbol_to_file: Dict[str, str] = {}
        self._symbol_to_line: Dict[str, int] = {}
        self._symbol_doc: Dict[str, str] = {}

    def _add_node(self, node: Dict[str, Any]):
        if node["id"] not in self._node_ids:
            self.nodes.append(node)
            self._node_ids.add(node["id"])

    def _add_edge(self, source: str, target: str, relation: str,
                  source_file: str = "", source_location: str = "",
                  confidence: str = "EXTRACTED"):
        self.edges.append({
            "source": source,
            "target": target,
            "relation": relation,
            "confidence": confidence,
            "source_file": source_file,
            "source_location": source_location,
        })

    def extract(self, output_dir: Path) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Parsing SCIP index: {len(self.idx.documents)} documents")

        self._pass1_definitions()
        self._pass2_references()

        # AST top-up for trees the SCIP index didn't cover.  If the
        # user's index.scip was built with only ``src/`` (the pre-
        # 2026-05-20 command), tests would be invisible to SCIP.  The
        # top-up runs ``CodeExtractor``'s AST pass against any tests/
        # file that didn't land a module node above, then merges the
        # results with the SCIP graph.  SCIP-precision cross-references
        # only apply to trees the index covered; AST-extracted nodes
        # carry ``confidence: EXTRACTED`` (the AST default).
        scip_covered_files = {n["source_file"] for n in self.nodes}
        self._ast_topup(scip_covered_files)

        extractor_id = "scip"
        if any(
            n.get("code_origin") == "test" and "scip_symbol" not in n
            for n in self.nodes
        ):
            extractor_id = "scip+ast_topup"

        graph_data = {
            "schema_version": "1.0",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "extractor": extractor_id,
            "source_files_scanned": len(self.idx.documents),
            "nodes": self.nodes,
            "edges": self.edges,
        }

        output_path = output_dir / "code_graph.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Written to {output_path}: {len(self.nodes)} nodes, {len(self.edges)} edges")
        return graph_data

    def _ast_topup(self, scip_covered_files: Set[str]):
        """Run the AST extractor on tests/ files SCIP didn't index.

        SCIP-python is run by the user with whatever directories they
        pass on the command line; older index.scip files only cover
        ``src/`` and we need test coverage to land in
        ``code_graph.json`` regardless.  Walks ``TESTS_DIR``, picks
        files whose relative path isn't already in
        ``scip_covered_files``, and runs ``code.ASTExtractor`` against
        them.  Imports get flagged for later resolution (the AST
        extractor's resolver runs once the union of nodes is in
        place).
        """
        from tools.kg.extractors.code import (
            ASTExtractor,
            EXCLUDE_DIRS,
            TESTS_DIR,
        )

        if not TESTS_DIR.exists():
            return

        ast_nodes_added = 0
        ast_edges_added = 0
        for py_file in sorted(TESTS_DIR.rglob("*.py")):
            if any(ex in py_file.parts for ex in EXCLUDE_DIRS):
                continue
            rel = str(py_file.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if rel in scip_covered_files:
                continue
            ast_ext = ASTExtractor(py_file)
            if not ast_ext.extract():
                continue
            for node in ast_ext.nodes:
                self._add_node(node)
                ast_nodes_added += 1
            for edge in ast_ext.edges:
                # Imports inside the AST extractor still carry the
                # placeholder ``import:`` target; downstream code-graph
                # consumers tolerate the mixed-resolution shape, so
                # we forward them verbatim.
                self.edges.append(edge)
                ast_edges_added += 1

        if ast_nodes_added:
            logger.info(
                f"AST top-up: {ast_nodes_added} nodes + {ast_edges_added} edges "
                f"from tests/ (SCIP index didn't cover this tree)"
            )

    def _pass1_definitions(self):
        for doc in self.idx.documents:
            rel = _rel_path(doc.relative_path)
            if not _accepts_path(rel):
                continue

            for sym_info in doc.symbols:
                symbol = sym_info.symbol
                if not _is_project_symbol(symbol):
                    continue

                self._symbol_to_file[symbol] = rel
                self._symbol_doc[symbol] = ""
                if sym_info.documentation:
                    self._symbol_doc[symbol] = sym_info.documentation[0][:200] if sym_info.documentation else ""

            for occ in doc.occurrences:
                if occ.symbol_roles & ROLE_DEFINITION:
                    line = occ.range[0] + 1 if occ.range else 0
                    self._symbol_to_file.setdefault(occ.symbol, rel)
                    self._symbol_to_line[occ.symbol] = line

        for symbol, filepath in self._symbol_to_file.items():
            if not _is_project_symbol(symbol):
                continue

            kind = _symbol_kind(symbol)
            if kind == "variable":
                continue

            label = _symbol_label(symbol)
            line = self._symbol_to_line.get(symbol, 0)
            nid = _symbol_to_node_id(symbol)

            self._add_node({
                "id": nid,
                "label": label,
                "node_type": kind,
                "source_file": filepath,
                "line": line,
                "docstring": self._symbol_doc.get(symbol, ""),
                "scip_symbol": symbol,
                "code_origin": _origin_for_rel(filepath),
            })

        logger.info(f"Pass 1: {len(self.nodes)} definition nodes")

    def _pass2_references(self):
        ref_count = 0
        for doc in self.idx.documents:
            rel = _rel_path(doc.relative_path)
            if not _accepts_path(rel):
                continue

            module_id = None
            for n in self.nodes:
                if n.get("source_file") == rel and n.get("node_type") == "module":
                    module_id = n["id"]
                    break

            for occ in doc.occurrences:
                symbol = occ.symbol
                if not _is_project_symbol(symbol):
                    continue

                target_id = _symbol_to_node_id(symbol)
                if target_id not in self._node_ids:
                    continue

                line = occ.range[0] + 1 if occ.range else 0
                def_file = self._symbol_to_file.get(symbol, "")

                is_def = bool(occ.symbol_roles & ROLE_DEFINITION)

                if is_def:
                    continue

                if def_file and def_file != rel:
                    self._add_edge(
                        f"ref:{rel}:{line}", target_id, "references",
                        source_file=rel, source_location=f"L{line}",
                    )
                    ref_count += 1

        logger.info(f"Pass 2: {ref_count} cross-reference edges")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s - %(name)s - %(message)s",
    )

    index_path = PROJECT_ROOT / "tools" / "kg" / "out" / "index.scip"
    if not index_path.exists():
        print("No index.scip found. Run: scip-python index --project-name dynamat --output tools/kg/out/index.scip src/")
        sys.exit(1)

    output_dir = PROJECT_ROOT / "tools" / "kg" / "out"
    extractor = SCIPExtractor(index_path)
    data = extractor.extract(output_dir)

    print(f"\nCode graph (SCIP): {len(data['nodes'])} nodes, {len(data['edges'])} edges")
    print(f"Files scanned: {data['source_files_scanned']}")

    type_counts = Counter(n["node_type"] for n in data["nodes"])
    print("\nNode types:")
    for t, c in sorted(type_counts.items()):
        print(f"  {t}: {c}")

    edge_counts = Counter(e["relation"] for e in data["edges"])
    print("\nEdge types:")
    for t, c in sorted(edge_counts.items()):
        print(f"  {t}: {c}")


if __name__ == "__main__":
    main()
