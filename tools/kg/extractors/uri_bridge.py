"""
URI bridge scanner.

Regex-scans Python source files for ontology URI references (dyn:, qudt:,
gui:, qkdv:, unit:, sh:, dqv:) and emits bridge_edges.json linking code
locations to ontology URIs.

Usage:
    python tools/kg/extractors/uri_bridge.py
"""

import json
import logging
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src" / "dynamat"
TESTS_DIR = PROJECT_ROOT / "tests"


def _origin_for_path(filepath: Path) -> str:
    """Tag a file as ``production`` (under ``src/``) or ``test`` (under ``tests/``).

    Stamped onto every emitted bridge edge so downstream queries can
    answer "which test files reference dyn:X" separately from "which
    production files reference dyn:X" without re-parsing the path.
    Files outside both trees default to ``production``.
    """
    try:
        filepath.relative_to(TESTS_DIR)
        return "test"
    except ValueError:
        return "production"

PREFIX_TO_NS = {
    "dyn": "https://dynamat.utep.edu/ontology#",
    "gui": "https://dynamat.utep.edu/ontology/gui#",
    "qudt": "http://qudt.org/schema/qudt/",
    "unit": "http://qudt.org/vocab/unit/",
    "qkdv": "http://qudt.org/vocab/quantitykind/",
    "sh": "http://www.w3.org/ns/shacl#",
    "dqv": "http://www.w3.org/ns/dqv#",
}

PREFIXED_URI_RE = re.compile(
    r"""\b(dyn|gui|qudt|unit|qkdv|sh|dqv):([A-Za-z_][A-Za-z0-9_]*)""",
)

FULL_DYN_URI_RE = re.compile(
    r"""https://dynamat\.utep\.edu/ontology(?:/gui)?#([A-Za-z_][A-Za-z0-9_]*)""",
)

FULL_QUDT_URI_RE = re.compile(
    r"""http://qudt\.org/(?:schema/qudt|vocab/unit|vocab/quantitykind)/([A-Za-z_][A-Za-z0-9_]*)""",
)

FULL_DQV_URI_RE = re.compile(
    r"""http://www\.w3\.org/ns/dqv#([A-Za-z_][A-Za-z0-9_]*)""",
)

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


def resolve_prefixed(prefix: str, local: str) -> str:
    ns = PREFIX_TO_NS.get(prefix, "")
    return ns + local


def scan_file(filepath: Path, src_root: Path) -> List[Dict[str, Any]]:
    rel_path = str(filepath.relative_to(PROJECT_ROOT)).replace("\\", "/")
    edges: List[Dict[str, Any]] = []
    seen_per_line: set = set()

    try:
        text = filepath.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []

    for line_num, line in enumerate(text.splitlines(), start=1):
        for match in PREFIXED_URI_RE.finditer(line):
            prefix, local = match.group(1), match.group(2)
            full_uri = resolve_prefixed(prefix, local)
            key = (line_num, full_uri)
            if key not in seen_per_line:
                seen_per_line.add(key)
                edges.append({
                    "source": f"{rel_path}:{line_num}",
                    "target": full_uri,
                    "relation": "references_ontology_term",
                    "confidence": "EXTRACTED",
                    "source_file": rel_path,
                    "source_location": f"L{line_num}",
                    "prefixed": f"{prefix}:{local}",
                })

        for match in FULL_DYN_URI_RE.finditer(line):
            local = match.group(1)
            if "/gui#" in match.group(0):
                full_uri = PREFIX_TO_NS["gui"] + local
            else:
                full_uri = PREFIX_TO_NS["dyn"] + local
            key = (line_num, full_uri)
            if key not in seen_per_line:
                seen_per_line.add(key)
                edges.append({
                    "source": f"{rel_path}:{line_num}",
                    "target": full_uri,
                    "relation": "references_ontology_term",
                    "confidence": "EXTRACTED",
                    "source_file": rel_path,
                    "source_location": f"L{line_num}",
                    "prefixed": f"dyn:{local}",
                })

        for match in FULL_QUDT_URI_RE.finditer(line):
            full_uri = match.group(0)
            key = (line_num, full_uri)
            if key not in seen_per_line:
                seen_per_line.add(key)
                edges.append({
                    "source": f"{rel_path}:{line_num}",
                    "target": full_uri,
                    "relation": "references_ontology_term",
                    "confidence": "EXTRACTED",
                    "source_file": rel_path,
                    "source_location": f"L{line_num}",
                })

        for match in FULL_DQV_URI_RE.finditer(line):
            local = match.group(1)
            full_uri = PREFIX_TO_NS["dqv"] + local
            key = (line_num, full_uri)
            if key not in seen_per_line:
                seen_per_line.add(key)
                edges.append({
                    "source": f"{rel_path}:{line_num}",
                    "target": full_uri,
                    "relation": "references_ontology_term",
                    "confidence": "EXTRACTED",
                    "source_file": rel_path,
                    "source_location": f"L{line_num}",
                    "prefixed": f"dqv:{local}",
                })

    return edges


def extract_bridge(output_dir: Path) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    all_edges: List[Dict[str, Any]] = []
    files_scanned = 0
    # Walk both production code and the pytest tree so the bridge
    # captures test-side URI references (e.g. assertions that pin
    # ``dyn:hasFoo`` literals).  Each edge is tagged with
    # ``code_origin`` post-collection — cheaper than threading the
    # tag through the four scan blocks inside ``scan_file``.
    for scan_root in (SRC_DIR, TESTS_DIR):
        if not scan_root.exists():
            continue
        for py_file in sorted(scan_root.rglob("*.py")):
            if any(ex in py_file.parts for ex in EXCLUDE_DIRS):
                continue
            edges = scan_file(py_file, scan_root)
            origin = _origin_for_path(py_file)
            for edge in edges:
                edge["code_origin"] = origin
            all_edges.extend(edges)
            files_scanned += 1

    graph_data = {
        "schema_version": "1.0",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "extractor": "uri_bridge",
        "source_files_scanned": files_scanned,
        "edges": all_edges,
    }

    output_path = output_dir / "bridge_edges.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Written to {output_path}: {len(all_edges)} edges from {files_scanned} files")
    return graph_data


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s - %(name)s - %(message)s",
    )

    output_dir = PROJECT_ROOT / "tools" / "kg" / "out"
    data = extract_bridge(output_dir)

    print(f"\nURI bridge: {len(data['edges'])} edges from {data['source_files_scanned']} files")

    uri_counts = Counter(e["target"] for e in data["edges"])
    print(f"\nTop 20 referenced URIs:")
    for uri, count in uri_counts.most_common(20):
        short = uri
        for ns, prefix in sorted(PREFIX_TO_NS.items(), key=lambda x: -len(x[1])):
            if uri.startswith(PREFIX_TO_NS[ns]):
                short = f"{ns}:{uri[len(PREFIX_TO_NS[ns]):]}"
                break
        print(f"  {count:4d}  {short}")

    file_counts = Counter(e["source_file"] for e in data["edges"])
    print(f"\nTop 10 files with URI references:")
    for f, count in file_counts.most_common(10):
        print(f"  {count:4d}  {f}")


if __name__ == "__main__":
    main()
