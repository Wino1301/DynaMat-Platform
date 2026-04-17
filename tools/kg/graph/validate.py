"""
Schema validation for knowledge graph outputs.

Usage:
    python tools/kg/graph/validate.py
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
KG_OUT = PROJECT_ROOT / "tools" / "kg" / "out"


def validate_ontology(data: Dict[str, Any]) -> List[str]:
    errors = []
    if data.get("schema_version") != "1.0":
        errors.append(f"unexpected schema_version: {data.get('schema_version')}")
    if not data.get("git_sha"):
        errors.append("missing git_sha")

    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    for i, node in enumerate(nodes):
        if not node.get("id"):
            errors.append(f"node[{i}] missing id")
        if not node.get("node_type"):
            errors.append(f"node[{i}] missing node_type")
        if node.get("node_type") not in (
            "class", "object_property", "datatype_property",
            "functional_property", "shape", "individual", None
        ):
            errors.append(f"node[{i}] invalid node_type: {node.get('node_type')}")

    node_ids = {n["id"] for n in nodes if n.get("id")}
    for i, edge in enumerate(edges):
        if not edge.get("source"):
            errors.append(f"edge[{i}] missing source")
        if not edge.get("target"):
            errors.append(f"edge[{i}] missing target")
        if not edge.get("relation"):
            errors.append(f"edge[{i}] missing relation")

    return errors


def validate_bridge(data: Dict[str, Any]) -> List[str]:
    errors = []
    if data.get("schema_version") != "1.0":
        errors.append(f"unexpected schema_version: {data.get('schema_version')}")

    edges = data.get("edges", [])
    for i, edge in enumerate(edges[:100]):
        if not edge.get("source"):
            errors.append(f"edge[{i}] missing source")
        if not edge.get("target"):
            errors.append(f"edge[{i}] missing target")
        if edge.get("relation") != "references_ontology_term":
            errors.append(f"edge[{i}] unexpected relation: {edge.get('relation')}")

    return errors


def validate_manifest(data: Dict[str, Any]) -> List[str]:
    errors = []
    if data.get("schema_version") != "1.0":
        errors.append(f"unexpected schema_version: {data.get('schema_version')}")
    if not data.get("git_sha"):
        errors.append("missing git_sha")
    if not data.get("layers"):
        errors.append("missing layers")
    return errors


VALIDATORS = {
    "ontology_graph.json": validate_ontology,
    "bridge_edges.json": validate_bridge,
    "manifest.json": validate_manifest,
}


def validate_all() -> List[Tuple[str, List[str]]]:
    results = []
    for filename, validator in VALIDATORS.items():
        path = KG_OUT / filename
        if not path.exists():
            results.append((filename, [f"file not found: {path}"]))
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        errors = validator(data)
        results.append((filename, errors))
    return results


def main():
    logging.basicConfig(level=logging.INFO)
    results = validate_all()
    all_ok = True

    for filename, errors in results:
        if errors:
            print(f"FAIL  {filename}")
            for e in errors:
                print(f"  - {e}")
            all_ok = False
        else:
            print(f"OK    {filename}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
