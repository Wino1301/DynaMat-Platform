"""
Build orchestrator for the federated knowledge graph.

Runs extractors per-layer or all, writes manifest.json with
per-layer metadata.

Usage:
    python tools/kg/graph/build.py ontology
    python tools/kg/graph/build.py bridge
    python tools/kg/graph/build.py sparql_binding
    python tools/kg/graph/build.py all
"""

import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
KG_OUT = PROJECT_ROOT / "tools" / "kg" / "out"


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()[:12]
    except Exception:
        return "unknown"


def _load_existing_manifest() -> Dict[str, Any]:
    manifest_path = KG_OUT / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "schema_version": "1.0",
        "built_at": "",
        "git_sha": "",
        "layers": {},
    }


def _save_manifest(manifest: Dict[str, Any]):
    KG_OUT.mkdir(parents=True, exist_ok=True)
    manifest["built_at"] = datetime.now(timezone.utc).isoformat()
    manifest["git_sha"] = get_git_sha()
    with open(KG_OUT / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def _layer_stats(data: Dict[str, Any]) -> Dict[str, Any]:
    # Most layers expose graph-shaped ``nodes`` / ``edges`` lists; a few
    # (sparql_binding) are lint-shaped and expose ``queries`` /
    # ``violations`` instead.  Fall back to those when present so the
    # manifest reports something meaningful for both shapes.
    node_count = len(data.get("nodes", []))
    edge_count = len(data.get("edges", []))
    if node_count == 0 and edge_count == 0:
        node_count = len(data.get("queries", []))
        edge_count = len(data.get("violations", []))

    return {
        "built_at": data.get("built_at", ""),
        "git_sha": data.get("git_sha", ""),
        "node_count": node_count,
        "edge_count": edge_count,
        "source_files_scanned": data.get("source_files_scanned", 0),
        "extractor": data.get("extractor", ""),
    }


def build_ontology() -> Dict[str, Any]:
    logger.info("Building ontology layer...")
    from tools.kg.extractors.ontology import OntologyExtractor
    extractor = OntologyExtractor()
    return extractor.extract(KG_OUT)


def build_bridge() -> Dict[str, Any]:
    logger.info("Building URI bridge layer...")
    from tools.kg.extractors.uri_bridge import extract_bridge
    return extract_bridge(KG_OUT)


def build_code() -> Dict[str, Any]:
    logger.info("Building code layer...")
    scip_index = KG_OUT / "index.scip"
    if scip_index.exists():
        logger.info("  Using SCIP index (higher precision)")
        from tools.kg.extractors.code_scip import SCIPExtractor
        extractor = SCIPExtractor(scip_index)
    else:
        logger.info("  No index.scip found, using AST fallback")
        from tools.kg.extractors.code import CodeExtractor
        extractor = CodeExtractor()
    return extractor.extract(KG_OUT)


def build_docs() -> Dict[str, Any]:
    logger.info("Building docs layer (from existing checkpoints)...")
    from tools.kg.extractors.docs import DocsExtractor
    extractor = DocsExtractor()
    return extractor.finalize()


def build_sparql_binding() -> Dict[str, Any]:
    logger.info("Building SPARQL binding lint layer...")
    from tools.kg.extractors.sparql_binding import extract_sparql_bindings
    return extract_sparql_bindings(KG_OUT)


LAYER_BUILDERS = {
    "ontology": build_ontology,
    "code": build_code,
    "bridge": build_bridge,
    "docs": build_docs,
    "sparql_binding": build_sparql_binding,
}

LAYER_ORDER = ["ontology", "code", "bridge", "docs", "sparql_binding"]


def build(layers: List[str]):
    manifest = _load_existing_manifest()

    for layer_name in layers:
        builder = LAYER_BUILDERS.get(layer_name)
        if not builder:
            logger.error(f"Unknown layer: {layer_name}")
            continue

        try:
            data = builder()
            manifest["layers"][layer_name] = _layer_stats(data)
            logger.info(
                f"  {layer_name}: {manifest['layers'][layer_name]['node_count']} nodes, "
                f"{manifest['layers'][layer_name]['edge_count']} edges"
            )
        except Exception as e:
            logger.error(f"  {layer_name} FAILED: {e}")
            raise

    _save_manifest(manifest)
    logger.info(f"Manifest written to {KG_OUT / 'manifest.json'}")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s - %(name)s - %(message)s",
    )

    if len(sys.argv) < 2:
        print("Usage: python tools/kg/graph/build.py <ontology|bridge|all>")
        sys.exit(1)

    target = sys.argv[1].lower()

    if target == "all":
        layers = LAYER_ORDER
    elif target in LAYER_BUILDERS:
        layers = [target]
    else:
        print(f"Unknown target: {target}. Options: {', '.join(LAYER_ORDER + ['all'])}")
        sys.exit(1)

    print(f"Building layers: {', '.join(layers)}")
    build(layers)

    manifest = _load_existing_manifest()
    print(f"\nBuild complete. Manifest:")
    print(f"  git_sha: {manifest['git_sha']}")
    for name, stats in manifest.get("layers", {}).items():
        print(f"  {name}: {stats.get('node_count', 0)} nodes, {stats.get('edge_count', 0)} edges")


if __name__ == "__main__":
    main()
