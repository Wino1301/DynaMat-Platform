"""
Documentation knowledge graph extractor (driver).

Discovers markdown files, chunks by heading, and manages the extraction
pipeline. The actual entity/relation extraction is performed by Claude
(the LLM) during a /kg-rebuild docs session.

This module provides:
  - File discovery and chunking
  - Checkpoint management (resume across sessions)
  - Entity canonicalization and deduplication
  - Community detection via networkx Louvain
  - Output assembly into docs_graph.json

Usage:
    # As a library (called by Claude during extraction session):
    from tools.kg.extractors.docs import DocsExtractor
    extractor = DocsExtractor()
    extractor.discover_files()
    extractor.get_next_unprocessed()  # returns chunk to extract
    extractor.save_extraction(file, entities, relations)  # saves checkpoint
    extractor.finalize()  # merges, deduplicates, community detection, output

    # Standalone (assemble from existing checkpoints):
    python tools/kg/extractors/docs.py --finalize
"""

import json
import logging
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
KG_OUT = PROJECT_ROOT / "tools" / "kg" / "out"
CHECKPOINT_DIR = KG_OUT / "docs_checkpoints"

MD_DIRS = [
    PROJECT_ROOT / "src" / "dynamat",
    PROJECT_ROOT / "improvements",
]

EXCLUDE_DIRS = {"__pycache__", ".git", "ref", "graphify-out"}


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


def _canonicalize_id(name: str) -> str:
    """Canonical entity ID: lowercase, underscores, no special chars."""
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9_]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


class MarkdownChunker:
    """Split a markdown file into sections by H1/H2/H3 headings."""

    def chunk(self, filepath: Path) -> List[Dict[str, Any]]:
        try:
            text = filepath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            return []

        lines = text.split("\n")
        chunks = []
        current_heading = "Introduction"
        current_level = 0
        current_lines: List[str] = []
        start_line = 1

        for i, line in enumerate(lines):
            heading_match = re.match(r"^(#{1,3})\s+(.+)", line)
            if heading_match:
                if current_lines:
                    content = "\n".join(current_lines).strip()
                    if len(content) > 50:
                        chunks.append({
                            "heading": current_heading,
                            "level": current_level,
                            "content": content,
                            "line_range": [start_line, i],
                        })
                current_heading = heading_match.group(2).strip()
                current_level = len(heading_match.group(1))
                current_lines = []
                start_line = i + 1
            else:
                current_lines.append(line)

        if current_lines:
            content = "\n".join(current_lines).strip()
            if len(content) > 50:
                chunks.append({
                    "heading": current_heading,
                    "level": current_level,
                    "content": content,
                    "line_range": [start_line, len(lines)],
                })

        return chunks


class DocsExtractor:
    """Manages the docs extraction pipeline."""

    def __init__(self):
        self.chunker = MarkdownChunker()
        self.files: List[Path] = []
        self.all_entities: List[Dict[str, Any]] = []
        self.all_relations: List[Dict[str, Any]] = []
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    def discover_files(self) -> List[Dict[str, Any]]:
        """Find all markdown files in scope."""
        self.files = []
        for md_dir in MD_DIRS:
            if not md_dir.exists():
                continue
            for md_file in sorted(md_dir.rglob("*.md")):
                if any(ex in md_file.parts for ex in EXCLUDE_DIRS):
                    continue
                self.files.append(md_file)

        summary = []
        for f in self.files:
            rel = _rel_path(f)
            chunks = self.chunker.chunk(f)
            processed = self._is_processed(rel)
            summary.append({
                "file": rel,
                "chunks": len(chunks),
                "lines": sum(1 for _ in f.read_text(encoding="utf-8").split("\n")),
                "processed": processed,
            })

        return summary

    def get_file_chunks(self, filepath: str) -> List[Dict[str, Any]]:
        """Get chunks for a specific file."""
        full_path = PROJECT_ROOT / filepath
        return self.chunker.chunk(full_path)

    def get_next_unprocessed(self) -> Optional[str]:
        """Return the next file that hasn't been checkpointed."""
        for f in self.files:
            rel = _rel_path(f)
            if not self._is_processed(rel):
                return rel
        return None

    def save_extraction(self, filepath: str, entities: List[Dict], relations: List[Dict]):
        """Save extraction results for one file (checkpoint)."""
        checkpoint = {
            "file": filepath,
            "extracted_at": datetime.now(timezone.utc).isoformat(),
            "entities": entities,
            "relations": relations,
        }
        safe_name = filepath.replace("/", "_").replace("\\", "_").replace(".md", ".json")
        checkpoint_path = CHECKPOINT_DIR / safe_name
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False)
        logger.info(f"Checkpoint saved: {checkpoint_path.name} ({len(entities)}e, {len(relations)}r)")

    def _is_processed(self, filepath: str) -> bool:
        safe_name = filepath.replace("/", "_").replace("\\", "_").replace(".md", ".json")
        return (CHECKPOINT_DIR / safe_name).exists()

    def load_all_checkpoints(self) -> Tuple[List[Dict], List[Dict]]:
        """Load all checkpoint files and merge."""
        all_entities = []
        all_relations = []
        for cp_file in sorted(CHECKPOINT_DIR.glob("*.json")):
            with open(cp_file, "r", encoding="utf-8") as f:
                cp = json.load(f)
            all_entities.extend(cp.get("entities", []))
            all_relations.extend(cp.get("relations", []))
        return all_entities, all_relations

    def deduplicate_entities(self, entities: List[Dict]) -> List[Dict]:
        """Merge duplicate entities by canonical ID."""
        by_id: Dict[str, Dict] = {}
        for e in entities:
            cid = _canonicalize_id(e.get("label", e.get("id", "")))
            if cid not in by_id:
                e["id"] = f"doc:entity:{cid}"
                by_id[cid] = e
            else:
                existing = by_id[cid]
                if len(e.get("description", "")) > len(existing.get("description", "")):
                    existing["description"] = e["description"]
                for key in ("source_file", "section"):
                    if e.get(key) and not existing.get(key):
                        existing[key] = e[key]
        return list(by_id.values())

    def detect_communities(self, entities: List[Dict], relations: List[Dict]) -> List[Dict]:
        """Run Louvain community detection over entity graph."""
        try:
            import networkx as nx
            from networkx.algorithms.community import louvain_communities
        except ImportError:
            logger.warning("networkx not available, skipping community detection")
            return []

        G = nx.Graph()
        entity_ids = {e["id"] for e in entities}
        for e in entities:
            G.add_node(e["id"])
        for r in relations:
            src = f"doc:entity:{_canonicalize_id(r.get('source', ''))}"
            tgt = f"doc:entity:{_canonicalize_id(r.get('target', ''))}"
            if src in entity_ids and tgt in entity_ids:
                G.add_edge(src, tgt)

        if len(G.nodes) < 3:
            return []

        communities = louvain_communities(G, seed=42)

        community_nodes = []
        entity_by_id = {e["id"]: e for e in entities}
        for i, members in enumerate(sorted(communities, key=len, reverse=True)):
            member_labels = [entity_by_id[m].get("label", m) for m in members if m in entity_by_id]
            community_nodes.append({
                "id": f"doc:community:{i}",
                "label": f"Community {i}",
                "node_type": "community",
                "description": "",
                "member_count": len(members),
                "members": list(members),
                "member_labels": member_labels[:20],
            })

            for member in members:
                if member in entity_by_id:
                    entity_by_id[member]["community"] = i

        return community_nodes

    def finalize(self) -> Dict[str, Any]:
        """Merge all checkpoints, deduplicate, detect communities, write output."""
        entities, relations = self.load_all_checkpoints()
        logger.info(f"Loaded {len(entities)} raw entities, {len(relations)} raw relations")

        entities = self.deduplicate_entities(entities)
        logger.info(f"After dedup: {len(entities)} unique entities")

        communities = self.detect_communities(entities, relations)
        all_nodes = entities + communities

        edges = []
        entity_ids = {e["id"] for e in entities}
        for r in relations:
            src = f"doc:entity:{_canonicalize_id(r.get('source', ''))}"
            tgt = f"doc:entity:{_canonicalize_id(r.get('target', ''))}"
            if src in entity_ids and tgt in entity_ids:
                edges.append({
                    "source": src,
                    "target": tgt,
                    "relation": r.get("relation", "related_to"),
                    "confidence": "EXTRACTED",
                    "source_file": r.get("source_file", ""),
                    "source_location": r.get("section", ""),
                })

        graph_data = {
            "schema_version": "1.0",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "extractor": "docs_claude",
            "nodes": all_nodes,
            "edges": edges,
        }

        output_path = KG_OUT / "docs_graph.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Written to {output_path}: {len(all_nodes)} nodes, {len(edges)} edges")
        return graph_data


def main():
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")

    extractor = DocsExtractor()

    if "--finalize" in sys.argv:
        data = extractor.finalize()
        print(f"Docs graph: {len(data['nodes'])} nodes, {len(data['edges'])} edges")
        return

    summary = extractor.discover_files()
    processed = sum(1 for s in summary if s["processed"])
    total = len(summary)
    print(f"\nDocs corpus: {total} files, {processed} already processed")
    for s in summary:
        status = "DONE" if s["processed"] else "TODO"
        print(f"  [{status}] {s['file']:60} {s['lines']:5} lines  {s['chunks']:2} chunks")


if __name__ == "__main__":
    main()
