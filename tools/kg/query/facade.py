"""
Cross-graph query facade.

Loads all layer JSONs (ontology, bridge, code, docs) and provides
unified query methods that join across them.

Usage:
    from tools.kg.query.facade import KGQuery
    kg = KGQuery()
    kg.who_uses_uri("dyn:hasOriginalLength")
    kg.what_is("dyn:Specimen")
"""

import json
import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
KG_OUT = PROJECT_ROOT / "tools" / "kg" / "out"

PREFIX_TO_NS = {
    "dyn:": "https://dynamat.utep.edu/ontology#",
    "gui:": "https://dynamat.utep.edu/ontology/gui#",
    "qudt:": "http://qudt.org/schema/qudt/",
    "unit:": "http://qudt.org/vocab/unit/",
    "qkdv:": "http://qudt.org/vocab/quantitykind/",
    "sh:": "http://www.w3.org/ns/shacl#",
    "owl:": "http://www.w3.org/2002/07/owl#",
    "rdfs:": "http://www.w3.org/2000/01/rdf-schema#",
    "rdf:": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xsd:": "http://www.w3.org/2001/XMLSchema#",
    "dc:": "http://purl.org/dc/terms/",
    "prov:": "http://www.w3.org/ns/prov#",
    "dqv:": "http://www.w3.org/ns/dqv#",
}

NS_TO_PREFIX = {v: k for k, v in PREFIX_TO_NS.items()}


def expand_uri(uri: str) -> str:
    for prefix, ns in PREFIX_TO_NS.items():
        if uri.startswith(prefix):
            return ns + uri[len(prefix):]
    return uri


def shorten_uri(uri: str) -> str:
    for ns, prefix in NS_TO_PREFIX.items():
        if uri.startswith(ns):
            return prefix + uri[len(ns):]
    return uri


def _get_current_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()[:12]
    except Exception:
        return "unknown"


def _load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class KGQuery:
    def __init__(self, kg_dir: Optional[Path] = None):
        self._dir = kg_dir or KG_OUT
        self._ontology: Optional[Dict] = None
        self._bridge: Optional[Dict] = None
        self._code: Optional[Dict] = None
        self._docs: Optional[Dict] = None
        self._manifest: Optional[Dict] = None
        self._staleness_warning: Optional[str] = None
        self._load()

    def _load(self):
        self._ontology = _load_json(self._dir / "ontology_graph.json")
        self._bridge = _load_json(self._dir / "bridge_edges.json")
        self._code = _load_json(self._dir / "code_graph.json")
        self._docs = _load_json(self._dir / "docs_graph.json")
        self._manifest = _load_json(self._dir / "manifest.json")

        layers = []
        if self._ontology:
            layers.append(f"ontology({len(self._ontology.get('nodes', []))}n)")
        if self._bridge:
            layers.append(f"bridge({len(self._bridge.get('edges', []))}e)")
        if self._code:
            layers.append(f"code({len(self._code.get('nodes', []))}n)")
        if self._docs:
            layers.append(f"docs({len(self._docs.get('nodes', []))}n)")
        logger.info(f"KGQuery loaded: {', '.join(layers) or 'no layers'}")

        self._check_staleness()

    def _check_staleness(self):
        current_sha = _get_current_git_sha()
        graph_shas = set()
        for layer in [self._ontology, self._bridge, self._code, self._docs]:
            if layer and layer.get("git_sha"):
                graph_shas.add(layer["git_sha"])

        if graph_shas and current_sha != "unknown":
            if not any(current_sha.startswith(s) or s.startswith(current_sha) for s in graph_shas):
                self._staleness_warning = (
                    f"[stale: graph built at {graph_shas}, HEAD is {current_sha}]"
                )
                logger.warning(self._staleness_warning)

    def _ont_nodes(self) -> List[Dict]:
        return self._ontology.get("nodes", []) if self._ontology else []

    def _ont_edges(self) -> List[Dict]:
        return self._ontology.get("edges", []) if self._ontology else []

    def _bridge_edges(self) -> List[Dict]:
        return self._bridge.get("edges", []) if self._bridge else []

    # ------------------------------------------------------------------
    # who_uses_uri — the primary cross-graph query
    # ------------------------------------------------------------------
    def who_uses_uri(self, uri: str) -> Dict[str, Any]:
        full_uri = expand_uri(uri)
        result: Dict[str, Any] = {"uri": full_uri, "prefixed": shorten_uri(full_uri)}

        if self._staleness_warning:
            result["warning"] = self._staleness_warning

        ont_node = next((n for n in self._ont_nodes() if n["id"] == full_uri), None)
        if ont_node:
            result["ontology_definition"] = {
                "node_type": ont_node.get("node_type"),
                "label": ont_node.get("label"),
                "description": ont_node.get("description"),
                "domain": shorten_uri(ont_node["domain"]) if ont_node.get("domain") else None,
                "range": shorten_uri(ont_node["range"]) if ont_node.get("range") else None,
                "gui_annotations": ont_node.get("gui_annotations"),
                "measurement": ont_node.get("measurement"),
            }

        code_refs = []
        for e in self._bridge_edges():
            if e["target"] == full_uri:
                code_refs.append({
                    "file": e["source_file"],
                    "line": e["source_location"],
                    "prefixed": e.get("prefixed", shorten_uri(full_uri)),
                })
        result["code_references"] = code_refs
        result["code_reference_count"] = len(code_refs)

        ont_edges = []
        for e in self._ont_edges():
            if e["source"] == full_uri or e["target"] == full_uri:
                ont_edges.append({
                    "source": shorten_uri(e["source"]),
                    "target": shorten_uri(e["target"]),
                    "relation": e["relation"],
                })
        result["ontology_edges"] = ont_edges

        return result

    # ------------------------------------------------------------------
    # what_is — unified view of a class or concept
    # ------------------------------------------------------------------
    def what_is(self, uri: str) -> Dict[str, Any]:
        full_uri = expand_uri(uri)
        result: Dict[str, Any] = {"uri": full_uri, "prefixed": shorten_uri(full_uri)}

        if self._staleness_warning:
            result["warning"] = self._staleness_warning

        ont_node = next((n for n in self._ont_nodes() if n["id"] == full_uri), None)
        if ont_node:
            result["definition"] = ont_node

        if ont_node and ont_node.get("node_type") == "class":
            props = []
            for e in self._ont_edges():
                if e["target"] == full_uri and e["relation"] == "has_domain":
                    prop_node = next(
                        (n for n in self._ont_nodes() if n["id"] == e["source"]),
                        None,
                    )
                    if prop_node:
                        props.append({
                            "uri": shorten_uri(prop_node["id"]),
                            "label": prop_node.get("label"),
                            "node_type": prop_node.get("node_type"),
                            "gui_annotations": prop_node.get("gui_annotations"),
                            "measurement": prop_node.get("measurement"),
                        })
            result["properties"] = props
            result["property_count"] = len(props)

            shapes = []
            for e in self._ont_edges():
                if e["target"] == full_uri and e["relation"] == "shape_targets":
                    shape_node = next(
                        (n for n in self._ont_nodes() if n["id"] == e["source"]),
                        None,
                    )
                    if shape_node:
                        shapes.append({
                            "uri": shorten_uri(shape_node["id"]),
                            "label": shape_node.get("label"),
                            "constraints": shape_node.get("shape_constraints", []),
                        })
            result["shapes"] = shapes

            subclasses = [
                shorten_uri(e["source"])
                for e in self._ont_edges()
                if e["target"] == full_uri and e["relation"] == "subclass_of"
            ]
            result["subclasses"] = subclasses

            individuals = [
                {"uri": shorten_uri(e["source"]),
                 "label": next(
                     (n.get("label") for n in self._ont_nodes() if n["id"] == e["source"]),
                     "",
                 )}
                for e in self._ont_edges()
                if e["target"] == full_uri and e["relation"] == "type_of"
            ]
            result["individuals"] = individuals

        code_refs = [
            {"file": e["source_file"], "line": e["source_location"]}
            for e in self._bridge_edges()
            if e["target"] == full_uri
        ]
        result["code_references"] = code_refs

        return result

    # ------------------------------------------------------------------
    # workflow — pipeline participants (from ontology edges + docs)
    # ------------------------------------------------------------------
    def workflow(self, name: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {"query": name, "participants": []}

        if self._staleness_warning:
            result["warning"] = self._staleness_warning

        name_lower = name.lower()
        for node in self._ont_nodes():
            label = (node.get("label") or "").lower()
            desc = (node.get("description") or "").lower()
            if name_lower in label or name_lower in desc:
                result["participants"].append({
                    "uri": shorten_uri(node["id"]),
                    "label": node.get("label"),
                    "node_type": node.get("node_type"),
                })

        return result

    # ------------------------------------------------------------------
    # search — fuzzy text search across all layers
    # ------------------------------------------------------------------
    def search(self, term: str, limit: int = 20) -> Dict[str, Any]:
        term_lower = term.lower()
        result: Dict[str, Any] = {"query": term, "matches": []}

        if self._staleness_warning:
            result["warning"] = self._staleness_warning

        for layer_name, layer in [
            ("ontology", self._ontology),
            ("code", self._code),
            ("docs", self._docs),
        ]:
            if not layer:
                continue
            for node in layer.get("nodes", []):
                label = (node.get("label") or "").lower()
                desc = (node.get("description") or node.get("docstring") or "").lower()
                nid = (node.get("id") or "").lower()
                if term_lower in label or term_lower in desc or term_lower in nid:
                    result["matches"].append({
                        "layer": layer_name,
                        "id": shorten_uri(node.get("id", "")),
                        "label": node.get("label"),
                        "node_type": node.get("node_type"),
                        "source_file": node.get("source_file", ""),
                    })

        result["matches"] = result["matches"][:limit]
        result["match_count"] = len(result["matches"])
        return result

    # ------------------------------------------------------------------
    # callers — who calls/references a code symbol (SCIP layer)
    # ------------------------------------------------------------------
    def callers(self, symbol_name: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {"query": symbol_name, "definitions": [], "references": []}

        if self._staleness_warning:
            result["warning"] = self._staleness_warning

        if not self._code:
            result["error"] = "code_graph.json not loaded"
            return result

        name_lower = symbol_name.lower()
        target_ids = []
        for node in self._code.get("nodes", []):
            label = (node.get("label") or "").lower()
            if name_lower == label or name_lower in label:
                target_ids.append(node["id"])
                result["definitions"].append({
                    "id": node["id"],
                    "label": node.get("label"),
                    "node_type": node.get("node_type"),
                    "source_file": node.get("source_file"),
                    "line": node.get("line"),
                })

        target_set = set(target_ids)
        for edge in self._code.get("edges", []):
            if edge.get("target") in target_set:
                result["references"].append({
                    "file": edge.get("source_file"),
                    "line": edge.get("source_location"),
                    "relation": edge.get("relation"),
                })

        result["reference_count"] = len(result["references"])
        return result

    # ------------------------------------------------------------------
    # properties — list properties for an ontology class
    # ------------------------------------------------------------------
    def properties(self, class_uri: str) -> Dict[str, Any]:
        full_uri = expand_uri(class_uri)
        result: Dict[str, Any] = {"uri": full_uri, "prefixed": shorten_uri(full_uri), "properties": []}

        if self._staleness_warning:
            result["warning"] = self._staleness_warning

        for e in self._ont_edges():
            if e["target"] == full_uri and e["relation"] == "has_domain":
                prop_node = next(
                    (n for n in self._ont_nodes() if n["id"] == e["source"]),
                    None,
                )
                if prop_node:
                    entry: Dict[str, Any] = {
                        "uri": shorten_uri(prop_node["id"]),
                        "label": prop_node.get("label"),
                        "type": prop_node.get("node_type"),
                        "range": shorten_uri(prop_node["range"]) if prop_node.get("range") else None,
                    }
                    if prop_node.get("gui_annotations"):
                        gui = prop_node["gui_annotations"]
                        entry["group"] = gui.get("form_group")
                        entry["display"] = gui.get("display_name")
                    if prop_node.get("measurement"):
                        entry["unit"] = prop_node["measurement"].get("default_unit")
                    result["properties"].append(entry)

        result["properties"].sort(key=lambda p: (p.get("group", ""), p.get("display", "")))
        result["count"] = len(result["properties"])
        return result

    # ------------------------------------------------------------------
    # summary — quick stats about loaded layers
    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        s: Dict[str, Any] = {}
        if self._staleness_warning:
            s["warning"] = self._staleness_warning
        if self._ontology:
            s["ontology"] = {
                "nodes": len(self._ontology.get("nodes", [])),
                "edges": len(self._ontology.get("edges", [])),
                "git_sha": self._ontology.get("git_sha"),
                "built_at": self._ontology.get("built_at"),
            }
        if self._bridge:
            s["bridge"] = {
                "edges": len(self._bridge.get("edges", [])),
                "files_scanned": self._bridge.get("source_files_scanned"),
                "git_sha": self._bridge.get("git_sha"),
            }
        if self._code:
            s["code"] = {
                "nodes": len(self._code.get("nodes", [])),
                "edges": len(self._code.get("edges", [])),
            }
        if self._docs:
            s["docs"] = {
                "nodes": len(self._docs.get("nodes", [])),
                "edges": len(self._docs.get("edges", [])),
            }
        return s
