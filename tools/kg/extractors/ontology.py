"""
Ontology knowledge graph extractor.

Uses OntologyManager + direct SPARQL to extract classes, properties,
shapes, and individuals into ontology_graph.json.

Usage:
    python tools/kg/extractors/ontology.py
"""

import json
import logging
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any

from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DYN_NS = "https://dynamat.utep.edu/ontology#"
GUI_NS = "https://dynamat.utep.edu/ontology/gui#"

NAMESPACE_PREFIXES = {
    DYN_NS: "dyn:",
    GUI_NS: "gui:",
    "http://qudt.org/schema/qudt/": "qudt:",
    "http://qudt.org/vocab/unit/": "unit:",
    "http://qudt.org/vocab/quantitykind/": "qkdv:",
    "http://www.w3.org/ns/shacl#": "sh:",
    "http://www.w3.org/2002/07/owl#": "owl:",
    "http://www.w3.org/2000/01/rdf-schema#": "rdfs:",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#": "rdf:",
    "http://www.w3.org/2001/XMLSchema#": "xsd:",
    "http://purl.org/dc/terms/": "dc:",
    "http://www.w3.org/ns/prov#": "prov:",
    "http://www.w3.org/ns/dqv#": "dqv:",
}


def shorten_uri(uri: str) -> str:
    for ns, prefix in NAMESPACE_PREFIXES.items():
        if uri.startswith(ns):
            return prefix + uri[len(ns):]
    return uri


def local_name(uri: str) -> str:
    if "#" in uri:
        return uri.split("#")[-1]
    return uri.rsplit("/", 1)[-1]


def get_git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT,
        )
        return result.stdout.strip()[:12]
    except Exception:
        return "unknown"


class OntologyExtractor:
    def __init__(self):
        self.mgr = OntologyManager()
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self._node_ids: set = set()

    def _add_node(self, node: Dict[str, Any]):
        if node["id"] not in self._node_ids:
            self.nodes.append(node)
            self._node_ids.add(node["id"])

    def _add_edge(self, source: str, target: str, relation: str,
                  source_file: str = "", source_location: str = ""):
        self.edges.append({
            "source": source,
            "target": target,
            "relation": relation,
            "confidence": "EXTRACTED",
            "source_file": source_file,
            "source_location": source_location,
        })

    def extract_classes(self):
        classes = self.mgr.domain_queries.get_all_classes()
        logger.info(f"Found {len(classes)} classes")

        for class_uri in classes:
            node = {
                "id": class_uri,
                "prefixed": shorten_uri(class_uri),
                "label": local_name(class_uri),
                "node_type": "class",
                "description": "",
                "parent_classes": [],
            }
            try:
                meta = self.mgr.gui_schema_builder.get_class_metadata_for_form(class_uri)
                node["label"] = meta.label or node["label"]
                node["description"] = meta.description or ""
                node["parent_classes"] = meta.parent_classes or []
            except Exception:
                pass

            self._add_node(node)

        hierarchy = self.mgr.domain_queries.get_class_hierarchy()
        for parent, children in hierarchy.items():
            for child in children:
                self._add_edge(child, parent, "subclass_of")

    def extract_properties(self):
        query = """
        SELECT DISTINCT ?prop ?type ?domain ?range ?comment ?label
        WHERE {
            ?prop rdf:type ?type .
            FILTER(?type IN (owl:ObjectProperty, owl:DatatypeProperty, owl:FunctionalProperty))
            FILTER(STRSTARTS(STR(?prop), STR(dyn:)) || STRSTARTS(STR(?prop), STR(gui:)))
            OPTIONAL { ?prop rdfs:domain ?domain . }
            OPTIONAL { ?prop rdfs:range ?range . }
            OPTIONAL { ?prop rdfs:comment ?comment . }
            OPTIONAL { ?prop rdfs:label ?label . }
        }
        ORDER BY ?prop
        """
        results = self.mgr.sparql_executor.execute_query(query)
        logger.info(f"Found {len(results)} property results")

        gui_meta_map = self._build_gui_metadata_map()

        seen = set()
        for result in results:
            prop_uri = result["prop"]
            if prop_uri in seen:
                continue
            seen.add(prop_uri)

            type_str = result.get("type", "")
            if "DatatypeProperty" in type_str:
                node_type = "datatype_property"
            elif "FunctionalProperty" in type_str:
                node_type = "functional_property"
            else:
                node_type = "object_property"

            node: Dict[str, Any] = {
                "id": prop_uri,
                "prefixed": shorten_uri(prop_uri),
                "label": result.get("label") or local_name(prop_uri),
                "node_type": node_type,
                "description": result.get("comment", ""),
                "domain": result.get("domain", ""),
                "range": result.get("range", ""),
                "is_functional": "FunctionalProperty" in type_str,
            }

            gui = gui_meta_map.get(prop_uri)
            if gui:
                node["gui_annotations"] = {
                    "display_name": gui.display_name,
                    "form_group": gui.form_group,
                    "display_order": gui.display_order,
                    "group_order": gui.group_order,
                    "widget_type": gui.widget_type,
                }
                node["is_required"] = gui.is_required
                node["data_type"] = gui.data_type
                if gui.valid_values:
                    node["valid_values"] = gui.valid_values
                if gui.is_measurement_property:
                    node["measurement"] = {
                        "quantity_kind": gui.quantity_kind or "",
                        "default_unit": gui.default_unit or "",
                    }
                    if gui.compatible_units:
                        node["measurement"]["compatible_units"] = [
                            {"uri": u.uri, "symbol": u.symbol, "label": u.name}
                            for u in gui.compatible_units
                        ]

            self._add_node(node)

            if result.get("domain"):
                self._add_edge(prop_uri, result["domain"], "has_domain")
            if result.get("range"):
                self._add_edge(prop_uri, result["range"], "has_range")

        self._extract_measurement_edges()

    def _extract_measurement_edges(self):
        query = """
        SELECT ?prop ?qk ?unitStr WHERE {
            ?prop rdf:type ?type .
            FILTER(?type IN (owl:ObjectProperty, owl:DatatypeProperty, owl:FunctionalProperty))
            FILTER(STRSTARTS(STR(?prop), STR(dyn:)))
            OPTIONAL { ?prop qudt:hasQuantityKind ?qk . }
            OPTIONAL { ?prop dyn:hasUnit ?unitStr . }
            FILTER(BOUND(?qk) || BOUND(?unitStr))
        }
        """
        results = self.mgr.sparql_executor.execute_query(query)
        for r in results:
            if r.get("qk"):
                self._add_edge(r["prop"], r["qk"], "has_quantity_kind")
            if r.get("unitStr"):
                self._add_edge(r["prop"], str(r["unitStr"]), "has_default_unit")

    def _build_gui_metadata_map(self) -> Dict[str, Any]:
        meta_map: Dict[str, Any] = {}
        for class_uri in self.mgr.domain_queries.get_all_classes():
            try:
                class_meta = self.mgr.gui_schema_builder.get_class_metadata_for_form(class_uri)
                for prop in class_meta.properties:
                    if prop.uri not in meta_map:
                        meta_map[prop.uri] = prop
            except Exception:
                continue
        return meta_map

    def extract_shapes(self):
        query = """
        SELECT ?shape ?target ?comment WHERE {
            ?shape rdf:type sh:NodeShape .
            OPTIONAL { ?shape sh:targetClass ?target . }
            OPTIONAL { ?shape rdfs:comment ?comment . }
        }
        """
        results = self.mgr.sparql_executor.execute_query(query)
        logger.info(f"Found {len(results)} SHACL shapes")

        for result in results:
            shape_uri = result["shape"]
            node: Dict[str, Any] = {
                "id": shape_uri,
                "prefixed": shorten_uri(shape_uri),
                "label": local_name(shape_uri),
                "node_type": "shape",
                "description": result.get("comment", ""),
                "shape_target": result.get("target", ""),
                "shape_constraints": self._get_shape_constraints(shape_uri),
            }
            self._add_node(node)

            if result.get("target"):
                self._add_edge(shape_uri, result["target"], "shape_targets")

    def _get_shape_constraints(self, shape_uri: str) -> List[Dict]:
        query = """
        SELECT ?path ?min ?max ?datatype ?class ?pattern ?message WHERE {{
            <{shape}> sh:property ?prop .
            ?prop sh:path ?path .
            OPTIONAL {{ ?prop sh:minCount ?min . }}
            OPTIONAL {{ ?prop sh:maxCount ?max . }}
            OPTIONAL {{ ?prop sh:datatype ?datatype . }}
            OPTIONAL {{ ?prop sh:class ?class . }}
            OPTIONAL {{ ?prop sh:pattern ?pattern . }}
            OPTIONAL {{ ?prop sh:message ?message . }}
        }}
        """.format(shape=shape_uri)

        try:
            results = self.mgr.sparql_executor.execute_query(query)
        except Exception:
            return []

        constraints = []
        for r in results:
            c: Dict[str, Any] = {"path": shorten_uri(r.get("path", ""))}
            if r.get("min"):
                c["min_count"] = int(r["min"])
            if r.get("max"):
                c["max_count"] = int(r["max"])
            if r.get("datatype"):
                c["datatype"] = shorten_uri(r["datatype"])
            if r.get("class"):
                c["class"] = shorten_uri(r["class"])
            if r.get("pattern"):
                c["pattern"] = r["pattern"]
            if r.get("message"):
                c["message"] = r["message"]
            constraints.append(c)

            self._add_edge(shape_uri, r["path"], "shape_constrains")

        return constraints

    def extract_individuals(self):
        query = """
        SELECT ?ind ?type ?label ?comment WHERE {
            ?ind rdf:type ?type .
            ?type rdf:type owl:Class .
            FILTER(STRSTARTS(STR(?ind), STR(dyn:)))
            OPTIONAL { ?ind rdfs:label ?label . }
            OPTIONAL { ?ind rdfs:comment ?comment . }
        }
        ORDER BY ?ind
        """
        results = self.mgr.sparql_executor.execute_query(query)
        logger.info(f"Found {len(results)} individual results")

        ind_data: Dict[str, Dict[str, Any]] = {}
        for r in results:
            uri = r["ind"]
            if uri not in ind_data:
                ind_data[uri] = {
                    "id": uri,
                    "prefixed": shorten_uri(uri),
                    "label": r.get("label", local_name(uri)),
                    "node_type": "individual",
                    "description": r.get("comment", ""),
                    "rdf_types": [],
                }
            rdf_type = r.get("type")
            if rdf_type and rdf_type not in ind_data[uri]["rdf_types"]:
                ind_data[uri]["rdf_types"].append(rdf_type)

        for ind in ind_data.values():
            self._add_node(ind)
            for rdf_type in ind.get("rdf_types", []):
                self._add_edge(ind["id"], rdf_type, "type_of")

        logger.info(f"Extracted {len(ind_data)} unique individuals")

    def extract(self, output_dir: Path) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Starting ontology extraction...")
        self.extract_classes()
        self.extract_properties()
        self.extract_shapes()
        self.extract_individuals()

        graph_data = {
            "schema_version": "1.0",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "git_sha": get_git_sha(),
            "extractor": "ontology",
            "nodes": self.nodes,
            "edges": self.edges,
        }

        output_path = output_dir / "ontology_graph.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Written to {output_path}: {len(self.nodes)} nodes, {len(self.edges)} edges")
        return graph_data


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s - %(name)s - %(message)s",
    )

    output_dir = PROJECT_ROOT / "tools" / "kg" / "out"
    extractor = OntologyExtractor()
    data = extractor.extract(output_dir)

    print(f"\nOntology graph: {len(data['nodes'])} nodes, {len(data['edges'])} edges")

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
