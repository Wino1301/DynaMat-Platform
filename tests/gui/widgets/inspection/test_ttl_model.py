"""Unit tests for dynamat.gui.widgets.inspection.ttl_model.

Pins the pure (Qt-free) graph -> subject-tree transformation that drives the
TTL Inspect tab. Builds small synthetic rdflib graphs by hand: a foreground
"specimen file" plus a backdrop "ontology" graph standing in for the
in-memory TBox + individuals.

Validates that:
- A named subject becomes a SubjectNode carrying its rdf:type local name and
  predicate rows sorted with rdf:type first.
- A URI object resolves its rdfs:label + type from the backdrop (not just the
  foreground) and exposes the full URI for navigation.
- A QuantityValue blank node flattens inline as child predicate rows rather
  than surfacing as its own top-level subject.
- A repeated predicate collects both objects under one PropertyNode.
- URIs shorten to prefixed form; backlinks invert the foreground.
"""

from __future__ import annotations

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from dynamat.gui.widgets.inspection.ttl_model import (
    build_backlinks,
    build_subject_tree,
)
from dynamat.ontology.core.namespace_manager import NamespaceManager

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")


@pytest.fixture
def nsmgr() -> NamespaceManager:
    return NamespaceManager()


@pytest.fixture
def backdrop() -> Graph:
    """Stand-in for the in-memory ontology: defines dyn:A356 elsewhere."""
    g = Graph()
    g.add((DYN.A356, RDF.type, DYN.Material))
    g.add((DYN.A356, RDFS.label, Literal("A356 cast alloy")))
    return g


@pytest.fixture
def specimen_graph() -> Graph:
    """A minimal specimen file: type, a material ref, and one QV measurement."""
    g = Graph()
    spec = DYN.DYNML_A356_0001
    g.add((spec, RDF.type, DYN.Specimen))
    g.add((spec, DYN.hasMaterial, DYN.A356))

    qv = BNode()
    g.add((spec, DYN.hasOriginalLength, qv))
    g.add((qv, RDF.type, QUDT.QuantityValue))
    g.add((qv, QUDT.numericValue, Literal(10.0, datatype=XSD.double)))
    g.add((qv, QUDT.unit, UNIT.MilliM))
    return g


def _subject(nodes, local: str):
    return next(n for n in nodes if n.subject_uri.endswith(local))


def _prop(node, local: str):
    return next(p for p in node.properties if p.predicate_uri.endswith(local))


class TestBuildSubjectTree:

    def test_named_subject_header(self, specimen_graph, backdrop, nsmgr):
        nodes = build_subject_tree(specimen_graph, backdrop, nsmgr)
        spec = _subject(nodes, "DYNML_A356_0001")
        assert spec.subject_display == "dyn:DYNML_A356_0001"
        assert spec.type_label == "Specimen"
        assert spec.is_bnode is False

    def test_rdf_type_sorts_first(self, specimen_graph, backdrop, nsmgr):
        nodes = build_subject_tree(specimen_graph, backdrop, nsmgr)
        spec = _subject(nodes, "DYNML_A356_0001")
        assert spec.properties[0].predicate_uri == str(RDF.type)

    def test_uri_object_resolves_label_and_type_from_backdrop(
        self, specimen_graph, backdrop, nsmgr
    ):
        nodes = build_subject_tree(specimen_graph, backdrop, nsmgr)
        spec = _subject(nodes, "DYNML_A356_0001")
        material = _prop(spec, "hasMaterial").objects[0]
        assert material.kind == "uri"
        assert material.uri == str(DYN.A356)
        assert material.display == "dyn:A356"
        assert material.label == "A356 cast alloy"
        assert material.type_label == "Material"

    def test_quantity_value_flattens_inline(self, specimen_graph, backdrop, nsmgr):
        nodes = build_subject_tree(specimen_graph, backdrop, nsmgr)
        # The QV bnode must NOT be its own top-level subject.
        assert all(not n.is_bnode for n in nodes)
        spec = _subject(nodes, "DYNML_A356_0001")
        length = _prop(spec, "hasOriginalLength").objects[0]
        assert length.kind == "bnode"
        child_preds = {c.predicate_display for c in length.children}
        assert "qudt:numericValue" in child_preds
        assert "qudt:unit" in child_preds

    def test_quantity_value_numeric_child(self, specimen_graph, backdrop, nsmgr):
        nodes = build_subject_tree(specimen_graph, backdrop, nsmgr)
        spec = _subject(nodes, "DYNML_A356_0001")
        length = _prop(spec, "hasOriginalLength").objects[0]
        numeric = next(c for c in length.children if c.predicate_display == "qudt:numericValue")
        obj = numeric.objects[0]
        assert obj.kind == "literal"
        assert obj.display.startswith("10")
        assert obj.datatype == "double"

    def test_repeated_predicate_collects_objects(self, backdrop, nsmgr):
        g = Graph()
        spec = DYN.DYNML_A356_0002
        g.add((spec, RDF.type, DYN.Specimen))
        g.add((spec, DYN.hasManufacturingMethod, DYN.Casting))
        g.add((spec, DYN.hasManufacturingMethod, DYN.HeatTreatment))
        nodes = build_subject_tree(g, backdrop, nsmgr)
        spec_node = _subject(nodes, "DYNML_A356_0002")
        methods = _prop(spec_node, "hasManufacturingMethod")
        assert len(methods.objects) == 2

    def test_empty_backdrop_leaves_label_none(self, specimen_graph, nsmgr):
        nodes = build_subject_tree(specimen_graph, Graph(), nsmgr)
        spec = _subject(nodes, "DYNML_A356_0001")
        material = _prop(spec, "hasMaterial").objects[0]
        assert material.uri == str(DYN.A356)
        assert material.label is None  # not resolvable without the backdrop


class TestBuildBacklinks:

    def test_inverse_index_finds_referrer(self, specimen_graph, nsmgr):
        links = build_backlinks(specimen_graph, nsmgr)
        assert str(DYN.A356) in links
        assert ("dyn:DYNML_A356_0001", "dyn:hasMaterial") in links[str(DYN.A356)]

    def test_literal_objects_excluded(self, specimen_graph, nsmgr):
        links = build_backlinks(specimen_graph, nsmgr)
        # numericValue's literal is not a navigable referent.
        assert all("numericValue" not in pred for refs in links.values() for _, pred in refs)
