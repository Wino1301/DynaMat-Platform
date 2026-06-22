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
    KIND_BNODE,
    KIND_LITERAL,
    KIND_URI,
    build_activity_tree,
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


@pytest.fixture
def interlinked_graph() -> Graph:
    """A specimen wired to a test, a model (with a gen activity + artifact),
    and a simulation (with a result + artifact + cross-tree card ref) —
    mirroring the real SS316 specimen-folder shape."""
    g = Graph()
    spec = DYN.DYNML_SS316_0009
    g.add((spec, RDF.type, DYN.Specimen))
    g.add((spec, DYN.hasMaterial, DYN.SS316))  # cross-ref, not in graph
    g.add((spec, DYN.hasSHPBCompressionTest, DYN.DYNML_SS316_0009_SHPBTest))
    g.add((spec, DYN.hasModel, DYN.Model_001))
    g.add((spec, DYN.hasSimulation, DYN.SimRun_001))

    g.add((DYN.DYNML_SS316_0009_SHPBTest, RDF.type, DYN.SHPBCompression))

    g.add((DYN.Model_001, RDF.type, DYN.ModelInstance))
    g.add((DYN.Model_001, URIRef("http://www.w3.org/ns/prov#wasGeneratedBy"), DYN.ModelGen_001))
    g.add((DYN.Model_001, DYN.usedDesign, DYN.SS316_Monolithic_Gen))  # cross-ref
    g.add((DYN.ModelGen_001, RDF.type, DYN.ModelGenerationActivity))
    g.add((DYN.ModelGen_001, DYN.hasAnalysisFile, DYN.Model_001_KFile))
    g.add((DYN.Model_001_KFile, RDF.type, DYN.ModelGenArtifact))

    g.add((DYN.SimRun_001, RDF.type, DYN.SHPBSimulationActivity))
    prov_used = URIRef("http://www.w3.org/ns/prov#used")
    prov_generated = URIRef("http://www.w3.org/ns/prov#generated")
    g.add((DYN.SimRun_001, prov_used, DYN.Model_001))
    g.add((DYN.SimRun_001, prov_used, DYN.JCPINN_SS316_001_CalibCard))  # cross-ref
    g.add((DYN.SimRun_001, prov_generated, DYN.SimResult_001))
    g.add((DYN.SimResult_001, RDF.type, DYN.SHPBSimulationResult))
    g.add((DYN.SimResult_001, DYN.hasAnalysisFile, DYN.SimRun_001_stress_strain))
    g.add((DYN.SimRun_001_stress_strain, RDF.type, DYN.SHPBSimulationArtifact))
    return g


def _section(entity, title_prefix: str):
    return next((s for s in entity.sections if s.title.startswith(title_prefix)), None)


def _member(section, local: str):
    return next(m for m in section.members if m.subject.subject_uri.endswith(local))


class TestBuildActivityTree:

    def test_single_specimen_root(self, interlinked_graph, nsmgr):
        roots = build_activity_tree(interlinked_graph, Graph(), nsmgr)
        assert len(roots) == 1
        assert roots[0].subject.subject_uri.endswith("DYNML_SS316_0009")

    def test_activity_sections_present(self, interlinked_graph, nsmgr):
        root = build_activity_tree(interlinked_graph, Graph(), nsmgr)[0]
        titles = [s.title for s in root.sections]
        assert any(t.startswith("Mechanical Tests") for t in titles)
        assert any(t.startswith("Models") for t in titles)
        assert any(t.startswith("Simulations") for t in titles)

    def test_cross_ref_stays_inline_link(self, interlinked_graph, nsmgr):
        root = build_activity_tree(interlinked_graph, Graph(), nsmgr)[0]
        # hasMaterial -> SS316 is not a subject in the graph, so it remains an
        # own-property link rather than a nested section.
        mat = next(p for p in root.subject.properties if p.predicate_uri.endswith("hasMaterial"))
        assert mat.objects[0].uri == str(DYN.SS316)

    def test_model_nests_gen_activity_and_artifact(self, interlinked_graph, nsmgr):
        root = build_activity_tree(interlinked_graph, Graph(), nsmgr)[0]
        model = _member(_section(root, "Models"), "Model_001")
        gen = _member(_section(model, "Generated by"), "ModelGen_001")
        artifact = _member(_section(gen, "Artifacts"), "Model_001_KFile")
        assert artifact.subject.type_label == "ModelGenArtifact"

    def test_simulation_nests_result_chain(self, interlinked_graph, nsmgr):
        root = build_activity_tree(interlinked_graph, Graph(), nsmgr)[0]
        sim = _member(_section(root, "Simulations"), "SimRun_001")
        result = _member(_section(sim, "Generates"), "SimResult_001")
        assert _section(result, "Artifacts") is not None

    def test_prov_used_card_stays_inline(self, interlinked_graph, nsmgr):
        root = build_activity_tree(interlinked_graph, Graph(), nsmgr)[0]
        sim = _member(_section(root, "Simulations"), "SimRun_001")
        used = next(p for p in sim.subject.properties if p.predicate_uri.endswith("#used"))
        uris = {o.uri for o in used.objects}
        assert str(DYN.JCPINN_SS316_001_CalibCard) in uris

    def test_no_specimen_falls_back_to_subjects(self, nsmgr):
        g = Graph()
        g.add((DYN.LoneCard, RDF.type, DYN.JCParameterCard))
        roots = build_activity_tree(g, Graph(), nsmgr)
        assert len(roots) == 1
        assert roots[0].subject.subject_uri.endswith("LoneCard")


class TestBuildBacklinks:

    def test_inverse_index_finds_referrer(self, specimen_graph, nsmgr):
        links = build_backlinks(specimen_graph, nsmgr)
        assert str(DYN.A356) in links
        assert ("dyn:DYNML_A356_0001", "dyn:hasMaterial") in links[str(DYN.A356)]

    def test_literal_objects_excluded(self, specimen_graph, nsmgr):
        links = build_backlinks(specimen_graph, nsmgr)
        # numericValue's literal is not a navigable referent.
        assert all("numericValue" not in pred for refs in links.values() for _, pred in refs)


class TestModuleSurface:
    """Pin the public ObjectRef.kind vocabulary and the package export surface."""

    def test_kind_constants(self, specimen_graph, backdrop, nsmgr):
        # The constants the widget compares against — values must stay stable
        # because ObjectRef instances carry them verbatim.
        assert (KIND_URI, KIND_LITERAL, KIND_BNODE) == ("uri", "literal", "bnode")
        nodes = build_subject_tree(specimen_graph, backdrop, nsmgr)
        kinds = {o.kind for n in nodes for p in n.properties for o in p.objects}
        assert kinds <= {KIND_URI, KIND_LITERAL, KIND_BNODE}

    def test_package_exports_qt_free_layer(self):
        # The Qt-free data layer is importable from the package without PyQt6;
        # the activity-tree API must be on __all__ (its only consumers import it).
        import dynamat.gui.widgets.inspection as insp

        for name in (
            "build_subject_tree",
            "build_activity_tree",
            "build_subject_index",
            "build_backlinks",
            "EntityNode",
            "EntitySection",
        ):
            assert name in insp.__all__
            assert hasattr(insp, name)
