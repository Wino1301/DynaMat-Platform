"""Tests for dynamat.ontology.generated_shapes (canonical storage-unit shapes).

``dyn:hasUnit`` is a measurement property's canonical storage unit and
``qudt:hasQuantityKind`` its kind; ``build_unit_conformance_shapes``
turns the two annotations into one SHACL node shape per property, which
``InputContract`` merges into the save gate's shapes graph.

Validates that:
- Every ``qudt:QuantityValue``-range property in the shipped ontology
  carries both annotations, and each becomes a full-IRI pair.
- Only declared properties are collected (an individual carrying
  ``qudt:hasQuantityKind`` is not a storage-unit annotation).
- One shape per annotated property is generated, in its own namespace.
- Through pyshacl: a QV in the storage unit and kind passes; a QV in
  another unit, or with another kind, is a ``sh:Violation`` from the
  property's generated shape; a literal on the property and a bounds
  corridor are left alone.
- At the gate (``InputContract.from_ontology_manager``): a specimen
  diameter stored in inches is rejected, the same diameter in mm passes.
"""

from __future__ import annotations

import pytest
from pyshacl import validate
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from dynamat.ontology.generated_shapes import (
    GENERATED_SHAPES_NS,
    build_unit_conformance_shapes,
    storage_unit_annotations,
)
from dynamat.ontology.input_contract import InputContract

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
SH = Namespace("http://www.w3.org/ns/shacl#")

_TBOX = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .
dyn:hasX a owl:ObjectProperty ; dyn:hasUnit "unit:MilliM" ; qudt:hasQuantityKind qkdv:Length .
dyn:SomeSeries a dyn:DataSeries ; qudt:hasQuantityKind qkdv:Length .
"""


@pytest.fixture(scope="module")
def tbox() -> Graph:
    g = Graph()
    g.parse(data=_TBOX, format="turtle")
    return g


def _data(unit=UNIT.MilliM, kind=QKDV.Length, *, typed=True) -> Graph:
    g = Graph()
    node = BNode()
    g.add((DYN.S, DYN.hasX, node))
    if typed:
        g.add((node, RDF.type, QUDT.QuantityValue))
    g.add((node, QUDT.numericValue, Literal(1.0, datatype=XSD.double)))
    g.add((node, QUDT.unit, unit))
    g.add((node, QUDT.hasQuantityKind, kind))
    return g


def _violations(data: Graph, shapes: Graph) -> list[tuple[str, str]]:
    _, results, _ = validate(data, shacl_graph=shapes, inference="none", advanced=True)
    return [
        (str(results.value(r, SH.sourceShape)), str(results.value(r, SH.resultSeverity)))
        for r in results.subjects(RDF.type, SH.ValidationResult)
    ]


class TestAnnotations:

    def test_every_quantity_value_property_is_annotated(self, ontology_manager):
        g = ontology_manager.graph
        qv_props = {p for p in g.subjects(RDFS.range, QUDT.QuantityValue)
                    if isinstance(p, URIRef)}
        annotations = storage_unit_annotations(g)
        assert qv_props, "expected QuantityValue-range properties in the ontology"
        missing = sorted(str(p) for p in qv_props
                         if p not in annotations or None in annotations[p])
        assert missing == []

    def test_annotations_expand_to_full_iris(self, ontology_manager):
        unit, kind = storage_unit_annotations(ontology_manager.graph)[DYN.hasOriginalDiameter]
        assert (unit, kind) == (UNIT.MilliM, QKDV.Length)

    def test_only_declared_properties(self, tbox):
        assert list(storage_unit_annotations(tbox)) == [DYN.hasX]


class TestShapes:

    def test_one_shape_per_property(self, tbox):
        shapes = build_unit_conformance_shapes(tbox)
        assert list(shapes.subjects(RDF.type, SH.NodeShape)) == [
            GENERATED_SHAPES_NS["unit_hasX"]]

    def test_storage_unit_and_kind_pass(self, tbox):
        assert _violations(_data(), build_unit_conformance_shapes(tbox)) == []

    def test_other_unit_is_a_violation(self, tbox):
        assert _violations(_data(unit=UNIT.IN), build_unit_conformance_shapes(tbox)) == [
            (str(GENERATED_SHAPES_NS["unit_hasX"]), str(SH.Violation))]

    def test_other_kind_is_a_violation(self, tbox):
        assert _violations(_data(kind=QKDV.Area), build_unit_conformance_shapes(tbox)) == [
            (str(GENERATED_SHAPES_NS["unit_hasX"]), str(SH.Violation))]

    def test_non_quantity_values_are_left_alone(self, tbox):
        shapes = build_unit_conformance_shapes(tbox)
        literal = Graph()
        literal.add((DYN.S, DYN.hasX, Literal(1.0, datatype=XSD.double)))
        corridor = _data(unit=UNIT.IN, typed=False)
        for node in corridor.objects(DYN.S, DYN.hasX):
            corridor.add((node, RDF.type, DYN.BoundsQuantityValue))
        assert _violations(literal, shapes) == []
        assert _violations(corridor, shapes) == []


class TestAtTheGate:

    def _specimen(self, unit, value):
        g = Graph()
        s = DYN.GS_Specimen
        g.add((s, RDF.type, DYN.Specimen))
        node = BNode()
        g.add((s, DYN.hasOriginalHeight, node))
        g.add((node, RDF.type, QUDT.QuantityValue))
        g.add((node, QUDT.numericValue, Literal(value, datatype=XSD.double)))
        g.add((node, QUDT.unit, unit))
        g.add((node, QUDT.hasQuantityKind, QKDV.Length))
        return g

    def _unit_errors(self, report):
        return [v for v in report.errors
                if (v.source_shape or "").startswith(str(GENERATED_SHAPES_NS))]

    def test_stored_unit_other_than_has_unit_is_rejected(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        report = contract.validate_graph(self._specimen(UNIT.IN, 0.25), merge_ontology=False)
        errors = self._unit_errors(report)
        assert [e.source_shape for e in errors] == [
            str(GENERATED_SHAPES_NS["unit_hasOriginalHeight"])]
        assert "storage unit unit:MilliM" in errors[0].message
        assert report.conforms is False

    def test_storage_unit_passes(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        report = contract.validate_graph(self._specimen(UNIT.MilliM, 6.35), merge_ontology=False)
        assert self._unit_errors(report) == []
