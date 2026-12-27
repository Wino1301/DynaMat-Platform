"""Tests for dynamat.ontology.generated_shapes (storage-unit and value-role shapes).

``dyn:hasUnit`` is a measurement property's canonical storage unit and
``qudt:hasQuantityKind`` its kind; ``build_unit_conformance_shapes``
turns the two annotations into one SHACL node shape per property, which
``InputContract`` merges into the save gate's shapes graph.

Validates that:
- Every ``qudt:QuantityValue``-range property in the shipped ontology
  carries both annotations, and each becomes a full-IRI pair; so does
  every ``dyn:BoundsQuantityValue``-range one but the legacy parent
  ``dyn:hasApplicabilityCondition``.
- Only declared properties are collected (an individual carrying
  ``qudt:hasQuantityKind`` is not a storage-unit annotation).
- One shape per annotated property is generated, in its own namespace.
- Through pyshacl: a QV in the storage unit and kind passes; a QV in
  another unit, or with another kind, is a ``sh:Violation`` from the
  property's generated shape; a literal on the property is left alone,
  and a QV with no unit is ``dyn:QuantityValueShape``'s to report.  A
  bounds corridor is held to the same unit and kind, and must state
  both (until 2026-12-25 every corridor was let through).
- The shipped catalog's own bounds corridors pass.
- At the gate (``InputContract.from_ontology_manager``): a specimen
  diameter stored in inches is rejected, the same diameter in mm passes.
- ``build_value_role_shapes``: a shape refusing the roles a property
  does not hold (none when it holds all three); an untyped value passes;
  values of several roles, and several values of one role, pass (how
  many values a property holds is not a role matter).
- At the gate: a measured specimen height passes, a determined one is
  rejected by its generated role shape, a value typed with two roles by
  ``dyn:ValueRoleShape``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pyshacl import validate
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, XSD

from dynamat.ontology.generated_shapes import (
    GENERATED_SHAPES_NS,
    build_unit_conformance_shapes,
    build_value_role_shapes,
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

    def test_every_corridor_property_is_annotated(self, ontology_manager):
        g = ontology_manager.graph
        corridor_props = {p for p, r in g.subject_objects(RDFS.range)
                          if isinstance(p, URIRef) and DYN.BoundsQuantityValue in (
                              {r} | {m for lst in g.objects(r, OWL.unionOf)
                                     for m in Collection(g, lst)})}
        annotations = storage_unit_annotations(g)
        assert len(corridor_props) > 10
        missing = sorted(str(p) for p in corridor_props - {DYN.hasApplicabilityCondition}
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

    def test_a_literal_is_left_alone(self, tbox):
        literal = Graph()
        literal.add((DYN.S, DYN.hasX, Literal(1.0, datatype=XSD.double)))
        assert _violations(literal, build_unit_conformance_shapes(tbox)) == []

    def test_a_point_value_without_unit_is_not_reported_here(self, tbox):
        data = _data()
        data.remove((None, QUDT.unit, None))
        assert _violations(data, build_unit_conformance_shapes(tbox)) == []


def _corridor(unit=UNIT.MilliM, kind=QKDV.Length) -> Graph:
    g = Graph()
    node = BNode()
    g.add((DYN.S, DYN.hasX, node))
    g.add((node, RDF.type, DYN.BoundsQuantityValue))
    g.add((node, QUDT.lowerBound, Literal(1.0, datatype=XSD.double)))
    g.add((node, QUDT.upperBound, Literal(2.0, datatype=XSD.double)))
    if unit is not None:
        g.add((node, QUDT.unit, unit))
    if kind is not None:
        g.add((node, QUDT.hasQuantityKind, kind))
    return g


class TestCorridors:
    """A corridor is stored in its property's unit and kind, and states both."""

    VIOLATION = [(str(GENERATED_SHAPES_NS["unit_hasX"]), str(SH.Violation))]

    def test_storage_unit_and_kind_pass(self, tbox):
        assert _violations(_corridor(), build_unit_conformance_shapes(tbox)) == []

    @pytest.mark.parametrize("corridor", [
        {"unit": UNIT.IN}, {"kind": QKDV.Area}, {"unit": None}, {"kind": None},
    ], ids=["other unit", "other kind", "no unit", "no kind"])
    def test_anything_else_is_a_violation(self, tbox, corridor):
        assert _violations(_corridor(**corridor), build_unit_conformance_shapes(tbox)) == (
            self.VIOLATION)

    def test_the_shipped_bounds_corridors_pass(self, ontology_manager):
        # The package's own catalog files, not the ontology manager's graph,
        # which also holds the user's catalog.
        import dynamat.ontology

        shipped = Graph()
        for path in (Path(dynamat.ontology.__file__).parent / "class_individuals").glob("*.ttl"):
            shipped.parse(path, format="turtle")
        corridors = Graph()
        for node in set(shipped.subjects(RDF.type, DYN.BoundsQuantityValue)):
            for s, p in shipped.subject_predicates(node):
                corridors.add((s, p, node))
            corridors += shipped.cbd(node)
        assert len(set(corridors.subjects(RDF.type, DYN.BoundsQuantityValue))) >= 10
        shapes = build_unit_conformance_shapes(ontology_manager.graph)
        assert _violations(corridors, shapes) == []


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


# ── Value roles ──────────────────────────────────────────────────────────

_ROLE_TBOX = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
dyn:hasOne a owl:ObjectProperty ; dyn:hasValueRole dyn:MeasuredValue .
dyn:hasPair a owl:ObjectProperty ; dyn:hasValueRole dyn:SpecifiedValue ;
    dyn:hasValueRoleOrder ( dyn:SpecifiedValue dyn:DeterminedValue ) .
dyn:hasFunctionalPair a owl:ObjectProperty , owl:FunctionalProperty ;
    dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasAll a owl:ObjectProperty ; dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:MeasuredValue dyn:SpecifiedValue ) .
"""


@pytest.fixture(scope="module")
def role_shapes() -> Graph:
    g = Graph()
    g.parse(data=_ROLE_TBOX, format="turtle")
    return build_value_role_shapes(g)


def _valued(prop, *role_classes) -> Graph:
    """One subject with one QV per given role class (None: an untyped QV)."""
    g = Graph()
    for cls in role_classes:
        node = BNode()
        g.add((DYN.S, prop, node))
        g.add((node, RDF.type, QUDT.QuantityValue))
        if cls is not None:
            g.add((node, RDF.type, cls))
    return g


class TestValueRoleShapes:
    """``build_value_role_shapes``: the roles a property's values may play."""

    def test_shapes_only_where_they_constrain(self, role_shapes):
        names = sorted(str(s).removeprefix(str(GENERATED_SHAPES_NS))
                       for s in role_shapes.subjects(RDF.type, SH.NodeShape))
        # hasAll allows every role: no shape.
        assert names == ["role_hasFunctionalPair", "role_hasOne", "role_hasPair"]

    def test_allowed_role_passes(self, role_shapes):
        assert _violations(_valued(DYN.hasOne, DYN.MeasuredValue), role_shapes) == []

    def test_untyped_value_passes(self, role_shapes):
        assert _violations(_valued(DYN.hasOne, None), role_shapes) == []

    @pytest.mark.parametrize("cls", [DYN.SpecifiedValue, DYN.DeterminedValue])
    def test_other_role_is_a_violation(self, role_shapes, cls):
        assert _violations(_valued(DYN.hasOne, cls), role_shapes) == [
            (str(GENERATED_SHAPES_NS["role_hasOne"]), str(SH.Violation))]

    def test_values_of_several_roles_pass(self, role_shapes):
        both = _valued(DYN.hasPair, DYN.SpecifiedValue, DYN.DeterminedValue)
        assert _violations(both, role_shapes) == []

    def test_several_values_of_one_role_pass(self, role_shapes):
        # How many values a property holds is not a role matter: a pulse
        # shaper holds one Consensus (determined) rise time per bar system.
        twice = _valued(DYN.hasPair, DYN.DeterminedValue, DYN.DeterminedValue)
        assert _violations(twice, role_shapes) == []


class TestValueRolesAtTheGate:

    def _height(self, *role_classes):
        g = Graph()
        s = DYN.GS_RoleSpecimen
        g.add((s, RDF.type, DYN.Specimen))
        node = BNode()
        g.add((s, DYN.hasOriginalHeight, node))
        g.add((node, RDF.type, QUDT.QuantityValue))
        for cls in role_classes:
            g.add((node, RDF.type, cls))
        g.add((node, QUDT.numericValue, Literal(6.35, datatype=XSD.double)))
        g.add((node, QUDT.unit, UNIT.MilliM))
        g.add((node, QUDT.hasQuantityKind, QKDV.Length))
        return g

    def _role_errors(self, report):
        return sorted(v.source_shape or "" for v in report.errors
                      if (v.source_shape or "").startswith(str(GENERATED_SHAPES_NS["role"])))

    def test_measured_height_passes(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        report = contract.validate_graph(self._height(DYN.MeasuredValue), merge_ontology=False)
        assert self._role_errors(report) == []

    def test_determined_height_is_rejected(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        report = contract.validate_graph(self._height(DYN.DeterminedValue), merge_ontology=False)
        assert self._role_errors(report) == [str(GENERATED_SHAPES_NS["role_hasOriginalHeight"])]

    def test_a_value_plays_one_role(self, ontology_manager):
        contract = InputContract.from_ontology_manager(ontology_manager)
        report = contract.validate_graph(
            self._height(DYN.MeasuredValue, DYN.DeterminedValue), merge_ontology=False)
        # dyn:ValueRoleShape's property shape is a blank node: match its message.
        assert [v for v in report.errors if "A value plays one role" in (v.message or "")]
