"""Field applicability on specimens: form rules at the gate, requirements in SHACL.

Which fields a specimen may carry for its shape, heat treatment, surface
finish, manufacturing method and build orientation is declared once, by
the ``gui:`` rules, and the save gate enforces them through the
generated rule-conformance check.  The hand-written SHACL copies in
``specimen_shapes.ttl`` were retired on 2026-10-09 so a finding is not
reported twice; what no rule declares (required dimensions) stays SHACL.

Validates that:
- The retired shapes are gone from the loaded ontology.
- A width stored on a cylinder is reported once, by ``gui:specimen_c005``,
  and no longer by ``dyn:CylindricalSpecimenConstraint``.
- A cylinder without a height still violates the trimmed
  ``dyn:CylindricalSpecimenConstraint`` (no rule requires fields).
- Heat-treatment details on an as-received specimen are reported once,
  by ``gui:specimen_c017``.
- A build angle with ``dyn:CustomOrientation`` passes: the retired
  ``dyn:BuildAngleConstraint`` tested a nonexistent ``dyn:CustomAngle``
  and flagged every legitimate build angle.
"""

from __future__ import annotations

import pytest
from rdflib import BNode, Graph, Literal, Namespace
from rdflib.namespace import RDF, XSD

from dynamat.ontology.input_contract import InputContract, augment_with_external_types

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")

RETIRED = (
    "HeatTreatmentParametersConstraint", "SurfaceFinishParametersConstraint",
    "AMParametersConstraint", "CastingParametersConstraint",
    "MachiningParametersConstraint", "BuildAngleConstraint",
)


@pytest.fixture(scope="module")
def contract(ontology_manager):
    return InputContract.from_ontology_manager(ontology_manager)


def _qv(g, s, prop, value, unit, kind):
    node = BNode()
    g.add((s, prop, node))
    g.add((node, RDF.type, QUDT.QuantityValue))
    g.add((node, QUDT.numericValue, Literal(value, datatype=XSD.double)))
    g.add((node, QUDT.unit, unit))
    g.add((node, QUDT.hasQuantityKind, kind))


def _cylinder(height=True):
    g = Graph()
    s = DYN.APP_Specimen
    g.add((s, RDF.type, DYN.Specimen))
    g.add((s, DYN.hasShape, DYN.CylindricalShape))
    _qv(g, s, DYN.hasOriginalDiameter, 6.35, UNIT.MilliM, QKDV.Length)
    if height:
        _qv(g, s, DYN.hasOriginalHeight, 6.35, UNIT.MilliM, QKDV.Length)
    return g, s


def _report(contract, ontology_manager, g):
    return contract.validate_graph(
        augment_with_external_types(g, ontology_manager.graph),
        merge_ontology=False, scope_subjects={str(n) for n in g.subjects()},
    )


def _on_path(report, path):
    return [v for v in report.violations if v.path == str(path)]


def test_retired_shapes_are_gone(ontology_manager):
    for local in RETIRED:
        assert (DYN[local], RDF.type, None) not in ontology_manager.graph, local


def test_width_on_a_cylinder_is_reported_once_by_the_rule(contract, ontology_manager):
    g, s = _cylinder()
    _qv(g, s, DYN.hasOriginalWidth, 3.0, UNIT.MilliM, QKDV.Length)
    report = _report(contract, ontology_manager, g)
    assert [v.source_shape for v in _on_path(report, DYN.hasOriginalWidth)] == [
        str(GUI.specimen_c005)]
    assert not any("should not be specified" in v.message for v in report.violations)


def test_missing_height_still_violates_the_trimmed_shape(contract, ontology_manager):
    g, _ = _cylinder(height=False)
    report = _report(contract, ontology_manager, g)
    assert any(v.message == "Cylindrical specimens require diameter and height."
               for v in report.errors)


def test_heat_treatment_details_reported_once_by_the_rule(contract, ontology_manager):
    """No heat treatment selected: the retired shape (a Warning) and the
    rule's inverse both used to object; only the rule does now."""
    g, s = _cylinder()
    _qv(g, s, DYN.hasHeatTreatmentTemperature, 500.0, UNIT.DEG_C, QKDV.Temperature)
    report = _report(contract, ontology_manager, g)
    assert [v.source_shape for v in _on_path(report, DYN.hasHeatTreatmentTemperature)] == [
        str(GUI.specimen_c017)]
    assert not any("Heat treatment parameters should only" in v.message
                   for v in report.violations)


def test_build_angle_with_custom_orientation_passes(contract, ontology_manager):
    g, s = _cylinder()
    g.add((s, DYN.hasManufacturingMethod, DYN["3DPrinting"]))
    g.add((s, DYN.hasBuildOrientation, DYN.CustomOrientation))
    g.add((s, DYN.hasBuildAngle, Literal(45.0, datatype=XSD.double)))
    report = _report(contract, ontology_manager, g)
    assert _on_path(report, DYN.hasBuildAngle) == []
    assert not any("Build angle should only" in v.message for v in report.violations)
