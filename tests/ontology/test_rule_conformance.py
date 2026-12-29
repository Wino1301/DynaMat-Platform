"""Tests for dynamat.ontology.rule_conformance (the save gate's form-rule check).

``check_rule_conformance`` compares stored records with what the
shipped ``gui:`` rules produce (via ``RuleEvaluator``) and reports each
difference as a blocking ``ValidationViolation``.  These tests load the
REAL rules and the session ``ontology_manager``; individuals a rule
reads are synthetic (an overlay copy of the ontology graph), and two
tests run frozen / live real-data records.

Validates that:
- A conforming cylinder (cross-section and uncertainty as the form
  derives them) passes; a wrong cross-section, a wrong or missing
  uncertainty, a missing derived value, and a derived value whose input
  is missing each give one violation whose ``source_shape`` is the rule.
- An uncertainty stored to 6 significant figures passes (E2); the legacy
  allowance still passes one rounded to 6 decimals in a unit the widget
  offers (``unit:IN2``, from a diameter typed in inches); 0.3 % off in
  no offered unit does not.
- A width stored on a cylinder (hidden by ``gui:specimen_c005``) is a
  visibility violation; a hidden field that is absent is not.
- A specimen ID with another material's code, a structure the composite
  filter excludes, and a read-only batch field that differs from the
  batch are violations.
- A stored specimen ID with no material is kept (E1 loading-mode
  exemption), not reported.
- A derived value no rule applies to (a bar area without a diameter,
  ``gui:bar_c001``) is a violation; a machined specimen storing a
  Custom orientation and a build angle has both reported hidden (the
  hidden orientation does not drive ``gui:specimen_c014``).
- A ``gui:`` calculation rule added in a temporary rules directory is
  enforced with no code change (the check is generated from the rules).
- A stored SHPB test whose bar wave speed has moved in the catalog gives
  one ``Info`` on its speed and no violation; a wrong duration, a wrong
  striker or a missing speed is still a violation, and the same values
  being entered (``recorded_inputs`` off) are held to the catalog.
- The frozen SS316-0040 fixture records (and, when the user data tree is
  present, a live specimen + SHPB test) pass, read with the Literature
  wave speed they were derived from (``PREFER_CONSENSUS_VALUES`` off).
- The gate (``InputContract`` + evaluator) imports and validates with
  PyQt6 blocked.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import textwrap

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.config import Config
from dynamat.ontology.rules.constraint_manager import ConstraintManager
from dynamat.ontology.rules.rule_evaluator import RuleEvaluator, record_values
from dynamat.ontology.core.precision import round_significant
from dynamat.ontology.manager import OntologyManager
from dynamat.ontology.rule_conformance import check_record, check_rule_conformance

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")

_INDIVIDUALS_TTL = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .

dyn:RCT_Material a dyn:Material ; dyn:hasMaterialCode "RCTMAT" .
dyn:RCT_Other a dyn:Material ; dyn:hasMaterialCode "RCTOTH" .
dyn:RCT_Composite a dyn:Composite ; dyn:hasMaterialCode "RCTCMP" .
dyn:RCT_Batch a dyn:SpecimenBatchID ; dyn:hasMaterial dyn:RCT_Material .
dyn:RCT_Steel a dyn:Material ; dyn:hasMaterialCode "RCTSTL" ;
    dyn:hasWaveSpeed [ a qudt:QuantityValue ; qudt:numericValue 5000.0e0 ;
        qudt:standardUncertainty 10.0e0 ; qudt:unit unit:M-PER-SEC ] ;
    dyn:hasDensity [ a qudt:QuantityValue ; qudt:numericValue 8000.0e0 ;
        qudt:unit unit:KiloGM-PER-M3 ] .
dyn:RCT_Incident a dyn:IncidentBar ; dyn:hasMaterial dyn:RCT_Steel .
dyn:RCT_Striker a dyn:StrikerBar ; dyn:hasMaterial dyn:RCT_Steel ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue 500.0e0 ;
        qudt:unit unit:MilliM ] .
dyn:RCT_ShortStriker a dyn:StrikerBar ; dyn:hasMaterial dyn:RCT_Steel ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue 300.0e0 ;
        qudt:unit unit:MilliM ] .
"""

_AREA = math.pi * (6.35 / 2) ** 2
_AREA_UNC = _AREA * 2 * 0.01 / 6.35


class _OverlayManager:
    """The session OntologyManager with synthetic individuals in its graph."""

    def __init__(self, om: OntologyManager, extra: Graph) -> None:
        self._om = om
        self.graph = Graph()
        self.graph += om.graph
        self.graph += extra

    def get_individual_property_values(self, uri, props):
        return OntologyManager.get_individual_property_values(self, uri, props)

    def __getattr__(self, name):
        return getattr(self._om, name)


@pytest.fixture(scope="module")
def overlay_manager(ontology_manager):
    extra = Graph()
    extra.parse(data=_INDIVIDUALS_TTL, format="turtle")
    return _OverlayManager(ontology_manager, extra)


@pytest.fixture(scope="module")
def evaluator(overlay_manager):
    return RuleEvaluator(overlay_manager)


def _add_qv(g, subject, prop, value, unit, kind, uncertainty=None):
    node = BNode()
    g.add((subject, prop, node))
    g.add((node, RDF.type, QUDT.QuantityValue))
    g.add((node, QUDT.numericValue, Literal(value, datatype=XSD.double)))
    g.add((node, QUDT.unit, unit))
    g.add((node, QUDT.hasQuantityKind, kind))
    if uncertainty is not None:
        g.add((node, QUDT.standardUncertainty, Literal(uncertainty, datatype=XSD.double)))
    return node


def _specimen(*, area=_AREA, area_unc=_AREA_UNC, diameter=6.35, material=DYN.RCT_Material,
              specimen_id="DYNML-RCTMAT-0001", skip=()):
    """A cylinder specimen graph; *skip* names predicates to leave out."""
    g = Graph()
    s = DYN.RCT_SPECIMEN
    g.add((s, RDF.type, DYN.Specimen))
    g.add((s, DYN.hasShape, DYN.CylindricalShape))
    g.add((s, DYN.hasMaterial, material))
    g.add((s, DYN.hasSpecimenID, Literal(specimen_id, datatype=XSD.string)))
    if "diameter" not in skip:
        _add_qv(g, s, DYN.hasOriginalDiameter, diameter, UNIT.MilliM, QKDV.Length, 0.01)
    if "area" not in skip:
        _add_qv(g, s, DYN.hasOriginalCrossSection, area, UNIT.MilliM2, QKDV.Area,
                area_unc if area_unc else None)
    return g, s


def _check(evaluator, graph):
    return check_rule_conformance(graph, evaluator, {str(s) for s in graph.subjects()})


# ============================================================================
# Calculation
# ============================================================================

class TestCalculation:

    def test_conforming_cylinder_passes(self, evaluator):
        g, _ = _specimen()
        assert _check(evaluator, g) == []

    def test_stored_rounding_passes(self, evaluator):
        """7 significant figures, as rdflib serialises xsd:double."""
        g, _ = _specimen(area=float(f"{_AREA:.6e}"), area_unc=float(f"{_AREA_UNC:.6e}"))
        assert _check(evaluator, g) == []

    def test_wrong_cross_section(self, evaluator):
        g, _ = _specimen(area=_AREA * 1.001)
        results = _check(evaluator, g)
        assert len(results) == 1
        assert results[0].severity == "Violation"
        assert results[0].source_shape == str(GUI.specimen_c005)
        assert results[0].path == str(DYN.hasOriginalCrossSection)
        assert "does not match circular_area_from_diameter" in results[0].message

    def test_wrong_uncertainty(self, evaluator):
        g, _ = _specimen(area_unc=_AREA_UNC * 1.5)
        results = _check(evaluator, g)
        assert [r.source_shape for r in results] == [str(GUI.specimen_c005)]
        assert "Standard uncertainty" in results[0].message

    def test_absent_uncertainty_counts_as_zero(self, evaluator):
        g, _ = _specimen(area_unc=None)
        assert ["Standard uncertainty" in r.message for r in _check(evaluator, g)] == [True]

    def test_uncertainty_to_six_significant_figures_passes(self, evaluator):
        """E2 (2026-10-12): the writer stores an uncertainty rounded to 6
        significant figures, and that is what the gate expects."""
        g, _ = _specimen(area_unc=round_significant(_AREA_UNC))
        assert _check(evaluator, g) == []

    def test_legacy_display_unit_rounding_still_passes(self, evaluator):
        """Legacy branch: before 2026-10-12 a diameter typed in inches showed
        the area's uncertainty in unit:IN2 on a 6-decimal spinbox; the stored
        mm2 value is that rounding, far coarser than 6 significant figures.
        18 records on the data tree need this branch."""
        in2 = 645.16
        shown = round(_AREA_UNC / in2, 6) * in2
        assert not math.isclose(shown, _AREA_UNC, rel_tol=1e-5)     # really rounded
        g, _ = _specimen(area_unc=shown)
        assert _check(evaluator, g) == []

    def test_rounding_in_no_offered_unit_fails(self, evaluator):
        """0.3 % off is no 6-decimal rounding in mm2, cm2, in2, ft2, m2 or um2."""
        g, _ = _specimen(area_unc=_AREA_UNC * 1.003)
        assert len(_check(evaluator, g)) == 1

    def test_missing_derived_value(self, evaluator):
        g, _ = _specimen(skip=("area",))
        results = _check(evaluator, g)
        assert [r.source_shape for r in results] == [str(GUI.specimen_c005)]
        assert "is missing" in results[0].message

    def test_derived_value_without_its_input(self, evaluator):
        """The form clears a derived value whose input is missing."""
        g, _ = _specimen(skip=("diameter",))
        results = _check(evaluator, g)
        assert [r.path for r in results] == [str(DYN.hasOriginalCrossSection)]
        assert "the form clears a derived value" in results[0].message


# ============================================================================
# Visibility, generation, filter, population
# ============================================================================

class TestOtherRuleKinds:

    def test_width_on_a_cylinder_is_a_visibility_violation(self, evaluator):
        g, s = _specimen()
        _add_qv(g, s, DYN.hasOriginalWidth, 3.0, UNIT.MilliM, QKDV.Length)
        results = _check(evaluator, g)
        assert [(r.path, r.source_shape) for r in results] == [
            (str(DYN.hasOriginalWidth), str(GUI.specimen_c005))]
        assert "the form never saves a hidden field" in results[0].message

    def test_specimen_id_must_carry_the_material_code(self, evaluator):
        g, _ = _specimen(specimen_id="DYNML-RCTOTH-0001")
        results = _check(evaluator, g)
        assert [r.source_shape for r in results] == [str(GUI.specimen_c001)]

    def test_composite_excludes_monolithic_structure(self, evaluator):
        g, s = _specimen(material=DYN.RCT_Composite, specimen_id="DYNML-RCTCMP-0001")
        g.add((s, DYN.hasStructure, DYN.MonolithicMaterial))
        results = _check(evaluator, g)
        assert [(r.path, r.source_shape) for r in results] == [
            (str(DYN.hasStructure), str(GUI.specimen_c021))]

    def test_read_only_batch_field_must_match_the_batch(self, evaluator):
        g, s = _specimen(material=DYN.RCT_Other, specimen_id="DYNML-RCTMAT-0001")
        g.add((s, DYN.hasSpecimenBatchID, DYN.RCT_Batch))
        results = _check(evaluator, g)
        assert [(r.path, r.source_shape) for r in results] == [
            (str(DYN.hasMaterial), str(GUI.specimen_c002))]

    def test_subjects_out_of_scope_are_not_checked(self, evaluator):
        g, _ = _specimen(area=1.0)
        assert check_rule_conformance(g, evaluator, set()) == []


class TestDecisions20261009:
    """The gate holds records to the 2026-10-09 rule decisions (D1, D3)."""

    def test_derived_value_no_rule_applies_to(self, evaluator):
        """D1: a bar storing an area without a diameter.  gui:bar_c001's
        gui:anyValue shortcut does not fire, yet the form clears the area."""
        g = Graph()
        s = DYN.RCT_BAR
        g.add((s, RDF.type, DYN.IncidentBar))
        _add_qv(g, s, DYN.hasOriginalCrossSection, 285.0, UNIT.MilliM2, QKDV.Area)
        results = _check(evaluator, g)
        assert [(r.path, r.source_shape) for r in results] == [
            (str(DYN.hasOriginalCrossSection), str(GUI.bar_c001))]
        assert "no rule computes" in results[0].message

    def test_stored_id_without_material_is_kept(self, evaluator):
        """E1: the form clears a generated ID on a user change but keeps a
        loaded record's ID, so a stored ID no rule generates is no finding."""
        g, s = _specimen(skip=("diameter", "area"))
        g.remove((s, DYN.hasMaterial, None))
        g.remove((s, DYN.hasShape, None))
        assert _check(evaluator, g) == []

    def test_hidden_trigger_does_not_reveal_its_dependants(self, evaluator):
        """D3: a machined specimen storing a Custom orientation and a build
        angle: both are hidden, so both are visibility findings."""
        g, s = _specimen()
        g.add((s, DYN.hasManufacturingMethod, DYN.Machining))
        g.add((s, DYN.hasBuildOrientation, DYN.CustomOrientation))
        g.add((s, DYN.hasBuildAngle, Literal(30.0, datatype=XSD.double)))
        results = _check(evaluator, g)
        assert {(r.path, r.source_shape) for r in results} == {
            (str(DYN.hasBuildOrientation), str(GUI.specimen_c013)),
            (str(DYN.hasBuildAngle), str(GUI.specimen_c014)),
        }


# ============================================================================
# Recorded inputs: the bar wave speed moves in the catalog
# ============================================================================

_PULSE_PROPS = ("hasPulseDuration", "hasPulseLength", "hasPulseSpeed",
                "hasPulseStrainAmplitude", "hasPulseStressAmplitude")


def _shpb_test(evaluator, *, speed, speed_unc, striker=DYN.RCT_Striker):
    """A test saved when the catalog gave *speed* +/- *speed_unc* (today 5000 +/- 10).

    The expected values are written out here, not taken from the evaluator.
    """
    velocity, density, length = 20.0, 8000.0, 0.5
    rel = speed_unc / speed
    duration, strain = 2 * length / speed, velocity / (2 * speed)
    stress = density * speed * velocity / 2
    g, s = Graph(), DYN.RCT_TEST
    g.add((s, RDF.type, DYN.SHPBCompression))
    g.add((s, DYN.hasIncidentBar, DYN.RCT_Incident))
    g.add((s, DYN.hasStrikerBar, striker))
    _add_qv(g, s, DYN.hasStrikerVelocity, velocity, UNIT["M-PER-SEC"], QKDV.Velocity)
    dq = evaluator.ontology_manager.domain_queries
    for prop, si, unc in zip(
        _PULSE_PROPS, (duration, 2 * length, speed, strain, stress),
        (duration * rel, 0.0, speed_unc, strain * rel, stress * rel), strict=True,
    ):
        unit = evaluator.storage_unit(str(DYN[prop]))
        _add_qv(g, s, DYN[prop], dq.convert_si_to_unit(si, unit), URIRef(unit), QKDV.Dimensionless,
                round_significant(dq.convert_si_to_unit(unc, unit)) or None)
    return g, s


class TestRecordedWaveSpeed:

    def test_speed_equal_to_the_catalog_gives_nothing(self, evaluator):
        g, _ = _shpb_test(evaluator, speed=5000.0, speed_unc=10.0)
        assert _check(evaluator, g) == []

    @pytest.mark.parametrize("speed, unc", [(5050.0, 20.0), (4950.0, 0.0), (5000.0, 20.0)])
    def test_catalog_moved_on_is_information_only(self, evaluator, speed, unc):
        g, _ = _shpb_test(evaluator, speed=speed, speed_unc=unc)
        (finding,) = _check(evaluator, g)
        assert (finding.severity, finding.path, finding.source_shape) == (
            "Info", str(DYN.hasPulseSpeed), str(GUI.shpb_calc_003))
        assert f"{100 * (speed / 5000 - 1):+.2f} %" in finding.message

    def test_other_values_must_match_the_stored_speed(self, evaluator):
        """An amplitude taken from today's catalog beside an older speed is a violation."""
        g, s = _shpb_test(evaluator, speed=5050.0, speed_unc=20.0)
        node = g.value(s, DYN.hasPulseStressAmplitude)
        g.set((node, QUDT.numericValue, Literal(400.0, datatype=XSD.double)))   # rho*5000*V/2
        found = {(r.severity, r.path) for r in _check(evaluator, g)}
        assert found == {("Info", str(DYN.hasPulseSpeed)),
                         ("Violation", str(DYN.hasPulseStressAmplitude))}

    def test_wrong_striker_is_still_a_violation(self, evaluator):
        g, _ = _shpb_test(evaluator, speed=5050.0, speed_unc=20.0, striker=DYN.RCT_ShortStriker)
        assert {r.path for r in _check(evaluator, g) if r.severity == "Violation"} == {
            str(DYN.hasPulseDuration), str(DYN.hasPulseLength)}

    def test_missing_speed_is_a_violation_and_the_catalog_is_read(self, evaluator):
        g, s = _shpb_test(evaluator, speed=5050.0, speed_unc=20.0)
        g.remove((s, DYN.hasPulseSpeed, None))
        paths = {r.path for r in _check(evaluator, g) if r.severity == "Violation"}
        assert paths == {str(DYN[p]) for p in _PULSE_PROPS if p != "hasPulseLength"}

    def test_no_incident_bar_clears_the_speed_as_before(self, evaluator):
        g, s = _shpb_test(evaluator, speed=5000.0, speed_unc=10.0)
        g.remove((s, DYN.hasIncidentBar, None))
        paths = {r.path for r in _check(evaluator, g) if r.severity == "Violation"}
        assert paths == {str(DYN[p]) for p in _PULSE_PROPS if p != "hasPulseLength"}

    def test_values_being_entered_are_held_to_the_catalog(self, evaluator):
        """The headless services' path: no recorded copy, the catalog decides."""
        g, s = _shpb_test(evaluator, speed=5050.0, speed_unc=20.0)
        values = record_values(g, s, evaluator.ontology_manager.graph)
        outcome = evaluator.evaluate(str(DYN.SHPBCompression), values)
        findings = check_record(evaluator, str(s), values, outcome)
        assert str(DYN.hasPulseSpeed) in {f.path for f in findings}
        assert {f.severity for f in findings} == {"Violation"}


# ============================================================================
# Generated from the rules: a new rule needs no code change
# ============================================================================

_NEW_RULE = """
@prefix gui: <https://dynamat.utep.edu/ontology/gui#> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
gui:test_square_final a gui:Constraint ;
    gui:forClass dyn:Specimen ;
    gui:triggers dyn:hasFinalLength ;
    gui:whenValue gui:anyValue ;
    gui:calculationFunction "square_area" ;
    gui:calculationTarget dyn:hasFinalCrossSection ;
    gui:calculationInputs (dyn:hasFinalLength) ;
    gui:priority 900 .
"""


def test_a_new_calculation_rule_is_enforced_without_code_change(tmp_path, overlay_manager):
    """Rules dir = vocabulary + one synthetic rule: final cross-section = side**2."""
    shutil.copy(Config.ONTOLOGY_DIR / "constraints" / "gui_constraint_vocabulary.ttl", tmp_path)
    (tmp_path / "gui_test_rules.ttl").write_text(_NEW_RULE, encoding="utf-8")
    evaluator = RuleEvaluator(overlay_manager, constraint_manager=ConstraintManager(tmp_path))

    g = Graph()
    s = DYN.RCT_NEW
    g.add((s, RDF.type, DYN.Specimen))
    _add_qv(g, s, DYN.hasFinalLength, 5.0, UNIT.MilliM, QKDV.Length)
    node = _add_qv(g, s, DYN.hasFinalCrossSection, 25.0, UNIT.MilliM2, QKDV.Area)
    assert _check(evaluator, g) == []

    g.set((node, QUDT.numericValue, Literal(24.0, datatype=XSD.double)))
    results = _check(evaluator, g)
    assert [r.source_shape for r in results] == [str(GUI.test_square_final)]


# ============================================================================
# Real data
# ============================================================================

def test_frozen_fixture_records_pass(ontology_manager, ss316_0040_specimen_ttl,
                                     ss316_0040_test_ttl, monkeypatch):
    """The fixture's pulse values were derived from the C350 Literature wave
    speed; once a Consensus value exists (the user catalog's, since
    2026-10-27) the rules read it instead (``PREFER_CONSENSUS_VALUES``) and
    every pre-switch record differs by ~0.24 %.  The fixture is checked
    against the reading it was saved under."""
    monkeypatch.setattr(Config, "PREFER_CONSENSUS_VALUES", False)
    evaluator = RuleEvaluator(ontology_manager)
    for path in (ss316_0040_specimen_ttl, ss316_0040_test_ttl):
        g = Graph()
        g.parse(path, format="turtle")
        assert _check(evaluator, g) == [], path.name


_LIVE = Config.SPECIMENS_DIR / "DYNML-A356-0001"


@pytest.mark.skipif(not _LIVE.exists(), reason="user data tree not present")
def test_live_specimen_and_shpb_test_pass(ontology_manager, monkeypatch):
    """A batch-linked cylinder and its SHPB test (pulse values with nested
    uncertainties), read-only from the data tree.  Saved before the
    Consensus wave speed was preferred, so checked against the Literature
    reading (see ``test_frozen_fixture_records_pass``)."""
    monkeypatch.setattr(Config, "PREFER_CONSENSUS_VALUES", False)
    evaluator = RuleEvaluator(ontology_manager)
    for path in sorted(_LIVE.glob("*.ttl")):
        g = Graph()
        g.parse(path, format="turtle")
        assert _check(evaluator, g) == [], path.name


# ============================================================================
# Qt-free gate
# ============================================================================

def test_gate_validates_with_pyqt6_blocked():
    """InputContract + the rule check run in an interpreter without PyQt6."""
    probe = textwrap.dedent("""
        import sys, logging
        sys.modules["PyQt6"] = None
        logging.disable(logging.WARNING)
        from rdflib import BNode, Graph, Literal, Namespace
        from rdflib.namespace import RDF, XSD
        from dynamat.ontology.input_contract import InputContract
        from dynamat.ontology.manager import OntologyManager
        DYN = Namespace("https://dynamat.utep.edu/ontology#")
        QUDT = Namespace("http://qudt.org/schema/qudt/")
        g = Graph()
        s = DYN.QF_S
        g.add((s, RDF.type, DYN.Specimen))
        g.add((s, DYN.hasShape, DYN.CylindricalShape))
        node = BNode()
        g.add((s, DYN.hasOriginalWidth, node))
        g.add((node, RDF.type, QUDT.QuantityValue))
        g.add((node, QUDT.numericValue, Literal(3.0, datatype=XSD.double)))
        report = InputContract.from_ontology_manager(OntologyManager()).validate_graph(
            g, merge_ontology=False)
        assert any(v.source_shape and v.source_shape.endswith("specimen_c005")
                   for v in report.errors), report.raw_text
        assert not any(name.startswith("PyQt6.") for name in sys.modules)
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("ok")
