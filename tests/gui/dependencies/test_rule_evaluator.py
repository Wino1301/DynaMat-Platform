"""Unit tests for dynamat.gui.dependencies.rule_evaluator.

``RuleEvaluator`` runs the shipped ``gui:`` form rules over one record's
values without Qt and reports the outcome the save gate compares
against.  Every test loads the REAL rules (``ontology/constraints``) and
the session ``ontology_manager``; records are plain property-URI dicts.
Individuals a rule reads (batches, bars, materials) are synthetic and
live in an overlay copy of the ontology graph, so the tests do not
depend on the user-data catalog.

Validates that:
- ``record_values`` reads URIs, literals, measurement blank nodes and
  multi-valued properties the way the form loads them.
- ``widget_kind`` / ``empty_widget_value`` / ``as_widget_value`` read an
  absent field as the widget's empty state (``0.0`` for a measurement,
  the combo placeholder, ``None`` for an empty multi-select).
- ``should_apply_inverse`` inverts single-direction visibility rules and
  filters only.
- Rules are collected along the ``rdfs:subClassOf`` chain and run in
  descending priority (a ``dyn:StrikerBar`` gets ``gui:bar_c001``).
- Visibility: a cylinder hides width / length / thickness / gauge
  length; no shape hides every dimension (``gui:specimen_c011``); a
  single-direction rule's inverse hides its fields.
- Calculation: the cross-section and its propagated uncertainty come
  out in the target's ``dyn:hasUnit``; a missing input yields
  ``inputs_missing``; nested inputs follow bar -> material links and
  carry their uncertainties into the pulse formulas.
- Population copies a batch's values (read-only) and re-runs the rules
  of every field it fills, so AM visibility follows the batch's method;
  a dangling batch reference populates nothing.
- Generation yields the ID pattern for the record's material code; a
  filter rule is active only while its condition holds.
- A ``gui:triggers`` / ``gui:whenValue`` count mismatch is recorded as an
  evaluation error, not raised.
- Importing the evaluator does not load PyQt6.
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
from dynamat.gui.dependencies.constraint_manager import ConstraintManager
from dynamat.gui.dependencies.rule_evaluator import (
    RuleEvaluator,
    as_widget_value,
    empty_widget_value,
    record_values,
    should_apply_inverse,
    widget_kind,
)
from dynamat.ontology.manager import OntologyManager

DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")

SPECIMEN = str(DYN.Specimen)

_INDIVIDUALS_TTL = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .

dyn:RET_Material a dyn:Material ;
    dyn:hasMaterialCode "RETMAT" ;
    dyn:hasWaveSpeed [ a qudt:QuantityValue ; qudt:numericValue 5000.0 ;
                       qudt:unit unit:M-PER-SEC ; qudt:standardUncertainty 50.0 ] ;
    dyn:hasDensity [ a qudt:QuantityValue ; qudt:numericValue 8.0 ;
                     qudt:unit unit:GM-PER-CentiM3 ; qudt:standardUncertainty 0.08 ] .

dyn:RET_Composite a dyn:Composite ; dyn:hasMaterialCode "RETCMP" .

dyn:RET_Batch a dyn:SpecimenBatchID ;
    dyn:hasMaterial dyn:RET_Material ;
    dyn:hasManufacturingMethod dyn:3DPrinting ;
    dyn:hasBuildOrientation dyn:CustomOrientation ;
    dyn:hasLayerThickness [ a qudt:QuantityValue ; qudt:numericValue 50.0 ;
                            qudt:unit unit:MicroM ] .

dyn:RET_StrikerBar a dyn:StrikerBar ;
    dyn:hasMaterial dyn:RET_Material ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue 500.0 ;
                            qudt:unit unit:MilliM ; qudt:standardUncertainty 0.5 ] .

dyn:RET_IncidentBar a dyn:IncidentBar ; dyn:hasMaterial dyn:RET_Material .
"""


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


def _qv(value, unit, uncertainty=None):
    d = {"pattern": "quantity_value", "value": value, "unit": str(UNIT[unit])}
    if uncertainty is not None:
        d["uncertainty"] = uncertainty
    return d


def _cylinder(diameter=6.35, uncertainty=0.01, **extra):
    values = {str(DYN.hasShape): str(DYN.CylindricalShape),
              str(DYN.hasMaterial): str(DYN.RET_Material)}
    if diameter is not None:
        values[str(DYN.hasOriginalDiameter)] = _qv(diameter, "MilliM", uncertainty)
    values.update({str(k): v for k, v in extra.items()})
    return values


# ============================================================================
# Pure helpers
# ============================================================================

class TestRecordValues:

    def test_reads_uris_literals_measurements_and_lists(self):
        g = Graph()
        s = DYN.S1
        qv = BNode()
        g.add((s, RDF.type, DYN.Specimen))
        g.add((s, DYN.hasShape, DYN.CylindricalShape))
        g.add((s, DYN.hasSpecimenID, Literal("DYNML-X-0001", datatype=XSD.string)))
        g.add((s, DYN.hasOriginalDiameter, qv))
        g.add((qv, RDF.type, QUDT.QuantityValue))
        g.add((qv, QUDT.numericValue, Literal(6.35, datatype=XSD.double)))
        g.add((qv, QUDT.unit, UNIT.MilliM))
        g.add((s, DYN.hasManufacturingMethod, DYN.Casting))
        g.add((s, DYN.hasManufacturingMethod, DYN.Machining))

        values = record_values(g, s)

        assert str(RDF.type) not in values
        assert values[str(DYN.hasShape)] == str(DYN.CylindricalShape)
        assert values[str(DYN.hasSpecimenID)] == "DYNML-X-0001"
        assert values[str(DYN.hasOriginalDiameter)]["value"] == 6.35
        assert sorted(values[str(DYN.hasManufacturingMethod)]) == sorted(
            [str(DYN.Casting), str(DYN.Machining)])


class TestWidgetValues:
    """Absent fields read as the widget's empty state."""

    def _meta(self, evaluator, local):
        return evaluator.form_fields(SPECIMEN)[str(DYN[local])]

    def test_kinds_follow_the_widget_factory(self, evaluator):
        assert widget_kind(self._meta(evaluator, "hasOriginalDiameter")) == "measurement"
        assert widget_kind(self._meta(evaluator, "hasShape")) == "object_combo"
        assert widget_kind(self._meta(evaluator, "hasManufacturingMethod")) == "object_multi"
        assert widget_kind(None) == "none"

    def test_empty_states(self, evaluator):
        assert empty_widget_value(self._meta(evaluator, "hasOriginalDiameter")) == 0.0
        assert empty_widget_value(self._meta(evaluator, "hasShape")) == "(Select...)"
        assert empty_widget_value(self._meta(evaluator, "hasManufacturingMethod")) is None

    def test_stored_values_read_as_widget_values(self, evaluator):
        assert as_widget_value(_qv(6.35, "MilliM"), self._meta(evaluator, "hasOriginalDiameter")) == 6.35
        assert as_widget_value(str(DYN.Casting), self._meta(evaluator, "hasManufacturingMethod")) == [
            str(DYN.Casting)]


class TestShouldApplyInverse:

    def test_single_direction_and_filters_invert(self, evaluator):
        rules = {r.uri: r for r in evaluator.constraints_for_class(SPECIMEN)}
        assert should_apply_inverse(rules[str(GUI.specimen_c013)])      # show only
        assert should_apply_inverse(rules[str(GUI.specimen_c021)])      # filter
        assert not should_apply_inverse(rules[str(GUI.specimen_c005)])  # show + hide
        assert not should_apply_inverse(rules[str(GUI.specimen_c001)])  # generation


# ============================================================================
# Rule collection
# ============================================================================

class TestRuleCollection:

    def test_specimen_rules_run_in_descending_priority(self, evaluator):
        rules = evaluator.constraints_for_class("dyn:Specimen")
        priorities = [r.priority for r in rules]
        assert priorities == sorted(priorities, reverse=True)
        assert str(GUI.specimen_c005) in {r.uri for r in rules}

    def test_subclass_inherits_ancestor_rules(self, evaluator):
        """gui:bar_c001 is declared on dyn:Bar and reaches dyn:StrikerBar."""
        assert str(DYN.Bar) in evaluator.class_chain(str(DYN.StrikerBar))
        uris = {r.uri for r in evaluator.constraints_for_class(str(DYN.StrikerBar))}
        assert str(GUI.bar_c001) in uris

    def test_governed_classes_keep_the_most_specific(self, evaluator):
        assert evaluator.governed_classes([str(DYN.Bar), str(DYN.StrikerBar)]) == [
            str(DYN.StrikerBar)]
        assert evaluator.governed_classes([str(DYN.Material)]) == []


# ============================================================================
# Visibility
# ============================================================================

class TestVisibility:

    def test_cylinder_shows_diameter_hides_rectangular_dimensions(self, evaluator):
        outcome = evaluator.evaluate(SPECIMEN, _cylinder())
        assert outcome.visibility[str(DYN.hasOriginalDiameter)] is True
        for local in ("hasOriginalWidth", "hasOriginalLength",
                      "hasOriginalThickness", "hasOriginalGaugeLength"):
            assert outcome.is_hidden(str(DYN[local])), local
        rule, inverted = outcome.visibility_source[str(DYN.hasOriginalWidth)]
        assert rule.uri == str(GUI.specimen_c005) and inverted is False

    def test_cylinder_without_diameter_still_hides_rectangular_dimensions(self, evaluator):
        """An empty measurement widget reads 0.0, which gui:anyValue matches."""
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(diameter=None))
        assert outcome.is_hidden(str(DYN.hasOriginalWidth))

    def test_no_shape_hides_every_dimension(self, evaluator):
        outcome = evaluator.evaluate(SPECIMEN, {str(DYN.hasMaterial): str(DYN.RET_Material)})
        for local in ("hasOriginalDiameter", "hasOriginalCrossSection", "hasFinalMass"):
            assert outcome.is_hidden(str(DYN[local])), local

    def test_inverse_hides_single_direction_fields(self, evaluator):
        """gui:specimen_c017 shows heat-treatment details only for treated specimens."""
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(**{
            DYN.hasHeatTreatment: str(DYN.AsReceivedHT)}))
        rule, inverted = outcome.visibility_source[str(DYN.hasHeatTreatmentTemperature)]
        assert outcome.is_hidden(str(DYN.hasHeatTreatmentTemperature))
        assert rule.uri == str(GUI.specimen_c017) and inverted is True


# ============================================================================
# Calculation
# ============================================================================

class TestCalculation:

    def test_cross_section_and_uncertainty_in_storage_unit(self, evaluator):
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(6.35, 0.01))
        calc = outcome.calculations[str(DYN.hasOriginalCrossSection)]
        area = math.pi * (6.35 / 2) ** 2
        assert calc.status == "computed"
        assert calc.unit == str(UNIT.MilliM2)
        assert calc.value == pytest.approx(area, rel=1e-9)
        assert calc.uncertainty == pytest.approx(area * 2 * 0.01 / 6.35, rel=1e-9)

    def test_input_in_other_unit_converts_through_si(self, evaluator):
        """A diameter stored in inches gives the same area in mm2."""
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(0.25, None, **{
            DYN.hasOriginalDiameter: _qv(0.25, "IN")}))
        calc = outcome.calculations[str(DYN.hasOriginalCrossSection)]
        assert calc.value == pytest.approx(math.pi * (6.35 / 2) ** 2, rel=1e-9)
        assert calc.uncertainty == 0.0

    def test_missing_input_is_inputs_missing(self, evaluator):
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(diameter=None))
        calc = outcome.calculations[str(DYN.hasOriginalCrossSection)]
        assert calc.status == "inputs_missing"
        assert calc.missing_inputs == (str(DYN.hasOriginalDiameter),)

    def test_nested_inputs_carry_their_uncertainty(self, evaluator):
        """Pulse duration T = 2L/C through bar -> material, with u(L) and u(C)."""
        record = {
            str(DYN.hasStrikerBar): str(DYN.RET_StrikerBar),
            str(DYN.hasIncidentBar): str(DYN.RET_IncidentBar),
            str(DYN.hasStrikerVelocity): _qv(20.0, "M-PER-SEC", 0.1),
        }
        outcome = evaluator.evaluate(str(DYN.SHPBCompression), record)
        duration = outcome.calculations[str(DYN.hasPulseDuration)]
        expected = 2 * 0.5 / 5000.0 * 1e3                     # ms
        assert duration.unit == str(UNIT.MilliSEC)
        assert duration.value == pytest.approx(expected, rel=1e-9)
        assert duration.uncertainty == pytest.approx(
            expected * math.hypot(0.5 / 500.0, 50.0 / 5000.0), rel=1e-9)
        stress = outcome.calculations[str(DYN.hasPulseStressAmplitude)]
        assert stress.value == pytest.approx(0.5 * 8000.0 * 5000.0 * 20.0 / 1e6, rel=1e-9)

    def test_unknown_bar_makes_the_calculation_unverifiable(self, evaluator):
        record = {str(DYN.hasStrikerBar): str(DYN.RET_NoSuchBar),
                  str(DYN.hasIncidentBar): str(DYN.RET_IncidentBar),
                  str(DYN.hasStrikerVelocity): _qv(20.0, "M-PER-SEC")}
        outcome = evaluator.evaluate(str(DYN.SHPBCompression), record)
        assert outcome.calculations[str(DYN.hasPulseLength)].status == "unverifiable"


# ============================================================================
# Population, generation, filter
# ============================================================================

class TestPopulation:

    def test_batch_values_are_copied_read_only(self, evaluator):
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(**{
            DYN.hasSpecimenBatchID: str(DYN.RET_Batch)}))
        material = outcome.populations[str(DYN.hasMaterial)]
        assert material.read_only is True
        assert material.expected == str(DYN.RET_Material)
        assert outcome.populations[str(DYN.hasMoldTemperature)].expected is None

    def test_populated_trigger_reruns_dependent_rules(self, evaluator):
        """The batch is 3D-printed with a custom orientation: AM fields and
        the build angle become visible although the specimen stores neither."""
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(**{
            DYN.hasSpecimenBatchID: str(DYN.RET_Batch)}))
        assert outcome.visibility[str(DYN.hasLayerThickness)] is True
        assert outcome.visibility[str(DYN.hasBuildAngle)] is True
        assert outcome.is_hidden(str(DYN.hasMoltenMetalTemperature))

    def test_dangling_batch_populates_nothing(self, evaluator):
        outcome = evaluator.evaluate(SPECIMEN, _cylinder(**{
            DYN.hasSpecimenBatchID: str(DYN.RET_NoSuchBatch)}))
        assert outcome.populations == {}


class TestGenerationAndFilter:

    def test_specimen_id_pattern_uses_the_material_code(self, evaluator):
        outcome = evaluator.evaluate(SPECIMEN, _cylinder())
        pattern = outcome.generations[str(DYN.hasSpecimenID)].pattern
        assert pattern.fullmatch("DYNML-RETMAT-0042")
        assert not pattern.fullmatch("DYNML-OTHER-0042")

    def test_composite_material_activates_the_structure_filter(self, evaluator):
        composite = evaluator.evaluate(SPECIMEN, _cylinder(**{
            DYN.hasMaterial: str(DYN.RET_Composite)}))
        monolithic = evaluator.evaluate(SPECIMEN, _cylinder())
        assert str(GUI.specimen_c021) in composite.filters
        assert str(GUI.specimen_c021) not in monolithic.filters


# ============================================================================
# Authoring errors + Qt-free import
# ============================================================================

_BAD_RULE = """
@prefix gui: <https://dynamat.utep.edu/ontology/gui#> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
gui:test_bad a gui:Constraint ;
    gui:forClass dyn:Specimen ;
    gui:triggers (dyn:hasShape dyn:hasMaterial dyn:hasSurfaceFinish) ;
    gui:whenValue (dyn:CylindricalShape gui:anyValue) ;
    gui:hideFields (dyn:hasOriginalMass) ;
    gui:priority 50 .
"""


def test_count_mismatch_is_recorded_not_raised(tmp_path, overlay_manager):
    """Three triggers against two whenValues is a TTL authoring error."""
    shutil.copy(Config.ONTOLOGY_DIR / "constraints" / "gui_constraint_vocabulary.ttl", tmp_path)
    (tmp_path / "gui_test_rules.ttl").write_text(_BAD_RULE, encoding="utf-8")
    evaluator = RuleEvaluator(overlay_manager,
                              constraint_manager=ConstraintManager(tmp_path))
    outcome = evaluator.evaluate(SPECIMEN, _cylinder(**{
        DYN.hasSurfaceFinish: str(DYN.PolishedFinish)}))
    assert [uri for uri, _ in outcome.errors] == [str(GUI.test_bad)]
    assert str(DYN.hasOriginalMass) not in outcome.visibility


def test_evaluator_imports_without_pyqt6():
    """The save gate imports the evaluator; it must not need Qt."""
    probe = textwrap.dedent("""
        import sys
        sys.modules["PyQt6"] = None
        from dynamat.gui.dependencies.rule_evaluator import RuleEvaluator
        import dynamat.gui.dependencies as deps
        assert deps.RuleEvaluator is RuleEvaluator
        assert not any(name.startswith("PyQt6.") for name in sys.modules)
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
