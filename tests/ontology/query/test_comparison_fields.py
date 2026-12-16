"""Tests for dynamat.ontology.query.comparison_fields.

Which values a set of tests can be colored by, read from small records
against the real ontology.

Validates that:
- Measurements, plain numbers with a form name and links to catalog
  entries are read; analysis settings, record links, stamps and texts
  are not.
- A measurement is converted to its property's unit, and left out when it
  cannot be.
- Of a gate reading and a pulse-determined striker velocity, the
  determined one is the test's (the property's read order).
- A specimen's inherited values come from its batch.
- Curve values are taken inside the window only.
- Only values that differ as shown are listed, named by the ontology, in
  the order curve, test, specimen; a category with too many names is not.
- ``among`` keeps a category's names, ``tag`` appends name and unit.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdflib import Graph

from dynamat.ontology.query import comparison_fields as cf
from dynamat.ontology.query.comparison_fields import ComparisonField

DYN = "https://dynamat.utep.edu/ontology#"
PREFIXES = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""
TEST, SPECIMEN = DYN + "T1", DYN + "S1"


def _quantity(value, unit):
    return f'[ a qudt:QuantityValue ; qudt:numericValue "{value}"^^xsd:double ; qudt:unit {unit} ]'


def _values(om, test="", specimen=""):
    """Values of one test whose records hold the given Turtle statements."""
    text = PREFIXES
    if test:
        text += f"dyn:T1 {test} .\n"
    if specimen:
        text += f"dyn:S1 {specimen} .\n"
    return cf.record_values(om, Graph().parse(data=text, format="turtle"), TEST, SPECIMEN)


def _test_key(local):
    return (cf.TEST, DYN + local)


def _specimen_key(local):
    return (cf.SPECIMEN, DYN + local)


class TestRecordValues:

    def test_a_measurement(self, ontology_manager):
        values = _values(
            ontology_manager, test=f"dyn:hasStrikerVelocity {_quantity(21.7, 'unit:M-PER-SEC')}")
        assert values == {_test_key("hasStrikerVelocity"): pytest.approx(21.7)}

    @pytest.mark.parametrize("gate, pulse", [(21.7, 20.9), (20.9, 21.7)])
    def test_the_determined_striker_velocity_first(self, ontology_manager, gate, pulse):
        reading, determined = (
            _quantity(value, "unit:M-PER-SEC").replace("QuantityValue ;", f"QuantityValue, dyn:{role} ;")
            for value, role in ((gate, "MeasuredValue"), (pulse, "DeterminedValue")))
        values = _values(ontology_manager, test=f"dyn:hasStrikerVelocity {reading}, {determined}")
        assert values == {_test_key("hasStrikerVelocity"): pytest.approx(pulse)}

    def test_converted_to_the_property_unit(self, ontology_manager):
        values = _values(
            ontology_manager, specimen=f"dyn:hasOriginalHeight {_quantity(0.25, 'unit:IN')}")
        assert values == {_specimen_key("hasOriginalHeight"): pytest.approx(6.35)}

    def test_unknown_unit_is_left_out(self, ontology_manager):
        assert _values(
            ontology_manager,
            specimen=f"dyn:hasOriginalHeight {_quantity(1.0, 'unit:NoSuchUnit')}") == {}

    def test_a_unit_alone_admits_a_measurement(self, ontology_manager):
        # dyn:hasPulseRiseTime has a unit but no place in a form.
        values = _values(
            ontology_manager, test=f"dyn:hasPulseRiseTime {_quantity(16.1, 'unit:MicroSEC')}")
        assert values == {_test_key("hasPulseRiseTime"): pytest.approx(16.1)}

    def test_a_number_with_a_form_name(self, ontology_manager):
        values = _values(
            ontology_manager, specimen='dyn:hasPhase1VolumeFraction "0.33"^^xsd:double')
        assert values == {_specimen_key("hasPhase1VolumeFraction"): pytest.approx(0.33)}

    def test_a_catalog_entry_by_its_label(self, ontology_manager):
        values = _values(ontology_manager, specimen="dyn:hasMaterial dyn:SS316")
        assert values == {_specimen_key("hasMaterial"): "SS316"}

    @pytest.mark.parametrize("statement", [
        "dyn:performedOn dyn:S1",                           # a record, not a catalog entry
        'dyn:hasTestID "T1"',                               # a text
        "dyn:hasAlignmentParams [ dyn:hasResponseEndIndex 12000 ]",     # an analysis setting
        'dyn:hasCreatedDate "2026-12-15T10:00:00"^^xsd:dateTime',
    ])
    def test_not_offered(self, ontology_manager, statement):
        assert _values(ontology_manager, test=statement) == {}

    def test_record_links_of_a_specimen(self, ontology_manager):
        assert _values(
            ontology_manager,
            specimen="dyn:hasSHPBCompressionTest dyn:T1 ; dyn:hasModel dyn:M1") == {}

    def test_inherited_from_the_batch(self, ontology_manager):
        graph = ontology_manager.graph
        statements = list(Graph().parse(
            data=PREFIXES + "dyn:BATCH_CF_TEST dyn:hasManufacturingMethod dyn:CF_TEST_Casting .\n",
            format="turtle"))
        for triple in statements:
            graph.add(triple)
        try:
            values = _values(ontology_manager, specimen="dyn:hasSpecimenBatchID dyn:BATCH_CF_TEST")
        finally:
            for triple in statements:
                graph.remove(triple)
        assert values == {
            _specimen_key("hasManufacturingMethod"): "CF_TEST_Casting",
            _specimen_key("hasSpecimenBatchID"): "BATCH_CF_TEST",
        }

    def test_without_a_record(self, ontology_manager):
        assert cf.record_values(ontology_manager, Graph(), None, None) == {}


class TestCurveValues:

    def test_window_only(self):
        values = cf.curve_values(
            stress=np.array([0.0, 400.0, 500.0, 900.0]),
            strain=np.array([0.0, 0.1, 0.2, 0.3]),
            strain_rate=np.array([0.0, -1000.0, -2000.0, -10.0]),
            window=np.array([False, True, True, False]),
        )
        assert values == {
            cf.MEAN_STRAIN_RATE: 1500.0, cf.PEAK_STRESS: 500.0, cf.MAX_STRAIN: 0.2}

    def test_empty_window(self):
        empty = np.zeros(3)
        assert cf.curve_values(empty, empty, empty, np.zeros(3, dtype=bool)) == {}

    def test_not_a_number_is_left_out(self):
        one = np.ones(1)
        values = cf.curve_values(one, one, np.array([np.nan]), np.ones(1, dtype=bool))
        assert cf.MEAN_STRAIN_RATE not in values and cf.PEAK_STRESS in values


class TestDifferingFields:

    def _fields(self, om, records, **kwargs):
        return cf.differing_fields(om, records, **{"max_categories": 8} | kwargs)

    def test_named_by_the_ontology_in_form_order(self, ontology_manager):
        velocity, height = _test_key("hasStrikerVelocity"), _specimen_key("hasOriginalHeight")
        material = _specimen_key("hasMaterial")
        fields = self._fields(ontology_manager, [
            {height: 6.3, velocity: 18.0, material: "SS316", cf.PEAK_STRESS: 900.0},
            {height: 6.4, velocity: 21.0, material: "A356", cf.PEAK_STRESS: 950.0},
        ])
        assert [f.label for f in fields] == [
            "Peak True Stress (MPa)", "Striker Velocity (m/s)",
            "Material", "Original Height (mm)"]
        assert fields[1].values == (18.0, 21.0)
        assert fields[2].names == ("A356", "SS316")

    def test_a_missing_value_is_none(self, ontology_manager):
        key = _test_key("hasStrikerVelocity")
        (field,) = self._fields(ontology_manager, [{key: 18.0}, {}, {key: 21.0}])
        assert field.values == (18.0, None, 21.0)

    def test_equal_as_shown_is_not_listed(self, ontology_manager):
        key = _test_key("hasStrikerVelocity")
        assert self._fields(ontology_manager, [{key: 18.00001}, {key: 18.00002}]) == []
        assert self._fields(ontology_manager, [{key: 18.0}, {}]) == []

    def test_always_listed(self, ontology_manager):
        records = [{cf.MEAN_STRAIN_RATE: 900.0}, {cf.MEAN_STRAIN_RATE: 900.0}]
        assert self._fields(ontology_manager, records) == []
        (field,) = self._fields(ontology_manager, records, always=[cf.MEAN_STRAIN_RATE])
        assert field.label == "Mean Strain Rate (/s)"

    def test_too_many_categories(self, ontology_manager):
        key = _specimen_key("hasMaterial")
        records = [{key: name} for name in "abc"]
        assert self._fields(ontology_manager, records, max_categories=2) == []
        assert len(self._fields(ontology_manager, records, max_categories=3)) == 1


class TestComparisonField:

    def test_tag(self):
        number = ComparisonField((cf.TEST, "v"), "Velocity", "m/s", (21.694, None, 4953.31))
        assert number.tag("T1", 0) == "T1, 21.69 m/s"
        assert number.tag("T2", 1) == "T2"
        assert number.tag("T3", 2) == "T3, 4953 m/s"
        assert ComparisonField((cf.TEST, "a"), "Strain", "", (0.0025,)).tag("T", 0) == "T, 0.0025"
        category = ComparisonField((cf.SPECIMEN, "m"), "Material", "", ("SS316",), ("SS316",))
        assert category.tag("T1", 0) == "T1, SS316"

    def test_unit_already_in_the_name(self):
        field = ComparisonField((cf.SPECIMEN, "m"), "Original Mass (g)", "g", (1.0,))
        assert field.label == "Original Mass (g)"

    def test_among_keeps_the_names(self):
        field = ComparisonField((cf.SPECIMEN, "m"), "Material", "", ("a", "b", "b"), ("a", "b"))
        some = field.among([1, 2])
        assert some.values == ("b", "b")
        assert some.names == ("a", "b")
