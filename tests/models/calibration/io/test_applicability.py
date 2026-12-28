"""Tests for dynamat.models.calibration.io.applicability.

``applicability_conditions`` is the one producer of a card's
``applicability`` payload; the fit writer, the PINN ensemble runner and the
calibration wizard all call it.

Validates that:
- each range names its own property, so strain and T* (both dimensionless)
  can be told apart;
- a missing range, or no dataset at all, gives no condition;
- the quantity kinds and units are the ones the ontology declares for the
  properties.

And, for the consumers (2026-12-27):
- ``read_ranges`` reads the three ranges a card states, and is falsy for a
  card that states none;
- a value warns only beyond the range by more than ``_EDGE_MARGIN`` of its
  width, the strain rate measured in log10;
- a history warns only when more than ``_SHARE_THRESHOLD`` of its samples
  in the window are out, its zero-rate samples left out;
- a dataset's span warns against a bounds card's only where it is wider;
- each warning reads as a sentence naming the quantity, the value and the
  range.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from rdflib import RDFS, Graph

from dynamat.models.calibration.io.applicability import (
    _EDGE_MARGIN,
    _RANGES,
    _SHARE_THRESHOLD,
    ApplicabilityRanges,
    RangeWarning,
    applicability_conditions,
    check_history,
    check_span,
    check_value,
    read_ranges,
)

#: The SS316 cards' ranges (rounded).
_SS316 = ApplicabilityRanges(strain=(0.002, 0.41), strain_rate=(218.3, 4743.5), tstar=(6.4e-5, 0.08))

_DATASET = SimpleNamespace(
    strain_range=(0.002, 0.41), strain_rate_range=(218.0, 4743.0), T_star_range=(0.0, 0.08))


def test_each_range_names_its_property():
    assert {c["property"]: (c["lower"], c["upper"]) for c in applicability_conditions(_DATASET)} == {
        "dyn:hasApplicableStrainRange": (0.002, 0.41),
        "dyn:hasApplicableStrainRateRange": (218.0, 4743.0),
        "dyn:hasApplicableTstarRange": (0.0, 0.08),
    }


def test_a_missing_range_gives_no_condition():
    (condition,) = applicability_conditions(SimpleNamespace(strain_range=(0.0, 0.5)))
    assert condition == {
        "property": "dyn:hasApplicableStrainRange", "quantity_kind": "qkdv:DimensionlessRatio",
        "lower": 0.0, "upper": 0.5, "unit": "unit:UNITLESS",
    }
    assert applicability_conditions(SimpleNamespace()) == []
    assert applicability_conditions(None) == []


def test_kinds_and_units_are_the_declared_ones(ontology_manager):
    ns, graph = ontology_manager.namespace_manager, ontology_manager.graph
    for _attribute, prop, quantity_kind, unit in _RANGES:
        ref = ns.resolve_prefixed_uri(prop)
        assert graph.value(ref, ns.QUDT.hasQuantityKind) == ns.resolve_prefixed_uri(quantity_kind)
        assert str(graph.value(ref, ns.DYN.hasUnit)) == unit
        assert (ref, RDFS.subPropertyOf, ns.DYN.hasApplicabilityCondition) in graph


def test_read_ranges_reads_what_the_writer_wrote(ontology_manager):
    """The ranges a card writer wrote come back as they went in."""
    from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter

    writer = CalibrationTTLWriter(ontology_manager)
    graph = Graph()
    card = ontology_manager.namespace_manager.DYN.TestCard
    for condition in applicability_conditions(_DATASET):
        writer._write_applicability_condition(graph, card, condition)
    assert read_ranges(graph, card) == ApplicabilityRanges(
        strain=(0.002, 0.41), strain_rate=(218.0, 4743.0), tstar=(0.0, 0.08))
    assert not read_ranges(Graph(), card)


class TestEdgeRule:
    """``check_value``: in range, within the margin, beyond it."""

    def test_inside_and_within_the_margin_do_not_warn(self):
        assert check_value(_SS316, "strain", 0.30) is None
        width = 0.41 - 0.002
        assert check_value(_SS316, "strain", 0.41 + 0.9 * _EDGE_MARGIN * width) is None
        assert check_value(_SS316, "strain", 0.41 + 1.1 * _EDGE_MARGIN * width) is not None

    def test_the_rate_margin_is_measured_in_log10(self):
        # 218.3-4743.5 /s spans 1.337 decades: the margin is 0.134 of one.
        lo, hi = 218.3 / 10 ** (_EDGE_MARGIN * np.log10(4743.5 / 218.3)), 4743.5 * 10 ** (
            _EDGE_MARGIN * np.log10(4743.5 / 218.3))
        assert lo == pytest.approx(160.4, abs=0.5) and hi == pytest.approx(6454, abs=5)
        assert check_value(_SS316, "strain_rate", 170.0) is None
        assert check_value(_SS316, "strain_rate", 150.0).value == 150.0
        assert check_value(_SS316, "strain_rate", 6300.0) is None
        assert check_value(_SS316, "strain_rate", 6600.0) is not None

    def test_a_range_the_card_does_not_state_is_not_checked(self):
        assert check_value(ApplicabilityRanges(strain=(0.0, 0.4)), "tstar", 0.9) is None


class TestHistory:
    """``check_history``: the share of the window that is out decides."""

    def test_a_few_samples_out_do_not_warn(self):
        rate = np.full(100, 1000.0)
        rate[: int(100 * _SHARE_THRESHOLD)] = 9000.0
        assert check_history(_SS316, strain_rate=rate) == []

    def test_more_than_the_share_warns_with_the_extreme(self):
        rate = np.full(100, 1000.0)
        rate[:10] = np.linspace(7000.0, 9000.0, 10)
        (warning,) = check_history(_SS316, strain_rate=rate)
        assert (warning.quantity, warning.kind) == ("strain_rate", "history")
        assert warning.value == 9000.0 and warning.share == pytest.approx(0.10)

    def test_zero_rates_and_the_sign_do_not_count(self):
        rate = -np.full(100, 1000.0)
        rate[:50] = 0.0  # the ramp into the pulse, no rate yet
        assert check_history(_SS316, strain_rate=rate) == []

    def test_only_the_window_is_checked(self):
        tstar = np.concatenate([np.full(50, 0.05), np.full(50, 0.5)])
        window = np.arange(100) < 50
        assert check_history(_SS316, tstar=tstar, window=window) == []
        (warning,) = check_history(_SS316, tstar=tstar)
        assert warning.value == 0.5 and warning.share == pytest.approx(0.5)

    def test_each_quantity_given_is_checked(self):
        found = check_history(
            _SS316, strain=np.full(10, 0.9), strain_rate=np.full(10, 100.0), tstar=np.full(10, 0.01))
        assert [w.quantity for w in found] == ["strain", "strain_rate"]


class TestSpan:
    """``check_span``: a bounds card against the tests now selected."""

    _CARD = ApplicabilityRanges(strain=(0.002, 0.41), strain_rate=(964.7, 4743.5), tstar=(6.4e-5, 0.08))

    def test_a_narrower_dataset_does_not_warn(self):
        assert check_span(self._CARD, ApplicabilityRanges(
            strain=(0.01, 0.3), strain_rate=(1200.0, 3000.0), tstar=(0.001, 0.05))) == []

    def test_a_test_near_the_edge_does_not_warn(self):
        assert check_span(self._CARD, ApplicabilityRanges(strain_rate=(900.0, 4743.5))) == []

    def test_a_wider_dataset_warns_per_edge(self):
        (warning,) = check_span(self._CARD, ApplicabilityRanges(strain_rate=(600.0, 4743.5)))
        assert (warning.kind, warning.value) == ("span", 600.0)


def test_warnings_read_as_sentences():
    assert str(RangeWarning("strain_rate", 218.3, 4743.5, 9000.0, "history", 0.12)) == (
        "The strain rate reaches 9000 /s on 12% of the loading window, above the card's "
        "range of 218.3-4744 /s.")
    assert str(RangeWarning("tstar", 6.4e-5, 0.08, 0.15)) == (
        "The T* 0.15 is above the card's range of 6.4e-05-0.08.")
    assert str(RangeWarning("strain_rate", 964.7, 4743.5, 600.0, "span")) == (
        "The tests' strain rate reaches 600 /s, below the 964.7-4744 /s the bounds card "
        "was derived over.")
    assert _SS316.describe() == "strain 0.002-0.41, strain rate 218.3-4744 /s, T* 6.4e-05-0.08"
