"""Unit tests for dynamat.mechanical.shpb.metrics.dataclasses module.

Three plain-data carriers (MetricValue, ScienceWindow, MetricsResult)
shared by every consumer of evaluate_all / evaluate_elastic. The tests
pin field shape, default values, and equality semantics.

Validates that:
- MetricValue: required fields + defaults (tier, uncertainty, context,
  skipped, skip_reason).
- ScienceWindow: all four fields are required (no defaults).
- MetricsResult: all six fields are required (no defaults); equality
  is field-wise.
"""

import math

import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import (
    MetricsResult,
    MetricValue,
    ScienceWindow,
)


# ============================================================================
# MetricValue
# ============================================================================

class TestMetricValue:
    def test_construction_with_required_fields_only(self):
        m = MetricValue(
            name="FBC_Plateau",
            value=0.95,
            unit=None,
            assessment="HighTrust",
            stage=4,
            category="SignalQuality",
        )
        assert m.name == "FBC_Plateau"
        assert m.value == 0.95
        assert m.unit is None
        assert m.assessment == "HighTrust"
        assert m.stage == 4
        assert m.category == "SignalQuality"

    def test_default_tier_empty(self):
        m = MetricValue(
            name="x", value=1.0, unit=None, assessment="OK",
            stage=0, category="Cat"
        )
        assert m.tier == ""

    def test_default_uncertainty_none(self):
        m = MetricValue(
            name="x", value=1.0, unit=None, assessment="OK",
            stage=0, category="Cat"
        )
        assert m.uncertainty is None

    def test_default_context_none(self):
        m = MetricValue(
            name="x", value=1.0, unit=None, assessment="OK",
            stage=0, category="Cat"
        )
        assert m.context is None

    def test_default_skipped_false(self):
        m = MetricValue(
            name="x", value=1.0, unit=None, assessment="OK",
            stage=0, category="Cat"
        )
        assert m.skipped is False

    def test_default_skip_reason_none(self):
        m = MetricValue(
            name="x", value=1.0, unit=None, assessment="OK",
            stage=0, category="Cat"
        )
        assert m.skip_reason is None

    def test_skipped_metric_with_nan_value(self):
        m = MetricValue(
            name="x", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="Cat",
            skipped=True, skip_reason="missing pulse",
        )
        assert m.skipped is True
        assert m.skip_reason == "missing pulse"
        assert math.isnan(m.value)

    def test_context_dict_field_accepted(self):
        ctx = {"incident_fsr": 0.6, "transmitted_fsr": 0.4}
        m = MetricValue(
            name="FSR", value=0.6, unit=None, assessment="OK",
            stage=1, category="SignalQuality", context=ctx
        )
        assert m.context == ctx

    def test_uncertainty_propagation(self):
        m = MetricValue(
            name="x", value=100.0, unit="unit:MegaPA",
            assessment="OK", stage=4, category="Cat",
            uncertainty=2.5,
        )
        assert m.uncertainty == 2.5

    def test_equality_field_wise(self):
        a = MetricValue(
            name="x", value=1.0, unit=None, assessment="OK",
            stage=0, category="Cat",
        )
        b = MetricValue(
            name="x", value=1.0, unit=None, assessment="OK",
            stage=0, category="Cat",
        )
        assert a == b


# ============================================================================
# ScienceWindow
# ============================================================================

class TestScienceWindow:
    def test_construction_all_fields_required(self):
        w = ScienceWindow(
            start_idx=10, end_idx=90,
            low_fraction=0.15, high_fraction=0.85,
        )
        assert w.start_idx == 10
        assert w.end_idx == 90
        assert w.low_fraction == 0.15
        assert w.high_fraction == 0.85

    def test_no_default_fractions(self):
        # All four fields are positional/keyword without defaults
        with pytest.raises(TypeError):
            ScienceWindow(start_idx=0, end_idx=100)  # type: ignore[call-arg]

    def test_equality(self):
        a = ScienceWindow(0, 100, 0.15, 0.85)
        b = ScienceWindow(0, 100, 0.15, 0.85)
        assert a == b

    def test_inequality_on_indices(self):
        a = ScienceWindow(0, 100, 0.15, 0.85)
        b = ScienceWindow(0, 101, 0.15, 0.85)
        assert a != b


# ============================================================================
# MetricsResult
# ============================================================================

class TestMetricsResult:
    def test_construction_all_required(self):
        sw = ScienceWindow(0, 100, 0.15, 0.85)
        r = MetricsResult(
            metrics={},
            fitness_annotations=[],
            diagnostic_annotations=[],
            critical_failure=False,
            science_window=sw,
            evaluation_stages_completed=8,
        )
        assert r.metrics == {}
        assert r.fitness_annotations == []
        assert r.diagnostic_annotations == []
        assert r.critical_failure is False
        assert r.science_window is sw
        assert r.evaluation_stages_completed == 8

    def test_science_window_can_be_none(self):
        r = MetricsResult(
            metrics={},
            fitness_annotations=[],
            diagnostic_annotations=[],
            critical_failure=True,
            science_window=None,
            evaluation_stages_completed=1,
        )
        assert r.science_window is None

    def test_critical_failure_path(self):
        r = MetricsResult(
            metrics={"clip": MetricValue(
                name="clip", value=1.0, unit=None,
                assessment="Clipped", stage=0, category="Critical",
            )},
            fitness_annotations=[],
            diagnostic_annotations=["SignalClipped"],
            critical_failure=True,
            science_window=None,
            evaluation_stages_completed=1,
        )
        assert r.critical_failure is True
        assert "SignalClipped" in r.diagnostic_annotations

    def test_equality_field_wise(self):
        a = MetricsResult(
            metrics={}, fitness_annotations=[],
            diagnostic_annotations=[], critical_failure=False,
            science_window=None, evaluation_stages_completed=0,
        )
        b = MetricsResult(
            metrics={}, fitness_annotations=[],
            diagnostic_annotations=[], critical_failure=False,
            science_window=None, evaluation_stages_completed=0,
        )
        assert a == b
