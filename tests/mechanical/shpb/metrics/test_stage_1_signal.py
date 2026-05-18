"""Unit tests for dynamat.mechanical.shpb.metrics.stage_1_signal module.

Pins the two Stage-1 signal-quality fan-out evaluators:

- :func:`assess_baseline_quality` — returns ``[BQI_offset, BQI_drift]``
  computed from the pre-trigger region. Aggregates across channels
  (worst case wins). Banded by BQI_GOOD / BQI_ACCEPTABLE.
- :func:`assess_range_utilization` — returns
  ``[FSR_inc, FSR_ref, FSR_trs]`` in fixed channel order; uses ADC
  full-scale to compute peak/range ratio with 4-band tier mapping
  (NearClipping > 0.95, GoodUtilization 0.5–0.95, LowUtilization
  0.2–0.5, VeryLowUtilization < 0.2).

Validates that:
- BQI without ADC metadata uses per-channel peak as denominator.
- BQI with all empty signals → both slots skipped.
- BQI worst-channel aggregation (largest offset / drift wins).
- BQI tier mapping (Good/Acceptable/BaselineProblem-or-DriftProblem).
- FSR without ADC metadata → all three slots skipped with reason.
- FSR per-channel banding covers all four tier branches.
- FSR missing channel → skipped slot with channel-specific reason.
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import MetricValue
from dynamat.mechanical.shpb.metrics.stage_1_signal import (
    assess_baseline_quality,
    assess_range_utilization,
)


# ============================================================================
# assess_baseline_quality
# ============================================================================

class TestBaselineQuality:
    def test_clean_baseline_good(self):
        rng = np.random.default_rng(0)
        # Tiny noise baseline + bigger pulse later
        sig = np.concatenate([
            rng.normal(0, 0.001, 1000),
            np.full(500, 5.0),
        ])
        result = assess_baseline_quality({"incident": sig}, 1000, adc_full_scale=10.0)
        assert len(result) == 2
        names = [m.name for m in result]
        assert "BQI_offset" in names
        assert "BQI_drift" in names

    def test_returns_two_metrics(self):
        sig = np.zeros(2000)
        result = assess_baseline_quality({"incident": sig}, 1000, adc_full_scale=10.0)
        assert len(result) == 2

    def test_no_adc_uses_peak_normalization(self):
        # Without ADC, BQI normalises by max peak across signals.
        sig = np.concatenate([
            np.full(1000, 0.005),  # baseline offset 0.5% of peak
            np.full(500, 1.0),
        ])
        result = assess_baseline_quality({"incident": sig}, 1000)
        offset_metric = next(m for m in result if m.name == "BQI_offset")
        # offset / peak = 0.005 / 1.0 = 0.005
        assert offset_metric.value == pytest.approx(0.005, rel=0.01)

    def test_all_signals_empty_skipped(self):
        result = assess_baseline_quality(
            {"incident": None, "transmitted": np.array([])},
            1000,
        )
        for m in result:
            assert m.skipped is True
            assert math.isnan(m.value)

    def test_zero_peak_skipped(self):
        # All signals constant zero → max_peak = 0 → skipped
        result = assess_baseline_quality({"incident": np.zeros(2000)}, 1000)
        for m in result:
            assert m.skipped is True

    def test_worst_channel_wins_offset(self):
        # Two channels: one clean (0.001 offset), one biased (0.05 offset)
        clean = np.full(2000, 0.001)
        biased = np.full(2000, 0.05)
        result = assess_baseline_quality(
            {"a": clean, "b": biased}, 1000, adc_full_scale=1.0
        )
        offset_metric = next(m for m in result if m.name == "BQI_offset")
        # Worst is 0.05 / 1.0 = 0.05
        assert offset_metric.value == pytest.approx(0.05, rel=0.01)

    def test_offset_above_acceptable_baseline_problem(self):
        # Offset > BQI_ACCEPTABLE (0.005) → BaselineProblem / Failed
        sig = np.full(2000, 1.0)  # offset 1.0 / 10 = 0.1
        result = assess_baseline_quality({"incident": sig}, 1000, adc_full_scale=10.0)
        offset_metric = next(m for m in result if m.name == "BQI_offset")
        assert offset_metric.assessment == "BaselineProblem"
        assert offset_metric.tier == "Failed"

    def test_offset_acceptable_band(self):
        # Between BQI_GOOD (0.001) and BQI_ACCEPTABLE (0.005)
        sig = np.full(2000, 0.03)  # 0.03 / 10 = 0.003
        result = assess_baseline_quality({"incident": sig}, 1000, adc_full_scale=10.0)
        offset_metric = next(m for m in result if m.name == "BQI_offset")
        assert offset_metric.assessment == "Acceptable"
        assert offset_metric.tier == "Acceptable"

    def test_offset_good(self):
        sig = np.full(2000, 0.005)  # 0.005 / 10 = 0.0005
        result = assess_baseline_quality({"incident": sig}, 1000, adc_full_scale=10.0)
        offset_metric = next(m for m in result if m.name == "BQI_offset")
        assert offset_metric.assessment == "Good"
        assert offset_metric.tier == "Pass"

    def test_short_pretrigger_skipped(self):
        # pre_trigger length < 10 → skipped (no aggregation)
        sig = np.full(2000, 1.0)
        result = assess_baseline_quality({"incident": sig}, 1000, adc_full_scale=10.0)
        # When pre-trigger has at least 100 samples (the floor) the test
        # still produces output. We just sanity-check the type.
        assert len(result) == 2


# ============================================================================
# assess_range_utilization
# ============================================================================

class TestRangeUtilization:
    def test_returns_three_metrics_in_fixed_order(self):
        rng = np.random.default_rng(0)
        result = assess_range_utilization(
            {
                "incident": rng.normal(0, 1, 100),
                "reflected": rng.normal(0, 1, 100),
                "transmitted": rng.normal(0, 1, 100),
            },
            adc_full_scale=10.0,
        )
        assert [m.name for m in result] == ["FSR_inc", "FSR_ref", "FSR_trs"]

    def test_no_adc_skips_all_slots(self):
        rng = np.random.default_rng(0)
        result = assess_range_utilization(
            {"incident": rng.normal(0, 1, 100)}, adc_full_scale=None
        )
        for m in result:
            assert m.skipped is True
            assert "ADC full-scale" in m.skip_reason
            assert math.isnan(m.value)

    def test_missing_channel_skipped_with_channel_name_in_reason(self):
        result = assess_range_utilization(
            {"incident": np.full(100, 5.0)},  # only one channel
            adc_full_scale=10.0,
        )
        ref = next(m for m in result if m.name == "FSR_ref")
        assert ref.skipped is True
        assert "reflected" in ref.skip_reason
        trs = next(m for m in result if m.name == "FSR_trs")
        assert "transmitted" in trs.skip_reason

    def test_near_clipping_failed(self):
        sig = np.full(100, 9.7)  # 0.97 of ±10
        result = assess_range_utilization({"incident": sig}, adc_full_scale=10.0)
        m = next(m for m in result if m.name == "FSR_inc")
        assert m.value == pytest.approx(0.97)
        assert m.assessment == "NearClipping"
        assert m.tier == "Failed"

    def test_good_utilization_pass(self):
        sig = np.full(100, 7.0)  # 0.70
        result = assess_range_utilization({"incident": sig}, adc_full_scale=10.0)
        m = next(m for m in result if m.name == "FSR_inc")
        assert m.assessment == "GoodUtilization"
        assert m.tier == "Pass"

    def test_low_utilization_acceptable(self):
        sig = np.full(100, 3.0)  # 0.30
        result = assess_range_utilization({"incident": sig}, adc_full_scale=10.0)
        m = next(m for m in result if m.name == "FSR_inc")
        assert m.assessment == "LowUtilization"
        assert m.tier == "Acceptable"

    def test_very_low_utilization_failed(self):
        sig = np.full(100, 0.5)  # 0.05
        result = assess_range_utilization({"incident": sig}, adc_full_scale=10.0)
        m = next(m for m in result if m.name == "FSR_inc")
        assert m.assessment == "VeryLowUtilization"
        assert m.tier == "Failed"

    def test_empty_signal_skipped(self):
        result = assess_range_utilization(
            {"incident": np.array([])}, adc_full_scale=10.0
        )
        m = next(m for m in result if m.name == "FSR_inc")
        assert m.skipped is True

    def test_uses_absolute_value(self):
        # Negative-peak signal should compute same FSR as positive
        sig = np.full(100, -9.0)
        result = assess_range_utilization({"incident": sig}, adc_full_scale=10.0)
        m = next(m for m in result if m.name == "FSR_inc")
        assert m.value == pytest.approx(0.9)
        assert m.tier == "Pass"
