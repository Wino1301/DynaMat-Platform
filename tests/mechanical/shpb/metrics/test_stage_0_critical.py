"""Unit tests for dynamat.mechanical.shpb.metrics.stage_0_critical module.

Covers the two Stage-0 critical-pre-check evaluators:

- :func:`detect_clipping` — flags ADC clipping with two detection
  paths (rail-based with ADC metadata, heuristic without). A clipped
  signal trips ``Critical`` tier and the wizard aborts every
  signal-derived stage.
- :func:`check_pulse_separation` — computes PSC = d_gauge / L_striker
  and routes to assess_psc; non-positive bar_wave_speed or
  striker_length skips the metric.

Validates that:
- Heuristic clipping flags rail-adjacent runs ≥ threshold.
- ADC-rail clipping uses rail_tolerance derived from full_scale +
  bit depth.
- Each clipped channel contributes one to ``value`` and appears in
  ``context['clipped_channels']``.
- No clipping → ``NoClipping`` / ``Pass`` tier.
- Empty signal / zero-range / None signal are silently ignored.
- _has_consecutive_run edge cases (no True, all True, exact threshold).
- PSC computation = d_gauge / L_striker; invalid inputs → skipped.
"""

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import MetricValue
from dynamat.mechanical.shpb.metrics.stage_0_critical import (
    _has_consecutive_run,
    check_pulse_separation,
    detect_clipping,
)


# ============================================================================
# _has_consecutive_run
# ============================================================================

class TestHasConsecutiveRun:
    def test_no_true_returns_false(self):
        assert bool(_has_consecutive_run(np.zeros(100, dtype=bool), 4)) is False

    def test_all_true_returns_true(self):
        assert bool(_has_consecutive_run(np.ones(100, dtype=bool), 4)) is True

    def test_short_run_returns_false(self):
        mask = np.zeros(100, dtype=bool)
        mask[10:13] = True  # 3 consecutive
        assert bool(_has_consecutive_run(mask, 4)) is False

    def test_exact_threshold_returns_true(self):
        mask = np.zeros(100, dtype=bool)
        mask[10:14] = True  # 4 consecutive
        assert bool(_has_consecutive_run(mask, 4)) is True

    def test_run_at_start(self):
        mask = np.zeros(100, dtype=bool)
        mask[0:5] = True
        assert bool(_has_consecutive_run(mask, 4)) is True

    def test_run_at_end(self):
        mask = np.zeros(100, dtype=bool)
        mask[-5:] = True
        assert bool(_has_consecutive_run(mask, 4)) is True


# ============================================================================
# detect_clipping — heuristic (no ADC metadata)
# ============================================================================

class TestDetectClippingHeuristic:
    def test_clean_signals_no_clipping(self):
        rng = np.random.default_rng(0)
        signals = {
            "incident": rng.normal(0, 0.5, 1000),
            "transmitted": rng.normal(0, 0.5, 1000),
        }
        result = detect_clipping(signals)
        assert result.name == "SCD"
        assert result.value == 0.0
        assert result.assessment == "NoClipping"
        assert result.tier == "Pass"

    def test_clipped_top_rail(self):
        # Signal with rail-pinned top
        sig = np.linspace(0, 10, 100)
        sig[40:50] = 10.0  # 10 samples at top
        result = detect_clipping({"incident": sig})
        assert result.value == 1.0
        assert result.tier == "Critical"
        assert result.assessment == "CriticalFail"
        assert "incident" in result.context["clipped_channels"]

    def test_clipped_bottom_rail(self):
        sig = np.linspace(-10, 0, 100)
        sig[40:50] = -10.0
        result = detect_clipping({"incident": sig})
        assert result.value == 1.0
        assert result.tier == "Critical"

    def test_multiple_clipped_channels(self):
        sig1 = np.linspace(0, 10, 100)
        sig1[40:50] = 10.0
        sig2 = np.linspace(-5, 5, 100)
        sig2[10:20] = 5.0
        result = detect_clipping({"a": sig1, "b": sig2})
        assert result.value == 2.0
        assert set(result.context["clipped_channels"]) == {"a", "b"}

    def test_empty_signal_skipped_silently(self):
        result = detect_clipping({"incident": np.array([])})
        assert result.value == 0.0
        assert result.assessment == "NoClipping"

    def test_none_signal_skipped(self):
        result = detect_clipping({"incident": None})
        assert result.value == 0.0

    def test_constant_signal_zero_range_skipped(self):
        # ptp = 0 → branch skipped
        result = detect_clipping({"incident": np.ones(100) * 5.0})
        assert result.value == 0.0


# ============================================================================
# detect_clipping — ADC metadata branch
# ============================================================================

class TestDetectClippingADC:
    def test_adc_branch_clean(self):
        rng = np.random.default_rng(0)
        result = detect_clipping(
            {"incident": rng.normal(0, 1, 1000)},
            adc_full_scale=10.0,
            adc_bits=16,
        )
        assert result.value == 0.0
        assert result.assessment == "NoClipping"

    def test_adc_top_rail_clipped(self):
        sig = np.linspace(-5, 5, 100)
        sig[40:50] = 10.0  # at +10V rail
        result = detect_clipping(
            {"incident": sig}, adc_full_scale=10.0, adc_bits=16
        )
        assert result.value == 1.0
        assert result.tier == "Critical"

    def test_adc_bottom_rail_clipped(self):
        sig = np.linspace(-5, 5, 100)
        sig[40:50] = -10.0
        result = detect_clipping(
            {"incident": sig}, adc_full_scale=10.0, adc_bits=16
        )
        assert result.value == 1.0

    def test_adc_metadata_branch_when_both_present(self):
        # Both adc args present → ADC branch, not heuristic
        sig = np.zeros(100)
        # ADC branch: check rails @ ±10V. Heuristic: check rails @ peak.
        # An all-zero signal: peak == 0, but the rail check requires
        # being within tolerance of ±10. So neither branch fires for the
        # all-zero case, except that heuristic also has the ptp==0 escape.
        # We just check that no exception arises and result is well-formed.
        result = detect_clipping(
            {"incident": sig}, adc_full_scale=10.0, adc_bits=16
        )
        assert result.name == "SCD"

    def test_adc_uses_bit_depth_tolerance(self):
        # 8-bit ADC has coarser tolerance — same signal that's "just
        # off rail" by 16-bit standards may register as clipped at 8-bit.
        sig = np.linspace(-5, 5, 100)
        sig[40:50] = 9.95  # close to but not at +10V
        # 16-bit: rail_tolerance = 20/65536 ≈ 0.0003 → not clipped
        r16 = detect_clipping(
            {"incident": sig}, adc_full_scale=10.0, adc_bits=16
        )
        # 8-bit: rail_tolerance = 20/256 = 0.078 → 9.95 falls in tolerance
        r8 = detect_clipping(
            {"incident": sig}, adc_full_scale=10.0, adc_bits=8
        )
        assert r16.value == 0.0
        assert r8.value == 1.0


# ============================================================================
# check_pulse_separation
# ============================================================================

class TestPulseSeparation:
    def test_separated_pulses_pass(self):
        # d_gauge = 1.0 m, L_striker = 0.3 m → ratio 3.33 ≥ 1
        result = check_pulse_separation(
            gauge_to_specimen=1.0,
            bar_wave_speed=5000.0,
            striker_length=0.3,
        )
        assert result.name == "PSC"
        assert result.value == pytest.approx(1.0 / 0.3)
        assert result.tier == "Pass"
        assert result.assessment == "PulsesSeparated"

    def test_overlapping_pulses_critical(self):
        # d_gauge = 0.1, L_striker = 0.5 → ratio 0.2 < 1
        result = check_pulse_separation(
            gauge_to_specimen=0.1,
            bar_wave_speed=5000.0,
            striker_length=0.5,
        )
        assert result.value == pytest.approx(0.2)
        assert result.tier == "Critical"
        assert result.assessment == "CriticalFail"

    def test_at_boundary(self):
        # Exactly 1.0 → Pass
        result = check_pulse_separation(0.5, 5000.0, 0.5)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"

    def test_zero_wave_speed_skipped(self):
        result = check_pulse_separation(1.0, 0.0, 0.3)
        assert result.skipped is True
        assert result.tier == "Skipped"

    def test_negative_wave_speed_skipped(self):
        result = check_pulse_separation(1.0, -5000.0, 0.3)
        assert result.skipped is True

    def test_zero_striker_length_skipped(self):
        result = check_pulse_separation(1.0, 5000.0, 0.0)
        assert result.skipped is True

    def test_skipped_value_is_nan(self):
        import math
        result = check_pulse_separation(1.0, 0.0, 0.3)
        assert math.isnan(result.value)

    def test_unit_is_none_for_dimensionless(self):
        result = check_pulse_separation(1.0, 5000.0, 0.3)
        assert result.unit is None

    def test_category_is_setup_validation(self):
        result = check_pulse_separation(1.0, 5000.0, 0.3)
        assert result.category == "SetupValidation"
