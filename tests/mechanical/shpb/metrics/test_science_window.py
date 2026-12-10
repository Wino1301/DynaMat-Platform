"""Unit tests for dynamat.mechanical.shpb.metrics.science_window module.

Validates :func:`compute_science_window` — the 15 %–85 % pulse-duration
window descriptor used by every Stage 4 metric.

Validates that:
- None / empty stress → None.
- Duration below 10-sample floor → None.
- Degenerate window (end ≤ start after fraction multiply) → None.
- Happy path: returns ScienceWindow with start/end inside the pulse,
  fractions persisted, indices truncated by len(stress).
- pulse_start clamped to 0 if negative.
- pulse_end clamped to len(stress) if too large.
- Custom fractions propagate.
"""

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import ScienceWindow
from dynamat.mechanical.shpb.metrics.science_window import compute_science_window


# ============================================================================
# Defensive returns: None
# ============================================================================

class TestNoneReturns:
    def test_none_stress_returns_none(self):
        assert compute_science_window(None, 0, 100) is None  # type: ignore[arg-type]

    def test_empty_array_returns_none(self):
        assert compute_science_window(np.array([]), 0, 0) is None

    def test_too_short_pulse_duration_returns_none(self):
        # duration < 10 samples
        stress = np.zeros(100)
        assert compute_science_window(stress, 0, 5) is None

    def test_exactly_nine_sample_duration_returns_none(self):
        stress = np.zeros(100)
        assert compute_science_window(stress, 0, 9) is None

    def test_negative_pulse_indices_handled(self):
        # Pulse start clamps to 0; if effective duration still < 10, None
        stress = np.zeros(100)
        # start=-5 → 0, end=5 → duration 5 < 10
        assert compute_science_window(stress, -5, 5) is None


# ============================================================================
# Happy path
# ============================================================================

class TestHappyPath:
    def test_returns_science_window_instance(self):
        stress = np.zeros(1000)
        result = compute_science_window(stress, 100, 900)
        assert isinstance(result, ScienceWindow)

    def test_indices_inside_pulse(self):
        stress = np.zeros(1000)
        result = compute_science_window(stress, 100, 900)
        assert 100 < result.start_idx < result.end_idx < 900

    def test_default_fractions_persisted(self):
        stress = np.zeros(1000)
        result = compute_science_window(stress, 100, 900)
        assert result.low_fraction == 0.15
        assert result.high_fraction == 0.85

    def test_window_starts_15_percent_in(self):
        stress = np.zeros(1000)
        result = compute_science_window(stress, 100, 900)
        # duration = 800; 15% = 120 → start_idx = 100 + 120 = 220
        assert result.start_idx == 220

    def test_window_ends_at_85_percent(self):
        stress = np.zeros(1000)
        result = compute_science_window(stress, 100, 900)
        # 85% of 800 = 680 → end_idx = 100 + 680 = 780
        assert result.end_idx == 780

    def test_minimum_valid_duration(self):
        # 10-sample minimum
        stress = np.zeros(100)
        result = compute_science_window(stress, 0, 10)
        assert result is not None
        assert isinstance(result, ScienceWindow)


# ============================================================================
# Custom fractions
# ============================================================================

class TestCustomFractions:
    def test_fractions_propagate_to_result(self):
        stress = np.zeros(1000)
        result = compute_science_window(
            stress, 100, 900, low_fraction=0.10, high_fraction=0.90
        )
        assert result.low_fraction == 0.10
        assert result.high_fraction == 0.90

    def test_custom_fractions_change_indices(self):
        stress = np.zeros(1000)
        result = compute_science_window(
            stress, 100, 900, low_fraction=0.20, high_fraction=0.80
        )
        # 20% of 800 = 160, 80% of 800 = 640
        assert result.start_idx == 100 + 160
        assert result.end_idx == 100 + 640

    def test_equal_fractions_yield_degenerate_window(self):
        stress = np.zeros(1000)
        result = compute_science_window(
            stress, 0, 1000, low_fraction=0.5, high_fraction=0.5
        )
        # win_start == win_end → degenerate
        assert result is None

    def test_inverted_fractions_yield_degenerate(self):
        stress = np.zeros(1000)
        result = compute_science_window(
            stress, 0, 1000, low_fraction=0.85, high_fraction=0.15
        )
        assert result is None


# ============================================================================
# Pulse-index clamping
# ============================================================================

class TestPulseIndexClamping:
    def test_end_clamped_to_stress_length(self):
        stress = np.zeros(500)
        # pulse_end exceeds array length
        result = compute_science_window(stress, 100, 2000)
        # duration clamped: end=500, start=100 → 400 long
        # 15% = 60 → start_idx=160; 85% = 340 → end_idx=440
        assert result.start_idx == 160
        assert result.end_idx == 440

    def test_start_clamped_to_zero(self):
        stress = np.zeros(500)
        result = compute_science_window(stress, -100, 300)
        # start clamped to 0, duration 300
        # 15% = 45 → start_idx=45; 85% = 255 → end_idx=255
        assert result.start_idx == 45
        assert result.end_idx == 255


# ============================================================================
# The response end caps the window (end_cap, 2026-12-10)
# ============================================================================

class TestEndCap:
    def test_a_cap_inside_the_window_ends_it_there(self):
        stress = np.zeros(1000)
        result = compute_science_window(stress, 200, 800, end_cap=600)
        # the fractions stay those of the whole pulse: start 200 + 0.15 * 600 = 290
        assert (result.start_idx, result.end_idx) == (290, 600)

    def test_a_cap_past_the_window_changes_nothing(self):
        stress = np.zeros(1000)
        assert compute_science_window(stress, 200, 800, end_cap=900).end_idx == 710
        assert compute_science_window(stress, 200, 800, end_cap=None).end_idx == 710

    def test_a_cap_before_the_window_gives_none(self):
        assert compute_science_window(np.zeros(1000), 200, 800, end_cap=250) is None
