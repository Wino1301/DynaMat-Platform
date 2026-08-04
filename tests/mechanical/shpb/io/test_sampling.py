"""Unit tests for dynamat.mechanical.shpb.io.sampling.

The single sampling-interval estimator, shared by the wizard's raw-data page
and the headless regenerator so the value written to
``dyn:hasSamplingInterval`` and the value replayed from it cannot drift.

Validates that:
- The estimate is the endpoint span, not ``median(diff(t))``.  The raw CSV
  is written ``%.6f``, which dithers a 1.25e-05 ms spacing into alternating
  1.2e-05 / 1.3e-05 samples; the median then returns whichever side holds
  one extra point, a +/-4% error decided by a single tie-break.
- Rounding to ``SIGNIFICANT_FIGURES`` collapses that quantisation noise onto
  one canonical value rather than a scatter of 8th-digit variants.
- Degenerate input (fewer than two finite samples, non-positive or
  non-finite spacing) returns ``None`` rather than a wrong number.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.mechanical.shpb.io import sampling


# ============================================================================
# Significant-figure rounding
# ============================================================================

class TestRoundSignificant:

    @pytest.mark.parametrize("value,figures,expected", [
        (0.0124999969, 6, 0.0125),
        (0.0125000031, 6, 0.0125),
        (1.2499997e-05, 6, 1.25e-05),
        (123456.789, 4, 123500.0),
        (-0.0124999969, 6, -0.0125),
    ])
    def test_rounds_to_the_requested_figures(self, value, figures, expected):
        assert sampling.round_significant(value, figures) == pytest.approx(expected)

    @pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
    def test_degenerate_values_pass_through(self, value):
        result = sampling.round_significant(value)
        assert result is value or np.isnan(result) or np.isinf(result)

    def test_default_is_six_figures(self):
        assert sampling.SIGNIFICANT_FIGURES == 6
        assert sampling.round_significant(0.0124999969) == pytest.approx(0.0125)


# ============================================================================
# The estimator
# ============================================================================

class TestMeasureSamplingInterval:
    """Endpoint span, immune to the raw CSV's %.6f quantisation."""

    def _quantised(self, n=160004, true_dt=1.25e-05):
        """A uniform grid rounded to 6 decimals, as ``save_to_csv`` writes it.

        Sized like the records actually on disk, and for two reasons.  *n* is
        even, so ``diff`` yields an odd count and the median lands on a real
        sample rather than the mean of the two dither values — an even count
        would average the bias away and hide the defect under test.  And the
        span must be long enough that the two endpoint roundings are
        negligible against it: over 2 ms they contribute ~5e-7 relative, which
        is what lets the estimate round cleanly to 1.25e-05.  A 2000-sample
        fixture spans only 0.025 ms and carries ~2e-5, too coarse to
        demonstrate the precision being claimed.
        """
        return np.round(np.arange(n) * true_dt, 6), true_dt

    def test_recovers_the_true_spacing_from_a_quantised_column(self):
        time, true_dt = self._quantised()
        assert sampling.measure_sampling_interval(time) == pytest.approx(true_dt)

    def test_the_median_would_have_been_wrong(self):
        """Guards the estimator choice, not merely the returned value."""
        time, true_dt = self._quantised()
        median = float(np.median(np.diff(time)))
        assert abs(median / true_dt - 1.0) > 0.02          # the +/-4% bias
        assert sampling.measure_sampling_interval(time) != pytest.approx(median)

    def test_the_dither_is_really_present(self):
        """The fixture must reproduce the defect or the test above is vacuous."""
        time, _ = self._quantised()
        assert len(set(np.round(np.diff(time), 9))) == 2

    def test_an_exact_grid_is_unchanged(self):
        assert sampling.measure_sampling_interval(
            np.arange(10) * 2.0
        ) == pytest.approx(2.0)

    def test_unit_agnostic(self):
        """Returns the spacing in whatever unit the input carries."""
        assert sampling.measure_sampling_interval(
            np.arange(5) * 0.0125
        ) == pytest.approx(0.0125)

    def test_an_interior_nan_does_not_inflate_the_estimate(self):
        """The hole costs a sample but not the intervals it spanned.

        Compacting to ``[0, 1, 3, 4]`` and dividing by ``n - 1`` would give
        4/3 = 1.33; indexing from the first to the last finite sample gives
        4/4 = 1.0, the true spacing.
        """
        time = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
        assert sampling.measure_sampling_interval(time) == pytest.approx(1.0)

    def test_several_interior_holes_still_resolve(self):
        time = np.array([0.0, np.nan, 2.0, np.nan, np.nan, 5.0])
        assert sampling.measure_sampling_interval(time) == pytest.approx(1.0)

    def test_leading_and_trailing_nan_are_ignored(self):
        time = np.array([np.nan, 10.0, 12.0, 14.0, np.nan])
        assert sampling.measure_sampling_interval(time) == pytest.approx(2.0)

    @pytest.mark.parametrize("time", [
        [], [1.0], [np.nan, np.nan], [1.0, np.inf],
    ])
    def test_insufficient_samples_return_none(self, time):
        assert sampling.measure_sampling_interval(np.array(time, dtype=float)) is None

    @pytest.mark.parametrize("time", [
        [5.0, 5.0, 5.0],        # zero spacing
        [5.0, 4.0, 3.0],        # descending -> negative spacing
    ])
    def test_non_positive_spacing_returns_none(self, time):
        assert sampling.measure_sampling_interval(np.array(time)) is None

    def test_a_list_is_accepted(self):
        assert sampling.measure_sampling_interval([0.0, 1.0, 2.0]) == pytest.approx(1.0)
