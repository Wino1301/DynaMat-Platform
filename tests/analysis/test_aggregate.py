"""Unit tests for dynamat.analysis.aggregate.

Pure numpy/scipy population reducer with no RDF / ontology / Qt coupling.
Validates the interp-onto-grid + trimmed median/mean + spread-band
reduction used by the Visualize tab's aggregate overlay.

Validates that:
- ``interp_runs_onto_grid`` linearly interpolates each run, fills NaN
  outside a run's x-range, de-duplicates repeated x, and uses every row
  of a run (no row cap: the caller cuts a tail before).
- ``aggregate_by_interp`` returns the four AggregateResult arrays aligned
  to ``grid``; median/mean of identical lines recover the line with zero
  spread; ``smoothing=0`` leaves an exact reduction.
- ``trim`` drops extreme runs per grid point; ``ddof`` flows into nanstd.
- Out-of-coverage grid points are NaN and report ``n_eff == 0``.
- ``statistic`` / ``trim`` domain errors raise ValueError.
- ``gating_mask`` thresholds on ``n_eff``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dynamat.analysis import (
    aggregate_by_interp,
    gating_mask,
    interp_runs_onto_grid,
)


def _line(slope: float, *, x0: float = 0.0, x1: float = 1.0, n: int = 50) -> pd.DataFrame:
    """A single run: y = slope * x sampled on [x0, x1]."""
    x = np.linspace(x0, x1, n)
    return pd.DataFrame({"true_strain": x, "true_stress": slope * x})


# ============================================================================
# interp_runs_onto_grid
# ============================================================================

class TestInterpRunsOntoGrid:
    """Per-run interpolation, coverage NaN, dedup, every row used."""

    def test_shape_is_runs_by_grid(self):
        runs = [_line(1.0), _line(2.0), _line(3.0)]
        grid = np.linspace(0, 1, 11)
        matrix = interp_runs_onto_grid(runs, grid)
        assert matrix.shape == (3, 11)

    def test_linear_run_recovered_on_grid(self):
        grid = np.linspace(0, 1, 11)
        matrix = interp_runs_onto_grid([_line(2.0)], grid)
        np.testing.assert_allclose(matrix[0], 2.0 * grid)

    def test_out_of_range_grid_points_are_nan(self):
        # Run covers [0, 0.5]; grid extends to 1.0 -> upper half is NaN.
        run = _line(1.0, x1=0.5)
        grid = np.linspace(0, 1.0, 11)
        matrix = interp_runs_onto_grid([run], grid)
        assert np.isnan(matrix[0, grid > 0.5]).all()
        assert not np.isnan(matrix[0, grid <= 0.5]).any()

    def test_duplicate_x_values_are_deduplicated(self):
        # Repeated x would break interp1d; loader must dedup, not raise.
        df = pd.DataFrame(
            {"true_strain": [0.0, 0.0, 0.5, 1.0], "true_stress": [0.0, 0.0, 5.0, 10.0]}
        )
        grid = np.linspace(0, 1, 5)
        matrix = interp_runs_onto_grid([df], grid)
        np.testing.assert_allclose(matrix[0], 10.0 * grid)

    def test_every_row_is_used(self):
        # No row cap (max_points removed 2026-12-10): the run's whole span is covered.
        df = _line(1.0, n=50)
        grid = np.linspace(0, 1, 11)
        matrix = interp_runs_onto_grid([df], grid)
        assert not np.isnan(matrix[0]).any()

    def test_row_cap_parameter_is_gone(self):
        with pytest.raises(TypeError):
            interp_runs_onto_grid([_line(1.0)], np.linspace(0, 1, 3), max_points=2)

    def test_run_with_single_point_is_all_nan(self):
        df = pd.DataFrame({"true_strain": [0.5], "true_stress": [1.0]})
        grid = np.linspace(0, 1, 5)
        matrix = interp_runs_onto_grid([df], grid)
        assert np.isnan(matrix[0]).all()


# ============================================================================
# aggregate_by_interp — central / std / n_eff
# ============================================================================

class TestAggregateCentral:
    """Central curve, spread, and coverage on known populations."""

    def test_returns_all_four_keys_aligned_to_grid(self):
        grid = np.linspace(0, 1, 21)
        res = aggregate_by_interp([_line(1.0), _line(2.0)], grid, smoothing=0)
        assert set(res) == {"grid", "central", "std", "n_eff"}
        for key in ("grid", "central", "std", "n_eff"):
            assert res[key].shape == grid.shape

    def test_identical_runs_recover_line_with_zero_spread(self):
        grid = np.linspace(0, 1, 21)
        runs = [_line(2.0) for _ in range(5)]
        res = aggregate_by_interp(runs, grid, smoothing=0, trim=0.0)
        np.testing.assert_allclose(res["central"], 2.0 * grid, atol=1e-9)
        np.testing.assert_allclose(res["std"], 0.0, atol=1e-9)

    def test_median_of_symmetric_spread(self):
        grid = np.linspace(0, 1, 21)
        runs = [_line(1.0), _line(2.0), _line(3.0)]  # median slope = 2
        res = aggregate_by_interp(runs, grid, statistic="median", smoothing=0, trim=0.0)
        np.testing.assert_allclose(res["central"], 2.0 * grid, atol=1e-9)

    def test_mean_statistic(self):
        grid = np.linspace(0, 1, 21)
        runs = [_line(1.0), _line(3.0)]  # mean slope = 2
        res = aggregate_by_interp(runs, grid, statistic="mean", smoothing=0, trim=0.0)
        np.testing.assert_allclose(res["central"], 2.0 * grid, atol=1e-9)

    def test_ddof_flows_into_nanstd(self):
        grid = np.linspace(0, 1, 21)
        runs = [_line(1.0), _line(3.0)]
        at_top = -1  # x = 1.0 -> values {1, 3}
        s1 = aggregate_by_interp(runs, grid, smoothing=0, std_smoothing=0, ddof=1, trim=0.0)
        s0 = aggregate_by_interp(runs, grid, smoothing=0, std_smoothing=0, ddof=0, trim=0.0)
        assert s1["std"][at_top] == pytest.approx(np.std([1.0, 3.0], ddof=1))
        assert s0["std"][at_top] == pytest.approx(np.std([1.0, 3.0], ddof=0))

    def test_partial_coverage_sets_n_eff_and_nan(self):
        grid = np.linspace(0, 1.0, 21)
        # Two runs cover [0, 0.5], one covers [0, 1.0].
        runs = [_line(2.0, x1=0.5), _line(2.0, x1=0.5), _line(2.0, x1=1.0)]
        res = aggregate_by_interp(runs, grid, smoothing=0, trim=0.0)
        upper = grid > 0.5
        assert (res["n_eff"][~upper] == 3).all()
        assert (res["n_eff"][upper] == 1).all()

    def test_grid_point_with_no_coverage_is_nan(self):
        grid = np.linspace(0, 2.0, 21)  # runs only reach x = 1.0
        res = aggregate_by_interp([_line(1.0), _line(2.0)], grid, smoothing=0, trim=0.0)
        beyond = grid > 1.0
        assert np.isnan(res["central"][beyond]).all()
        assert (res["n_eff"][beyond] == 0).all()


# ============================================================================
# aggregate_by_interp — trimming
# ============================================================================

class TestTrim:
    """Per-column trimming of extreme runs."""

    def test_trim_drops_outlier_run(self):
        grid = np.linspace(0, 1, 21)
        # Four well-behaved runs near slope 2 + one wild outlier.
        runs = [_line(2.0), _line(2.0), _line(2.0), _line(2.0), _line(100.0)]
        trimmed = aggregate_by_interp(runs, grid, statistic="mean", smoothing=0, trim=0.2)
        untrimmed = aggregate_by_interp(runs, grid, statistic="mean", smoothing=0, trim=0.0)
        # The mean without trimming is inflated by the outlier; trimming removes it.
        assert trimmed["central"][-1] == pytest.approx(2.0, abs=1e-6)
        assert untrimmed["central"][-1] > 10.0


# ============================================================================
# Validation
# ============================================================================

class TestValidation:
    """Domain checks on statistic and trim."""

    def test_unknown_statistic_raises(self):
        grid = np.linspace(0, 1, 5)
        with pytest.raises(ValueError):
            aggregate_by_interp([_line(1.0)], grid, statistic="mode")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", [-0.1, 0.5, 0.9])
    def test_trim_out_of_range_raises(self, bad):
        grid = np.linspace(0, 1, 5)
        with pytest.raises(ValueError):
            aggregate_by_interp([_line(1.0)], grid, trim=bad)


# ============================================================================
# gating_mask
# ============================================================================

class TestGatingMask:
    """Coverage thresholding."""

    def test_mask_thresholds_on_n_eff(self):
        grid = np.linspace(0, 1.0, 21)
        runs = [_line(2.0, x1=0.5), _line(2.0, x1=0.5), _line(2.0, x1=1.0)]
        res = aggregate_by_interp(runs, grid, smoothing=0, trim=0.0)
        mask = gating_mask(res, min_runs=2)
        # Thick region (n_eff = 3) passes; thin tail (n_eff = 1) fails.
        assert mask[grid <= 0.5].all()
        assert not mask[grid > 0.5].any()

    def test_mask_shape_matches_grid(self):
        grid = np.linspace(0, 1, 11)
        res = aggregate_by_interp([_line(1.0), _line(2.0)], grid, smoothing=0)
        assert gating_mask(res, 1).shape == grid.shape
