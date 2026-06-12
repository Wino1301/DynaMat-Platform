"""Unit tests for dynamat.gui.widgets.plotting.aggregate_band.

One pure function renders an aggregate median + spread band (from
:func:`dynamat.analysis.aggregate.aggregate_by_interp`) onto any
:class:`BasePlotWidget`. The widget is exercised via a spy that records
every ``add_trace`` / ``fill_between`` call — no real matplotlib/plotly
backend is touched.

Validates that:
- The helper is add-only: it never calls ``clear`` / ``refresh`` /
  ``set_xlabel`` / ``set_ylabel`` (the caller owns those).
- Over a fully-gated result it draws one filled band + one solid median
  trace and returns 1; only the median carries ``label``.
- ``show_band=False`` suppresses the fill; ``show_extrapolated=False``
  suppresses the dashed tail.
- A partially-gated result adds a second (dashed, unlabelled) trace past
  the gate and returns 2; the dashed style is ``"--"`` and thinner.
- The NaN span beyond the run population's coverage is dropped from the
  dashed tail.
- ``color`` is forwarded to band, median, and tail.
- An empty gate with a finite tail draws only the dashed trace (returns 1);
  an all-NaN central draws nothing (returns 0).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from dynamat.analysis.aggregate import AggregateResult
from dynamat.gui.widgets.plotting.aggregate_band import plot_aggregate_band


# ============================================================================
# Spy plot widget
# ============================================================================

class _SpyPlot:
    """Records add_trace / fill_between and flags any forbidden calls."""

    def __init__(self) -> None:
        self.traces: list[dict[str, Any]] = []
        self.fills: list[dict[str, Any]] = []
        self.forbidden: list[str] = []

    def add_trace(self, x, y, **kwargs) -> str:
        self.traces.append({"x": np.asarray(x), "y": np.asarray(y), **kwargs})
        return f"trace_{len(self.traces)}"

    def fill_between(self, x, y_low, y_high, **kwargs) -> None:
        self.fills.append(
            {
                "x": np.asarray(x),
                "y_low": np.asarray(y_low),
                "y_high": np.asarray(y_high),
                **kwargs,
            }
        )

    # Forbidden for an add-only helper — record if ever called.
    def clear(self):
        self.forbidden.append("clear")

    def refresh(self):
        self.forbidden.append("refresh")

    def set_xlabel(self, *_a, **_k):
        self.forbidden.append("set_xlabel")

    def set_ylabel(self, *_a, **_k):
        self.forbidden.append("set_ylabel")


def _result(grid, central, std=None, n_eff=None) -> AggregateResult:
    grid = np.asarray(grid, dtype=float)
    central = np.asarray(central, dtype=float)
    if std is None:
        std = np.full_like(grid, 0.1)
    if n_eff is None:
        n_eff = np.full_like(grid, 5.0)
    return AggregateResult(
        grid=grid, central=central, std=np.asarray(std, dtype=float),
        n_eff=np.asarray(n_eff, dtype=float),
    )


# ============================================================================
# Fully-gated render
# ============================================================================

class TestFullyGated:

    def _full(self):
        grid = np.linspace(0, 1, 11)
        return _result(grid, grid * 2.0), np.ones(11, dtype=bool)

    def test_returns_one_trace(self):
        plot = _SpyPlot()
        res, mask = self._full()
        assert plot_aggregate_band(plot, res, mask, color="b", label="A356") == 1

    def test_draws_band_and_median(self):
        plot = _SpyPlot()
        res, mask = self._full()
        plot_aggregate_band(plot, res, mask, color="b", label="A356")
        assert len(plot.fills) == 1
        assert len(plot.traces) == 1

    def test_only_median_is_labelled(self):
        plot = _SpyPlot()
        res, mask = self._full()
        plot_aggregate_band(plot, res, mask, color="b", label="A356")
        assert plot.traces[0]["label"] == "A356"
        assert "label" not in plot.fills[0] or plot.fills[0].get("label") is None

    def test_median_is_solid(self):
        plot = _SpyPlot()
        res, mask = self._full()
        plot_aggregate_band(plot, res, mask, color="b", label="A356")
        assert plot.traces[0]["linestyle"] == "-"

    def test_band_spans_central_plus_minus_std(self):
        plot = _SpyPlot()
        grid = np.linspace(0, 1, 11)
        res = _result(grid, grid * 2.0, std=np.full(11, 0.5))
        plot_aggregate_band(plot, res, np.ones(11, dtype=bool), color="b")
        fill = plot.fills[0]
        np.testing.assert_allclose(fill["y_low"], grid * 2.0 - 0.5)
        np.testing.assert_allclose(fill["y_high"], grid * 2.0 + 0.5)

    def test_color_forwarded_to_band_and_median(self):
        plot = _SpyPlot()
        res, mask = self._full()
        plot_aggregate_band(plot, res, mask, color="tab:red", label="x")
        assert plot.traces[0]["color"] == "tab:red"
        assert plot.fills[0]["color"] == "tab:red"

    def test_add_only_no_forbidden_calls(self):
        plot = _SpyPlot()
        res, mask = self._full()
        plot_aggregate_band(plot, res, mask, color="b", label="A356")
        assert plot.forbidden == []


# ============================================================================
# Toggles
# ============================================================================

class TestToggles:

    def _full(self):
        grid = np.linspace(0, 1, 11)
        return _result(grid, grid * 2.0), np.ones(11, dtype=bool)

    def test_show_band_false_skips_fill(self):
        plot = _SpyPlot()
        res, mask = self._full()
        plot_aggregate_band(plot, res, mask, color="b", show_band=False)
        assert plot.fills == []
        assert len(plot.traces) == 1

    def test_show_extrapolated_false_skips_tail(self):
        plot = _SpyPlot()
        grid = np.linspace(0, 1, 11)
        res = _result(grid, grid * 2.0)
        mask = grid <= 0.5  # half gated, half not
        n = plot_aggregate_band(plot, res, mask, color="b", show_extrapolated=False)
        assert n == 1
        assert all(t["linestyle"] == "-" for t in plot.traces)


# ============================================================================
# Partial coverage — extrapolated tail
# ============================================================================

class TestPartialCoverage:

    def test_partial_gate_adds_dashed_tail(self):
        plot = _SpyPlot()
        grid = np.linspace(0, 1, 11)
        res = _result(grid, grid * 2.0)
        mask = grid <= 0.5
        n = plot_aggregate_band(plot, res, mask, color="b", label="A356")
        assert n == 2
        styles = sorted(t["linestyle"] for t in plot.traces)
        assert styles == ["-", "--"]

    def test_dashed_tail_is_unlabelled_and_thinner(self):
        plot = _SpyPlot()
        grid = np.linspace(0, 1, 11)
        res = _result(grid, grid * 2.0)
        mask = grid <= 0.5
        plot_aggregate_band(plot, res, mask, color="b", label="A356", linewidth=2.0)
        dashed = next(t for t in plot.traces if t["linestyle"] == "--")
        solid = next(t for t in plot.traces if t["linestyle"] == "-")
        assert dashed.get("label") is None
        assert dashed["linewidth"] < solid["linewidth"]

    def test_nan_beyond_coverage_dropped_from_tail(self):
        plot = _SpyPlot()
        grid = np.linspace(0, 1.0, 11)
        central = grid * 2.0
        central[grid > 0.8] = np.nan  # population stops covering past 0.8
        res = _result(grid, central)
        mask = grid <= 0.5
        plot_aggregate_band(plot, res, mask, color="b")
        dashed = next(t for t in plot.traces if t["linestyle"] == "--")
        # Tail x-values are strictly within the finite, ungated band (0.5, 0.8].
        assert dashed["x"].min() > 0.5
        assert dashed["x"].max() <= 0.8
        assert np.isfinite(dashed["y"]).all()


# ============================================================================
# Degenerate gates
# ============================================================================

class TestDegenerate:

    def test_empty_gate_with_finite_tail_draws_only_dashed(self):
        plot = _SpyPlot()
        grid = np.linspace(0, 1, 11)
        res = _result(grid, grid * 2.0)
        mask = np.zeros(11, dtype=bool)
        n = plot_aggregate_band(plot, res, mask, color="b", label="A356")
        assert n == 1
        assert plot.fills == []  # no band without a gated region
        assert plot.traces[0]["linestyle"] == "--"

    def test_all_nan_central_draws_nothing(self):
        plot = _SpyPlot()
        grid = np.linspace(0, 1, 11)
        res = _result(grid, np.full(11, np.nan))
        mask = np.zeros(11, dtype=bool)
        n = plot_aggregate_band(plot, res, mask, color="b")
        assert n == 0
        assert plot.traces == []
        assert plot.fills == []
