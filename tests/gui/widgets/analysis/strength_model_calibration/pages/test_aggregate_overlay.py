"""Tests for the shared aggregate-overlay helper.

``pages/_aggregate_overlay.py`` holds the pieces the PINN evaluation page
and the SimplifiedFit summary page share for their aggregate stress-strain
views: :func:`seed_config` (a default :class:`AggregateConfig` whose grid
tracks the observed strain span) and :func:`render_aggregate` (drives the
reducer + band renderer under one config).  ``seed_config`` is pure and
tested here; ``render_aggregate`` is exercised through the page tests
(it needs a live plot widget).
"""

from __future__ import annotations

import pandas as pd
import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.pages._aggregate_overlay import (
    AggregateSeries,
    decade_series,
    group_indices_by_decade,
    seed_config,
)
from dynamat.gui.widgets.visualization.aggregate_dialog import AggregateConfig


def _run(lo, hi, n=20):
    import numpy as np
    return pd.DataFrame({"strain": np.linspace(lo, hi, n), "stress": np.linspace(100, 600, n)})


class TestSeedConfig:

    def test_returns_aggregate_config(self):
        assert isinstance(seed_config([_run(0.0, 0.2)]), AggregateConfig)

    def test_grid_bounds_track_observed_span(self):
        cfg = seed_config([_run(0.01, 0.18), _run(0.0, 0.25), _run(0.05, 0.20)])
        assert cfg.x_min == pytest.approx(0.0)
        assert cfg.x_max == pytest.approx(0.25)

    def test_empty_runs_falls_back_to_defaults(self):
        cfg = seed_config([])
        assert cfg.x_min == pytest.approx(0.0)
        assert cfg.x_max == pytest.approx(0.8)

    def test_default_reducer_settings(self):
        cfg = seed_config([_run(0.0, 0.2)])
        assert cfg.statistic == "median"
        assert cfg.trim == pytest.approx(0.10)
        assert cfg.gate_fraction == pytest.approx(0.6)
        assert cfg.grid_size == 1000

    def test_gate_fraction_and_grid_overridable(self):
        cfg = seed_config([_run(0.0, 0.2)], gate_fraction=0.4, grid_size=500)
        assert cfg.gate_fraction == pytest.approx(0.4)
        assert cfg.grid_size == 500


class TestAggregateSeries:

    def test_defaults(self):
        s = AggregateSeries("Data", "black", [_run(0.0, 0.2)])
        assert s.label == "Data"
        assert s.color == "black"
        assert s.show_band is False
        assert s.linestyle == "-"
        assert len(s.runs) == 1


class TestGroupByDecade:

    def test_bins_each_decade(self):
        groups = group_indices_by_decade([50.0, 500.0, 5000.0])
        assert [d for d, _ in groups] == [1, 2, 3]
        assert all(len(idx) == 1 for _, idx in groups)

    def test_same_decade_grouped_together(self):
        groups = group_indices_by_decade([120.0, 800.0, 999.0])  # all decade 2
        assert len(groups) == 1
        assert groups[0][0] == 2
        assert groups[0][1] == [0, 1, 2]

    def test_drops_nonpositive_and_none(self):
        groups = group_indices_by_decade([0.0, -5.0, 300.0, None])
        assert [d for d, _ in groups] == [2]
        assert groups[0][1] == [2]  # only the 300.0 index survives

    def test_sorted_ascending_preserves_indices(self):
        groups = group_indices_by_decade([5000.0, 50.0, 500.0])
        assert [d for d, _ in groups] == [1, 2, 3]
        assert dict(groups)[3] == [0]  # 5000/s was at index 0


class TestDecadeSeries:

    def test_structure_per_decade(self):
        obs = [_run(0.0, 0.2) for _ in range(3)]
        nn = [_run(0.0, 0.2) for _ in range(3)]
        jc = [_run(0.0, 0.2) for _ in range(3)]
        rates = [50.0, 500.0, 5000.0]  # 3 decades, 1 test each
        series = decade_series(obs, [("NN", nn, "--"), ("JC", jc, ":")], rates)
        # 3 decades × (1 observed + 2 models) = 9
        assert len(series) == 9
        obs_series = [s for s in series if s.show_band]
        model_series = [s for s in series if not s.show_band]
        assert len(obs_series) == 3
        assert len(model_series) == 6
        # observed bands carry the decade legend label; models don't.
        assert all(s.label and "/s" in s.label for s in obs_series)
        assert all(s.label is None for s in model_series)
        assert {s.linestyle for s in model_series} == {"--", ":"}
        # within a decade the observed + its 2 models share one colour.
        for k in range(3):
            triple = series[3 * k:3 * k + 3]
            assert len({s.color for s in triple}) == 1

    def test_colors_distinct_across_decades(self):
        obs = [_run(0.0, 0.2) for _ in range(2)]
        jc = [_run(0.0, 0.2) for _ in range(2)]
        series = decade_series(obs, [("JC", jc, "--")], [50.0, 5000.0])
        bands = [s for s in series if s.show_band]
        assert bands[0].color != bands[1].color
