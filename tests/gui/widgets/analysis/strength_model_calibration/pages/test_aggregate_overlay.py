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
        assert len(s.runs) == 1
