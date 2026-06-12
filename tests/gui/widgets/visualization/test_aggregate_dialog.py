"""Unit tests for dynamat.gui.widgets.visualization.aggregate_dialog.

Covers the AggregateConfig helpers (grid construction, max_points/None
mapping, gate threshold) and the dialog's load -> edit -> read roundtrip.
The dialog needs a QApplication; a session-scoped fixture provides one.

Validates that:
- ``make_grid`` spans ``[x_min, x_max]`` with ``grid_size`` points.
- ``resolved_max_points`` maps 0 -> None and passes positive values through.
- ``min_runs`` scales the gate fraction by the run count.
- The dialog reflects the seed config and ``config()`` reads edits back.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.gui.widgets.visualization.aggregate_dialog import (
    AggregateConfig,
    AggregateSettingsDialog,
)


@pytest.fixture(scope="session")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


# ============================================================================
# AggregateConfig helpers
# ============================================================================

class TestAggregateConfig:

    def test_make_grid_spans_bounds(self):
        cfg = AggregateConfig(x_min=0.0, x_max=0.8, grid_size=4000)
        grid = cfg.make_grid()
        assert grid.shape == (4000,)
        assert grid[0] == pytest.approx(0.0)
        assert grid[-1] == pytest.approx(0.8)

    def test_resolved_max_points_zero_is_none(self):
        assert AggregateConfig(max_points=0).resolved_max_points() is None

    def test_resolved_max_points_positive_passes_through(self):
        assert AggregateConfig(max_points=16500).resolved_max_points() == 16500

    def test_min_runs_scales_with_count(self):
        cfg = AggregateConfig(gate_fraction=0.6)
        assert cfg.min_runs(10) == pytest.approx(6.0)
        assert cfg.min_runs(0) == pytest.approx(0.0)

    def test_defaults_match_notebook(self):
        cfg = AggregateConfig()
        assert cfg.statistic == "median"
        assert cfg.trim == pytest.approx(0.10)
        assert cfg.ddof == 1
        assert cfg.gate_fraction == pytest.approx(0.6)


# ============================================================================
# Dialog roundtrip
# ============================================================================

class TestAggregateSettingsDialog:

    def test_dialog_reflects_seed_config(self, qapp):
        cfg = AggregateConfig(x_min=0.1, x_max=0.7, grid_size=3000, statistic="mean")
        dlg = AggregateSettingsDialog(cfg)
        out = dlg.config()
        assert out.x_min == pytest.approx(0.1)
        assert out.x_max == pytest.approx(0.7)
        assert out.grid_size == 3000
        assert out.statistic == "mean"

    def test_edits_read_back(self, qapp):
        dlg = AggregateSettingsDialog(AggregateConfig())
        dlg.x_max.setValue(0.55)
        dlg.trim.setValue(0.2)
        dlg.show_runs.setChecked(True)
        dlg.show_band.setChecked(False)
        out = dlg.config()
        assert out.x_max == pytest.approx(0.55)
        assert out.trim == pytest.approx(0.2)
        assert out.show_runs is True
        assert out.show_band is False

    def test_max_points_special_value_is_zero(self, qapp):
        # The 0 -> "all" special value still reads back as 0 (None at call time).
        dlg = AggregateSettingsDialog(AggregateConfig(max_points=0))
        assert dlg.config().max_points == 0
        assert dlg.config().resolved_max_points() is None
