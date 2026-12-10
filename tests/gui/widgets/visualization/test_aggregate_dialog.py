"""Unit tests for dynamat.gui.widgets.visualization.aggregate_dialog.

Covers the AggregateConfig helpers (grid construction, gate threshold) and
the dialog's load -> edit -> read roundtrip.
The dialog needs a QApplication; a session-scoped fixture provides one.

Validates that:
- ``make_grid`` spans ``[x_min, x_max]`` with ``grid_size`` points.
- There is no per-run row cap (removed 2026-12-10: the response end cuts
  each test where its file is read).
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

    def test_no_row_cap(self):
        assert not hasattr(AggregateConfig(), "max_points")
        assert not hasattr(AggregateConfig, "resolved_max_points")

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

    def test_dialog_has_no_row_cap_field(self, qapp):
        assert not hasattr(AggregateSettingsDialog(AggregateConfig()), "max_points")
