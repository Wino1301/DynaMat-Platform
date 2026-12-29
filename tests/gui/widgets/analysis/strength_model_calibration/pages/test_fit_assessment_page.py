"""Tests for the SimplifiedFit JC Fit Assessment page.

``FitAssessmentPage`` is shown only on the SimplifiedFit branch.  A
per-test metrics table drives RMSE/CCC-vs-rate plots and a row-linked
observed-vs-JC residual overlay (the JC curve re-evaluated from the
fitted parameters via ``jc_stress``).

``_setup_ui`` is deferred, so these tests stub the widgets and drive
the population / lookup methods directly.

Validates:
- Construction wires title/subtitle and leaves widget slots empty.
- ``nextId`` routes straight to Export (skipping the PINN pages).
- ``_populate_table`` inserts one row per test with the SimplifiedFit
  metric columns.
- ``_dataset_test`` resolves a row's test-id back to the dataset test.
- ``_render_residual`` is defensive: missing test / params → status
  message, no raise.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QGridLayout, QLabel, QTableWidget, QWidget

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    PAGE_EXPORT,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.pages.fit_assessment_page import (
    FitAssessmentPage,
    _COLUMNS,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = FitAssessmentPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _per_test():
    return [
        {"test_id": "SS316-001", "specimen_id": "S1", "n_points": 100,
         "strain_rate_mean": 1200.0, "RMSE": 30.0, "NRMSE": 0.05, "CCC": 0.98,
         "mean_bias": -2.0, "max_abs_error": 80.0, "rho_e": 0.4},
        {"test_id": "SS316-002", "specimen_id": "S2", "n_points": 120,
         "strain_rate_mean": 2500.0, "RMSE": 45.0, "NRMSE": 0.07, "CCC": 0.95,
         "mean_bias": 3.0, "max_abs_error": 110.0, "rho_e": 0.5},
    ]


def _fake_test(test_id):
    n = 50
    return SimpleNamespace(
        test_id=test_id,
        strain=np.linspace(0.0, 0.2, n),
        stress=np.linspace(100.0, 600.0, n),
        strain_rate=np.full(n, 1500.0),
        T_star=np.zeros(n),
        w_point=np.ones(n),
    )


def _seed_table(page):
    cols = ["Test ID"] + [h for _f, h, _fmt in _COLUMNS] + ["Set"]
    page._table = QTableWidget(0, len(cols))
    page._selection_label = QLabel()


class TestConstruction:
    def test_title(self, page):
        assert page.title() == "Simplified Fit — Per-Test Assessment"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_slots_empty(self, page):
        assert page._table is None
        assert page._plots == {}


class TestNextId:
    def test_routes_to_export(self, page):
        assert page.nextId() == PAGE_EXPORT


class TestPopulateTable:
    def test_one_row_per_test(self, page):
        _seed_table(page)
        page._populate_table(_per_test())
        assert page._table.rowCount() == 2
        assert page._table.item(0, 0).text() == "SS316-001"
        # Rate column formatted as integer "/s".
        assert page._table.item(0, 1).text() == "1200"
        # CCC column to 4 decimals.
        ccc_col = 1 + [f for f, _h, _fmt in _COLUMNS].index("CCC")
        assert page._table.item(1, ccc_col).text() == "0.9500"


class TestDatasetTestLookup:
    def test_resolves_by_test_id(self, page, fresh_state):
        fresh_state.dataset = SimpleNamespace(
            tests=[_fake_test("SS316-001"), _fake_test("SS316-002")],
        )
        assert page._dataset_test("SS316-002").test_id == "SS316-002"

    def test_missing_returns_none(self, page, fresh_state):
        fresh_state.dataset = SimpleNamespace(tests=[_fake_test("SS316-001")])
        assert page._dataset_test("nope") is None


class TestValidationSet:
    """The fit's held-out tests are listed, plotted and summarised apart (H34)."""

    @staticmethod
    def _held():
        return [{"test_id": "SS316-040", "strain_rate_mean": 3000.0, "RMSE": 70.0,
                 "CCC": 0.8, "mean_bias": 12.0}]

    def test_listed_after_the_training_tests(self, page):
        _seed_table(page)
        page._populate_table(_per_test(), self._held())
        set_col = 1 + len(_COLUMNS)
        assert [page._table.item(r, 0).text() for r in range(3)] == [
            "SS316-001", "SS316-002", "SS316-040",
        ]
        assert [page._table.item(r, set_col).text() for r in range(3)] == [
            "Training", "Training", "Validation",
        ]
        assert page._table.item(2, 0).font().italic()

    def test_the_overlay_finds_a_held_out_test(self, page, fresh_state):
        fresh_state.dataset = SimpleNamespace(
            tests=[_fake_test("SS316-001")], validation_tests=[_fake_test("SS316-040")],
        )
        assert page._dataset_test("SS316-040").test_id == "SS316-040"
        assert page._is_validation_test("SS316-040")
        assert not page._is_validation_test("SS316-001")

    def test_scatter_draws_the_set_as_a_second_trace(self, page):
        plot = _StubPlot()
        page._plots = {"rmse_vs_rate": plot}
        page._plot_rmse_vs_rate(_per_test(), self._held())
        assert [s.label for s in plot.traces] == ["Training", "Validation"]

    def test_scatter_without_a_set_is_unchanged(self, page):
        plot = _StubPlot()
        page._plots = {"rmse_vs_rate": plot}
        page._plot_rmse_vs_rate(_per_test())
        assert [s.label for s in plot.traces] == ["Per-test"]

    def test_summary_rows(self, page):
        host = QWidget()  # keeps the grid alive
        page._build_summary(QGridLayout(host))
        page._show_summary_row("training", {"RMSE_median": 30.0, "RMSE_iqr": 5.0,
                                            "CCC_median": 0.97, "n_tests": 2})
        page._show_summary_row("validation", {"RMSE_median": 70.0, "n_tests": 1})
        caption, values = page._summary_rows["validation"]
        assert caption.text() == "Validation (1)"
        assert values[0].text() == "70.00"
        assert not caption.isHidden()
        assert page._summary_rows["training"][1][0].text() == "30.00 ± 5.00"

    def test_validation_row_hidden_without_a_set(self, page):
        host = QWidget()  # keeps the grid alive
        page._build_summary(QGridLayout(host))
        page._show_summary_row("validation", None)
        assert page._summary_rows["validation"][0].isHidden()


class TestRenderResidualDefensive:
    def test_no_params_sets_status(self, page, fresh_state):
        _seed_table(page)
        page._plots = {"residual": _StubPlot()}
        fresh_state.dataset = SimpleNamespace(tests=[_fake_test("SS316-001")])
        fresh_state.training_result = None
        page._render_residual("SS316-001")
        assert "No curve data" in page._selection_label.text()

    def test_happy_path_sets_status(self, page, fresh_state):
        _seed_table(page)
        page._plots = {"residual": _StubPlot()}
        fresh_state.dataset = SimpleNamespace(
            tests=[_fake_test("SS316-001")], edot_ref=1.0,
        )
        fresh_state.training_result = SimpleNamespace(
            params={"A": 300.0, "B": 500.0, "n": 0.3, "C": 0.02, "m": 1.0},
        )
        page._render_residual("SS316-001")
        assert "SS316-001" in page._selection_label.text()


class _StubPlot:
    """Minimal plot stand-in capturing the page's plotting calls."""

    def __init__(self):
        self.traces = None

    def clear(self):
        pass

    def plot_traces(self, specs):
        self.traces = specs

    def add_reference_line(self, *a, **k):
        pass

    def set_xlabel(self, *a, **k):
        pass

    def set_ylabel(self, *a, **k):
        pass

    def set_title(self, *a, **k):
        pass

    def enable_grid(self, *a, **k):
        pass

    def refresh(self):
        pass
