"""Tests for the SimplifiedFit JC Fit Summary page.

``JCFitSummaryPage`` is shown only on the SimplifiedFit branch of the
calibration wizard.  It surfaces the fitted JC parameters, their
Jacobian standard errors, the corridor position of each fitted value,
the scipy convergence diagnostics, and the parameter correlation
matrix — all read off ``state.training_result`` (a ``FitResult``) and
the JC_fit-shaped ``state.uncertainty`` dict.

``_setup_ui`` is deferred (not called in ``__init__``), so these tests
stub the widgets onto the instance and drive the population methods
directly — the same pattern as ``test_model_assessor_page``.

Validates:
- Construction wires title/subtitle and leaves every widget slot empty.
- ``nextId`` routes to the per-test assessment page.
- ``_fit_result`` accepts a FitResult-shaped result and rejects a
  PINN-shaped one (no ``success`` / ``params_array``).
- ``_populate_param_table`` fills value + SE + corridor position.
- ``_bound_cell`` flags a pinned parameter (near a wall) and not an
  interior one.
- ``_populate_convergence`` fills status / cost / identifiability.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QTableWidget, QTableWidgetItem

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    PAGE_JCFIT_ASSESSMENT,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.pages.jcfit_summary_page import (
    JCFitSummaryPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = JCFitSummaryPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _fake_fit():
    return SimpleNamespace(
        params={"A": 350.0, "B": 600.0, "n": 0.30, "C": 0.02, "m": 1.00},
        params_array=np.array([350.0, 600.0, 0.30, 0.02, 1.00]),
        success=True, message="`ftol` termination condition is satisfied.",
        cost=1234.5, optimality=1e-9, nfev=42, njev=40, n_tests=13, n_points=5000,
    )


def _bounds():
    # A pinned low (350 in [100, 500] -> 0.625 interior); make C pinned high.
    from dynamat.models.constitutive import ParameterBounds
    return ParameterBounds(bounds={
        "A": (100.0, 800.0), "B": (100.0, 1200.0), "n": (0.05, 1.0),
        "C": (0.0, 0.021), "m": (0.5, 2.0),
    })


def _seed_widgets(page):
    page._param_table = QTableWidget(5, 4)
    for row in range(5):
        for col in (1, 2, 3):
            page._param_table.setItem(row, col, QTableWidgetItem("—"))
    page._conv_labels = {
        k: QLabel() for k in (
            "status", "cost", "optimality", "residual_variance",
            "nfev", "njev", "n_tests", "n_points", "identifiability_m", "message",
        )
    }


class TestConstruction:
    def test_title(self, page):
        assert page.title() == "Simplified Fit — Summary"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_slots_empty(self, page):
        assert page._param_table is None
        assert page._conv_labels == {}
        assert page._plots == {}


class TestNextId:
    def test_routes_to_assessment(self, page):
        assert page.nextId() == PAGE_JCFIT_ASSESSMENT


class TestFitResultGuard:
    def test_accepts_fitresult(self, page, fresh_state):
        fresh_state.training_result = _fake_fit()
        assert page._fit_result() is not None

    def test_rejects_pinn_shaped(self, page, fresh_state):
        # PINN TrainingResult has .params but no .success / .params_array.
        fresh_state.training_result = SimpleNamespace(params={"A": 1.0})
        assert page._fit_result() is None

    def test_none_when_no_result(self, page, fresh_state):
        assert page._fit_result() is None


class TestPopulateParamTable:
    def test_fills_value_and_se(self, page, fresh_state):
        _seed_widgets(page)
        fresh_state.training_result = _fake_fit()
        fresh_state.uncertainty = {
            "standard_errors": {"A": 1.0, "B": 2.0, "n": 0.01, "C": 0.001, "m": 0.05},
        }
        fresh_state.dataset = SimpleNamespace(jc_bounds=_bounds())
        page._populate_param_table(fresh_state.training_result)
        assert page._param_table.item(0, 1).text() == "350"
        assert page._param_table.item(0, 2).text() == "± 1"

    def test_corridor_position_cell(self, page, fresh_state):
        _seed_widgets(page)
        fresh_state.training_result = _fake_fit()
        fresh_state.uncertainty = {"standard_errors": {}}
        fresh_state.dataset = SimpleNamespace(jc_bounds=_bounds())
        page._populate_param_table(fresh_state.training_result)
        # A = 350 in [100, 800] -> 0.357 -> "36%"
        assert page._param_table.item(0, 3).text().startswith("36%")


class TestBoundCell:
    def test_pinned_high_is_red(self, page):
        # C = 0.02 in [0.0, 0.021] -> frac 0.952 -> pinned high.
        item = page._bound_cell("C", 0.02, _bounds())
        assert item.foreground().color() == Qt.GlobalColor.red.value or \
               item.foreground().color().red() == 255

    def test_interior_not_red(self, page):
        # A = 350 in [100, 800] -> interior.
        item = page._bound_cell("A", 350.0, _bounds())
        assert item.text().startswith("36%")
        # No red brush set -> default foreground.
        assert item.foreground().color().red() != 255 or \
               item.foreground().style() == Qt.BrushStyle.NoBrush

    def test_missing_bounds_em_dash(self, page):
        assert page._bound_cell("A", 350.0, None).text() == "—"


class TestPopulateConvergence:
    def test_fills_status_and_flag(self, page, fresh_state):
        _seed_widgets(page)
        fresh_state.training_result = _fake_fit()
        fresh_state.uncertainty = {
            "residual_variance": 9.0, "identifiability_flag_m": "identified",
        }
        page._populate_convergence(fresh_state.training_result)
        assert page._conv_labels["status"].text() == "converged"
        assert page._conv_labels["nfev"].text() == "42"
        assert page._conv_labels["identifiability_m"].text() == "identified"
        assert page._conv_labels["residual_variance"].text() == "9"


class TestAggregateStressStrain:
    """The aggregate σ-ε tab — observed median ±1σ band vs the JC fit."""

    @staticmethod
    def _dataset(n_tests=3, n_pts=60):
        tests = []
        for i in range(n_tests):
            tests.append(SimpleNamespace(
                strain=np.linspace(0.0, 0.2, n_pts),
                stress=np.linspace(100.0, 600.0, n_pts),
                strain_rate=np.full(n_pts, 1000.0 * (i + 1)),
                T_star=np.zeros(n_pts),
                w_point=np.ones(n_pts),
            ))
        return SimpleNamespace(
            tests=tests, edot_ref=2000.0, elastic_modulus=190000.0,
            jc_bounds=_bounds(),
        )

    def test_renders_band_and_jc_line(self, page, fresh_state):
        fresh_state.training_result = _fake_fit()
        fresh_state.dataset = self._dataset()
        page.initializePage()  # builds UI + runs _on_page_ready
        ax = page._plots["aggregate_ss"].get_axes()
        # Observed median + JC median (+ dashed tails) = >=2 lines, +1 band.
        assert len(ax.lines) >= 2
        assert len(ax.collections) >= 1

    def test_no_dataset_is_graceful(self, page, fresh_state):
        fresh_state.training_result = _fake_fit()
        fresh_state.dataset = None
        page.initializePage()  # must not raise
        assert "aggregate_ss" in page._plots


class TestAggregateGrouping:
    """The Grouping combo: All tests vs By strain-rate decade."""

    @staticmethod
    def _multidecade_dataset(npts=80):
        # rates 120 (10²), 1500 (10³), 5500 (10³) -> two decades (2 and 3).
        rates = [120.0, 1500.0, 5500.0]
        tests = [
            SimpleNamespace(
                strain=np.linspace(0.0, 0.2, npts),
                stress=np.linspace(100.0, 600.0, npts),
                strain_rate=np.full(npts, r),
                T_star=np.zeros(npts),
                w_point=np.ones(npts),
            )
            for r in rates
        ]
        return SimpleNamespace(
            tests=tests, edot_ref=2000.0, elastic_modulus=190000.0,
            jc_bounds=_bounds(),
        )

    def test_combo_has_both_modes(self, page, fresh_state):
        fresh_state.training_result = _fake_fit()
        fresh_state.dataset = self._multidecade_dataset()
        page.initializePage()
        assert page._agg_group_combo is not None
        assert page._agg_group_combo.count() == 2
        assert page._is_grouped() is False  # defaults to All tests

    def test_switching_to_decade_renders_one_band_per_decade(
        self, page, fresh_state,
    ):
        fresh_state.training_result = _fake_fit()
        fresh_state.dataset = self._multidecade_dataset()
        page.initializePage()
        ax = page._plots["aggregate_ss"].get_axes()
        assert len(ax.collections) == 1  # ungrouped: single band

        page._agg_group_combo.setCurrentIndex(1)  # By strain-rate decade
        assert page._is_grouped() is True
        ax = page._plots["aggregate_ss"].get_axes()
        assert len(ax.collections) == 2  # two decades -> two bands
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any("/s" in lbl for lbl in labels)


class TestAggregateSettingsDialog:
    """The Aggregate… button → settings dialog → re-render wiring."""

    @staticmethod
    def _seed_page(page, fresh_state):
        fresh_state.training_result = _fake_fit()
        fresh_state.dataset = TestAggregateStressStrain._dataset()
        page.initializePage()  # first render seeds _agg_config
        return page

    def test_button_exists_and_config_seeded(self, page, fresh_state):
        self._seed_page(page, fresh_state)
        assert page._agg_settings_btn is not None
        from dynamat.gui.widgets.visualization.aggregate_dialog import AggregateConfig
        assert isinstance(page._agg_config, AggregateConfig)

    def test_accepting_dialog_updates_config_and_rerenders(
        self, page, fresh_state, monkeypatch,
    ):
        self._seed_page(page, fresh_state)
        ax = page._plots["aggregate_ss"].get_axes()
        assert len(ax.collections) >= 1  # band present before

        import dataclasses
        from PyQt6.QtWidgets import QDialog
        import dynamat.gui.widgets.analysis.strength_model_calibration.pages.jcfit_summary_page as mod

        class _FakeDialog:
            # Mirrors the real dialog: never mutates its seed, returns a
            # fresh edited config from .config() (only read on accept).
            def __init__(self, cfg, parent=None):
                self._edited = dataclasses.replace(cfg, show_band=False, statistic="mean")

            def exec(self):
                return QDialog.DialogCode.Accepted

            def config(self):
                return self._edited

        monkeypatch.setattr(mod, "AggregateSettingsDialog", _FakeDialog)
        page._on_aggregate_settings()

        assert page._agg_config.show_band is False
        assert page._agg_config.statistic == "mean"
        ax = page._plots["aggregate_ss"].get_axes()
        assert len(ax.collections) == 0  # band gone after re-render

    def test_rejecting_dialog_leaves_config_unchanged(
        self, page, fresh_state, monkeypatch,
    ):
        self._seed_page(page, fresh_state)
        before = page._agg_config.statistic

        from PyQt6.QtWidgets import QDialog
        import dynamat.gui.widgets.analysis.strength_model_calibration.pages.jcfit_summary_page as mod

        class _RejectDialog:
            def __init__(self, cfg, parent=None):
                import dataclasses
                self._edited = dataclasses.replace(cfg, statistic="mean")

            def exec(self):
                return QDialog.DialogCode.Rejected

            def config(self):
                return self._edited  # never read on reject

        monkeypatch.setattr(mod, "AggregateSettingsDialog", _RejectDialog)
        page._on_aggregate_settings()
        assert page._agg_config.statistic == before  # unchanged on cancel


class TestViewTargetPage:
    """The shared launcher/auto-load routing helper."""

    def test_simplified_routes_to_summary(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            view_target_page, METHOD_SIMPLIFIED_FIT, PAGE_JCFIT_SUMMARY,
        )
        assert view_target_page(METHOD_SIMPLIFIED_FIT) == PAGE_JCFIT_SUMMARY

    def test_pinn_routes_to_evaluation(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            view_target_page, METHOD_PINN, PAGE_EVALUATION,
        )
        assert view_target_page(METHOD_PINN) == PAGE_EVALUATION

    def test_none_routes_to_evaluation(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            view_target_page, PAGE_EVALUATION,
        )
        assert view_target_page(None) == PAGE_EVALUATION
