"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.forward_validation_page``.

``ForwardValidationPage`` is Page 11 of the JC-PINN calibration
wizard.  Per-test forward-solver predictions: select a row in the
metrics table, click Compute, the page runs ``constitutive_predict``
along the test's measured strain-rate profile and renders observed
vs forward on two tabs (σ-ε, T*-ε).

The heavy compute path (torch + scipy ODE per test) is exercised by
the JC_PINN.forward.solver unit tests; this file focuses on the
table + row-selection + cache + dispatch surface.

Validates that:
- Construction wires title / subtitle, widget slots None, both
  caches empty.
- ``_resolve_assessment`` 5 paths: single-seed; no-data; ensemble
  median; missing ensemble attrs; IndexError on out-of-range.
- ``_resolve_network`` 4 paths: None; single-run .network direct;
  ensemble seed walk; missing-attrs / IndexError → None.
- ``_populate_table`` caches per_test parallel to rows, inserts the
  documented %.2f / %.4f / %.3f cell formats, re-enables sorting.
- ``_find_test`` returns the matching ``TestData`` by id, ``None``
  when dataset absent or id not in tests.
- ``_update_selection_label`` builds the bullet-separated info
  strip + optional suffix; missing CCC / RMSE dropped; switches the
  stylesheet from placeholder italic-gray to white.
- ``_on_row_changed`` ignores same-row column moves; disables
  Compute button on negative row; disables on IndexError underflow;
  enables Compute when a valid row is selected; hits the cached
  branch (renders directly from cache + "(cached)" suffix) when
  the prediction is present.
- ``_on_compute_clicked`` no-ops when _table is None or row index
  is out of range; otherwise dispatches to ``_solve_and_render``
  with the cache-resolved metrics dict.
- ``validatePage`` returns True unconditionally.
- ``_clear_display`` resets table, label, compute button, both
  plots, both caches; defensive against missing widgets.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.forward_validation_page import (
    ForwardValidationPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ForwardValidationPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _make_table(page):
    page._table = QTableWidget(0, 7)
    page._table.setHorizontalHeaderLabels(
        ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy"]
    )
    page._table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    return page._table


# ============================================================================
# n_eval — moved from forward_predictions_page (Page 10) to here (Page 11)
# ============================================================================

class TestNEvalWidget:

    def test_n_eval_input_initialised(self, page):
        page._setup_ui()
        assert page._n_eval_input is not None
        assert page._n_eval_input.value() == 1000
        # SHACL range mirrors dyn:hasForwardEvalPoints (50-10000).
        assert page._n_eval_input.minimum() == 50
        assert page._n_eval_input.maximum() == 10000

    def test_on_n_eval_changed_writes_to_state(self, page):
        page._setup_ui()
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        page._on_n_eval_changed(2500)
        assert page.state.calibration_config_form_data[
            f"{DYN_NS}hasForwardEvalPoints"
        ] == 2500

    def test_on_n_eval_changed_eager_init_form_data(self, page):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        page.state.calibration_config_form_data = None
        page._on_n_eval_changed(750)
        assert page.state.calibration_config_form_data is not None
        assert page.state.calibration_config_form_data[
            f"{DYN_NS}hasForwardEvalPoints"
        ] == 750

    def test_widget_change_mirrors_to_state(self, page):
        """End-to-end: changing the widget value triggers the signal handler."""
        page._setup_ui()
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        page._n_eval_input.setValue(3000)
        assert page.state.calibration_config_form_data[
            f"{DYN_NS}hasForwardEvalPoints"
        ] == 3000

    def test_restore_n_eval_from_state_syncs_widget(self, page):
        """When state already has a pinned value, widget reflects it on page-ready."""
        page._setup_ui()
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        page.state.calibration_config_form_data = {
            f"{DYN_NS}hasForwardEvalPoints": 2200,
        }
        page._restore_n_eval_from_state()
        assert page._n_eval_input.value() == 2200

    def test_restore_n_eval_no_op_when_state_empty(self, page):
        page._setup_ui()
        page.state.calibration_config_form_data = None
        page._restore_n_eval_from_state()
        # Widget keeps its default — no exception.
        assert page._n_eval_input.value() == 1000


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Forward Validation"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        assert page._table is None
        assert page._selection_label is None
        assert page._compute_btn is None
        assert page._tab_widget is None
        assert page._sigma_plot is None
        assert page._tstar_plot is None

    def test_caches_empty(self, page):
        assert page._per_test_cache == []
        assert page._prediction_cache == {}


# ============================================================================
# _resolve_assessment
# ============================================================================

class TestResolveAssessment:

    def test_single_seed_returns_state_assessment(self, page, fresh_state):
        fresh_state.assessment = {"per_test": []}
        assert page._resolve_assessment() is fresh_state.assessment

    def test_no_data_returns_none(self, page, fresh_state):
        assert page._resolve_assessment() is None

    def test_ensemble_returns_median_seed_assessment(self, page, fresh_state):
        median_a = {"per_test": [{"test_id": "M1"}]}
        median_sr = SimpleNamespace(assessment=median_a)
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=0,
            seed_results=[median_sr],
        )
        assert page._resolve_assessment() is median_a

    def test_missing_ensemble_attrs_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(jc_params={})
        assert page._resolve_assessment() is None

    def test_index_out_of_range_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=99, seed_results=[],
        )
        assert page._resolve_assessment() is None


# ============================================================================
# _resolve_network
# ============================================================================

class TestResolveNetwork:

    def test_no_training_result_returns_none(self, page, fresh_state):
        assert page._resolve_network() is None

    def test_single_run_returns_network_attr(self, page, fresh_state):
        net = object()
        fresh_state.training_result = SimpleNamespace(network=net)
        assert page._resolve_network() is net

    def test_ensemble_walks_to_median_seed_network(self, page, fresh_state):
        net = object()
        median_tr = SimpleNamespace(network=net)
        median_sr = SimpleNamespace(training_result=median_tr)
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=0,
            seed_results=[median_sr],
        )
        assert page._resolve_network() is net

    def test_ensemble_seed_without_training_result_returns_none(
        self, page, fresh_state,
    ):
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=0,
            seed_results=[SimpleNamespace()],
        )
        assert page._resolve_network() is None


# ============================================================================
# _populate_table
# ============================================================================

class TestPopulateTable:

    def test_caches_per_test_parallel_to_rows(self, page):
        _make_table(page)
        per_test = [{"test_id": "T1"}, {"test_id": "T2"}]
        page._populate_table(per_test)
        assert page._per_test_cache == per_test
        assert page._table.rowCount() == 2

    def test_cell_formats(self, page):
        _make_table(page)
        page._populate_table([{
            "test_id": "T1", "RMSE": 12.34, "NRMSE": 0.1234,
            "CCC": 0.95, "mean_bias": 1.0, "rho_e": 0.876,
            "adequacy_ratio": 1.0,
        }])
        assert page._table.item(0, 1).text() == "12.34"
        assert page._table.item(0, 3).text() == "0.9500"
        assert page._table.item(0, 6).text() == "1.000"

    def test_sorting_enabled_after_populate(self, page):
        _make_table(page)
        page._populate_table([{"test_id": "T1"}])
        assert page._table.isSortingEnabled() is True


# ============================================================================
# _find_test
# ============================================================================

class TestFindTest:

    def test_no_dataset_returns_none(self, page, fresh_state):
        assert page._find_test("T1") is None

    def test_matching_id_returned(self, page, fresh_state):
        t1 = SimpleNamespace(test_id="T1")
        t2 = SimpleNamespace(test_id="T2")
        fresh_state.dataset = SimpleNamespace(tests=[t1, t2])
        assert page._find_test("T2") is t2

    def test_missing_id_returns_none(self, page, fresh_state):
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1"),
        ])
        assert page._find_test("X") is None


# ============================================================================
# _update_selection_label
# ============================================================================

class TestUpdateSelectionLabel:

    def test_full_metrics(self, page):
        page._selection_label = QLabel()
        page._update_selection_label({
            "test_id": "T1", "CCC": 0.95, "RMSE": 42.1,
        })
        text = page._selection_label.text()
        assert "Selected: T1" in text
        assert "CCC=0.950" in text
        assert "RMSE=42.10 MPa" in text
        assert "white" in page._selection_label.styleSheet().lower()

    def test_suffix_appended(self, page):
        page._selection_label = QLabel()
        page._update_selection_label(
            {"test_id": "T1"}, suffix=" (cached)",
        )
        assert page._selection_label.text().endswith(" (cached)")

    def test_missing_metrics_dropped(self, page):
        page._selection_label = QLabel()
        page._update_selection_label({
            "test_id": "T1", "CCC": None, "RMSE": None,
        })
        assert page._selection_label.text() == "Selected: T1"


# ============================================================================
# _on_row_changed
# ============================================================================

class TestOnRowChanged:

    def test_ignores_same_row_column_move(self, page):
        # Column move within same row → no state mutation.
        page._compute_btn = QPushButton()
        page._compute_btn.setEnabled(False)
        page._on_row_changed(0, 1, 0, 0)
        # Compute button untouched.
        assert page._compute_btn.isEnabled() is False

    def test_negative_row_disables_compute(self, page):
        page._compute_btn = QPushButton()
        page._compute_btn.setEnabled(True)
        page._on_row_changed(-1, 0, 0, 0)
        assert page._compute_btn.isEnabled() is False

    def test_index_error_disables_compute(self, page):
        page._compute_btn = QPushButton()
        page._compute_btn.setEnabled(True)
        page._per_test_cache = []
        page._on_row_changed(5, 0, 0, 0)
        assert page._compute_btn.isEnabled() is False

    def test_uncached_row_enables_compute_and_clears_plots(self, page):
        page._compute_btn = QPushButton()
        page._compute_btn.setEnabled(False)
        page._selection_label = QLabel()
        page._sigma_plot = MagicMock()
        page._tstar_plot = MagicMock()
        page._per_test_cache = [{"test_id": "T1"}]
        page._on_row_changed(0, 0, -1, 0)
        assert page._compute_btn.isEnabled() is True
        # Plots cleared + refreshed (the documented uncached branch).
        page._sigma_plot.clear.assert_called_once()
        page._tstar_plot.clear.assert_called_once()
        # Suffix indicates the user must click Compute.
        assert "Compute" in page._selection_label.text()

    def test_cached_row_renders_from_cache(
        self, page, fresh_state, monkeypatch,
    ):
        # Documented cached branch: prediction already present, page
        # skips the solver and dispatches straight to render.
        page._compute_btn = QPushButton()
        page._selection_label = QLabel()
        page._sigma_plot = MagicMock()
        page._tstar_plot = MagicMock()
        page._per_test_cache = [{"test_id": "T1"}]
        page._prediction_cache = {"T1": "cached_pred"}
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1", w_point=np.array([1.0, 1.0])),
        ])
        sigma_calls: list = []
        tstar_calls: list = []
        monkeypatch.setattr(
            page, "_render_sigma",
            lambda test, pred, mask: sigma_calls.append((test, pred)),
        )
        monkeypatch.setattr(
            page, "_render_tstar",
            lambda test, pred, mask: tstar_calls.append((test, pred)),
        )
        page._on_row_changed(0, 0, -1, 0)
        # Both renders fired with the cached prediction.
        assert len(sigma_calls) == 1
        assert sigma_calls[0][1] == "cached_pred"
        assert len(tstar_calls) == 1
        # Suffix marks the cached state.
        assert "cached" in page._selection_label.text().lower()


# ============================================================================
# _on_compute_clicked
# ============================================================================

class TestOnComputeClicked:

    def test_no_op_when_table_none(self, page, monkeypatch):
        # Pre-_setup_ui defensive.
        page._table = None
        called: list = []
        monkeypatch.setattr(
            page, "_solve_and_render", lambda m: called.append(m),
        )
        page._on_compute_clicked()
        assert called == []

    def test_no_op_when_no_row_selected(self, page, monkeypatch):
        _make_table(page)
        page._per_test_cache = []
        called: list = []
        monkeypatch.setattr(
            page, "_solve_and_render", lambda m: called.append(m),
        )
        page._on_compute_clicked()
        assert called == []

    def test_dispatches_to_solve_and_render(self, page, monkeypatch):
        _make_table(page)
        page._per_test_cache = [{"test_id": "T1"}]
        page._table.insertRow(0)
        page._table.setItem(0, 0, QTableWidgetItem("T1"))
        page._table.setCurrentCell(0, 0)
        called: list = []
        monkeypatch.setattr(
            page, "_solve_and_render", lambda m: called.append(m),
        )
        page._on_compute_clicked()
        assert called == [{"test_id": "T1"}]


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_true_unconditionally(self, page):
        assert page.validatePage() is True


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_table_label_button_plots_caches(self, page):
        _make_table(page)
        page._table.insertRow(0)
        page._selection_label = QLabel("stale")
        page._compute_btn = QPushButton()
        page._compute_btn.setEnabled(True)
        page._sigma_plot = MagicMock()
        page._tstar_plot = MagicMock()
        page._per_test_cache = [{"test_id": "T1"}]
        page._prediction_cache = {"T1": "pred"}

        page._clear_display()

        assert page._table.rowCount() == 0
        assert "Select a test row" in page._selection_label.text()
        assert page._compute_btn.isEnabled() is False
        page._sigma_plot.clear.assert_called_once()
        page._tstar_plot.clear.assert_called_once()
        assert page._per_test_cache == []
        assert page._prediction_cache == {}

    def test_defensive_against_missing_widgets(self, page):
        page._table = None
        page._selection_label = None
        page._compute_btn = None
        page._sigma_plot = None
        page._tstar_plot = None
        page._clear_display()  # must not raise
        assert page._per_test_cache == []
        assert page._prediction_cache == {}
