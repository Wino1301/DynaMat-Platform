"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.forward_validation_page``.

``ForwardValidationPage`` is Page 11 of the Strength-Model calibration
wizard.  Per-test forward-solver predictions: select a row in the
metrics table, click Compute, the page runs ``constitutive_predict``
along the test's measured strain-rate profile and renders observed
vs forward on two tabs (σ-ε, T*-ε).

The heavy compute path (torch + scipy ODE per test) is exercised by
the calibration.pinn.forward.solver unit tests; this file focuses on the
table + row-selection + cache + dispatch surface.

Validates that:
- Construction wires title / subtitle, widget slots None, both
  caches empty.
- ``_resolve_assessment`` 7 paths: single-seed; no-data; ensemble
  per-seed; ensemble aggregate row via the sentinel; ensemble
  aggregate row via the ``None`` default; missing ensemble attrs;
  IndexError on out-of-range.  The aggregate-row test goes through
  ``CalibrationState.is_ensemble_row_selected`` rather than an
  inline sentinel comparison.
- ``_resolve_network`` 4 paths: None; single-run .network direct;
  ensemble seed walk; missing-attrs / IndexError → None.
- ``_populate_table`` caches per_test in populate order and stamps
  each row's cache index onto its Test ID cell, inserts the
  documented %.2f / %.4f / %.3f cell formats, re-enables sorting,
  and builds metric cells that sort numerically (plain-text cells
  would order "9.50" after "12.30").
- ``_find_test`` returns the matching ``TestData`` by id, ``None``
  when dataset absent or id not in tests.
- ``_update_selection_label`` builds the bullet-separated info
  strip + optional suffix; missing CCC / RMSE dropped; switches the
  stylesheet from placeholder italic-gray to white.
- ``_on_row_changed`` ignores same-row column moves; disables
  Compute button on negative row; disables when the row doesn't
  resolve to a cache entry; enables Compute when a valid row is
  selected; hits the cached branch (renders directly from cache +
  "(cached)" suffix) when the prediction is present.
- ``_on_compute_clicked`` no-ops when _table is None or no row
  resolves; otherwise dispatches to ``_solve_and_render`` with the
  cache-resolved metrics dict — the *visible* row's test, which
  holds after a sort (row index alone did not).
- ``validatePage`` returns True unconditionally.
- ``_clear_display`` resets table, label, compute button, both
  plots, both caches; defensive against missing widgets.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages._metric_table import (
    tag_row_index,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
    forward_validation_page as page_mod,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.pages.forward_validation_page import (
    ForwardValidationPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    SELECTED_MODEL_ENSEMBLE,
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


def _seed_selectable_rows(page, per_test):
    """Build a table whose rows resolve back to ``per_test`` on selection.

    Reproduces what ``_populate_table`` stamps: the row → metrics
    mapping travels in the ``METRICS_ROLE`` user-role index on each
    column-0 item, *not* in the row number (the table sorts).  Tests
    driving ``_on_row_changed`` / ``_on_compute_clicked`` must seed
    rows this way — a bare ``_per_test_cache`` assignment leaves the
    table unresolvable.
    """
    _make_table(page)
    page._per_test_cache = list(per_test)
    for idx, metrics in enumerate(per_test):
        row = page._table.rowCount()
        page._table.insertRow(row)
        page._table.setItem(
            row, 0,
            tag_row_index(QTableWidgetItem(metrics.get("test_id", "")), idx),
        )
    return page._table


# ============================================================================
# Per-test n_eval — hardcoded module constant (no widget, no TTL link)
# ============================================================================

class TestPerTestNEval:

    def test_per_test_n_eval_is_module_constant(self):
        """Page 11 uses a hardcoded n_eval — plot-only, no ontology pin."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
            forward_validation_page as mod,
        )
        assert isinstance(mod._PER_TEST_N_EVAL, int)
        assert 50 <= mod._PER_TEST_N_EVAL <= 10000

    def test_page_does_not_pin_n_eval_to_state(self, page):
        """Per-test page must not mutate the RDF-linked form-data key.

        Page 10 owns ``dyn:hasForwardEvalPoints``.  This page is a
        plot-only consumer, so visiting it (or running its solver)
        must leave ``state.calibration_config_form_data`` untouched
        — otherwise the per-test value would shadow Page 10's pin.
        """
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        # Even after _on_page_ready (which used to call
        # _restore_n_eval_from_state), the form data must be unchanged.
        page.state.calibration_config_form_data = {
            f"{DYN_NS}hasForwardEvalPoints": 2200,
        }
        page._on_page_ready()
        assert page.state.calibration_config_form_data[
            f"{DYN_NS}hasForwardEvalPoints"
        ] == 2200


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

    def test_ensemble_per_seed_selection_returns_that_assessment(
        self, page, fresh_state,
    ):
        """Per-seed row → that seed's assessment dict."""
        seed_a = {"per_test": [{"test_id": "M1"}]}
        sr = SimpleNamespace(assessment=seed_a)
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[sr],
        )
        fresh_state.selected_model_id = 0
        assert page._resolve_assessment() is seed_a

    def test_ensemble_row_sentinel_returns_cross_seed_assessment(
        self, page, fresh_state, monkeypatch,
    ):
        """Aggregate row → ``get_ensemble_assessment()``.

        The ensemble-row test routes through
        ``is_ensemble_row_selected`` rather than comparing the
        sentinel inline — pinned so the accessor stays the single
        source of that rule.
        """
        agg = {"per_test": [{"test_id": "M1", "RMSE_median": 1.0}]}
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[SimpleNamespace(assessment={"per_test": []})],
        )
        fresh_state.selected_model_id = SELECTED_MODEL_ENSEMBLE
        monkeypatch.setattr(
            fresh_state, "get_ensemble_assessment", lambda: agg,
        )
        assert page._resolve_assessment() is agg

    def test_ensemble_row_default_none_returns_cross_seed_assessment(
        self, page, fresh_state, monkeypatch,
    ):
        """None is the initial selection and defaults to the aggregate row."""
        agg = {"per_test": []}
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},
            median_seed_index=0,
            seed_results=[SimpleNamespace(assessment={"per_test": [{}]})],
        )
        fresh_state.selected_model_id = None
        monkeypatch.setattr(
            fresh_state, "get_ensemble_assessment", lambda: agg,
        )
        assert page._resolve_assessment() is agg

    def test_missing_ensemble_attrs_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(jc_params={})
        assert page._resolve_assessment() is None

    def test_index_out_of_range_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
            median_seed_index=99, seed_results=[],
        )
        fresh_state.selected_model_id = 0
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
        """Ensemble + default (Ensemble row) → median seed network."""
        net = object()
        median_tr = SimpleNamespace(network=net)
        median_sr = SimpleNamespace(training_result=median_tr)
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[median_sr],
        )
        assert page._resolve_network() is net

    def test_ensemble_seed_without_training_result_returns_none(
        self, page, fresh_state,
    ):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
            median_seed_index=0,
            seed_results=[SimpleNamespace()],
        )
        assert page._resolve_network() is None


# ============================================================================
# _populate_table
# ============================================================================

class TestPopulateTable:

    def test_metric_cells_sort_numerically(self, page):
        """Wiring guard: metric columns carry a numeric sort key.

        Plain ``QTableWidgetItem`` sorts the formatted text, which
        puts "9.50" after "12.30".
        """
        _make_table(page)
        page._populate_table([
            {"test_id": "T1", "RMSE": 12.3},
            {"test_id": "T2", "RMSE": 9.5},
        ])
        page._table.sortItems(1, Qt.SortOrder.AscendingOrder)
        assert [page._table.item(r, 1).text() for r in range(2)] == [
            "9.50", "12.30",
        ]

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

    def test_unresolvable_row_disables_compute(self, page):
        page._compute_btn = QPushButton()
        page._compute_btn.setEnabled(True)
        _seed_selectable_rows(page, [])
        page._on_row_changed(5, 0, 0, 0)
        assert page._compute_btn.isEnabled() is False

    def test_uncached_row_enables_compute_and_clears_plots(self, page):
        page._compute_btn = QPushButton()
        page._compute_btn.setEnabled(False)
        page._selection_label = QLabel()
        page._sigma_plot = MagicMock()
        page._tstar_plot = MagicMock()
        _seed_selectable_rows(page, [{"test_id": "T1"}])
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
        _seed_selectable_rows(page, [{"test_id": "T1"}])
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
        _seed_selectable_rows(page, [{"test_id": "T1"}])
        page._table.setCurrentCell(0, 0)
        called: list = []
        monkeypatch.setattr(
            page, "_solve_and_render", lambda m: called.append(m),
        )
        page._on_compute_clicked()
        assert called == [{"test_id": "T1"}]

    def test_solves_the_visible_row_after_sorting(self, page, monkeypatch):
        """Regression: Compute must solve the test the user selected.

        Row number and cache position diverge as soon as the table
        sorts — which it does on populate.  Resolving by row index
        sent the solver at whichever test sat at that offset in the
        assessor's output instead of the highlighted one.
        """
        _seed_selectable_rows(
            page,
            [{"test_id": "T_charlie"}, {"test_id": "T_alpha"},
             {"test_id": "T_bravo"}],
        )
        page._table.setSortingEnabled(True)
        page._table.sortItems(0, Qt.SortOrder.AscendingOrder)
        called: list = []
        monkeypatch.setattr(
            page, "_solve_and_render", lambda m: called.append(m),
        )
        for row in range(page._table.rowCount()):
            called.clear()
            page._table.setCurrentCell(row, 0)
            page._on_compute_clicked()
            assert called[0]["test_id"] == page._table.item(row, 0).text()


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


# ============================================================================
# _resolve_member_networks — who the Ensemble-row solve integrates
# ============================================================================

class TestResolveMemberNetworks:

    def _ensemble(self, fresh_state, nets, aggregated=None):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},
            seed_results=[
                SimpleNamespace(
                    training_result=(
                        SimpleNamespace(network=n) if n is not None else None
                    ),
                )
                for n in nets
            ],
            aggregated_seed_indices=aggregated,
        )

    def test_uses_the_aggregated_subset(self, page, fresh_state):
        """Stage-matched members only — the card's own subset.

        A fallback seed excluded from the consensus must not move the
        forward median either, or the plotted curve and the card
        describe different ensembles.
        """
        nets = [object(), object(), object()]
        self._ensemble(fresh_state, nets, aggregated=[0, 2])
        assert page._resolve_member_networks() == [nets[0], nets[2]]

    def test_falls_back_to_every_member(self, page, fresh_state):
        nets = [object(), object()]
        self._ensemble(fresh_state, nets, aggregated=None)
        assert page._resolve_member_networks() == nets

    def test_member_without_network_is_skipped(self, page, fresh_state):
        nets = [object(), None, object()]
        self._ensemble(fresh_state, nets)
        assert page._resolve_member_networks() == [nets[0], nets[2]]

    def test_no_result_is_empty(self, page, fresh_state):
        assert page._resolve_member_networks() == []


# ============================================================================
# _aggregate_predictions — the Ensemble-row forward aggregate
# ============================================================================

class TestAggregatePredictions:
    """Median + IQR envelope across member solves.

    The strain grid comes from the first member — the trajectory is
    prescribed by the test's measured rate profile, so every member
    integrates the same strain(t) (the EnsemblePredictor Mode 2
    construction) and per-point statistics are well defined.
    """

    def _pred(self, level, status="success"):
        n = 5
        return SimpleNamespace(
            strain=np.linspace(0.0, 0.2, n),
            stress=np.full(n, float(level)),
            T_star=np.full(n, float(level) / 1e4),
            solve_status=status,
        )

    def test_median_and_envelope(self):
        agg = page_mod._aggregate_predictions(
            [self._pred(100.0), self._pred(200.0), self._pred(300.0)],
        )
        assert np.allclose(agg.stress, 200.0)
        assert np.allclose(agg.stress_p25, 150.0)
        assert np.allclose(agg.stress_p75, 250.0)
        assert np.allclose(agg.T_star, 0.02)
        assert agg.n_members == 3

    def test_strain_grid_comes_from_the_first_member(self):
        preds = [self._pred(100.0), self._pred(200.0), self._pred(300.0)]
        agg = page_mod._aggregate_predictions(preds)
        assert np.array_equal(agg.strain, preds[0].strain)

    def test_duck_types_the_single_prediction_surface(self):
        """The render + status paths read these four fields off any pred."""
        agg = page_mod._aggregate_predictions(
            [self._pred(100.0), self._pred(200.0), self._pred(300.0)],
        )
        for field in ("strain", "stress", "T_star", "solve_status"):
            assert hasattr(agg, field), field

    def test_solve_status_names_the_member_count(self):
        agg = page_mod._aggregate_predictions(
            [self._pred(100.0), self._pred(200.0, status="max_strain"),
             self._pred(300.0)],
        )
        assert "median of 3 members" in agg.solve_status
        assert "max_strain" in agg.solve_status


# ============================================================================
# Ensemble band rendering
# ============================================================================

class TestEnsembleRenderBand:
    """The aggregate renders median + p25/p75 band; a single pred does not."""

    def _test_stub(self):
        n = 5
        return SimpleNamespace(
            test_id="T1",
            strain=np.linspace(0.0, 0.2, n),
            stress=np.full(n, 500.0),
            T_star=np.full(n, 0.02),
        )

    def _plot_recorder(self):
        return MagicMock()

    def test_sigma_aggregate_draws_the_band(self, page):
        page._sigma_plot = self._plot_recorder()
        agg = page_mod._aggregate_predictions([
            SimpleNamespace(strain=np.linspace(0.0, 0.2, 5),
                            stress=np.full(5, s), T_star=np.full(5, 0.02),
                            solve_status="success")
            for s in (100.0, 200.0, 300.0)
        ])
        mask = np.ones(5, dtype=bool)
        page._render_sigma(self._test_stub(), agg, mask)
        specs = page._sigma_plot.plot_traces.call_args[0][0]
        labels = [s.label for s in specs]
        assert len(specs) == 4
        assert any("ensemble median NN, N=3" in lab for lab in labels)
        assert "p25–p75 band" in labels

    def test_sigma_single_pred_has_no_band(self, page):
        page._sigma_plot = self._plot_recorder()
        pred = SimpleNamespace(strain=np.linspace(0.0, 0.2, 5),
                               stress=np.full(5, 200.0),
                               T_star=np.full(5, 0.02),
                               solve_status="success")
        page._render_sigma(self._test_stub(), pred, np.ones(5, dtype=bool))
        specs = page._sigma_plot.plot_traces.call_args[0][0]
        assert len(specs) == 2
        assert [s.label for s in specs] == ["Observed", "Forward (NN)"]

    def test_tstar_aggregate_draws_the_band(self, page):
        page._tstar_plot = self._plot_recorder()
        agg = page_mod._aggregate_predictions([
            SimpleNamespace(strain=np.linspace(0.0, 0.2, 5),
                            stress=np.full(5, s), T_star=np.full(5, s / 1e4),
                            solve_status="success")
            for s in (100.0, 200.0, 300.0)
        ])
        page._render_tstar(self._test_stub(), agg, np.ones(5, dtype=bool))
        specs = page._tstar_plot.plot_traces.call_args[0][0]
        assert len(specs) == 4
        assert any("ensemble median, N=3" in s.label for s in specs)
