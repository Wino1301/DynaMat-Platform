"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_assessor_page``.

``ModelAssessorPage`` is Page 5 of the Strength-Model calibration wizard.
Surfaces per-test fit quality: summary medians + per-test metrics
table + three fit-quality figures (RMSE vs rate, CCC vs rate,
Adequacy distribution).  The per-test data lives on this page; Pages
6 and 7 read the same ``state.assessment`` rather than recomputing.

Heavy ``_setup_ui`` builds the summary grid + table + three plot
widgets; per-method tests stub the widgets onto the page instance
to keep the test surface focused on the population + dispatch logic.

Validates that:
- Construction wires title / subtitle, summary-label dict empty,
  table / compute-button / tab slots None, plot dict empty.
- ``_resolve_assessment`` 6 paths (same shape as the
  ``ResidualOverlayPage`` resolver): single-seed, no-data, ensemble
  median, missing ensemble attrs, IndexError, missing-assessment
  attr.
- ``_populate_summary`` formats the 3 documented medians with the
  documented precision (RMSE %.2f ± %.2f IQR, CCC %.4f,
  adequacy %.3f) and defaults to 0 on missing keys.
- ``_populate_assessment`` resets the table before insert, populates
  one row per test, formats every numeric column to the documented
  precision, defaults missing keys to 0 via ``.get(key, 0)``, and
  re-enables sorting after the insert loop.
- ``_populate_assessment`` builds metric cells that sort
  numerically — a plain-text cell would order "9.50" after
  "12.30".
- ``_on_compute_metrics`` short-circuits with a warning when no
  training result; short-circuits with a different warning when
  the resolver returns None (ensemble still aggregating); otherwise
  populates the three sections and updates status.
- ``_on_page_ready`` runs the same population pipeline on entry, but
  silently (no status update / no warnings) — the documented contract
  is "auto-populate; the Refresh button is the only loud surface".
- The three plot helpers (``_plot_rmse_vs_rate`` /
  ``_plot_ccc_vs_rate`` / ``_plot_adequacy_distribution``) are
  defensive: missing plot widget → no-op; empty per_test → ``clear``
  only; exception in the plot path → logged at warning, not
  propagated (so a backend hiccup doesn't crash the page).
- ``validatePage`` returns True unconditionally (informational page).
- ``_clear_display`` resets every summary label, the assessment
  table, and every plot in ``_plots``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QGridLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_assessor_page import (
    ModelAssessorPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# Fixtures + helpers
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ModelAssessorPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _seed_summary_labels(page):
    page._summary_labels = {
        "rmse": QLabel(),
        "ccc": QLabel(),
        "adequacy": QLabel(),
    }


def _seed_assessment_table(page):
    page._assessment_table = QTableWidget(0, 8)
    page._assessment_table.setHorizontalHeaderLabels(
        ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy", "Set"]
    )


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Model Assessor"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_summary_labels_dict_empty(self, page):
        assert page._summary_labels == {}

    def test_assessment_table_none(self, page):
        assert page._assessment_table is None

    def test_compute_btn_none(self, page):
        assert page._compute_btn is None

    def test_viz_tabs_none(self, page):
        assert page._viz_tabs is None

    def test_plots_dict_empty(self, page):
        assert page._plots == {}


# ============================================================================
# _resolve_assessment (same shape as ResidualOverlayPage)
# ============================================================================

class TestResolveAssessment:

    def test_single_seed_returns_state_assessment(self, page, fresh_state):
        fresh_state.assessment = {"per_test": [{"test_id": "T1"}]}
        assert page._resolve_assessment() is fresh_state.assessment

    def test_no_assessment_no_ensemble_returns_none(self, page, fresh_state):
        assert fresh_state.assessment is None
        assert fresh_state.training_result is None
        assert page._resolve_assessment() is None

    def test_ensemble_per_seed_selection_returns_that_seed_assessment(
        self, page, fresh_state,
    ):
        """Per-seed row selection → that seed's assessment dict."""
        seed_a = {"per_test": [{"test_id": "M1"}]}
        other = {"per_test": [{"test_id": "X"}]}
        sr0 = SimpleNamespace(assessment=other)
        sr1 = SimpleNamespace(assessment=seed_a)
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},
            median_seed_index=1,
            seed_results=[sr0, sr1],
        )
        fresh_state.selected_model_id = 1  # per-seed row
        assert page._resolve_assessment() is seed_a

    def test_training_result_missing_ensemble_attrs_returns_none(
        self, page, fresh_state,
    ):
        fresh_state.training_result = SimpleNamespace(jc_params={"A": 100})
        assert page._resolve_assessment() is None

    def test_median_seed_index_out_of_range_returns_none(
        self, page, fresh_state,
    ):
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=99, seed_results=[],
        )
        assert page._resolve_assessment() is None

    def test_median_seed_without_assessment_returns_none(
        self, page, fresh_state,
    ):
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=0,
            seed_results=[SimpleNamespace()],
        )
        assert page._resolve_assessment() is None


# ============================================================================
# _populate_summary
# ============================================================================

class TestPopulateSummary:

    def test_full_summary_formatted(self, page):
        _seed_summary_labels(page)
        summary = {
            "RMSE_median": 42.123, "RMSE_iqr": 5.678,
            "CCC_median": 0.95678,
            "adequacy_ratio_median": 1.234,
        }
        page._populate_summary(summary)
        # Documented formats: "%.2f ± %.2f" for RMSE, %.4f for CCC,
        # %.3f for adequacy.
        assert page._summary_labels["rmse"].text() == "42.12 ± 5.68"
        assert page._summary_labels["ccc"].text() == "0.9568"
        assert page._summary_labels["adequacy"].text() == "1.234"

    def test_missing_keys_default_to_zero(self, page):
        _seed_summary_labels(page)
        page._populate_summary({})
        assert page._summary_labels["rmse"].text() == "0.00 ± 0.00"
        assert page._summary_labels["ccc"].text() == "0.0000"
        assert page._summary_labels["adequacy"].text() == "0.000"


# ============================================================================
# _populate_assessment
# ============================================================================

class TestPopulateAssessment:

    def test_metric_cells_sort_numerically(self, page):
        """Wiring guard: metric columns carry a numeric sort key.

        Plain ``QTableWidgetItem`` sorts the formatted text, which
        puts "9.50" after "12.30".
        """
        _seed_assessment_table(page)
        page._populate_assessment([
            {"test_id": "T1", "RMSE": 12.3},
            {"test_id": "T2", "RMSE": 9.5},
        ])
        page._assessment_table.sortItems(1, Qt.SortOrder.AscendingOrder)
        assert [page._assessment_table.item(r, 1).text() for r in range(2)] == [
            "9.50", "12.30",
        ]

    def test_inserts_one_row_per_test(self, page):
        _seed_assessment_table(page)
        page._populate_assessment([
            {"test_id": "T1"}, {"test_id": "T2"}, {"test_id": "T3"},
        ])
        assert page._assessment_table.rowCount() == 3

    def test_resets_table_before_repopulating(self, page):
        _seed_assessment_table(page)
        # Pre-populate with stale rows.
        page._assessment_table.insertRow(0)
        page._assessment_table.insertRow(0)
        page._populate_assessment([{"test_id": "T1"}])
        assert page._assessment_table.rowCount() == 1

    def test_documented_cell_formats(self, page):
        _seed_assessment_table(page)
        page._populate_assessment([{
            "test_id": "SS316_0040",
            "RMSE": 42.123,
            "NRMSE": 0.12345,
            "CCC": 0.95678,
            "mean_bias": -1.234,
            "rho_e": 0.876,
            "adequacy_ratio": 1.000,
        }])
        # %.2f for RMSE / mean_bias, %.4f for NRMSE / CCC,
        # %.3f for rho_e / adequacy.
        assert page._assessment_table.item(0, 0).text() == "SS316_0040"
        assert page._assessment_table.item(0, 1).text() == "42.12"
        assert page._assessment_table.item(0, 2).text() == "0.1235"
        assert page._assessment_table.item(0, 3).text() == "0.9568"
        assert page._assessment_table.item(0, 4).text() == "-1.23"
        assert page._assessment_table.item(0, 5).text() == "0.876"
        assert page._assessment_table.item(0, 6).text() == "1.000"

    def test_missing_keys_render_em_dash(self, page):
        """Post-refactor: missing metric values render as ``"—"``.

        Pre-refactor the page used ``dict.get(key, 0.0)`` which
        rendered 0.00 / 0.0000 / 0.000 placeholders.  The new
        ``_format_metric_cell`` distinguishes missing-value (em-dash)
        from real zero — cleaner for both per-seed and ensemble-row
        renderings.
        """
        _seed_assessment_table(page)
        page._populate_assessment([{"test_id": "X"}])
        assert page._assessment_table.item(0, 1).text() == "—"
        assert page._assessment_table.item(0, 3).text() == "—"
        assert page._assessment_table.item(0, 6).text() == "—"

    def test_sorting_enabled_after_populate(self, page):
        _seed_assessment_table(page)
        assert page._assessment_table.isSortingEnabled() is False
        page._populate_assessment([{"test_id": "T1"}])
        # Documented: enable sorting AFTER inserts so user can sort
        # interactively without the only-1-row-survives bug.
        assert page._assessment_table.isSortingEnabled() is True


class TestValidationRows:
    """The validation set's tests follow the training tests, marked (H34)."""

    def test_each_row_says_its_set(self, page):
        """The table re-sorts once filled, so the Set column marks the rows, not their order."""
        _seed_assessment_table(page)
        page._populate_assessment(
            [{"test_id": "T1", "RMSE": 10.0}], [{"test_id": "V1", "RMSE": 30.0}],
        )
        table = page._assessment_table
        rows = {table.item(r, 0).text(): r for r in range(table.rowCount())}
        assert set(rows) == {"T1", "V1"}
        assert table.item(rows["T1"], 7).text() == "Training"
        assert table.item(rows["V1"], 7).text() == "Validation"
        assert table.item(rows["V1"], 0).font().italic()
        assert not table.item(rows["T1"], 0).font().italic()

    def test_summary_row_shows_the_set(self, page):
        host = QWidget()  # keeps the grid alive
        page._build_summary(QGridLayout(host))
        page._populate_validation_summary(
            {"RMSE_median": 31.25, "RMSE_iqr": 4.5, "CCC_median": 0.9123,
             "adequacy_ratio_median": 1.5, "n_tests": 3},
        )
        assert page._validation_labels["rmse"].text() == "31.25 ± 4.50"
        assert page._validation_labels["ccc"].text() == "0.9123"
        assert page._validation_caption.text() == "Validation (3)"
        assert not page._validation_caption.isHidden()

    def test_summary_row_hidden_without_a_set(self, page):
        host = QWidget()  # keeps the grid alive
        page._build_summary(QGridLayout(host))
        page._populate_validation_summary(None)
        assert page._validation_caption.isHidden()
        assert all(label.isHidden() for label in page._validation_labels.values())

    def test_a_missing_value_reads_as_a_dash(self, page):
        host = QWidget()  # keeps the grid alive
        page._build_summary(QGridLayout(host))
        page._populate_validation_summary({"RMSE_median": 31.0, "n_tests": 1})
        assert page._validation_labels["rmse"].text() == "31.00"
        assert page._validation_labels["adequacy"].text() == "—"

    def test_plots_draw_the_set_as_a_second_trace(self, page):
        plot = MagicMock()
        page._plots = {"rmse_vs_rate": plot}
        page._plot_rmse_vs_rate(
            [{"strain_rate_mean": 100.0, "RMSE": 10.0}],
            [{"strain_rate_mean": 900.0, "RMSE": 30.0}],
        )
        specs = plot.plot_traces.call_args[0][0]
        assert [s.label for s in specs] == ["Training", "Validation"]
        assert specs[1].style["marker"] == "s"

    def test_adequacy_histogram_of_the_set_shares_the_bins(self, page):
        plot = MagicMock()
        page._plots = {"adequacy_dist": plot}
        page._plot_adequacy_distribution(
            [{"adequacy_ratio": 1.0}, {"adequacy_ratio": 1.2}],
            [{"adequacy_ratio": 2.0}],
        )
        calls = plot.get_axes.return_value.hist.call_args_list
        assert len(calls) == 2
        assert list(calls[0].kwargs["bins"]) == list(calls[1].kwargs["bins"])
        assert max(calls[0].kwargs["bins"]) >= 2.0


# ============================================================================
# _on_compute_metrics
# ============================================================================

class TestOnComputeMetrics:

    def test_no_training_result_warns(self, page, fresh_state, monkeypatch):
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_metrics()
        assert warnings[0][0] == "No Results"

    def test_no_assessment_warns_ensemble_path(
        self, page, fresh_state, monkeypatch,
    ):
        # Training result exists but resolver returns None — documented
        # "ensemble still aggregating" branch.
        fresh_state.training_result = SimpleNamespace()  # truthy but no ensemble
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_metrics()
        assert warnings[0][0] == "No Assessment"

    def test_happy_path_dispatches_to_3_populate_methods(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.training_result = SimpleNamespace()
        fresh_state.assessment = {
            "per_test": [{"test_id": "T1"}, {"test_id": "T2"}],
            "summary": {"RMSE_median": 10.0, "CCC_median": 0.9},
            "validation_per_test": [{"test_id": "V1"}],
        }
        calls: list = []
        monkeypatch.setattr(
            page, "_populate_summary", lambda s: calls.append(("summary", s)),
        )
        monkeypatch.setattr(
            page, "_populate_assessment", lambda pt, v: calls.append(("table", pt, v)),
        )
        monkeypatch.setattr(
            page, "_render_plots", lambda pt, v: calls.append(("plots", pt, v)),
        )
        page._on_compute_metrics()
        assert calls[0][0] == "summary"
        assert calls[1][0] == "table"
        assert calls[2][0] == "plots"
        # The validation set's rows reach the table and the plots (H34).
        assert calls[1][2] == calls[2][2] == [{"test_id": "V1"}]
        # Status update mentions test count.
        # (set_status is the BaseWizardPage method; not asserted here
        # to avoid dragging the inherited surface into this test.)


# ============================================================================
# _on_page_ready
# ============================================================================

class TestOnPageReady:

    def test_no_training_result_no_op(self, page, fresh_state, monkeypatch):
        called: list = []
        monkeypatch.setattr(
            page, "_populate_summary", lambda s: called.append(s),
        )
        page._on_page_ready()
        assert called == []

    def test_unresolvable_assessment_no_op(self, page, fresh_state, monkeypatch):
        fresh_state.training_result = SimpleNamespace()
        called: list = []
        monkeypatch.setattr(
            page, "_populate_summary", lambda s: called.append(s),
        )
        page._on_page_ready()
        assert called == []

    def test_happy_path_runs_pipeline_silently(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.training_result = SimpleNamespace()
        fresh_state.assessment = {
            "per_test": [{"test_id": "T1"}],
            "summary": {"CCC_median": 0.9},
        }
        calls: list = []
        monkeypatch.setattr(
            page, "_populate_summary", lambda s: calls.append(("sum", s)),
        )
        monkeypatch.setattr(
            page, "_populate_assessment", lambda pt, v: calls.append(("tab", pt, v)),
        )
        monkeypatch.setattr(
            page, "_render_plots", lambda pt, v: calls.append(("plt", pt, v)),
        )
        page._on_page_ready()
        assert len(calls) == 3
        assert calls[1][2] == []  # no validation set
        # No show_warning needed — silent on entry per the documented
        # contract.


# ============================================================================
# Plot helpers — defensive paths
# ============================================================================

class TestPlotHelpersDefensive:

    def test_rmse_vs_rate_no_op_when_plot_missing(self, page):
        # Plot dict empty — defensive no-op without raising.
        page._plots = {}
        page._plot_rmse_vs_rate([{"strain_rate_mean": 100.0, "RMSE": 10.0}])

    def test_rmse_vs_rate_empty_per_test_clears_only(self, page):
        plot = MagicMock()
        page._plots = {"rmse_vs_rate": plot}
        page._plot_rmse_vs_rate([])
        plot.clear.assert_called_once()
        # No plot_traces call when per_test is empty.
        plot.plot_traces.assert_not_called()

    def test_rmse_vs_rate_calls_plot_traces(self, page):
        plot = MagicMock()
        page._plots = {"rmse_vs_rate": plot}
        page._plot_rmse_vs_rate([
            {"strain_rate_mean": 100.0, "RMSE": 10.0},
            {"strain_rate_mean": 1000.0, "RMSE": 12.0},
        ])
        plot.clear.assert_called_once()
        plot.plot_traces.assert_called_once()
        plot.refresh.assert_called_once()

    def test_rmse_vs_rate_exception_in_plot_logged_not_raised(
        self, page,
    ):
        plot = MagicMock()
        plot.plot_traces.side_effect = RuntimeError("synthetic")
        page._plots = {"rmse_vs_rate": plot}
        # Must not raise; documented logger.warning catch.
        page._plot_rmse_vs_rate([
            {"strain_rate_mean": 100.0, "RMSE": 10.0},
        ])

    def test_ccc_vs_rate_no_op_when_plot_missing(self, page):
        page._plots = {}
        page._plot_ccc_vs_rate([{"strain_rate_mean": 100.0, "CCC": 0.9}])

    def test_ccc_vs_rate_empty_per_test_clears_only(self, page):
        plot = MagicMock()
        page._plots = {"ccc_vs_rate": plot}
        page._plot_ccc_vs_rate([])
        plot.clear.assert_called_once()
        plot.plot_traces.assert_not_called()

    def test_ccc_vs_rate_happy_path(self, page):
        plot = MagicMock()
        page._plots = {"ccc_vs_rate": plot}
        page._plot_ccc_vs_rate([
            {"strain_rate_mean": 100.0, "CCC": 0.9},
            {"strain_rate_mean": 1000.0, "CCC": 0.85},
        ])
        plot.plot_traces.assert_called_once()
        plot.refresh.assert_called_once()

    def test_adequacy_no_op_when_plot_missing(self, page):
        page._plots = {}
        page._plot_adequacy_distribution([{"adequacy_ratio": 1.0}])

    def test_adequacy_empty_per_test_clears_only(self, page):
        plot = MagicMock()
        # Plot has no get_axes — drops into the plot_traces fallback
        # branch.  But empty per_test short-circuits before either.
        del plot.get_axes
        page._plots = {"adequacy_dist": plot}
        page._plot_adequacy_distribution([])
        plot.clear.assert_called_once()
        plot.plot_traces.assert_not_called()

    def test_adequacy_matplotlib_branch_calls_get_axes(self, page):
        # The matplotlib branch uses ax.hist directly because the plot
        # widget has no histogram API.  Documented behaviour.
        plot = MagicMock()
        page._plots = {"adequacy_dist": plot}
        page._plot_adequacy_distribution([
            {"adequacy_ratio": 1.0},
            {"adequacy_ratio": 1.2},
        ])
        plot.get_axes.assert_called_once()
        plot.refresh.assert_called_once()

    def test_render_plots_dispatches_to_all_three(self, page, monkeypatch):
        calls: list = []
        monkeypatch.setattr(
            page, "_plot_rmse_vs_rate",
            lambda pt, v: calls.append("rmse"),
        )
        monkeypatch.setattr(
            page, "_plot_ccc_vs_rate",
            lambda pt, v: calls.append("ccc"),
        )
        monkeypatch.setattr(
            page, "_plot_adequacy_distribution",
            lambda pt, v: calls.append("adq"),
        )
        page._render_plots([{"test_id": "T1"}])
        assert calls == ["rmse", "ccc", "adq"]


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_true_unconditionally(self, page):
        # Informational page — navigation always allowed.
        assert page.validatePage() is True


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_summary_table_and_plots(self, page):
        _seed_summary_labels(page)
        _seed_assessment_table(page)
        page._assessment_table.insertRow(0)
        for lbl in page._summary_labels.values():
            lbl.setText("stale")
        page._plots = {"a": MagicMock(), "b": MagicMock()}

        page._clear_display()

        for lbl in page._summary_labels.values():
            assert lbl.text() == "—"
        assert page._assessment_table.rowCount() == 0
        page._plots["a"].clear.assert_called_once()
        page._plots["b"].clear.assert_called_once()

    def test_defensive_against_missing_widgets(self, page):
        page._summary_labels = {}
        page._assessment_table = None
        page._plots = {}
        page._clear_display()  # must not raise
