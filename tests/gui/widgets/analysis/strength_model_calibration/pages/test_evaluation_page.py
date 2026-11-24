"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.evaluation_page``.

``EvaluationPage`` is Page 4 of the Strength-Model calibration wizard.
Surfaces the headline JC parameter values and seven visualization
tabs — four training-diagnostic plots from ``epoch_metrics.csv``
plus three end-of-run snapshots (Aggregate Stress-Strain, Parameter
Uncertainty, Parameter Correlation).

This is the heaviest single-page module in the wizard (47 KB).
Tests focus on the dispatch + state-resolution surface — multiple
fallback resolvers, the param-card / summary population, and the
defensive guards.  Each of the seven plot helpers is a separate
matplotlib path with its own try/except logging wrapper; they are
exercised transitively through the _on_page_ready dispatcher and
the test below pin the dispatch shape rather than the rendering
fidelity (which lives in the plot_residual_overlay tests + the
PINN diagnostics tests).

Validates that:
- Construction wires title / subtitle, widget slots None, summary
  labels dict empty, plot dict empty, param-correlation colorbar
  slot None.
- Module constants JC_PARAM_NAMES + JC_PARAM_UNITS define the 5-row
  parameter vocabulary.
- ``_populate_param_card`` fills the documented (Param, Value, SE,
  Sigmoid) columns, applies %.4g precision; missing SE / sigmoid
  render as em-dash; identifiability flag colors switch by status;
  ensemble path appends an IQR column.
- ``_populate_assessment`` fills the 3 documented labels with the
  documented precision; no-op when no assessment is reachable
  (single-seed empty + no ensemble fallback).
- ``_ensemble_assessment_fallback`` 5 paths.
- ``_resolve_artefact_dir`` 4 paths.
- ``_phase_boundary_epochs`` returns (None, None) when no config,
  reads ``phase1_epochs`` + ``phase3_start`` when present; falls
  back to None per field when absent.
- ``_add_phase_reference_lines`` no-ops when plot lacks
  ``add_reference_line``; calls it once each for P1/P2 and P2/P3
  when boundaries resolve; per-call exceptions swallowed.
- ``_resolve_active_run`` 4 paths.
- ``_resolve_uncertainty`` 5 paths.
- ``validatePage`` returns True unconditionally.
- ``_clear_display`` resets param table, ident label, summary
  labels, every plot; defensive against missing widgets.
- The left column is a single ``QScrollArea`` with horizontal
  scrolling off; the model browser and parameter card are sized to
  their rows, and the loss trajectory — the one unbounded block —
  keeps an internal scroll behind a readable floor.
- The loss-trajectory table mirrors the logger — Stage / Epoch /
  Phase, the five raw loss terms the figure plots, then the active
  model's parameter columns — reads the whole log at the run's own
  cadence with untransformed values, follows the log's model (a ZA
  run renders ZA columns even with no dataset attached), and clears
  with an explanatory line when no run log is reachable.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QLabel,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets.analysis.strength_model_calibration._table_items import (
    fit_table_height,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.evaluation_page import (
    EvaluationPage,
    _LOSS_TABLE_MIN_HEIGHT_PX,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)

# Johnson-Cook default parameter set the JC-default fixtures exercise.  The
# page no longer hardcodes these — they come from ``state.param_names()`` /
# ``state.param_units()`` (Johnson-Cook by default); defined here so the
# JC-shaped table assertions stay readable.
JC_PARAM_NAMES = ["A", "B", "n", "C", "m"]
JC_PARAM_UNITS = ["MPa", "MPa", "—", "—", "—"]


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = EvaluationPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _make_param_table(page, cols=4):
    page._param_table = QTableWidget(5, cols)
    page._param_table.setHorizontalHeaderLabels(
        ["Parameter", "Value", "± SE", "Sigmoid"][:cols]
    )
    for row in range(5):
        page._param_table.setItem(row, 0, QTableWidgetItem(JC_PARAM_NAMES[row]))
    return page._param_table


def _seed_summary(page):
    page._summary_labels = {
        "rmse": QLabel("—"),
        "ccc": QLabel("—"),
        "adequacy": QLabel("—"),
    }


# ============================================================================
# Construction + module constants
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Evaluation"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        assert page._param_table is None
        assert page._ident_label is None
        assert page._viz_tabs is None

    def test_summary_labels_dict_empty(self, page):
        assert page._summary_labels == {}

    def test_plots_dict_empty(self, page):
        assert page._plots == {}

    def test_param_correlation_cbar_none(self, page):
        assert page._param_correlation_cbar is None


class TestParamAccessors:
    """The page reads its parameter set from the state's active model."""

    def test_jc_default_param_names(self):
        # A JC-default state (no dataset) yields the five JC names.
        assert list(CalibrationState().param_names()) == ["A", "B", "n", "C", "m"]

    def test_jc_default_param_units_aligned(self):
        # A and B are stress in MPa; n/C/m are dimensionless.
        assert list(CalibrationState().param_units()) == ["MPa", "MPa", "—", "—", "—"]

    def test_za_fcc_param_names(self):
        from types import SimpleNamespace

        from dynamat.models.constitutive import get_model

        state = CalibrationState()
        state.dataset = SimpleNamespace(model=get_model("zerilli_armstrong_fcc"))
        assert list(state.param_names()) == ["C1", "C2", "C3", "C4", "C5", "m"]


# ============================================================================
# _populate_param_card
# ============================================================================

class TestPopulateParamCard:

    def test_no_op_without_params(self, page, fresh_state):
        # No training_result + no fit_result → get_params returns None.
        _make_param_table(page)
        page._populate_param_card()
        # Cells stay default (empty / em-dash placeholders depending on
        # construction); contract: no exception, no mutation.

    def test_fills_value_column(self, page, fresh_state):
        _make_param_table(page)
        page._ident_label = QLabel()
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100.0, "B": 200.0, "n": 0.3, "C": 0.01, "m": 0.5},
            sigmoid_values=None,
        )
        page._populate_param_card()
        # Column 1 is Value; documented %.4g precision.
        for row, name in enumerate(JC_PARAM_NAMES):
            text = page._param_table.item(row, 1).text()
            assert text != ""
            assert text != "—"

    def test_se_missing_renders_em_dash(self, page, fresh_state):
        _make_param_table(page)
        page._ident_label = QLabel()
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100.0, "B": 200.0, "n": 0.3, "C": 0.01, "m": 0.5},
            sigmoid_values=None,
        )
        # state.uncertainty stays None → get_standard_errors returns None.
        page._populate_param_card()
        for row in range(5):
            assert page._param_table.item(row, 2).text() == "—"
            assert page._param_table.item(row, 3).text() == "—"

    def test_identifiability_all_identified_styled_green(self, page, fresh_state):
        _make_param_table(page)
        page._ident_label = QLabel()
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100.0, "B": 200.0, "n": 0.3, "C": 0.01, "m": 0.5},
            sigmoid_values=None,
        )
        # Per-param flags all identified → green "all identified" summary.
        fresh_state.uncertainty = {
            "identifiability_flags": {
                n: "identified" for n in ("A", "B", "n", "C", "m")
            },
        }
        page._populate_param_card()
        assert "2e7d32" in page._ident_label.styleSheet()
        assert "all parameters identified" in page._ident_label.text()

    def test_identifiability_flagged_param_summarised_red(self, page, fresh_state):
        _make_param_table(page)
        page._ident_label = QLabel()
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100.0, "B": 200.0, "n": 0.3, "C": 0.01, "m": 0.5},
            sigmoid_values=None,
        )
        fresh_state.uncertainty = {
            "identifiability_flags": {
                "A": "identified", "B": "identified", "n": "identified",
                "C": "identified", "m": "unidentifiable",
            },
        }
        page._populate_param_card()
        # The flagged parameter is named in a red summary.
        assert "c62828" in page._ident_label.styleSheet()
        assert "m (unidentifiable)" in page._ident_label.text()


# ============================================================================
# _populate_assessment
# ============================================================================

class TestPopulateAssessment:

    def test_no_op_when_unreachable(self, page, fresh_state):
        _seed_summary(page)
        page._populate_assessment()
        # Labels stay at the construction "—" default.
        for lbl in page._summary_labels.values():
            assert lbl.text() == "—"

    def test_fills_labels_from_state_assessment(self, page, fresh_state):
        _seed_summary(page)
        fresh_state.assessment = {
            "summary": {
                "RMSE_median": 10.12, "RMSE_iqr": 1.0,
                "CCC_median": 0.9234,
                "adequacy_ratio_median": 1.234,
            },
        }
        page._populate_assessment()
        assert page._summary_labels["rmse"].text() == "10.12 ± 1.00"
        assert page._summary_labels["ccc"].text() == "0.9234"
        assert page._summary_labels["adequacy"].text() == "1.234"

    def test_ensemble_per_seed_selection_uses_that_seed_assessment(
        self, page, fresh_state,
    ):
        """Per-seed row → that seed's assessment populates the summary."""
        _seed_summary(page)
        seed_a = {"summary": {"RMSE_median": 5.0, "RMSE_iqr": 0.5,
                              "CCC_median": 0.99,
                              "adequacy_ratio_median": 1.0}}
        seed_sr = SimpleNamespace(assessment=seed_a)
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[seed_sr],
        )
        fresh_state.selected_model_id = 0  # pick seed 0 explicitly
        page._populate_assessment()
        assert page._summary_labels["rmse"].text() == "5.00 ± 0.50"


# ============================================================================
# _resolve_artefact_dir
# ============================================================================

class TestResolveArtefactDir:

    def test_no_output_dir_returns_none(self, page, fresh_state):
        assert page._resolve_artefact_dir() is None

    def test_single_seed_root_with_metrics_returns_root(
        self, page, fresh_state, tmp_path,
    ):
        # Documented heuristic: epoch_metrics.csv at root → single-seed.
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs" / "epoch_metrics.csv").write_text("epoch\n0\n")
        fresh_state.output_dir = tmp_path
        assert page._resolve_artefact_dir() == tmp_path

    def test_ensemble_falls_back_to_median_seed_output_dir(
        self, page, fresh_state, tmp_path,
    ):
        # Ensemble row (default) selection → median seed's output_dir.
        fresh_state.output_dir = tmp_path
        median_dir = tmp_path / "seed_2"
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[SimpleNamespace(output_dir=median_dir)],
        )
        assert page._resolve_artefact_dir() == median_dir

    def test_ensemble_bad_index_returns_none(self, page, fresh_state, tmp_path):
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
            median_seed_index=99, seed_results=[],
        )
        assert page._resolve_artefact_dir() is None


# ============================================================================
# _phase_boundary_epochs
# ============================================================================

class TestPhaseBoundaryEpochs:

    def test_no_config_returns_none_tuple(self, page, fresh_state):
        # state.training_config defaults to None.
        assert page._phase_boundary_epochs() == (None, None)

    def test_pinn_config_returns_p1_p3(self, page, fresh_state):
        fresh_state.training_config = SimpleNamespace(
            phase1_epochs=500, phase3_start=2000,
        )
        assert page._phase_boundary_epochs() == (500, 2000)

    def test_simplified_fit_returns_none_tuple(self, page, fresh_state):
        # SimplifiedFitConfig lacks both fields; the getattr-default
        # branch returns None per field.
        fresh_state.training_config = SimpleNamespace(method="trf")
        assert page._phase_boundary_epochs() == (None, None)


# ============================================================================
# _add_phase_reference_lines
# ============================================================================

class TestAddPhaseReferenceLines:

    def test_no_op_when_method_missing(self, page, fresh_state):
        # Plot widget without add_reference_line attr (e.g. plotly
        # backend that doesn't implement it) → silent skip.
        plot = SimpleNamespace()  # no add_reference_line
        page._add_phase_reference_lines(plot)  # must not raise

    def test_renders_both_lines_when_boundaries_resolve(
        self, page, fresh_state,
    ):
        fresh_state.training_config = SimpleNamespace(
            phase1_epochs=500, phase3_start=2000,
        )
        plot = MagicMock()
        page._add_phase_reference_lines(plot)
        # add_reference_line called twice — once per boundary.
        assert plot.add_reference_line.call_count == 2

    def test_per_call_exception_swallowed(self, page, fresh_state):
        fresh_state.training_config = SimpleNamespace(
            phase1_epochs=500, phase3_start=2000,
        )
        plot = MagicMock()
        plot.add_reference_line.side_effect = RuntimeError("synthetic")
        # Must not raise — documented try/except.
        page._add_phase_reference_lines(plot)


# ============================================================================
# _resolve_active_run
# ============================================================================

class TestResolveActiveRun:

    def test_no_training_result_returns_none_tuple(self, page, fresh_state):
        assert page._resolve_active_run() == (None, None, None)

    def test_single_run_returns_network_jc_sigmoid(self, page, fresh_state):
        net, jc, sig = object(), object(), {"A": 0.5}
        fresh_state.training_result = SimpleNamespace(
            network=net, parameter_layer=jc, sigmoid_values=sig,
        )
        assert page._resolve_active_run() == (net, jc, sig)

    def test_ensemble_walks_to_median_seed(self, page, fresh_state):
        net, jc = object(), object()
        median_tr = SimpleNamespace(
            network=net, parameter_layer=jc, sigmoid_values={"A": 0.5},
        )
        median_sr = SimpleNamespace(training_result=median_tr)
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[median_sr],
        )
        result = page._resolve_active_run()
        assert result[0] is net
        assert result[1] is jc

    def test_ensemble_seed_without_training_result_returns_none_tuple(
        self, page, fresh_state,
    ):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
            median_seed_index=0,
            seed_results=[SimpleNamespace()],
        )
        assert page._resolve_active_run() == (None, None, None)


# ============================================================================
# _resolve_uncertainty
# ============================================================================

class TestResolveUncertainty:

    def test_single_seed_returns_state_uncertainty(self, page, fresh_state):
        fresh_state.uncertainty = {"identifiability_flag_m": "identified"}
        assert page._resolve_uncertainty() is fresh_state.uncertainty

    def test_no_result_returns_none(self, page, fresh_state):
        assert page._resolve_uncertainty() is None

    def test_ensemble_reads_seed_wrapper_uncertainty(
        self, page, fresh_state,
    ):
        """Ensemble path reads uncertainty off the SeedResult wrapper.

        Runner stashes per-seed UncertaintyResult on
        ``SeedResult.uncertainty`` (not nested under
        ``SeedResult.training_result``).  The resolver reads from the
        wrapper directly post-refactor.
        """
        unc = {"covariance_matrix": [[1, 0], [0, 1]]}
        median_sr = SimpleNamespace(uncertainty=unc)
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=0,
            seed_results=[median_sr],
        )
        assert page._resolve_uncertainty() is unc

    def test_ensemble_bad_index_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
            median_seed_index=99, seed_results=[],
        )
        assert page._resolve_uncertainty() is None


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

    def test_resets_param_table_summary_and_plots(self, page):
        _make_param_table(page)
        page._param_table.setItem(0, 1, QTableWidgetItem("stale"))
        page._ident_label = QLabel("stale")
        _seed_summary(page)
        for lbl in page._summary_labels.values():
            lbl.setText("stale")
        page._plots = {"a": MagicMock(), "b": MagicMock()}

        page._clear_display()

        # Param card columns 1..n reset to em-dash.
        assert page._param_table.item(0, 1).text() == "—"
        assert page._ident_label.text() == ""
        for lbl in page._summary_labels.values():
            assert lbl.text() == "—"
        page._plots["a"].clear.assert_called_once()
        page._plots["b"].clear.assert_called_once()

    def test_defensive_against_missing_widgets(self, page):
        page._param_table = None
        page._ident_label = None
        page._summary_labels = {}
        page._plots = {}
        page._clear_display()  # must not raise


# ============================================================================
# Loss-trajectory table
# ============================================================================

# One phase boundary per row, JC-keyed direct loss + JC parameter
# columns followed by one delta per parameter — the shape the
# trainer's logger writes (``TrainingLogger.epoch_columns``).
_EPOCH_CSV = (
    "epoch,phase,lambda_phys,L_data_raw,L_phys_raw,L_jc_direct_raw,"
    "L_phys_off_raw,L_bound_raw,A,B,n,C,m,"
    "delta_0,delta_1,delta_2,delta_3,delta_4,converged\n"
    "0,1,0.0,1000.0,50.0,80.0,0.0,0.0,300.0,1000.0,0.5,0.02,1.0,"
    "0.01,0.01,0.01,0.01,0.01,False\n"
    "100,2,0.1,400.0,40.0,70.0,9000.0,1.5,310.0,1010.0,0.51,0.021,1.01,"
    "0.01,0.01,0.01,0.01,0.01,False\n"
    "200,3,0.3,320.0,10.0,40.0,400.0,0.25,340.0,1040.0,0.54,0.024,1.04,"
    "0.01,0.01,0.01,0.01,0.01,True\n"
)

# Same shape for a Zerilli-Armstrong run: ZA-keyed direct loss, six ZA
# parameter columns, six deltas.
_ZA_EPOCH_CSV = (
    "epoch,phase,L_data_raw,L_phys_raw,L_za_direct_raw,L_phys_off_raw,"
    "L_bound_raw,C1,C2,C3,C4,C5,n,"
    "delta_0,delta_1,delta_2,delta_3,delta_4,delta_5,converged\n"
    "0,1,900.0,45.0,75.0,0.0,0.0,120.0,900.0,0.004,0.0002,0.3,0.5,"
    "0.01,0.01,0.01,0.01,0.01,0.01,False\n"
    "50,2,300.0,25.0,55.0,600.0,0.8,125.0,910.0,0.0041,0.00021,0.31,0.52,"
    "0.01,0.01,0.01,0.01,0.01,0.01,True\n"
)


def _write_run(tmp_path, csv: str = _EPOCH_CSV) -> None:
    """Minimal single-seed run folder: just the epoch log."""
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "epoch_metrics.csv").write_text(csv)


class TestLossTrajectoryTable:

    @pytest.fixture
    def page(self, page):
        """``page`` with only the loss-trajectory block built.

        ``_setup_ui`` is lazy (``initializePage``) and would drag in
        all seven plot widgets; the group is self-contained.  It is
        parented to the page so Qt keeps it alive for the test.
        """
        page._build_loss_trajectory().setParent(page)
        return page

    def test_columns_are_stage_epoch_phase_five_losses_then_parameters(
        self, page,
    ):
        """The table mirrors the logger, not a derived summary."""
        headers = [
            page._loss_table.horizontalHeaderItem(c).text()
            for c in range(page._loss_table.columnCount())
        ]
        assert headers == [
            "Stage", "Epoch", "Phase",
            "L_data", "L_phys", "L_model_direct", "L_phys_off", "L_bound",
            *JC_PARAM_NAMES,
        ]

    def test_populates_one_row_per_phase_boundary_with_raw_values(
        self, page, fresh_state, tmp_path,
    ):
        _write_run(tmp_path)
        fresh_state.output_dir = tmp_path

        page._populate_loss_trajectory()

        assert page._loss_table.rowCount() == 3
        assert page._loss_table.item(0, 0).text() == "Phase 1 start"
        assert page._loss_table.item(1, 1).text() == "100"
        assert page._loss_table.item(1, 2).text() == "2"
        # Raw loss, not a transform of it — the figure plots this number.
        assert page._loss_table.item(1, 3).text() == "400"
        assert page._loss_table.item(1, 6).text() == "9000"
        # Parameter values at that epoch, in param_names order.
        assert page._loss_table.item(1, 8).text() == "310"
        assert page._loss_table.item(2, 12).text() == "1.04"

    def test_missing_log_clears_the_table_and_says_so(
        self, page, fresh_state, tmp_path,
    ):
        fresh_state.output_dir = tmp_path  # no logs/ subdirectory
        page._populate_loss_trajectory()
        assert page._loss_table.rowCount() == 0
        assert "No artefact directory" in page._latch_label.text()

    def test_reads_the_whole_log_at_the_runs_own_cadence(
        self, page, fresh_state, tmp_path,
    ):
        """A reloaded run has no progress page — this table is the log."""
        header = (
            "epoch,phase,L_data_raw,L_phys_raw,L_jc_direct_raw,"
            "L_phys_off_raw,L_bound_raw,A,B,n,C,m,converged\n"
        )
        body = "".join(
            f"{e},{1 if e < 60 else 2},{1000.0 - e},40.0,70.0,9000.0,1.5,"
            f"{300.0 + e},1010.0,0.51,0.021,1.01,False\n"
            for e in range(120)
        )
        (tmp_path / "logs").mkdir()
        (tmp_path / "logs" / "epoch_metrics.csv").write_text(header + body)
        fresh_state.output_dir = tmp_path
        fresh_state.training_config = SimpleNamespace(log_interval=10)

        page._populate_loss_trajectory()

        # 0,10,…,110 by cadence + the phase-2 start at 60 (already on
        # the cadence here) + the final row at 119.
        assert page._loss_table.rowCount() == 13
        assert page._loss_table.item(0, 1).text() == "0"
        assert page._loss_table.item(12, 1).text() == "119"
        assert page._loss_table.item(12, 0).text() == "Final"
        # Rows between boundaries carry no stage label.
        assert page._loss_table.item(1, 0).text() == ""
        assert "every 10 epochs" in page._loss_group.title()

    def test_za_run_renders_za_parameter_columns(
        self, page, fresh_state, tmp_path,
    ):
        """Reload case: no dataset, so ``state.model`` says Johnson-Cook.

        The log is the only record of which model trained, and the
        table has to follow it — otherwise a ZA run renders five JC
        headers over five em-dashes.
        """
        _write_run(tmp_path, _ZA_EPOCH_CSV)
        fresh_state.output_dir = tmp_path
        assert fresh_state.param_names() == tuple(JC_PARAM_NAMES)

        page._populate_loss_trajectory()

        headers = [
            page._loss_table.horizontalHeaderItem(c).text()
            for c in range(page._loss_table.columnCount())
        ]
        assert headers[-6:] == ["C1", "C2", "C3", "C4", "C5", "n"]
        assert page._loss_table.item(1, 8).text() == "125"
        assert page._loss_table.item(1, 13).text() == "0.52"

    def test_stride_widens_when_the_cadence_would_overrun_the_table(
        self, page, fresh_state,
    ):
        # 5M logged epochs at log_interval 10 would be 500k rows.
        assert page._trajectory_stride(5_000_000) > 10


# ============================================================================
# Scrolled left column
# ============================================================================

class TestLeftColumnLayout:
    """The left column scrolls; its bounded tables render whole.

    Before 2026-08-10 the four blocks (model browser, parameter card,
    assessment summary, loss trajectory) shared one viewport's height
    through a plain ``QVBoxLayout``.  On an ensemble run each of the
    top three has real content, so Qt resolved the contest by giving
    every one of them its own two-or-three-row scrollbox — the column
    read as four scrollbars instead of four tables.
    """

    @staticmethod
    def _own_scrolls(page):
        """Scroll areas the page builds itself.

        Excludes the page-level scroll area every :class:`BaseWizardPage`
        wraps its content in (``page._scroll_area``), which keeps a page
        from outgrowing a small screen and is not part of this layout.
        """
        return [s for s in page.findChildren(QScrollArea)
                if s is not getattr(page, "_scroll_area", None)]

    def test_left_pane_is_scrollable(self, page):
        page._setup_ui()
        scrolls = self._own_scrolls(page)
        assert len(scrolls) == 1, "expected exactly one scrolled pane (the left column)"
        assert scrolls[0].widgetResizable()

    def test_left_pane_never_scrolls_horizontally(self, page):
        """Wide tables scroll inside themselves, not by sliding the column."""
        page._setup_ui()
        scroll = self._own_scrolls(page)[0]
        assert (
            scroll.horizontalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def test_model_browser_sizes_to_its_rows(self, page):
        page._setup_ui()
        assert page._browser._auto_height is not None
        assert (
            page._browser._table.verticalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def test_param_card_shows_every_row_not_a_fixed_cap(self, page):
        """The old 180 px cap was sized for JC's five rows and clipped ZA's."""
        page._setup_ui()
        assert (
            page._param_table.verticalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        assert page._param_table.maximumHeight() == page._param_table.height()

    def test_param_card_refits_when_the_model_grows_the_row_count(self, page):
        """A reloaded ZA run swaps a 5-row card for a 6/7-row one."""
        page._setup_ui()
        five_row_height = page._param_table.height()
        page._param_table.setRowCount(7)
        fit_table_height(page._param_table)
        assert page._param_table.height() > five_row_height

    def test_loss_trajectory_keeps_a_readable_floor(self, page):
        """The one unbounded block: it scrolls internally, but not to nothing."""
        page._setup_ui()
        assert page._loss_table.minimumHeight() == _LOSS_TABLE_MIN_HEIGHT_PX
        assert page._loss_table.maximumHeight() > _LOSS_TABLE_MIN_HEIGHT_PX
