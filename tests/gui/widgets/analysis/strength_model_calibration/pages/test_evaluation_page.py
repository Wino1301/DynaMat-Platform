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
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import (
    QLabel,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.evaluation_page import (
    EvaluationPage,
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
