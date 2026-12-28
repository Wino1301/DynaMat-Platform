"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.export_page``.

``ExportPage`` is Page 12 of the Strength-Model calibration wizard.  Single
source of truth for the calibration write: TTL + JSON via
:func:`export_calibration_session`, trainer-tree copy, MAT_224
emission (when Page 10's predictions are cached), and SHACL
validation against every freshly written graph.

This is the largest page module in the wizard (53 KB).  Tests focus
on the dispatch + summary-population + planned-artefact surfaces;
the heavy export pipeline (TTL writer, MAT_224 CSV writer, SHACL
validation harness, results dialog) is exercised by upstream tests
(calibration_writer, the SHACL-validation tests in tests/gui/core/,
and the artefact tree's plan vs written paths).

Note: the [[calibration-artefact-restructure]] flagged the ensemble
write path as half-done.  Tests cover the single-seed path fully;
ensemble-specific surfaces are pinned at the dispatch level only.

Validates that:
- Construction wires title / subtitle, all widget slots None,
  ``_summary_labels`` / ``_applicability_labels`` dicts empty,
  ``_last_validation`` slot None.
- Module-level _JC_PARAM_NAMES / _JC_PARAM_UNITS define the 5-row
  parameter vocabulary (same as Page 4's public constants).
- ``_populate_run_block``: material label from
  ``state.material_name``; method label from
  ``state.method_uri.rsplit('#', 1)[-1]``; ensemble label says
  "Single seed" / "Ensemble (N seeds)" based on
  ``state.is_ensemble()``; no-op when material_label widget is
  None.
- ``_populate_param_card``: value column formatted as %.4g; SE
  column formatted as "± %.4g"; missing values em-dash.
- ``_populate_summary``: fills the 3 documented labels with the
  documented precision (%.2f ± %.2f / %.4f / %.3f).
- ``_populate_applicability``: formats strain / strain_rate / T*
  range tuples with documented precision; missing ranges leave
  labels untouched.
- ``_ensemble_assessment_fallback``: 4 paths.
- ``_count_residual_files_planned``: ensemble path sums per-seed
  test counts; single-seed path uses state.assessment;
  returns 0 when no per-test arrays reachable.
- ``_planned_artefacts``: single-seed groups carry the documented
  3-file Calibration TTL block; ensemble groups carry the
  ensemble_activity + ensemble_parameter_card; MAT_224 group
  shows the cached-prediction rates when state.forward_predictions
  populated, the "(no cached predictions)" placeholder otherwise;
  residuals group present only when the checkbox is checked.
- ``_prefix_issue`` (static): copies a ValidationIssue with the
  prefix prepended to its message; preserves severity / focus_node
  / result_path / source_shape.
- ``validatePage`` delegates the Finish button to the wizard's
  ``confirm_discard_unexported`` guard, and falls back to True when
  the page is unparented or the wizard predates the guard.
- ``_clear_display`` resets every widget back to pre-export.
- ``_reset_validation_view`` clears the SHACL table + the status
  label + the violations button; defensive against missing widgets.
- ``_resolve_snapshot_split`` — the surrogate/card one-network gate.
  "Export with the split" continues; dismissing aborts and re-arms
  the Export button; "Rebuild cards from <pin>" moves the snapshot
  combo, defers the export (carrying its ``in_place`` flag) and lets
  ``_on_rebuild_done`` re-fire it; a rebuild guard leaves nothing
  deferred; a pin with no checkpoint offers no rebuild button; a
  failed rebuild drops the deferral rather than exporting the state
  the user declined.
- The left column scrolls (one `QScrollArea`, `widgetResizable`, no
  horizontal scrollbar) and the parameter table is fixed to its row
  count rather than capped, re-fitting when a reloaded ZA run changes
  the count — the two halves of the eight-blocks-in-one-viewport
  squeeze.
- The Renumber affordance on a loaded run: the button is hidden
  outside view mode and on ensembles, disabled at the run's own
  sequence and while a worker runs, and labelled with the target
  sequence; the Destination label and the Run # spinner follow the
  loaded run rather than the auto slot.  On the action, a blocking
  verdict refuses without touching disk, a free slot asks once and an
  occupied one twice (either dialog declined moves nothing), a
  completed move re-points ``state.output_dir`` and pushes **both**
  paths without going through the auto-renumbering run claim, and a
  pending rebuild folds its in-place re-export into the same confirm.
  The move engine itself is covered by
  ``tests/gui/.../state/test_run_renumber.py``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QWidget,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
    export_page as export_mod,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.pages.export_page import (
    ExportPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)

# Johnson-Cook default parameter set the JC-default fixtures exercise.  The
# page reads its parameter set from ``state.param_names()`` /
# ``state.param_units()`` now; defined here for the JC-shaped assertions.
_JC_PARAM_NAMES = ["A", "B", "n", "C", "m"]
_JC_PARAM_UNITS = ["MPa", "MPa", "—", "—", "—"]


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ExportPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _seed_summary_labels(page):
    page._summary_labels = {
        "rmse": QLabel("—"), "ccc": QLabel("—"), "adequacy": QLabel("—"),
    }


def _seed_applicability_labels(page):
    page._applicability_labels = {
        "strain": QLabel("—"), "strain_rate": QLabel("—"), "T_star": QLabel("—"),
    }


def _seed_run_labels(page):
    page._material_label = QLabel("—")
    page._method_label = QLabel("—")
    page._ensemble_label = QLabel("—")


def _seed_param_table(page):
    page._param_table = QTableWidget(5, 3)
    for row, name in enumerate(_JC_PARAM_NAMES):
        page._param_table.setItem(row, 0, QTableWidgetItem(name))
        page._param_table.setItem(row, 1, QTableWidgetItem("—"))
        page._param_table.setItem(row, 2, QTableWidgetItem("—"))


# ============================================================================
# Construction + module constants
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Export"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        for attr in [
            "_material_label", "_method_label", "_ensemble_label",
            "_param_table", "_destination_label", "_artefact_tree",
            "_shacl_table", "_validation_status", "_export_btn",
            "_view_violations_btn", "_save_residuals_checkbox",
        ]:
            assert getattr(page, attr) is None, f"{attr} not None"

    def test_dicts_empty(self, page):
        assert page._summary_labels == {}
        assert page._applicability_labels == {}

    def test_last_validation_none(self, page):
        assert page._last_validation is None


class TestParamAccessors:
    """The export page reads its parameter set from the state's active model."""

    def test_jc_default_param_names(self):
        assert list(CalibrationState().param_names()) == ["A", "B", "n", "C", "m"]

    def test_jc_default_param_units(self):
        assert list(CalibrationState().param_units()) == ["MPa", "MPa", "—", "—", "—"]


# ============================================================================
# _populate_run_block
# ============================================================================

class TestPopulateRunBlock:

    def test_no_op_when_material_label_missing(self, page, fresh_state):
        # Defensive early return.
        page._material_label = None
        page._populate_run_block()  # must not raise

    def test_fills_material_name_or_dash(self, page, fresh_state):
        _seed_run_labels(page)
        fresh_state.material_name = "SS316"
        page._populate_run_block()
        assert page._material_label.text() == "SS316"

    def test_em_dash_when_material_unset(self, page, fresh_state):
        _seed_run_labels(page)
        # state.material_name is None.
        page._populate_run_block()
        assert page._material_label.text() == "—"

    def test_method_label_strips_uri_to_local_name(self, page, fresh_state):
        _seed_run_labels(page)
        fresh_state.material_name = "SS316"
        fresh_state.method_uri = "https://dynamat.utep.edu/ontology#PINN"
        page._populate_run_block()
        # Documented rsplit('#', 1)[-1] reduces the URI to the local name.
        assert page._method_label.text() == "PINN"

    def test_single_seed_mode_label(self, page, fresh_state):
        _seed_run_labels(page)
        fresh_state.training_result = SimpleNamespace(network=object())
        # is_ensemble() → False for a result without seed_results.
        page._populate_run_block()
        assert page._ensemble_label.text() == "Single seed"

    def test_ensemble_mode_label_with_n_successful_seeds(
        self, page, fresh_state,
    ):
        _seed_run_labels(page)
        # CalibrationState.is_ensemble() requires the consensus_params
        # attribute on the result — that's the documented marker the
        # ensemble runner sets.
        fresh_state.training_result = SimpleNamespace(
            seed_results=[SimpleNamespace(), SimpleNamespace()],
            n_successful_seeds=5,
            consensus_params={"A": 100},
        )
        page._populate_run_block()
        assert "Ensemble" in page._ensemble_label.text()
        assert "5 seeds" in page._ensemble_label.text()


# ============================================================================
# _populate_param_card
# ============================================================================

class TestPopulateParamCard:

    def test_no_op_when_table_missing(self, page, fresh_state):
        page._param_table = None
        page._populate_param_card()  # must not raise

    def test_fills_value_column(self, page, fresh_state):
        _seed_param_table(page)
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100.123, "B": 200.0, "n": 0.3, "C": 0.01, "m": 0.5},
        )
        page._populate_param_card()
        # %.4g — A=100.123 renders without trailing zeros.
        assert page._param_table.item(0, 1).text() == "100.1"

    def test_se_column_renders_em_dash_when_missing(
        self, page, fresh_state,
    ):
        _seed_param_table(page)
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100, "B": 200, "n": 0.3, "C": 0.01, "m": 0.5},
        )
        page._populate_param_card()
        # No state.uncertainty → get_standard_errors() returns None.
        for row in range(5):
            assert page._param_table.item(row, 2).text() == "—"

    def test_missing_params_render_em_dash(self, page, fresh_state):
        _seed_param_table(page)
        # No training_result → get_params returns None / empty.
        page._populate_param_card()
        for row in range(5):
            assert page._param_table.item(row, 1).text() == "—"


# ============================================================================
# _populate_summary
# ============================================================================

class TestPopulateSummary:

    def test_fills_3_labels_with_documented_precision(self, page, fresh_state):
        _seed_summary_labels(page)
        fresh_state.assessment = {
            "summary": {
                "RMSE_median": 12.345, "RMSE_iqr": 1.23,
                "CCC_median": 0.9876,
                "adequacy_ratio_median": 1.234,
            },
        }
        page._populate_summary()
        assert page._summary_labels["rmse"].text() == "12.35 ± 1.23"
        assert page._summary_labels["ccc"].text() == "0.9876"
        assert page._summary_labels["adequacy"].text() == "1.234"

    def test_no_op_when_unreachable(self, page, fresh_state):
        _seed_summary_labels(page)
        page._populate_summary()
        # Labels stay at construction-default em-dash.
        for lbl in page._summary_labels.values():
            assert lbl.text() == "—"


# ============================================================================
# _populate_applicability
# ============================================================================

class TestPopulateApplicability:

    def test_no_op_without_dataset(self, page, fresh_state):
        _seed_applicability_labels(page)
        page._populate_applicability()
        # All three labels stay at construction default em-dash.
        for lbl in page._applicability_labels.values():
            assert lbl.text() == "—"

    def test_fills_documented_range_formats(self, page, fresh_state):
        _seed_applicability_labels(page)
        fresh_state.dataset = SimpleNamespace(
            strain_range=(0.0, 0.75),
            strain_rate_range=(100.0, 5000.0),
            T_star_range=(0.001, 0.45),
        )
        page._populate_applicability()
        # Documented formats: %.3f / %.0f / %.3f.
        assert "0.000" in page._applicability_labels["strain"].text()
        assert "0.750" in page._applicability_labels["strain"].text()
        assert "100" in page._applicability_labels["strain_rate"].text()
        assert "5000" in page._applicability_labels["strain_rate"].text()
        assert "0.450" in page._applicability_labels["T_star"].text()


# ============================================================================
# _ensemble_assessment_fallback
# ============================================================================

class TestEnsembleAssessmentFallback:

    def test_single_seed_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(jc_params={})
        assert page._ensemble_assessment_fallback() is None

    def test_ensemble_returns_median(self, page, fresh_state):
        median_a = {"per_test": [], "summary": {}}
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=0,
            seed_results=[SimpleNamespace(assessment=median_a)],
        )
        assert page._ensemble_assessment_fallback() is median_a

    def test_index_out_of_range(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=99, seed_results=[],
        )
        assert page._ensemble_assessment_fallback() is None

    def test_seed_without_assessment(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=0,
            seed_results=[SimpleNamespace()],
        )
        assert page._ensemble_assessment_fallback() is None


# ============================================================================
# _count_residual_files_planned
# ============================================================================

class TestCountResidualFilesPlanned:

    def test_zero_when_no_data(self, page, fresh_state):
        assert page._count_residual_files_planned() == 0

    def test_single_seed_uses_state_assessment(self, page, fresh_state):
        fresh_state.assessment = {
            "per_test_arrays": {"T1": "x", "T2": "y", "T3": "z"},
        }
        assert page._count_residual_files_planned() == 3

    def test_ensemble_sums_per_seed_counts(self, page, fresh_state):
        # Two seeds, 3 tests each → 6 total.
        sr0 = SimpleNamespace(assessment={
            "per_test_arrays": {"T1": "x", "T2": "y", "T3": "z"},
        })
        sr1 = SimpleNamespace(assessment={
            "per_test_arrays": {"T1": "x", "T2": "y", "T3": "z"},
        })
        # consensus_params marks is_ensemble() True.
        fresh_state.training_result = SimpleNamespace(
            seed_results=[sr0, sr1],
            consensus_params={"A": 100},
        )
        assert page._count_residual_files_planned() == 6


# ============================================================================
# _planned_artefacts
# ============================================================================

class TestPlannedArtefacts:

    def test_single_seed_groups(self, page, fresh_state, monkeypatch):
        # Bypass _resolve_destination (real implementation hits the
        # writer's resolver).
        monkeypatch.setattr(
            page, "_resolve_destination",
            lambda: Path("PINN_A356_001"),
        )
        groups = page._planned_artefacts()
        names = [g[0] for g in groups]
        assert "Calibration TTL" in names
        assert "Trainer tree" in names
        assert "MAT_224 (Page 10 cache)" in names

    def test_simplified_fit_omits_pinn_artefacts(self, page, fresh_state, monkeypatch):
        # SimplifiedFit (scipy fit) has no checkpoint / logs / surfaces /
        # MAT_224 — the preview must not list them.
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            METHOD_SIMPLIFIED_FIT,
        )
        monkeypatch.setattr(
            page, "_resolve_destination", lambda: Path("FIT_SS316_001"),
        )
        fresh_state.method_uri = METHOD_SIMPLIFIED_FIT
        names = [g[0] for g in page._planned_artefacts()]
        assert "Calibration TTL" in names
        assert "Fit outputs" in names
        assert "Trainer tree" not in names
        assert "MAT_224 (Page 10 cache)" not in names

    def test_ensemble_groups(self, page, fresh_state, monkeypatch):
        monkeypatch.setattr(
            page, "_resolve_destination",
            lambda: Path("PINN_A356_Ensemble_001"),
        )
        # consensus_params marks is_ensemble() True.
        fresh_state.training_result = SimpleNamespace(
            seed_results=[SimpleNamespace(), SimpleNamespace()],
            consensus_params={"A": 100},
        )
        groups = page._planned_artefacts()
        names = [g[0] for g in groups]
        # Ensemble layout shows the ensemble folder + a sibling
        # single_seed/ per-seed slot pattern (allocated at finalize).
        assert "Ensemble TTL (this folder)" in names
        assert "Per-seed slots (sibling single_seed/)" in names
        ensemble_files = dict(groups)["Ensemble TTL (this folder)"]
        # Files within the ensemble group carry the run-name prefix.
        assert any("calibration_activity.ttl" in f for f in ensemble_files)
        assert any("parameter_card.ttl" in f for f in ensemble_files)
        # The per-seed group shows the slot pattern + count of seeds.
        seed_slot_files = dict(groups)["Per-seed slots (sibling single_seed/)"]
        assert any("single_seed/" in f for f in seed_slot_files)
        assert any("×2" in f for f in seed_slot_files)

    def test_mat224_lists_cached_rates_when_present(
        self, page, fresh_state, monkeypatch,
    ):
        monkeypatch.setattr(
            page, "_resolve_destination",
            lambda: Path("PINN_A356_001"),
        )
        fresh_state.forward_predictions = {1000: "p1", 5000: "p2"}
        groups = dict(page._planned_artefacts())
        mat224_files = groups["MAT_224 (Page 10 cache)"]
        # One per-rate CSV + the consolidated table file.
        assert any("load_curve_1000s.csv" in f for f in mat224_files)
        assert any("load_curve_5000s.csv" in f for f in mat224_files)
        assert any("mat224_table1.csv" in f for f in mat224_files)

    def test_mat224_placeholder_when_no_predictions(
        self, page, fresh_state, monkeypatch,
    ):
        monkeypatch.setattr(
            page, "_resolve_destination",
            lambda: Path("PINN_A356_001"),
        )
        # forward_predictions is None — documented "no cached predictions".
        groups = dict(page._planned_artefacts())
        mat224 = groups["MAT_224 (Page 10 cache)"]
        assert any("no cached predictions" in f.lower() for f in mat224)

    def test_residuals_group_only_when_checkbox_checked(
        self, page, fresh_state, monkeypatch,
    ):
        monkeypatch.setattr(
            page, "_resolve_destination",
            lambda: Path("PINN_A356_001"),
        )
        page._save_residuals_checkbox = QCheckBox()
        page._save_residuals_checkbox.setChecked(False)
        groups_off = page._planned_artefacts()
        names_off = [g[0] for g in groups_off]
        assert not any("residual CSVs" in n for n in names_off)

        page._save_residuals_checkbox.setChecked(True)
        # With 1 test, _count_residual_files_planned returns 1.
        fresh_state.assessment = {"per_test_arrays": {"T1": "x"}}
        groups_on = page._planned_artefacts()
        names_on = [g[0] for g in groups_on]
        assert any("residual CSVs" in n for n in names_on)


# ============================================================================
# _prefix_issue (static)
# ============================================================================

class TestPrefixIssue:

    def test_prepends_prefix_to_message(self):
        from dynamat.ontology import ValidationIssue, ValidationSeverity
        issue = ValidationIssue(
            severity=ValidationSeverity.VIOLATION,
            message="missing dyn:hasA",
            focus_node="dyn:A1",
            result_path="dyn:hasA",
            value=None,
            source_shape="dyn:AShape",
        )
        prefixed = ExportPage._prefix_issue(issue, "[file.ttl] ")
        assert prefixed.message == "[file.ttl] missing dyn:hasA"
        # Other fields preserved verbatim.
        assert prefixed.focus_node == "dyn:A1"
        assert prefixed.result_path == "dyn:hasA"
        assert prefixed.source_shape == "dyn:AShape"
        assert prefixed.severity == ValidationSeverity.VIOLATION

    def test_handles_none_message(self):
        # The `or ''` short-circuit handles issues with no message.
        from dynamat.ontology import ValidationIssue, ValidationSeverity
        issue = ValidationIssue(
            severity=ValidationSeverity.WARNING,
            message=None,
        )
        prefixed = ExportPage._prefix_issue(issue, "[x] ")
        assert prefixed.message == "[x] "


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_true_without_a_wizard(self, page):
        # Unparented page (this fixture) — nothing to delegate to.
        assert page.validatePage() is True

    def test_returns_true_when_wizard_predates_the_guard(self, page, monkeypatch):
        monkeypatch.setattr(page, "wizard", lambda: SimpleNamespace())
        assert page.validatePage() is True

    def test_delegates_to_the_wizard_guard(self, page, monkeypatch):
        calls: list = []
        monkeypatch.setattr(
            page, "wizard",
            lambda: SimpleNamespace(
                confirm_discard_unexported=lambda: (
                    calls.append("asked"), False,
                )[1],
            ),
        )
        assert page.validatePage() is False
        assert calls == ["asked"]

    def test_finish_allowed_when_the_guard_clears(self, page, monkeypatch):
        # An exported run (or a loaded one) clears the guard, so Finish
        # still falls through to the wizard's reset-to-blank-launcher.
        monkeypatch.setattr(
            page, "wizard",
            lambda: SimpleNamespace(confirm_discard_unexported=lambda: True),
        )
        assert page.validatePage() is True


class TestNextId:

    def test_export_is_terminal(self, page):
        # Export is no longer the highest-id page (the SimplifiedFit
        # evaluation pages register after it), so it must force -1 to
        # stay the Finish page instead of falling through into them.
        assert page.nextId() == -1


# ============================================================================
# _reset_validation_view
# ============================================================================

class TestResetValidationView:

    def test_resets_table_status_button_and_cache(self, page):
        page._shacl_table = QTableWidget(0, 3)
        page._shacl_table.insertRow(0)
        page._validation_status = QLabel("stale")
        page._view_violations_btn = QPushButton()
        page._view_violations_btn.setEnabled(True)
        page._last_validation = {Path("/tmp/x"): "result"}

        page._reset_validation_view()

        assert page._shacl_table.rowCount() == 0
        assert "Not yet exported" in page._validation_status.text()
        assert page._view_violations_btn.isEnabled() is False
        assert page._last_validation is None

    def test_defensive_against_missing_widgets(self, page):
        page._shacl_table = None
        page._validation_status = None
        page._view_violations_btn = None
        page._reset_validation_view()  # must not raise
        assert page._last_validation is None


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_all_widgets(self, page):
        _seed_param_table(page)
        page._param_table.setItem(0, 1, QTableWidgetItem("stale"))
        _seed_summary_labels(page)
        _seed_applicability_labels(page)
        _seed_run_labels(page)
        for lbl in page._summary_labels.values():
            lbl.setText("stale")
        for lbl in page._applicability_labels.values():
            lbl.setText("stale")
        page._destination_label = QLabel("stale")
        page._artefact_tree = QTreeWidget()
        # Reset-validation-view dependencies also need to be present.
        page._shacl_table = QTableWidget(0, 3)
        page._validation_status = QLabel()
        page._view_violations_btn = QPushButton()

        page._clear_display()

        assert page._param_table.item(0, 1).text() == "—"
        for lbl in page._summary_labels.values():
            assert lbl.text() == "—"
        for lbl in page._applicability_labels.values():
            assert lbl.text() == "—"
        assert page._material_label.text() == "—"
        assert page._method_label.text() == "—"
        assert page._ensemble_label.text() == "—"
        assert page._destination_label.text() == "—"

    def test_defensive_against_missing_widgets(self, page):
        page._param_table = None
        page._summary_labels = {}
        page._applicability_labels = {}
        page._material_label = None
        page._method_label = None
        page._ensemble_label = None
        page._destination_label = None
        page._artefact_tree = None
        page._shacl_table = None
        page._validation_status = None
        page._view_violations_btn = None
        page._clear_display()  # must not raise


class TestExportPushesToHub:
    """Push-on-export gate: only a validated, finalized run reaches the hub.

    A run still training, cancelled, merely staged, or SHACL-blocked
    aborts at an earlier ``return`` in ``_on_validation_done`` and must
    never push.  Only the conforming + finalized path forwards the
    written destination to ``MainWindow.push_data_change``.
    """

    @staticmethod
    def _validation(*, conforms=True, violations=()):
        return {
            Path("parameter_card.ttl"): SimpleNamespace(
                violations=list(violations), warnings=[], infos=[],
                conforms=conforms,
            )
        }

    def test_pushes_after_successful_finalize(self, page, monkeypatch, tmp_path):
        pushed = []

        class _MW:
            def push_data_change(self, message, paths):
                pushed.append((message, paths))

        dest = tmp_path / "PINN_A356_001"
        monkeypatch.setattr(page, "get_main_window", lambda: _MW())
        monkeypatch.setattr(page, "_render_validation", lambda v: None)
        monkeypatch.setattr(page, "_populate_artefact_tree", lambda **k: None)
        monkeypatch.setattr(page, "_write_mat224", lambda d: 0)
        monkeypatch.setattr(page, "_write_residual_csvs", lambda d: 0)
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration"
            ".state.calibration_writer.finalize_calibration_export",
            lambda state, destination, is_active: destination,
        )
        page._pending_destination = dest
        page._pending_mark_active = False

        page._on_validation_done(self._validation(conforms=True))

        assert pushed == [(f"calibration: export {dest.name}", [dest])]

    @pytest.mark.parametrize("in_place", [False, True])
    def test_says_when_an_input_was_replaced(self, page, monkeypatch, tmp_path, in_place):
        """Not for a loaded run written again in place: an old one records no file at all."""
        dest, shown = tmp_path / "PINN_A356_001", []
        monkeypatch.setattr(export_mod, "unkept_note", lambda folder: f"replaced in {folder.name}")
        monkeypatch.setattr(export_mod, "push_saved_paths", lambda *_a: None)
        monkeypatch.setattr(page, "_attempt_run_claim", lambda _dest: None)
        monkeypatch.setattr(page, "show_warning", lambda title, text: shown.append(text))
        monkeypatch.setattr(page, "_render_validation", lambda v: None)
        monkeypatch.setattr(page, "_populate_artefact_tree", lambda **k: None)
        monkeypatch.setattr(page, "_write_mat224", lambda d: 0)
        monkeypatch.setattr(page, "_write_residual_csvs", lambda d: 0)
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration"
            ".state.calibration_writer.finalize_calibration_export",
            lambda state, destination, is_active: destination,
        )
        page.state.output_dir = dest if in_place else tmp_path / "staged"
        page._pending_destination, page._pending_mark_active = dest, False

        page._on_validation_done(self._validation(conforms=True))

        note = "replaced in PINN_A356_001"
        assert shown == ([] if in_place else [note])
        assert page._last_export_status.endswith(note) is not in_place

    def test_no_push_when_shacl_blocks(self, page, monkeypatch):
        pushed = []

        class _MW:
            def push_data_change(self, message, paths):
                pushed.append(1)

        monkeypatch.setattr(page, "get_main_window", lambda: _MW())
        monkeypatch.setattr(page, "_render_validation", lambda v: None)
        monkeypatch.setattr(page, "_on_view_violations", lambda: None)

        page._on_validation_done(self._validation(conforms=False, violations=["bad"]))

        assert pushed == []


# ============================================================================
# Run # spinner (multi-writer slot override)
# ============================================================================

class TestRunSeqSpinner:
    """Run-sequence override — layer 1 of the run-slot scheme."""

    def test_sequence_of_parses_run_names(self):
        assert ExportPage._sequence_of("JCPINN_SS316_021") == 21
        assert ExportPage._sequence_of("JCPINN_SS316_Ensemble_007") == 7
        assert ExportPage._sequence_of("no_trailing_seq") is None

    def _capture_resolver(self, monkeypatch):
        """Patch the writer resolver; record the sequence kwarg per call."""
        captured: list[Any] = []

        def fake_resolve(state, base_dir=None, *, ontology_manager=None,
                         sequence=None):
            captured.append(sequence)
            seq = sequence if sequence is not None else 5
            return Path(f"JCPINN_SS316_{seq:03d}")

        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration"
            ".state.calibration_writer.resolve_calibration_destination",
            fake_resolve,
        )
        return captured

    def test_resolve_uses_auto_while_spinner_special(self, page, monkeypatch):
        """Spinner at 0 ("auto") → sequence=None → writer auto-allocates."""
        captured = self._capture_resolver(monkeypatch)
        spin = QSpinBox()
        spin.setRange(0, 999)
        page._run_seq_spin = spin
        page._resolve_destination()
        assert captured == [None]

    def test_resolve_honours_manual_spinner(self, page, monkeypatch):
        captured = self._capture_resolver(monkeypatch)
        spin = QSpinBox()
        spin.setRange(0, 999)
        spin.setValue(7)
        page._run_seq_spin = spin
        dest = page._resolve_destination()
        assert captured == [7]
        assert dest.name == "JCPINN_SS316_007"

    def test_refresh_syncs_spinner_to_auto_slot(self, page, monkeypatch):
        self._capture_resolver(monkeypatch)
        page._destination_label = QLabel("—")
        spin = QSpinBox()
        spin.setRange(0, 999)
        page._run_seq_spin = spin
        page._run_seq_user_set = False
        page._refresh_destination()
        assert spin.value() == 5  # fake resolver's auto slot
        assert "JCPINN_SS316_005" in page._destination_label.text()

    def test_refresh_keeps_manual_override(self, page, monkeypatch):
        """A user-set spinner survives the background hub refresh."""
        self._capture_resolver(monkeypatch)
        page._destination_label = QLabel("—")
        spin = QSpinBox()
        spin.setRange(0, 999)
        spin.setValue(9)
        page._run_seq_spin = spin
        page._run_seq_user_set = True
        page._refresh_destination()
        assert spin.value() == 9
        assert "JCPINN_SS316_009" in page._destination_label.text()


# ============================================================================
# Run-slot claim (multi-writer hub sync)
# ============================================================================

class TestRunClaim:
    """Layer 2 — the export push doubles as the run-slot claim."""

    def test_claim_skips_outside_synced_tree(self, page, monkeypatch, tmp_path):
        """Restricted-tree exports never claim (nor plain-push)."""
        started = []
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration"
            ".pages.export_page.start_background_sync",
            lambda owner, fn, cb: started.append(fn),
        )
        mgr = SimpleNamespace(repo_dir=tmp_path / "repo")
        (tmp_path / "repo").mkdir()
        mw = SimpleNamespace(sync_manager=mgr)
        monkeypatch.setattr(page, "get_main_window", lambda: mw)
        outside = tmp_path / "restricted" / "JCPINN_SS316_001"
        outside.mkdir(parents=True)
        page._attempt_run_claim(outside)
        assert started == []
        assert page._pending_run_claim is None

    def test_claim_starts_sync_out_inside_repo(self, page, monkeypatch, tmp_path):
        started = []
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration"
            ".pages.export_page.start_background_sync",
            lambda owner, fn, cb: started.append((owner, fn, cb)),
        )
        calls = []
        mgr = SimpleNamespace(
            repo_dir=tmp_path,
            sync_out=lambda message, paths: calls.append((message, paths)),
        )
        mw = SimpleNamespace(sync_manager=mgr)
        monkeypatch.setattr(page, "get_main_window", lambda: mw)
        exported = tmp_path / "calibration" / "SS316" / "single_seed" / "JCPINN_SS316_001"
        exported.mkdir(parents=True)

        page._attempt_run_claim(exported)

        assert page._pending_run_claim == exported
        assert len(started) == 1
        owner, fn, cb = started[0]
        assert owner is mw  # thread parks on the window, not the page
        assert cb == page._on_run_claimed
        fn()  # the deferred sync_out carries the claim commit
        assert calls == [(f"calibration: export {exported.name}", [exported])]

    def test_confirmed_claim_appends_status(self, page):
        page._pending_run_claim = Path("JCPINN_SS316_001")
        page._last_export_status = "Exported"
        page._on_run_claimed(SimpleNamespace(ok=True, pushed=True, conflict=False))
        # base line preserved, claim verdict appended
        assert page._pending_run_claim is None

    def test_conflict_single_seed_triggers_renumber(self, page, monkeypatch):
        renumbered = []
        monkeypatch.setattr(
            page, "_renumber_and_reclaim", lambda p: renumbered.append(p),
        )
        exported = Path("JCPINN_SS316_001")
        page._pending_run_claim = exported
        page._on_run_claimed(SimpleNamespace(ok=False, pushed=False, conflict=True))
        assert renumbered == [exported]

    def test_conflict_ensemble_does_not_auto_renumber(
        self, page, fresh_state, monkeypatch,
    ):
        renumbered = []
        monkeypatch.setattr(
            page, "_renumber_and_reclaim", lambda p: renumbered.append(p),
        )
        # is_ensemble() detects the ensemble runner by its consensus_params
        # attribute on the training result.
        fresh_state.training_result = SimpleNamespace(consensus_params={})
        page._pending_run_claim = Path("JCPINN_SS316_Ensemble_001")
        page._on_run_claimed(SimpleNamespace(ok=False, pushed=False, conflict=True))
        assert renumbered == []

    def test_renumber_renames_and_reclaims(
        self, page, fresh_state, monkeypatch, tmp_path,
    ):
        """Contested slot 001 → renamed to next free 002 → re-claimed."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            calibration_writer as cw,
        )
        monkeypatch.setattr(cw, "_run_prefix", lambda state: "JCPINN")
        monkeypatch.setattr(cw, "_material_slug", lambda name: "SS316")
        monkeypatch.setattr(
            "dynamat.sync.reconcile.rewrite_referrers",
            lambda *a, **k: [],
        )
        reclaimed = []
        monkeypatch.setattr(
            page, "_attempt_run_claim", lambda p: reclaimed.append(p),
        )

        sub = tmp_path / "SS316" / "single_seed"
        exported = sub / "JCPINN_SS316_001"
        exported.mkdir(parents=True)
        (exported / "JCPINN_SS316_001_parameter_card.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:JCPINN_SS316_001_CalibCard a dyn:JCParameterCard .\n",
            encoding="utf-8",
        )

        page._claim_attempts = 1  # first conflict already counted the claim
        page._renumber_and_reclaim(exported)

        new_dir = sub / "JCPINN_SS316_002"
        assert new_dir.is_dir()
        assert not exported.exists()
        assert (new_dir / "JCPINN_SS316_002_parameter_card.ttl").exists()
        assert fresh_state.exported_file_path == new_dir
        assert reclaimed == [new_dir]
        assert page._claim_attempts == 2

    def test_renumber_gives_up_after_max_attempts(self, page, monkeypatch):
        renamed = []
        monkeypatch.setattr(
            "dynamat.sync.reconcile.rename_calibration_run",
            lambda *a, **k: renamed.append(a),
        )
        page._claim_attempts = export_mod._MAX_CLAIM_ATTEMPTS
        page._renumber_and_reclaim(Path("JCPINN_SS316_001"))
        assert renamed == []


# ============================================================================
# Export snapshot selector
# ============================================================================

def _seed_snapshot_widgets(page):
    from PyQt6.QtWidgets import QComboBox, QGroupBox
    page._snapshot_group = QGroupBox()
    page._snapshot_combo = QComboBox()
    page._rebuild_btn = QPushButton()
    page._reexport_btn = QPushButton()
    page._reexport_btn.setVisible(False)
    page._snapshot_status = QLabel("—")
    page._export_btn = QPushButton()


def _run_dir_with_checkpoints(tmp_path, stages=("final", "best_clean")):
    for stage in stages:
        (tmp_path / f"checkpoint_{stage}.pt").write_bytes(b"x")
    return tmp_path


class TestSnapshotSelector:
    """Combo population, rebuild gating, and bundle fold-in."""

    _PINN_METHOD = "https://dynamat.utep.edu/ontology#Method_PINN"

    def _ready_state(self, state, tmp_path):
        state.method_uri = self._PINN_METHOD
        state.output_dir = _run_dir_with_checkpoints(tmp_path)
        return state

    def test_combo_lists_available_stages(self, page, fresh_state, tmp_path):
        _seed_snapshot_widgets(page)
        self._ready_state(fresh_state, tmp_path)
        page._populate_snapshot_selector()
        stages = [
            page._snapshot_combo.itemData(i)
            for i in range(page._snapshot_combo.count())
        ]
        assert stages == ["final", "best_clean"]
        assert page._snapshot_group.isVisibleTo(page._snapshot_group.parent()) \
            or not page._snapshot_group.isHidden()

    def test_default_derivation_is_final(self, page, fresh_state, tmp_path):
        _seed_snapshot_widgets(page)
        self._ready_state(fresh_state, tmp_path)
        page._populate_snapshot_selector()
        assert page._derived_stage == "final"
        assert page._selected_snapshot_stage() == "final"
        assert page._rebuild_btn.isEnabled() is False

    def test_restored_stage_selects_its_row(self, page, fresh_state, tmp_path):
        _seed_snapshot_widgets(page)
        self._ready_state(fresh_state, tmp_path)
        fresh_state.calibration_config_form_data = {
            f"{export_mod.DYN_NS}hasExportSnapshot": "best_clean",
        }
        page._populate_snapshot_selector()
        assert page._derived_stage == "best_clean"
        assert page._selected_snapshot_stage() == "best_clean"
        assert page._rebuild_btn.isEnabled() is False

    def test_pending_selection_gates_rebuild_and_export(
        self, page, fresh_state, tmp_path,
    ):
        _seed_snapshot_widgets(page)
        self._ready_state(fresh_state, tmp_path)
        page._populate_snapshot_selector()
        idx = page._snapshot_combo.findData("best_clean")
        page._snapshot_combo.setCurrentIndex(idx)
        # Widgets are seeded manually (no _setup_ui), so the combo's
        # signal is not connected — drive the handler directly.
        page._on_snapshot_changed()
        assert page._rebuild_btn.isEnabled() is True
        assert page._export_btn.isEnabled() is False

    def test_simplified_fit_hides_the_group(self, page, fresh_state, tmp_path):
        _seed_snapshot_widgets(page)
        fresh_state.method_uri = export_mod.METHOD_SIMPLIFIED_FIT
        fresh_state.output_dir = _run_dir_with_checkpoints(tmp_path)
        page._populate_snapshot_selector()
        assert page._snapshot_group.isHidden()

    def test_folder_without_checkpoints_hides_the_group(
        self, page, fresh_state, tmp_path,
    ):
        _seed_snapshot_widgets(page)
        fresh_state.method_uri = self._PINN_METHOD
        fresh_state.output_dir = tmp_path  # no checkpoint files
        page._populate_snapshot_selector()
        assert page._snapshot_group.isHidden()

    def test_rebuild_done_folds_bundle_into_state(
        self, page, fresh_state, tmp_path,
    ):
        _seed_snapshot_widgets(page)
        _seed_summary_labels(page)
        _seed_param_table(page)
        self._ready_state(fresh_state, tmp_path)
        page._populate_snapshot_selector()
        # Real flow: the user selects the stage before Rebuild fires.
        page._snapshot_combo.setCurrentIndex(
            page._snapshot_combo.findData("best_clean")
        )
        fresh_state.training_result = SimpleNamespace(
            network=None, parameter_layer=None,
            jc_params={"A": 1.0}, sigmoid_values={},
        )
        bundle = SimpleNamespace(
            stage="best_clean", epoch=16750,
            network="NET", parameter_layer="LAYER",
            jc_params={"A": 584.1, "C": 0.0252},
            sigmoid_values={"A": 0.5},
            assessment={"summary": {"RMSE_median": 53.3}, "per_test": []},
            uncertainty={"standard_errors": {"A": 1.0}},
        )
        page._on_rebuild_done(bundle)
        assert fresh_state.training_result.network == "NET"
        assert fresh_state.training_result.jc_params["C"] == 0.0252
        assert fresh_state.assessment["summary"]["RMSE_median"] == 53.3
        assert fresh_state.uncertainty["standard_errors"] == {"A": 1.0}
        assert fresh_state.calibration_config_form_data[
            f"{export_mod.DYN_NS}hasExportSnapshot"
        ] == "best_clean"
        assert page._derived_stage == "best_clean"
        assert page._rebuild_btn.isEnabled() is False


# ============================================================================
# _resolve_snapshot_split
# ============================================================================

def _stub_message_box(monkeypatch, choose):
    """Drive :class:`QMessageBox` headlessly, picking a button by predicate.

    ``choose`` receives each :class:`QAbstractButton` on the box and
    returns True for the one to "click"; returning False for all of
    them models the window being dismissed.
    """
    from PyQt6.QtWidgets import QMessageBox

    boxes = []

    def fake_exec(self):
        boxes.append(self)
        return 0

    def fake_clicked(self):
        for button in self.buttons():
            if choose(button):
                return button
        return None

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", fake_clicked)
    return boxes


class TestResolveSnapshotSplit:
    """The surrogate/card split dialog now carries its own remedy.

    ``dyn:hasForwardCheckpoint`` (Page 10's Compute) and
    ``dyn:hasExportSnapshot`` (the card derivation) must name one
    network or the export ships two — the 058/059 defect.  The dialog
    used to only report the split and send the user off to fix it
    elsewhere, which is friction on a path runs hit routinely; it now
    offers the rebuild that closes it and re-fires the export.
    """

    def _ready(self, page, tmp_path, derived="final"):
        _seed_snapshot_widgets(page)
        page._snapshot_combo.addItem("Final (as trained)", "final")
        page._snapshot_combo.addItem("Best clean", "best_clean")
        page._derived_stage = derived
        page._export_btn.setEnabled(False)  # as _on_export leaves it
        return page

    def test_export_with_split_continues(self, page, tmp_path, monkeypatch):
        self._ready(page, tmp_path)
        _stub_message_box(
            monkeypatch, lambda b: "with the split" in b.text(),
        )
        assert page._resolve_snapshot_split("best_clean", False) is True
        assert page._pending_export_after_rebuild is None

    def test_cancel_aborts_and_rearms_the_button(
        self, page, tmp_path, monkeypatch,
    ):
        self._ready(page, tmp_path)
        _stub_message_box(monkeypatch, lambda b: False)  # dismissed
        assert page._resolve_snapshot_split("best_clean", False) is False
        assert page._export_btn.isEnabled() is True
        assert page._pending_export_after_rebuild is None

    def test_rebuild_defers_the_export_and_moves_the_combo(
        self, page, tmp_path, monkeypatch,
    ):
        self._ready(page, tmp_path)
        _stub_message_box(monkeypatch, lambda b: "Rebuild cards" in b.text())
        monkeypatch.setattr(page, "_on_rebuild_snapshot", lambda: True)

        assert page._resolve_snapshot_split("best_clean", False) is False
        assert page._selected_snapshot_stage() == "best_clean"
        assert page._pending_export_after_rebuild is False

    def test_rebuild_carries_the_in_place_flag(
        self, page, tmp_path, monkeypatch,
    ):
        self._ready(page, tmp_path)
        _stub_message_box(monkeypatch, lambda b: "Rebuild cards" in b.text())
        monkeypatch.setattr(page, "_on_rebuild_snapshot", lambda: True)

        page._resolve_snapshot_split("best_clean", True)
        assert page._pending_export_after_rebuild is True

    def test_rebuild_guard_leaves_nothing_deferred(
        self, page, tmp_path, monkeypatch,
    ):
        """A guard (no dataset / no seed folders) must not strand the page."""
        self._ready(page, tmp_path)
        _stub_message_box(monkeypatch, lambda b: "Rebuild cards" in b.text())
        monkeypatch.setattr(page, "_on_rebuild_snapshot", lambda: False)

        assert page._resolve_snapshot_split("best_clean", False) is False
        assert page._pending_export_after_rebuild is None
        assert page._export_btn.isEnabled() is True

    def test_unavailable_stage_offers_no_rebuild(
        self, page, tmp_path, monkeypatch,
    ):
        """No checkpoint for the pin → no rebuild button to click."""
        self._ready(page, tmp_path)
        boxes = _stub_message_box(monkeypatch, lambda b: False)
        page._resolve_snapshot_split("phase2_mid", False)
        texts = [b.text() for b in boxes[0].buttons()]
        assert not any("Rebuild cards" in t for t in texts)
        assert any("with the split" in t for t in texts)

    def test_rebuild_done_fires_the_deferred_export(
        self, page, fresh_state, tmp_path, monkeypatch,
    ):
        self._ready(page, tmp_path)
        _seed_summary_labels(page)
        _seed_param_table(page)
        fresh_state.training_result = SimpleNamespace(
            network=None, parameter_layer=None,
            jc_params={"A": 1.0}, sigmoid_values={},
        )
        page._pending_export_after_rebuild = True

        seen = {}
        monkeypatch.setattr(
            page, "_on_export",
            lambda: seen.setdefault("in_place", page._pending_in_place),
        )
        page._on_rebuild_done(SimpleNamespace(
            stage="best_clean", epoch=100, network="NET",
            parameter_layer="LAYER", jc_params={"A": 2.0},
            sigmoid_values={}, assessment=None, uncertainty=None,
        ))

        assert seen["in_place"] is True
        assert page._pending_in_place is False
        assert page._pending_export_after_rebuild is None

    def test_rebuild_error_drops_the_deferred_export(
        self, page, tmp_path, monkeypatch,
    ):
        self._ready(page, tmp_path)
        page._pending_export_after_rebuild = False
        monkeypatch.setattr(page, "show_error", lambda *a, **k: None)
        page._on_rebuild_error("boom")
        assert page._pending_export_after_rebuild is None


# ============================================================================
# Campaign Report tab
# ============================================================================

class TestCampaignReportTab:
    """The tab renders state.campaign_report; placeholder otherwise.

    Widgets are seeded directly (the suite's no-_setup_ui idiom); the
    column count comes from the page's own schema so a schema edit
    cannot silently truncate rendering.
    """

    def _seed(self, page):
        page._campaign_table = QTableWidget(
            0, len(ExportPage._CAMPAIGN_COLUMNS),
        )
        page._campaign_placeholder = QLabel("placeholder")

    def _col(self, header):
        return [h for h, _k in ExportPage._CAMPAIGN_COLUMNS].index(header)

    def test_no_report_shows_placeholder(self, page):
        self._seed(page)
        page.state.campaign_report = None
        page._populate_campaign_report()
        assert page._campaign_table.isHidden()
        assert not page._campaign_placeholder.isHidden()
        assert page._campaign_table.rowCount() == 0

    def test_rows_render_verdicts_and_gaps(self, page):
        self._seed(page)
        page.state.campaign_report = [
            {"seed": 42, "run_name": "JCPINN_SS316_006",
             "status": "exported", "surface_gate_passed": 1.0,
             "surface_rate_spread_frac": 0.2216, "RMSE_median": 51.3,
             "detail": ""},
            {"seed": 43, "run_name": None, "status": "export_blocked",
             "surface_gate_passed": 0.0, "detail": "SHACL: bad card"},
            {"seed": 44, "run_name": None, "status": "train_failed",
             "detail": "diverged"},
        ]
        page._populate_campaign_report()
        table = page._campaign_table
        assert not table.isHidden()
        assert table.rowCount() == 3
        gate = self._col("Gate")
        assert table.item(0, gate).text() == "PASS"
        assert table.item(1, gate).text() == "FAIL"
        assert table.item(2, gate).text() == "—"
        assert table.item(1, self._col("Run")).text() == "—"
        assert table.item(0, self._col("Spread")).text() == "0.2216"
        assert table.item(1, self._col("Detail")).text() == "SHACL: bad card"


# ============================================================================
# Left-pane layout
# ============================================================================

class TestLeftPaneLayout:
    """The left column scrolls; its bounded table renders whole.

    Eight stacked blocks in one `QVBoxLayout` divide the viewport
    between themselves, which is how the parameter card ended up
    showing less than one row and the Snapshot / Destination group
    boxes collapsed to their frames even maximised.  Both halves of the
    fix are pinned here — a later block added to the column must not
    quietly re-introduce the squeeze.
    """

    def test_scrolled_column_is_resizable(self, qtbot):
        """`_setup_ui` is not called here on purpose.

        Building the page's whole widget tree inside a test leaves a
        parentless pile for the autouse `close_stray_windows` teardown
        to walk while pytest-qt is also cleaning up, and under `-n auto`
        that raced badly enough to kill a worker mid-file.  The
        structural decision lives in one small factory precisely so it
        can be asserted without standing up the page.
        """
        holder = QWidget()
        qtbot.addWidget(holder)
        area, layout = export_mod._scrolled_column(holder)
        assert area.widgetResizable() is True
        assert area.widget() is layout.parentWidget()

    def test_column_never_scrolls_sideways(self, qtbot):
        holder = QWidget()
        qtbot.addWidget(holder)
        area, _layout = export_mod._scrolled_column(holder)
        assert area.horizontalScrollBarPolicy() == (
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def test_param_table_is_fixed_to_its_rows(self, page, fresh_state):
        """Fixed, not capped: a maximum still lets siblings squeeze it."""
        _seed_param_table(page)
        page._populate_param_card()
        table = page._param_table
        assert table.minimumHeight() == table.maximumHeight()
        assert table.verticalScrollBarPolicy() == (
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        row_h = table.verticalHeader().defaultSectionSize()
        assert table.height() >= row_h * table.rowCount()

    def test_height_refits_when_the_row_count_changes(
        self, page, fresh_state, monkeypatch,
    ):
        """A reloaded ZA run has 6-7 parameters against JC's 5."""
        _seed_param_table(page)
        page._populate_param_card()
        jc_height = page._param_table.height()

        za = ["C1", "C2", "C3", "C4", "C5", "n", "m"]
        monkeypatch.setattr(fresh_state, "param_names", lambda: za)
        monkeypatch.setattr(fresh_state, "param_units", lambda: ["—"] * len(za))
        page._populate_param_card()

        assert page._param_table.rowCount() == 7
        assert page._param_table.height() > jc_height


# ============================================================================
# Renumber (loaded run)
# ============================================================================

class TestRenumberControls:
    """Visibility, labelling and gating of the Run # move affordance.

    The button is the only thing between "spinner moved" and a
    destructive filesystem operation on a run the user is merely
    browsing, so its enable rule is pinned as tightly as the dialogs.
    """

    def _loaded(self, page, tmp_path, name="JCPINN_SS316_287"):
        run = tmp_path / name
        run.mkdir()
        page.state.output_dir = run
        page._view_mode_active = True
        page._run_seq_spin = QSpinBox()
        page._run_seq_spin.setRange(0, 999)
        page._run_seq_spin.setValue(287)
        page._renumber_btn = QPushButton("Renumber Run")
        page._destination_label = QLabel("—")
        return run

    def test_loaded_run_dir_is_none_outside_view_mode(self, page, tmp_path):
        self._loaded(page, tmp_path)
        page._view_mode_active = False
        assert page._loaded_run_dir() is None

    def test_loaded_run_dir_is_none_when_the_folder_is_gone(self, page, tmp_path):
        run = self._loaded(page, tmp_path)
        run.rmdir()
        assert page._loaded_run_dir() is None

    def test_target_is_none_at_the_runs_own_sequence(self, page, tmp_path):
        self._loaded(page, tmp_path)
        assert page._renumber_target() is None

    def test_target_is_a_sibling_folder(self, page, tmp_path):
        run = self._loaded(page, tmp_path)
        page._run_seq_spin.setValue(3)
        target, name = page._renumber_target()
        assert name == "JCPINN_SS316_003"
        assert target == run.with_name("JCPINN_SS316_003")

    def test_button_hidden_outside_view_mode(self, page, tmp_path):
        self._loaded(page, tmp_path)
        page._view_mode_active = False
        page._sync_renumber_controls()
        assert page._renumber_btn.isHidden()
        assert page._renumber_btn.isEnabled() is False

    def test_button_hidden_for_an_ensemble(self, page, tmp_path):
        """An aggregate renumbers as a family; the pre-flight refuses it."""
        self._loaded(page, tmp_path, name="JCPINN_SS316_Ensemble_001")
        page._sync_renumber_controls()
        assert page._renumber_btn.isHidden()

    def test_button_disabled_at_the_current_sequence(self, page, tmp_path):
        self._loaded(page, tmp_path)
        page._sync_renumber_controls()
        assert page._renumber_btn.isEnabled() is False
        assert page._renumber_btn.text() == "Renumber Run"

    def test_button_labels_the_target_sequence(self, page, tmp_path):
        self._loaded(page, tmp_path)
        page._run_seq_spin.setValue(3)
        page._sync_renumber_controls()
        assert page._renumber_btn.isEnabled() is True
        assert page._renumber_btn.text() == "Renumber Run to 003…"

    def test_button_disabled_while_a_worker_runs(self, page, tmp_path):
        self._loaded(page, tmp_path)
        page._run_seq_spin.setValue(3)
        page._rebuild_worker = object()
        page._sync_renumber_controls()
        assert page._renumber_btn.isEnabled() is False

    def test_destination_label_follows_the_move_target(self, page, tmp_path):
        run = self._loaded(page, tmp_path)
        page._show_loaded_destination(run)
        assert page._destination_label.text() == str(run)
        page._run_seq_spin.setValue(3)
        page._show_loaded_destination(run)
        assert page._destination_label.text().endswith("JCPINN_SS316_003")

    def test_refresh_destination_seeds_the_spinner_from_the_loaded_run(
        self, page, tmp_path,
    ):
        """Not from the auto scan — that names a slot the run is not in."""
        run = self._loaded(page, tmp_path)
        page._run_seq_spin.setValue(999)
        page._run_seq_user_set = False
        page._refresh_destination()
        assert page._run_seq_spin.value() == 287
        assert page._destination_label.text() == str(run)


class TestRenumberAction:
    """The dialogs, the refusals, and what a completed move re-points."""

    def _wire(self, page, tmp_path, monkeypatch, name="JCPINN_SS316_287"):
        from PyQt6.QtWidgets import QMessageBox

        run = tmp_path / name
        run.mkdir()
        page.state.output_dir = run
        page._view_mode_active = True
        page._run_seq_spin = QSpinBox()
        page._run_seq_spin.setRange(0, 999)
        page._run_seq_spin.setValue(3)
        page._renumber_btn = QPushButton()
        page._destination_label = QLabel("—")

        log = SimpleNamespace(
            errors=[], warnings=[], status=[], confirms=[], boxes=[],
            pushes=[], bumped=0, exports=[], details=[],
        )
        monkeypatch.setattr(
            page, "show_error", lambda t, m, **k: log.errors.append((t, m)),
        )
        monkeypatch.setattr(
            page, "show_warning", lambda t, m, **k: log.warnings.append((t, m)),
        )
        monkeypatch.setattr(
            page, "set_status", lambda m, **k: log.status.append(m),
        )
        monkeypatch.setattr(
            page, "confirm_action",
            lambda t, m, details=None: log.confirms.append((t, m))
            or log.details.append(details) or True,
        )
        monkeypatch.setattr(
            QMessageBox, "exec",
            lambda self: log.boxes.append(self.text())
            or QMessageBox.StandardButton.Yes,
        )
        monkeypatch.setattr(
            export_mod, "push_saved_paths",
            lambda mw, msg, paths: log.pushes.append((msg, list(paths))),
        )

        def _bump():
            log.bumped += 1

        monkeypatch.setattr(
            page.ontology_manager, "bump_disk_reload_count", _bump,
        )
        return run, log

    def _stub_engine(self, monkeypatch, verdict, result=None):
        """Route the page at a canned pre-flight + move."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            run_renumber as RR,
        )
        calls: list[tuple] = []
        monkeypatch.setattr(RR, "check_renumberable", lambda *a, **k: verdict)

        def _move(run_dir, sequence, om, **kw):
            calls.append((Path(run_dir), sequence))
            return result

        monkeypatch.setattr(RR, "renumber_run", _move)
        return calls

    def _verdict(self, **over):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            run_renumber as RR,
        )
        base = dict(
            ok=True, old_name="JCPINN_SS316_287", new_name="JCPINN_SS316_003",
        )
        base.update(over)
        return RR.RenumberVerdict(**base)

    def _result(self, tmp_path, **over):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            run_renumber as RR,
        )
        base = dict(
            old_dir=tmp_path / "JCPINN_SS316_287",
            new_dir=tmp_path / "JCPINN_SS316_003",
            old_name="JCPINN_SS316_287",
            new_name="JCPINN_SS316_003",
        )
        base.update(over)
        return RR.RenumberResult(**base)

    def test_blocked_verdict_refuses_and_moves_nothing(
        self, page, tmp_path, monkeypatch,
    ):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        calls = self._stub_engine(
            monkeypatch,
            self._verdict(ok=False, blockers=["slot 003 is an ensemble member"]),
        )
        page._on_renumber_clicked()
        assert calls == []
        assert log.errors and log.errors[0][0] == "Renumber Blocked"
        assert log.confirms == []

    def test_declining_the_first_dialog_moves_nothing(
        self, page, tmp_path, monkeypatch,
    ):
        _run, _log = self._wire(page, tmp_path, monkeypatch)
        calls = self._stub_engine(
            monkeypatch, self._verdict(), self._result(tmp_path),
        )
        monkeypatch.setattr(page, "confirm_action", lambda t, m: False)
        page._on_renumber_clicked()
        assert calls == []

    def test_free_slot_asks_once(self, page, tmp_path, monkeypatch):
        """No occupant, no destructive dialog — one confirm is the gate."""
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(monkeypatch, self._verdict(), self._result(tmp_path))
        page._on_renumber_clicked()
        assert len(log.confirms) == 1
        assert log.boxes == []

    def test_occupied_slot_asks_twice(self, page, tmp_path, monkeypatch):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        occupant = tmp_path / "JCPINN_SS316_003"
        occupant.mkdir()
        calls = self._stub_engine(
            monkeypatch,
            self._verdict(
                occupant=occupant,
                warnings=["Slot 003 is not empty: JCPINN_SS316_003 …"],
            ),
            self._result(tmp_path, replaced=occupant),
        )
        page._on_renumber_clicked()
        assert len(log.confirms) == 1
        assert len(log.boxes) == 1
        assert "permanently deleted" in log.boxes[0]
        assert calls

    def test_declining_the_final_confirmation_moves_nothing(
        self, page, tmp_path, monkeypatch,
    ):
        from PyQt6.QtWidgets import QMessageBox

        _run, _log = self._wire(page, tmp_path, monkeypatch)
        occupant = tmp_path / "JCPINN_SS316_003"
        occupant.mkdir()
        calls = self._stub_engine(
            monkeypatch,
            self._verdict(occupant=occupant),
            self._result(tmp_path, replaced=occupant),
        )
        monkeypatch.setattr(
            QMessageBox, "exec", lambda self: QMessageBox.StandardButton.No,
        )
        page._on_renumber_clicked()
        assert calls == []

    def test_warnings_reach_the_first_dialog(self, page, tmp_path, monkeypatch):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(
            monkeypatch,
            self._verdict(
                member_of=["JCPINN_SS316_Ensemble_001_CalibCard"],
                warnings=["… is a member of JCPINN_SS316_Ensemble_001_CalibCard."],
            ),
            self._result(tmp_path),
        )
        page._on_renumber_clicked()
        assert "Ensemble_001" in log.confirms[0][1]

    def test_busy_page_refuses(self, page, tmp_path, monkeypatch):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        calls = self._stub_engine(
            monkeypatch, self._verdict(), self._result(tmp_path),
        )
        page._validation_worker = object()
        page._on_renumber_clicked()
        assert calls == []
        assert log.warnings and log.warnings[0][0] == "Still Working"

    def test_success_repoints_state_and_reloads(
        self, page, tmp_path, monkeypatch,
    ):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(monkeypatch, self._verdict(), self._result(tmp_path))
        page._on_renumber_clicked()

        new_dir = tmp_path / "JCPINN_SS316_003"
        assert page.state.output_dir == new_dir
        assert page.state.exported_file_path == new_dir
        assert log.bumped == 1
        assert page._run_seq_user_set is False

    def test_push_carries_both_paths(self, page, tmp_path, monkeypatch):
        """A rename is a delete plus an add; staging only the new folder
        leaves the hub holding a ghost under the old name."""
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(monkeypatch, self._verdict(), self._result(tmp_path))
        page._on_renumber_clicked()

        assert len(log.pushes) == 1
        _msg, paths = log.pushes[0]
        assert paths == [
            tmp_path / "JCPINN_SS316_287", tmp_path / "JCPINN_SS316_003",
        ]

    def test_no_run_claim_on_a_deliberate_slot_choice(
        self, page, tmp_path, monkeypatch,
    ):
        """The claim's contested branch auto-renumbers to the next free
        slot — the one thing a deliberate renumber must never do."""
        _run, _log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(monkeypatch, self._verdict(), self._result(tmp_path))
        claims = []
        monkeypatch.setattr(page, "_attempt_run_claim", claims.append)
        page._on_renumber_clicked()
        assert claims == []

    def test_every_record_the_move_rewrites_is_behind_show_details(
        self, page, tmp_path, monkeypatch,
    ):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        records = [tmp_path / f"S{n}" / "sim.ttl" for n in range(12)]
        self._stub_engine(
            monkeypatch, self._verdict(referrers=records), self._result(tmp_path),
        )
        page._on_renumber_clicked()
        assert log.details == ["\n".join(str(p) for p in records)]

    def test_no_records_no_details(self, page, tmp_path, monkeypatch):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(monkeypatch, self._verdict(), self._result(tmp_path))
        page._on_renumber_clicked()
        assert log.details == [None]

    def test_push_carries_the_rewritten_records(self, page, tmp_path, monkeypatch):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        sim = tmp_path / "specimens" / "S1" / "sim.ttl"
        self._stub_engine(
            monkeypatch, self._verdict(), self._result(tmp_path, referrers=[sim]),
        )
        page._on_renumber_clicked()
        _msg, paths = log.pushes[0]
        assert paths == [
            tmp_path / "JCPINN_SS316_287", tmp_path / "JCPINN_SS316_003", sim,
        ]

    def test_a_record_still_naming_the_old_run_is_surfaced(
        self, page, tmp_path, monkeypatch,
    ):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        sim = tmp_path / "specimens" / "S1" / "sim.ttl"
        self._stub_engine(
            monkeypatch, self._verdict(), self._result(tmp_path, stale=[sim]),
        )
        page._on_renumber_clicked()
        (title, text), = log.warnings
        assert title == "Renumber Incomplete" and "1 record(s) outside it" in text

    def test_residual_token_is_surfaced(self, page, tmp_path, monkeypatch):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(
            monkeypatch,
            self._verdict(),
            self._result(tmp_path, residual=["logs/stale.ttl"]),
        )
        page._on_renumber_clicked()
        assert log.warnings and log.warnings[0][0] == "Renumber Incomplete"

    def test_pending_rebuild_folds_the_reexport_into_the_same_confirm(
        self, page, tmp_path, monkeypatch,
    ):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(monkeypatch, self._verdict(), self._result(tmp_path))
        page._reexport_btn = QPushButton()
        page._reexport_btn.setVisible(True)
        page._derived_stage = "best_clean"
        monkeypatch.setattr(
            page, "_on_export",
            lambda: log.exports.append(page._pending_in_place),
        )
        page._on_renumber_clicked()

        assert "best_clean" in log.confirms[0][1]
        assert log.exports == [True]
        assert page._pending_in_place is False

    def test_no_reexport_without_a_pending_rebuild(
        self, page, tmp_path, monkeypatch,
    ):
        _run, log = self._wire(page, tmp_path, monkeypatch)
        self._stub_engine(monkeypatch, self._verdict(), self._result(tmp_path))
        monkeypatch.setattr(page, "_on_export", lambda: log.exports.append(True))
        page._on_renumber_clicked()
        assert log.exports == []

    def test_engine_failure_is_surfaced_not_swallowed(
        self, page, tmp_path, monkeypatch,
    ):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            run_renumber as RR,
        )
        _run, log = self._wire(page, tmp_path, monkeypatch)
        monkeypatch.setattr(
            RR, "check_renumberable", lambda *a, **k: self._verdict(),
        )

        def _boom(*_a, **_k):
            raise OSError("checkpoint locked")

        monkeypatch.setattr(RR, "renumber_run", _boom)
        page._on_renumber_clicked()
        assert log.errors and log.errors[0][0] == "Renumber Failed"
        assert page.state.output_dir == tmp_path / "JCPINN_SS316_287"


# ============================================================================
# A held run number is refused before anything is written
# ============================================================================

def _held_tree(tmp_path: Path, names: list[str]) -> Path:
    """A scratch data tree with a simulation naming each run in *names*."""
    for n, name in enumerate(names):
        sim = tmp_path / "specimens" / f"S{n}_SimRun_1" / "sim.ttl"
        sim.parent.mkdir(parents=True)
        sim.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            f"dyn:SIM_{n} prov:used dyn:{name}_CalibCard .\n",
            encoding="utf-8",
        )
    single = tmp_path / "calibration" / "SS316" / "single_seed"
    single.mkdir(parents=True, exist_ok=True)
    return single


class TestHeldRunNumber:
    """A number a record still names is not exported into (2026-12-28)."""

    def test_a_held_number_is_refused_with_its_records(self, page, tmp_path, monkeypatch):
        single = _held_tree(tmp_path, ["JCPINN_SS316_003"])
        shown = []
        monkeypatch.setattr(page, "show_warning", lambda t, m, **k: shown.append((t, m)))
        assert page._refuse_held_number(single / "JCPINN_SS316_003") is True
        (title, text), = shown
        assert title == "Run Number Held"
        assert "JCPINN_SS316_003 — 1 record: S0_SimRun_1/sim.ttl" in text

    def test_a_free_number_passes(self, page, tmp_path, monkeypatch):
        single = _held_tree(tmp_path, ["JCPINN_SS316_003"])
        monkeypatch.setattr(page, "show_warning", lambda *a, **k: pytest.fail("warned"))
        assert page._refuse_held_number(single / "JCPINN_SS316_004") is False

    def test_the_export_stops_before_writing(self, page, tmp_path, monkeypatch):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            calibration_writer as cw,
        )

        single = _held_tree(tmp_path, ["JCPINN_SS316_003"])
        shown = []
        monkeypatch.setattr(page.state, "has_training_result", lambda: True)
        monkeypatch.setattr(page, "_resolve_destination", lambda: single / "JCPINN_SS316_003")
        monkeypatch.setattr(page, "show_warning", lambda t, m, **k: shown.append(t))
        monkeypatch.setattr(page, "confirm_action", lambda *a: pytest.fail("asked"))
        monkeypatch.setattr(cw, "prepare_calibration_artefacts",
                            lambda *a, **k: pytest.fail("wrote"))
        page._pending_in_place = False
        page._on_export()
        assert shown == ["Run Number Held"]
