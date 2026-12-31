"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.training_config_page``.

``TrainingConfigPage`` is Page 3 of the Strength-Model calibration wizard.
Drives method selection (PINN / SimplifiedFit), the auto-generated
hyperparameter forms (in a QStackedWidget that swaps on method
change), the ensemble toggle, and the training-execution loop with
its live ``epoch_metrics.csv`` poller.

Heavy ``_setup_ui`` builds two complete ontology forms + a QThread
poll timer; per-method tests stub the relevant widgets onto the
page instance to avoid the form-builder cost.  The TrainingWorker
itself is replaced by a MagicMock with the documented signal /
attribute surface (``seed_started``, ``finished_ok``,
``finished_error``, ``active_csv_path``, ``stop_requested``).

Validates that:
- Construction wires title / subtitle, training-active flag False,
  worker / timer slots None, all widget slots None.
- ``_on_method_changed`` saves the form it is *leaving* (tracked on
  ``_active_method_uri``, not read off the already-moved combo), swaps
  the QStackedWidget index, restores the new form, and updates
  ``state.method_uri`` from the combo's UserRole.
- ``_on_ensemble_toggled`` enables the seed spinner when checked,
  disables it when unchecked, and mirrors the flag to
  ``state.ensemble_enabled``.
- ``_save_active_form`` dispatches by method: PINN selection reads
  the PINN form into ``state.pinn_form_data``; SimplifiedFit
  selection reads into ``state.simplified_form_data``; form-builder
  exceptions are demoted to ``logger.debug`` (not re-raised).
- ``_restore_active_form`` is the mirror operation: dispatches by
  method, swallows builder exceptions, and is a no-op when the
  state form-data slot is empty.
- ``_on_seed_started`` updates ``_epoch_label`` text, appends a
  separator block to ``_log_display``, and resets
  ``_last_csv_line`` to 0 (each seed's CSV starts fresh).
- ``_on_stop_early`` flips ``worker.stop_requested.set()``, disables
  the stop button, and writes the documented "Stop requested..."
  status; no-op when ``_worker`` is None.
- ``_on_training_finished`` stops the poll timer, restores the UI
  (start button on, stop button off, method + ensemble re-enabled),
  hides the progress bar, stores the 4 documented result dict
  fields on state, and logs the final JC params when present.
- ``_on_training_finished`` switches status to "stopped early" /
  "complete" based on the ``stopped_early`` result key.
- ``_on_training_error`` stops the poll timer, restores UI, sets the
  ``is_error=True`` status, and surfaces the documented error dialog.
- ``_format_metrics_row`` (static) formats every numeric column to
  4 decimals, replaces missing keys with the em-dash placeholder,
  and falls back to ``str(raw)`` when a value can't be coerced to
  float.
- ``_build_training_config`` dispatches by the method combo URI:
  SimplifiedFit → JCFitConfig; default → TrainingConfig.
- ``_build_pinn_training_config`` reads typed PINN form fields via
  the documented ``_get(prop_name, default, dtype)`` helper +
  tuple-CSV parser, with safe fallbacks on bad input.
- ``_build_simplified_fit_config`` reads the 5 SimplifiedFit fields
  through their own dispatch (float / int-or-None / method-str).
- ``validatePage`` returns False with a warning when training is
  still active or no training result exists; returns True after
  ``_save_active_form`` runs when a result is present.
- ``cleanupPage`` saves the active form on Back navigation.
- ``initializePage`` restores the method combo selection from
  ``state.method_uri``, restores the active form data, restores
  ensemble checkbox + seed spinner from state.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QWidget,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.training_config_page import (
    TrainingConfigPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
    METHOD_PINN,
    METHOD_SIMPLIFIED_FIT,
    PAGE_FIT_SUMMARY,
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
    p = TrainingConfigPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _seed_method_combo(page, current_method_uri=METHOD_PINN):
    """Build _method_combo (+ the peer _model_combo) for a partial page."""
    page._method_combo = QComboBox()
    page._method_combo.addItem("PINN", METHOD_PINN)
    page._method_combo.addItem("Simplified Fit", METHOD_SIMPLIFIED_FIT)
    target_idx = 0 if current_method_uri == METHOD_PINN else 1
    page._method_combo.setCurrentIndex(target_idx)
    # The model-family combo is built alongside the method combo on the real
    # page; initializePage restores both, so partial pages need it too.
    page._model_combo = QComboBox()
    page._model_combo.addItem("Johnson-Cook", "johnson_cook")
    page._model_combo.addItem("Zerilli-Armstrong", "zerilli_armstrong")
    return page._method_combo


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Training Configuration"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_training_inactive_at_construction(self, page):
        assert page._training_active is False

    def test_worker_slot_none(self, page):
        assert page._worker is None

    def test_poll_timer_slot_none(self, page):
        assert page._poll_timer is None

    def test_last_csv_line_zero(self, page):
        assert page._last_csv_line == 0

    def test_widget_slots_none(self, page):
        # All 10 widget slots stay None until _setup_ui fires.  The
        # ensemble checkbox + seed spinner left this list on 2026-08-06:
        # they are ontology fields on the PINN form now
        # (dyn:hasEnsembleEnabled / dyn:hasEnsembleMemberCount), which is
        # what lets a gui:constraint hide the count in single-seed mode.
        for attr in [
            "_method_combo",
            "_form_stack", "_pinn_form", "_simplified_form",
            "_pinn_builder", "_simplified_builder",
            "_log_display", "_epoch_label", "_start_btn", "_stop_btn",
        ]:
            assert getattr(page, attr) is None, f"{attr} not None"

    def test_ensemble_widgets_are_gone(self, page):
        # Regression: these were hand-built controls outside the form, so
        # the ensemble shape never round-tripped and no constraint could
        # see the toggle.
        assert not hasattr(page, "_ensemble_check")
        assert not hasattr(page, "_seed_spinner")


# ============================================================================
# _on_method_changed
# ============================================================================

class TestOnMethodChanged:

    def test_saves_swaps_restores_and_sets_state(
        self, page, fresh_state, monkeypatch,
    ):
        _seed_method_combo(page)
        page._form_stack = QStackedWidget()
        # Two stub pages so setCurrentIndex(1) works.
        page._form_stack.addWidget(QWidget())
        page._form_stack.addWidget(QWidget())
        # Ensemble controls — the handler hides them for SimplifiedFit.
        page._ensemble_check = QCheckBox()
        page._ensemble_check.setChecked(True)
        page._seed_spinner = QSpinBox()

        calls: list = []
        monkeypatch.setattr(
            page, "_save_form_for_method",
            lambda method_uri: calls.append(("save", method_uri)),
        )
        monkeypatch.setattr(
            page, "_restore_active_form", lambda: calls.append(("restore", None)),
        )

        # Switch to SimplifiedFit (combo idx 1).
        page._method_combo.setCurrentIndex(1)
        page._on_method_changed(1)

        # Save fired before the swap — for the method being LEFT, not the
        # one arrived at — and restore after.
        assert calls == [("save", METHOD_PINN), ("restore", None)]
        # state.method_uri reflects the new combo selection.
        assert fresh_state.method_uri == METHOD_SIMPLIFIED_FIT
        assert page._form_stack.currentIndex() == 1
        # SimplifiedFit has no ensemble path.  The Ensemble group is a
        # PINN-form group, so swapping the stack hides it; the page only
        # has to clear the flag.
        assert fresh_state.ensemble_enabled is False


# ============================================================================
# _read_ensemble_shape_from_form
# ============================================================================

class TestReadEnsembleShapeFromForm:
    """The ensemble shape now comes off the PINN form, not off widgets.

    ``state.ensemble_enabled`` / ``ensemble_size`` stay the canonical
    runtime values every downstream consumer reads; only their source
    moved.
    """

    def _page(self, page, fresh_state, form, method=METHOD_PINN):
        fresh_state.pinn_form_data = {
            f"{DYN_NS}{k}": v for k, v in form.items()
        }
        page._method_combo = QComboBox()
        page._method_combo.addItem("m", method)
        return page

    def test_enabled_flag_read_from_the_form(self, page, fresh_state):
        self._page(page, fresh_state, {"hasEnsembleEnabled": True})
        page._read_ensemble_shape_from_form()
        assert fresh_state.ensemble_enabled is True

    def test_member_count_read_from_the_form(self, page, fresh_state):
        self._page(page, fresh_state, {
            "hasEnsembleEnabled": True, "hasEnsembleMemberCount": 7,
        })
        page._read_ensemble_shape_from_form()
        assert fresh_state.ensemble_size == 7

    def test_string_false_is_not_truthy(self, page, fresh_state):
        # bool("false") is True; the form can hand back either shape.
        self._page(page, fresh_state, {"hasEnsembleEnabled": "false"})
        page._read_ensemble_shape_from_form()
        assert fresh_state.ensemble_enabled is False

    def test_simplified_fit_never_ensembles(self, page, fresh_state):
        self._page(page, fresh_state, {"hasEnsembleEnabled": True},
                   method=METHOD_SIMPLIFIED_FIT)
        page._read_ensemble_shape_from_form()
        assert fresh_state.ensemble_enabled is False

    def test_blank_count_keeps_the_last_good_value(self, page, fresh_state):
        # The constraint hides the field in single-seed mode, and a hidden
        # field can read back blank — collapsing to 0 would hand the
        # aggregation a count it cannot use.
        fresh_state.ensemble_size = 8
        self._page(page, fresh_state, {"hasEnsembleEnabled": True})
        page._read_ensemble_shape_from_form()
        assert fresh_state.ensemble_size == 8

    def test_count_never_falls_below_the_floor(self, page, fresh_state):
        """Floor is the CAMPAIGN's (2) since 2026-08-10 — a campaign of
        two tops up an existing passer pool; the ensemble's 3-member
        rule is enforced at merge time, not here."""
        self._page(page, fresh_state, {
            "hasEnsembleEnabled": True, "hasEnsembleMemberCount": 1,
        })
        page._read_ensemble_shape_from_form()
        assert fresh_state.ensemble_size == 2

    def test_stop_flag_read_from_the_form(self, page, fresh_state):
        self._page(page, fresh_state, {
            "hasEnsembleEnabled": True, "hasStopAtPhase1Swap": "true",
        })
        page._read_ensemble_shape_from_form()
        assert fresh_state.stop_at_phase1_swap is True

    def test_stop_flag_is_off_in_single_seed_mode(self, page, fresh_state):
        self._page(page, fresh_state, {
            "hasEnsembleEnabled": False, "hasStopAtPhase1Swap": True,
        })
        page._read_ensemble_shape_from_form()
        assert fresh_state.stop_at_phase1_swap is False

    def test_discard_does_not_switch_the_stop_on(self, page, fresh_state):
        self._page(page, fresh_state, {
            "hasEnsembleEnabled": True, "hasDiscardFailingMembers": True,
        })
        page._read_ensemble_shape_from_form()
        assert fresh_state.discard_failing_members is True
        assert fresh_state.stop_at_phase1_swap is False

    def test_stop_flag_reaches_the_training_config(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {}
        fresh_state.stop_at_phase1_swap = True
        cfg = page._build_pinn_training_config()
        assert cfg.stop_at_phase1_swap is True
        # The selection rules are not on the form: the defaults train.
        assert cfg.phase1_thermal_ratio_limit == 3.0


# ============================================================================
# _save_active_form
# ============================================================================

class TestSaveActiveForm:

    def test_pinn_method_reads_pinn_form(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = {"x": 1}
        page._pinn_form = MagicMock()
        page._simplified_builder = MagicMock()
        page._simplified_form = MagicMock()

        page._save_active_form()

        page._pinn_builder.get_form_data.assert_called_once_with(
            page._pinn_form, ignore_visibility=True,
        )
        assert fresh_state.pinn_form_data == {"x": 1}
        # SimplifiedFit was not read.
        page._simplified_builder.get_form_data.assert_not_called()

    def test_simplified_method_reads_simplified_form(
        self, page, fresh_state,
    ):
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        page._pinn_builder = MagicMock()
        page._pinn_form = MagicMock()
        page._simplified_builder = MagicMock()
        page._simplified_builder.get_form_data.return_value = {"y": 2}
        page._simplified_form = MagicMock()

        page._save_active_form()

        page._simplified_builder.get_form_data.assert_called_once_with(
            page._simplified_form, ignore_visibility=True,
        )
        assert fresh_state.simplified_form_data == {"y": 2}
        # PINN was not read.
        page._pinn_builder.get_form_data.assert_not_called()

    def test_builder_exception_demoted_to_debug(
        self, page, fresh_state, caplog,
    ):
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.side_effect = RuntimeError("boom")
        page._pinn_form = MagicMock()

        # Must not raise; debug log captures the failure.
        page._save_active_form()
        # state unchanged (pinn_form_data stays at dataclass default None).
        assert fresh_state.pinn_form_data is None


# ============================================================================
# _restore_active_form
# ============================================================================

class TestRestoreActiveForm:

    def test_pinn_method_restores_pinn_form(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_form = MagicMock()
        fresh_state.pinn_form_data = {"a": 1}

        page._restore_active_form()
        page._pinn_builder.set_form_data.assert_called_once_with(
            page._pinn_form, {"a": 1},
        )

    def test_no_op_when_state_empty(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_form = MagicMock()
        # state.pinn_form_data is None (dataclass default).
        page._restore_active_form()
        page._pinn_builder.set_form_data.assert_not_called()

    def test_simplified_method_restores_simplified_form(
        self, page, fresh_state,
    ):
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        page._simplified_builder = MagicMock()
        page._simplified_form = MagicMock()
        fresh_state.simplified_form_data = {"b": 2}

        page._restore_active_form()
        page._simplified_builder.set_form_data.assert_called_once_with(
            page._simplified_form, {"b": 2},
        )

    def test_builder_exception_demoted_to_debug(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_builder.set_form_data.side_effect = RuntimeError("boom")
        page._pinn_form = MagicMock()
        fresh_state.pinn_form_data = {"a": 1}

        # Must not raise.
        page._restore_active_form()


# ============================================================================
# _on_seed_started
# ============================================================================

class TestOnSeedStarted:

    def test_updates_label_log_and_resets_csv_line(self, page):
        page._epoch_label = QLabel()
        page._log_display = QPlainTextEdit()
        page._last_csv_line = 42

        page._on_seed_started(3, 5)

        assert "Seed 3/5" in page._epoch_label.text()
        text = page._log_display.toPlainText()
        assert "Seed 3/5" in text
        # CSV line counter resets per seed.
        assert page._last_csv_line == 0


# ============================================================================
# _on_stop_early
# ============================================================================

class TestOnStopEarly:

    def test_no_op_when_worker_none(self, page):
        # Defensive — Stop button enabled before _on_start_training has
        # populated _worker shouldn't crash.
        page._worker = None
        page._stop_btn = QPushButton()
        page._stop_btn.setEnabled(True)
        page._on_stop_early()  # must not raise
        # Stop button stays enabled (no action taken).
        assert page._stop_btn.isEnabled() is True

    def test_sets_stop_event_and_disables_button(self, page):
        page._worker = MagicMock()
        page._worker.stop_requested = threading.Event()
        page._stop_btn = QPushButton()
        page._stop_btn.setEnabled(True)

        page._on_stop_early()

        assert page._worker.stop_requested.is_set()
        assert page._stop_btn.isEnabled() is False


# ============================================================================
# _on_training_finished
# ============================================================================

class TestOnTrainingFinished:

    def _seed_finished_widgets(self, page):
        _seed_method_combo(page)
        page._poll_timer = MagicMock()
        page._start_btn = QPushButton()
        page._start_btn.setEnabled(False)
        page._stop_btn = QPushButton()
        page._stop_btn.setEnabled(True)
        page._ensemble_check = QCheckBox()
        page._ensemble_check.setEnabled(False)
        page._method_combo.setEnabled(False)
        page._log_display = QPlainTextEdit()
        page._training_active = True

    def test_stops_timer_and_polls_one_last_time(self, page, monkeypatch):
        self._seed_finished_widgets(page)
        polled: list = []
        monkeypatch.setattr(
            page, "_poll_training_progress", lambda: polled.append("poll"),
        )
        page._on_training_finished({})
        page._poll_timer.stop.assert_called_once()
        # Final poll drains anything written after the last interval.
        assert polled == ["poll"]

    def test_restores_ui_buttons_and_controls(self, page, monkeypatch):
        self._seed_finished_widgets(page)
        monkeypatch.setattr(page, "_poll_training_progress", lambda: None)
        page._on_training_finished({})
        assert page._training_active is False
        assert page._start_btn.isEnabled() is True
        assert page._stop_btn.isEnabled() is False
        assert page._method_combo.isEnabled() is True

    def test_stores_result_dict_on_state(
        self, page, fresh_state, monkeypatch,
    ):
        self._seed_finished_widgets(page)
        monkeypatch.setattr(page, "_poll_training_progress", lambda: None)
        result = {
            "training_result": "TR",
            "assessment": "A",
            "uncertainty": "U",
            "output_dir": "/tmp/out",
        }
        page._on_training_finished(result)
        assert fresh_state.training_result == "TR"
        assert fresh_state.assessment == "A"
        assert fresh_state.uncertainty == "U"
        assert fresh_state.output_dir == "/tmp/out"

    def test_stopped_early_branch_logs_message(self, page, monkeypatch):
        self._seed_finished_widgets(page)
        monkeypatch.setattr(page, "_poll_training_progress", lambda: None)
        page._on_training_finished({"stopped_early": True})
        assert "stopped early" in page._log_display.toPlainText().lower()

    def test_complete_branch_logs_message(self, page, monkeypatch):
        self._seed_finished_widgets(page)
        monkeypatch.setattr(page, "_poll_training_progress", lambda: None)
        page._on_training_finished({"stopped_early": False})
        assert "complete" in page._log_display.toPlainText().lower()

    def test_jc_params_logged_when_present(
        self, page, fresh_state, monkeypatch,
    ):
        # When state.get_params() returns a dict, the final
        # parameters line is appended to the log.  Single-seed path:
        # TrainingResult.jc_params is the surface.
        self._seed_finished_widgets(page)
        monkeypatch.setattr(page, "_poll_training_progress", lambda: None)
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100.0, "B": 200.0, "n": 0.3, "C": 0.01, "m": 0.5}
        )
        page._on_training_finished({"training_result": fresh_state.training_result})
        text = page._log_display.toPlainText()
        # Model-agnostic final-parameters line: iterates the fitted dict
        # (no hardcoded JC keys), so a ZA run no longer KeyErrors.
        assert "Final parameters" in text
        assert "A=100" in text
        assert "B=200" in text


# ============================================================================
# _on_training_error
# ============================================================================

class TestOnTrainingError:

    def _seed_error_widgets(self, page):
        _seed_method_combo(page)
        page._poll_timer = MagicMock()
        page._start_btn = QPushButton()
        page._start_btn.setEnabled(False)
        page._stop_btn = QPushButton()
        page._stop_btn.setEnabled(True)
        page._ensemble_check = QCheckBox()
        page._ensemble_check.setEnabled(False)
        page._method_combo.setEnabled(False)
        page._log_display = QPlainTextEdit()
        page._training_active = True

    def test_restores_ui_and_logs_error(self, page, monkeypatch):
        self._seed_error_widgets(page)
        shown: list = []
        # show_error is the inherited dialog method; stub to track call
        # without launching a modal.
        monkeypatch.setattr(
            page, "show_error",
            lambda title, msg: shown.append((title, msg)),
        )
        page._on_training_error("synthetic CUDA OOM")
        page._poll_timer.stop.assert_called_once()
        assert page._training_active is False
        assert page._start_btn.isEnabled() is True
        assert page._stop_btn.isEnabled() is False
        assert page._method_combo.isEnabled() is True
        assert "ERROR" in page._log_display.toPlainText()
        assert "synthetic CUDA OOM" in page._log_display.toPlainText()
        # Modal dialog surfaced too — documented "see log for details"
        # message.
        assert len(shown) == 1
        assert shown[0][0] == "Training Error"


# ============================================================================
# _format_metrics_row (static)
# ============================================================================

class TestFormatMetricsRow:

    def test_all_numeric_fields_formatted_to_4_decimals(self):
        row = {
            "epoch": "100", "phase": "2",
            "RMSE_NN": "12.3456789", "RMSE_JC": "23.4567890",
            "RMSE_PHYS": "34.5678901", "RMSE_PHYS_OFF": "45.6789012",
            "L_bound_raw": "0.123456",
            "A": "100.0", "B": "200.0", "n": "0.3", "C": "0.01", "m": "0.5",
        }
        out = TrainingConfigPage._format_metrics_row(row, max_ep=5000)
        # 4-decimal formatting pins.
        assert "12.3457" in out
        assert "23.4568" in out
        assert "34.5679" in out
        assert "45.6789" in out
        assert "0.1235" in out
        assert "100.0000" in out

    def test_missing_keys_render_as_em_dash(self):
        row = {"epoch": "10", "phase": "1"}
        out = TrainingConfigPage._format_metrics_row(row, max_ep=100)
        # Missing numeric columns surface as the em-dash placeholder.
        assert out.count("—") >= 5  # 5 losses minimum

    def test_unparseable_float_renders_as_raw_string(self):
        # The fallback `str(raw)` branch — raw value isn't float-able
        # but still renders so the line stays readable.
        row = {
            "epoch": "10", "phase": "1",
            "RMSE_NN": "not-a-number",
        }
        out = TrainingConfigPage._format_metrics_row(row, max_ep=100)
        assert "not-a-number" in out

    def test_field_ordering_pinned(self):
        # Field order is contract — downstream parsers may rely on it.
        row = {
            "epoch": "10", "phase": "2",
            "RMSE_NN": "1.0", "RMSE_JC": "2.0",
            "RMSE_PHYS": "3.0", "RMSE_PHYS_OFF": "4.0",
            "L_bound_raw": "5.0",
            "A": "100", "B": "200", "n": "0.3", "C": "0.01", "m": "0.5",
        }
        out = TrainingConfigPage._format_metrics_row(row, max_ep=100)
        # Verify the documented "RMSE_NN, RMSE_<model>, RMSE_PHYS, RMSE_OFF"
        # order — the cell labels appear in the rendered string.  The
        # constitutive-model direct-fit RMSE is displayed under a model-keyed
        # label (default abbrev "JC" -> RMSE_JC), read from the matching
        # model-keyed CSV column.
        i_nn = out.find("RMSE_NN")
        i_model = out.find("RMSE_JC")
        i_phys = out.find("RMSE_PHYS=")
        i_off = out.find("RMSE_OFF")
        i_bound = out.find("L_bound")
        assert 0 < i_nn < i_model < i_phys < i_off < i_bound

    def test_rmse_label_is_model_keyed(self):
        # The displayed RMSE label tracks the active model (the bug: it
        # stayed "RMSE_MODEL" on a ZA run).  ZA abbrev -> "RMSE_ZA" label,
        # value read from the RMSE_ZA column; "RMSE_MODEL" must not appear.
        row = {
            "epoch": "10", "phase": "2",
            "RMSE_NN": "1.0", "RMSE_ZA": "2.0",
            "RMSE_PHYS": "3.0", "RMSE_PHYS_OFF": "4.0", "L_bound_raw": "5.0",
        }
        out = TrainingConfigPage._format_metrics_row(
            row, max_ep=100, param_names=("C1", "C2", "C3", "C4", "C5", "m"),
            model_abbrev="ZA",
        )
        assert "RMSE_ZA=2.0000" in out
        assert "RMSE_MODEL" not in out
        assert "RMSE_JC" not in out

    def test_epoch_phase_in_header(self):
        row = {"epoch": "42", "phase": "3"}
        out = TrainingConfigPage._format_metrics_row(row, max_ep=100)
        assert "Epoch 42/100" in out
        assert "Phase 3" in out

    def test_param_columns_are_model_agnostic(self):
        # ZA run: param_names drives the trailing parameter columns, so the
        # row renders C1..C6/m (read from the model's CSV columns) rather
        # than the Johnson-Cook A/B/n/C/m default.
        row = {
            "epoch": "10", "phase": "2",
            "C1": "532.87", "C2": "3205.29", "C3": "0.0025",
            "C4": "0.0028", "C5": "241.98", "C6": "0.5", "m": "0.85",
        }
        names = ("C1", "C2", "C3", "C4", "C5", "C6", "m")
        out = TrainingConfigPage._format_metrics_row(row, max_ep=100, param_names=names)
        assert "C1=532.8700" in out
        assert "C6=0.5000" in out
        assert "m=0.8500" in out
        # No Johnson-Cook leakage.
        assert "A=" not in out
        assert "n=" not in out


# ============================================================================
# _build_training_config — dispatch by method
# ============================================================================

class TestBuildTrainingConfigDispatch:

    def test_simplified_method_returns_jcfitconfig(
        self, page, fresh_state,
    ):
        from dynamat.models.calibration.fit.core.fit import JCFitConfig
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        fresh_state.simplified_form_data = {}
        cfg = page._build_training_config()
        assert isinstance(cfg, JCFitConfig)

    def test_pinn_method_returns_trainingconfig(self, page, fresh_state):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {}
        # Stub _resolve_choice to avoid SPARQL on torch-name lookup.
        cfg = page._build_training_config()
        assert isinstance(cfg, TrainingConfig)


# ============================================================================
# _build_pinn_training_config
# ============================================================================

class TestBuildPinnTrainingConfig:

    def test_empty_form_returns_dataclass_defaults(self, page, fresh_state):
        # No form data → every field falls back to the documented
        # default constant.
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {}
        cfg = page._build_pinn_training_config()
        # A handful of pinned defaults from the documented contract.
        assert cfg.phase1_epochs == 500
        assert cfg.max_epochs == 5000
        assert cfg.lr_initial == pytest.approx(1e-3)
        assert cfg.seed == 42
        assert cfg.log_interval == 100

    def test_form_data_overrides_defaults(self, page, fresh_state):
        # TrainingConfig.__post_init__ enforces
        # phase1 <= phase2 < phase3 <= max_epochs, so an override of
        # max_epochs has to keep the phase boundaries consistent.
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasMaxEpochs": "10000",
            f"{DYN_NS}hasRootSeed": "99",
            f"{DYN_NS}hasLearningRateInitial": "5e-4",
            f"{DYN_NS}hasLogInterval": "50",
        }
        cfg = page._build_pinn_training_config()
        assert cfg.max_epochs == 10000
        # root_seed is what the operator authors; a single-seed run trains
        # on it directly, so seed mirrors it.
        assert cfg.root_seed == 99
        assert cfg.seed == 99
        assert cfg.lr_initial == pytest.approx(5e-4)
        assert cfg.log_interval == 50

    def test_collocation_point_counts_are_threaded(self, page, fresh_state):
        """Both point counts reach the TrainingConfig as ints."""
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasOnTrajectoryNPoints": "120000",
            f"{DYN_NS}hasOffTrajectoryNPoints": "25000",
        }
        cfg = page._build_pinn_training_config()
        assert cfg.on_trajectory_n_points == 120_000
        assert cfg.off_trajectory_n_points == 25_000

    def test_point_count_default_matches_the_config(self, page, fresh_state):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {}
        cfg = page._build_pinn_training_config()
        assert cfg.on_trajectory_n_points == TrainingConfig().on_trajectory_n_points

    def test_collocation_resample_intervals_are_threaded(
        self, page, fresh_state,
    ):
        """Both resample intervals reach the TrainingConfig.

        Regression: the two fields render on the ontology-driven
        Collocation form group and ``_run_folder_loader`` already mapped
        them back on reload, but ``_build_pinn_training_config`` never
        read them -- so a user-set interval was silently discarded and
        every run trained at the dataclass default of 0 (fixed
        collocation).  Write-broken / read-wired round trip.
        """
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasOnTrajectoryResampleInterval": "100",
            f"{DYN_NS}hasOffTrajectoryResampleInterval": "250",
        }
        cfg = page._build_pinn_training_config()
        assert cfg.on_trajectory_resample_interval == 100
        assert cfg.off_trajectory_resample_interval == 250

    def test_collocation_resample_intervals_default_to_fixed(
        self, page, fresh_state,
    ):
        """Absent form data keeps the documented 0 (= fixed at init)."""
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {}
        cfg = page._build_pinn_training_config()
        assert cfg.on_trajectory_resample_interval == 0
        assert cfg.off_trajectory_resample_interval == 0

    def test_tuple_csv_parser_parses_comma_separated_ints(
        self, page, fresh_state,
    ):
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasBranchDims": "32, 64, 128",
        }
        cfg = page._build_pinn_training_config()
        assert cfg.branch_dims == (32, 64, 128)

    def test_anchor_branches_is_threaded(self, page, fresh_state):
        """``hasAnchorBranches`` reaches the config.

        Pins the forward half of the round trip so the
        resample-interval failure mode (field renders, writer records,
        builder never reads) cannot recur for anchoring.  The checkbox
        widget delivers a real bool.
        """
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasAnchorBranches": True,
        }
        cfg = page._build_pinn_training_config()
        assert cfg.anchor_branches is True

    def test_anchor_branches_defaults_off(self, page, fresh_state):
        """Absent form data keeps the legacy behaviour (off)."""
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {}
        cfg = page._build_pinn_training_config()
        assert cfg.anchor_branches is False

    def test_elastic_cap_training_is_threaded(self, page, fresh_state):
        """``hasElasticCapTraining`` reaches the config; absent stays off."""
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasElasticCapTraining": True,
        }
        cfg = page._build_pinn_training_config()
        assert cfg.elastic_cap_training is True
        fresh_state.pinn_form_data = {}
        assert page._build_pinn_training_config().elastic_cap_training is False

    def test_fixed_params_are_threaded(self, page, fresh_state):
        """``hasFixedParameters`` string parses into the config dict."""
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasFixedParameters": "A=575; m = 1.0",
        }
        cfg = page._build_pinn_training_config()
        assert cfg.fixed_params == {"A": 575.0, "m": 1.0}

    def test_fixed_params_default_and_malformed_fall_back(
        self, page, fresh_state,
    ):
        """Absent → None (all trainable); malformed → None with warning."""
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {}
        assert page._build_pinn_training_config().fixed_params is None
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasFixedParameters": "A:575",
        }
        assert page._build_pinn_training_config().fixed_params is None

    def test_tuple_csv_parser_falls_back_on_bad_input(
        self, page, fresh_state,
    ):
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasBranchDims": "not-a-tuple",
        }
        cfg = page._build_pinn_training_config()
        # Falls back to the documented (16, 16) default.
        assert cfg.branch_dims == (16, 16)

    def test_dtype_coercion_safe_on_garbage(self, page, fresh_state):
        # Bad numeric input falls back to the default, not raises.
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {
            f"{DYN_NS}hasMaxEpochs": "abc",
            f"{DYN_NS}hasLearningRateInitial": "not-a-float",
        }
        cfg = page._build_pinn_training_config()
        assert cfg.max_epochs == 5000  # default
        assert cfg.lr_initial == pytest.approx(1e-3)  # default


# ============================================================================
# _build_simplified_fit_config
# ============================================================================

class TestBuildSimplifiedFitConfig:

    def test_empty_form_returns_defaults(self, page, fresh_state):
        from dynamat.models.calibration.fit.core.fit import JCFitConfig
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        fresh_state.simplified_form_data = {}
        cfg = page._build_simplified_fit_config()
        assert isinstance(cfg, JCFitConfig)
        assert cfg.method == "trf"
        assert cfg.ftol == pytest.approx(1e-8)
        assert cfg.xtol == pytest.approx(1e-8)
        assert cfg.gtol == pytest.approx(1e-8)
        assert cfg.max_nfev is None

    def test_form_data_overrides_method_and_tols(self, page, fresh_state):
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        fresh_state.simplified_form_data = {
            f"{DYN_NS}hasOptimizerMethod": "dogbox",
            f"{DYN_NS}hasFTol": "1e-10",
            f"{DYN_NS}hasMaxFunctionEvaluations": "500",
        }
        cfg = page._build_simplified_fit_config()
        assert cfg.method == "dogbox"
        assert cfg.ftol == pytest.approx(1e-10)
        assert cfg.max_nfev == 500

    def test_max_nfev_blank_is_none(self, page, fresh_state):
        # The "blank ↔ None" mapping is the documented contract for
        # the unlimited-iterations branch.
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        fresh_state.simplified_form_data = {
            f"{DYN_NS}hasMaxFunctionEvaluations": "",
        }
        cfg = page._build_simplified_fit_config()
        assert cfg.max_nfev is None

    def test_optimizer_uri_resolves_to_scipy_token(self, page, fresh_state):
        # Option B: the dropdown now yields a dyn:OptimizerMethod
        # individual URI; _resolve_backend_name maps it through
        # dyn:hasTorchName to the scipy method string scipy expects.
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        fresh_state.simplified_form_data = {
            f"{DYN_NS}hasOptimizerMethod": "dyn:OptimizerMethod_Dogbox",
        }
        cfg = page._build_simplified_fit_config()
        assert cfg.method == "dogbox"

    def test_optimizer_full_uri_resolves(self, page, fresh_state):
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        fresh_state.simplified_form_data = {
            f"{DYN_NS}hasOptimizerMethod":
                f"{DYN_NS}OptimizerMethod_TRF",
        }
        cfg = page._build_simplified_fit_config()
        assert cfg.method == "trf"


# ============================================================================
# nextId routing (method-conditional evaluation flow)
# ============================================================================

class TestNextIdRouting:

    def test_simplified_routes_to_fit_summary(self, page, fresh_state):
        fresh_state.method_uri = METHOD_SIMPLIFIED_FIT
        assert page.nextId() == PAGE_FIT_SUMMARY

    def test_pinn_does_not_route_to_fit(self, page, fresh_state):
        # PINN keeps the default sequential flow (super().nextId()); the
        # one thing we must guarantee is it never lands on the JCFit page.
        fresh_state.method_uri = METHOD_PINN
        assert page.nextId() != PAGE_FIT_SUMMARY


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_blocks_when_training_active(self, page, monkeypatch):
        page._training_active = True
        monkeypatch.setattr(page, "_save_active_form", lambda: None)
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        assert page.validatePage() is False
        assert warnings[0][0] == "Training Active"

    def test_blocks_when_no_result(self, page, fresh_state, monkeypatch):
        # training_active False, but no training_result → block.
        page._training_active = False
        assert fresh_state.training_result is None
        monkeypatch.setattr(page, "_save_active_form", lambda: None)
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        assert page.validatePage() is False
        assert warnings[0][0] == "No Results"

    def test_passes_when_result_present(self, page, fresh_state, monkeypatch):
        page._training_active = False
        fresh_state.training_result = SimpleNamespace()  # truthy
        saved: list = []
        monkeypatch.setattr(
            page, "_save_active_form", lambda: saved.append("saved"),
        )
        assert page.validatePage() is True
        assert saved == ["saved"]


# ============================================================================
# cleanupPage
# ============================================================================

class TestCleanupPage:

    def test_saves_form_on_back(self, page, monkeypatch):
        saved: list = []
        monkeypatch.setattr(
            page, "_save_active_form", lambda: saved.append("saved"),
        )
        page.cleanupPage()
        assert saved == ["saved"]


# ============================================================================
# _on_model_changed — model-family selection (orthogonal to method)
# ============================================================================

class TestOnModelChanged:

    def test_persists_family_to_state(self, page, fresh_state):
        _seed_method_combo(page)
        page._model_combo.setCurrentIndex(1)  # Zerilli-Armstrong
        page._on_model_changed(1)
        assert fresh_state.model_family == "zerilli_armstrong"

    def test_rebinds_mismatched_dataset_in_place(self, page, fresh_state, monkeypatch):
        from types import SimpleNamespace
        _seed_method_combo(page)
        # Dataset previously loaded as johnson_cook — switching to ZA
        # rebinds the model/bounds in place (no Page-2 re-load).  Stub the
        # loader so the rebind succeeds and stamps the new model.
        ds = SimpleNamespace(model=SimpleNamespace(family="johnson_cook"))
        fresh_state.dataset = ds

        def fake_rebind(dataset, family, *a, **k):
            dataset.model = SimpleNamespace(
                family=family, display_name="Zerilli-Armstrong (FCC)")
            return dataset

        monkeypatch.setattr(
            "dynamat.ontology.query.CalibrationExperimentLoader.rebind_model",
            lambda self, dataset, family, *a, **k: fake_rebind(dataset, family),
        )
        monkeypatch.setattr(page, "set_status", lambda *a, **k: None)
        page._model_combo.setCurrentIndex(1)  # Zerilli-Armstrong
        page._on_model_changed(1)
        assert fresh_state.dataset is ds
        assert fresh_state.dataset.model.family == "zerilli_armstrong"

    def test_invalidates_when_rebind_fails(self, page, fresh_state, monkeypatch):
        from types import SimpleNamespace
        _seed_method_combo(page)
        # If the new family's bounds can't be resolved for this material
        # (e.g. missing dyn:hasCrystalStructure), fall back to invalidation
        # so the user re-loads on Page 2 and sees the loader's own error.
        fresh_state.dataset = SimpleNamespace(
            model=SimpleNamespace(family="johnson_cook"))

        def boom(self, dataset, family, *a, **k):
            raise ValueError("no crystal structure")

        monkeypatch.setattr(
            "dynamat.ontology.query.CalibrationExperimentLoader.rebind_model",
            boom,
        )
        monkeypatch.setattr(page, "set_status", lambda *a, **k: None)
        page._model_combo.setCurrentIndex(1)  # Zerilli-Armstrong
        page._on_model_changed(1)
        assert fresh_state.dataset is None

    def test_keeps_matching_dataset(self, page, fresh_state, monkeypatch):
        from types import SimpleNamespace
        _seed_method_combo(page)
        ds = SimpleNamespace(model=SimpleNamespace(family="johnson_cook"))
        fresh_state.dataset = ds
        monkeypatch.setattr(page, "set_status", lambda *a, **k: None)
        page._model_combo.setCurrentIndex(0)  # Johnson-Cook (unchanged)
        page._on_model_changed(0)
        assert fresh_state.dataset is ds


# ============================================================================
# initializePage
# ============================================================================

class TestInitializePage:

    def test_restores_model_combo_selection(self, page, fresh_state, monkeypatch):
        page._initialized = True
        _seed_method_combo(page, METHOD_PINN)
        page._ensemble_check = QCheckBox()
        page._seed_spinner = QSpinBox()
        page._seed_spinner.setRange(3, 20)
        monkeypatch.setattr(page, "_restore_active_form", lambda: None)
        fresh_state.model_family = "zerilli_armstrong"

        page.initializePage()
        assert page._model_combo.currentData() == "zerilli_armstrong"

    def test_restores_method_combo_selection(self, page, fresh_state, monkeypatch):
        # Force _setup_ui so the widgets exist.  initializePage's
        # super() call runs the BaseWizardPage template which builds
        # the page lazily.  We bypass by setting _initialized=True and
        # stubbing the widgets we care about.
        page._initialized = True  # skip BaseWizardPage template
        _seed_method_combo(page, METHOD_PINN)
        page._ensemble_check = QCheckBox()
        page._seed_spinner = QSpinBox()
        page._seed_spinner.setRange(3, 20)

        monkeypatch.setattr(page, "_restore_active_form", lambda: None)
        fresh_state.method_uri = METHOD_SIMPLIFIED_FIT

        page.initializePage()
        assert page._method_combo.currentData() == METHOD_SIMPLIFIED_FIT

    def test_restores_ensemble_state(self, page, fresh_state, monkeypatch):
        page._initialized = True
        _seed_method_combo(page, METHOD_PINN)
        restored: list[bool] = []
        monkeypatch.setattr(
            page, "_restore_active_form", lambda: restored.append(True),
        )

        fresh_state.ensemble_enabled = True
        fresh_state.ensemble_size = 12

        page.initializePage()
        # The ensemble shape rides in pinn_form_data as of 2026-08-06, so
        # replaying the form IS restoring it; the page pushes nothing into
        # widgets of its own any more.
        assert restored == [True]
        assert fresh_state.ensemble_enabled is True
        assert fresh_state.ensemble_size == 12

    def test_no_method_uri_leaves_combo_unchanged(
        self, page, fresh_state, monkeypatch,
    ):
        page._initialized = True
        _seed_method_combo(page, METHOD_PINN)
        page._ensemble_check = QCheckBox()
        page._seed_spinner = QSpinBox()
        page._seed_spinner.setRange(3, 20)
        monkeypatch.setattr(page, "_restore_active_form", lambda: None)
        # state.method_uri is None (dataclass default).
        page.initializePage()
        # Combo selection stays at the construction default (idx 0).
        assert page._method_combo.currentIndex() == 0


# ============================================================================
# Input Domain seeding vs a Fork's restored values
# ============================================================================

class TestInputDomainSeeding:
    """``_seed_input_domain_defaults`` must never clobber restored values.

    Regression for the Fork path: the seeder runs from ``initializePage``,
    i.e. BEFORE the page is shown, and ``FormManager.get_form_data``
    filters by widget visibility — on an unshown form it returns ``{}``.
    Judging "is this field empty?" from that read made every field look
    blank, so a Fork of a run with an authored rate box (200-5000 /s) came
    up showing the dataset-derived defaults instead.  Verified live against
    JCPINN_SS316_004: ``get_form_data()`` returned 0 keys where
    ``get_form_data(ignore_visibility=True)`` returned 42.
    """

    RATE_MIN = f"{DYN_NS}hasRateBoxMinimum"
    RATE_MAX = f"{DYN_NS}hasRateBoxMaximum"
    EPS_MIN = f"{DYN_NS}hasStrainBoxMinimum"

    class _Dataset:
        def suggested_input_domain(self):
            return {"eps": (0.002, 0.41), "rate": (964.672, 4743.48),
                    "tstar": (6.4e-05, 0.0799)}

    def _page(self, page, fresh_state, restored=None, widget_data=None):
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.dataset = self._Dataset()
        fresh_state.pinn_form_data = restored
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = widget_data or {}
        page._pinn_form = MagicMock()
        return page

    def test_forked_rate_box_is_not_overwritten(self, page, fresh_state):
        # The reported bug: a Fork restored 200-5000 and the seeder replaced
        # it with the derived envelope.
        restored = {self.RATE_MIN: 200.0, self.RATE_MAX: 5000.0}
        self._page(page, fresh_state, restored=restored)

        page._seed_input_domain_defaults()

        sent = page._pinn_builder.set_form_data.call_args[0][1]
        assert self.RATE_MIN not in sent
        assert self.RATE_MAX not in sent
        assert fresh_state.pinn_form_data[self.RATE_MIN] == 200.0
        assert fresh_state.pinn_form_data[self.RATE_MAX] == 5000.0

    def test_unrestored_edges_are_still_seeded(self, page, fresh_state):
        # A partial Fork (rate authored, strain not) seeds only the gaps.
        self._page(page, fresh_state, restored={self.RATE_MIN: 200.0})

        page._seed_input_domain_defaults()

        sent = page._pinn_builder.set_form_data.call_args[0][1]
        assert self.RATE_MIN not in sent
        assert self.EPS_MIN in sent

    def test_all_six_seeded_on_a_fresh_run(self, page, fresh_state):
        self._page(page, fresh_state, restored=None)

        page._seed_input_domain_defaults()

        sent = page._pinn_builder.set_form_data.call_args[0][1]
        assert len(sent) == 6
        assert sent[self.RATE_MIN] == "964.672"

    def test_seed_merges_into_state_rather_than_replacing_it(
        self, page, fresh_state,
    ):
        # Other restored hyperparameters must survive the seed write-back.
        restored = {self.RATE_MIN: 200.0, f"{DYN_NS}hasMaxEpochs": 20000}
        self._page(page, fresh_state, restored=restored)

        page._seed_input_domain_defaults()

        assert fresh_state.pinn_form_data[f"{DYN_NS}hasMaxEpochs"] == 20000
        assert fresh_state.pinn_form_data[self.RATE_MIN] == 200.0

    def test_widget_values_count_as_authored(self, page, fresh_state):
        # Typed this session, not yet saved to state.
        self._page(page, fresh_state, restored=None,
                   widget_data={self.RATE_MIN: "300"})

        page._seed_input_domain_defaults()

        sent = page._pinn_builder.set_form_data.call_args[0][1]
        assert self.RATE_MIN not in sent

    def test_blank_widget_value_does_not_count_as_authored(
        self, page, fresh_state,
    ):
        self._page(page, fresh_state, restored=None,
                   widget_data={self.RATE_MIN: "   "})

        page._seed_input_domain_defaults()

        sent = page._pinn_builder.set_form_data.call_args[0][1]
        assert self.RATE_MIN in sent

    def test_no_dataset_is_a_no_op(self, page, fresh_state):
        self._page(page, fresh_state, restored=None)
        fresh_state.dataset = None

        page._seed_input_domain_defaults()

        page._pinn_builder.set_form_data.assert_not_called()


class TestSaveActiveFormDoesNotWipeRestoredState:
    """An empty read must not replace restored hyperparameters.

    ``_on_method_changed`` fires from ``initializePage`` whenever the
    restored method differs from the combo's index, and it calls
    ``_save_active_form`` before the page is shown.  A visibility-filtered
    read there returns ``{}``; writing that over a Fork's restored dict
    loses every hyperparameter.
    """

    def test_empty_read_keeps_existing_pinn_state(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {"restored": 1}
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = {}
        page._pinn_form = MagicMock()

        page._save_active_form()

        assert fresh_state.pinn_form_data == {"restored": 1}

    def test_empty_read_keeps_existing_simplified_state(
        self, page, fresh_state,
    ):
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        fresh_state.simplified_form_data = {"restored": 2}
        page._pinn_builder = MagicMock()
        page._pinn_form = MagicMock()
        page._simplified_builder = MagicMock()
        page._simplified_builder.get_form_data.return_value = {}
        page._simplified_form = MagicMock()

        page._save_active_form()

        assert fresh_state.simplified_form_data == {"restored": 2}

    def test_non_empty_read_still_replaces(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        fresh_state.pinn_form_data = {"old": 1}
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = {"new": 2}
        page._pinn_form = MagicMock()

        page._save_active_form()

        assert fresh_state.pinn_form_data == {"new": 2}

    def test_empty_read_on_empty_state_is_still_written(
        self, page, fresh_state,
    ):
        # Nothing to protect — the empty dict is the honest answer.
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = {}
        page._pinn_form = MagicMock()

        page._save_active_form()

        assert fresh_state.pinn_form_data == {}

    def test_reads_ignore_visibility(self, page, fresh_state):
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = {"x": 1}
        page._pinn_form = MagicMock()

        page._save_active_form()

        page._pinn_builder.get_form_data.assert_called_once_with(
            page._pinn_form, ignore_visibility=True,
        )

    def test_builder_without_the_keyword_still_works(self, page, fresh_state):
        # _read_form falls back for a FormManager predating the kwarg.
        _seed_method_combo(page, METHOD_PINN)
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.side_effect = [
            TypeError("unexpected keyword"), {"x": 1},
        ]
        page._pinn_form = MagicMock()

        page._save_active_form()

        assert fresh_state.pinn_form_data == {"x": 1}


class TestReadFormDropsRuleHiddenFields:
    """Regression: a single-seed run saved the hidden campaign fields.

    ``_read_form`` reads with ``ignore_visibility=True`` because the page
    may not be on screen yet.  That used to include every field,
    including the campaign size / discard flag ``gui:calibration_c002``
    hides in single-seed mode, so the export carried fields the form
    hides and the save gate rejected the run (the
    ``gui:calibration_c001`` findings on the data tree).  The read now
    drops a field a rule hid while still reading an off-screen form.
    """

    _SIZE = f"{DYN_NS}hasEnsembleMemberCount"
    _DISCARD = f"{DYN_NS}hasDiscardFailingMembers"
    _STOP = f"{DYN_NS}hasStopAtPhase1Swap"
    _ENABLED = f"{DYN_NS}hasEnsembleEnabled"
    _SEED = f"{DYN_NS}hasRootSeed"

    @pytest.fixture
    def pinn_form(self, qtbot, ontology_manager):
        from dynamat.gui.builders.ontology_form_builder import OntologyFormBuilder

        builder = OntologyFormBuilder(ontology_manager)
        form = builder.build_form(f"{DYN_NS}PINNHyperparameterConfig")
        qtbot.addWidget(form)                 # built, never shown
        builder.set_form_data(form, {self._SIZE: 7, self._SEED: 11})
        return builder, form

    def test_single_seed_read_leaves_out_the_hidden_campaign_fields(self, pinn_form):
        builder, form = pinn_form
        assert not form.form_fields[self._SEED].widget.isVisible()   # off screen
        data = TrainingConfigPage._read_form(builder, form)
        assert data[self._SEED] == 11
        assert self._SIZE not in data and self._DISCARD not in data
        assert self._STOP not in data

    @pytest.mark.parametrize("prop", [
        "hasPhase1ThermalRatioLimit", "hasCleanProbeStrainCount",
        "hasCleanProbeRateCount", "hasCleanProbeStrainFloor",
        "hasCleanMonotoneTolerance", "hasCleanMinimumRateSpread",
        "hasCleanSpreadStrain",
    ])
    def test_recorded_selection_rules_never_render(self, pinn_form, prop):
        _builder, form = pinn_form
        assert f"{DYN_NS}{prop}" not in form.form_fields

    def test_campaign_read_keeps_them(self, pinn_form):
        builder, form = pinn_form
        form.form_fields[self._ENABLED].widget.setChecked(True)
        data = TrainingConfigPage._read_form(builder, form)
        assert data[self._SIZE] == 7


# ============================================================================
# A method switch saves the form it LEAVES, not the one it arrives at
# ============================================================================

class TestMethodSwitchSavesTheFormBeingLeft:
    """Regression: forking a SimplifiedFit run lost every hyperparameter.

    ``currentIndexChanged`` fires *after* the combo has moved, so asking
    the combo "which form is active?" inside ``_on_method_changed``
    names the method being switched **to**.  Saving that form wrote its
    ontology ``gui:hasDefaultValue`` defaults over the state slot the
    Fork had just populated — and the guard in ``_save_form_for_method``
    does not catch it, because a defaults-filled read is not empty.

    Only SimplifiedFit was visibly affected: ``initializePage`` restores
    the combo from ``state.method_uri``, which moves it (and fires the
    signal) for a SimplifiedFit run and leaves it alone for a PINN one.
    """

    def _stack(self, page):
        page._form_stack = QStackedWidget()
        page._form_stack.addWidget(QWidget())
        page._form_stack.addWidget(QWidget())

    def test_switch_to_simplified_keeps_the_forked_simplified_state(
        self, page, fresh_state,
    ):
        _seed_method_combo(page, METHOD_PINN)
        self._stack(page)
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = {"pinn": "edited"}
        page._pinn_form = MagicMock()
        page._simplified_builder = MagicMock()
        # What a freshly built SimplifiedFit form reads back: defaults.
        page._simplified_builder.get_form_data.return_value = {
            f"{DYN_NS}hasResampleCount": 200,
        }
        page._simplified_form = MagicMock()
        fresh_state.simplified_form_data = {
            f"{DYN_NS}hasResampleCount": 500,
            f"{DYN_NS}hasFixedParameters": "m=1.0",
        }

        # Qt moves the combo first, then emits.
        page._method_combo.setCurrentIndex(1)
        page._on_method_changed(1)

        # The forked values survived and were pushed into the widgets.
        assert fresh_state.simplified_form_data == {
            f"{DYN_NS}hasResampleCount": 500,
            f"{DYN_NS}hasFixedParameters": "m=1.0",
        }
        page._simplified_builder.set_form_data.assert_called_once_with(
            page._simplified_form, fresh_state.simplified_form_data,
        )
        # The form actually being left is the one that got saved.
        assert fresh_state.pinn_form_data == {"pinn": "edited"}
        assert page._active_method_uri == METHOD_SIMPLIFIED_FIT

    def test_switch_back_to_pinn_saves_the_simplified_form(
        self, page, fresh_state,
    ):
        _seed_method_combo(page, METHOD_SIMPLIFIED_FIT)
        page._active_method_uri = METHOD_SIMPLIFIED_FIT
        self._stack(page)
        page._pinn_builder = MagicMock()
        page._pinn_builder.get_form_data.return_value = {"pinn": "defaults"}
        page._pinn_form = MagicMock()
        page._simplified_builder = MagicMock()
        page._simplified_builder.get_form_data.return_value = {"fit": "edited"}
        page._simplified_form = MagicMock()
        fresh_state.pinn_form_data = {"pinn": "forked"}

        page._method_combo.setCurrentIndex(0)
        page._on_method_changed(0)

        assert fresh_state.simplified_form_data == {"fit": "edited"}
        assert fresh_state.pinn_form_data == {"pinn": "forked"}
        assert page._active_method_uri == METHOD_PINN

    def test_forked_fit_hyperparameters_survive_initialize_page(
        self, qtbot, ontology_manager,
    ):
        """End-to-end over the real ontology forms + real signal wiring.

        Builds the page for real (both hyperparameter forms from the
        T-Box, combo signal connected) and replays what Fork does:
        ``state.method_uri`` + ``simplified_form_data`` come from the
        parent run's activity TTL, then the wizard shows the page.  The
        values must reach the widgets, not the T-Box defaults.
        """
        state = CalibrationState()
        state.method_uri = METHOD_SIMPLIFIED_FIT
        state.workflow_mode = "fork"
        forked = {
            f"{DYN_NS}hasOptimizerMethod":
                f"{DYN_NS}OptimizerMethod_TRF",
            f"{DYN_NS}hasFTol": 0.0001,
            f"{DYN_NS}hasXTol": 0.0001,
            f"{DYN_NS}hasGTol": 0.0001,
            f"{DYN_NS}hasMaxFunctionEvaluations": 10000,
            f"{DYN_NS}hasFixedParameters": "m=1.0",
            f"{DYN_NS}hasEnsembleMode": f"{DYN_NS}EnsembleMode_Bootstrap",
            f"{DYN_NS}hasResampleCount": 200,
            f"{DYN_NS}hasResampleSeed": 42,
        }
        state.simplified_form_data = dict(forked)

        p = TrainingConfigPage(state=state, ontology_manager=ontology_manager)
        qtbot.addWidget(p)
        p.initializePage()

        assert p._method_combo.currentData() == METHOD_SIMPLIFIED_FIT
        # State kept, widgets populated, and the built config matches the
        # parent run rather than JCFitConfig's defaults.
        assert state.simplified_form_data == forked
        assert p._read_form(p._simplified_builder, p._simplified_form) == forked
        cfg = p._build_simplified_fit_config()
        assert cfg.method == "trf"
        assert cfg.ftol == 0.0001
        assert cfg.max_nfev == 10000
        assert cfg.fixed_params == {"m": 1.0}
        assert cfg.ensemble_mode == "bootstrap"
        assert cfg.n_members == 200
        assert cfg.seed == 42


# ============================================================================
# The bounds card's span, asked before training (2026-12-27)
# ============================================================================

class TestBoundsCardPrompt:
    """Tests past the bounds card's derivation span: re-derive (recommended) or continue."""

    WARNING = ("The tests' strain rate reaches 448 /s, below the 964.7-4743 /s "
               "the bounds card was derived over.")

    @pytest.fixture
    def prompt(self, page, monkeypatch):
        from PyQt6.QtWidgets import QMessageBox

        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            bounds_span,
        )

        card = SimpleNamespace(card_uri=f"{DYN_NS}JCBOUNDS_SS316_001_Card")
        warnings = [self.WARNING]
        monkeypatch.setattr(bounds_span, "bounds_card_of", lambda dataset: card)
        monkeypatch.setattr(bounds_span, "bounds_span_warnings", lambda dataset, c: warnings)
        main_window = MagicMock()
        monkeypatch.setattr(page, "wizard", lambda: SimpleNamespace(main_window=main_window))
        shown = []

        def click(label):
            def exec_(box):
                shown.append(box)
                buttons = {b.text(): b for b in box.buttons()}
                monkeypatch.setattr(box, "clickedButton", lambda: buttons.get(label))
                return 0
            monkeypatch.setattr(QMessageBox, "exec", exec_)
            return page._bounds_card_fits_the_tests()

        return SimpleNamespace(click=click, card=card, warnings=warnings,
                               main_window=main_window, shown=shown)

    def test_within_the_span_trains_without_asking(self, prompt):
        prompt.warnings.clear()
        assert prompt.click("Continue with this card") is True
        assert prompt.shown == []

    def test_rederive_is_recommended_and_does_not_train(self, prompt, fresh_state):
        fresh_state.material_uri, fresh_state.material_name = f"{DYN_NS}SS316", "SS316"
        fresh_state.excluded_test_uris = [f"{DYN_NS}T1"]
        assert prompt.click("Re-derive bounds on these tests (recommended)") is False
        (box,) = prompt.shown
        assert box.defaultButton().text().startswith("Re-derive")
        assert self.WARNING in box.text() and "JCBOUNDS_SS316_001_Card" in box.text()
        selection, card = prompt.main_window.open_bounds_derivation.call_args.args
        assert card is prompt.card
        assert selection.material_uri == f"{DYN_NS}SS316"
        assert selection.excluded_test_uris == [f"{DYN_NS}T1"]

    def test_continue_trains_with_the_card(self, prompt, caplog):
        assert prompt.click("Continue with this card") is True
        prompt.main_window.open_bounds_derivation.assert_not_called()
        assert "past its derivation span" in caplog.text

    def test_cancel_neither_trains_nor_derives(self, prompt):
        assert prompt.click("Cancel") is False
        prompt.main_window.open_bounds_derivation.assert_not_called()


class TestCampaignRowText:
    """The per-member log block's headline for each campaign status."""

    def test_phase1_discard_has_its_own_headline(self):
        text = TrainingConfigPage._campaign_row_text({
            "seed": 43, "status": "phase1_discarded",
            "detail": "Phase-1 check: temperature branch rose 77.2x",
        })
        assert "DISCARDED AT PHASE 1 — seed 43" in text
        assert "FAILED" not in text
        assert "77.2x" in text

    def test_exported_member_shows_its_phase1_warning(self):
        text = TrainingConfigPage._campaign_row_text({
            "seed": 44, "status": "exported", "run_name": "JCPINN_X_001",
            "surface_gate_passed": 0.0,
            "detail": "Phase-1 check: ...; trained on (Discard Gate Failures is off)",
        })
        assert "SUCCESS — seed 44 exported as JCPINN_X_001" in text
        assert "trained on" in text
