"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.calibration_wizard.

``CalibrationWizard`` is the QWizard composer for the 12-page
Strength-Model calibration workflow — PAGE_LAUNCHER at 0 plus the original
eleven pages shifted +1, with the historical PAGE_SURFACES slot now
at 8 left vacant (consolidated into PAGE_RESIDUAL_OVERLAY before the
launcher insertion).  Tests stub each page class with a lightweight
QWizardPage subclass so the heavyweight page UI constructions never
run.

Validates that:
- Construction wires the ontology_manager, lazily loads a
  ``QUDTManager`` when none is supplied (or falls back to None on
  load failure), instantiates ``CalibrationState``.
- Window title + style + minimum size match the documented values.
- ``_create_pages`` registers all 11 page IDs through ``setPage``
  in the documented constants order, leaving ID 7 vacant.
- Each registered page receives the wizard's shared state + the
  ontology / qudt managers + the wizard as Qt parent.
- The 11 named page attributes are exposed on the wizard.
- ``_on_wizard_finished`` Accepted path emits
  ``calibration_completed`` with the exported file path when
  present; defers the restart via ``QTimer.singleShot``;
  Rejected path emits ``calibration_cancelled`` and schedules the
  same deferred restart (Cancel lands on a blank launcher).
- ``_on_page_changed`` logs the documented page-name mapping
  (smoke test — no signal contract).
- ``reset_calibration`` opens a confirmation dialog when EITHER
  a dataset OR a training result is present; skips the dialog
  otherwise.
- ``_restart_for_new_calibration`` replaces the state instance,
  tears down + rebuilds every page (fresh instances, blank forms,
  stop_background_work honoured), and lands on the launcher.
- ``confirm_discard_unexported`` is a no-op when nothing is at risk
  (no session run / a loaded run / an already-exported run), and
  otherwise prompts with the trainer's temp output directory named,
  returning the user's choice.
- ``reject`` (Cancel / Esc / window close) honours that guard: it
  suppresses the ``finished`` signal when the user stays and lets
  ``QWizard.reject`` through when they discard.
- ``get_current_user`` / ``log_message`` delegate to the
  main_window when present and fall back otherwise.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox, QWizard, QWizardPage

from dynamat.gui.widgets.analysis.strength_model_calibration import (
    calibration_wizard as wizard_mod,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.calibration_wizard import (
    CalibrationWizard,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    PAGE_LAUNCHER,
    PAGE_DQV_SETUP, PAGE_DATASET_EXPLORATION, PAGE_TRAINING_CONFIG,
    PAGE_EVALUATION, PAGE_MODEL_ASSESSOR, PAGE_RESIDUAL_OVERLAY,
    PAGE_MODEL_BROWSER, PAGE_BRANCH_DECOMPOSITION, PAGE_MANIFOLD_PROBES,
    PAGE_OOD_SURFACES,
    PAGE_FORWARD_PREDICTIONS, PAGE_FORWARD_VALIDATION, PAGE_EXPORT,
    PAGE_FIT_SUMMARY, PAGE_FIT_ASSESSMENT,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# Stub page — minimal QWizardPage mirror of the calibration page constructor
# ============================================================================

class _StubPage(QWizardPage):
    def __init__(self, state, ontology_manager, qudt_manager, parent=None, **kwargs):
        # kwargs absorbs CalibrationLauncherPage's extra ``query_fn`` so
        # one stub class covers both signatures.
        super().__init__(parent)
        self.state = state
        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.extra_kwargs = kwargs


def _stub_message_box(monkeypatch, role) -> None:
    """Make the next ``QMessageBox.exec`` resolve to the button with ``role``.

    ``confirm_discard_unexported`` builds a two-button box and branches
    on identity of the clicked button, so the stub keeps the real
    ``QMessageBox`` (buttons and roles are genuinely registered) and only
    replaces the blocking ``exec`` + the ``clickedButton`` lookup.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Active patcher.
    role : QMessageBox.ButtonRole
        Role of the button the simulated user clicks.
    """
    def _clicked(self):
        for btn in self.buttons():
            if self.buttonRole(btn) == role:
                return btn
        return None

    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", _clicked)


_PAGE_CLASS_NAMES = (
    "CalibrationLauncherPage",
    "DQVSetupPage", "DatasetExplorationPage", "TrainingConfigPage",
    "EvaluationPage", "ModelAssessorPage", "ResidualOverlayPage",
    "ModelBrowserPage", "BranchDecompositionPage", "ManifoldProbesPage",
    "OODSurfacesPage",
    "ForwardPredictionsPage", "ForwardValidationPage", "ExportPage",
    "FitSummaryPage", "FitAssessmentPage",
)


@pytest.fixture
def patch_pages(monkeypatch):
    """Replace every imported page class with `_StubPage` on the wizard module."""
    for name in _PAGE_CLASS_NAMES:
        monkeypatch.setattr(wizard_mod, name, _StubPage)


@pytest.fixture
def wizard(qtbot, patch_pages, ontology_manager, qudt_manager):
    w = CalibrationWizard(
        ontology_manager=ontology_manager,
        qudt_manager=qudt_manager,
    )
    qtbot.addWidget(w)
    return w


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_window_title(self, wizard):
        assert wizard.windowTitle() == "Strength-Model Calibration Wizard"

    def test_wizard_style(self, wizard):
        assert wizard.wizardStyle() == QWizard.WizardStyle.ModernStyle

    def test_no_fixed_minimum_size(self, wizard):
        """The wizard imposes no hard minimum of its own.

        It is embedded in the main window, which fits itself to the
        screen; a fixed logical-px minimum here outgrew a 1280x720
        logical screen (1920x1080 at UI scale 1.5) and pushed the
        Back / Next row off the bottom edge.  Pages scroll instead, so
        whatever minimum QWizard derives from its own chrome must leave
        room on a small (1024x600 logical) screen.
        """
        assert wizard.minimumWidth() < 1024
        assert wizard.minimumHeight() < 600

    def test_state_is_calibration_state(self, wizard):
        assert isinstance(wizard.state, CalibrationState)

    def test_ontology_manager_attached(self, wizard, ontology_manager):
        assert wizard.ontology_manager is ontology_manager

    def test_qudt_manager_explicit_pass_through(self, wizard, qudt_manager):
        assert wizard.qudt_manager is qudt_manager

    def test_qudt_manager_lazy_load_when_none(
        self, qtbot, patch_pages, ontology_manager,
    ):
        w = CalibrationWizard(
            ontology_manager=ontology_manager, qudt_manager=None,
        )
        qtbot.addWidget(w)
        assert w.qudt_manager is not None

    def test_qudt_manager_falls_back_to_none_on_load_failure(
        self, qtbot, patch_pages, ontology_manager, monkeypatch,
    ):
        class _BadQUDT:
            def __init__(self):
                raise RuntimeError("synthetic load failure")

        monkeypatch.setattr(wizard_mod, "QUDTManager", _BadQUDT)
        w = CalibrationWizard(
            ontology_manager=ontology_manager, qudt_manager=None,
        )
        qtbot.addWidget(w)
        assert w.qudt_manager is None

    def test_signals_exposed(self, wizard):
        assert hasattr(wizard, "calibration_completed")
        assert hasattr(wizard, "calibration_cancelled")


# ============================================================================
# Page registration
# ============================================================================

class TestPageRegistration:

    def test_pages_registered_including_the_diagnostic_pair(self, wizard):
        # Page ID 8 was vacated when the trajectory-predictions page was
        # consolidated into PAGE_RESIDUAL_OVERLAY; the per-run
        # diagnostic battery reclaimed it in 2026-08 for Branch
        # Decomposition, which sits next to the OOD surfaces because
        # both are model-global views of the same network.  Its
        # trajectory-side companion (Manifold Probes) had no free slot
        # in workflow order and so appends at 15 per the stable-ids
        # convention, reached by an explicit nextId from page 8.
        ids = sorted(wizard.pageIds())
        assert ids == [
            PAGE_LAUNCHER,
            PAGE_DQV_SETUP,
            PAGE_DATASET_EXPLORATION,
            PAGE_TRAINING_CONFIG,
            PAGE_EVALUATION,
            PAGE_MODEL_ASSESSOR,
            PAGE_RESIDUAL_OVERLAY,
            PAGE_MODEL_BROWSER,
            PAGE_BRANCH_DECOMPOSITION,
            PAGE_OOD_SURFACES,
            PAGE_FORWARD_PREDICTIONS,
            PAGE_FORWARD_VALIDATION,
            PAGE_EXPORT,
            PAGE_FIT_SUMMARY,
            PAGE_FIT_ASSESSMENT,
            PAGE_MANIFOLD_PROBES,
        ]
        assert PAGE_BRANCH_DECOMPOSITION == 8
        assert PAGE_MANIFOLD_PROBES == 15

    def test_documented_page_id_mapping(self, wizard):
        # Sixteen IDs: the 2026-05-22 launcher insertion, the
        # SimplifiedFit pair at 13 / 14, and the 2026-08 per-run
        # diagnostic battery (8 reclaimed + 15 appended).
        mapping = [
            (PAGE_LAUNCHER, "launcher_page"),
            (PAGE_DQV_SETUP, "dqv_page"),
            (PAGE_DATASET_EXPLORATION, "exploration_page"),
            (PAGE_TRAINING_CONFIG, "training_page"),
            (PAGE_EVALUATION, "evaluation_page"),
            (PAGE_MODEL_ASSESSOR, "model_assessor_page"),
            (PAGE_RESIDUAL_OVERLAY, "residual_overlay_page"),
            (PAGE_MODEL_BROWSER, "model_browser_page"),
            (PAGE_BRANCH_DECOMPOSITION, "branch_decomposition_page"),
            (PAGE_MANIFOLD_PROBES, "manifold_probes_page"),
            (PAGE_OOD_SURFACES, "ood_surfaces_page"),
            (PAGE_FORWARD_PREDICTIONS, "forward_predictions_page"),
            (PAGE_FORWARD_VALIDATION, "forward_validation_page"),
            (PAGE_EXPORT, "export_page"),
            (PAGE_FIT_SUMMARY, "fit_summary_page"),
            (PAGE_FIT_ASSESSMENT, "fit_assessment_page"),
        ]
        for page_id, attr_name in mapping:
            assert hasattr(wizard, attr_name), f"Missing attribute {attr_name}"
            assert wizard.page(page_id) is getattr(wizard, attr_name)

    def test_each_page_received_state(self, wizard):
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            assert page.state is wizard.state

    def test_each_page_received_managers(
        self, wizard, ontology_manager, qudt_manager,
    ):
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            assert page.ontology_manager is ontology_manager
            assert page.qudt_manager is qudt_manager


# ============================================================================
# _on_wizard_finished
# ============================================================================

class TestOnWizardFinished:

    def test_accepted_with_exported_path_emits_completed(
        self, wizard, qtbot, monkeypatch,
    ):
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        wizard.state.exported_file_path = Path("/tmp/calibration.ttl")
        with qtbot.waitSignal(wizard.calibration_completed, timeout=1000) as blocker:
            wizard._on_wizard_finished(QWizard.DialogCode.Accepted)
        assert blocker.args[0] == Path("/tmp/calibration.ttl")

    def test_accepted_without_exported_path_no_completion_emit(
        self, wizard, qtbot, monkeypatch,
    ):
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        wizard.state.exported_file_path = None
        received: list[Any] = []
        wizard.calibration_completed.connect(lambda p: received.append(p))
        wizard._on_wizard_finished(QWizard.DialogCode.Accepted)
        assert received == []

    def test_accepted_schedules_restart_via_qtimer(
        self, wizard, monkeypatch,
    ):
        calls: list = []
        monkeypatch.setattr(
            QTimer, "singleShot",
            lambda ms, fn: calls.append((ms, fn)),
        )
        wizard.state.exported_file_path = Path("/tmp/x.ttl")
        wizard._on_wizard_finished(QWizard.DialogCode.Accepted)
        assert len(calls) == 1
        assert calls[0][0] == 0  # defer to next event-loop tick

    def test_rejected_emits_cancelled(self, wizard, qtbot, monkeypatch):
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        with qtbot.waitSignal(wizard.calibration_cancelled, timeout=1000):
            wizard._on_wizard_finished(QWizard.DialogCode.Rejected)

    def test_rejected_schedules_restart_via_qtimer(self, wizard, monkeypatch):
        """Cancel resets to a blank launcher, same as the export path.

        Pins the 2026-08-03 fix: the wizard instance is cached by the
        main window, so a cancel that left the pages alive resumed
        mid-flight — with every form still filled — on the next visit.
        """
        calls: list = []
        monkeypatch.setattr(
            QTimer, "singleShot",
            lambda ms, fn: calls.append((ms, fn)),
        )
        wizard._on_wizard_finished(QWizard.DialogCode.Rejected)
        assert len(calls) == 1
        assert calls[0][0] == 0
        assert calls[0][1] == wizard._restart_for_new_calibration


# ============================================================================
# _on_page_changed — log smoke test (no signal contract)
# ============================================================================

class TestOnPageChanged:

    def test_logs_documented_page_name(self, wizard, caplog):
        import logging
        with caplog.at_level(logging.INFO):
            wizard._on_page_changed(PAGE_DATASET_EXPLORATION)
        assert any("Dataset Exploration" in r.message for r in caplog.records)

    def test_unknown_page_id_logs_id_directly(self, wizard, caplog):
        import logging
        with caplog.at_level(logging.INFO):
            wizard._on_page_changed(999)  # not a known page id
        # The fallback path uses the integer literal in the log line
        assert any("999" in r.message for r in caplog.records)

    def test_launcher_entry_refreshes_runs(self, wizard):
        """Entering the launcher re-queries the run table.

        Pins the session-staleness fix (2026-08-03): the post-export
        ``restart()`` and Back-navigation both re-enter the launcher
        without a material-combo change, so the wizard's
        ``currentIdChanged`` hook is the only trigger that makes a
        freshly exported run appear without an app restart.
        """
        calls: list[bool] = []
        wizard.launcher_page.refresh_runs = lambda: calls.append(True)
        wizard._on_page_changed(PAGE_LAUNCHER)
        assert calls == [True]

    def test_non_launcher_pages_do_not_refresh(self, wizard):
        calls: list[bool] = []
        wizard.launcher_page.refresh_runs = lambda: calls.append(True)
        wizard._on_page_changed(PAGE_DATASET_EXPLORATION)
        wizard._on_page_changed(PAGE_EXPORT)
        assert calls == []


# ============================================================================
# reset_calibration confirmation
# ============================================================================

class TestResetCalibration:

    def test_no_state_skips_confirm(self, wizard, monkeypatch):
        called: list = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: (called.append("asked"), QMessageBox.StandardButton.Yes)[1],
        )
        # No dataset, no training_result -> no confirmation
        wizard.reset_calibration()
        assert called == []

    def test_with_dataset_yes_proceeds(self, wizard, monkeypatch):
        wizard.state.dataset = object()  # any truthy value
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.Yes,
        )
        called: list = []
        monkeypatch.setattr(
            wizard, "_restart_for_new_calibration",
            lambda: called.append("restarted"),
        )
        wizard.reset_calibration()
        assert called == ["restarted"]

    def test_with_training_result_triggers_confirm(self, wizard, monkeypatch):
        wizard.state.training_result = object()
        captured: list = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: (
                captured.append("asked"),
                QMessageBox.StandardButton.Yes,
            )[1],
        )
        monkeypatch.setattr(
            wizard, "_restart_for_new_calibration", lambda: None,
        )
        wizard.reset_calibration()
        assert captured == ["asked"]

    def test_no_aborts(self, wizard, monkeypatch):
        wizard.state.dataset = object()
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.No,
        )
        called: list = []
        monkeypatch.setattr(
            wizard, "_restart_for_new_calibration",
            lambda: called.append("restarted"),
        )
        wizard.reset_calibration()
        assert called == []


# ============================================================================
# _restart_for_new_calibration
# ============================================================================

class TestRestartForNewCalibration:

    def test_replaces_state_instance(self, wizard):
        old_state = wizard.state
        old_state.material_uri = "dyn:Old"
        wizard._restart_for_new_calibration()
        assert wizard.state is not old_state
        assert isinstance(wizard.state, CalibrationState)
        assert wizard.state.material_uri is None  # fresh state

    def test_propagates_new_state_to_pages(self, wizard):
        wizard._restart_for_new_calibration()
        new_state = wizard.state
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            if hasattr(page, "state"):
                assert page.state is new_state

    def test_rebuilds_page_instances(self, wizard):
        """Every page object is destroyed and re-created, not recycled.

        Pins the 2026-08-03 fix: swapping the state object left the
        old page *widgets* (combos, line edits, plots) holding the
        previous run's contents, so a new run on a different material
        with no fork still showed the prior configuration.  Fresh
        instances are the only guaranteed blank slate.
        """
        old_pages = {pid: wizard.page(pid) for pid in wizard.pageIds()}
        wizard._restart_for_new_calibration()
        assert set(wizard.pageIds()) == set(old_pages)
        for pid in wizard.pageIds():
            assert wizard.page(pid) is not old_pages[pid]
        # Named attributes track the fresh instances.
        assert wizard.launcher_page is wizard.page(PAGE_LAUNCHER)
        assert wizard.export_page is wizard.page(PAGE_EXPORT)

    def test_restart_lands_on_launcher(self, wizard):
        wizard._restart_for_new_calibration()
        assert wizard.currentId() == PAGE_LAUNCHER

    def test_teardown_stops_background_workers(self, wizard):
        """Pages exposing stop_background_work are stopped pre-delete.

        Deleting a page whose QThread (trainer / SHACL validator) is
        still running aborts the process — the teardown must invoke
        the hook before ``removePage`` + ``deleteLater``.
        """
        stopped: list[int] = []
        wizard.page(PAGE_TRAINING_CONFIG).stop_background_work = (
            lambda: stopped.append(PAGE_TRAINING_CONFIG)
        )
        wizard.page(PAGE_EXPORT).stop_background_work = (
            lambda: stopped.append(PAGE_EXPORT)
        )
        wizard._restart_for_new_calibration()
        assert sorted(stopped) == [PAGE_TRAINING_CONFIG, PAGE_EXPORT]


# ============================================================================
# initial_run_dir auto-load hook
# ============================================================================

class TestInitialRunDirHook:

    def test_no_initial_run_dir_no_qtimer(
        self, qtbot, patch_pages, ontology_manager, qudt_manager, monkeypatch,
    ):
        calls: list = []
        monkeypatch.setattr(
            QTimer, "singleShot", lambda ms, fn: calls.append(fn),
        )
        w = CalibrationWizard(
            ontology_manager=ontology_manager, qudt_manager=qudt_manager,
        )
        qtbot.addWidget(w)
        assert calls == []

    def test_initial_run_dir_schedules_auto_load(
        self, qtbot, patch_pages, ontology_manager, qudt_manager, monkeypatch,
    ):
        calls: list = []
        monkeypatch.setattr(
            QTimer, "singleShot", lambda ms, fn: calls.append(fn),
        )
        w = CalibrationWizard(
            ontology_manager=ontology_manager, qudt_manager=qudt_manager,
            initial_run_dir=Path("/tmp/some_run"),
        )
        qtbot.addWidget(w)
        assert len(calls) == 1

    def test_auto_load_calls_from_run_folder_with_path(
        self, qtbot, patch_pages, ontology_manager, qudt_manager, monkeypatch,
    ):
        seen: dict = {}
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, run_dir, om: seen.update(
                {"run_dir": run_dir, "om": om},
            ) or CalibrationState()),
        )
        # Stub QTimer so the singleShot fires inline rather than waiting.
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: fn())
        # Stub .next() since the stub pages don't have a real flow.
        monkeypatch.setattr(CalibrationWizard, "next", lambda self: None)

        w = CalibrationWizard(
            ontology_manager=ontology_manager, qudt_manager=qudt_manager,
            initial_run_dir=Path("/tmp/run42"),
        )
        qtbot.addWidget(w)
        assert seen["run_dir"] == Path("/tmp/run42")
        assert seen["om"] is ontology_manager

    def test_auto_load_failure_stays_on_launcher(
        self, qtbot, patch_pages, ontology_manager, qudt_manager, monkeypatch,
        caplog,
    ):
        def boom(cls, *_a, **_kw):
            raise FileNotFoundError("synthetic")

        monkeypatch.setattr(
            CalibrationState, "from_run_folder", classmethod(boom),
        )
        next_calls: list = []
        monkeypatch.setattr(
            CalibrationWizard, "next",
            lambda self: next_calls.append("next"),
        )
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: fn())

        import logging
        with caplog.at_level(logging.ERROR):
            w = CalibrationWizard(
                ontology_manager=ontology_manager, qudt_manager=qudt_manager,
                initial_run_dir=Path("/tmp/missing"),
            )
            qtbot.addWidget(w)

        assert next_calls == []  # navigation aborted
        assert any("Auto-load failed" in r.message for r in caplog.records)


# ============================================================================
# SimplifiedFit navigation — real pages (no stubs)
# ============================================================================

class TestSimplifiedFitNavigation:
    """Walk the method-conditional nextId chain on the *real* pages.

    The other wizard tests stub every page; these build the genuine
    page UIs so the navigation overrides (TrainingConfigPage,
    JCFit pages, ExportPage finality) are exercised end-to-end.
    """

    @pytest.fixture
    def real_wizard(self, qtbot, ontology_manager, qudt_manager):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            METHOD_SIMPLIFIED_FIT,
        )
        w = CalibrationWizard(
            ontology_manager=ontology_manager, qudt_manager=qudt_manager,
        )
        qtbot.addWidget(w)
        w.state.method_uri = METHOD_SIMPLIFIED_FIT
        return w

    def test_training_routes_to_fit_summary(self, real_wizard):
        assert real_wizard.training_page.nextId() == PAGE_FIT_SUMMARY

    def test_summary_routes_to_assessment(self, real_wizard):
        assert real_wizard.fit_summary_page.nextId() == PAGE_FIT_ASSESSMENT

    def test_assessment_routes_to_export(self, real_wizard):
        assert real_wizard.fit_assessment_page.nextId() == PAGE_EXPORT

    def test_export_is_terminal(self, real_wizard):
        assert real_wizard.export_page.nextId() == -1

    def test_pinn_training_skips_fit(self, qtbot, ontology_manager, qudt_manager):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            METHOD_PINN,
        )
        w = CalibrationWizard(
            ontology_manager=ontology_manager, qudt_manager=qudt_manager,
        )
        qtbot.addWidget(w)
        w.state.method_uri = METHOD_PINN
        assert w.training_page.nextId() != PAGE_FIT_SUMMARY


# ============================================================================
# get_current_user + log_message delegation
# ============================================================================

class TestConfirmDiscardUnexported:
    """The exit guard that keeps an unexported run from being reset away."""

    def test_no_run_returns_true_without_a_dialog(self, wizard, monkeypatch):
        opened: list = []
        monkeypatch.setattr(
            QMessageBox, "exec", lambda self: opened.append(self) or 0,
        )
        assert wizard.confirm_discard_unexported() is True
        assert opened == []

    def test_loaded_run_returns_true_without_a_dialog(self, wizard, monkeypatch):
        # ``from_run_folder`` leaves session_trained False even though a
        # training_result is present — the run is already on disk.
        wizard.state.training_result = object()
        opened: list = []
        monkeypatch.setattr(
            QMessageBox, "exec", lambda self: opened.append(self) or 0,
        )
        assert wizard.confirm_discard_unexported() is True
        assert opened == []

    def test_already_exported_returns_true_without_a_dialog(
        self, wizard, monkeypatch,
    ):
        wizard.state.session_trained = True
        wizard.state.exported_file_path = Path("/tmp/PINN_A356_001")
        opened: list = []
        monkeypatch.setattr(
            QMessageBox, "exec", lambda self: opened.append(self) or 0,
        )
        assert wizard.confirm_discard_unexported() is True
        assert opened == []

    def test_unexported_run_stay_returns_false(self, wizard, monkeypatch):
        wizard.state.session_trained = True
        _stub_message_box(monkeypatch, QMessageBox.ButtonRole.RejectRole)
        assert wizard.confirm_discard_unexported() is False

    def test_unexported_run_discard_returns_true(self, wizard, monkeypatch):
        wizard.state.session_trained = True
        _stub_message_box(monkeypatch, QMessageBox.ButtonRole.DestructiveRole)
        assert wizard.confirm_discard_unexported() is True

    def test_prompt_names_the_temp_output_dir(self, wizard, monkeypatch):
        # The trainer writes into ``tempfile.mkdtemp``; the path is the
        # only thing that makes a deliberate discard recoverable.
        wizard.state.session_trained = True
        wizard.state.output_dir = Path("/tmp/jcpinn_abc123")
        texts: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "exec",
            lambda self: texts.append(self.text()) or 0,
        )
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)
        wizard.confirm_discard_unexported()
        assert len(texts) == 1
        assert "jcpinn_abc123" in texts[0]

    def test_prompt_omits_location_block_without_an_output_dir(
        self, wizard, monkeypatch,
    ):
        wizard.state.session_trained = True
        wizard.state.output_dir = None
        texts: list[str] = []
        monkeypatch.setattr(
            QMessageBox, "exec",
            lambda self: texts.append(self.text()) or 0,
        )
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: None)
        wizard.confirm_discard_unexported()
        assert "still on disk" not in texts[0]


class TestRejectGuard:
    """Cancel / Esc / close route through ``reject`` — and through the guard."""

    def test_reject_blocked_when_user_stays(self, wizard, monkeypatch):
        wizard.state.session_trained = True
        _stub_message_box(monkeypatch, QMessageBox.ButtonRole.RejectRole)
        finished: list = []
        wizard.finished.connect(lambda code: finished.append(code))
        wizard.reject()
        assert finished == []

    def test_reject_proceeds_when_user_discards(self, wizard, monkeypatch):
        wizard.state.session_trained = True
        _stub_message_box(monkeypatch, QMessageBox.ButtonRole.DestructiveRole)
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        finished: list = []
        wizard.finished.connect(lambda code: finished.append(code))
        wizard.reject()
        assert finished == [QWizard.DialogCode.Rejected]

    def test_reject_unguarded_without_a_run(self, wizard, monkeypatch):
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        finished: list = []
        wizard.finished.connect(lambda code: finished.append(code))
        wizard.reject()
        assert finished == [QWizard.DialogCode.Rejected]


class TestMainWindowDelegation:

    def test_get_current_user_none_without_main_window(self, wizard):
        assert wizard.get_current_user() is None

    def test_get_current_user_delegates_to_main_window(
        self, qtbot, patch_pages, ontology_manager,
    ):
        main = SimpleNamespace(get_current_user=lambda: "dyn:User_Erwin")
        w = CalibrationWizard(
            ontology_manager=ontology_manager, main_window=main,
        )
        qtbot.addWidget(w)
        assert w.get_current_user() == "dyn:User_Erwin"

    def test_get_current_user_none_when_method_missing(
        self, qtbot, patch_pages, ontology_manager,
    ):
        main = SimpleNamespace()
        w = CalibrationWizard(
            ontology_manager=ontology_manager, main_window=main,
        )
        qtbot.addWidget(w)
        assert w.get_current_user() is None

    def test_log_message_falls_back_to_logger(self, wizard, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            wizard.log_message("careful", level="warning")
        assert any("careful" in r.message for r in caplog.records)

    def test_log_message_delegates_to_main_window(
        self, qtbot, patch_pages, ontology_manager,
    ):
        received: list = []
        main = SimpleNamespace(
            log_message=lambda msg, level: received.append((msg, level)),
        )
        w = CalibrationWizard(
            ontology_manager=ontology_manager, main_window=main,
        )
        qtbot.addWidget(w)
        w.log_message("delegated", level="error")
        assert received == [("delegated", "error")]
