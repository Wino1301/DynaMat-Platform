"""Unit tests for dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard.

``SHPBAnalysisWizard`` is the QWizard composer for the SHPB analysis
workflow — owns the :class:`SHPBAnalysisState` and registers the 9
analysis pages in fixed order. Tests stub each page class with a
lightweight QWizardPage subclass so the heavyweight page UI
constructions never run.

Validates that:
- Module-level constants ``PAGE_SPECIMEN`` .. ``PAGE_EXPORT`` are
  stable integers 0..8 in the documented workflow order.
- Construction wires the ontology_manager, lazily loads a
  ``QUDTManager`` when none is supplied (or falls back to None on
  load failure), instantiates ``SHPBAnalysisState``.
- ``_create_pages`` registers all 9 page IDs through ``setPage``.
- Each registered page receives the wizard's shared state + the
  ontology / qudt managers + the wizard as Qt parent.
- ``_on_wizard_finished`` Accepted path emits
  ``analysis_completed`` with the exported file path; Rejected
  path emits ``analysis_cancelled``.
- Both paths defer a restart via ``QTimer.singleShot`` rather than
  restarting synchronously (avoids competing with QWizard's
  completion logic); the Rejected path restarting too pins the
  cancel-resets-to-blank fix mirrored from the calibration wizard.
- ``_on_page_changed`` calls ``specimen_page._reset_for_reentry``
  only when navigating to ``PAGE_SPECIMEN``.
- ``reset_analysis`` opens a confirmation dialog when raw data
  has been loaded; skips the dialog when no data is present.
- ``_restart_for_new_analysis`` replaces the state instance,
  tears down and re-creates every page (fresh widgets, not a
  state-swap on recycled pages), stops duck-typed
  ``stop_background_work`` workers pre-delete, lands on the
  specimen page, and re-shows the wizard.
- ``get_current_user`` delegates to the main_window when present
  and returns None otherwise.
- ``log_message`` delegates to the main_window when present and
  falls back to the per-class logger otherwise.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox, QWizard, QWizardPage

from dynamat.gui.widgets.analysis.shpb import shpb_analysis_wizard as wizard_mod
from dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard import (
    SHPBAnalysisWizard,
)
from dynamat.gui.widgets.analysis.shpb.state.analysis_state import (
    SHPBAnalysisState,
)


# ============================================================================
# Stub pages — minimal QWizardPage subclasses that record their state
# ============================================================================

class _StubPage(QWizardPage):
    """Minimal QWizardPage that mirrors the SHPB page constructor."""

    def __init__(self, state, ontology_manager, qudt_manager, parent):
        super().__init__(parent)
        self.state = state
        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager

    def _reset_for_reentry(self) -> None:
        """Hook only the SpecimenSelectionPage stub needs in tests."""
        self.reset_called = True

    # The slot contract the wizard gates on (real pages inherit it from
    # BaseWizardPage).  Tests set REQUIRES per instance.
    REQUIRES: tuple = ()

    def can_enter(self, state):
        missing = state.missing(self.REQUIRES)
        return not missing, missing

    def set_status(self, message: str, is_error: bool = False) -> None:
        self.status = (message, is_error)


@pytest.fixture
def patch_pages(monkeypatch):
    """Replace every imported page class with `_StubPage` on the wizard module."""
    for name in (
        "SpecimenSelectionPage", "RawDataPage", "EquipmentPage",
        "PulseDetectionPage", "SegmentationPage", "AlignmentPage",
        "ResultsPage", "ExportPage",
    ):
        monkeypatch.setattr(wizard_mod, name, _StubPage)


@pytest.fixture
def silence_messagebox(monkeypatch):
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **kw: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)


@pytest.fixture
def wizard(qtbot, patch_pages, ontology_manager, qudt_manager):
    w = SHPBAnalysisWizard(
        ontology_manager=ontology_manager,
        qudt_manager=qudt_manager,
    )
    qtbot.addWidget(w)
    return w


# ============================================================================
# Module-level constants
# ============================================================================

class TestPageIds:

    def test_page_id_order(self):
        ids = [
            SHPBAnalysisWizard.PAGE_SPECIMEN,
            SHPBAnalysisWizard.PAGE_RAW_DATA,
            SHPBAnalysisWizard.PAGE_EQUIPMENT,
            SHPBAnalysisWizard.PAGE_DETECTION,
            SHPBAnalysisWizard.PAGE_SEGMENTATION,
            SHPBAnalysisWizard.PAGE_ALIGNMENT,
            SHPBAnalysisWizard.PAGE_RESULTS,
            SHPBAnalysisWizard.PAGE_EXPORT,
        ]
        assert ids == list(range(8))

    def test_no_duplicate_page_ids(self):
        ids = [
            SHPBAnalysisWizard.PAGE_SPECIMEN,
            SHPBAnalysisWizard.PAGE_RAW_DATA,
            SHPBAnalysisWizard.PAGE_EQUIPMENT,
            SHPBAnalysisWizard.PAGE_DETECTION,
            SHPBAnalysisWizard.PAGE_SEGMENTATION,
            SHPBAnalysisWizard.PAGE_ALIGNMENT,
            SHPBAnalysisWizard.PAGE_RESULTS,
            SHPBAnalysisWizard.PAGE_EXPORT,
        ]
        assert len(ids) == len(set(ids))


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_window_title_and_style(self, wizard):
        assert wizard.windowTitle() == "SHPB Analysis Wizard"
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

    def test_state_is_shpb_analysis_state(self, wizard):
        assert isinstance(wizard.state, SHPBAnalysisState)

    def test_ontology_manager_attached(self, wizard, ontology_manager):
        assert wizard.ontology_manager is ontology_manager

    def test_qudt_manager_explicit_pass_through(self, wizard, qudt_manager):
        assert wizard.qudt_manager is qudt_manager

    def test_qudt_manager_lazy_load_when_none(self, qtbot, patch_pages, ontology_manager):
        w = SHPBAnalysisWizard(
            ontology_manager=ontology_manager, qudt_manager=None,
        )
        qtbot.addWidget(w)
        # Should have loaded a real QUDTManager
        assert w.qudt_manager is not None

    def test_qudt_manager_falls_back_to_none_on_load_failure(
        self, qtbot, patch_pages, ontology_manager, monkeypatch,
    ):
        from dynamat.ontology import qudt as _qudt

        class _BadQUDT:
            def __init__(self):
                raise RuntimeError("synthetic load failure")

        monkeypatch.setattr(wizard_mod, "QUDTManager", _BadQUDT)
        w = SHPBAnalysisWizard(
            ontology_manager=ontology_manager, qudt_manager=None,
        )
        qtbot.addWidget(w)
        assert w.qudt_manager is None


# ============================================================================
# _create_pages
# ============================================================================

class TestPageRegistration:

    def test_eight_pages_registered(self, wizard):
        ids = wizard.pageIds()
        assert sorted(ids) == list(range(8))

    def test_each_page_received_state(self, wizard):
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            assert page.state is wizard.state

    def test_each_page_received_managers(self, wizard, ontology_manager, qudt_manager):
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            assert page.ontology_manager is ontology_manager
            assert page.qudt_manager is qudt_manager

    def test_named_page_attributes_exposed(self, wizard):
        # The wizard exposes the 9 pages via documented attribute names
        for name in (
            "specimen_page", "raw_data_page", "equipment_page",
            "detection_page", "segmentation_page", "alignment_page",
            "results_page", "export_page",
        ):
            assert hasattr(wizard, name)
            assert isinstance(getattr(wizard, name), QWizardPage)

    def test_specimen_page_at_page_specimen_id(self, wizard):
        assert wizard.page(wizard.PAGE_SPECIMEN) is wizard.specimen_page

    def test_export_page_at_page_export_id(self, wizard):
        assert wizard.page(wizard.PAGE_EXPORT) is wizard.export_page


# ============================================================================
# _on_wizard_finished
# ============================================================================

class TestOnWizardFinished:

    def test_accepted_with_exported_path_emits_completed(
        self, wizard, qtbot, monkeypatch,
    ):
        # Stub the restart timer so the test doesn't trigger a restart
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        wizard.state.exported_file_path = Path("/tmp/result.ttl")
        with qtbot.waitSignal(wizard.analysis_completed, timeout=1000) as blocker:
            wizard._on_wizard_finished(QWizard.DialogCode.Accepted)
        assert blocker.args[0] == Path("/tmp/result.ttl")

    def test_accepted_without_exported_path_no_completion_emit(
        self, wizard, qtbot, monkeypatch,
    ):
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        wizard.state.exported_file_path = None
        received: list[Any] = []
        wizard.analysis_completed.connect(lambda p: received.append(p))
        wizard._on_wizard_finished(QWizard.DialogCode.Accepted)
        assert received == []  # logged warning, no signal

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
        assert calls[0][0] == 0  # singleShot(0, ...) — defer to next event loop

    def test_rejected_emits_cancelled(self, wizard, qtbot, monkeypatch):
        monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: None)
        with qtbot.waitSignal(wizard.analysis_cancelled, timeout=1000):
            wizard._on_wizard_finished(QWizard.DialogCode.Rejected)

    def test_rejected_schedules_restart_via_qtimer(self, wizard, monkeypatch):
        """Cancel resets to a blank specimen page, same as the export path.

        Pins the cancel-path fix mirrored from the calibration wizard
        (2026-08-03): the wizard instance is cached by the main window,
        so a cancel that left the pages alive resumed mid-flight — with
        every form still filled — on the next visit.
        """
        calls: list = []
        monkeypatch.setattr(
            QTimer, "singleShot",
            lambda ms, fn: calls.append((ms, fn)),
        )
        wizard._on_wizard_finished(QWizard.DialogCode.Rejected)
        assert len(calls) == 1
        assert calls[0][0] == 0
        assert calls[0][1] == wizard._restart_for_new_analysis


# ============================================================================
# _on_page_changed — specimen-reentry hook
# ============================================================================

class TestOnPageChanged:

    def test_specimen_page_reset_called_on_navigate_to_page_specimen(self, wizard):
        wizard._on_page_changed(wizard.PAGE_SPECIMEN)
        assert getattr(wizard.specimen_page, "reset_called", False) is True

    def test_non_specimen_pages_do_not_trigger_reset(self, wizard):
        wizard._on_page_changed(wizard.PAGE_EQUIPMENT)
        assert getattr(wizard.specimen_page, "reset_called", False) is False


# ============================================================================
# reset_analysis confirmation dialog
# ============================================================================

class TestResetAnalysis:

    def test_no_raw_data_skips_confirm(self, wizard, monkeypatch):
        called: list = []
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: (called.append("asked"), QMessageBox.StandardButton.Yes)[1],
        )
        # No raw_df -> reset_analysis should NOT ask
        wizard.reset_analysis()
        assert called == []

    def test_with_raw_data_yes_proceeds(self, wizard, monkeypatch):
        import pandas as pd
        wizard.state.raw_df = pd.DataFrame({"time": [0.0]})
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.Yes,
        )
        # Spy on _restart_for_new_analysis
        called: list = []
        monkeypatch.setattr(
            wizard, "_restart_for_new_analysis",
            lambda: called.append("restarted"),
        )
        wizard.reset_analysis()
        assert called == ["restarted"]

    def test_with_raw_data_no_aborts(self, wizard, monkeypatch):
        import pandas as pd
        wizard.state.raw_df = pd.DataFrame({"time": [0.0]})
        monkeypatch.setattr(
            QMessageBox, "question",
            lambda *a, **kw: QMessageBox.StandardButton.No,
        )
        called: list = []
        monkeypatch.setattr(
            wizard, "_restart_for_new_analysis",
            lambda: called.append("restarted"),
        )
        wizard.reset_analysis()
        # No restart attempted
        assert called == []


# ============================================================================
# _restart_for_new_analysis
# ============================================================================

class TestRestartForNewAnalysis:

    def test_replaces_state_instance(self, wizard):
        old_state = wizard.state
        # Mutate the old state so we can verify replacement
        old_state.specimen_uri = "dyn:OldSpecimen"
        wizard._restart_for_new_analysis()
        assert wizard.state is not old_state
        assert isinstance(wizard.state, SHPBAnalysisState)
        # Fresh state has no specimen_uri
        assert wizard.state.specimen_uri is None

    def test_propagates_new_state_to_pages(self, wizard):
        wizard._restart_for_new_analysis()
        new_state = wizard.state
        # Every page with a `state` attr should now hold the new instance
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            if hasattr(page, "state"):
                assert page.state is new_state

    def test_rebuilds_page_instances(self, wizard):
        """Every page object is destroyed and re-created, not recycled.

        Pins the teardown-and-rebuild reset mirrored from the
        calibration wizard: swapping the state object left the old
        page *widgets* (combos, line edits, plots, the equipment form)
        holding the previous test's contents.  Fresh instances are the
        only guaranteed blank slate.
        """
        old_pages = {pid: wizard.page(pid) for pid in wizard.pageIds()}
        wizard._restart_for_new_analysis()
        assert set(wizard.pageIds()) == set(old_pages)
        for pid in wizard.pageIds():
            assert wizard.page(pid) is not old_pages[pid]
        # Named attributes track the fresh instances.
        assert wizard.specimen_page is wizard.page(wizard.PAGE_SPECIMEN)
        assert wizard.export_page is wizard.page(wizard.PAGE_EXPORT)

    def test_restart_lands_on_specimen_page(self, wizard):
        wizard._restart_for_new_analysis()
        assert wizard.currentId() == wizard.PAGE_SPECIMEN

    def test_teardown_stops_background_workers(self, wizard):
        """Pages exposing stop_background_work are stopped pre-delete.

        No SHPB page owns a QThread today; the hook is honored so any
        future worker-owning page is stopped before ``removePage`` +
        ``deleteLater`` — deleting a page whose thread is still running
        aborts the process.
        """
        stopped: list[int] = []
        wizard.page(wizard.PAGE_DETECTION).stop_background_work = (
            lambda: stopped.append(wizard.PAGE_DETECTION)
        )
        wizard.page(wizard.PAGE_EXPORT).stop_background_work = (
            lambda: stopped.append(wizard.PAGE_EXPORT)
        )
        wizard._restart_for_new_analysis()
        assert sorted(stopped) == [
            wizard.PAGE_DETECTION, wizard.PAGE_EXPORT,
        ]


# ============================================================================
# get_current_user + log_message — main_window delegation
# ============================================================================

class TestMainWindowDelegation:

    def test_get_current_user_none_without_main_window(self, wizard):
        assert wizard.get_current_user() is None

    def test_get_current_user_delegates_to_main_window(
        self, qtbot, patch_pages, ontology_manager,
    ):
        main = SimpleNamespace(get_current_user=lambda: "dyn:User_Erwin")
        w = SHPBAnalysisWizard(
            ontology_manager=ontology_manager, main_window=main,
        )
        qtbot.addWidget(w)
        assert w.get_current_user() == "dyn:User_Erwin"

    def test_get_current_user_none_when_main_window_lacks_method(
        self, qtbot, patch_pages, ontology_manager,
    ):
        main = SimpleNamespace()
        w = SHPBAnalysisWizard(
            ontology_manager=ontology_manager, main_window=main,
        )
        qtbot.addWidget(w)
        assert w.get_current_user() is None

    def test_log_message_falls_back_to_logger_without_main_window(
        self, wizard, caplog,
    ):
        import logging
        with caplog.at_level(logging.INFO):
            wizard.log_message("hello", level="info")
        assert any("hello" in r.message for r in caplog.records)

    def test_log_message_delegates_to_main_window(
        self, qtbot, patch_pages, ontology_manager,
    ):
        received: list = []
        main = SimpleNamespace(
            log_message=lambda msg, level: received.append((msg, level)),
        )
        w = SHPBAnalysisWizard(
            ontology_manager=ontology_manager, main_window=main,
        )
        qtbot.addWidget(w)
        w.log_message("logged via main", level="warning")
        assert received == [("logged via main", "warning")]


# ============================================================================
# Slot gate — validateCurrentPage enforces the next page's REQUIRES
# ============================================================================

class TestSlotGate:

    def test_forward_transition_blocked_when_next_page_lacks_a_slot(self, wizard):
        wizard.restart()
        wizard.raw_data_page.REQUIRES = ("dyn:performedOn",)
        assert wizard.validateCurrentPage() is False
        message, is_error = wizard.specimen_page.status
        assert is_error is True
        assert "dyn:performedOn" in message

    def test_forward_transition_allowed_once_the_slot_is_provided(self, wizard):
        wizard.restart()
        wizard.raw_data_page.REQUIRES = ("dyn:performedOn",)
        wizard.state.specimen_uri = "dyn:DYNML_A356_0001"
        assert wizard.validateCurrentPage() is True
        assert not hasattr(wizard.specimen_page, "status")

    def test_elastic_run_is_not_blocked_on_performed_on(self, wizard):
        wizard.restart()
        wizard.raw_data_page.REQUIRES = ("dyn:performedOn",)
        wizard.state.is_elastic = True
        assert wizard.validateCurrentPage() is True

    def test_own_page_validation_runs_first(self, wizard, monkeypatch):
        # A page that refuses Next must not be second-guessed by the gate,
        # and the gate must not run against a state the page has not
        # committed to yet.
        wizard.restart()
        wizard.raw_data_page.REQUIRES = ("dyn:performedOn",)
        monkeypatch.setattr(wizard.specimen_page, "validatePage", lambda: False)
        assert wizard.validateCurrentPage() is False
        assert not hasattr(wizard.specimen_page, "status")

    def test_last_page_has_nothing_to_enter(self, wizard):
        wizard.restart()
        while wizard.nextId() != -1:
            wizard.next()
        assert wizard.currentId() == wizard.PAGE_EXPORT
        assert wizard.validateCurrentPage() is True
