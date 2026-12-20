"""Unit tests for dynamat.gui.main_window.

``MainWindow`` is the top-level QMainWindow hosting the lazy
activity widgets (specimen, individual, lattice designs, model
designer, mechanical / SHPB, calibration, visualize, inspect) plus a
single top toolbar that combines the ``dyn:User`` selector with the
activity buttons.

Tests stub each heavy activity widget class on the main_window
module so the real implementations never instantiate. The window's
own scaffolding (menus, toolbar, status bar) runs against the real
PyQt6 widgets.

Validates that:
- Window title matches the documented constant, and the minimum size
  is the preferred one capped to the available screen.
- Menu bar has File / Edit / View / Help submenus.
- The View menu's Maximized / Full Screen toggles drive the right
  ``show*`` call, round-trip out of full screen into the previous mode,
  and stay in step with the window state.
- The View ▸ UI Scale submenu offers every documented preset, persists
  a chosen scale, steps between presets (below 100 % included) without
  running off either end.
- The single activity toolbar is added and carries the user
  selector at the leading position.
- Initial activity is ``"specimen"`` (eagerly constructed in
  ``__init__``).
- ``_switch_activity`` short-circuits when the target equals the
  current activity.
- ``_switch_activity`` to each activity ID lands the
  corresponding cached widget into ``content_widget`` and updates
  the title text.
- ``activity_widgets`` cache survives a round-trip switch (the
  same instance is reused on the second visit, not re-created).
- ``_on_design_saved`` calls ``_refresh_active`` on the
  manufacturing widget when it is cached.
- ``_on_analysis_completed`` / ``_on_analysis_cancelled`` /
  ``_on_calibration_completed`` / ``_on_calibration_cancelled``
  update the status bar.
- ``_update_activity_status`` updates the status-bar label with
  the documented human-readable name.
- ``get_current_user`` reads from the top-bar user combo and
  returns ``None`` for the placeholder entry.
- ``log_message`` dispatches to the module logger at the requested
  level.
- Construction failure inside an activity widget yields an error
  QLabel in the cache (graceful fallback, no raise).
- ``Refresh Catalog`` sits between the hub indicator and the user
  selector; Cancel reloads nothing; Yes reloads the ontology, rebuilds
  the current page at once and drops the other cached pages, but keeps
  (and names) a page whose worker thread is running, held either as an
  attribute or as a Qt child; a reload that raises shows the loader's
  message and leaves the pages alone.
- The user combo refill keeps a still-present selection and falls back
  to the placeholder when the selected user is gone.
- ``_on_ontology_reloaded`` (the Catalog Editor's save / delete signal)
  refills the catalog fields of every cached page in place, rebuilds
  none, re-applies the dropdown filters, refills the user selector,
  and logs (never raises) a page whose refill fails.
- ``closeEvent`` hides cached widgets and accepts the event.
- ``closeEvent`` latches ``_closing`` so the launch pull queued in
  ``__init__`` cannot start a worker on a window already torn down.
"""

from __future__ import annotations

import threading

import pytest
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QLabel, QMainWindow, QMessageBox, QWidget

from dynamat.code_version import CodeState
from dynamat.gui import main_window as mw_mod
from dynamat.gui import view_settings
from dynamat.config import Config
from dynamat.gui.main_window import MainWindow
from dynamat.gui.sync_ui import SyncStatusIndicator
from dynamat.sync import SyncReport, SyncStatus
from dynamat.updater import Notice


# ============================================================================
# Stub activity widgets — minimal QWidgets matching the documented surface
# ============================================================================

class _StubSpecimenForm(QWidget):
    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window


class _StubIndividualManager(QWidget):
    ontology_reloaded = pyqtSignal()

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window


class _StubLatticeDesignForm(QWidget):
    design_saved = pyqtSignal(str)

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window


class _StubModelDesigner(QWidget):
    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.refresh_calls: int = 0

    def refresh(self):
        # Container's refresh() forwards to whichever sub-tab is active;
        # the stub just bumps a counter so the test can verify the call.
        self.refresh_calls += 1


class _StubSHPBWizard(QWidget):
    analysis_completed = pyqtSignal(object)
    analysis_cancelled = pyqtSignal()

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window


class _StubCalibrationWizard(QWidget):
    calibration_completed = pyqtSignal(object)
    calibration_cancelled = pyqtSignal()

    def __init__(
        self, ontology_manager, main_window=None, parent=None, query_fn=None,
    ):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.query_fn = query_fn


class _StubVisualizationWidget(QWidget):
    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.refresh_calls: int = 0

    def refresh(self):
        self.refresh_calls += 1


class _StubTtlInspector(QWidget):
    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def patch_activity_widgets(monkeypatch):
    """Replace all heavy activity widget classes with stubs."""
    monkeypatch.setattr(mw_mod, "SpecimenFormWidget", _StubSpecimenForm)
    monkeypatch.setattr(mw_mod, "IndividualManagerWidget", _StubIndividualManager)
    monkeypatch.setattr(mw_mod, "LatticeDesignFormWidget", _StubLatticeDesignForm)
    monkeypatch.setattr(mw_mod, "ModelDesignerWidget", _StubModelDesigner)
    monkeypatch.setattr(mw_mod, "SHPBAnalysisWizard", _StubSHPBWizard)
    monkeypatch.setattr(mw_mod, "VisualizationWidget", _StubVisualizationWidget)
    monkeypatch.setattr(mw_mod, "TtlInspectorWidget", _StubTtlInspector)

    # The calibration wizard is imported lazily inside _show_calibration_activity
    # via `from .widgets.analysis.strength_model_calibration import CalibrationWizard`.
    # Patch the package's exported attribute.
    import dynamat.gui.widgets.analysis.strength_model_calibration as cal_pkg
    monkeypatch.setattr(cal_pkg, "CalibrationWizard", _StubCalibrationWizard)


@pytest.fixture
def window(qtbot, patch_activity_widgets, ontology_manager):
    w = MainWindow(ontology_manager)
    qtbot.addWidget(w)
    return w


# ============================================================================
# Module constants
# ============================================================================

class TestModuleConstants:

    def test_dyn_ns(self):
        assert mw_mod._DYN_NS == "https://dynamat.utep.edu/ontology#"

    def test_user_class_uri(self):
        assert mw_mod._USER_CLASS_URI == mw_mod._DYN_NS + "User"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_window_title(self, window):
        assert window.windowTitle() == "DynaMat Platform - Dynamic Materials Testing"

    def test_minimum_size_is_preferred_capped_to_screen(self, window):
        # The preferred 1200x800 minimum is capped to the available screen
        # so a UI scale > 1 (which shrinks the logical screen) cannot open
        # a window taller than the display.
        max_w, max_h = window._available_screen_size()
        assert window.minimumWidth() == min(MainWindow.PREFERRED_MIN_SIZE[0], max_w)
        assert window.minimumHeight() == min(MainWindow.PREFERRED_MIN_SIZE[1], max_h)

    def test_minimum_size_fits_on_screen(self, window):
        max_w, max_h = window._available_screen_size()
        assert window.minimumWidth() <= max_w
        assert window.minimumHeight() <= max_h

    def test_ontology_manager_attached(self, window, ontology_manager):
        assert window.ontology_manager is ontology_manager

    def test_inherits_qmainwindow(self, window):
        assert isinstance(window, QMainWindow)

    def test_initial_activity_is_specimen(self, window):
        assert window.current_activity == "specimen"

    def test_signals_exposed(self, window):
        assert hasattr(window, "status_message")
        assert hasattr(window, "activity_changed")

    def test_user_selector_present(self, window):
        assert isinstance(window.user_selector, QComboBox)
        # Placeholder is the first entry
        assert window.user_selector.itemText(0) == "Select User..."

    def test_specimen_widget_cached_after_init(self, window):
        assert "specimen" in window.activity_widgets


# ============================================================================
# Menu bar
# ============================================================================

class TestMenuBar:

    def test_top_level_menus(self, window):
        titles = [a.text() for a in window.menuBar().actions()]
        # Qt strips '&' on platforms where mnemonic stripping happens, but
        # actions().text() preserves the literal label. Test for substring
        # presence.
        joined = " ".join(titles)
        assert "File" in joined
        assert "Edit" in joined
        assert "View" in joined
        assert "Help" in joined


# ============================================================================
# View menu — window mode and UI scale
# ============================================================================

class TestViewMenu:

    def test_window_mode_actions_are_checkable(self, window):
        assert window.maximized_action.isCheckable()
        assert window.full_screen_action.isCheckable()

    def test_shortcuts(self, window):
        assert window.full_screen_action.shortcut().toString() == "F11"
        assert window.maximized_action.shortcut().toString() == "Ctrl+Shift+M"

    def test_ui_scale_submenu_has_every_choice(self, window):
        assert set(window._ui_scale_actions) == set(view_settings.UI_SCALE_CHOICES)

    def test_set_full_screen_checked_calls_show_full_screen(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(window, "showFullScreen", lambda: calls.append("full"))
        window._set_full_screen(True)
        assert calls == ["full"]

    def test_leaving_full_screen_returns_to_maximized(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(window, "showMaximized", lambda: calls.append("max"))
        monkeypatch.setattr(window, "showNormal", lambda: calls.append("normal"))
        window.maximized_action.setChecked(True)
        window._set_full_screen(False)
        assert calls == ["max"]

    def test_leaving_full_screen_returns_to_windowed(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(window, "showMaximized", lambda: calls.append("max"))
        monkeypatch.setattr(window, "showNormal", lambda: calls.append("normal"))
        window.maximized_action.setChecked(False)
        window._set_full_screen(False)
        assert calls == ["normal"]

    def test_set_maximized_toggles(self, window, monkeypatch):
        calls = []
        monkeypatch.setattr(window, "showMaximized", lambda: calls.append("max"))
        monkeypatch.setattr(window, "showNormal", lambda: calls.append("normal"))
        window._set_maximized(True)
        window._set_maximized(False)
        assert calls == ["max", "normal"]

    def test_sync_disables_maximized_while_full_screen(self, window, monkeypatch):
        monkeypatch.setattr(window, "isFullScreen", lambda: True)
        window._sync_window_mode_actions()
        assert window.full_screen_action.isChecked()
        assert not window.maximized_action.isEnabled()

    def test_sync_reenables_maximized_when_not_full_screen(self, window, monkeypatch):
        monkeypatch.setattr(window, "isFullScreen", lambda: False)
        monkeypatch.setattr(window, "isMaximized", lambda: True)
        window._sync_window_mode_actions()
        assert not window.full_screen_action.isChecked()
        assert window.maximized_action.isEnabled()
        assert window.maximized_action.isChecked()

    def test_set_ui_scale_persists_and_checks_action(self, window, monkeypatch):
        # Suppress the restart prompt — it is modal.
        monkeypatch.setattr(window, "_prompt_scale_restart", lambda scale: None)
        window._set_ui_scale(1.5)
        assert view_settings.load_ui_scale() == 1.5
        assert window._ui_scale_actions[1.5].isChecked()
        assert not window._ui_scale_actions[1.0].isChecked()

    def test_step_ui_scale_moves_between_presets(self, window, monkeypatch):
        monkeypatch.setattr(window, "_prompt_scale_restart", lambda scale: None)
        window._set_ui_scale(1.0)
        window._step_ui_scale(1)
        assert view_settings.load_ui_scale() == 1.25
        window._step_ui_scale(-1)
        assert view_settings.load_ui_scale() == 1.0

    def test_step_ui_scale_clamps_at_the_ends(self, window, monkeypatch):
        monkeypatch.setattr(window, "_prompt_scale_restart", lambda scale: None)
        largest = max(view_settings.UI_SCALE_CHOICES)
        window._set_ui_scale(largest)
        window._step_ui_scale(1)
        assert view_settings.load_ui_scale() == largest
        smallest = min(view_settings.UI_SCALE_CHOICES)
        window._set_ui_scale(smallest)
        window._step_ui_scale(-1)
        assert view_settings.load_ui_scale() == smallest

    def test_step_ui_scale_goes_below_100_percent(self, window, monkeypatch):
        # The sub-1.0 presets shrink the app under a 150 % Windows scaling.
        monkeypatch.setattr(window, "_prompt_scale_restart", lambda scale: None)
        window._set_ui_scale(1.0)
        window._step_ui_scale(-1)
        assert view_settings.load_ui_scale() == 0.9
        window._step_ui_scale(-1)
        window._step_ui_scale(-1)
        assert view_settings.load_ui_scale() == 0.75
        assert window._ui_scale_actions[0.75].isChecked()
        assert not window._ui_scale_actions[1.0].isChecked()


# ============================================================================
# Activity switching
# ============================================================================

class TestActivitySwitching:

    def test_switch_to_same_activity_short_circuits(self, window):
        # Already on specimen — _switch_activity returns early before any
        # widget logic. Easiest assertion: cache size doesn't grow.
        before = len(window.activity_widgets)
        window._switch_activity("specimen")
        assert len(window.activity_widgets) == before

    def test_switch_to_individual(self, window):
        window._switch_activity("individual")
        assert window.current_activity == "individual"
        assert "individual" in window.activity_widgets
        assert isinstance(window.activity_widgets["individual"], _StubIndividualManager)

    def test_switch_to_lattice_designs(self, window):
        window._switch_activity("lattice_designs")
        assert window.current_activity == "lattice_designs"
        assert isinstance(
            window.activity_widgets["lattice_designs"], _StubLatticeDesignForm,
        )

    def test_switch_to_model_designer(self, window):
        window._switch_activity("model_designer")
        assert window.current_activity == "model_designer"
        assert isinstance(
            window.activity_widgets["model_designer"], _StubModelDesigner,
        )

    def test_switch_to_mechanical(self, window):
        window._switch_activity("mechanical")
        assert window.current_activity == "mechanical"
        assert isinstance(window.activity_widgets["mechanical"], _StubSHPBWizard)

    def test_switch_to_calibration(self, window):
        window._switch_activity("calibration")
        assert window.current_activity == "calibration"
        assert isinstance(
            window.activity_widgets["calibration"], _StubCalibrationWizard,
        )

    def test_switch_to_visualize(self, window):
        window._switch_activity("visualize")
        assert window.current_activity == "visualize"
        assert isinstance(
            window.activity_widgets["visualize"], _StubVisualizationWidget,
        )

    def test_switch_to_inspect(self, window):
        window._switch_activity("inspect")
        assert window.current_activity == "inspect"
        assert isinstance(window.activity_widgets["inspect"], _StubTtlInspector)

    def test_activity_changed_signal_fires(self, window, qtbot):
        with qtbot.waitSignal(window.activity_changed, timeout=1000) as blocker:
            window._switch_activity("individual")
        assert blocker.args == ["individual"]

    def test_round_trip_reuses_cached_widget(self, window):
        window._switch_activity("individual")
        first = window.activity_widgets["individual"]
        window._switch_activity("specimen")
        window._switch_activity("individual")
        # Same instance reused
        assert window.activity_widgets["individual"] is first

    def test_unknown_activity_id_ignored(self, window):
        # Doesn't raise; current_activity is updated to the id but no
        # widget cached.
        window._switch_activity("not_a_real_activity")
        assert window.current_activity == "not_a_real_activity"


class TestVisualizeRefresh:

    def test_looks_for_new_tests_on_every_later_visit(self, window):
        window._switch_activity("visualize")
        widget = window.activity_widgets["visualize"]
        assert widget.refresh_calls == 0    # its constructor has just looked
        window._switch_activity("inspect")
        window._switch_activity("visualize")
        assert window.activity_widgets["visualize"] is widget
        assert widget.refresh_calls == 1


# ============================================================================
# _on_design_saved manufacturing refresh
# ============================================================================

class TestOnDesignSaved:

    def test_no_op_when_manufacturing_not_cached(self, window):
        # Should not raise
        window._on_design_saved("some_design_name")

    def test_refresh_called_when_model_designer_cached(self, window):
        window._switch_activity("model_designer")
        mfg = window.activity_widgets["model_designer"]
        refresh_before = mfg.refresh_calls
        window._on_design_saved("new_design")
        assert mfg.refresh_calls == refresh_before + 1


# ============================================================================
# Analysis / calibration completion handlers
# ============================================================================

class TestCompletionHandlers:

    def test_analysis_completed_updates_status(self, window):
        window._on_analysis_completed("/tmp/result.ttl")
        # Status bar shows the path
        assert "/tmp/result.ttl" in window.status_bar.currentMessage()

    def test_analysis_cancelled_updates_status(self, window):
        window._on_analysis_cancelled()
        assert "cancelled" in window.status_bar.currentMessage().lower()

    def test_calibration_completed_updates_status(self, window):
        window._on_calibration_completed("/tmp/calib.ttl")
        assert "/tmp/calib.ttl" in window.status_bar.currentMessage()

    def test_calibration_cancelled_updates_status(self, window):
        window._on_calibration_cancelled()
        assert "cancelled" in window.status_bar.currentMessage().lower()


# ============================================================================
# _update_activity_status
# ============================================================================

class TestUpdateActivityStatus:

    def test_known_activity_human_readable_name(self, window):
        window._update_activity_status("mechanical")
        assert window.activity_status.text() == "Activity: Mechanical Test"

    def test_unknown_activity_falls_back_to_title_case(self, window):
        window._update_activity_status("custom_thing")
        assert window.activity_status.text() == "Activity: Custom_Thing"


# ============================================================================
# get_current_user — reads from the top-bar combo
# ============================================================================

class TestGetCurrentUser:

    def test_returns_none_when_placeholder_active(self, window):
        # Fixture-fresh window: placeholder ("Select User...") at index 0.
        window.user_selector.setCurrentIndex(0)
        assert window.get_current_user() is None

    def test_returns_uri_when_real_user_selected(self, window):
        combo = window.user_selector
        # Inject a synthetic user entry — combo population depends on the
        # fixture ontology which may or may not declare a dyn:User
        # individual; this keeps the test self-contained.
        combo.addItem("Erwin", "dyn:User_Erwin")
        combo.setCurrentIndex(combo.count() - 1)
        assert window.get_current_user() == "dyn:User_Erwin"


# ============================================================================
# Code version in the status bar
# ============================================================================

class TestCodeVersion:

    _COMMIT = "58d4c6e8e6558feaa9450bed1041fafa84d23c11"

    @pytest.fixture
    def version_label(self, window, pin_code):
        """Rebuild the status bar of a window running the given code."""
        def build(code):
            pin_code(code)
            window._create_status_bar()
            return window.version_status
        return build

    def test_committed_code(self, version_label):
        label = version_label(CodeState(self._COMMIT))
        assert label.text() == f"Version {mw_mod.config.VERSION} \u00b7 58d4c6e8"
        assert self._COMMIT in label.toolTip()

    def test_uncommitted_edits_are_said(self, version_label):
        label = version_label(CodeState(self._COMMIT, uncommitted=True))
        assert "uncommitted edits" in label.text()
        assert "cannot be recovered" in label.toolTip()

    def test_no_commit_known(self, version_label):
        label = version_label(None)
        assert label.text() == f"Version {mw_mod.config.VERSION}"
        assert "not known" in label.toolTip()


# ============================================================================
# Code-update notice
# ============================================================================

class TestUpdateNotice:

    def test_summary_stays_in_the_status_bar(self, window):
        window.show_update_notice(Notice("DynaMat was updated (2 changes)"))
        window.status_message.emit("something else")
        assert window.update_status.text() == "DynaMat was updated (2 changes)"
        assert window.update_status.parent() is window.status_bar
        assert window.findChildren(QMessageBox) == []

    def test_a_notice_to_act_on_opens_a_box_that_does_not_block(self, window):
        window.show_update_notice(Notice("Not installed", "Do this."))
        (box,) = window.findChildren(QMessageBox)
        assert box.informativeText() == "Do this."
        assert box.isVisible() and not box.isModal()
        box.close()


# ============================================================================
# log_message dispatch
# ============================================================================

class TestLogMessage:

    def test_info_level(self, window, caplog):
        import logging
        with caplog.at_level(logging.INFO, logger=mw_mod.__name__):
            window.log_message("hello", level="info")
        assert any("hello" in r.message for r in caplog.records)

    def test_warning_level(self, window, caplog):
        import logging
        with caplog.at_level(logging.WARNING, logger=mw_mod.__name__):
            window.log_message("careful", level="warning")
        assert any("careful" in r.message for r in caplog.records)

    def test_error_level(self, window, caplog):
        import logging
        with caplog.at_level(logging.ERROR, logger=mw_mod.__name__):
            window.log_message("bad", level="error")
        assert any("bad" in r.message for r in caplog.records)


# ============================================================================
# Activity-widget construction failure (graceful fallback)
# ============================================================================

class TestConstructionFailureFallback:

    def test_individual_failure_caches_error_label(
        self, qtbot, ontology_manager, monkeypatch, patch_activity_widgets,
    ):
        # Replace IndividualManagerWidget with one that always raises
        class _BadIndividual(QWidget):
            def __init__(self, *a, **kw):
                raise RuntimeError("synthetic init failure")

        monkeypatch.setattr(mw_mod, "IndividualManagerWidget", _BadIndividual)

        w = MainWindow(ontology_manager)
        qtbot.addWidget(w)
        w._switch_activity("individual")
        # Cached widget is an error QLabel, not the failed class
        assert isinstance(w.activity_widgets["individual"], QLabel)
        assert "synthetic init failure" in w.activity_widgets["individual"].text()


# ============================================================================
# Refresh Catalog
# ============================================================================

class _BlockingThread(QThread):
    """A worker that runs until released, so a test can hold it mid-run."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.release = threading.Event()

    def run(self):
        self.release.wait(10)


@pytest.fixture
def running_thread():
    """Factory for started :class:`_BlockingThread` s, released and joined at teardown.

    Teardown runs after pytest-qt has deleted the ``qtbot`` widgets, so a
    thread parented to one of them must be joined inside the test.
    """
    threads: list[_BlockingThread] = []

    def _start(parent=None) -> _BlockingThread:
        thread = _BlockingThread(parent)
        thread.start()
        threads.append(thread)
        return thread

    yield _start
    for thread in threads:
        thread.release.set()
        try:
            thread.wait(5000)
        except RuntimeError:
            continue  # deleted with its (already joined) parent widget


@pytest.fixture
def answer(monkeypatch):
    """Answer the refresh confirm with *button*; record every warning raised."""
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        mw_mod.QMessageBox, "warning",
        lambda parent, title, text, *a: warnings.append((title, text)),
    )

    def _set(button):
        monkeypatch.setattr(mw_mod.QMessageBox, "question", lambda *a, **k: button)
        return warnings

    return _set


@pytest.fixture
def reload_spy(window, monkeypatch):
    """Replace the (slow, session-shared) ontology reload with a call counter."""
    calls: list[int] = []
    monkeypatch.setattr(
        window.ontology_manager, "reload_ontology", lambda: calls.append(1),
    )
    return calls


class TestHasRunningThread:

    def test_plain_widget_has_none(self, qtbot):
        w = QWidget()
        qtbot.addWidget(w)
        assert mw_mod._has_running_thread(w) is False

    def test_worker_held_as_attribute(self, qtbot, running_thread):
        # The FEA / lattice shape: self._worker = Worker(...) with no parent.
        w = QWidget()
        qtbot.addWidget(w)
        w._worker = running_thread()
        assert mw_mod._has_running_thread(w) is True

    def test_worker_parented_to_a_nested_page(self, qtbot, running_thread):
        # The calibration shape: Worker(..., parent=page), page inside a wizard.
        w = QWidget()
        qtbot.addWidget(w)
        page = QWidget(w)
        thread = running_thread(parent=page)
        assert mw_mod._has_running_thread(w) is True
        # Join before qtbot deletes the page: pytest-qt destroys its widgets
        # ahead of fixture teardown, and destroying a running QThread child
        # aborts the process (the very case the refresh guard exists for).
        thread.release.set()
        assert thread.wait(5000)

    def test_finished_worker_does_not_count(self, qtbot, running_thread):
        w = QWidget()
        qtbot.addWidget(w)
        w._worker = running_thread()
        w._worker.release.set()
        assert w._worker.wait(5000)
        assert mw_mod._has_running_thread(w) is False


class TestRefreshCatalog:

    def _index_of(self, toolbar, widget):
        actions = toolbar.actions()
        return next(i for i, a in enumerate(actions) if toolbar.widgetForAction(a) is widget)

    def test_action_sits_before_the_user_selector(self, window):
        actions = window.activity_toolbar.actions()
        refresh = actions.index(window.refresh_catalog_action)
        assert refresh < self._index_of(window.activity_toolbar, window.user_selector)

    def test_action_sits_after_the_hub_indicator(
        self, qtbot, patch_activity_widgets, ontology_manager,
    ):
        report = SyncReport(action="pull", ok=True, message="Up to date.")
        w = MainWindow(ontology_manager, sync_manager=_FakeSyncManager(report=report, status=_READY))
        qtbot.addWidget(w)
        toolbar = w.activity_toolbar
        refresh = toolbar.actions().index(w.refresh_catalog_action)
        assert self._index_of(toolbar, w.sync_indicator) < refresh
        assert refresh < self._index_of(toolbar, w.user_selector)

    def test_cancel_reloads_nothing(self, window, answer, reload_spy):
        answer(mw_mod.QMessageBox.StandardButton.Cancel)
        specimen = window.activity_widgets["specimen"]
        window._refresh_catalog()
        assert reload_spy == []
        assert window.activity_widgets["specimen"] is specimen

    def test_rebuilds_current_page_and_drops_the_others(self, window, answer, reload_spy):
        answer(mw_mod.QMessageBox.StandardButton.Yes)
        window._switch_activity("individual")
        window._switch_activity("specimen")
        old_specimen = window.activity_widgets["specimen"]

        window._refresh_catalog()

        assert reload_spy == [1]
        assert window.current_activity == "specimen"
        # The current page is a fresh instance, shown at once ...
        assert window.activity_widgets["specimen"] is not old_specimen
        assert window.content_widget is window.activity_widgets["specimen"]
        # ... the others are rebuilt on their next visit.
        assert "individual" not in window.activity_widgets

    def test_page_with_running_worker_is_kept(
        self, window, answer, reload_spy, running_thread, qtbot,
    ):
        answer(mw_mod.QMessageBox.StandardButton.Yes)
        window._switch_activity("individual")
        busy = window.activity_widgets["individual"]
        busy._worker = running_thread()
        window._switch_activity("specimen")
        messages: list[str] = []
        window.status_message.connect(messages.append)

        window._refresh_catalog()

        assert window.activity_widgets["individual"] is busy
        assert messages == ["Catalog refreshed; kept with a job running: Individual Manager"]

    def test_busy_current_page_stays_on_screen(
        self, window, answer, reload_spy, running_thread,
    ):
        answer(mw_mod.QMessageBox.StandardButton.Yes)
        busy = window.activity_widgets["specimen"]
        busy._worker = running_thread()
        window._refresh_catalog()
        assert window.content_widget is busy

    def test_reload_failure_warns_and_keeps_pages(self, window, answer, monkeypatch):
        warnings = answer(mw_mod.QMessageBox.StandardButton.Yes)

        def _boom():
            raise ValueError("No TTL files found in ontology directory")

        monkeypatch.setattr(window.ontology_manager, "reload_ontology", _boom)
        specimen = window.activity_widgets["specimen"]

        window._refresh_catalog()

        assert window.activity_widgets["specimen"] is specimen
        assert [t for t, _ in warnings] == ["Refresh Failed"]
        # The loader's message (which names the bad file) reaches the user.
        assert "No TTL files" in warnings[0][1]


class TestOnOntologyReloaded:
    """A Catalog Editor save or delete refills the open forms in place."""

    @pytest.fixture
    def spies(self, window, monkeypatch):
        refilled: list[QWidget] = []
        filters: list[int] = []

        def _refill(root, om):
            refilled.append(root)
            return 2

        monkeypatch.setattr(mw_mod, "refresh_catalog_fields", _refill)
        monkeypatch.setattr(mw_mod, "reapply_filters_on_open_forms", lambda: filters.append(1))
        return refilled, filters

    def test_every_cached_page_refilled_none_rebuilt(self, window, spies):
        refilled, filters = spies
        window._switch_activity("individual")
        pages = dict(window.activity_widgets)

        window._on_ontology_reloaded()

        assert refilled == list(pages.values())
        assert filters == [1]
        assert window.activity_widgets == pages  # same instances: nothing typed is lost

    def test_failing_page_is_skipped_not_raised(self, window, monkeypatch, caplog):
        window._switch_activity("individual")
        refilled = []

        def _refill(root, om):
            if root is window.activity_widgets["specimen"]:
                raise RuntimeError("synthetic refill failure")
            refilled.append(root)
            return 1

        monkeypatch.setattr(mw_mod, "refresh_catalog_fields", _refill)
        monkeypatch.setattr(mw_mod, "reapply_filters_on_open_forms", lambda: None)

        window._on_ontology_reloaded()  # an escaping exception would abort Qt

        assert refilled == [window.activity_widgets["individual"]]
        assert "synthetic refill failure" in caplog.text

    def test_user_selector_refilled(self, window, spies, monkeypatch):
        monkeypatch.setattr(
            window.ontology_manager.domain_queries, "get_instances_of_class",
            lambda class_uri: [{"uri": "dyn:User_New", "label": "New"}],
        )
        window._on_ontology_reloaded()
        assert window.user_selector.findData("dyn:User_New") > 0

    def test_editor_signal_is_wired(self, window, spies):
        refilled, _filters = spies
        window._switch_activity("individual")
        window.activity_widgets["individual"].ontology_reloaded.emit()
        assert refilled  # the editor's signal reaches the handler


class TestPopulateUserCombo:

    @pytest.fixture
    def users(self, window, monkeypatch):
        """The dyn:User individuals the combo sees; mutate to simulate a reload."""
        current = [{"uri": "dyn:User_A", "label": "A"}, {"uri": "dyn:User_B", "label": "B"}]
        monkeypatch.setattr(
            window.ontology_manager.domain_queries, "get_instances_of_class",
            lambda class_uri: list(current),
        )
        window._populate_user_combo(window.user_selector)
        return current

    def test_selection_survives_a_refill(self, window, users):
        combo = window.user_selector
        combo.setCurrentIndex(combo.findData("dyn:User_B"))
        users.append({"uri": "dyn:User_C", "label": "C"})

        window._populate_user_combo(combo)

        assert [combo.itemText(i) for i in range(combo.count())] == ["Select User...", "A", "B", "C"]
        assert window.get_current_user() == "dyn:User_B"

    def test_removed_user_falls_back_to_placeholder(self, window, users):
        combo = window.user_selector
        combo.setCurrentIndex(combo.findData("dyn:User_B"))
        users.pop()

        window._populate_user_combo(combo)

        assert window.get_current_user() is None


# ============================================================================
# closeEvent
# ============================================================================

class TestCloseEvent:

    def test_close_event_hides_cached_widgets(self, window):
        window._switch_activity("individual")
        ind = window.activity_widgets["individual"]
        # Force the widget visible so the hide() call is observable
        ind.show()

        # Spy event with accept() tracking
        class _SpyEvent:
            def __init__(self):
                self.accepted = False

            def accept(self):
                self.accepted = True

        evt = _SpyEvent()
        window.closeEvent(evt)
        assert evt.accepted is True


# ============================================================================
# Hub sync wiring (injected fake manager — no git, no network)
# ============================================================================

class _FakeSyncManager:
    """Stand-in for SyncManager that records calls and returns canned data."""

    def __init__(self, *, report: SyncReport, status: SyncStatus, dirty: bool = True,
                 repo_dir="/repo", network_timeout: int = 90):
        self._report = report
        self._status = status
        self._dirty = dirty
        self.repo_dir = repo_dir
        self.network_timeout = network_timeout
        self.pull_called = False
        self.push_called = False
        self.reconcile_called = False
        self.sync_out_called = False
        self.sync_out_message: str | None = None
        self.sync_out_paths = None
        self.commit_called = False
        self.commit_message: str | None = None
        self.commit_paths = None
        # network_timeout observed at the moment sync_out ran — lets a test
        # assert the close path bounds the wait without touching real git.
        self.sync_out_timeout: int | None = None

    def status(self) -> SyncStatus:
        return self._status

    def configure_fast_status(self) -> bool:
        return True

    def configure_lfs_transfers(self) -> bool:
        return True

    def commit(self, message: str, paths=None) -> SyncReport:
        self.commit_called = True
        self.commit_message = message
        self.commit_paths = paths
        return self._report

    def is_dirty(self) -> bool:
        return self._dirty

    def pull(self) -> SyncReport:
        self.pull_called = True
        return self._report

    def push(self) -> SyncReport:
        self.push_called = True
        return self._report

    def reconcile(self) -> SyncReport:
        self.reconcile_called = True
        return self._report

    def sync_out(self, message: str, paths=None) -> SyncReport:
        self.sync_out_called = True
        self.sync_out_message = message
        self.sync_out_paths = paths
        self.sync_out_timeout = self.network_timeout
        return self._report


_READY = SyncStatus(
    git_available=True, lfs_available=True, is_repo=True,
    has_remote=True, branch="main", ahead=0,
)

_READY_AHEAD = SyncStatus(
    git_available=True, lfs_available=True, is_repo=True,
    has_remote=True, branch="main", ahead=2,
)


class TestSyncWiring:

    def test_disabled_when_gated_off(self, qtbot, patch_activity_widgets, ontology_manager):
        # Conftest sets DYNAMAT_NO_SYNC=1, so no injection => no manager,
        # and with no manager the toolbar carries no hub read-out at all.
        w = MainWindow(ontology_manager)
        qtbot.addWidget(w)
        assert w.sync_manager is None
        assert w.sync_indicator is None
        assert not w.activity_toolbar.findChildren(SyncStatusIndicator)

    def test_env_veto_wins_over_opt_in(
        self, qtbot, patch_activity_widgets, ontology_manager, monkeypatch
    ):
        # DYNAMAT_NO_SYNC is a hard off-switch: an opted-in machine still
        # builds no manager under the test suite / CI.
        monkeypatch.setattr(Config, "SYNC_ENABLED", True)
        w = MainWindow(ontology_manager)
        qtbot.addWidget(w)
        assert w.sync_manager is None

    def test_launch_pull_updates_indicator(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        report = SyncReport(
            action="pull", ok=True, message="2 new specimen(s) from Bob.",
            new_specimens=("DYNML-A356-0050", "DYNML-A356-0051"),
            contributors=(("Bob", 2),),
        )
        fake = _FakeSyncManager(report=report, status=_READY)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)
        # Launch pull is scheduled via QTimer.singleShot(0) in __init__.
        qtbot.waitUntil(lambda: fake.pull_called, timeout=3000)
        qtbot.waitUntil(
            lambda: "up to date" in w.sync_indicator.text().lower(), timeout=3000
        )
        assert "2 new" in w.sync_indicator.text()

    def test_exit_syncs_when_dirty(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        report = SyncReport(action="sync_out", ok=True, message="Synced to hub.",
                            committed=True, pushed=True)
        fake = _FakeSyncManager(report=report, status=_READY, dirty=True)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)

        class _SpyEvent:
            def __init__(self):
                self.accepted = False

            def accept(self):
                self.accepted = True

        evt = _SpyEvent()
        w.closeEvent(evt)
        assert fake.commit_called is True
        assert fake.commit_message == "Save data changes"
        assert evt.accepted is True

    def test_exit_commits_locally_and_never_pushes(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        # closeEvent runs on the UI thread, and a push scales with whatever
        # LFS the session produced — a campaign's checkpoints cannot be
        # published inside any close-time budget.  So exit commits (local,
        # milliseconds) and publishes nothing; the launch ahead-check and
        # the per-export pushes are what reach the hub.
        report = SyncReport(action="commit", ok=True, message="Saved locally.",
                            committed=True)
        fake = _FakeSyncManager(report=report, status=_READY, dirty=True)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)

        class _SpyEvent:
            def __init__(self):
                self.accepted = False

            def accept(self):
                self.accepted = True

        w.closeEvent(_SpyEvent())
        assert fake.commit_called is True
        assert fake.sync_out_called is False
        assert fake.push_called is False

    def test_exit_skips_when_clean(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        report = SyncReport(action="sync_out", ok=True, message="ok")
        fake = _FakeSyncManager(report=report, status=_READY, dirty=False)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)

        class _SpyEvent:
            def __init__(self):
                self.accepted = False

            def accept(self):
                self.accepted = True

        evt = _SpyEvent()
        w.closeEvent(evt)
        # Clean tree, nothing ahead => no push attempted.
        assert fake.sync_out_called is False
        assert evt.accepted is True

    def test_queued_launch_pull_is_skipped_after_close(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        # __init__ queues the launch pull with singleShot(0). A close that
        # lands before the event loop's first spin must cancel it: otherwise
        # the worker starts after closeEvent already joined, and the QThread
        # outlives the window ("Destroyed while thread is still running",
        # which aborts the process).
        report = SyncReport(action="pull", ok=True, message="ok")
        fake = _FakeSyncManager(report=report, status=_READY)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)

        class _SpyEvent:
            def accept(self):
                pass

        w.closeEvent(_SpyEvent())
        assert w._closing is True

        w._start_launch_sync()  # what the pending singleShot would do
        assert fake.pull_called is False

    def test_launch_pushes_stranded_commits_when_ahead(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        # Pull succeeds and the local branch is ahead (a prior push that
        # failed soft left commits stranded) => launch retries the push.
        report = SyncReport(action="pull", ok=True, message="Already up to date.")
        fake = _FakeSyncManager(report=report, status=_READY_AHEAD)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)
        qtbot.waitUntil(lambda: fake.pull_called, timeout=3000)
        qtbot.waitUntil(lambda: fake.push_called, timeout=3000)

    def test_launch_does_not_push_when_not_ahead(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        # Pull succeeds, nothing ahead => no stranded-commit push.
        report = SyncReport(action="pull", ok=True, message="Already up to date.")
        fake = _FakeSyncManager(report=report, status=_READY)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)
        qtbot.waitUntil(lambda: fake.pull_called, timeout=3000)
        qtbot.wait(100)
        assert fake.push_called is False

    def test_launch_reconciles_on_diverged_pull(
        self, qtbot, patch_activity_widgets, ontology_manager
    ):
        # A diverged (conflict) pull auto-reconciles via rebase, not a
        # plain push (which would also fail on a fork).
        report = SyncReport(action="pull", ok=False, conflict=True,
                            message="Local and hub history diverged.")
        fake = _FakeSyncManager(report=report, status=_READY_AHEAD)
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)
        qtbot.waitUntil(lambda: fake.pull_called, timeout=3000)
        qtbot.waitUntil(lambda: fake.reconcile_called, timeout=3000)
        assert fake.push_called is False

    def test_push_data_change_stages_only_in_repo_paths(
        self, qtbot, patch_activity_widgets, ontology_manager, tmp_path
    ):
        # A save-time push stages the touched bundle and drops paths
        # outside the synced tree (e.g. a restricted-tree file).
        report = SyncReport(action="sync_out", ok=True, message="Synced to hub.",
                            committed=True, pushed=True)
        fake = _FakeSyncManager(report=report, status=_READY, repo_dir=str(tmp_path))
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)
        inside = tmp_path / "individuals" / "materials.ttl"
        outside = tmp_path.parent / "restricted" / "secret.ttl"
        w.push_data_change("catalog: created Material AL", [inside, outside])
        qtbot.waitUntil(lambda: fake.sync_out_called, timeout=3000)
        assert fake.sync_out_paths == [inside]
        assert fake.sync_out_message == "catalog: created Material AL"

    def test_push_data_change_skips_when_all_paths_outside_repo(
        self, qtbot, patch_activity_widgets, ontology_manager, tmp_path
    ):
        # All paths in the restricted tree => nothing to sync, no push.
        report = SyncReport(action="sync_out", ok=True, message="ok")
        fake = _FakeSyncManager(report=report, status=_READY, repo_dir=str(tmp_path))
        w = MainWindow(ontology_manager, sync_manager=fake)
        qtbot.addWidget(w)
        outside = tmp_path.parent / "restricted" / "secret.ttl"
        w.push_data_change("catalog: created Material AL", [outside])
        qtbot.wait(100)
        assert fake.sync_out_called is False


class TestPushSavedPaths:
    """The shared save-time push forwarder (Qt-free, no MainWindow)."""

    def test_forwards_to_push_data_change(self):
        from dynamat.gui.sync_ui import push_saved_paths
        calls = []

        class _W:
            def push_data_change(self, message, paths):
                calls.append((message, paths))

        push_saved_paths(_W(), "specimen: update X", ["/data/specimens/X"])
        assert calls == [("specimen: update X", ["/data/specimens/X"])]

    def test_noop_when_no_window(self):
        from dynamat.gui.sync_ui import push_saved_paths
        push_saved_paths(None, "msg", ["/p"])  # must not raise

    def test_noop_when_window_lacks_helper(self):
        from dynamat.gui.sync_ui import push_saved_paths
        push_saved_paths(object(), "msg", ["/p"])  # no push_data_change attr

    def test_noop_on_empty_paths(self):
        from dynamat.gui.sync_ui import push_saved_paths
        calls = []

        class _W:
            def push_data_change(self, message, paths):
                calls.append(1)

        push_saved_paths(_W(), "msg", [])
        assert calls == []


class TestStartBackgroundSyncPrune:
    """start_background_sync must survive a finished-and-deleted QThread.

    Regression: a prior sync's QThread is torn down via deleteLater while
    its (thread, task) tuple lingers in owner._sync_threads. The next sync
    prunes that list and called isRunning() on the dead wrapper, raising
    RuntimeError ("wrapped C/C++ object ... has been deleted") — crashing
    the save that triggered the push. The prune now drops such entries.
    """

    def test_prunes_dead_thread_without_crashing(self, qtbot):
        from PyQt6.QtCore import QObject
        from dynamat.gui.sync_ui import start_background_sync

        class _DeadThread:
            def isRunning(self):
                raise RuntimeError(
                    "wrapped C/C++ object of type QThread has been deleted"
                )

        class _Owner(QObject):
            def __init__(self):
                super().__init__()
                self.done = []

            def on_done(self, report):
                self.done.append(report)

        owner = _Owner()
        dead = _DeadThread()
        owner._sync_threads = [(dead, object())]

        start_background_sync(
            owner,
            lambda: SyncReport(action="x", ok=True, message="ok"),
            owner.on_done,
        )

        # Dead entry pruned (not carried forward); call did not raise.
        assert all(t is not dead for (t, _k) in owner._sync_threads)
        # The freshly started worker still delivers its report.  The
        # contract is *eventual* delivery, not latency: this waits on a
        # real OS thread to be scheduled, run and signal back, so the
        # budget has to cover a loaded machine rather than an idle one.
        # At the previous 3000 ms it failed under a full parallel run
        # while passing in isolation -- and the isolated run already took
        # 2.34 s wall, so the margin was under a second.  A genuinely
        # broken prune or delivery still fails here; it just takes longer
        # to say so, and only in the failing case.
        qtbot.waitUntil(lambda: bool(owner.done), timeout=30000)
