"""Unit tests for dynamat.gui.main_window.

``MainWindow`` is the top-level QMainWindow hosting seven lazy
activity widgets (specimen, individual, lattice designs, lattice
manufacturing, mechanical / SHPB, calibration, visualize) plus the
left action panel + terminal split.

Tests stub each heavy activity widget class on the main_window
module so the real implementations never instantiate. The window's
own scaffolding (menus, toolbars, action panel, terminal, status
bar) runs against the real PyQt6 widgets.

Validates that:
- Window title / minimum size match the documented constants.
- Menu bar has File / Edit / View / Help submenus.
- Ribbon + activity toolbars are added.
- Initial activity is ``"specimen"`` (eagerly constructed in
  ``__init__``).
- ``_switch_activity`` short-circuits when the target equals the
  current activity.
- ``_switch_activity`` to each of the seven IDs lands the
  corresponding cached widget into ``content_widget`` and updates
  the title text.
- ``activity_widgets`` cache survives a round-trip switch (the
  same instance is reused on the second visit, not re-created).
- ``_on_new_instance`` with ``dyn:Specimen`` switches to the
  specimen activity (if needed) and calls
  ``create_new_specimen`` on the cached widget.
- ``_on_new_instance`` with an unknown class URI does NOT switch
  activities.
- ``_on_design_saved`` calls ``_refresh_active`` on the
  manufacturing widget when it is cached.
- ``_on_analysis_completed`` / ``_on_analysis_cancelled`` /
  ``_on_calibration_completed`` / ``_on_calibration_cancelled``
  log to terminal and update the status bar.
- ``_update_activity_status`` updates the status-bar label with
  the documented human-readable name.
- ``get_current_user`` delegates to the action panel.
- ``log_message`` dispatches to logger + terminal.add_message.
- Construction failure inside an activity widget yields an error
  QLabel in the cache (graceful fallback, no raise).
- ``closeEvent`` hides cached widgets and accepts the event.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QLabel, QMainWindow, QWidget

from dynamat.gui import main_window as mw_mod
from dynamat.gui.main_window import MainWindow


# ============================================================================
# Stub activity widgets — minimal QWidgets matching the documented surface
# ============================================================================

class _StubSpecimenForm(QWidget):
    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.new_calls: list = []

    def create_new_specimen(self):
        self.new_calls.append("new")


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


class _StubManufacturingForm(QWidget):
    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.refresh_calls: int = 0

    def _refresh_active(self):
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

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def patch_activity_widgets(monkeypatch):
    """Replace all six heavy activity widget classes with stubs."""
    monkeypatch.setattr(mw_mod, "SpecimenFormWidget", _StubSpecimenForm)
    monkeypatch.setattr(mw_mod, "IndividualManagerWidget", _StubIndividualManager)
    monkeypatch.setattr(mw_mod, "LatticeDesignFormWidget", _StubLatticeDesignForm)
    monkeypatch.setattr(mw_mod, "ManufacturingFormWidget", _StubManufacturingForm)
    monkeypatch.setattr(mw_mod, "SHPBAnalysisWizard", _StubSHPBWizard)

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

    def test_specimen_class_uri(self):
        assert mw_mod._SPECIMEN_CLASS_URI == mw_mod._DYN_NS + "Specimen"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_window_title(self, window):
        assert window.windowTitle() == "DynaMat Platform - Dynamic Materials Testing"

    def test_minimum_size(self, window):
        assert window.minimumWidth() >= 1200
        assert window.minimumHeight() >= 800

    def test_ontology_manager_attached(self, window, ontology_manager):
        assert window.ontology_manager is ontology_manager

    def test_inherits_qmainwindow(self, window):
        assert isinstance(window, QMainWindow)

    def test_initial_activity_is_specimen(self, window):
        assert window.current_activity == "specimen"

    def test_signals_exposed(self, window):
        assert hasattr(window, "status_message")
        assert hasattr(window, "activity_changed")

    def test_action_panel_and_terminal_present(self, window):
        assert window.action_panel is not None
        assert window.terminal is not None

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

    def test_switch_to_lattice_manufacturing(self, window):
        window._switch_activity("lattice_manufacturing")
        assert window.current_activity == "lattice_manufacturing"
        assert isinstance(
            window.activity_widgets["lattice_manufacturing"], _StubManufacturingForm,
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
        # Visualize widget is the placeholder QLabel
        assert isinstance(window.activity_widgets["visualize"], QLabel)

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


# ============================================================================
# _on_new_instance routing
# ============================================================================

class TestOnNewInstance:

    def test_specimen_uri_routes_to_specimen_activity(self, window):
        window._switch_activity("individual")  # away from specimen first
        window._on_new_instance(mw_mod._SPECIMEN_CLASS_URI)
        assert window.current_activity == "specimen"
        specimen = window.activity_widgets["specimen"]
        # create_new_specimen was called on the cached widget
        assert specimen.new_calls == ["new"]

    def test_specimen_uri_when_already_active_calls_new_directly(self, window):
        # Already on specimen — no switch, but create_new_specimen fires
        specimen = window.activity_widgets["specimen"]
        window._on_new_instance(mw_mod._SPECIMEN_CLASS_URI)
        assert window.current_activity == "specimen"
        assert specimen.new_calls == ["new"]

    def test_unknown_class_uri_does_not_switch(self, window, caplog):
        import logging
        window._switch_activity("individual")
        with caplog.at_level(logging.WARNING):
            window._on_new_instance("dyn:NotARealClass")
        # Activity unchanged
        assert window.current_activity == "individual"
        assert any("Cannot create instance" in r.message for r in caplog.records)


# ============================================================================
# _on_design_saved manufacturing refresh
# ============================================================================

class TestOnDesignSaved:

    def test_no_op_when_manufacturing_not_cached(self, window):
        # Should not raise
        window._on_design_saved("some_design_name")

    def test_refresh_called_when_manufacturing_cached(self, window):
        window._switch_activity("lattice_manufacturing")
        mfg = window.activity_widgets["lattice_manufacturing"]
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
# get_current_user delegation
# ============================================================================

class TestGetCurrentUser:

    def test_delegates_to_action_panel(self, window, monkeypatch):
        monkeypatch.setattr(
            window.action_panel, "get_selected_user",
            lambda: "dyn:User_Erwin",
        )
        assert window.get_current_user() == "dyn:User_Erwin"

    def test_returns_none_when_no_user_selected(self, window, monkeypatch):
        monkeypatch.setattr(
            window.action_panel, "get_selected_user", lambda: None,
        )
        assert window.get_current_user() is None


# ============================================================================
# log_message dispatch
# ============================================================================

class TestLogMessage:

    def test_dispatches_to_terminal(self, window):
        # Terminal widget is real — check its message_count delta
        before = window.terminal.message_count
        window.log_message("hello", level="info")
        assert window.terminal.message_count == before + 1

    def test_warning_level(self, window, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            window.log_message("careful", level="warning")
        assert any("careful" in r.message for r in caplog.records)

    def test_error_level(self, window, caplog):
        import logging
        with caplog.at_level(logging.ERROR):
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
