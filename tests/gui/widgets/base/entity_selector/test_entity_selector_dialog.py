"""Unit tests for dynamat.gui.widgets.base.entity_selector.entity_selector_dialog.

``EntitySelectorDialog`` is a modal Load/Cancel wrapper around
``EntitySelectorWidget``. Tests stub the embedded selector with a
lightweight ``QWidget`` carrying the four signals + the few methods
the dialog reads (``get_selected_entity``, ``load_full_entity_data``,
``refresh``) so the heavy selector subsystem stays out of these
tests.

Validates that:
- Construction wires the window title, modal flag, and the embedded
  selector instance (accessible via :meth:`get_selector`).
- The Load button starts disabled and is enabled by the first
  ``selection_changed`` signal from the embedded selector.
- Double-clicking a row (``entity_selected`` signal) accepts the
  dialog and stores the emitted dict.
- Clicking Load fetches the full entity data via
  ``load_full_entity_data`` and accepts; ``file_path`` from the
  shallow metadata is preserved.
- Clicking Load when the loader returns nothing falls back to the
  shallow metadata.
- Clicking Load with no selection opens a warning (which we patch
  to a no-op) and leaves the dialog open with no selection.
- The static :meth:`select_entity` returns the selected dict on
  Accepted exec and ``None`` on Rejected.
- :meth:`get_selected_data` returns ``None`` before any selection
  fires.
- :meth:`refresh` delegates to the embedded selector.
"""

from __future__ import annotations

import types
from typing import Any, Dict, Optional

import pytest
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDialog, QMessageBox, QWidget

from dynamat.gui.widgets.base.entity_selector import entity_selector_dialog
from dynamat.gui.widgets.base.entity_selector.entity_selector_config import (
    EntitySelectorConfig,
)
from dynamat.gui.widgets.base.entity_selector.entity_selector_dialog import (
    EntitySelectorDialog,
)


# ============================================================================
# Stub embedded selector
# ============================================================================

class _StubSelector(QWidget):
    """Stand-in for EntitySelectorWidget — only carries what the dialog reads."""

    entity_selected = pyqtSignal(dict)
    selection_changed = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)
    loading_started = pyqtSignal()
    loading_finished = pyqtSignal(int)

    def __init__(self, config=None, query_builder=None, ontology_manager=None, parent=None):
        super().__init__(parent)
        self.config = config
        self.query_builder = query_builder
        self.ontology_manager = ontology_manager
        self._selected_entity: Optional[Dict[str, Any]] = None
        self._full_data_response: Optional[Dict[str, Any]] = None
        self.refresh_calls = 0

    def get_selected_entity(self) -> Optional[Dict[str, Any]]:
        return self._selected_entity

    def load_full_entity_data(self, uri: str) -> Optional[Dict[str, Any]]:
        return self._full_data_response

    def refresh(self):
        self.refresh_calls += 1


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def patch_selector(monkeypatch):
    """Replace the imported EntitySelectorWidget with the stub."""
    monkeypatch.setattr(
        entity_selector_dialog, "EntitySelectorWidget", _StubSelector,
    )


@pytest.fixture
def silence_message_box(monkeypatch):
    """Patch the modal warning popups so they never block."""
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: None)


@pytest.fixture
def dialog(qtbot, patch_selector):
    cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
    d = EntitySelectorDialog(config=cfg)
    qtbot.addWidget(d)
    return d


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_default_title(self, dialog):
        assert dialog.windowTitle() == "Select Entity"

    def test_custom_title(self, qtbot, patch_selector):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        d = EntitySelectorDialog(config=cfg, title="Load Specimen")
        qtbot.addWidget(d)
        assert d.windowTitle() == "Load Specimen"

    def test_is_modal(self, dialog):
        assert dialog.isModal() is True

    def test_get_selector_returns_embedded_widget(self, dialog):
        assert isinstance(dialog.get_selector(), _StubSelector)

    def test_selected_data_starts_none(self, dialog):
        assert dialog.get_selected_data() is None

    def test_load_button_starts_disabled(self, dialog):
        assert dialog._load_button.isEnabled() is False


# ============================================================================
# Selection enables Load button
# ============================================================================

class TestLoadButtonGating:

    def test_selection_changed_enables_load(self, dialog):
        dialog.get_selector().selection_changed.emit({"uri": "dyn:X"})
        assert dialog._load_button.isEnabled() is True


# ============================================================================
# Double-click accepts
# ============================================================================

class TestDoubleClickAccept:

    def test_entity_selected_signal_accepts_dialog(self, dialog):
        payload = {"uri": "dyn:X", "name": "X"}
        dialog.get_selector().entity_selected.emit(payload)
        # Dialog is accepted; selected data stored
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.get_selected_data() == payload


# ============================================================================
# Load button click — happy path + fallback
# ============================================================================

class TestLoadButton:

    def test_load_uses_full_entity_data_when_available(self, dialog):
        selector = dialog.get_selector()
        selector._selected_entity = {"uri": "dyn:X", "file_path": "/tmp/x.ttl"}
        selector._full_data_response = {"uri": "dyn:X", "extra": "rich"}

        dialog._on_load_clicked()

        data = dialog.get_selected_data()
        assert data["uri"] == "dyn:X"
        assert data["extra"] == "rich"
        # file_path forwarded from the shallow metadata
        assert data["file_path"] == "/tmp/x.ttl"
        assert dialog.result() == QDialog.DialogCode.Accepted

    def test_load_falls_back_to_shallow_metadata_when_full_missing(self, dialog):
        selector = dialog.get_selector()
        shallow = {"uri": "dyn:X", "file_path": "/tmp/x.ttl"}
        selector._selected_entity = shallow
        selector._full_data_response = None

        dialog._on_load_clicked()

        assert dialog.get_selected_data() == shallow
        assert dialog.result() == QDialog.DialogCode.Accepted

    def test_load_with_no_selection_warns_and_stays_open(
        self, dialog, silence_message_box,
    ):
        # No selection set on the stub selector
        dialog._on_load_clicked()
        # Not accepted; result still default (0)
        assert dialog.result() != QDialog.DialogCode.Accepted
        assert dialog.get_selected_data() is None

    def test_load_without_uri_falls_back_to_shallow(self, dialog):
        # Shallow metadata missing 'uri' — should still fall back
        selector = dialog.get_selector()
        shallow = {"name": "no-uri", "file_path": "x"}
        selector._selected_entity = shallow

        dialog._on_load_clicked()
        assert dialog.get_selected_data() == shallow
        assert dialog.result() == QDialog.DialogCode.Accepted


# ============================================================================
# refresh delegation
# ============================================================================

class TestRefreshDelegation:

    def test_refresh_calls_through(self, dialog):
        dialog.refresh()
        assert dialog.get_selector().refresh_calls == 1


# ============================================================================
# Static select_entity helper
# ============================================================================

class TestSelectEntityStatic:

    def test_accepted_returns_selected_data(self, qtbot, patch_selector, monkeypatch):
        # Make exec() auto-accept after a fake "double-click"
        original_exec = EntitySelectorDialog.exec

        def fake_exec(self):
            # Simulate a double-click selection then accept
            self.get_selector().entity_selected.emit({"uri": "dyn:X"})
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(EntitySelectorDialog, "exec", fake_exec)

        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        result = EntitySelectorDialog.select_entity(config=cfg)
        assert result == {"uri": "dyn:X"}

    def test_rejected_returns_none(self, qtbot, patch_selector, monkeypatch):
        monkeypatch.setattr(
            EntitySelectorDialog, "exec",
            lambda self: QDialog.DialogCode.Rejected,
        )
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        result = EntitySelectorDialog.select_entity(config=cfg)
        assert result is None


# ============================================================================
# Error surfacing — wired via QMessageBox.warning
# ============================================================================

class TestErrorSurfacing:

    def test_error_signal_routes_to_message_box(self, dialog, monkeypatch):
        calls = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda *args, **kwargs: calls.append((args, kwargs)),
        )
        dialog.get_selector().error_occurred.emit("disk full")
        assert len(calls) == 1
        # Args: (parent, title, message)
        assert "disk full" in calls[0][0][2]


# ============================================================================
# Header widget + rebuild_selector (kind-chooser support)
# ============================================================================

class TestHeaderWidgetAndRebuild:
    """Additive hooks for a caller-owned chooser on the dialog's search bar.

    ``header_widget`` inserts a caller widget above the embedded
    selector; ``rebuild_selector`` swaps the embedded selector for a new
    source without reopening the dialog. Both are opt-in — the standard
    single-class dialog never touches them. Used by the Batch Model
    Designer's Manufacturing/FEA kind chooser.
    """

    def test_header_widget_is_child_of_dialog(self, qtbot, patch_selector):
        header = QWidget()
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        d = EntitySelectorDialog(config=cfg, header_widget=header)
        qtbot.addWidget(d)
        # The header was re-parented into the dialog's layout.
        assert header.parent() is d

    def test_rebuild_selector_swaps_embedded_instance(self, qtbot, patch_selector):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        d = EntitySelectorDialog(config=cfg)
        qtbot.addWidget(d)
        original = d.get_selector()

        new_cfg = EntitySelectorConfig(class_uri="dyn:ModelInstance")
        d.rebuild_selector(new_cfg)

        swapped = d.get_selector()
        assert swapped is not original
        assert isinstance(swapped, _StubSelector)
        # New config is adopted; the swapped-in selector carries it.
        assert d.config is new_cfg
        assert swapped.config is new_cfg

    def test_rebuild_resets_load_button(self, qtbot, patch_selector):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        d = EntitySelectorDialog(config=cfg)
        qtbot.addWidget(d)
        # Enable Load via a selection, then rebuild — it must reset.
        d.get_selector().selection_changed.emit({"uri": "dyn:X"})
        assert d._load_button.isEnabled() is True

        d.rebuild_selector(EntitySelectorConfig(class_uri="dyn:ModelInstance"))
        assert d._load_button.isEnabled() is False

    def test_rebuilt_selector_signals_wired(self, qtbot, patch_selector):
        """Signals on the swapped-in selector drive the dialog (load gating)."""
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        d = EntitySelectorDialog(config=cfg)
        qtbot.addWidget(d)
        d.rebuild_selector(EntitySelectorConfig(class_uri="dyn:ModelInstance"))
        # selection_changed on the NEW selector still enables Load.
        d.get_selector().selection_changed.emit({"uri": "dyn:Y"})
        assert d._load_button.isEnabled() is True
