"""Unit tests for dynamat.gui.widgets.action_panel.

``ActionPanelWidget`` is the left-side chrome with the user
selector, quick-action buttons, and recent-files list. Tests use
``qtbot`` and the real session ``ontology_manager`` so the user
combo gets populated from actual ``dyn:User`` individuals.

Validates that:
- Module constants pin the canonical class URIs (``dyn:User``,
  ``dyn:Specimen``) and the recent-files cap (``_MAX_RECENT_FILES``
  = 10).
- Construction populates ``user_selector`` with the placeholder at
  index 0 and the real users at indices ≥ 1. Each entry stores the
  ``dyn:User`` URI as item data.
- ``get_selected_user`` returns ``None`` for the placeholder and
  the real URI when a user is selected.
- Selecting a real user emits ``user_changed`` with the URI.
- The placeholder index does NOT emit ``user_changed``.
- ``new_instance`` fires with ``dyn:Specimen`` URI when the "New
  Specimen" button is clicked. ("New Test" is disabled — pinned.)
- ``recent_file_opened`` fires with the file path when an entry is
  double-clicked.
- ``_add_recent_file`` deduplicates: re-adding an existing path
  moves it to position 0 without growing the list.
- ``_add_recent_file`` caps the list at ``_MAX_RECENT_FILES`` —
  adding an 11th entry drops the oldest.
- ``_clear_recent_files`` empties both the list and the
  ``QListWidget``.
- ``_load_recent_files`` starts empty (placeholder for future
  persistent settings hook).
- The "Search Database" and "Validate All" buttons are present
  (they pop placeholder QMessageBox dialogs, patched here so they
  don't block).
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QMessageBox, QPushButton

from dynamat.gui.widgets.action_panel import (
    ActionPanelWidget,
    _MAX_RECENT_FILES,
    _SPECIMEN_CLASS_URI,
    _USER_CLASS_URI,
)


# ============================================================================
# Module constants
# ============================================================================

class TestModuleConstants:

    def test_user_class_uri(self):
        assert _USER_CLASS_URI == "https://dynamat.utep.edu/ontology#User"

    def test_specimen_class_uri(self):
        assert _SPECIMEN_CLASS_URI == "https://dynamat.utep.edu/ontology#Specimen"

    def test_max_recent_files(self):
        assert _MAX_RECENT_FILES == 10


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def silence_messagebox(monkeypatch):
    """Patch the modal info popup so search/validate buttons never block."""
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)


@pytest.fixture
def panel(qtbot, ontology_manager):
    p = ActionPanelWidget(ontology_manager)
    qtbot.addWidget(p)
    return p


def _button_by_text(panel: ActionPanelWidget, text: str) -> QPushButton:
    return next(
        btn for btn in panel.findChildren(QPushButton)
        if btn.text() == text
    )


# ============================================================================
# Construction + user combo population
# ============================================================================

class TestUserSelector:

    def test_user_combo_exists(self, panel):
        assert panel.user_selector is not None

    def test_placeholder_at_index_zero(self, panel):
        assert panel.user_selector.itemText(0) == "Select User..."

    def test_real_users_after_placeholder(self, panel):
        # Ontology ships at least User_ErwinCazares — the combo must
        # have more than just the placeholder.
        assert panel.user_selector.count() > 1

    def test_user_item_data_carries_uri(self, panel):
        # Index 1 is the first real user
        uri = panel.user_selector.itemData(1)
        assert isinstance(uri, str)
        assert uri.startswith("https://dynamat.utep.edu/ontology#User_")


# ============================================================================
# get_selected_user
# ============================================================================

class TestGetSelectedUser:

    def test_placeholder_returns_none(self, panel):
        panel.user_selector.setCurrentIndex(0)
        assert panel.get_selected_user() is None

    def test_real_user_returns_uri(self, panel):
        panel.user_selector.setCurrentIndex(1)
        uri = panel.get_selected_user()
        assert uri is not None
        assert "User_" in uri


# ============================================================================
# user_changed signal
# ============================================================================

class TestUserChangedSignal:

    def test_signal_fires_for_real_user(self, panel, qtbot):
        with qtbot.waitSignal(panel.user_changed, timeout=1000) as blocker:
            panel.user_selector.setCurrentIndex(1)
        assert blocker.args[0].startswith("https://dynamat.utep.edu/ontology#User_")

    def test_placeholder_index_does_not_emit(self, panel, qtbot):
        panel.user_selector.setCurrentIndex(1)  # real first
        # Now flip back to placeholder — no signal should fire
        received = []
        panel.user_changed.connect(lambda uri: received.append(uri))
        panel.user_selector.setCurrentIndex(0)
        assert received == []


# ============================================================================
# Quick action buttons
# ============================================================================

class TestQuickActions:

    def test_new_specimen_button_emits_new_instance(self, panel, qtbot):
        btn = _button_by_text(panel, "New Specimen")
        with qtbot.waitSignal(panel.new_instance, timeout=1000) as blocker:
            btn.click()
        assert blocker.args[0] == _SPECIMEN_CLASS_URI

    def test_new_test_button_disabled(self, panel):
        btn = _button_by_text(panel, "New Test")
        assert btn.isEnabled() is False

    def test_search_button_opens_dialog(self, panel, silence_messagebox):
        btn = _button_by_text(panel, "Search Database")
        # Should not raise — info popup is patched.
        btn.click()

    def test_validate_button_opens_dialog(self, panel, silence_messagebox):
        btn = _button_by_text(panel, "Validate All")
        btn.click()


# ============================================================================
# Recent files: add / dedup / cap / clear
# ============================================================================

class TestRecentFiles:

    def test_starts_empty(self, panel):
        assert panel.recent_files == []
        assert panel.recent_list.count() == 0

    def test_add_promotes_to_front(self, panel):
        panel._add_recent_file("/a.ttl")
        panel._add_recent_file("/b.ttl")
        panel._add_recent_file("/c.ttl")
        assert panel.recent_files == ["/c.ttl", "/b.ttl", "/a.ttl"]

    def test_dedup_moves_existing_to_front(self, panel):
        panel._add_recent_file("/a.ttl")
        panel._add_recent_file("/b.ttl")
        panel._add_recent_file("/a.ttl")  # re-add
        assert panel.recent_files == ["/a.ttl", "/b.ttl"]
        # No duplicate row in the list widget
        assert panel.recent_list.count() == 2

    def test_cap_drops_oldest_at_max_plus_one(self, panel):
        for i in range(_MAX_RECENT_FILES + 5):
            panel._add_recent_file(f"/file_{i}.ttl")
        assert len(panel.recent_files) == _MAX_RECENT_FILES
        # Oldest file (index 0) should have been dropped
        assert "/file_0.ttl" not in panel.recent_files
        # Newest is at front
        assert panel.recent_files[0] == f"/file_{_MAX_RECENT_FILES + 4}.ttl"

    def test_clear_empties_list_and_widget(self, panel):
        panel._add_recent_file("/a.ttl")
        panel._add_recent_file("/b.ttl")
        panel._clear_recent_files()
        assert panel.recent_files == []
        assert panel.recent_list.count() == 0

    def test_double_click_emits_recent_file_opened(self, panel, qtbot):
        panel._add_recent_file("/special.ttl")
        item = panel.recent_list.item(0)
        with qtbot.waitSignal(panel.recent_file_opened, timeout=1000) as blocker:
            panel._open_recent_file(item)
        assert blocker.args[0] == "/special.ttl"


# ============================================================================
# Layout shape
# ============================================================================

class TestLayout:

    def test_contains_all_four_section_groupboxes(self, panel):
        from PyQt6.QtWidgets import QGroupBox
        titles = [g.title() for g in panel.findChildren(QGroupBox)]
        # "Current User", "Quick Actions", "Recent Files" should all be present.
        assert "Current User" in titles
        assert "Quick Actions" in titles
        assert "Recent Files" in titles
