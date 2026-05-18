"""Unit tests for dynamat.gui.widgets.terminal_widget.

``TerminalWidget`` is a color-coded log viewer (timestamp + severity)
rendered on the main window's right chrome. Tests use ``qtbot`` for
QApplication lifecycle and ``tmp_path`` for export-log assertions.

Validates that:
- ``_LEVEL_COLORS`` module dict maps the five documented levels
  (info / success / warning / error / debug) to hex strings.
- Construction sets defaults (``max_messages=1000``,
  ``message_count`` starts at 1 because the constructor adds the
  "initialized" line itself) and the document's max block count is
  pinned at ``max_messages``.
- ``_get_color_for_level`` returns the documented colour for known
  levels and falls back to the info colour on unknown / mixed-case
  / empty input.
- ``add_message`` appends a timestamp-prefixed line to the document,
  emits ``message_added`` with the original (unformatted) message
  and level, and increments ``message_count``.
- The level argument is case-insensitive (``"SUCCESS"`` resolves to
  the success colour).
- ``clear_terminal`` empties the document, resets
  ``message_count`` and appends a single info-level "Terminal
  cleared" line — so ``message_count`` ends at 1, not 0.
- ``export_log(filename)`` writes the displayed plain text to the
  file and appends a success line to the terminal.
- ``export_log`` on a non-writable path appends an error line and
  does not raise.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.gui.widgets.terminal_widget import (
    TerminalWidget,
    _LEVEL_COLORS,
)


# ============================================================================
# Module-level color map
# ============================================================================

class TestLevelColors:

    def test_five_documented_levels(self):
        assert set(_LEVEL_COLORS.keys()) == {
            "info", "success", "warning", "error", "debug",
        }

    def test_colors_are_hex_strings(self):
        for level, color in _LEVEL_COLORS.items():
            assert color.startswith("#")
            assert len(color) == 7  # "#RRGGBB"

    def test_info_is_white(self):
        assert _LEVEL_COLORS["info"] == "#ffffff"

    def test_success_is_green(self):
        assert _LEVEL_COLORS["success"] == "#00ff00"

    def test_error_is_red(self):
        assert _LEVEL_COLORS["error"] == "#ff0000"


# ============================================================================
# Construction defaults
# ============================================================================

class TestConstruction:

    def test_max_messages_default(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        assert w.max_messages == 1000

    def test_message_count_after_construction(self, qtbot):
        """The constructor appends the "initialized" line, so count = 1."""
        w = TerminalWidget()
        qtbot.addWidget(w)
        assert w.message_count == 1

    def test_document_max_block_count_pinned(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        assert w.text_edit.document().maximumBlockCount() == w.max_messages

    def test_text_edit_is_read_only(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        assert w.text_edit.isReadOnly() is True

    def test_clear_button_wired(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        w.clear_btn.click()
        # After click → clear_terminal called → count back to 1 (the
        # appended "Terminal cleared" line)
        assert w.message_count == 1
        assert "Terminal cleared" in w.text_edit.toPlainText()


# ============================================================================
# _get_color_for_level
# ============================================================================

class TestGetColorForLevel:

    @pytest.mark.parametrize(
        "level,expected",
        [
            ("info", "#ffffff"),
            ("success", "#00ff00"),
            ("warning", "#ffaa00"),
            ("error", "#ff0000"),
            ("debug", "#888888"),
        ],
    )
    def test_known_levels(self, level, expected):
        assert TerminalWidget._get_color_for_level(level) == expected

    def test_unknown_level_falls_back_to_info(self):
        assert TerminalWidget._get_color_for_level("alert") == _LEVEL_COLORS["info"]

    def test_empty_level_falls_back_to_info(self):
        assert TerminalWidget._get_color_for_level("") == _LEVEL_COLORS["info"]

    def test_case_insensitive(self):
        assert TerminalWidget._get_color_for_level("SUCCESS") == _LEVEL_COLORS["success"]
        assert TerminalWidget._get_color_for_level("Warning") == _LEVEL_COLORS["warning"]


# ============================================================================
# add_message
# ============================================================================

class TestAddMessage:

    def test_message_appears_in_text(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        w.add_message("specimen saved", level="success")
        assert "specimen saved" in w.text_edit.toPlainText()

    def test_timestamp_prefix_present(self, qtbot):
        import re
        w = TerminalWidget()
        qtbot.addWidget(w)
        w.add_message("hello", level="info")
        text = w.text_edit.toPlainText()
        # Last line carries the new message — pin the [HH:MM:SS] prefix.
        assert re.search(r"\[\d{2}:\d{2}:\d{2}\] hello", text)

    def test_message_count_increments(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        initial = w.message_count
        w.add_message("one")
        w.add_message("two")
        assert w.message_count == initial + 2

    def test_message_added_signal_payload(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        with qtbot.waitSignal(w.message_added, timeout=1000) as blocker:
            w.add_message("payload check", level="warning")
        # Signal carries the ORIGINAL message + level (no timestamp prefix)
        assert blocker.args == ["payload check", "warning"]

    def test_default_level_is_info(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        with qtbot.waitSignal(w.message_added, timeout=1000) as blocker:
            w.add_message("default")
        assert blocker.args[1] == "info"

    def test_multiline_message_preserved(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        w.add_message("line1\nline2", level="info")
        text = w.text_edit.toPlainText()
        assert "line1" in text
        assert "line2" in text


# ============================================================================
# clear_terminal
# ============================================================================

class TestClearTerminal:

    def test_resets_text_then_appends_info_line(self, qtbot):
        w = TerminalWidget()
        qtbot.addWidget(w)
        w.add_message("noise1")
        w.add_message("noise2")
        w.clear_terminal()
        # After clear, only the "Terminal cleared" line should be present.
        text = w.text_edit.toPlainText()
        assert "noise1" not in text
        assert "Terminal cleared" in text

    def test_message_count_after_clear(self, qtbot):
        """clear_terminal resets count to 0 then add_message brings it
        back to 1 — pins the documented "visual confirmation" contract."""
        w = TerminalWidget()
        qtbot.addWidget(w)
        w.add_message("noise")
        w.clear_terminal()
        assert w.message_count == 1


# ============================================================================
# export_log
# ============================================================================

class TestExportLog:

    def test_writes_plain_text_to_file(self, qtbot, tmp_path):
        w = TerminalWidget()
        qtbot.addWidget(w)
        w.add_message("captured message")
        out = tmp_path / "log.txt"
        w.export_log(str(out))
        content = out.read_text()
        assert "captured message" in content

    def test_emits_success_line(self, qtbot, tmp_path):
        w = TerminalWidget()
        qtbot.addWidget(w)
        out = tmp_path / "log.txt"
        with qtbot.waitSignal(w.message_added, timeout=1000) as blocker:
            w.export_log(str(out))
        assert blocker.args[1] == "success"
        assert "exported" in blocker.args[0].lower()

    def test_failure_appends_error_line(self, qtbot, tmp_path):
        w = TerminalWidget()
        qtbot.addWidget(w)
        # Write to a path inside a missing directory
        bad = tmp_path / "no_such_dir" / "log.txt"
        with qtbot.waitSignal(w.message_added, timeout=1000) as blocker:
            w.export_log(str(bad))
        assert blocker.args[1] == "error"
