"""
Live terminal widget that displays color-coded application messages.

Role
----
Right-side chrome on the main DynaMat window. Provides a minimal log
viewer for users running the platform interactively (no console
attached). Messages are added by callers via :meth:`TerminalWidget.add_message`;
severity drives both the text colour and the ``message_added`` Qt
signal payload. The widget is purely presentational — no ontology
state, no platform dependencies beyond PyQt6.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.action_panel` — left-side chrome (recent
  files, quick actions, current-user selector)
- :mod:`dynamat.gui.widgets.validation_results_dialog` — modal
  alternative for SHACL save-time outcomes
"""

import logging
from datetime import datetime

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QColor, QFont, QTextCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


_LEVEL_COLORS: dict[str, str] = {
    "info": "#ffffff",     # White
    "success": "#00ff00",  # Green
    "warning": "#ffaa00",  # Orange
    "error": "#ff0000",    # Red
    "debug": "#888888",    # Gray
}


class TerminalWidget(QWidget):
    """
    Live terminal showing color-coded application messages.

    Each message is timestamped (``HH:MM:SS``) and rendered in a colour
    chosen by severity. The underlying ``QTextEdit`` document caps its
    block count at :attr:`max_messages` so the widget cannot grow
    unbounded under heavy logging.

    Parameters
    ----------
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    max_messages : int
        Maximum lines retained in the underlying document. Older lines
        roll off as new ones arrive. Default ``1000``.
    message_count : int
        Running count of messages added since construction (or since
        the last :meth:`clear_terminal` call).
    message_added : pyqtSignal[str, str]
        Emitted as ``(message, level)`` after each successful append.
        Useful for downstream listeners that want to mirror the log.

    Examples
    --------
    >>> from PyQt6.QtWidgets import QApplication
    >>> app = QApplication.instance() or QApplication([])
    >>> term = TerminalWidget()
    >>> term.add_message("specimen saved", level="success")
    >>> term.message_count
    2
    """

    message_added = pyqtSignal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.max_messages: int = 1000
        self.message_count: int = 0

        self._setup_ui()
        self._setup_logging()

        self.add_message("DynaMat Platform Terminal initialized", "info")
        logger.info("Terminal widget initialized")

    def _setup_ui(self) -> None:
        """Build the header bar + read-only text area."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        header_frame = QFrame()
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(0, 0, 0, 0)

        title_label = QLabel("Terminal")
        title_font = QFont()
        title_font.setBold(True)
        title_label.setFont(title_font)
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setMaximumWidth(60)
        self.clear_btn.clicked.connect(self.clear_terminal)
        header_layout.addWidget(self.clear_btn)

        layout.addWidget(header_frame)

        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.document().setMaximumBlockCount(self.max_messages)

        font = QFont("Consolas", 9)
        if not font.exactMatch():
            font = QFont("Courier New", 9)
        self.text_edit.setFont(font)

        self.text_edit.setStyleSheet(
            """
            QTextEdit {
                background-color: #1e1e1e;
                color: #ffffff;
                border: 1px solid #555;
                padding: 5px;
            }
            """
        )

        layout.addWidget(self.text_edit)

    def _setup_logging(self) -> None:
        """Reserved hook for wiring Python ``logging`` into the widget."""
        # Currently a no-op; messages are appended via add_message().
        # Future extension can attach a logging.Handler here.
        pass

    def add_message(self, message: str, level: str = "info") -> None:
        """
        Append a new message to the terminal.

        Parameters
        ----------
        message : str
            The text to display. Newlines inside the string are kept.
        level : str, optional
            One of ``"info"``, ``"success"``, ``"warning"``, ``"error"``,
            ``"debug"``. Unknown values fall back to ``"info"`` colouring.
            Defaults to ``"info"``.
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}"

        color = self._get_color_for_level(level)

        cursor = self.text_edit.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)

        char_format = cursor.charFormat()
        char_format.setForeground(QColor(color))
        cursor.setCharFormat(char_format)
        cursor.insertText(formatted_message + "\n")

        self.text_edit.ensureCursorVisible()

        self.message_added.emit(message, level)
        self.message_count += 1

    @staticmethod
    def _get_color_for_level(level: str) -> str:
        """Return the hex colour string for a severity level."""
        return _LEVEL_COLORS.get(level.lower(), _LEVEL_COLORS["info"])

    def clear_terminal(self) -> None:
        """
        Empty the terminal and reset :attr:`message_count`.

        After clearing, an info-level "Terminal cleared" message is
        appended so the user has visual confirmation.
        """
        self.text_edit.clear()
        self.message_count = 0
        self.add_message("Terminal cleared", "info")

    def export_log(self, filename: str) -> None:
        """
        Write the current terminal content to a file.

        Parameters
        ----------
        filename : str
            Destination path. Existing files are overwritten.

        Notes
        -----
        Failures are surfaced both via the platform logger and as an
        error-level entry in the terminal itself, so the user sees the
        outcome without checking external logs.
        """
        try:
            with open(filename, "w") as fh:
                fh.write(self.text_edit.toPlainText())
            self.add_message(f"Log exported to {filename}", "success")
        except Exception as exc:
            self.add_message(f"Failed to export log: {exc}", "error")
