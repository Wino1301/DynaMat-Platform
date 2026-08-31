"""
Modal dialog presenting SHACL validation results to the user at save time.

Role
----
The legacy save-gate dialog used by the form-based writers in
:mod:`dynamat.gui.parsers.instance_writer`. Renders a structured
:class:`ValidationResult` with one section per ``sh:severity`` level
(``sh:Violation`` blocks save, ``sh:Warning`` warns, ``sh:Info`` informs)
and exposes a "Save Anyway" button only when no violations are present.

The newer wizard pipeline routes through
:class:`dynamat.gui.widgets.analysis.shared.input_contract.InputContract`
and its structured :class:`ValidationReport` instead; this dialog
remains in service for the form-based code paths that have not yet
migrated to the wizard model.

Ontology Terms
--------------
- ``sh:Violation`` / ``sh:Warning`` / ``sh:Info`` — SHACL severity
  terms that drive section grouping and button visibility

Related Modules
---------------
- :mod:`dynamat.gui.core` — supplies :class:`ValidationResult`,
  :class:`ValidationIssue`, :class:`ValidationSeverity`
- :mod:`dynamat.gui.widgets.analysis.shared.input_contract` — wizard-
  era replacement that produces the structurally-equivalent
  :class:`ValidationReport`

Notes
-----
The ``⛔`` / ``⚠️`` / ``ℹ️`` / ``✓`` glyphs in the summary line and the
section headers are severity markers, not decoration, and are kept
deliberately against the project's no-emoji rule — the same standing
decision as the readiness column in
:mod:`~dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget`.
Severity is already carried by colour (``_COLOR_VIOLATION`` and
siblings); the glyph is what survives a greyscale screenshot and what
makes the collapsed summary line scannable at a glance.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...ontology.core.namespace_manager import NamespaceManager
from ...ontology.validation import ValidationIssue, ValidationResult

logger = logging.getLogger(__name__)


_COLOR_VIOLATION = "#ff4444"
_COLOR_WARNING = "#ffbb33"
_COLOR_INFO = "#33b5e5"


class ValidationResultsDialog(QDialog):
    """
    Modal dialog rendering a SHACL :class:`ValidationResult`.

    Builds three optional sections — Violations, Warnings, Info — each
    coloured by severity and listing every :class:`ValidationIssue` with
    message, property path (when present), and offending value (when
    present). When no violations exist the dialog also offers a
    "Save Anyway" affordance; otherwise only "Close" and "Copy All".

    Parameters
    ----------
    validation_result : ValidationResult
        Structured outcome from a SHACL pass — typically returned by
        :meth:`InstanceWriter.validate` or its wizard counterpart.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    validation_result : ValidationResult
        Held for re-use by the section builders and the clipboard
        export.

    See Also
    --------
    dynamat.gui.widgets.analysis.shared.InputContract :
        Wizard-era SHACL gate producing a structurally-equivalent
        :class:`ValidationReport`.
    """

    def __init__(
        self,
        validation_result: ValidationResult,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.validation_result = validation_result
        self.logger = logging.getLogger(__name__)

        self._setup_ui()
        self._populate_results()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the title, summary, scroll area, and button row."""
        self.setWindowTitle("Validation Results")
        self.setMinimumSize(600, 400)
        self.resize(700, 500)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        title_label = QLabel("SHACL Validation Results")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)

        summary_label = QLabel(self._get_summary_text())
        summary_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.StyledPanel)

        scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(scroll_content)
        self.scroll_layout.setSpacing(10)

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        copy_btn = QPushButton("Copy All")
        copy_btn.clicked.connect(self._copy_to_clipboard)
        button_layout.addWidget(copy_btn)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        button_layout.addWidget(close_btn)

        if not self.validation_result.has_blocking_issues():
            save_anyway_btn = QPushButton("Save Anyway")
            save_anyway_btn.setDefault(True)
            save_anyway_btn.clicked.connect(self.accept)
            button_layout.addWidget(save_anyway_btn)
        else:
            close_btn.setDefault(True)

        layout.addLayout(button_layout)

    def _get_summary_text(self) -> str:
        """
        Build the one-line human summary shown below the title.

        Returns
        -------
        str
            Multi-line string with one entry per non-empty severity
            bucket. Returns the success message when the result both
            conforms and has no advisory issues.
        """
        if (
            self.validation_result.conforms
            and not self.validation_result.has_any_issues()
        ):
            return "✓ Validation passed - no issues found"

        parts: list[str] = []
        if self.validation_result.violations:
            parts.append(
                f"⛔ {len(self.validation_result.violations)} Violation(s) - Save Blocked"
            )
        if self.validation_result.warnings:
            parts.append(
                f"⚠️ {len(self.validation_result.warnings)} Warning(s) - Can Proceed"
            )
        if self.validation_result.infos:
            parts.append(f"ℹ️ {len(self.validation_result.infos)} Info")
        return "\n".join(parts)

    def _populate_results(self) -> None:
        """Add one section per severity bucket that has at least one issue."""
        if self.validation_result.violations:
            self._add_severity_section(
                "Violations (Save Blocked)",
                self.validation_result.violations,
                _COLOR_VIOLATION,
                "⛔",
            )
        if self.validation_result.warnings:
            self._add_severity_section(
                "Warnings (Can Proceed)",
                self.validation_result.warnings,
                _COLOR_WARNING,
                "⚠️",
            )
        if self.validation_result.infos:
            self._add_severity_section(
                "Information",
                self.validation_result.infos,
                _COLOR_INFO,
                "ℹ️",
            )

        self.scroll_layout.addStretch()

    def _add_severity_section(
        self,
        title: str,
        issues: list[ValidationIssue],
        color: str,
        icon: str,
    ) -> None:
        """
        Append a coloured group box for one severity bucket.

        Parameters
        ----------
        title : str
            Group box title (e.g. ``"Violations (Save Blocked)"``).
        issues : list of ValidationIssue
            Every issue to render in this group.
        color : str
            Hex colour used for the border, header underline, and the
            per-issue accent stripe.
        icon : str
            Emoji prefixed to the group title for at-a-glance severity.
        """
        group = QGroupBox(f"{icon} {title} ({len(issues)})")
        group.setStyleSheet(
            f"""
            QGroupBox {{
                font-weight: bold;
                border: 2px solid {color};
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }}
            """
        )

        group_layout = QVBoxLayout()
        for i, issue in enumerate(issues, 1):
            issue_widget = self._create_issue_widget(issue, i, color)
            group_layout.addWidget(issue_widget)

        group.setLayout(group_layout)
        self.scroll_layout.addWidget(group)

    def _create_issue_widget(
        self,
        issue: ValidationIssue,
        number: int,
        color: str,
    ) -> QWidget:
        """
        Build a single ``QFrame`` displaying one validation issue.

        Parameters
        ----------
        issue : ValidationIssue
            Source issue.
        number : int
            1-based index within the parent severity section.
        color : str
            Hex accent colour matching the parent section.

        Returns
        -------
        QWidget
            Self-contained issue widget ready to be added to the
            section layout.
        """
        widget = QFrame()
        widget.setFrameShape(QFrame.Shape.StyledPanel)
        widget.setStyleSheet(
            f"""
            QFrame {{
                background-color: {color}20;
                border-left: 3px solid {color};
                border-radius: 3px;
                padding: 5px;
            }}
            """
        )

        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)

        message_label = QLabel(f"{number}. {issue.message}")
        message_label.setWordWrap(True)
        message_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(message_label)

        if issue.result_path:
            prop_name = self._extract_uri_fragment(issue.result_path)
            prop_label = QLabel(f"   Property: <b>{prop_name}</b>")
            prop_label.setStyleSheet("color: #555; font-size: 9pt;")
            prop_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            layout.addWidget(prop_label)

        if issue.value:
            value_label = QLabel(f"   Value: <code>{issue.value}</code>")
            value_label.setStyleSheet("color: #555; font-size: 9pt;")
            value_label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            layout.addWidget(value_label)

        widget.setLayout(layout)
        return widget

    @staticmethod
    def _extract_uri_fragment(uri: str) -> str:
        """
        Return the local-name fragment of a URI for compact display.

        Delegates to :meth:`NamespaceManager.extract_local_name` per
        the centralisation rule — handles ``#`` fragments, path-style
        ``/``, prefixed ``prefix:Local``, and bare names uniformly.

        Parameters
        ----------
        uri : str
            Full URI, prefixed form, or bare local name.

        Returns
        -------
        str
            Local-name fragment.
        """
        return NamespaceManager.extract_local_name(uri)

    def _copy_to_clipboard(self) -> None:
        """
        Copy a plain-text version of every issue to the system clipboard.

        Sections are separated by horizontal rules; each issue is one
        block (message, property path, value).
        """
        try:
            from PyQt6.QtGui import QGuiApplication

            report_lines = ["SHACL Validation Results", "=" * 50, ""]

            self._format_section(
                report_lines,
                f"VIOLATIONS ({len(self.validation_result.violations)}) - Save Blocked",
                self.validation_result.violations,
            )
            self._format_section(
                report_lines,
                f"WARNINGS ({len(self.validation_result.warnings)}) - Can Proceed",
                self.validation_result.warnings,
            )
            self._format_section(
                report_lines,
                f"INFORMATION ({len(self.validation_result.infos)})",
                self.validation_result.infos,
            )

            report_text = "\n".join(report_lines)

            clipboard = QGuiApplication.clipboard()
            clipboard.setText(report_text)

            self.logger.info("Validation results copied to clipboard")
        except Exception as exc:
            self.logger.error(f"Failed to copy to clipboard: {exc}")

    @staticmethod
    def _format_section(
        lines: list[str],
        title: str,
        issues: list[ValidationIssue],
    ) -> None:
        """Append a plain-text severity section to the clipboard buffer."""
        if not issues:
            return
        lines.append(f"{title}:")
        lines.append("-" * 50)
        for i, issue in enumerate(issues, 1):
            lines.append(f"{i}. {issue.message}")
            if issue.result_path:
                lines.append(f"   Property: {issue.result_path}")
            if issue.value:
                lines.append(f"   Value: {issue.value}")
            lines.append("")

    def sizeHint(self) -> QSize:
        """Return the preferred initial size for the dialog."""
        return QSize(700, 500)
