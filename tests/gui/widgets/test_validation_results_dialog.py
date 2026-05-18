"""Unit tests for dynamat.gui.widgets.validation_results_dialog.

``ValidationResultsDialog`` is the legacy save-gate dialog used by
the form-based writers. Tests use ``qtbot`` and hand-built
:class:`ValidationResult` fixtures. The newer wizard pipeline routes
through :class:`InputContract` instead — that's covered by its own
test file.

Validates that:
- ``_extract_uri_fragment`` delegates to
  :meth:`NamespaceManager.extract_local_name` — full URIs with
  fragments / paths, prefixed forms, and bare names all resolve
  to their local names without misordering.
- Construction renders an empty dialog with the documented title
  and minimum size; a passing :class:`ValidationResult` shows the
  "✓ Validation passed" summary text.
- The summary text concatenates the three severity counts when
  multiple buckets are non-empty.
- Section gating: violations / warnings / infos buckets render
  their group boxes only when non-empty.
- "Save Anyway" button is offered only when no violations are
  present; otherwise only Close / Copy All are shown.
- Accepting the dialog ("Save Anyway") returns the ``Accepted``
  result code; clicking Close returns ``Rejected``.
- The Copy All button copies a plain-text report to the system
  clipboard, sectioned by severity, with property paths and values
  preserved.
- The clipboard report omits empty severity sections.
- ``_format_section`` (static) builds a labelled block when issues
  exist and is a no-op when the issues list is empty.
- :meth:`sizeHint` returns the documented ``QSize(700, 500)``.
"""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QDialog, QGroupBox

from dynamat.gui.core.form_validator import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from dynamat.gui.widgets.validation_results_dialog import (
    ValidationResultsDialog,
)


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

def _issue(
    severity: ValidationSeverity,
    message: str,
    *,
    result_path: str | None = None,
    value: str | None = None,
) -> ValidationIssue:
    return ValidationIssue(
        severity=severity,
        message=message,
        result_path=result_path,
        value=value,
    )


@pytest.fixture
def passing_result():
    """A clean result — conforms, no issues."""
    return ValidationResult(conforms=True)


@pytest.fixture
def violations_only_result():
    return ValidationResult(
        conforms=False,
        violations=[
            _issue(
                ValidationSeverity.VIOLATION,
                "Length is required",
                result_path=_DYN + "hasOriginalLength",
            ),
        ],
    )


@pytest.fixture
def warnings_only_result():
    return ValidationResult(
        conforms=True,
        warnings=[
            _issue(
                ValidationSeverity.WARNING,
                "Value is unusually large",
                result_path=_DYN + "hasOriginalDiameter",
                value="1000.0",
            ),
        ],
    )


@pytest.fixture
def mixed_result():
    """One issue per severity bucket."""
    return ValidationResult(
        conforms=False,
        violations=[_issue(ValidationSeverity.VIOLATION, "v1")],
        warnings=[
            _issue(
                ValidationSeverity.WARNING, "w1",
                result_path=_DYN + "hasFoo", value="42",
            ),
        ],
        infos=[_issue(ValidationSeverity.INFO, "i1")],
    )


# ============================================================================
# _extract_uri_fragment — centralised extraction
# ============================================================================

class TestExtractUriFragment:

    def test_fragment_uri(self):
        out = ValidationResultsDialog._extract_uri_fragment(
            _DYN + "hasOriginalLength"
        )
        assert out == "hasOriginalLength"

    def test_path_uri(self):
        out = ValidationResultsDialog._extract_uri_fragment(
            "http://qudt.org/vocab/unit/MegaPA"
        )
        assert out == "MegaPA"

    def test_prefixed_form(self):
        out = ValidationResultsDialog._extract_uri_fragment("dyn:hasFoo")
        assert out == "hasFoo"

    def test_bare_name(self):
        assert (
            ValidationResultsDialog._extract_uri_fragment("PlainLocal")
            == "PlainLocal"
        )


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_window_title(self, qtbot, passing_result):
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        assert d.windowTitle() == "Validation Results"

    def test_minimum_size(self, qtbot, passing_result):
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        assert d.minimumWidth() >= 600
        assert d.minimumHeight() >= 400

    def test_size_hint(self, qtbot, passing_result):
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        assert d.sizeHint() == QSize(700, 500)

    def test_holds_validation_result(self, qtbot, passing_result):
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        assert d.validation_result is passing_result


# ============================================================================
# Summary text
# ============================================================================

class TestSummaryText:

    def test_passing_summary(self, qtbot, passing_result):
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        assert "✓" in d._get_summary_text()
        assert "passed" in d._get_summary_text().lower()

    def test_violations_summary(self, qtbot, violations_only_result):
        d = ValidationResultsDialog(violations_only_result)
        qtbot.addWidget(d)
        summary = d._get_summary_text()
        assert "Violation" in summary
        assert "Save Blocked" in summary

    def test_warnings_summary(self, qtbot, warnings_only_result):
        d = ValidationResultsDialog(warnings_only_result)
        qtbot.addWidget(d)
        summary = d._get_summary_text()
        assert "Warning" in summary
        assert "Can Proceed" in summary

    def test_mixed_summary_lists_all_three(self, qtbot, mixed_result):
        d = ValidationResultsDialog(mixed_result)
        qtbot.addWidget(d)
        summary = d._get_summary_text()
        assert "Violation" in summary
        assert "Warning" in summary
        assert "Info" in summary


# ============================================================================
# Section gating — group boxes per severity
# ============================================================================

class TestSectionGating:

    def _group_titles(self, dialog: ValidationResultsDialog) -> list[str]:
        return [g.title() for g in dialog.findChildren(QGroupBox)]

    def test_passing_renders_no_severity_groups(self, qtbot, passing_result):
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        titles = self._group_titles(d)
        # No "Violations" / "Warnings" / "Information" group boxes
        for t in titles:
            assert "Violations" not in t
            assert "Warnings" not in t
            assert "Information" not in t

    def test_violations_only_renders_violations_group(self, qtbot, violations_only_result):
        d = ValidationResultsDialog(violations_only_result)
        qtbot.addWidget(d)
        titles = self._group_titles(d)
        assert any("Violations" in t for t in titles)
        assert not any("Warnings" in t for t in titles)
        assert not any("Information" in t for t in titles)

    def test_warnings_only_renders_warnings_group(self, qtbot, warnings_only_result):
        d = ValidationResultsDialog(warnings_only_result)
        qtbot.addWidget(d)
        titles = self._group_titles(d)
        assert any("Warnings" in t for t in titles)
        assert not any("Violations" in t for t in titles)

    def test_mixed_renders_all_three_groups(self, qtbot, mixed_result):
        d = ValidationResultsDialog(mixed_result)
        qtbot.addWidget(d)
        titles = self._group_titles(d)
        assert any("Violations" in t for t in titles)
        assert any("Warnings" in t for t in titles)
        assert any("Information" in t for t in titles)


# ============================================================================
# Save Anyway button gating
# ============================================================================

class TestSaveAnywayButton:

    def _has_save_anyway(self, dialog: ValidationResultsDialog) -> bool:
        from PyQt6.QtWidgets import QPushButton
        return any(
            btn.text() == "Save Anyway"
            for btn in dialog.findChildren(QPushButton)
        )

    def test_passing_result_offers_save_anyway(self, qtbot, passing_result):
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        assert self._has_save_anyway(d) is True

    def test_warnings_only_offers_save_anyway(self, qtbot, warnings_only_result):
        d = ValidationResultsDialog(warnings_only_result)
        qtbot.addWidget(d)
        assert self._has_save_anyway(d) is True

    def test_violations_hides_save_anyway(self, qtbot, violations_only_result):
        d = ValidationResultsDialog(violations_only_result)
        qtbot.addWidget(d)
        assert self._has_save_anyway(d) is False

    def test_mixed_hides_save_anyway(self, qtbot, mixed_result):
        d = ValidationResultsDialog(mixed_result)
        qtbot.addWidget(d)
        assert self._has_save_anyway(d) is False


# ============================================================================
# Accept / reject behaviour
# ============================================================================

class TestAcceptReject:

    def test_save_anyway_accepts(self, qtbot, passing_result):
        from PyQt6.QtWidgets import QPushButton
        d = ValidationResultsDialog(passing_result)
        qtbot.addWidget(d)
        save_anyway = next(
            btn for btn in d.findChildren(QPushButton)
            if btn.text() == "Save Anyway"
        )
        save_anyway.click()
        assert d.result() == QDialog.DialogCode.Accepted

    def test_close_rejects(self, qtbot, violations_only_result):
        from PyQt6.QtWidgets import QPushButton
        d = ValidationResultsDialog(violations_only_result)
        qtbot.addWidget(d)
        close = next(
            btn for btn in d.findChildren(QPushButton)
            if btn.text() == "Close"
        )
        close.click()
        assert d.result() == QDialog.DialogCode.Rejected


# ============================================================================
# Copy All — clipboard
# ============================================================================

class TestCopyToClipboard:

    def test_copies_text_to_clipboard(self, qtbot, mixed_result):
        d = ValidationResultsDialog(mixed_result)
        qtbot.addWidget(d)
        d._copy_to_clipboard()
        clip = QGuiApplication.clipboard().text()
        assert "SHACL Validation Results" in clip
        assert "v1" in clip  # violation message
        assert "w1" in clip  # warning message
        assert "i1" in clip  # info message

    def test_clipboard_includes_property_path(self, qtbot, mixed_result):
        d = ValidationResultsDialog(mixed_result)
        qtbot.addWidget(d)
        d._copy_to_clipboard()
        clip = QGuiApplication.clipboard().text()
        # The warning has result_path=_DYN+"hasFoo"
        assert "hasFoo" in clip

    def test_clipboard_includes_value(self, qtbot, mixed_result):
        d = ValidationResultsDialog(mixed_result)
        qtbot.addWidget(d)
        d._copy_to_clipboard()
        clip = QGuiApplication.clipboard().text()
        assert "42" in clip

    def test_empty_sections_not_in_clipboard(self, qtbot, warnings_only_result):
        d = ValidationResultsDialog(warnings_only_result)
        qtbot.addWidget(d)
        d._copy_to_clipboard()
        clip = QGuiApplication.clipboard().text()
        # No violations or infos -> their section titles absent
        assert "VIOLATIONS" not in clip
        assert "INFORMATION" not in clip
        assert "WARNINGS" in clip


# ============================================================================
# _format_section (static)
# ============================================================================

class TestFormatSection:

    def test_empty_issues_appends_nothing(self):
        lines = ["existing"]
        ValidationResultsDialog._format_section(lines, "VIOLATIONS", [])
        assert lines == ["existing"]

    def test_populated_issues_writes_header_and_body(self):
        lines = []
        issues = [
            _issue(
                ValidationSeverity.VIOLATION,
                "msg one",
                result_path=_DYN + "hasFoo",
                value="42",
            ),
        ]
        ValidationResultsDialog._format_section(lines, "VIOLATIONS (1)", issues)
        joined = "\n".join(lines)
        assert "VIOLATIONS (1)" in joined
        assert "msg one" in joined
        assert "hasFoo" in joined
        assert "42" in joined
