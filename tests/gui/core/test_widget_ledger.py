"""Unit tests for dynamat.gui.core.widget_ledger.

The ledger holds one widget build's requested -> created -> landed
reconciliation.  These tests exercise :class:`WidgetBuildRecord` and
:class:`WidgetBuildReport` in isolation: records are built by hand, so
no :class:`WidgetFactory` and no ontology is involved.  Only the landed
check needs real Qt widgets (``qtbot``); every other test runs without
a ``QApplication``.  How the factory *fills* a report is pinned in
``test_widget_factory.py`` (``TestBuildLedger``).

Validates that:
- ``WidgetBuildRecord.is_mismatch`` is true for a type change or an
  error label, and records are immutable.
- ``WidgetBuildReport`` counts (``requested_by_type`` /
  ``created_by_type`` / ``population_counts``), filters (``mismatches``
  / ``errors``), and ``has_problems`` over mismatches, failed instance
  queries, and unlanded widgets.
- ``reconcile_landed`` tests by identity: descendants and the form
  widget itself land, widgets outside the form do not, and a re-run
  (the fallback-form path) replaces the previous result.
- ``summary`` / ``problem_summary`` render the documented one-line
  formats, and ``log_to`` emits one INFO line plus at most one WARNING.
- The module never imports the factory and imports Qt for type hints
  only (the one-way dependency the split relies on).
"""

from __future__ import annotations

import ast
import dataclasses
import logging

import pytest

from dynamat.gui.core import widget_ledger
from dynamat.gui.core.widget_ledger import WidgetBuildRecord, WidgetBuildReport

_DYN = "https://dynamat.utep.edu/ontology#"


def _record(
    name: str = "hasFoo",
    requested: str = "line_edit",
    created: str | None = None,
    *,
    created_class: str = "QLineEdit",
    is_error: bool = False,
    message: str | None = None,
    population: str | None = None,
) -> WidgetBuildRecord:
    return WidgetBuildRecord(
        property_uri=f"{_DYN}{name}",
        property_name=name,
        requested_type=requested,
        decision_path=f"suggested->{requested}",
        created_type=created if created is not None else requested,
        created_class=created_class,
        is_error=is_error,
        message=message,
        population=population,
    )


def _report(*records: WidgetBuildRecord, label: str = "") -> WidgetBuildReport:
    """Report over *records*; the widgets are placeholders (no landed check)."""
    report = WidgetBuildReport(label=label)
    for record in records:
        report._add(record, object())
    return report


# ============================================================================
# WidgetBuildRecord
# ============================================================================

class TestWidgetBuildRecord:

    def test_requested_type_built_is_not_a_mismatch(self):
        assert _record(requested="spinbox").is_mismatch is False

    def test_degraded_type_is_a_mismatch(self):
        record = _record(requested="unit_value", created="double_spinbox")
        assert record.is_error is False
        assert record.is_mismatch is True

    def test_error_label_is_a_mismatch_even_with_equal_types(self):
        assert _record(requested="combo", created="combo", is_error=True).is_mismatch is True

    def test_record_is_frozen(self):
        record = _record()
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.created_type = "combo"  # type: ignore[misc]


# ============================================================================
# WidgetBuildReport — counts, filters, problems
# ============================================================================

class TestWidgetBuildReportCounts:

    def test_empty_report(self):
        report = WidgetBuildReport()
        assert report.total_widgets == 0
        assert report.total_landed is None
        assert report.requested_by_type == {}
        assert report.created_by_type == {}
        assert report.mismatches == []
        assert report.errors == []
        assert report.population_counts == {"success": 0, "empty": 0, "failed": 0}
        assert report.has_problems is False

    def test_requested_and_created_by_type(self):
        report = _report(
            _record("a"),
            _record("b"),
            _record("len", requested="unit_value", created="double_spinbox"),
            _record("flag", requested="checkbox", created="error", is_error=True),
        )
        assert report.total_widgets == 4
        assert report.requested_by_type == {"line_edit": 2, "unit_value": 1, "checkbox": 1}
        assert report.created_by_type == {"line_edit": 2, "double_spinbox": 1, "error": 1}

    def test_mismatches_include_errors_and_errors_are_a_subset(self):
        degraded = _record("len", requested="unit_value", created="double_spinbox")
        failed = _record("flag", requested="checkbox", created="error", is_error=True)
        report = _report(_record("a"), degraded, failed)
        assert report.mismatches == [degraded, failed]
        assert report.errors == [failed]
        assert report.has_problems is True

    def test_population_counts_ignore_non_object_records(self):
        report = _report(
            _record("a"),
            _record("m1", requested="object_combo", population="success"),
            _record("m2", requested="object_combo", population="success"),
            _record("m3", requested="object_multi_select", population="empty"),
        )
        assert report.population_counts == {"success": 2, "empty": 1, "failed": 0}
        # Empty instance lists are not a problem; only failed queries are.
        assert report.has_problems is False

    def test_failed_instance_query_is_a_problem_without_a_mismatch(self):
        report = _report(_record("hasMaterial", requested="object_combo", population="failed"))
        assert report.mismatches == []
        assert report.has_problems is True


# ============================================================================
# reconcile_landed — identity-based landed check
# ============================================================================

class TestReconcileLanded:

    @staticmethod
    def _qt_report(qtbot, *names: str):
        """Report whose records carry real, unparented QWidgets."""
        from PyQt6.QtWidgets import QWidget
        report = WidgetBuildReport(label="dyn:Specimen")
        widgets = {}
        for name in names:
            widget = QWidget()
            qtbot.addWidget(widget)
            report._add(_record(name), widget)
            widgets[name] = widget
        return report, widgets

    def test_widgets_outside_the_form_are_not_landed(self, qtbot):
        from PyQt6.QtWidgets import QVBoxLayout, QWidget
        report, widgets = self._qt_report(qtbot, "kept", "dropped")
        form = QWidget()
        qtbot.addWidget(form)
        QVBoxLayout(form).addWidget(widgets["kept"])

        assert report.total_landed is None  # landed check not run yet
        report.reconcile_landed(form)
        assert report.total_landed == 1
        assert [r.property_name for r in report.not_landed] == ["dropped"]
        assert report.has_problems is True
        assert report.problem_summary() == "Form dyn:Specimen: not landed: dropped"

    def test_nested_descendant_and_the_form_itself_land(self, qtbot):
        from PyQt6.QtWidgets import QVBoxLayout, QWidget
        report, widgets = self._qt_report(qtbot, "nested")
        form = QWidget()
        qtbot.addWidget(form)
        group = QWidget(form)
        QVBoxLayout(group).addWidget(widgets["nested"])
        report._add(_record("whole_form"), form)

        report.reconcile_landed(form)
        assert report.not_landed == []
        assert report.total_landed == 2

    def test_rerun_replaces_the_previous_result(self, qtbot):
        """The fallback-form path re-runs the check against a new form."""
        from PyQt6.QtWidgets import QVBoxLayout, QWidget
        report, widgets = self._qt_report(qtbot, "a", "b")
        empty_form = QWidget()
        qtbot.addWidget(empty_form)
        report.reconcile_landed(empty_form)
        assert report.total_landed == 0

        fallback = QWidget()
        qtbot.addWidget(fallback)
        layout = QVBoxLayout(fallback)
        for widget in widgets.values():
            layout.addWidget(widget)
        report.reconcile_landed(fallback)
        assert report.not_landed == []
        assert report.total_landed == 2


# ============================================================================
# summary / problem_summary / log_to
# ============================================================================

class TestRendering:

    def test_summary_line_format(self):
        report = _report(
            _record("a"), _record("b"), _record("c", requested="checkbox"),
            label="dyn:Specimen",
        )
        # Created types in descending count order; landed unchecked before the check.
        assert report.summary() == (
            "Form dyn:Specimen: requested 3 -> created 3 (line_edit 2, checkbox 1)"
            " -> landed unchecked"
        )
        report.not_landed = []  # as reconcile_landed leaves it when everything landed
        assert report.summary().endswith("-> landed 3")
        assert report.problem_summary() == ""

    def test_unlabelled_empty_build(self):
        assert WidgetBuildReport().summary() == (
            "Widget build: requested 0 -> created 0 -> landed unchecked"
        )

    def test_problem_summary_groups_every_kind(self):
        report = _report(
            _record("len", requested="unit_value", created="double_spinbox",
                    message="unit_value creator failed: no compatible units"),
            _record("hasMaterial", requested="object_combo", population="failed"),
            label="dyn:Specimen",
        )
        report.not_landed = [report.records[0]]
        assert report.problem_summary() == (
            "Form dyn:Specimen: "
            "type mismatch: len (unit_value -> double_spinbox: "
            "unit_value creator failed: no compatible units); "
            "not landed: len; "
            "instance query failed: hasMaterial"
        )

    def test_log_to_clean_build_is_one_info_line(self, caplog):
        log = logging.getLogger("tests.widget_ledger.clean")
        report = _report(_record("a"), label="dyn:Specimen")
        with caplog.at_level(logging.DEBUG, logger=log.name):
            report.log_to(log)
        assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
            (logging.INFO, report.summary()),
        ]

    def test_log_to_problem_build_adds_one_warning(self, caplog):
        log = logging.getLogger("tests.widget_ledger.problem")
        report = _report(
            _record("flag", requested="checkbox", created="error", is_error=True, message="boom"),
        )
        with caplog.at_level(logging.DEBUG, logger=log.name):
            report.log_to(log)
        assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
            (logging.INFO, report.summary()),
            (logging.WARNING, "Widget build: type mismatch: flag (checkbox -> error: boom)"),
        ]


# ============================================================================
# Module boundary — the split must stay one-way
# ============================================================================

class TestModuleBoundary:

    @staticmethod
    def _tree() -> ast.Module:
        with open(widget_ledger.__file__, encoding="utf-8") as fh:
            return ast.parse(fh.read())

    def test_ledger_never_imports_the_factory(self):
        """widget_factory imports widget_ledger; the reverse would be a cycle."""
        imported = set()
        for node in ast.walk(self._tree()):
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
        assert not any("widget_factory" in name for name in imported), imported

    def test_qt_is_imported_for_type_hints_only(self):
        """PyQt6 appears only under ``if TYPE_CHECKING:``."""
        tree = self._tree()
        guarded = {
            id(node)
            for block in tree.body
            if isinstance(block, ast.If)
            and isinstance(block.test, ast.Name) and block.test.id == "TYPE_CHECKING"
            for node in ast.walk(block)
        }
        qt_imports = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            and "PyQt6" in (getattr(node, "module", None) or "")
            + "".join(alias.name for alias in node.names)
        ]
        assert qt_imports, "expected the TYPE_CHECKING-only QWidget import"
        assert all(id(node) in guarded for node in qt_imports)
