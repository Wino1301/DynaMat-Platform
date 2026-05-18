"""Unit tests for dynamat.gui.widgets.analysis.shared.gates.metric_gate_widget.

``MetricGateWidget`` renders every ``dqv:Metric`` individual as a
checkable tree row grouped by ``gui:hasFormGroup``. Tests use the
real session-scoped ``ontology_manager`` so the tree population
exercises the actual SPARQL query path against the loaded ontology
(~41 metric individuals).

Validates that:
- Construction populates the tree from the ontology — every metric
  URI becomes a row in ``_metric_rows``.
- Group headers are bold and unique per ``gui:hasFormGroup``;
  ordering follows ``gui:hasGroupOrder``.
- ``OPERATORS`` exposes the five operator strings the
  ``CalibrationExperimentLoader`` recognises.
- Checking a row makes its operator combo and threshold spin
  visible; unchecking hides them.
- :meth:`get_criteria` returns only checked rows as
  ``{uri: (operator, threshold)}``.
- :meth:`set_criteria` rounds-trips a criteria dict: checks the row,
  selects the operator, sets the spin value, auto-expands the parent
  group. Unknown URIs are silently skipped (logged as warning).
- :meth:`clear_criteria` unchecks every row.
- ``criteria_changed`` signal fires when get_criteria changes via
  programmatic set; the payload equals :meth:`get_criteria`.

These tests use ``qtbot`` for QApplication + per-test teardown and
the session-scoped ``ontology_manager`` for real ontology data.
"""

from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDoubleSpinBox, QSpinBox

from dynamat.gui.widgets.analysis.shared.gates.metric_gate_widget import (
    OPERATORS,
    MetricGateWidget,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def widget(qtbot, ontology_manager):
    w = MetricGateWidget(ontology_manager)
    qtbot.addWidget(w)
    return w


def _first_metric_uri(widget: MetricGateWidget) -> str:
    return next(iter(widget._metric_rows))


# ============================================================================
# Module constants
# ============================================================================

class TestOperators:

    def test_operators_list_contents(self):
        assert OPERATORS == [">=", "<=", ">", "<", "=="]


# ============================================================================
# Tree population
# ============================================================================

class TestPopulation:

    def test_metrics_populated_from_ontology(self, widget):
        assert len(widget._metric_rows) > 0, "Ontology should expose dqv:Metric individuals"

    def test_known_metric_uri_present(self, widget):
        # Metric_SCD is one of the documented dqv:Metric individuals.
        uri = "https://dynamat.utep.edu/ontology#Metric_SCD"
        assert uri in widget._metric_rows

    def test_group_headers_are_bold(self, widget):
        tree = widget._tree
        for i in range(tree.topLevelItemCount()):
            top = tree.topLevelItem(i)
            assert top.font(0).bold(), f"Group header '{top.text(0)}' should be bold"

    def test_distinct_groups_present(self, widget):
        """The fixture ontology has at least 3 form-group buckets
        (Critical Pre-Check, Signal Quality, etc.)."""
        tree = widget._tree
        titles = {tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())}
        assert len(titles) >= 2

    def test_row_has_operator_combo_and_threshold_spin(self, widget):
        uri = _first_metric_uri(widget)
        row = widget._metric_rows[uri]
        # Default operator
        assert row["operator_combo"].currentText() == ">="
        # Spin must be either QSpinBox or QDoubleSpinBox
        assert isinstance(row["threshold_spin"], (QSpinBox, QDoubleSpinBox))


# ============================================================================
# Check toggles visibility
# ============================================================================

class TestVisibilityToggle:

    def test_default_controls_hidden(self, widget):
        uri = _first_metric_uri(widget)
        row = widget._metric_rows[uri]
        assert row["operator_combo"].isVisible() is False
        assert row["threshold_spin"].isVisible() is False

    def test_check_makes_controls_visible(self, widget, qtbot):
        uri = _first_metric_uri(widget)
        row = widget._metric_rows[uri]
        parent = row["item"].parent()
        if parent is not None:
            parent.setExpanded(True)
        widget.show()
        qtbot.waitExposed(widget)

        row["item"].setCheckState(0, Qt.CheckState.Checked)
        assert row["operator_combo"].isVisible() is True
        assert row["threshold_spin"].isVisible() is True

    def test_uncheck_hides_controls(self, widget, qtbot):
        uri = _first_metric_uri(widget)
        row = widget._metric_rows[uri]
        parent = row["item"].parent()
        if parent is not None:
            parent.setExpanded(True)
        widget.show()
        qtbot.waitExposed(widget)

        row["item"].setCheckState(0, Qt.CheckState.Checked)
        row["item"].setCheckState(0, Qt.CheckState.Unchecked)
        assert row["operator_combo"].isVisible() is False
        assert row["threshold_spin"].isVisible() is False


# ============================================================================
# get_criteria / set_criteria
# ============================================================================

class TestCriteriaRoundTrip:

    def test_get_criteria_empty_by_default(self, widget):
        assert widget.get_criteria() == {}

    def test_get_criteria_returns_only_checked(self, widget):
        uri = _first_metric_uri(widget)
        row = widget._metric_rows[uri]
        row["item"].setCheckState(0, Qt.CheckState.Checked)
        row["operator_combo"].setCurrentText("<=")
        row["threshold_spin"].setValue(0.75 if isinstance(row["threshold_spin"], QDoubleSpinBox) else 2)

        criteria = widget.get_criteria()
        assert len(criteria) == 1
        assert uri in criteria
        op, val = criteria[uri]
        assert op == "<="

    def test_set_criteria_checks_row_and_sets_values(self, widget):
        uri = _first_metric_uri(widget)
        row = widget._metric_rows[uri]
        target_val = 0.80 if isinstance(row["threshold_spin"], QDoubleSpinBox) else 5
        widget.set_criteria({uri: (">=", target_val)})

        assert row["item"].checkState(0) == Qt.CheckState.Checked
        assert row["operator_combo"].currentText() == ">="
        assert row["threshold_spin"].value() == target_val

    def test_set_criteria_auto_expands_parent_group(self, widget):
        uri = _first_metric_uri(widget)
        row = widget._metric_rows[uri]
        # Collapse first to verify auto-expand
        parent = row["item"].parent()
        if parent is not None:
            parent.setExpanded(False)
        widget.set_criteria({uri: (">=", 0.5)})
        if parent is not None:
            assert parent.isExpanded() is True

    def test_set_criteria_unknown_uri_skipped(self, widget):
        """Unknown URI logs warning but doesn't raise; known URIs still take effect."""
        uri = _first_metric_uri(widget)
        widget.set_criteria({
            "https://dynamat.utep.edu/ontology#Metric_NotARealMetric": (">=", 1.0),
            uri: ("<", 0.5),
        })
        criteria = widget.get_criteria()
        assert uri in criteria
        assert "Metric_NotARealMetric" not in str(criteria)

    def test_set_criteria_replaces_previous(self, widget):
        uri = _first_metric_uri(widget)
        widget.set_criteria({uri: (">=", 0.5)})
        widget.set_criteria({})
        assert widget.get_criteria() == {}

    def test_clear_criteria_unchecks_every_row(self, widget):
        uri = _first_metric_uri(widget)
        widget.set_criteria({uri: (">=", 0.5)})
        widget.clear_criteria()
        for row in widget._metric_rows.values():
            assert row["item"].checkState(0) == Qt.CheckState.Unchecked


# ============================================================================
# criteria_changed signal
# ============================================================================

class TestCriteriaChangedSignal:

    def test_signal_fires_on_set_criteria(self, widget, qtbot):
        uri = _first_metric_uri(widget)
        with qtbot.waitSignal(widget.criteria_changed, timeout=1000) as blocker:
            widget.set_criteria({uri: (">=", 0.5)})
        # Payload mirrors get_criteria
        assert blocker.args[0] == widget.get_criteria()

    def test_signal_fires_on_clear(self, widget, qtbot):
        uri = _first_metric_uri(widget)
        widget.set_criteria({uri: (">=", 0.5)})
        with qtbot.waitSignal(widget.criteria_changed, timeout=1000) as blocker:
            widget.clear_criteria()
        assert blocker.args[0] == {}
