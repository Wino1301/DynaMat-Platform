"""Unit tests for dynamat.gui.widgets.base.provenanced_quantity_value_widget.

``ProvenancedQuantityValueWidget`` extends ``QuantityValueWidget`` with
a provenance row (``dc:source`` combo, free-text citation,
contributor / created stamps populated by the form layer).  Catalog
classes whose properties carry ``gui:requiresProvenance true`` render
through this widget so source / citation can be captured up-front.

Tests use ``qtbot`` for QApplication lifecycle and a synthetic
``_FakeUnit`` namespace stand-in mirroring the existing pattern in
:mod:`test_quantity_value_widget`.

Validates that:
- ``SOURCE_CATEGORIES`` is exactly ``["Literature", "User",
  "Experimental"]`` — "Consensus" is intentionally absent so it cannot
  be authored by hand (2026-05-23 trim).
- The source combo is populated with a blank default plus the three
  user-selectable categories (4 items total).
- :meth:`is_empty` returns True for a freshly-constructed widget and
  flips to False on each editable axis: value, uncertainty, source,
  citation.
- :meth:`setData` with ``source="Consensus"`` adds "Consensus" as a
  transient combo item and selects it — preserves data round-trip for
  values authored by :class:`~dynamat.ontology.consensus.ConsensusRunner`
  even though the category is no longer user-selectable.
- Selecting "Consensus" disables every editable control (value, unit,
  uncertainty, citation) via :meth:`_apply_consensus_lock`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.base.provenanced_quantity_value_widget import (
    SOURCE_CATEGORIES,
    ProvenancedQuantityValueWidget,
)


# ============================================================================
# Fake unit (mirrors QUDTUnit duck shape used in test_quantity_value_widget)
# ============================================================================

def _length_units():
    return [
        SimpleNamespace(
            symbol="mm",
            uri="http://qudt.org/vocab/unit/MilliM",
            name="millimeter",
        )
    ]


def _make_widget(qtbot, **kwargs):
    units = kwargs.pop("available_units", _length_units())
    default_unit = kwargs.pop("default_unit", "http://qudt.org/vocab/unit/MilliM")
    w = ProvenancedQuantityValueWidget(
        default_unit=default_unit,
        available_units=units,
        show_uncertainty=True,
        **kwargs,
    )
    qtbot.addWidget(w)
    return w


# ============================================================================
# SOURCE_CATEGORIES vocabulary
# ============================================================================

class TestSourceCategories:
    """Module-level constant pins the user-selectable categories."""

    def test_categories_exact_membership(self):
        assert SOURCE_CATEGORIES == ["Literature", "User", "Experimental"]

    def test_consensus_not_user_selectable(self):
        assert "Consensus" not in SOURCE_CATEGORIES


# ============================================================================
# source_combo population
# ============================================================================

class TestSourceComboPopulation:
    """Combo carries a blank default + the three categories."""

    def test_item_count(self, qtbot):
        w = _make_widget(qtbot)
        # 1 blank + 3 categories
        assert w.source_combo.count() == 4

    def test_blank_default_at_index_zero(self, qtbot):
        w = _make_widget(qtbot)
        assert w.source_combo.itemData(0) == ""
        assert w.source_combo.currentData() == ""

    def test_categories_present_with_data_keys(self, qtbot):
        w = _make_widget(qtbot)
        data_keys = {w.source_combo.itemData(i) for i in range(w.source_combo.count())}
        assert {"Literature", "User", "Experimental"}.issubset(data_keys)

    def test_consensus_not_in_combo(self, qtbot):
        w = _make_widget(qtbot)
        data_keys = {w.source_combo.itemData(i) for i in range(w.source_combo.count())}
        assert "Consensus" not in data_keys


# ============================================================================
# is_empty — per-axis trip checks
# ============================================================================

class TestIsEmpty:
    """Each editable surface flips the result from True to False."""

    def test_fresh_widget_is_empty(self, qtbot):
        w = _make_widget(qtbot)
        assert w.is_empty() is True

    def test_nonzero_value_flips_to_false(self, qtbot):
        w = _make_widget(qtbot)
        w.value_spinbox.setValue(2.7)
        assert w.is_empty() is False

    def test_nonzero_uncertainty_flips_to_false(self, qtbot):
        w = _make_widget(qtbot)
        w.uncertainty_spinbox.setValue(0.05)
        assert w.is_empty() is False

    def test_source_selected_flips_to_false(self, qtbot):
        w = _make_widget(qtbot)
        idx = w.source_combo.findData("Literature")
        w.source_combo.setCurrentIndex(idx)
        assert w.is_empty() is False

    def test_citation_text_flips_to_false(self, qtbot):
        w = _make_widget(qtbot)
        w.citation_edit.setText("ASM Handbook")
        assert w.is_empty() is False

    def test_whitespace_citation_still_empty(self, qtbot):
        # is_empty strips whitespace before testing the citation.
        w = _make_widget(qtbot)
        w.citation_edit.setText("   ")
        assert w.is_empty() is True

    def test_contributor_stamp_alone_keeps_empty(self, qtbot):
        # Contributor + created are auto-stamped at save time; they
        # must not flip is_empty() since the user did not signal intent.
        w = _make_widget(qtbot)
        w.setContributor("https://dynamat.utep.edu/ontology#User_ErwinCazares")
        assert w.is_empty() is True


# ============================================================================
# Consensus round-trip via setData (read-path preservation)
# ============================================================================

class TestConsensusRoundTrip:
    """ConsensusRunner-authored data must still load even though the
    category is not user-selectable.  :meth:`setData` adds an unknown
    source as a transient combo item; the consensus-lock fires on
    selection.
    """

    def test_setdata_with_consensus_adds_transient_item(self, qtbot):
        w = _make_widget(qtbot)
        pre = w.source_combo.count()

        w.setData({
            "value": 2.7,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "source": "Consensus",
        })

        assert w.source_combo.count() == pre + 1
        assert w.source_combo.currentData() == "Consensus"

    def test_consensus_selection_locks_value_spinbox(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({
            "value": 2.7,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "source": "Consensus",
        })

        # Per _apply_consensus_lock, the value spinbox becomes read-only.
        assert w.value_spinbox.isReadOnly() is True

    def test_consensus_selection_locks_uncertainty(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({
            "value": 2.7,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "source": "Consensus",
        })

        assert w.uncertainty_spinbox.isReadOnly() is True

    def test_consensus_selection_disables_unit_combo(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({
            "value": 2.7,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "source": "Consensus",
        })

        assert w.unit_combobox.isEnabled() is False

    def test_consensus_selection_locks_citation(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({
            "value": 2.7,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "source": "Consensus",
        })

        assert w.citation_edit.isReadOnly() is True

    def test_switching_off_consensus_re_enables_controls(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({
            "value": 2.7,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "source": "Consensus",
        })
        # Switch back to Literature.
        idx = w.source_combo.findData("Literature")
        w.source_combo.setCurrentIndex(idx)

        assert w.value_spinbox.isReadOnly() is False
        assert w.uncertainty_spinbox.isReadOnly() is False
        assert w.unit_combobox.isEnabled() is True
        assert w.citation_edit.isReadOnly() is False
