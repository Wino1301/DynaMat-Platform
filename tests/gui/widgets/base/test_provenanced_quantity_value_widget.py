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
- Engine-filled values (finding H9): ``setSource("Computed")`` shows a
  transient "Computed" combo item, disables the combo and makes
  ``getData`` carry ``source == "Computed"`` (also through ``setData``
  of a stored dict); "Computed" is never a pickable combo entry
  otherwise; a hand edit of the value removes the item, re-enables the
  combo and leaves the source blank; a programmatic recompute keeps it;
  ``setReadOnly(False)`` / ``setEnabled(True)`` do not unlock a
  Computed combo, and leaving Computed on a read-only widget keeps the
  combo disabled; ``setSource`` with a user category still selects it
  and ``clear`` drops Computed.
- A source change never unlocks a read-only widget: the Computed mark
  (or a loaded source) on a ``gui:isReadOnly`` field used to run the
  Consensus-lock release, which made its value spinbox editable.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PyQt6.QtCore import Qt

from dynamat.ontology.types import COMPUTED_SOURCE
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


# ============================================================================
# Engine-filled values read "Computed" (finding H9)
# ============================================================================

def _combo_data(w) -> list:
    return [w.source_combo.itemData(i) for i in range(w.source_combo.count())]


class TestComputedSource:

    @pytest.fixture
    def computed(self, qtbot):
        """A widget as the calculation engine leaves it."""
        w = _make_widget(qtbot)
        w.setValue(31.67)
        w.setSource(COMPUTED_SOURCE)
        return w

    def test_computed_not_in_categories(self):
        assert COMPUTED_SOURCE not in SOURCE_CATEGORIES

    def test_fresh_combo_offers_no_computed(self, qtbot):
        w = _make_widget(qtbot)
        assert COMPUTED_SOURCE not in _combo_data(w)

    def test_engine_fill_shows_computed_locked(self, computed):
        assert computed.source_combo.currentData() == COMPUTED_SOURCE
        assert computed.source_combo.currentText() == "Computed"
        assert computed.source_combo.isEnabled() is False
        assert computed.source() == COMPUTED_SOURCE
        assert computed.getData()["source"] == COMPUTED_SOURCE
        assert computed.is_empty() is False

    def test_set_source_twice_adds_one_item(self, computed):
        computed.setSource(COMPUTED_SOURCE)
        assert _combo_data(computed).count(COMPUTED_SOURCE) == 1

    def test_user_edit_unlocks_and_blanks(self, qtbot, computed):
        qtbot.keyClick(computed.value_spinbox, Qt.Key.Key_Up)
        assert computed.source() is None
        assert computed.source_combo.currentIndex() == 0
        assert computed.source_combo.isEnabled() is True
        assert COMPUTED_SOURCE not in _combo_data(computed)  # not pickable
        assert "source" not in computed.getData()

    def test_programmatic_recompute_keeps_computed(self, computed):
        computed.setValue(40.0)
        assert computed.source() == COMPUTED_SOURCE
        assert computed.source_combo.isEnabled() is False

    def test_read_only_and_enable_toggles_keep_lock(self, computed):
        computed.setReadOnly(True)
        computed.setReadOnly(False)
        assert computed.source_combo.isEnabled() is False
        computed.setEnabled(False)
        computed.setEnabled(True)
        assert computed.source_combo.isEnabled() is False

    def test_leaving_computed_on_read_only_widget_stays_disabled(self, computed):
        """gui:isReadOnly cross-sections: clearing Computed must not
        unlock a combo the read-only cascade disabled."""
        computed.setReadOnly(True)
        computed.setSource(None)
        assert computed.source_combo.isEnabled() is False
        assert COMPUTED_SOURCE not in _combo_data(computed)

    def test_engine_fill_keeps_read_only_value_locked(self, qtbot):
        """The Bar / Specimen cross-section is gui:isReadOnly; marking it
        Computed (a combo change) must not release the read-only cascade."""
        w = _make_widget(qtbot)
        w.setReadOnly(True)
        w.setValue(126.68)
        w.setSource(COMPUTED_SOURCE)
        assert w.value_spinbox.isReadOnly() is True
        assert w.uncertainty_spinbox.isReadOnly() is True
        assert w.unit_combobox.isEnabled() is False
        assert w.citation_edit.isReadOnly() is True
        w.setData({"value": 1.0, "source": "Literature"})
        assert w.value_spinbox.isReadOnly() is True

    def test_consensus_release_restores_read_only(self, qtbot):
        w = _make_widget(qtbot)
        w.setReadOnly(True)
        w.setData({"value": 1.0, "source": "Consensus"})
        w.setSource("Literature")
        assert w.value_spinbox.isReadOnly() is True

    def test_set_source_user_category_replaces_computed(self, computed):
        computed.setSource("Literature")
        assert computed.source() == "Literature"
        assert computed.source_combo.isEnabled() is True
        assert COMPUTED_SOURCE not in _combo_data(computed)

    def test_set_data_restores_computed_lock(self, qtbot):
        """A reloaded Bar / Specimen cross-section stays Computed."""
        w = _make_widget(qtbot)
        w.setData({"value": 31.67, "unit": "http://qudt.org/vocab/unit/MilliM",
                   "source": COMPUTED_SOURCE})
        assert w.getData()["source"] == COMPUTED_SOURCE
        assert w.source_combo.isEnabled() is False

    def test_set_data_without_source_clears_computed(self, computed):
        computed.setData({"value": 3.0})
        assert computed.source() is None
        assert COMPUTED_SOURCE not in _combo_data(computed)

    def test_set_data_user_source_unchanged(self, qtbot):
        """The pre-existing load path for a user category still works."""
        w = _make_widget(qtbot)
        w.setData({"value": 2.7, "source": "Literature"})
        assert w.source_combo.currentData() == "Literature"
        assert w.source_combo.isEnabled() is True

    def test_clear_drops_computed(self, computed):
        computed.clear()
        assert computed.source() is None
        assert computed.source_combo.currentIndex() == 0
        assert COMPUTED_SOURCE not in _combo_data(computed)


# ============================================================================
# Role combo
# ============================================================================

class TestRoleCombo:
    """The catalog value's role is the user's choice among the property's roles."""

    def _material_modulus(self, qtbot):
        w = _make_widget(qtbot)
        w.setRoleChoices(("Measured", "Determined", "Specified"), "Measured")
        return w

    def test_opens_on_the_entry_role(self, qtbot):
        w = self._material_modulus(qtbot)
        assert [w.role_combo.itemData(i) for i in range(w.role_combo.count())] == [
            "Measured", "Determined", "Specified"]
        assert w.role() == "Measured"
        w.setValue(200.0)
        assert w.getData()["role"] == "Measured"

    def test_unconfigured_widget_derives_the_role(self, qtbot):
        w = _make_widget(qtbot)
        assert w.role() is None

    def test_choice_round_trips_and_survives_a_hand_edit(self, qtbot):
        w = self._material_modulus(qtbot)
        w.setData({"value": 193.0, "unit": "http://qudt.org/vocab/unit/MilliM",
                   "role": "Specified", "source": "Literature"})
        assert w.role() == "Specified"
        qtbot.keyClick(w.value_spinbox, Qt.Key.Key_Up)
        assert w.role() == "Specified"

    def test_loaded_value_without_role_shows_the_entry_role(self, qtbot):
        w = self._material_modulus(qtbot)
        w.setRole("Determined")
        w.setData({"value": 193.0, "unit": "http://qudt.org/vocab/unit/MilliM",
                   "source": "Literature"})
        assert w.role() == "Measured"

    def test_consensus_is_determined_and_locks_the_combo(self, qtbot):
        w = self._material_modulus(qtbot)
        w.setData({"value": 4941.5, "unit": "http://qudt.org/vocab/unit/MilliM",
                   "source": "Consensus"})
        assert w.role() == "Determined"
        assert w.role_combo.currentData() == "Determined"
        assert not w.role_combo.isEnabled()

    def _bar_diameter(self, qtbot):
        w = _make_widget(qtbot)
        w.setRoleChoices(("Measured", "Specified"), "Measured", "Specified")
        return w

    def _pick(self, w, combo, text):
        """The user's own choice in a combo (``activated`` fires, unlike setCurrentIndex)."""
        index = combo.findText(text)
        combo.setCurrentIndex(index)
        combo.activated.emit(index)

    def test_unpicked_role_follows_a_literature_source(self, qtbot):
        """A bar size from a catalogue is nominal; one the lab enters is a reading."""
        w = self._bar_diameter(qtbot)
        assert w.role() == "Measured"
        self._pick(w, w.source_combo, "Literature")
        assert w.role() == "Specified"
        self._pick(w, w.source_combo, "User")
        assert w.role() == "Measured"

    def test_picked_role_stays_when_the_source_changes(self, qtbot):
        w = self._bar_diameter(qtbot)
        self._pick(w, w.role_combo, "Measured")
        self._pick(w, w.source_combo, "Literature")
        assert w.role() == "Measured"
        w.clear()
        self._pick(w, w.source_combo, "Literature")
        assert w.role() == "Specified"

    def test_stored_role_is_not_changed_by_its_source(self, qtbot):
        w = self._bar_diameter(qtbot)
        unit = "http://qudt.org/vocab/unit/MilliM"
        w.setData({"value": 9.53, "unit": unit, "role": "Measured", "source": "Literature"})
        assert w.role() == "Measured"
        w.setData({"value": 9.525, "unit": unit, "source": "Literature"})
        assert w.role() == "Specified"

    def test_handbook_property_stays_measured(self, qtbot):
        w = self._material_modulus(qtbot)
        self._pick(w, w.source_combo, "Literature")
        assert w.role() == "Measured"

    def test_stored_role_outside_the_property_stays_visible(self, qtbot):
        w = _make_widget(qtbot)
        w.setRoleChoices(("Specified",), "Specified")
        w.setRole("Measured")
        assert w.role() == "Measured"
