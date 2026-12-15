"""Unit tests for dynamat.gui.widgets.base.quantity_value_widget.

``QuantityValueWidget`` is the compound widget for entering
``qudt:QuantityValue`` measurements: numeric spinbox + unit combo +
optional uncertainty spinbox. The form builder constructs one per
measurement property; the RDF writer reads :meth:`getData` to
serialise the BNode.

Tests use ``qtbot`` for QApplication lifecycle and a synthetic
``_FakeUnit`` namespace stand-in so the test does not depend on the
shape of the real :class:`QUDTUnit` class.

Validates that:
- Construction succeeds with no arguments and applies the documented
  defaults (uncertainty hidden, value=0, decimals=6, range=[0, 1e10]).
- ``_normalize_uri`` handles the four documented input shapes:
  full URI pass-through, ``unit:`` prefix expansion to QUDT
  units namespace, ``qkdv:`` prefix expansion to quantitykind
  namespace, unknown prefix pass-through, empty input.
- ``_populate_units`` builds combo entries from
  ``available_units`` using ``.symbol`` as display and ``.uri`` as
  item data; tooltip prefers ``.name`` then ``.label``.
- Default-unit detection works via direct URI match, ``is_default``
  flag, and normalised URI match; falls back to index 0 otherwise.
- Empty ``available_units`` hides an empty unit combo (no placeholder
  entry; ``getUnit`` / ``getUnitSymbol`` both ``""``) — the shared
  ``MeasurementWidget._populate_units`` behaviour.
- :meth:`getValue` / :meth:`setValue` round-trip, same for unit
  selectors (``setUnit``, ``setUnitBySymbol``).
- :meth:`setUnit` with an unknown URI raises ``ValueError`` and leaves
  the selection unchanged.
- :meth:`getData` produces the canonical six-key dict;
  ``uncertainty`` is ``None`` when uncertainty controls are hidden
  OR when the value is 0; non-None when visible AND value > 0.
- :meth:`setData` round-trips the canonical dict; prefers ``unit``
  over ``unit_symbol`` when both are present; skips uncertainty
  when it is ``None``.  A ``unit:`` CURIE and its full QUDT URI give
  the identical widget state and the identical stored
  ``qudt:QuantityValue`` (through ``rdf_core.create_quantity_value``
  against the real ontology), also after :meth:`clear` has moved the
  combo to index 0: that path stored 10 mm as 100 mm while the
  CURIE was compared exactly.  An unknown unit raises before anything
  is written.
- :meth:`clear` resets both spinboxes to 0 and selects index 0.
- :meth:`setReadOnly` cascades to spinbox + uncertainty (read-only)
  and combo (disabled); :meth:`isReadOnly` reflects the value
  spinbox.
- :meth:`setShowUncertainty` toggles the ± label + spinbox visibility.
- :meth:`setRange` / :meth:`setMinimum` / :meth:`setMaximum` /
  :meth:`setDecimals` / :meth:`setSingleStep` forward to the value
  spinbox.
- :meth:`setEnabled` cascades to all three sub-widgets.
- Public signals (``valueChanged``, ``unitChanged``,
  ``uncertaintyChanged``, ``dataChanged``) fire from the sub-widget
  emit chain.
- Provenance-source slot (finding H9): ``getData`` carries ``source``
  only after ``setSource``; ``setData`` restores a dict's ``source``,
  clears a ``"Computed"`` source when the dict has none and keeps any
  other source; a user edit of the value spinbox (Up-arrow key event)
  clears ``"Computed"`` but not another source; programmatic writes
  (``setValue``, ``setData``, ``setDecimals`` rounding, ``setRange``
  clamping) keep it; ``clear`` drops it; ``dataChanged`` fires once per
  real slot change.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import pytest
from PyQt6.QtCore import Qt

from dynamat.gui.widgets.base.quantity_value_widget import QuantityValueWidget
from dynamat.ontology.types import COMPUTED_SOURCE


# ============================================================================
# Fake unit info (mirrors QUDTUnit's duck shape)
# ============================================================================

def _unit(
    symbol: str,
    uri: str,
    name: str | None = None,
    label: str | None = None,
    is_default: bool | None = None,
) -> SimpleNamespace:
    kwargs = {"symbol": symbol, "uri": uri}
    if name is not None:
        kwargs["name"] = name
    if label is not None:
        kwargs["label"] = label
    if is_default is not None:
        kwargs["is_default"] = is_default
    return SimpleNamespace(**kwargs)


def _length_units():
    return [
        _unit("mm", "http://qudt.org/vocab/unit/MilliM", name="millimeter"),
        _unit("m", "http://qudt.org/vocab/unit/M", name="meter"),
        _unit("in", "http://qudt.org/vocab/unit/IN", name="inch"),
    ]


def _cm_first_length_units():
    """The real length list's order: index 0 is ``cm``, not the default."""
    return [
        _unit("cm", "http://qudt.org/vocab/unit/CentiM", name="centimeter"),
        _unit("in", "http://qudt.org/vocab/unit/IN", name="inch"),
        _unit("mm", "http://qudt.org/vocab/unit/MilliM", name="millimeter"),
    ]


# ============================================================================
# Construction defaults
# ============================================================================

class TestConstruction:

    def test_minimal_construction(self, qtbot):
        w = QuantityValueWidget()
        qtbot.addWidget(w)
        assert w.getValue() == pytest.approx(0.0)

    def test_value_spinbox_defaults(self, qtbot):
        w = QuantityValueWidget()
        qtbot.addWidget(w)
        assert w.value_spinbox.minimum() == pytest.approx(0.0)
        assert w.value_spinbox.maximum() == pytest.approx(1e10)
        assert w.value_spinbox.decimals() == 6

    def test_uncertainty_hidden_by_default(self, qtbot):
        w = QuantityValueWidget()
        qtbot.addWidget(w)
        assert w._show_uncertainty is False

    def test_property_uri_round_trips(self, qtbot):
        w = QuantityValueWidget(property_uri="dyn:hasOriginalLength")
        qtbot.addWidget(w)
        assert w.property_uri == "dyn:hasOriginalLength"

    def test_quantity_kind_round_trips(self, qtbot):
        w = QuantityValueWidget(quantity_kind="qkdv:Length")
        qtbot.addWidget(w)
        assert w.quantity_kind == "qkdv:Length"

    def test_none_available_units_safe(self, qtbot):
        w = QuantityValueWidget(available_units=None)
        qtbot.addWidget(w)
        # No unit choices: the shared MeasurementWidget behaviour hides
        # an empty combo (no placeholder entry).
        assert w.unit_combobox.count() == 0
        assert w.unit_combobox.isHidden() is True


# ============================================================================
# _normalize_uri (static)
# ============================================================================

class TestNormalizeUri:

    def test_empty(self):
        assert QuantityValueWidget._normalize_uri("") == ""
        assert QuantityValueWidget._normalize_uri(None) == ""

    def test_full_uri_passes_through(self):
        full = "http://qudt.org/vocab/unit/MilliM"
        assert QuantityValueWidget._normalize_uri(full) == full

    def test_unit_prefix_expands(self):
        assert (
            QuantityValueWidget._normalize_uri("unit:MilliM")
            == "http://qudt.org/vocab/unit/MilliM"
        )

    def test_qkdv_prefix_expands(self):
        assert (
            QuantityValueWidget._normalize_uri("qkdv:Length")
            == "http://qudt.org/vocab/quantitykind/Length"
        )

    def test_unknown_prefix_passes_through(self):
        assert QuantityValueWidget._normalize_uri("foo:Bar") == "foo:Bar"

    def test_strips_whitespace_and_quotes(self):
        assert (
            QuantityValueWidget._normalize_uri('  "unit:MilliM"  ')
            == "http://qudt.org/vocab/unit/MilliM"
        )


# ============================================================================
# Unit combo population
# ============================================================================

class TestPopulateUnits:

    def test_symbols_become_combo_text(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        symbols = [w.unit_combobox.itemText(i) for i in range(w.unit_combobox.count())]
        assert symbols == ["mm", "m", "in"]

    def test_uris_become_item_data(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        uris = [w.unit_combobox.itemData(i) for i in range(w.unit_combobox.count())]
        assert "http://qudt.org/vocab/unit/MilliM" in uris

    def test_default_unit_full_uri_match(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            default_unit="http://qudt.org/vocab/unit/M",
        )
        qtbot.addWidget(w)
        assert w.unit_combobox.currentText() == "m"

    def test_default_unit_normalised_match(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            default_unit="unit:IN",
        )
        qtbot.addWidget(w)
        assert w.unit_combobox.currentText() == "in"

    def test_default_unit_no_match_uses_index_zero(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            default_unit="unit:DoesNotExist",
        )
        qtbot.addWidget(w)
        assert w.unit_combobox.currentIndex() == 0

    def test_is_default_flag_picked(self, qtbot):
        units = [
            _unit("mm", "http://qudt.org/vocab/unit/MilliM"),
            _unit("m", "http://qudt.org/vocab/unit/M", is_default=True),
        ]
        w = QuantityValueWidget(available_units=units)
        qtbot.addWidget(w)
        assert w.unit_combobox.currentText() == "m"

    def test_empty_units_hides_empty_combo(self, qtbot):
        """Converged with the bounds corridor on the MeasurementWidget
        base: no visible ``"unit"`` placeholder, whose text used to leak
        out of ``getUnitSymbol`` as if it were a unit."""
        w = QuantityValueWidget(available_units=[])
        qtbot.addWidget(w)
        assert w.unit_combobox.count() == 0
        assert w.unit_combobox.isHidden() is True
        assert (w.getUnit(), w.getUnitSymbol()) == ("", "")
        assert w.getData()["unit"] == ""


# ============================================================================
# Value / unit accessors
# ============================================================================

class TestValueAccess:

    def test_get_set_value(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setValue(6.34)
        assert w.getValue() == pytest.approx(6.34)

    def test_get_unit_returns_current_uri(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.unit_combobox.setCurrentIndex(1)
        assert w.getUnit() == "http://qudt.org/vocab/unit/M"

    def test_get_unit_symbol_returns_current_text(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.unit_combobox.setCurrentIndex(2)
        assert w.getUnitSymbol() == "in"

    def test_set_unit_by_uri(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setUnit("http://qudt.org/vocab/unit/IN")
        assert w.getUnitSymbol() == "in"

    def test_set_unit_by_symbol(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setUnitBySymbol("m")
        assert w.getUnitSymbol() == "m"

    def test_set_unit_unknown_uri_raises_and_keeps_selection(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        initial = w.unit_combobox.currentIndex()
        with pytest.raises(ValueError, match="NotARealUnit"):
            w.setUnit("http://qudt.org/vocab/unit/NotARealUnit")
        assert w.unit_combobox.currentIndex() == initial

    def test_set_unit_accepts_curie(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setUnit("unit:IN")
        assert w.getUnit() == "http://qudt.org/vocab/unit/IN"


# ============================================================================
# getData / setData round-trip
# ============================================================================

class TestGetSetData:

    def test_get_data_keys(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            quantity_kind="qkdv:Length",
        )
        qtbot.addWidget(w)
        w.setValue(6.34)
        data = w.getData()
        assert set(data.keys()) >= {
            "value", "unit", "unit_symbol", "quantity_kind",
            "pattern", "uncertainty",
        }

    def test_pattern_marker(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        assert w.getData()["pattern"] == "quantity_value"

    def test_quantity_kind_propagated(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            quantity_kind="qkdv:Length",
        )
        qtbot.addWidget(w)
        assert w.getData()["quantity_kind"] == "qkdv:Length"

    def test_uncertainty_none_when_hidden(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        assert w.getData()["uncertainty"] is None

    def test_uncertainty_none_when_visible_but_zero(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            show_uncertainty=True,
        )
        qtbot.addWidget(w)
        # value=0 -> uncertainty None (special-value-text branch)
        assert w.getData()["uncertainty"] is None

    def test_uncertainty_emitted_when_visible_and_nonzero(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            show_uncertainty=True,
        )
        qtbot.addWidget(w)
        w.uncertainty_spinbox.setValue(0.05)
        assert w.getData()["uncertainty"] == pytest.approx(0.05)

    def test_set_data_round_trip(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setData({"value": 10.0, "unit": "http://qudt.org/vocab/unit/M"})
        assert w.getValue() == pytest.approx(10.0)
        assert w.getUnitSymbol() == "m"

    def test_set_data_prefers_unit_over_symbol(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        # unit -> "m", symbol contradicts
        w.setData({
            "value": 1.0,
            "unit": "http://qudt.org/vocab/unit/M",
            "unit_symbol": "in",
        })
        assert w.getUnitSymbol() == "m"

    def test_set_data_uses_symbol_when_unit_missing(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setData({"value": 1.0, "unit_symbol": "in"})
        assert w.getUnitSymbol() == "in"

    @pytest.mark.parametrize("unit", [
        "unit:MilliM", "http://qudt.org/vocab/unit/MilliM",
    ])
    def test_set_data_curie_after_clear(self, qtbot, unit):
        """After ``clear`` the combo sits on index 0 (``cm`` in the real,
        alphabetical length list); the CURIE must still select mm."""
        w = QuantityValueWidget(available_units=_cm_first_length_units())
        qtbot.addWidget(w)
        w.clear()
        assert w.getUnitSymbol() == "cm"
        w.setData({"value": 10.0, "unit": unit})
        assert w.getValue() == pytest.approx(10.0)
        assert w.getUnit() == "http://qudt.org/vocab/unit/MilliM"

    def test_curie_and_full_uri_store_the_same_qv(self, qtbot, ontology_manager):
        """The CURIE and the full URI give one stored value and unit."""
        from rdflib import Graph, Namespace

        from dynamat.gui.parsers import rdf_core

        qudt = Namespace("http://qudt.org/schema/qudt/")

        stored = []
        for unit in ("unit:MilliM", "http://qudt.org/vocab/unit/MilliM"):
            w = QuantityValueWidget(
                available_units=_cm_first_length_units(),
                quantity_kind="http://qudt.org/vocab/quantitykind/Length",
            )
            qtbot.addWidget(w)
            w.clear()
            w.setData({"value": 10.0, "unit": unit})
            g = Graph()
            node = rdf_core.create_quantity_value(
                g, w.getData(),
                property_uri="https://dynamat.utep.edu/ontology#hasOriginalLength",
                ontology_graph=ontology_manager.graph,
            )
            stored.append((float(g.value(node, qudt.numericValue)),
                           str(g.value(node, qudt.unit))))
        assert stored[0] == stored[1] == (10.0, "http://qudt.org/vocab/unit/MilliM")

    @pytest.mark.parametrize("data", [
        {"value": 7.0, "unit": "unit:NotARealUnit"},
        {"value": 7.0, "unit": "http://qudt.org/vocab/unit/KiloGM"},
        {"value": 7.0, "unit_symbol": "furlong"},
    ], ids=["unknown-curie", "foreign-full-uri", "unknown-symbol"])
    def test_set_data_unknown_unit_raises_untouched(self, qtbot, data):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setData({"value": 3.0, "unit": "http://qudt.org/vocab/unit/M"})
        with pytest.raises(ValueError, match="not one of this widget's units"):
            w.setData(data)
        assert w.getValue() == pytest.approx(3.0)
        assert w.getUnitSymbol() == "m"

    def test_set_data_empty_unit_names_no_unit(self, qtbot):
        """An empty ``unit`` (an empty-units widget's getData) keeps the
        selection rather than raising."""
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setUnitBySymbol("in")
        w.setData({"value": 2.0, "unit": "", "unit_symbol": ""})
        assert w.getUnitSymbol() == "in"

    def test_set_data_none_uncertainty_skipped(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            show_uncertainty=True,
        )
        qtbot.addWidget(w)
        w.uncertainty_spinbox.setValue(0.5)
        w.setData({"value": 1.0, "uncertainty": None})
        # uncertainty kept at 0.5 — None is skipped
        assert w.uncertainty_spinbox.value() == pytest.approx(0.5)


# ============================================================================
# clear
# ============================================================================

class TestClear:

    def test_clear_resets_values(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            show_uncertainty=True,
        )
        qtbot.addWidget(w)
        w.setValue(123.0)
        w.uncertainty_spinbox.setValue(5.0)
        w.unit_combobox.setCurrentIndex(2)
        w.clear()
        assert w.getValue() == pytest.approx(0.0)
        assert w.uncertainty_spinbox.value() == pytest.approx(0.0)
        assert w.unit_combobox.currentIndex() == 0


# ============================================================================
# Read-only / enable cascades
# ============================================================================

class TestReadOnlyCascade:

    def test_set_read_only_true_cascades(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setReadOnly(True)
        assert w.value_spinbox.isReadOnly() is True
        assert w.uncertainty_spinbox.isReadOnly() is True
        # Combo is disabled, not read-only (it has no setReadOnly)
        assert w.unit_combobox.isEnabled() is False

    def test_set_read_only_false_cascades(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setReadOnly(True)
        w.setReadOnly(False)
        assert w.value_spinbox.isReadOnly() is False
        assert w.uncertainty_spinbox.isReadOnly() is False
        assert w.unit_combobox.isEnabled() is True

    def test_is_read_only_reflects_value_spinbox(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setReadOnly(True)
        assert w.isReadOnly() is True
        w.setReadOnly(False)
        assert w.isReadOnly() is False


class TestEnabledCascade:

    def test_set_enabled_cascades(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setEnabled(False)
        assert w.value_spinbox.isEnabled() is False
        assert w.unit_combobox.isEnabled() is False
        assert w.uncertainty_spinbox.isEnabled() is False
        w.setEnabled(True)
        assert w.value_spinbox.isEnabled() is True
        assert w.unit_combobox.isEnabled() is True
        assert w.uncertainty_spinbox.isEnabled() is True


# ============================================================================
# Uncertainty visibility toggle
# ============================================================================

class TestShowUncertainty:

    def test_set_show_uncertainty_true(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.show()
        qtbot.waitExposed(w)
        w.setShowUncertainty(True)
        assert w.uncertainty_label.isVisible() is True
        assert w.uncertainty_spinbox.isVisible() is True
        assert w._show_uncertainty is True

    def test_set_show_uncertainty_false(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            show_uncertainty=True,
        )
        qtbot.addWidget(w)
        w.show()
        qtbot.waitExposed(w)
        w.setShowUncertainty(False)
        assert w.uncertainty_label.isVisible() is False
        assert w.uncertainty_spinbox.isVisible() is False


# ============================================================================
# Range / decimals / step setters
# ============================================================================

class TestSpinboxConfig:

    def test_set_minimum(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setMinimum(-100.0)
        assert w.value_spinbox.minimum() == pytest.approx(-100.0)

    def test_set_maximum(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setMaximum(500.0)
        assert w.value_spinbox.maximum() == pytest.approx(500.0)

    def test_set_range(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setRange(1.0, 9.0)
        assert w.value_spinbox.minimum() == pytest.approx(1.0)
        assert w.value_spinbox.maximum() == pytest.approx(9.0)

    def test_set_decimals(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setDecimals(3)
        assert w.value_spinbox.decimals() == 3

    def test_set_single_step(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        w.setSingleStep(0.25)
        assert w.value_spinbox.singleStep() == pytest.approx(0.25)


# ============================================================================
# Signals
# ============================================================================

class TestSignals:

    def test_value_changed_signal(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        with qtbot.waitSignal(w.valueChanged, timeout=1000) as blocker:
            w.setValue(7.5)
        assert blocker.args[0] == pytest.approx(7.5)

    def test_value_change_also_fires_data_changed(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        with qtbot.waitSignal(w.dataChanged, timeout=1000):
            w.setValue(7.5)

    def test_unit_change_signal(self, qtbot):
        w = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(w)
        with qtbot.waitSignal(w.unitChanged, timeout=1000) as blocker:
            w.unit_combobox.setCurrentIndex(1)
        # Signal payload is the unit symbol (combo text)
        assert blocker.args[0] == "m"

    def test_uncertainty_change_signal(self, qtbot):
        w = QuantityValueWidget(
            available_units=_length_units(),
            show_uncertainty=True,
        )
        qtbot.addWidget(w)
        with qtbot.waitSignal(w.uncertaintyChanged, timeout=1000) as blocker:
            w.uncertainty_spinbox.setValue(0.05)
        assert blocker.args[0] == pytest.approx(0.05)


# ============================================================================
# Provenance-source slot (finding H9)
# ============================================================================

class TestSourceSlot:

    @pytest.fixture
    def w(self, qtbot):
        w = QuantityValueWidget(
            default_unit="http://qudt.org/vocab/unit/MilliM",
            available_units=_length_units(),
        )
        qtbot.addWidget(w)
        w.setValue(12.5)
        return w

    def test_no_source_by_default(self, w):
        assert w.source() is None
        assert "source" not in w.getData()

    def test_get_data_emits_source_after_set_source(self, w):
        w.setSource(COMPUTED_SOURCE)
        assert w.source() == "Computed"
        assert w.getData()["source"] == "Computed"

    def test_set_source_empty_clears(self, w):
        w.setSource(COMPUTED_SOURCE)
        w.setSource("")
        assert w.source() is None
        assert "source" not in w.getData()

    def test_set_data_restores_source(self, qtbot, w):
        """A reloaded QV dict (quantity_helpers shape) keeps its source."""
        w.setData({"value": 3.0, "unit": "http://qudt.org/vocab/unit/MilliM",
                   "source": COMPUTED_SOURCE})
        assert w.getData()["source"] == COMPUTED_SOURCE

        fresh = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(fresh)
        fresh.setData(w.getData())
        assert fresh.getData()["source"] == COMPUTED_SOURCE

    def test_set_data_without_source_clears_computed(self, w):
        w.setSource(COMPUTED_SOURCE)
        w.setData({"value": 3.0, "unit": "http://qudt.org/vocab/unit/MilliM"})
        assert w.source() is None

    def test_set_data_without_source_keeps_other_source(self, w):
        w.setSource("Literature")
        w.setData({"value": 3.0, "unit": "http://qudt.org/vocab/unit/MilliM"})
        assert w.source() == "Literature"

    def test_user_edit_clears_computed(self, qtbot, w):
        w.setSource(COMPUTED_SOURCE)
        qtbot.keyClick(w.value_spinbox, Qt.Key.Key_Up)
        assert w.getValue() == pytest.approx(12.6)  # the key did edit
        assert w.source() is None
        assert "source" not in w.getData()

    def test_user_edit_keeps_other_source(self, qtbot, w):
        w.setSource("Literature")
        qtbot.keyClick(w.value_spinbox, Qt.Key.Key_Up)
        assert w.source() == "Literature"

    def test_programmatic_set_value_keeps_computed(self, w):
        w.setSource(COMPUTED_SOURCE)
        w.setValue(99.0)
        assert w.source() == COMPUTED_SOURCE

    def test_programmatic_set_data_with_source_keeps_computed(self, w):
        w.setData({"value": 7.0, "source": COMPUTED_SOURCE})
        assert w.source() == COMPUTED_SOURCE

    def test_rounding_and_clamping_keep_computed(self, w):
        """setDecimals rounds and setRange clamps the value, which emits
        valueChanged; neither is a user edit."""
        w.setValue(12.123456)
        w.setSource(COMPUTED_SOURCE)
        w.setDecimals(1)
        assert w.getValue() == pytest.approx(12.1)
        w.setRange(0.0, 5.0)
        assert w.getValue() == pytest.approx(5.0)
        assert w.source() == COMPUTED_SOURCE

    def test_clear_drops_source(self, w):
        w.setSource(COMPUTED_SOURCE)
        w.clear()
        assert w.source() is None

    def test_data_changed_fires_on_slot_change_only(self, qtbot, w):
        fired: list[int] = []
        w.dataChanged.connect(lambda: fired.append(1))
        w.setSource(COMPUTED_SOURCE)
        w.setSource(COMPUTED_SOURCE)  # unchanged: no second emit
        assert len(fired) == 1


class TestRoleSlot:
    """The value role travels with the value (load, save)."""

    @pytest.fixture
    def w(self, qtbot):
        w = QuantityValueWidget(
            default_unit="http://qudt.org/vocab/unit/MilliM",
            available_units=_length_units(),
        )
        qtbot.addWidget(w)
        w.setValue(12.5)
        return w

    def test_no_role_by_default(self, w):
        assert w.role() is None
        assert "role" not in w.getData()

    def test_set_data_round_trips_the_role(self, qtbot, w):
        w.setData({"value": 3.0, "unit": "http://qudt.org/vocab/unit/MilliM",
                   "role": "Determined"})
        assert w.getData()["role"] == "Determined"
        fresh = QuantityValueWidget(available_units=_length_units())
        qtbot.addWidget(fresh)
        fresh.setData(w.getData())
        assert fresh.role() == "Determined"

    def test_set_data_without_role_clears_it(self, w):
        w.setRole("Determined")
        w.setData({"value": 3.0, "unit": "http://qudt.org/vocab/unit/MilliM"})
        assert w.role() is None

    def test_user_edit_clears_the_role(self, qtbot, w):
        """A value the user typed is the property's entry role's."""
        w.setRole("Determined")
        qtbot.keyClick(w.value_spinbox, Qt.Key.Key_Up)
        assert w.role() is None

    def test_programmatic_write_keeps_the_role(self, w):
        w.setRole("Determined")
        w.setValue(4.0)
        assert w.role() == "Determined"

    def test_unknown_role_is_refused(self, w):
        with pytest.raises(ValueError):
            w.setRole("Derived")

    def test_clear_clears_the_role(self, w):
        w.setRole("Measured")
        w.clear()
        assert w.role() is None
