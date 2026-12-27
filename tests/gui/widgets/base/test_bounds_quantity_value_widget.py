"""Unit tests for dynamat.gui.widgets.base.bounds_quantity_value_widget.

``BoundsQuantityValueWidget`` is the catalog-authoring input for a
lower/upper optimization corridor — the lower/upper-bound BNode pattern
(``qudt:lowerBound`` / ``qudt:upperBound``) rather than the point
``qudt:QuantityValue``.  It renders for any property a class's SHACL
shape constrains with ``sh:node dyn:BoundsQuantityValueShape`` (today the
five Johnson-Cook parameter paths on :class:`dyn:JCParameterBounds`).

Tests use ``qtbot`` for QApplication lifecycle and a synthetic
``SimpleNamespace`` unit stand-in mirroring the QUDTUnit duck shape used
in :mod:`test_quantity_value_widget` / :mod:`test_provenanced_quantity_value_widget`.

Validates that:
- :meth:`getData` returns the ``{lower_bound, upper_bound, quantity_kind,
  pattern}`` dict, with ``unit`` / ``unit_symbol`` present only when the
  property has a unit combo — the writer's
  :func:`rdf_core.create_bounds_quantity_value` writes the property's
  storage unit when none is given, so a dimensionless corridor omits it.
- :meth:`setData` round-trips the bounds dict produced by
  :func:`quantity_helpers.extract_bounds_dict` (lower / upper / unit); a
  widget with no unit choices takes a stored dimensionless corridor's
  ``unit:UNITLESS`` (its default unit) without a warning, and still
  warns on any other unit.
- The unit combo is hidden and ``unit`` omitted from :meth:`getData`
  when ``available_units`` is empty (a truly dimensionless corridor).
- :meth:`clear` resets to the default ``0 ≤ 1`` corridor (never an
  invalid ``lower >= upper`` state that would make the writer raise).
- :meth:`setReadOnly` cascades to both spinboxes + disables the combo.
- The change signals (``lowerBoundChanged`` / ``upperBoundChanged`` /
  ``unitChanged``) and the convenience ``dataChanged`` all fire.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
    BoundsQuantityValueWidget,
)

_MEGA_PA = "http://qudt.org/vocab/unit/MegaPA"
_FORCE_PER_AREA = "http://qudt.org/vocab/quantitykind/ForcePerArea"


def _mpa_units():
    return [
        SimpleNamespace(symbol="MPa", uri=_MEGA_PA, name="megapascal"),
        SimpleNamespace(symbol="Pa", uri="http://qudt.org/vocab/unit/PA", name="pascal"),
    ]


def _make_widget(qtbot, *, available_units=None, default_unit=_MEGA_PA,
                 quantity_kind=_FORCE_PER_AREA, property_uri="dyn:hasYieldStrength"):
    if available_units is None:
        available_units = _mpa_units()
    w = BoundsQuantityValueWidget(
        default_unit=default_unit,
        available_units=available_units,
        property_uri=property_uri,
        quantity_kind=quantity_kind,
    )
    qtbot.addWidget(w)
    return w


# ============================================================================
# getData — MPa corridor
# ============================================================================

class TestGetDataWithUnit:
    """A unit-bearing corridor emits the full bounds dict."""

    def test_pattern_is_bounds(self, qtbot):
        w = _make_widget(qtbot)
        assert w.getData()["pattern"] == "bounds"

    def test_lower_upper_and_unit_present(self, qtbot):
        w = _make_widget(qtbot)
        w.setLowerBound(100.0)
        w.setUpperBound(500.0)
        data = w.getData()
        assert data["lower_bound"] == 100.0
        assert data["upper_bound"] == 500.0
        assert data["unit"] == _MEGA_PA
        assert data["unit_symbol"] == "MPa"
        assert data["quantity_kind"] == _FORCE_PER_AREA

    def test_default_unit_selected(self, qtbot):
        w = _make_widget(qtbot)
        assert w.getUnitSymbol() == "MPa"


# ============================================================================
# getData — dimensionless corridor (no units)
# ============================================================================

class TestGetDataDimensionless:
    """An empty unit list hides the combo and omits ``unit`` from getData."""

    def test_combo_hidden_when_no_units(self, qtbot):
        w = _make_widget(qtbot, available_units=[], default_unit=None,
                         quantity_kind=None)
        assert w.unit_combobox.isVisible() is False

    def test_getdata_omits_unit_when_no_units(self, qtbot):
        w = _make_widget(qtbot, available_units=[], default_unit=None,
                         quantity_kind=None)
        w.setLowerBound(0.05)
        w.setUpperBound(0.5)
        data = w.getData()
        assert data["lower_bound"] == 0.05
        assert data["upper_bound"] == 0.5
        assert "unit" not in data
        assert "unit_symbol" not in data


# ============================================================================
# setData round-trip
# ============================================================================

class TestSetData:
    """setData consumes the quantity_helpers.extract_bounds_dict dict shape."""

    def test_roundtrip_lower_upper_unit(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({
            "pattern": "bounds",
            "lower_bound": 100.0,
            "upper_bound": 500.0,
            "unit": _MEGA_PA,
            "quantity_kind": _FORCE_PER_AREA,
        })
        assert w.getLowerBound() == 100.0
        assert w.getUpperBound() == 500.0
        assert w.getUnit() == _MEGA_PA

    def test_setdata_by_unit_symbol(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({"lower_bound": 1.0, "upper_bound": 2.0, "unit_symbol": "Pa"})
        assert w.getUnitSymbol() == "Pa"

    def test_no_unit_choices_take_their_own_storage_unit_quietly(self, qtbot, caplog):
        unitless = "http://qudt.org/vocab/unit/UNITLESS"
        w = _make_widget(qtbot, available_units=[], default_unit="unit:UNITLESS",
                         quantity_kind=None)
        w.setData({"lower_bound": 0.05, "upper_bound": 0.5, "unit": unitless})
        assert (w.getLowerBound(), w.getUpperBound()) == (0.05, 0.5)
        assert "unit" not in w.getData()
        assert "no unit choices" not in caplog.text

    def test_no_unit_choices_still_warn_on_another_unit(self, qtbot, caplog):
        w = _make_widget(qtbot, available_units=[], default_unit="unit:UNITLESS",
                         quantity_kind=None)
        w.setData({"lower_bound": 0.05, "upper_bound": 0.5, "unit": _MEGA_PA})
        assert "no unit choices" in caplog.text

    def test_setdata_ignores_missing_keys(self, qtbot):
        w = _make_widget(qtbot)
        w.setLowerBound(10.0)
        w.setData({"upper_bound": 20.0})  # no lower_bound key
        assert w.getLowerBound() == 10.0  # unchanged
        assert w.getUpperBound() == 20.0


# ============================================================================
# clear
# ============================================================================

class TestClear:
    """clear() restores a valid (lower < upper) default corridor."""

    def test_clear_resets_to_zero_one(self, qtbot):
        w = _make_widget(qtbot)
        w.setLowerBound(100.0)
        w.setUpperBound(500.0)
        w.clear()
        assert w.getLowerBound() == 0.0
        assert w.getUpperBound() == 1.0

    def test_clear_keeps_lower_below_upper(self, qtbot):
        # The writer raises ValueError when lower >= upper; a cleared
        # widget must never produce that state.
        w = _make_widget(qtbot)
        w.clear()
        assert w.getLowerBound() < w.getUpperBound()


# ============================================================================
# read-only / enabled
# ============================================================================

class TestReadOnly:
    def test_setreadonly_cascades(self, qtbot):
        w = _make_widget(qtbot)
        w.setReadOnly(True)
        assert w.lower_spinbox.isReadOnly() is True
        assert w.upper_spinbox.isReadOnly() is True
        assert w.unit_combobox.isEnabled() is False
        assert w.isReadOnly() is True

    def test_setreadonly_false_re_enables(self, qtbot):
        w = _make_widget(qtbot)
        w.setReadOnly(True)
        w.setReadOnly(False)
        assert w.lower_spinbox.isReadOnly() is False
        assert w.unit_combobox.isEnabled() is True


# ============================================================================
# signals
# ============================================================================

class TestSignals:
    def test_lower_bound_changed_fires(self, qtbot):
        w = _make_widget(qtbot)
        with qtbot.waitSignal(w.lowerBoundChanged, timeout=500):
            w.setLowerBound(42.0)

    def test_upper_bound_changed_fires(self, qtbot):
        w = _make_widget(qtbot)
        with qtbot.waitSignal(w.upperBoundChanged, timeout=500):
            w.setUpperBound(99.0)

    def test_data_changed_fires_on_bound_change(self, qtbot):
        w = _make_widget(qtbot)
        with qtbot.waitSignal(w.dataChanged, timeout=500):
            w.setLowerBound(7.0)


class TestRoleSlot:
    """A corridor's value role round-trips load, save."""

    def test_round_trip(self, qtbot):
        w = _make_widget(qtbot)
        w.setData({"lower_bound": 1.0, "upper_bound": 2.0, "role": "Specified"})
        assert w.getData()["role"] == "Specified"

    def test_absent_role_clears_it(self, qtbot):
        w = _make_widget(qtbot)
        w.setRole("Specified")
        w.setData({"lower_bound": 1.0, "upper_bound": 2.0})
        assert "role" not in w.getData()
        w.setRole("Determined")
        w.clear()
        assert w.role() is None
