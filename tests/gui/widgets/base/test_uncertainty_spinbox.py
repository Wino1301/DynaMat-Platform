"""Unit tests for dynamat.gui.widgets.base.uncertainty_spinbox.

``UncertaintySpinBox`` is the uncertainty field of both point-value
widgets.  Decided 2026-10-12: an uncertainty keeps 6 significant figures
at any magnitude (the old spinbox, fixed at 6 decimals, rounded a
7.18e-8 m2 uncertainty to zero).

Validates that:
- A value set in code, typed, or loaded through ``setData`` is held
  rounded to 6 significant figures, however small.
- The text shows the decimals 6 significant figures need (at least the
  6 a spinbox shows by default, as for the value fields).
- ``QuantityValueWidget`` and ``ProvenancedQuantityValueWidget`` both use
  it, so ``getData`` and the dependency layer's
  ``set_widget_uncertainty`` keep a tiny uncertainty.
- At its minimum (0.0, "not entered") the field shows blank text, in the
  spinbox alone and in both hosts.  The hosts used to ask for this with
  ``setSpecialValueText("")``, which Qt ignores (an empty special-value
  text switches the feature off), so a zero showed ``0.000000``.  Only
  the text is blank: ``value()`` stays 0.0 and ``getData()`` still
  reports ``uncertainty`` None.
"""

from __future__ import annotations

import pytest

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDoubleSpinBox

from dynamat.gui.dependencies.widget_values import set_widget_uncertainty
from dynamat.gui.widgets.base.provenanced_quantity_value_widget import (
    ProvenancedQuantityValueWidget,
)
from dynamat.gui.widgets.base.quantity_value_widget import QuantityValueWidget
from dynamat.gui.widgets.base.uncertainty_spinbox import UncertaintySpinBox


@pytest.fixture
def spin(qtbot):
    w = UncertaintySpinBox()
    w.setMinimum(0.0)
    w.setMaximum(1e10)
    qtbot.addWidget(w)
    return w


class TestUncertaintySpinBox:

    def test_tiny_value_is_held_to_six_figures(self, spin):
        spin.setValue(7.184200342e-8)
        assert spin.value() == pytest.approx(7.1842e-8, rel=1e-12)

    def test_ordinary_value_rounds_to_six_figures(self, spin):
        spin.setValue(0.0123456789)
        assert spin.value() == pytest.approx(0.0123457, rel=1e-12)

    def test_text_shows_the_decimals_six_figures_need(self, spin):
        spin.setValue(7.1842e-8)
        assert spin.textFromValue(spin.value()) == "0.0000000718420"
        spin.setValue(1.570796)                     # 6 s.f.: 1.57080
        assert spin.value() == pytest.approx(1.5708, rel=1e-12)
        assert spin.textFromValue(spin.value()) == "1.570800"   # at least 6 decimals

    def test_typed_value_is_rounded_to_six_figures(self, spin):
        assert spin.valueFromText("0.000000071842034") == pytest.approx(7.1842e-8, rel=1e-12)


class TestBlankAtMinimum:
    """A zero uncertainty means "not entered" and shows no text."""

    def test_empty_special_value_text_is_not_enough(self, qtbot):
        """The Qt behaviour the old ``setSpecialValueText("")`` relied on: none."""
        plain = QDoubleSpinBox()
        qtbot.addWidget(plain)
        plain.setSpecialValueText("")
        assert plain.value() == plain.minimum() == 0.0
        assert plain.text() == "0.00"

    def test_fresh_spinbox_is_blank(self, spin):
        assert spin.value() == 0.0
        assert spin.text() == ""
        assert spin.lineEdit().text() == ""

    def test_value_shows_and_zero_blanks_again(self, spin):
        spin.setValue(0.5)
        assert spin.text() == "0.500000"
        spin.setValue(0.0)
        assert (spin.text(), spin.value()) == ("", 0.0)

    def test_typing_zero_blanks_the_field(self, spin, qtbot):
        spin.setValue(0.5)
        spin.lineEdit().selectAll()
        qtbot.keyClicks(spin.lineEdit(), "0")
        qtbot.keyClick(spin.lineEdit(), Qt.Key.Key_Return)
        assert (spin.text(), spin.value()) == ("", 0.0)

    def test_stepping_off_the_blank_shows_the_value(self, spin, qtbot):
        spin.setSingleStep(0.01)                    # the hosts' step
        qtbot.keyClick(spin, Qt.Key.Key_Up)
        assert spin.value() == pytest.approx(0.01)
        assert spin.text() != ""
        qtbot.keyClick(spin, Qt.Key.Key_Down)
        assert (spin.text(), spin.value()) == ("", 0.0)


@pytest.mark.parametrize("widget_cls", [QuantityValueWidget, ProvenancedQuantityValueWidget])
class TestPointValueWidgetsBlankZeroUncertainty:
    """Display-only: the hosts read a blank field back exactly as a zero."""

    def _widget(self, qtbot, widget_cls):
        w = widget_cls(default_unit="http://qudt.org/vocab/unit/M2", available_units=[],
                       show_uncertainty=True)
        qtbot.addWidget(w)
        return w

    def test_fresh_widget_shows_blank_and_reads_none(self, qtbot, widget_cls):
        w = self._widget(qtbot, widget_cls)
        assert w.uncertainty_spinbox.text() == ""
        assert w.uncertainty_spinbox.value() == 0.0
        assert w.getData()["uncertainty"] is None

    def test_loaded_uncertainty_shows_and_reads_back(self, qtbot, widget_cls):
        w = self._widget(qtbot, widget_cls)
        w.setData({"value": 2.0, "unit": "http://qudt.org/vocab/unit/M2", "uncertainty": 0.25})
        assert w.uncertainty_spinbox.text() == "0.250000"
        assert w.getData()["uncertainty"] == pytest.approx(0.25)

    def test_loaded_zero_uncertainty_is_blank_and_reads_none(self, qtbot, widget_cls):
        w = self._widget(qtbot, widget_cls)
        w.setData({"value": 2.0, "unit": "http://qudt.org/vocab/unit/M2", "uncertainty": 0.0})
        assert w.uncertainty_spinbox.text() == ""
        assert w.getData()["uncertainty"] is None

    def test_clear_blanks_a_filled_uncertainty(self, qtbot, widget_cls):
        w = self._widget(qtbot, widget_cls)
        set_widget_uncertainty(w, 0.25)
        w.clear()
        assert w.uncertainty_spinbox.text() == ""
        assert w.getData()["uncertainty"] is None


@pytest.mark.parametrize("widget_cls", [QuantityValueWidget, ProvenancedQuantityValueWidget])
class TestPointValueWidgetsKeepSmallUncertainty:

    def _widget(self, qtbot, widget_cls):
        w = widget_cls(default_unit="http://qudt.org/vocab/unit/M2", available_units=[],
                       show_uncertainty=True)
        qtbot.addWidget(w)
        return w

    def test_uses_the_shared_spinbox(self, qtbot, widget_cls):
        assert isinstance(self._widget(qtbot, widget_cls).uncertainty_spinbox,
                          UncertaintySpinBox)

    def test_calculation_write_keeps_seven_e_minus_eight(self, qtbot, widget_cls):
        """DependencyManager._set_widget_uncertainty goes through this helper."""
        w = self._widget(qtbot, widget_cls)
        w.setValue(1.016e-5)
        set_widget_uncertainty(w, 7.184200342e-8)
        assert w.getData()["uncertainty"] == pytest.approx(7.1842e-8, rel=1e-12)

    def test_loaded_uncertainty_keeps_six_figures(self, qtbot, widget_cls):
        w = self._widget(qtbot, widget_cls)
        w.setData({"value": 1.016e-5, "unit": "http://qudt.org/vocab/unit/M2",
                   "uncertainty": 7.184200342e-8})
        assert w.getData()["uncertainty"] == pytest.approx(7.1842e-8, rel=1e-12)
