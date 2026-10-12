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
"""

from __future__ import annotations

import pytest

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
    w.setSpecialValueText("")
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
