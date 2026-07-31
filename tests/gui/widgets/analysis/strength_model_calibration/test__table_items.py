"""Tests for ``...strength_model_calibration._table_items``.

``NumericTableItem`` is the wizard's numeric-sorting table cell,
shared by ``CalibrationBrowsePanel``'s run listing and the per-test
metric tables on Pages 5 / 6 / 11.  It exists because Qt sorts
``QTableWidgetItem`` cells by display text, which orders "10"
before "3" and "12.30" before "9.50".

Validates that:
- ``__lt__`` compares the attached float key, not the text — the
  whole point of the class.
- Decorated text ("—", "12.30 ± 1.50") does not affect ordering,
  since the key is stored separately from what the cell shows.
- ``None`` keys sink to the bottom on an ascending sort (matching
  em-dash placeholder semantics), and two ``None`` keys compare
  equal rather than raising.
- Comparison against a plain ``QTableWidgetItem`` falls back to
  Qt's text comparison instead of touching the missing key.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QTableWidgetItem

from dynamat.gui.widgets.analysis.strength_model_calibration._table_items import (
    NumericTableItem,
)


class TestNumericOrdering:

    def test_compares_keys_not_text(self):
        """"9.50" > "12.30" lexically; 9.5 < 12.3 numerically."""
        assert NumericTableItem("9.50", 9.5) < NumericTableItem("12.30", 12.3)

    def test_greater_than_is_not_less_than(self):
        assert not NumericTableItem("12.30", 12.3) < NumericTableItem("9.50", 9.5)

    def test_equal_keys_are_not_less_than(self):
        assert not NumericTableItem("1.00", 1.0) < NumericTableItem("1.00", 1.0)

    def test_text_decoration_does_not_affect_order(self):
        """Ensemble cells sort on the median, ignoring the ± IQR suffix."""
        low = NumericTableItem("9.50 ± 4.00", 9.5)
        high = NumericTableItem("12.30 ± 0.50", 12.3)
        assert low < high
        assert not high < low


class TestNoneKeys:

    def test_none_key_never_sorts_before_a_value(self):
        assert not NumericTableItem("—", None) < NumericTableItem("1.00", 1.0)

    def test_value_sorts_before_a_none_key(self):
        assert NumericTableItem("1.00", 1.0) < NumericTableItem("—", None)

    def test_two_none_keys_compare_equal(self):
        assert not NumericTableItem("—", None) < NumericTableItem("—", None)


class TestPlainItemFallback:

    def test_falls_back_to_text_comparison(self):
        """Mixed columns shouldn't happen, but must not crash."""
        numeric = NumericTableItem("10", 10.0)
        plain = QTableWidgetItem("9")
        # Qt's text comparison — "10" < "9" lexically.
        assert numeric < plain
