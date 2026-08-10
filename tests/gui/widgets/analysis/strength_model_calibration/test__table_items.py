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

``fit_table_height`` sizes a bounded table to its rows so a column
of stacked tables scrolls as a column.  Validates that the height
tracks the row count, that the internal scrollbar is switched off
(and comes back above ``max_rows``), that an empty table collapses
to its header, and that the height is a snapshot the caller must
re-apply after ``setRowCount``.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem

from dynamat.gui.widgets.analysis.strength_model_calibration._table_items import (
    NumericTableItem,
    fit_table_height,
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


class TestFitTableHeight:
    """``fit_table_height`` sizes a bounded table to show every row.

    The helper exists so a column of stacked tables can be scrolled as
    a column instead of each block getting its own scrollbar — the
    layout defect it was factored out to fix on Page 4.
    """

    def _table(self, rows: int) -> QTableWidget:
        table = QTableWidget(rows, 2)
        table.setHorizontalHeaderLabels(["a", "b"])
        return table

    def test_height_grows_with_row_count(self):
        short = self._table(3)
        tall = self._table(9)
        fit_table_height(short)
        fit_table_height(tall)
        assert tall.height() > short.height()

    def test_vertical_scrollbar_switched_off_when_fitting(self):
        table = self._table(5)
        fit_table_height(table)
        assert (
            table.verticalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

    def test_height_accounts_for_header_and_rows(self):
        table = self._table(4)
        fit_table_height(table)
        row_h = table.verticalHeader().defaultSectionSize()
        header_h = table.horizontalHeader().height() or 25
        assert table.height() == header_h + row_h * 4 + 4

    def test_empty_table_collapses_to_its_header(self):
        """An empty table must not keep a stale height from a prior fit."""
        table = self._table(0)
        fit_table_height(table)
        header_h = table.horizontalHeader().height() or 25
        assert table.height() == header_h + 4

    def test_refit_after_row_count_change(self):
        """Height is a snapshot, not a binding — callers must re-fit."""
        table = self._table(3)
        fit_table_height(table)
        before = table.height()
        table.setRowCount(7)
        assert table.height() == before  # unchanged until re-fit
        fit_table_height(table)
        assert table.height() > before

    def test_max_rows_caps_the_height_and_restores_the_scrollbar(self):
        table = self._table(50)
        fit_table_height(table, max_rows=10)
        row_h = table.verticalHeader().defaultSectionSize()
        header_h = table.horizontalHeader().height() or 25
        assert table.height() == header_h + row_h * 10 + 4
        assert (
            table.verticalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

    def test_row_count_under_the_cap_still_fits_exactly(self):
        table = self._table(4)
        fit_table_height(table, max_rows=10)
        row_h = table.verticalHeader().defaultSectionSize()
        header_h = table.horizontalHeader().height() or 25
        assert table.height() == header_h + row_h * 4 + 4
        assert (
            table.verticalScrollBarPolicy()
            == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
