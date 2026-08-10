"""Shared table primitives for the calibration wizard.

Role
----
Home for table helpers used by more than one part of the wizard.
Lives at the wizard package root rather than under ``pages/`` or
``widgets/`` because both subpackages consume it: ``pages/`` already
imports from ``widgets/`` (e.g. ``ModelBrowserWidget``), so a
``widgets`` → ``pages`` import would close an import cycle through
this package's ``__init__``.

Two entries:

- :class:`NumericTableItem` restores numeric ordering to sortable
  metric columns.  It was private to
  :mod:`..widgets.calibration_browse_panel` until the per-test metric
  tables on Pages 5 / 6 / 11 needed the same behaviour; hoisted here
  rather than duplicated.
- :func:`fit_table_height` sizes a bounded table to exactly its rows,
  so a column of stacked tables shows each one whole instead of
  handing every block its own scrollbar.

Ontology Terms
--------------
None.  Pure Qt presentation.

Related Modules
---------------
- :mod:`.pages._metric_table` — builds per-test metric cells on
  top of this item via ``metric_cell_item``.
- :mod:`.widgets.calibration_browse_panel` — run-listing table;
  original home of :class:`NumericTableItem`.
- :mod:`.pages.evaluation_page` — the scrolled left column that
  :func:`fit_table_height` was factored out for.

Public API
----------
- :class:`NumericTableItem`
- :func:`fit_table_height`
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem


#: Padding added to a fitted table height — covers the frame and keeps
#: the last row clear of the bottom border.  Matches the constant the
#: DQV-setup bounds table and the two gate widgets already use.
_FIT_PADDING_PX = 4


class NumericTableItem(QTableWidgetItem):
    """Table cell that sorts by an attached numeric key.

    Qt's default ``QTableWidgetItem`` sorts lexically — ``"10"``
    sorts before ``"3"`` because ``"1" < "3"``, and ``"9.50"``
    lands after ``"12.30"``.  Overriding ``__lt__`` to compare a
    stored ``_sort_key`` float restores numeric ordering for any
    column whose text is a formatted number.

    The key is kept separate from the text on purpose: cells can
    carry decorated text (``"—"``, ``"12.30 ± 1.50"``) and still
    sort on the underlying value.  Cells with ``None`` keys sort to
    the end in ascending order, matching the em-dash placeholder
    semantics.

    Parameters
    ----------
    text : str
        Display text for the cell, already formatted.
    sort_key : float or None
        Value the header sort compares.  ``None`` for
        missing / non-numeric cells.
    """

    def __init__(self, text: str, sort_key: float | None):
        super().__init__(text)
        self._sort_key: float | None = sort_key

    def __lt__(self, other: object) -> bool:  # type: ignore[override]
        if isinstance(other, NumericTableItem):
            mine = self._sort_key
            theirs = other._sort_key
            if mine is None and theirs is None:
                return False
            if mine is None:
                return False  # None sinks to bottom on ascending sort
            if theirs is None:
                return True
            return mine < theirs
        return super().__lt__(other)


def fit_table_height(table: QTableWidget, max_rows: int | None = None) -> None:
    """Size ``table`` to show its rows whole, with no vertical scrollbar.

    For a table whose row count is bounded and small — a parameter
    card, a seed list, a bounds corridor — an internal scrollbar is
    pure loss: the widget is already short enough to show everything,
    and scrolling it hides content behind a gesture.  Fixing the height
    to the content lets a column of stacked tables be scrolled *as a
    column* instead of each block fighting for the same pixels.

    Call this again after any ``setRowCount`` — the height is a
    snapshot of the current row count, not a live binding.

    Parameters
    ----------
    table : QTableWidget
        Table to resize.  Its vertical scrollbar is switched off.
    max_rows : int or None, optional
        Cap on the number of rows to size for.  When the table holds
        more, the height stops here and the scrollbar comes back — the
        escape hatch for a table that is *usually* short but has no
        hard bound.  ``None`` (default) always fits every row.

    Notes
    -----
    Uses ``defaultSectionSize`` rather than ``sizeHintForRow(0)``: the
    latter is 0 on an empty table and would collapse the widget to its
    header, which is exactly the state a freshly-built table is in.
    """
    rows = table.rowCount()
    capped = max_rows is not None and rows > max_rows
    if capped:
        rows = max_rows
    table.setVerticalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAsNeeded if capped
        else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    row_h = table.verticalHeader().defaultSectionSize()
    header_h = table.horizontalHeader().height() or 25
    table.setFixedHeight(header_h + row_h * rows + _FIT_PADDING_PX)
