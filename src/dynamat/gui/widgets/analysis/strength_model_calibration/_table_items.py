"""Shared ``QTableWidgetItem`` subclasses for the calibration wizard.

Role
----
Home for table-cell types used by more than one part of the wizard.
Lives at the wizard package root rather than under ``pages/`` or
``widgets/`` because both subpackages consume it: ``pages/`` already
imports from ``widgets/`` (e.g. ``ModelBrowserWidget``), so a
``widgets`` → ``pages`` import would close an import cycle through
this package's ``__init__``.

Currently one type: :class:`NumericTableItem`, which restores
numeric ordering to sortable metric columns.  It was private to
:mod:`..widgets.calibration_browse_panel` until the per-test metric
tables on Pages 5 / 6 / 11 needed the same behaviour; hoisted here
rather than duplicated.

Ontology Terms
--------------
None.  Pure Qt presentation.

Related Modules
---------------
- :mod:`.pages._metric_table` — builds per-test metric cells on
  top of this item via ``metric_cell_item``.
- :mod:`.widgets.calibration_browse_panel` — run-listing table;
  original home of this class.

Public API
----------
- :class:`NumericTableItem`
"""

from __future__ import annotations

from PyQt6.QtWidgets import QTableWidgetItem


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
