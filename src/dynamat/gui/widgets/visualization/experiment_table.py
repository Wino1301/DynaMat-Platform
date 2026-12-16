"""
Checkable table of the saved tests: what the Visualize tab plots.

Role
----
The selector of the Visualize tab.  A checked box puts a test on the plot,
as on the calibration wizard's Dataset page; the batch and search filters
only hide rows, so tests of several batches can be checked one filter after
the other.  Which tests are checked is kept in the table's model, apart
from the rows that are shown and from the rows that are selected.

Selecting rows does not plot them.  It marks several at once (Shift / Ctrl
click) for one click on a box, or the space bar, to check or uncheck them
together; a single selected row names the test to highlight.

Ontology Terms
--------------
None directly; the material and batch names arrive on
:class:`~dynamat.gui.widgets.visualization.data_source.TestFiles`.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.visualization.visualization_widget` — loads and
  draws the checked tests
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.dataset_exploration_page`
  — the calibration table this one follows; its boxes drop tests that are
  already loaded and answer to the quality gates, so the two share no code
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from PyQt6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QSortFilterProxyModel,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from .data_source import TestFiles

_COLUMNS = ("", "Specimen", "Material", "Batch", "Data")
_COL_CHECK = 0
_COL_SPECIMEN = 1
# Checking more tests than this asks first: each keeps its whole file in
# memory while it is checked, about 7 MB for a processed one.
_ASK_ABOVE = 100
_MB_PER_TEST = 7
# Added to the text height, in pixels: room for the box, more rows in view.
_ROW_PADDING = 8
# A row's sort value; checked tests sort before the others.
_SORT_ROLE = Qt.ItemDataRole.UserRole


class ExperimentTableModel(QAbstractTableModel):
    """
    The discovered tests and which of them are checked.

    Parameters
    ----------
    parent : QWidget, optional

    Attributes
    ----------
    tests : list of TestFiles
        Every row, in discovery order.

    Signals
    -------
    checkRequested(int, bool)
        The user clicked the box of a row.  The view decides which rows
        that stands for and calls :meth:`set_checked`.
    """

    checkRequested = pyqtSignal(int, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tests: list[TestFiles] = []
        # (specimen_id, test_id): survives a new scan, which makes new entries.
        self._checked: set[tuple[str, str]] = set()

    @staticmethod
    def _key(test: TestFiles) -> tuple[str, str]:
        return test.specimen_id, test.test_id

    def set_tests(self, tests: Sequence[TestFiles]) -> None:
        """Replace the rows; a test that is still there stays checked."""
        self.beginResetModel()
        self.tests = list(tests)
        self._checked &= {self._key(test) for test in self.tests}
        self.endResetModel()

    def is_checked(self, test: TestFiles) -> bool:
        """Whether *test* is checked."""
        return self._key(test) in self._checked

    def checked_tests(self) -> list[TestFiles]:
        """The checked tests in discovery order, shown or not."""
        return [test for test in self.tests if self.is_checked(test)]

    def set_checked(self, tests: Iterable[TestFiles], checked: bool) -> None:
        """Check or uncheck *tests*."""
        keys = {self._key(test) for test in tests}
        self._checked = self._checked | keys if checked else self._checked - keys
        if self.tests:
            self.dataChanged.emit(
                self.index(0, _COL_CHECK), self.index(len(self.tests) - 1, _COL_CHECK),
                [Qt.ItemDataRole.CheckStateRole])

    # ------------------------------------------------- QAbstractTableModel
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        """One row per test."""
        return 0 if parent.isValid() else len(self.tests)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        """The box and what is known of the test."""
        return 0 if parent.isValid() else len(_COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = 0) -> Any:
        """Column titles."""
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return _COLUMNS[section]
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        """The first column carries the box."""
        flags = super().flags(index)
        if index.column() == _COL_CHECK:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        """Text, box and sort value of a cell."""
        test = self.tests[index.row()]
        if index.column() == _COL_CHECK:
            checked = self.is_checked(test)
            if role == Qt.ItemDataRole.CheckStateRole:
                return Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
            return int(not checked) if role == _SORT_ROLE else None
        if role in (Qt.ItemDataRole.DisplayRole, _SORT_ROLE):
            return (
                test.specimen_id, test.material or "", test.batch_id or "", _data_text(test),
            )[index.column() - _COL_SPECIMEN]
        return None

    def setData(self, index: QModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole) -> bool:
        """Pass a click on a box on; :meth:`set_checked` changes it."""
        if index.column() != _COL_CHECK or role != Qt.ItemDataRole.CheckStateRole:
            return False
        self.checkRequested.emit(index.row(), Qt.CheckState(value) == Qt.CheckState.Checked)
        return True


class _ExperimentFilter(QSortFilterProxyModel):
    """Rows of the chosen batch that contain every search term."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._batch: str | None = None
        self._terms: list[str] = []
        self.setSortRole(_SORT_ROLE)
        # Sorted on request only: a checked row must not move under the mouse.
        self.setDynamicSortFilter(False)

    def set_filter(self, batch: str | None, search: str) -> None:
        """Show *batch* (``None``: every one) and the words of *search*."""
        self._batch = batch
        self._terms = search.casefold().split()
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, _source_parent: QModelIndex) -> bool:
        """Whether the test of *source_row* is shown."""
        test = self.sourceModel().tests[source_row]
        if self._batch is not None and test.batch_id != self._batch:
            return False
        text = " ".join((test.specimen_id, test.material or "", test.batch_id or "")).casefold()
        return all(term in text for term in self._terms)


class _ExperimentView(QTableView):
    """
    Table whose boxes and selection do not disturb each other.

    Signals
    -------
    spacePressed()
        Check or uncheck the selected rows.
    """

    spacePressed = pyqtSignal()

    def selectionCommand(
        self, index: QModelIndex, event: QEvent | None = None,
    ) -> QItemSelectionModel.SelectionFlag:
        """A click on a box leaves the selection, and so the highlight, alone."""
        if isinstance(event, QMouseEvent) and index.column() == _COL_CHECK:
            return QItemSelectionModel.SelectionFlag.NoUpdate
        return super().selectionCommand(index, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Space acts on every selected row, whichever cell is current."""
        if event.key() == Qt.Key.Key_Space:
            self.spacePressed.emit()
        else:
            super().keyPressEvent(event)


class ExperimentTable(QWidget):
    """
    The test selector: filters, checkable table, buttons and a count.

    Parameters
    ----------
    parent : QWidget, optional

    Signals
    -------
    checkedChanged()
        The user checked or unchecked tests.  Not emitted by
        :meth:`set_tests` and :meth:`uncheck_all`.
    highlightChanged()
        Another test, or none, is the one selected row.
    """

    checkedChanged = pyqtSignal()
    highlightChanged = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = ExperimentTableModel(self)
        self._filter = _ExperimentFilter(self)
        self._filter.setSourceModel(self.model)
        self._highlighted: TestFiles | None = None
        self._build_ui()
        self.model.checkRequested.connect(self._on_check_requested)
        self._refresh_count()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        batch_row = QHBoxLayout()
        batch_row.addWidget(QLabel("Batch"))
        self.batch_combo = QComboBox()
        self.batch_combo.setToolTip(
            "Show only the tests of one batch; checked tests stay checked")
        self.batch_combo.addItem("All batches", None)
        self.batch_combo.currentIndexChanged.connect(self._on_filter_changed)
        batch_row.addWidget(self.batch_combo, stretch=1)
        layout.addLayout(batch_row)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search specimen, material or batch")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._on_filter_changed)
        layout.addWidget(self.search_edit)

        self.view = _ExperimentView()
        self.view.setModel(self._filter)
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setWordWrap(False)
        rows = self.view.verticalHeader()
        rows.setVisible(False)
        rows.setDefaultSectionSize(self.view.fontMetrics().height() + _ROW_PADDING)
        self.view.setSortingEnabled(True)
        self.view.sortByColumn(_COL_SPECIMEN, Qt.SortOrder.AscendingOrder)
        self.view.setToolTip(
            "Check a box to plot the test; click a row to highlight its curves.\n"
            "Select several rows (Shift / Ctrl click) and check one of them, or\n"
            "press Space, to check them all.")
        self.view.spacePressed.connect(self._on_space)
        self.view.selectionModel().selectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.view, stretch=1)

        buttons = QHBoxLayout()
        self.check_shown_btn = QPushButton("Check shown")
        self.check_shown_btn.setToolTip("Check every test the filters show")
        self.check_shown_btn.clicked.connect(lambda: self._set_checked(self.shown_tests(), True))
        self.uncheck_btn = QPushButton("Uncheck all")
        self.uncheck_btn.setToolTip("Uncheck every test, hidden ones too")
        self.uncheck_btn.clicked.connect(lambda: self._set_checked(self.model.tests, False))
        buttons.addWidget(self.check_shown_btn)
        buttons.addWidget(self.uncheck_btn)
        layout.addLayout(buttons)

        self.count_label = QLabel()
        layout.addWidget(self.count_label)

    # --------------------------------------------------------------- tests
    def set_tests(self, tests: Sequence[TestFiles]) -> None:
        """
        List *tests*, keeping the filters and the checked ones.

        Parameters
        ----------
        tests : sequence of TestFiles
            As discovered.  Nothing happens when they are the listed ones.
        """
        if list(tests) == self.model.tests:
            return
        batch = self.batch_combo.currentData()
        self.batch_combo.blockSignals(True)
        self.batch_combo.clear()
        self.batch_combo.addItem("All batches", None)
        for name in sorted({test.batch_id for test in tests if test.batch_id}):
            self.batch_combo.addItem(name, name)
        self.batch_combo.setCurrentIndex(max(0, self.batch_combo.findData(batch)))
        self.batch_combo.blockSignals(False)

        self.model.set_tests(tests)
        self._on_filter_changed()
        self.view.resizeColumnsToContents()
        self._on_selection_changed()

    def checked_tests(self) -> list[TestFiles]:
        """The checked tests in discovery order, hidden ones included."""
        return self.model.checked_tests()

    def shown_tests(self) -> list[TestFiles]:
        """The tests the filters show, from top to bottom."""
        return [self._test_at(row) for row in range(self._filter.rowCount())]

    def highlighted_test(self) -> TestFiles | None:
        """The test of the one selected row; ``None`` for no or several rows."""
        selected = self._selected_tests()
        return selected[0] if len(selected) == 1 else None

    def uncheck_all(self) -> None:
        """Uncheck every test without emitting :attr:`checkedChanged`."""
        self.model.set_checked(self.model.tests, False)
        self._refresh_count()

    def _test_at(self, row: int) -> TestFiles:
        index = self._filter.mapToSource(self._filter.index(row, _COL_CHECK))
        return self.model.tests[index.row()]

    def _selected_tests(self) -> list[TestFiles]:
        return [self._test_at(index.row())
                for index in self.view.selectionModel().selectedRows(_COL_CHECK)]

    # ------------------------------------------------------------ handlers
    def _on_filter_changed(self, *_args: Any) -> None:
        self._filter.set_filter(self.batch_combo.currentData(), self.search_edit.text())
        header = self.view.horizontalHeader()
        self._filter.sort(header.sortIndicatorSection(), header.sortIndicatorOrder())
        self._refresh_count()

    def _on_selection_changed(self, *_args: Any) -> None:
        highlighted = self.highlighted_test()
        if highlighted != self._highlighted:
            self._highlighted = highlighted
            self.highlightChanged.emit()

    def _on_check_requested(self, row: int, checked: bool) -> None:
        """The box of a selected row stands for every selected row."""
        test, selected = self.model.tests[row], self._selected_tests()
        self._set_checked(selected if test in selected else [test], checked)

    def _on_space(self) -> None:
        selected = self._selected_tests()
        if selected:
            self._set_checked(selected, not all(map(self.model.is_checked, selected)))

    def _set_checked(self, tests: Sequence[TestFiles], checked: bool) -> None:
        """Check or uncheck *tests* for the user; ask before loading very many."""
        changing = [test for test in tests if self.model.is_checked(test) != checked]
        if not changing:
            return
        total = len(self.checked_tests()) + len(changing)
        if checked and total > _ASK_ABOVE and not self._confirm(total):
            return
        self.model.set_checked(changing, checked)
        self._refresh_count()
        self.checkedChanged.emit()

    def _confirm(self, total: int) -> bool:
        return QMessageBox.question(
            self, "Plot many tests",
            f"Plot {total} tests?  They take a while to load and need about "
            f"{total * _MB_PER_TEST / 1000:.1f} GB of memory.",
        ) == QMessageBox.StandardButton.Yes

    def _refresh_count(self) -> None:
        checked = self.checked_tests()
        hidden = len(checked) - sum(map(self.model.is_checked, self.shown_tests()))
        text = f"{len(checked)} checked" if checked else "No test checked"
        self.count_label.setText(f"{text}, {hidden} hidden by the filter" if hidden else text)
        self.check_shown_btn.setEnabled(self._filter.rowCount() > 0)
        self.uncheck_btn.setEnabled(bool(checked))


def _data_text(test: TestFiles) -> str:
    """What there is to plot, e.g. ``"raw, processed, 2 sims"``."""
    runs = len(test.sim_csvs)
    parts = (
        "raw" if test.has_raw else "",
        "processed" if test.has_processed else "",
        f"{runs} sim{'s' if runs > 1 else ''}" if runs else "",
    )
    return ", ".join(filter(None, parts))
