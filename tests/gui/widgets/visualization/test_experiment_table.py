"""Tests for dynamat.gui.widgets.visualization.experiment_table.

Validates that:
- Filtering hides rows and never unchecks; the count says how many checked
  tests are hidden.
- A click on a box checks that row and leaves the selection alone; inside a
  selection of several rows it, or the space bar, acts on all of them.
- "Check shown" respects the filters, "Uncheck all" does not, and checking
  very many tests asks first.
- A new list of tests keeps the checked ones and the chosen batch.
- One selected row is the highlighted test; none or several are not.
- A sorted table keeps its rows in place while boxes are clicked.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMessageBox

from dynamat.gui.widgets.visualization import data_source as ds
from dynamat.gui.widgets.visualization import experiment_table as table_module
from dynamat.gui.widgets.visualization.experiment_table import ExperimentTable


def _test(number, material="A356", batch="B1", **files):
    return ds.TestFiles(
        specimen_id=f"DYNML-{material}-{number:04d}", test_id=f"T{number}",
        batch_id=batch, material=material, **(files or {"processed_csv": Path("p")}))


@pytest.fixture
def tests():
    return [_test(1), _test(2), _test(3), _test(4, "SS316", "B2"), _test(5, "SS316", "B2")]


@pytest.fixture
def table(qtbot, tests):
    table = ExperimentTable()
    qtbot.addWidget(table)
    table.set_tests(tests)
    table.resize(700, 500)
    table.show()
    return table


@pytest.fixture
def click(qtbot, table):
    """Click a cell; column 0 holds the box."""
    def do(row, column=0, modifier=Qt.KeyboardModifier.NoModifier):
        view = table.view
        point = view.visualRect(view.model().index(row, column)).center()
        qtbot.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, modifier, point)
    return do


def _checked(table):
    return [test.test_id for test in table.checked_tests()]


def _shown(table):
    return [test.test_id for test in table.shown_tests()]


def _choose_batch(table, name):
    table.batch_combo.setCurrentIndex(table.batch_combo.findData(name))


class TestFilters:

    def test_checked_tests_of_several_batches(self, table, click):
        _choose_batch(table, "B1")
        click(0)
        _choose_batch(table, "B2")
        assert _shown(table) == ["T4", "T5"]
        click(1)
        assert _checked(table) == ["T1", "T5"]
        assert table.count_label.text() == "2 checked, 1 hidden by the filter"
        _choose_batch(table, None)
        assert table.count_label.text() == "2 checked"

    @pytest.mark.parametrize("search, shown", [
        ("ss316", ["T4", "T5"]), ("b1 0002", ["T2"]), ("0002 ss316", []), ("  ", None)])
    def test_search_needs_every_word(self, table, tests, search, shown):
        table.search_edit.setText(search)
        assert _shown(table) == ([t.test_id for t in tests] if shown is None else shown)


class TestChecking:

    def test_a_box_leaves_the_selection_alone(self, qtbot, table, click):
        click(2, 1)
        with qtbot.assertNotEmitted(table.highlightChanged):
            click(0)
        assert _checked(table) == ["T1"]
        assert table.highlighted_test().test_id == "T3"
        click(0)
        assert _checked(table) == []

    def test_a_row_is_not_checked_by_selecting_it(self, qtbot, table, click):
        with qtbot.assertNotEmitted(table.checkedChanged):
            click(1, 1)
            click(3, 1, Qt.KeyboardModifier.ShiftModifier)

    def test_selected_rows_are_checked_together(self, qtbot, table, click):
        click(1, 1)
        click(3, 1, Qt.KeyboardModifier.ShiftModifier)
        with qtbot.waitSignals([table.checkedChanged], timeout=1000):
            click(2)
        assert _checked(table) == ["T2", "T3", "T4"]
        click(4)                            # outside the selection: itself only
        assert _checked(table) == ["T2", "T3", "T4", "T5"]
        click(2)
        assert _checked(table) == ["T5"]

    def test_space(self, qtbot, table, click):
        click(0)
        click(0, 1)
        click(2, 1, Qt.KeyboardModifier.ShiftModifier)
        qtbot.keyClick(table.view, Qt.Key.Key_Space)
        assert _checked(table) == ["T1", "T2", "T3"]
        qtbot.keyClick(table.view, Qt.Key.Key_Space)
        assert _checked(table) == []

    def test_buttons(self, table, click):
        assert not table.uncheck_btn.isEnabled()
        click(0)
        _choose_batch(table, "B2")
        table.check_shown_btn.click()
        assert _checked(table) == ["T1", "T4", "T5"]
        table.uncheck_btn.click()
        assert _checked(table) == []
        table.search_edit.setText("nothing like it")
        assert not table.check_shown_btn.isEnabled()

    def test_very_many_ask_first(self, table, monkeypatch):
        answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
        monkeypatch.setattr(table_module, "_ASK_ABOVE", 4)
        monkeypatch.setattr(
            table_module.QMessageBox, "question", lambda *_args: answers.pop(0))
        table._set_checked(table.model.tests[:4], True)
        assert len(answers) == 2 and len(_checked(table)) == 4
        table.check_shown_btn.click()
        assert len(_checked(table)) == 4
        table.check_shown_btn.click()
        assert len(_checked(table)) == 5 and not answers


class TestNewList:

    def test_keeps_the_checked_tests_and_the_batch(self, qtbot, table, tests, click):
        _choose_batch(table, "B2")
        click(0)
        click(1)
        with qtbot.assertNotEmitted(table.checkedChanged):
            table.set_tests([_test(0), *tests[:4], _test(6, "SS316", "B2")])
        assert _checked(table) == ["T4"] and _shown(table) == ["T4", "T6"]

    def test_a_batch_that_is_gone_shows_all(self, table, tests):
        _choose_batch(table, "B2")
        table.set_tests(tests[:3])
        assert _shown(table) == ["T1", "T2", "T3"]

    def test_the_same_list_keeps_the_selection(self, table, tests, click):
        click(1, 1)
        table.set_tests(list(tests))
        assert table.highlighted_test().test_id == "T2"


class TestHighlight:

    def test_one_row_only(self, qtbot, table, click):
        with qtbot.waitSignal(table.highlightChanged, timeout=1000):
            click(1, 1)
        assert table.highlighted_test().test_id == "T2"
        click(3, 1, Qt.KeyboardModifier.ControlModifier)
        assert table.highlighted_test() is None

    def test_a_hidden_row_is_not_highlighted(self, qtbot, table, click):
        click(1, 1)
        with qtbot.waitSignal(table.highlightChanged, timeout=1000):
            _choose_batch(table, "B2")
        assert table.highlighted_test() is None


class TestSorting:

    def test_checked_first_and_rows_stay_put(self, table, click):
        click(3)
        table.view.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        assert _shown(table)[0] == "T4"
        order = _shown(table)
        click(2)
        assert _shown(table) == order and _checked(table) == sorted([order[2], "T4"])


def test_data_column():
    text = table_module._data_text
    assert text(_test(1, raw_csv=Path("r"), processed_csv=Path("p"))) == "raw, processed"
    assert text(_test(1, sim_csvs=(Path("a"),))) == "1 sim"
    assert text(_test(1, raw_csv=Path("r"), sim_csvs=(Path("a"), Path("b")))) == "raw, 2 sims"
