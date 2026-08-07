"""Tests for the standalone CalibrationBrowsePanel widget.

The panel is presentation-only - all data fetching is delegated to a
query_fn: Callable[[str], list[CalibrationRunSummary]] injected at
construction.  Tests pass in-memory stubs so no ontology manager or
filesystem state is required.

Validates that:

- Construction with a stub query_fn and set_material("dyn:A356")
  populates the table with the expected row count and surfaces the
  table (not the empty-state placeholder).
- The column header vocabulary matches the user spec exactly - 13
  columns, fixed order.
- The Active column renders the filled-circle glyph for is_active=True
  rows and the open-circle glyph for is_active=False rows.
- The Type column renders "Single" for is_ensemble=False and
  "Ensemble" for is_ensemble=True.
- Sorting the Seeds column orders rows numerically, not lexically (3
  sorts before 10 - the documented NumericTableItem.__lt__ contract).
- The run_selected signal fires with the correct
  CalibrationRunSummary payload when a row is selected.
- Empty result lists swap the table out for the
  "No runs found for this material" placeholder.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtCore import Qt

from dynamat.gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
    ACTIVE_GLYPH,
    CalibrationBrowsePanel,
    CalibrationRunSummary,
    INACTIVE_GLYPH,
    TABLE_COLUMNS,
)


def _make_summary(name, **overrides):
    defaults = dict(
        method="PINN", is_ensemble=False, n_seeds=1,
        A=200.0, B=300.0, n=0.3, C=0.01, m=1.0,
        mean_ccc=0.95, n_tests=5, is_active=False, timestamp="2026-05-22",
    )
    defaults.update(overrides)
    jc = {}
    for key in ("A", "B", "n", "C", "m"):
        if defaults[key] is not None:
            jc[key] = defaults[key]
    return CalibrationRunSummary(
        run_dir=Path("."),
        run_name=name,
        method=defaults["method"],
        is_ensemble=defaults["is_ensemble"],
        n_seeds=defaults["n_seeds"],
        jc_params=jc,
        mean_ccc=defaults["mean_ccc"],
        n_tests=defaults["n_tests"],
        is_active=defaults["is_active"],
        timestamp=defaults["timestamp"],
        card_uri=f"dyn:{name}_card",
        activity_uri=f"dyn:{name}_activity",
    )


@pytest.fixture
def three_runs():
    return [
        _make_summary("run_a", n_seeds=3, is_active=True, is_ensemble=False),
        _make_summary("run_b", n_seeds=10, is_active=False, is_ensemble=True),
        _make_summary("run_c", n_seeds=1, is_active=False, is_ensemble=False),
    ]


@pytest.fixture
def empty_panel(qtbot):
    panel = CalibrationBrowsePanel(query_fn=lambda _uri: [])
    qtbot.addWidget(panel)
    return panel


@pytest.fixture
def populated_panel(qtbot, three_runs):
    panel = CalibrationBrowsePanel(query_fn=lambda _uri: three_runs)
    qtbot.addWidget(panel)
    panel.set_material("dyn:A356")
    return panel


class TestColumnHeaders:

    def test_table_column_count_matches_spec(self, empty_panel):
        assert empty_panel._table.columnCount() == 13
        assert len(TABLE_COLUMNS) == 13

    def test_column_headers_exact_order(self, empty_panel):
        expected = [
            "Run name", "Method", "Type", "Seeds",
            "A", "B", "n", "C", "m",
            "CCC", "Tests", "Active", "Timestamp",
        ]
        header = empty_panel._table.horizontalHeader()
        actual = [
            empty_panel._table.horizontalHeaderItem(i).text()
            for i in range(header.count())
        ]
        assert actual == expected

    def test_starts_with_placeholder_visible(self, empty_panel):
        assert empty_panel._left_stack.currentIndex() == 1


class TestPopulate:

    def test_set_material_populates_row_count(self, populated_panel, three_runs):
        assert populated_panel._table.rowCount() == len(three_runs)

    def test_set_material_swaps_to_table_view(self, populated_panel):
        assert populated_panel._left_stack.currentIndex() == 0

    def test_set_material_empty_shows_placeholder(self, qtbot):
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [])
        qtbot.addWidget(panel)
        panel.set_material("dyn:Unknown")
        assert panel._left_stack.currentIndex() == 1
        assert panel._table.rowCount() == 0

    def test_query_fn_exception_treated_as_empty(self, qtbot):
        def boom(_uri):
            raise RuntimeError("backend down")
        panel = CalibrationBrowsePanel(query_fn=boom)
        qtbot.addWidget(panel)
        panel.set_material("dyn:Whatever")
        assert panel._table.rowCount() == 0
        assert panel._left_stack.currentIndex() == 1


class TestCellRendering:

    def test_active_glyph_for_active_row(self, populated_panel):
        for row in range(populated_panel._table.rowCount()):
            name = populated_panel._table.item(row, 0).text()
            glyph = populated_panel._table.item(row, 11).text()
            if name == "run_a":
                assert glyph == ACTIVE_GLYPH
            else:
                assert glyph == INACTIVE_GLYPH

    def test_type_column_single_vs_ensemble(self, populated_panel):
        types_by_name = {
            populated_panel._table.item(row, 0).text():
                populated_panel._table.item(row, 2).text()
            for row in range(populated_panel._table.rowCount())
        }
        assert types_by_name["run_a"] == "Single"
        assert types_by_name["run_b"] == "Ensemble"
        assert types_by_name["run_c"] == "Single"

    def test_ccc_renders_three_decimals(self, populated_panel):
        assert populated_panel._table.item(0, 9).text() == "0.950"

    def test_missing_jc_param_renders_em_dash(self, qtbot):
        summary = _make_summary("only_a", A=200.0, B=None, n=None, C=None, m=None)
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert panel._table.item(0, 4).text() == "200.000"
        for col in (5, 6, 7, 8):
            assert panel._table.item(0, col).text() == "—"

    def test_none_ccc_renders_em_dash(self, qtbot):
        summary = _make_summary("noccc", mean_ccc=None)
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert panel._table.item(0, 9).text() == "—"

    def test_long_timestamp_truncated_to_date(self, qtbot):
        summary = _make_summary("ts", timestamp="2026-05-22T14:33:01")
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert panel._table.item(0, 12).text() == "2026-05-22"


class TestNumericSort:

    def test_seeds_sorted_numerically_ascending(self, populated_panel):
        table = populated_panel._table
        table.sortItems(3, Qt.SortOrder.AscendingOrder)
        sorted_seeds = [int(table.item(r, 3).text()) for r in range(table.rowCount())]
        assert sorted_seeds == [1, 3, 10]

    def test_seeds_sorted_numerically_handles_two_vs_ten(self, qtbot):
        runs = [
            _make_summary("a", n_seeds=10),
            _make_summary("b", n_seeds=3),
        ]
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: runs)
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        panel._table.sortItems(3, Qt.SortOrder.AscendingOrder)
        sorted_seeds = [
            int(panel._table.item(r, 3).text())
            for r in range(panel._table.rowCount())
        ]
        assert sorted_seeds == [3, 10]

    def test_ccc_sort_with_none_sinks_to_bottom(self, qtbot):
        runs = [
            _make_summary("a", mean_ccc=0.5),
            _make_summary("b", mean_ccc=None),
            _make_summary("c", mean_ccc=0.9),
        ]
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: runs)
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        panel._table.sortItems(9, Qt.SortOrder.AscendingOrder)
        names = [
            panel._table.item(r, 0).text()
            for r in range(panel._table.rowCount())
        ]
        assert names == ["a", "c", "b"]


class TestRunSelectedSignal:

    def test_signal_fires_on_row_select(self, qtbot, populated_panel, three_runs):
        received = []
        populated_panel.run_selected.connect(received.append)
        populated_panel._table.setCurrentCell(2, 0)
        assert received, "expected run_selected to fire on row change"
        assert received[-1].run_name == "run_c"
        assert received[-1] is three_runs[2]

    def test_current_summary_returns_selected_payload(self, populated_panel, three_runs):
        populated_panel._table.setCurrentCell(1, 0)
        current = populated_panel.current_summary()
        assert current is not None
        assert current.run_name == "run_b"
        assert current is three_runs[1]

    def test_current_summary_none_when_no_selection(self, empty_panel):
        assert empty_panel.current_summary() is None


class TestDetailPane:

    def test_missing_ttl_renders_not_found_comment(self, qtbot, tmp_path):
        summary = CalibrationRunSummary(
            run_dir=tmp_path,
            run_name="nottl",
            method="PINN",
            is_ensemble=False,
            n_seeds=1,
        )
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        text = panel._ttl_preview.toPlainText()
        assert "parameter_card.ttl not found" in text

    def test_ttl_loaded_when_present(self, qtbot, tmp_path):
        ttl = "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        (tmp_path / "RUN_parameter_card.ttl").write_text(ttl, encoding="utf-8")
        summary = CalibrationRunSummary(
            run_dir=tmp_path,
            run_name="r",
            method="PINN",
            is_ensemble=False,
            n_seeds=1,
        )
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert "@prefix dyn:" in panel._ttl_preview.toPlainText()


class TestMultiSelection:
    """Extended selection backing the launcher's Build Ensemble action."""

    @staticmethod
    def _select_rows(panel, rows):
        from PyQt6.QtCore import QItemSelectionModel
        table = panel._table
        table.clearSelection()
        flags = (
            QItemSelectionModel.SelectionFlag.Select
            | QItemSelectionModel.SelectionFlag.Rows
        )
        model = table.model()
        for row in rows:
            table.selectionModel().select(model.index(row, 0), flags)

    def test_selection_mode_is_extended(self, populated_panel):
        from PyQt6.QtWidgets import QAbstractItemView
        assert (
            populated_panel._table.selectionMode()
            == QAbstractItemView.SelectionMode.ExtendedSelection
        )

    def test_selected_summaries_returns_multi_rows_in_order(
        self, populated_panel,
    ):
        self._select_rows(populated_panel, [2, 0])
        names = [s.run_name for s in populated_panel.selected_summaries()]
        assert names == ["run_a", "run_c"]  # visual order, not click order

    def test_selection_changed_emits_full_selection(self, populated_panel):
        received: list[list] = []
        populated_panel.selection_changed.connect(received.append)
        self._select_rows(populated_panel, [0, 1, 2])
        assert received, "expected selection_changed to fire"
        assert [s.run_name for s in received[-1]] == [
            "run_a", "run_b", "run_c",
        ]

    def test_selection_changed_emits_empty_on_clear(self, populated_panel):
        self._select_rows(populated_panel, [0, 1])
        received: list[list] = []
        populated_panel.selection_changed.connect(received.append)
        populated_panel._table.clearSelection()
        assert received and received[-1] == []

    def test_selected_summaries_survive_sort(self, populated_panel):
        # Seeds ascending: run_c (1), run_a (3), run_b (10).  The
        # UserRole index mapping must keep summaries attached to their
        # rows through the resort.
        populated_panel._table.sortItems(3, Qt.SortOrder.AscendingOrder)
        self._select_rows(populated_panel, [0, 1, 2])
        names = [s.run_name for s in populated_panel.selected_summaries()]
        assert names == ["run_c", "run_a", "run_b"]

    def test_single_click_still_drives_current_summary(self, populated_panel):
        populated_panel._table.setCurrentCell(1, 0)
        assert populated_panel.current_summary().run_name == "run_b"
