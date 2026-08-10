"""Tests for the standalone CalibrationBrowsePanel widget.

The panel is presentation-only - all data fetching is delegated to a
query_fn: Callable[[str], list[CalibrationRunSummary]] injected at
construction.  Tests pass in-memory stubs so no ontology manager or
filesystem state is required.

Validates that:

- Construction with a stub query_fn and set_material("dyn:A356")
  populates the table with the expected row count and surfaces the
  table (not the empty-state placeholder).
- The column header vocabulary matches the model-agnostic schema
  adopted 2026-08-10: no per-model parameter columns, six DQV fit
  metrics, and a Basis column stating what those metrics scored.
- The Active column renders the filled-circle glyph for is_active=True
  rows and the open-circle glyph for is_active=False rows.
- The Type column renders "Single" for is_ensemble=False and
  "Ensemble" for is_ensemble=True.
- A ZA run renders content in every metric column - the regression the
  schema change exists to fix (the old A/B/n/C/m columns were
  em-dashes on every non-JC row).
- Sorting the Seeds column orders rows numerically, not lexically (3
  sorts before 10 - the documented NumericTableItem.__lt__ contract).
- The run_selected signal fires with the correct
  CalibrationRunSummary payload when a row is selected.
- Selecting a row fills the detail pane's parameter table from that
  run's own parameter set (with the +/- uncertainty term and unit),
  and clears back to a placeholder on empty selections.
- Empty result lists swap the table out for the
  "No runs found for this material" placeholder.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtCore import Qt

from dynamat.gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
    ACTIVE_GLYPH,
    BASIS_MODEL,
    BASIS_NN_SURFACE,
    CalibrationBrowsePanel,
    CalibrationRunSummary,
    INACTIVE_GLYPH,
    METRIC_COLUMNS,
    TABLE_COLUMNS,
)


#: Column positions, resolved by header so the tests survive a
#: schema reorder the same way the production code does.
COL = {header: idx for idx, (header, _hint) in enumerate(TABLE_COLUMNS)}

_DEFAULT_METRICS = {
    "RMSE": 40.30,
    "NRMSE": 0.0931,
    "CCC": 0.9481,
    "mean_bias": 27.98,
    "max_abs_error": 82.67,
    "rho_e": 0.9997,
}


def _make_summary(name, **overrides):
    defaults = dict(
        method="PINN", is_ensemble=False, n_seeds=1,
        jc_params={"A": 200.0, "B": 300.0, "n": 0.3, "C": 0.01, "m": 1.0},
        param_uncertainty={},
        param_units={},
        model_key="johnson_cook",
        model_label="JC",
        metrics=dict(_DEFAULT_METRICS),
        metric_basis=BASIS_NN_SURFACE,
        n_tests=5, is_active=False, timestamp="2026-05-22",
    )
    defaults.update(overrides)
    return CalibrationRunSummary(
        run_dir=Path("."),
        run_name=name,
        card_uri=f"dyn:{name}_card",
        activity_uri=f"dyn:{name}_activity",
        **defaults,
    )


@pytest.fixture
def three_runs():
    return [
        _make_summary("run_a", n_seeds=3, is_active=True, is_ensemble=False),
        _make_summary(
            "run_b", n_seeds=10, is_active=False, is_ensemble=True,
            metric_basis=BASIS_MODEL,
        ),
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
        assert empty_panel._table.columnCount() == len(TABLE_COLUMNS)
        assert len(TABLE_COLUMNS) == 16

    def test_column_headers_exact_order(self, empty_panel):
        expected = [
            "Run name", "Model", "Method", "Type", "Seeds", "Basis",
            "Gate",
            "RMSE", "NRMSE", "CCC", "Bias", "Max err", "rho_e",
            "Tests", "Active", "Timestamp",
        ]
        header = empty_panel._table.horizontalHeader()
        actual = [
            empty_panel._table.horizontalHeaderItem(i).text()
            for i in range(header.count())
        ]
        assert actual == expected

    def test_no_model_specific_parameter_columns(self, empty_panel):
        """The schema must not name any one model's parameters.

        The regression this pins: A/B/n/C/m columns rendered em-dashes
        on every Zerilli-Armstrong row.
        """
        headers = {h for h, _ in TABLE_COLUMNS}
        assert headers.isdisjoint({"A", "B", "n", "C", "m", "C1", "C2"})

    def test_metric_columns_spliced_from_metric_spec(self, empty_panel):
        headers = [h for h, _ in TABLE_COLUMNS]
        for header, _key, _fmt in METRIC_COLUMNS:
            assert header in headers

    def test_metric_headers_carry_basis_tooltip(self, empty_panel):
        for header, _key, _fmt in METRIC_COLUMNS:
            item = empty_panel._table.horizontalHeaderItem(COL[header])
            assert BASIS_NN_SURFACE in item.toolTip()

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
            name = populated_panel._table.item(row, COL["Run name"]).text()
            glyph = populated_panel._table.item(row, COL["Active"]).text()
            if name == "run_a":
                assert glyph == ACTIVE_GLYPH
            else:
                assert glyph == INACTIVE_GLYPH

    def test_type_column_single_vs_ensemble(self, populated_panel):
        types_by_name = {
            populated_panel._table.item(row, COL["Run name"]).text():
                populated_panel._table.item(row, COL["Type"]).text()
            for row in range(populated_panel._table.rowCount())
        }
        assert types_by_name["run_a"] == "Single"
        assert types_by_name["run_b"] == "Ensemble"
        assert types_by_name["run_c"] == "Single"

    def test_metric_columns_use_shared_format_specs(self, populated_panel):
        table = populated_panel._table
        assert table.item(0, COL["RMSE"]).text() == "40.30"
        assert table.item(0, COL["NRMSE"]).text() == "0.0931"
        assert table.item(0, COL["CCC"]).text() == "0.9481"
        assert table.item(0, COL["Bias"]).text() == "27.98"
        assert table.item(0, COL["Max err"]).text() == "82.67"
        assert table.item(0, COL["rho_e"]).text() == "1.000"

    def test_basis_column_distinguishes_nn_from_model(self, populated_panel):
        basis_by_name = {
            populated_panel._table.item(row, COL["Run name"]).text():
                populated_panel._table.item(row, COL["Basis"]).text()
            for row in range(populated_panel._table.rowCount())
        }
        assert basis_by_name["run_a"] == BASIS_NN_SURFACE
        assert basis_by_name["run_b"] == BASIS_MODEL

    def test_za_row_renders_every_metric_column(self, qtbot):
        """A ZA run must show content in every column - the whole point."""
        za = _make_summary(
            "za_run",
            model_key="zerilli_armstrong_fcc",
            model_label="ZA (FCC)",
            jc_params={"C1": 90.0, "C2": 1200.0, "C3": 0.004,
                       "C4": 1e-4, "C5": 200.0, "m": 0.5},
        )
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [za])
        qtbot.addWidget(panel)
        panel.set_material("dyn:SS316")
        assert panel._table.item(0, COL["Model"]).text() == "ZA (FCC)"
        for header, _key, _fmt in METRIC_COLUMNS:
            assert panel._table.item(0, COL[header]).text() != "—"

    def test_missing_metric_renders_em_dash(self, qtbot):
        summary = _make_summary("partial", metrics={"CCC": 0.9})
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert panel._table.item(0, COL["CCC"]).text() == "0.9000"
        assert panel._table.item(0, COL["RMSE"]).text() == "—"

    def test_gate_column_renders_the_verdict(self, qtbot):
        """PASS / FAIL / em-dash from the surface_gate DQV metric.

        Em-dash (gate unknown, pre-gate card) must never render as
        FAIL — the merge warns on unknown but blocks on failed.
        """
        rows = [
            _make_summary("pass", metrics={"surface_gate": 1.0}),
            _make_summary("fail", metrics={"surface_gate": 0.0}),
            _make_summary("unknown", metrics={}),
        ]
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: rows)
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        rendered = {
            panel._table.item(i, COL["Run name"]).text():
            panel._table.item(i, COL["Gate"]).text()
            for i in range(3)
        }
        assert rendered == {"pass": "PASS", "fail": "FAIL", "unknown": "—"}

    def test_missing_model_label_renders_em_dash(self, qtbot):
        summary = _make_summary("nolabel", model_label="", metric_basis="")
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert panel._table.item(0, COL["Model"]).text() == "—"
        assert panel._table.item(0, COL["Basis"]).text() == "—"

    def test_long_timestamp_truncated_to_date(self, qtbot):
        summary = _make_summary("ts", timestamp="2026-05-22T14:33:01")
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert panel._table.item(0, COL["Timestamp"]).text() == "2026-05-22"


class TestNumericSort:

    def test_seeds_sorted_numerically_ascending(self, populated_panel):
        table = populated_panel._table
        table.sortItems(COL["Seeds"], Qt.SortOrder.AscendingOrder)
        sorted_seeds = [
            int(table.item(r, COL["Seeds"]).text())
            for r in range(table.rowCount())
        ]
        assert sorted_seeds == [1, 3, 10]

    def test_seeds_sorted_numerically_handles_two_vs_ten(self, qtbot):
        runs = [
            _make_summary("a", n_seeds=10),
            _make_summary("b", n_seeds=3),
        ]
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: runs)
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        panel._table.sortItems(COL["Seeds"], Qt.SortOrder.AscendingOrder)
        sorted_seeds = [
            int(panel._table.item(r, COL["Seeds"]).text())
            for r in range(panel._table.rowCount())
        ]
        assert sorted_seeds == [3, 10]

    def test_ccc_sort_with_missing_sinks_to_bottom(self, qtbot):
        runs = [
            _make_summary("a", metrics={"CCC": 0.5}),
            _make_summary("b", metrics={}),
            _make_summary("c", metrics={"CCC": 0.9}),
        ]
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: runs)
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        panel._table.sortItems(COL["CCC"], Qt.SortOrder.AscendingOrder)
        names = [
            panel._table.item(r, COL["Run name"]).text()
            for r in range(panel._table.rowCount())
        ]
        assert names == ["a", "c", "b"]

    def test_rmse_sorts_numerically_not_lexically(self, qtbot):
        runs = [
            _make_summary("a", metrics={"RMSE": 9.5}),
            _make_summary("b", metrics={"RMSE": 12.3}),
        ]
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: runs)
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        panel._table.sortItems(COL["RMSE"], Qt.SortOrder.AscendingOrder)
        names = [
            panel._table.item(r, COL["Run name"]).text()
            for r in range(panel._table.rowCount())
        ]
        assert names == ["a", "b"]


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


class TestParameterTable:

    def _param_rows(self, panel) -> dict[str, tuple[str, str]]:
        table = panel._param_table._table
        return {
            table.item(r, 0).text(): (
                table.item(r, 1).text(), table.item(r, 2).text(),
            )
            for r in range(table.rowCount())
        }

    def test_selecting_a_run_lists_its_parameters(self, populated_panel):
        rows = self._param_rows(populated_panel)
        assert list(rows) == ["A", "B", "n", "C", "m"]
        assert rows["A"][0] == "200"

    def test_parameter_rows_follow_the_runs_own_model(self, qtbot):
        za = _make_summary(
            "za_run",
            model_key="zerilli_armstrong_fcc",
            model_label="ZA (FCC)",
            jc_params={"C1": 90.0, "C2": 1200.0, "C3": 0.004,
                       "C4": 1e-4, "C5": 200.0, "m": 0.5},
        )
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [za])
        qtbot.addWidget(panel)
        panel.set_material("dyn:SS316")
        rows = self._param_rows(panel)
        assert list(rows) == ["C1", "C2", "C3", "C4", "C5", "m"]
        # 6-significant-digit formatting keeps a 1e-4 parameter readable
        # where a fixed .3f would print "0.000".
        assert rows["C4"][0] == "0.0001"

    def test_uncertainty_rendered_as_plus_minus(self, qtbot):
        summary = _make_summary(
            "withse",
            jc_params={"A": 200.0, "B": 300.0},
            param_uncertainty={"A": 5.25},
            param_units={"A": "MPa", "B": "MPa"},
        )
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        rows = self._param_rows(panel)
        assert rows["A"] == ("200 ± 5.25", "MPa")
        # No uncertainty on B -> bare value, no stray separator.
        assert rows["B"] == ("300", "MPa")

    def test_dimensionless_param_renders_em_dash_unit(self, populated_panel):
        rows = self._param_rows(populated_panel)
        assert rows["n"][1] == "—"

    def test_header_names_the_model(self, populated_panel):
        table = populated_panel._param_table._table
        assert table.horizontalHeaderItem(0).text() == "Parameter — JC"

    def test_card_without_parameters_shows_placeholder(self, qtbot):
        summary = _make_summary("noparams", jc_params={})
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [summary])
        qtbot.addWidget(panel)
        panel.set_material("dyn:X")
        assert panel._param_table._stack.currentIndex() == 0

    def test_empty_material_clears_the_parameter_table(self, qtbot):
        panel = CalibrationBrowsePanel(query_fn=lambda _uri: [])
        qtbot.addWidget(panel)
        panel.set_material("dyn:Unknown")
        assert panel._param_table._stack.currentIndex() == 0
        assert panel._param_table._table.rowCount() == 0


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
