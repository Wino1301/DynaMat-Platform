"""Unit tests for the shared per-test metric table schema.

No torch.  Pin the column ordering + format precision, exercise
both rendering modes of ``format_metric_cell`` (ensemble
median±IQR, single-seed bare, missing → em-dash), and pin the
row → cache mapping helpers (``tag_row_index`` / ``metrics_at``),
which exist so Pages 6 / 11 keep resolving a selected row to the
right test after the table sorts.  ``central_value`` /
``metric_cell_item`` are pinned too: they attach the numeric sort
key that keeps header sorts comparing floats rather than the
formatted strings ("9.50" sorts after "12.30" without it).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem

from dynamat.gui.widgets.analysis.strength_model_calibration.pages._metric_table import (
    METRICS_ROLE,
    TABLE_METRICS,
    central_value,
    format_metric_cell,
    metric_cell_item,
    metrics_at,
    tag_row_index,
)


# ============================================================================
# TABLE_METRICS — pin column vocabulary
# ============================================================================

class TestTableMetricsSchema:

    def test_six_columns(self):
        assert len(TABLE_METRICS) == 6

    def test_field_ordering(self):
        fields = [f for f, _ in TABLE_METRICS]
        assert fields == [
            "RMSE", "NRMSE", "CCC", "mean_bias", "rho_e", "adequacy_ratio",
        ]

    def test_format_precision(self):
        fmts = dict(TABLE_METRICS)
        assert fmts["RMSE"] == "{:.2f}"
        assert fmts["NRMSE"] == "{:.4f}"
        assert fmts["CCC"] == "{:.4f}"
        assert fmts["mean_bias"] == "{:.2f}"
        assert fmts["rho_e"] == "{:.3f}"
        assert fmts["adequacy_ratio"] == "{:.3f}"


# ============================================================================
# format_metric_cell — single-seed / per-seed (ensemble_mode=False)
# ============================================================================

class TestFormatMetricCellBare:

    def test_bare_value_uses_format_spec(self):
        row = {"RMSE": 42.123}
        assert format_metric_cell(row, "RMSE", "{:.2f}", False) == "42.12"

    def test_missing_value_renders_em_dash(self):
        row = {"CCC": 0.95}
        assert format_metric_cell(row, "RMSE", "{:.2f}", False) == "—"

    def test_none_value_renders_em_dash(self):
        row = {"RMSE": None}
        assert format_metric_cell(row, "RMSE", "{:.2f}", False) == "—"


# ============================================================================
# format_metric_cell — ensemble row (ensemble_mode=True)
# ============================================================================

class TestFormatMetricCellEnsemble:

    def test_median_plus_iqr(self):
        row = {"RMSE_median": 10.0, "RMSE_iqr": 1.5}
        assert format_metric_cell(row, "RMSE", "{:.2f}", True) == "10.00 ± 1.50"

    def test_median_only_when_iqr_missing(self):
        row = {"RMSE_median": 10.0}
        assert format_metric_cell(row, "RMSE", "{:.2f}", True) == "10.00"

    def test_missing_median_renders_em_dash(self):
        row = {"RMSE_iqr": 1.0}  # iqr without median
        assert format_metric_cell(row, "RMSE", "{:.2f}", True) == "—"

    def test_bare_field_ignored_in_ensemble_mode(self):
        """Ensemble mode reads only ``_median`` / ``_iqr``, never bare field."""
        row = {"RMSE": 99.0}  # bare field set but no _median
        assert format_metric_cell(row, "RMSE", "{:.2f}", True) == "—"


# ============================================================================
# tag_row_index / metrics_at — sort-proof row → cache mapping
# ============================================================================

def _table_from(per_test, qtbot):
    """One-column table with each row stamped with its cache index."""
    table = QTableWidget(0, 1)
    qtbot.addWidget(table)
    for idx, metrics in enumerate(per_test):
        row = table.rowCount()
        table.insertRow(row)
        table.setItem(
            row, 0, tag_row_index(QTableWidgetItem(metrics["test_id"]), idx),
        )
    return table


class TestRowIndexMapping:

    def test_role_is_offset_from_user_role(self):
        """Offset so it can't collide with bare-UserRole payloads."""
        assert METRICS_ROLE == Qt.ItemDataRole.UserRole + 1

    def test_tag_returns_the_same_item(self):
        item = QTableWidgetItem("T1")
        assert tag_row_index(item, 3) is item
        assert item.data(METRICS_ROLE) == 3

    def test_resolves_each_row_in_insertion_order(self, qtbot):
        per_test = [{"test_id": "T0"}, {"test_id": "T1"}]
        table = _table_from(per_test, qtbot)
        assert metrics_at(table, 0, per_test) == {"test_id": "T0"}
        assert metrics_at(table, 1, per_test) == {"test_id": "T1"}

    def test_resolves_the_visible_row_after_sorting(self, qtbot):
        """The regression guard: sorted row N is not cache entry N."""
        per_test = [
            {"test_id": "T_charlie"}, {"test_id": "T_alpha"},
            {"test_id": "T_bravo"},
        ]
        table = _table_from(per_test, qtbot)
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        for row in range(table.rowCount()):
            resolved = metrics_at(table, row, per_test)
            assert resolved["test_id"] == table.item(row, 0).text()

    def test_negative_row_returns_none(self, qtbot):
        table = _table_from([{"test_id": "T0"}], qtbot)
        assert metrics_at(table, -1, [{"test_id": "T0"}]) is None

    def test_row_past_end_returns_none(self, qtbot):
        table = _table_from([{"test_id": "T0"}], qtbot)
        assert metrics_at(table, 5, [{"test_id": "T0"}]) is None

    def test_untagged_row_returns_none(self, qtbot):
        """No stamp → no cache pointer; refuse to guess by row number."""
        table = QTableWidget(0, 1)
        qtbot.addWidget(table)
        table.insertRow(0)
        table.setItem(0, 0, QTableWidgetItem("T0"))
        assert metrics_at(table, 0, [{"test_id": "T0"}]) is None

    def test_index_past_a_shrunken_cache_returns_none(self, qtbot):
        """Stale selection against a freshly repopulated, shorter cache."""
        table = _table_from(
            [{"test_id": "T0"}, {"test_id": "T1"}], qtbot,
        )
        assert metrics_at(table, 1, [{"test_id": "T0"}]) is None


# ============================================================================
# central_value / metric_cell_item — numeric header sorts
# ============================================================================

class TestCentralValue:

    def test_bare_field(self):
        assert central_value({"RMSE": 12.5}, "RMSE") == 12.5

    def test_median_preferred_when_present(self):
        row = {"RMSE": 99.0, "RMSE_median": 12.5}
        assert central_value(row, "RMSE") == 12.5

    def test_median_key_present_but_none_wins_over_bare(self):
        """An explicit ``None`` median means "ensemble row, no value"."""
        row = {"RMSE": 99.0, "RMSE_median": None}
        assert central_value(row, "RMSE") is None

    def test_missing_field(self):
        assert central_value({}, "RMSE") is None

    def test_non_numeric_field(self):
        assert central_value({"RMSE": "n/a"}, "RMSE") is None

    def test_coerces_numeric_string(self):
        assert central_value({"RMSE": "12.5"}, "RMSE") == 12.5


class TestMetricCellItem:

    def test_text_matches_format_metric_cell(self):
        row = {"RMSE": 12.5}
        item = metric_cell_item(row, "RMSE", "{:.2f}", False)
        assert item.text() == format_metric_cell(row, "RMSE", "{:.2f}", False)

    def test_sorts_numerically_not_lexically(self, qtbot):
        """9.50 must sort before 12.30 — the string sort got this wrong."""
        table = QTableWidget(0, 1)
        qtbot.addWidget(table)
        for value in (12.3, 9.5, 100.0, 3.25):
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(
                row, 0, metric_cell_item({"RMSE": value}, "RMSE", "{:.2f}", False),
            )
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        assert [table.item(r, 0).text() for r in range(table.rowCount())] == [
            "3.25", "9.50", "12.30", "100.00",
        ]

    def test_ensemble_cell_sorts_on_the_median(self, qtbot):
        """Decorated ``median ± iqr`` text sorts on the median value."""
        table = QTableWidget(0, 1)
        qtbot.addWidget(table)
        rows = [
            {"RMSE_median": 12.3, "RMSE_iqr": 0.5},
            {"RMSE_median": 9.5, "RMSE_iqr": 4.0},
        ]
        for metrics in rows:
            r = table.rowCount()
            table.insertRow(r)
            table.setItem(
                r, 0, metric_cell_item(metrics, "RMSE", "{:.2f}", True),
            )
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        assert table.item(0, 0).text() == "9.50 ± 4.00"
        assert table.item(1, 0).text() == "12.30 ± 0.50"

    def test_missing_value_sinks_to_the_bottom(self, qtbot):
        """Em-dash cells carry a None key and sort last ascending."""
        table = QTableWidget(0, 1)
        qtbot.addWidget(table)
        for metrics in ({}, {"RMSE": 12.3}, {"RMSE": 3.0}):
            r = table.rowCount()
            table.insertRow(r)
            table.setItem(
                r, 0, metric_cell_item(metrics, "RMSE", "{:.2f}", False),
            )
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        assert [table.item(r, 0).text() for r in range(3)] == [
            "3.00", "12.30", "—",
        ]
