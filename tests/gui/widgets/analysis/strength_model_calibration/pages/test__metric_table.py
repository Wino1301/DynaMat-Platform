"""Unit tests for the shared per-test metric table schema.

Pure-data tests — no Qt, no torch.  Pin the column ordering +
format precision, and exercise both rendering modes of
``format_metric_cell`` (ensemble median±IQR, single-seed bare,
missing → em-dash).
"""

from __future__ import annotations

from dynamat.gui.widgets.analysis.strength_model_calibration.pages._metric_table import (
    TABLE_METRICS,
    format_metric_cell,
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
