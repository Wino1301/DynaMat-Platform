"""Tests for dynamat.models.calibration.pinn.core.logger.

``TrainingLogger`` writes the per-epoch training CSV.  The five
model-branch columns are **model-keyed** on disk — the trainer emits
model-agnostic dict keys (``RMSE_MODEL``, ``lambda_model_direct``,
``L_model_direct_{raw,norm}``, ``EMA_model_direct``) and the logger
renames them per the active model's abbreviation when writing the
header + rows (``RMSE_JC`` / ``RMSE_ZA`` …).  Johnson-Cook reverts to
the original pre-rename names, so historical JC run CSVs stay
in-schema; Zerilli-Armstrong gets distinct sibling columns that don't
collide when epoch logs are compared.

Validates that:
- ``epoch_columns`` keys the five model-branch columns to the abbrev
  and leaves the shared columns (``RMSE_NN`` / ``RMSE_PHYS`` …) and
  per-parameter columns untouched.
- The default abbrev reproduces the original Johnson-Cook schema.
- ``log_epoch`` translates the trainer's agnostic metric keys to the
  model-keyed columns on write (so a ZA run's ``RMSE_MODEL`` value
  lands under ``RMSE_ZA``).
- ``_model_keyed`` maps every canonical name and falls back to JC on
  an empty abbrev.
"""

from __future__ import annotations

import csv

from dynamat.models.calibration.pinn.core.logger import (
    TrainingLogger,
    _MODEL_BRANCH_CANONICAL,
    _model_keyed,
)


_JC_PARAMS = ("A", "B", "n", "C", "m")
_ZA_FCC_PARAMS = ("C1", "C2", "C3", "C4", "C5", "m")


# ============================================================================
# _model_keyed
# ============================================================================

class TestModelKeyed:

    def test_rmse_upper_cased(self):
        assert _model_keyed("RMSE_MODEL", "za") == "RMSE_ZA"

    def test_lambda_lower_cased(self):
        assert _model_keyed("lambda_model_direct", "ZA") == "lambda_za_direct"

    def test_loss_raw_and_norm(self):
        assert _model_keyed("L_model_direct_raw", "ZA") == "L_za_direct_raw"
        assert _model_keyed("L_model_direct_norm", "ZA") == "L_za_direct_norm"

    def test_ema(self):
        assert _model_keyed("EMA_model_direct", "ZA") == "EMA_za_direct"

    def test_jc_reverts_to_original_names(self):
        assert _model_keyed("RMSE_MODEL", "JC") == "RMSE_JC"
        assert _model_keyed("lambda_model_direct", "JC") == "lambda_jc_direct"

    def test_empty_abbrev_falls_back_to_jc(self):
        assert _model_keyed("RMSE_MODEL", "") == "RMSE_JC"

    def test_covers_every_canonical_name(self):
        # No KeyError for any declared canonical column.
        for c in _MODEL_BRANCH_CANONICAL:
            assert _model_keyed(c, "ZA")


# ============================================================================
# epoch_columns
# ============================================================================

class TestEpochColumns:

    def test_za_columns_model_keyed(self):
        cols = TrainingLogger.epoch_columns(_ZA_FCC_PARAMS, "ZA")
        assert "RMSE_ZA" in cols
        assert "lambda_za_direct" in cols
        assert "RMSE_MODEL" not in cols  # agnostic name not on disk

    def test_shared_columns_untouched(self):
        cols = TrainingLogger.epoch_columns(_ZA_FCC_PARAMS, "ZA")
        for shared in ("RMSE_NN", "RMSE_PHYS", "RMSE_PHYS_OFF", "lambda_data"):
            assert shared in cols

    def test_param_and_delta_columns_appended(self):
        cols = TrainingLogger.epoch_columns(_ZA_FCC_PARAMS, "ZA")
        for p in _ZA_FCC_PARAMS:
            assert p in cols
        assert "delta_5" in cols  # 6 params -> delta_0..delta_5
        assert "converged" in cols

    def test_default_abbrev_is_johnson_cook(self):
        cols = TrainingLogger.epoch_columns(_JC_PARAMS)
        assert "RMSE_JC" in cols
        assert "RMSE_ZA" not in cols

    def test_class_constant_matches_jc_default(self):
        assert TrainingLogger.EPOCH_COLS == TrainingLogger.epoch_columns(_JC_PARAMS, "JC")


# ============================================================================
# log_epoch — agnostic keys translated to model-keyed columns
# ============================================================================

class TestLogEpochTranslation:

    def _write_one_row(self, tmp_path, param_names, abbrev, metrics):
        lg = TrainingLogger(tmp_path, param_names=param_names, model_abbrev=abbrev)
        lg.log_epoch(metrics)
        lg.close()
        with open(tmp_path / "logs" / "epoch_metrics.csv", newline="") as f:
            return next(csv.DictReader(f))

    def test_za_agnostic_value_lands_under_model_keyed_column(self, tmp_path):
        row = self._write_one_row(
            tmp_path, _ZA_FCC_PARAMS, "ZA",
            {"epoch": 0, "phase": 1, "RMSE_MODEL": 29.58,
             "lambda_model_direct": 1.0, "C1": 314.8},
        )
        assert row["RMSE_ZA"] == "29.58"
        assert row["lambda_za_direct"] == "1.0"
        assert "RMSE_MODEL" not in row

    def test_jc_run_writes_original_names(self, tmp_path):
        row = self._write_one_row(
            tmp_path, _JC_PARAMS, "JC",
            {"epoch": 0, "phase": 1, "RMSE_MODEL": 10.0},
        )
        assert row["RMSE_JC"] == "10.0"

    def test_shared_columns_pass_through(self, tmp_path):
        row = self._write_one_row(
            tmp_path, _ZA_FCC_PARAMS, "ZA",
            {"epoch": 3, "phase": 2, "RMSE_NN": 5.0, "RMSE_PHYS": 7.0},
        )
        assert row["RMSE_NN"] == "5.0"
        assert row["RMSE_PHYS"] == "7.0"
