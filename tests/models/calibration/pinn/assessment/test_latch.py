"""Tests for dynamat.models.calibration.pinn.assessment.latch.

Torch-free reader over a run's ``logs/epoch_metrics.csv``.  The module
answers two questions: what the losses and lambda weights looked like
at each curriculum-phase boundary, and where each checkpoint stage
latched relative to the Phase-3 start (``docs/SS316_PINN_CAMPAIGN.md``
§4.6 — ``best_data`` bottoms mid-Phase-2 under the gated window, so
the snapshot the export path prefers is weakly anchored).

CSVs here are synthetic and written per-test so the phase layout is
explicit; no run folder is read.

Validates that:
- ``read_epoch_metrics`` returns one dict per row, drops non-numeric
  cells rather than raising, and returns ``[]`` for a missing file.
- ``phase_start_epochs`` infers boundaries from the ``phase`` column
  (what the run did), not from a config.
- ``loss_trajectory`` emits one row per phase start plus ``Final``,
  converts ``L_phys_off_raw`` to an RMS, and leaves
  ``L_temp_flat_raw`` / ``lambda_temp_flat`` ``None`` on pre-016 runs
  that never logged those columns.
- ``latch_report`` reads the lambda values at each stage's stored
  epoch, expresses ``lambda_phys`` as a fraction of the run's maximum,
  and flags ``mid_curriculum`` strictly below the Phase-3 start.
- ``latch_report`` degrades to an all-``None`` entry when a stage has
  no checkpoint or the epoch is absent from the log.
- ``format_latch_line`` names the epoch, phase, ramp fraction, and the
  mid-curriculum warning.
"""

from __future__ import annotations

import math

import pytest

from dynamat.models.calibration.pinn.assessment import latch


_MODERN_HEADER = (
    "epoch,phase,lambda_phys,lambda_phys_off,lambda_temp_flat,"
    "L_data_raw,L_phys_off_raw,L_temp_flat_raw,RMSE_JC,converged"
)
_LEGACY_HEADER = (
    "epoch,phase,lambda_phys,lambda_phys_off,"
    "L_data_raw,L_phys_off_raw,RMSE_JC,converged"
)


def _write_modern(tmp_path):
    """Three-phase run: P1 at 0, P2 at 100, P3 at 300, final at 400."""
    rows = [
        "0,1,0.0,0.0,3.0,1000.0,0.0,0.5,10.0,False",
        "100,2,0.02,0.05,3.0,400.0,10000.0,0.02,9.0,False",
        "200,2,0.15,0.20,3.0,250.0,4900.0,0.01,8.5,False",
        "300,3,0.30,0.25,3.0,300.0,900.0,0.005,8.0,False",
        "400,3,0.30,0.25,3.0,320.0,400.0,0.004,8.1,True",
    ]
    path = tmp_path / "epoch_metrics.csv"
    path.write_text("\n".join([_MODERN_HEADER, *rows]) + "\n")
    return path


def _write_legacy(tmp_path):
    """Pre-016 run: no ``lambda_temp_flat`` / ``L_temp_flat_raw``."""
    rows = [
        "0,1,0.0,0.0,1000.0,0.0,10.0,False",
        "100,2,0.15,0.20,300.0,2500.0,8.0,False",
        "200,3,0.30,0.25,320.0,900.0,8.1,True",
    ]
    path = tmp_path / "epoch_metrics.csv"
    path.write_text("\n".join([_LEGACY_HEADER, *rows]) + "\n")
    return path


# ============================================================================
# read_epoch_metrics
# ============================================================================

class TestReadEpochMetrics:

    def test_returns_one_dict_per_row(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        assert len(rows) == 5
        assert rows[0]["epoch"] == 0.0
        assert rows[-1]["L_data_raw"] == 320.0

    def test_non_numeric_cells_are_dropped(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        assert "converged" not in rows[0]

    def test_missing_file_returns_empty_list(self, tmp_path):
        assert latch.read_epoch_metrics(tmp_path / "nope.csv") == []


# ============================================================================
# phase_start_epochs
# ============================================================================

class TestPhaseStartEpochs:

    def test_boundaries_come_from_the_phase_column(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        assert latch.phase_start_epochs(rows) == {1: 0, 2: 100, 3: 300}

    def test_empty_rows_yield_empty_mapping(self):
        assert latch.phase_start_epochs([]) == {}


# ============================================================================
# loss_trajectory
# ============================================================================

class TestLossTrajectory:

    def test_one_row_per_phase_start_plus_final(self, tmp_path):
        rows = latch.loss_trajectory(latch.read_epoch_metrics(_write_modern(tmp_path)))
        assert [r["epoch"] for r in rows] == [0, 100, 300, 400]
        assert [r["label"] for r in rows] == [
            "Phase 1 start", "Phase 2 start", "Phase 3 start", "Final",
        ]

    def test_phys_off_is_reported_as_an_rms(self, tmp_path):
        rows = latch.loss_trajectory(latch.read_epoch_metrics(_write_modern(tmp_path)))
        by_epoch = {r["epoch"]: r for r in rows}
        assert by_epoch[100]["phys_off_rms_mpa"] == pytest.approx(math.sqrt(10000.0))
        assert by_epoch[400]["phys_off_rms_mpa"] == pytest.approx(20.0)

    def test_pre_016_columns_come_back_none(self, tmp_path):
        rows = latch.loss_trajectory(latch.read_epoch_metrics(_write_legacy(tmp_path)))
        assert all(r["L_temp_flat_raw"] is None for r in rows)
        assert all(r["lambda_temp_flat"] is None for r in rows)
        assert all(r["lambda_phys"] is not None for r in rows)

    def test_final_row_is_not_duplicated_when_it_starts_a_phase(self, tmp_path):
        path = tmp_path / "epoch_metrics.csv"
        path.write_text(
            _MODERN_HEADER + "\n"
            "0,1,0.0,0.0,3.0,1000.0,0.0,0.5,10.0,False\n"
            "100,2,0.3,0.25,3.0,300.0,900.0,0.01,8.0,True\n"
        )
        rows = latch.loss_trajectory(latch.read_epoch_metrics(path))
        assert [r["epoch"] for r in rows] == [0, 100]
        assert rows[-1]["label"] == "Phase 2 start"

    def test_empty_rows_yield_empty_trajectory(self):
        assert latch.loss_trajectory([]) == []


# ============================================================================
# latch_report
# ============================================================================

class TestLatchReport:

    def test_mid_curriculum_latch_is_flagged_with_its_ramp_fraction(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(
            rows, {"best_data": 100, "best_phys": 300, "final": 400},
        )
        best = report["best_data"]
        assert best["epoch"] == 100
        assert best["phase"] == 2
        assert best["lambda_phys"] == pytest.approx(0.02)
        assert best["lambda_phys_target"] == pytest.approx(0.30)
        assert best["lambda_phys_fraction"] == pytest.approx(0.02 / 0.30)
        assert best["mid_curriculum"] is True

    def test_phase3_and_later_latches_are_not_mid_curriculum(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(
            rows, {"best_data": 100, "best_phys": 300, "final": 400},
        )
        assert report["best_phys"]["mid_curriculum"] is False
        assert report["final"]["mid_curriculum"] is False
        assert report["final"]["lambda_phys_fraction"] == pytest.approx(1.0)

    def test_absent_stage_degrades_to_a_null_entry(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(rows, {"best_data": None, "final": 400})
        assert report["best_data"]["epoch"] is None
        assert report["best_data"]["lambda_phys"] is None
        assert report["best_data"]["mid_curriculum"] is False
        # best_phys was not supplied at all — still reported, still null.
        assert report["best_phys"]["epoch"] is None

    def test_epoch_missing_from_the_log_keeps_the_epoch_but_nulls_lambdas(
        self, tmp_path,
    ):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(rows, {"best_data": 137})
        assert report["best_data"]["epoch"] == 137
        assert report["best_data"]["phase"] is None
        assert report["best_data"]["lambda_phys"] is None
        assert report["best_data"]["mid_curriculum"] is True

    def test_pre_016_run_reports_none_for_the_flat_temperature_weight(
        self, tmp_path,
    ):
        rows = latch.read_epoch_metrics(_write_legacy(tmp_path))
        report = latch.latch_report(rows, {"best_data": 100})
        assert report["best_data"]["lambda_temp_flat"] is None
        assert report["best_data"]["lambda_phys"] == pytest.approx(0.15)


# ============================================================================
# format_latch_line
# ============================================================================

class TestFormatLatchLine:

    def test_names_epoch_phase_fraction_and_warning(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(rows, {"best_data": 100})
        line = latch.format_latch_line(report["best_data"])
        assert "best_data latched at epoch 100" in line
        assert "phase 2" in line
        assert "% of target" in line
        assert "mid-curriculum" in line

    def test_no_checkpoint_reads_cleanly(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(rows, {"best_phys": None})
        assert latch.format_latch_line(report["best_phys"]) == (
            "best_phys: no checkpoint on disk."
        )

    def test_phase3_latch_omits_the_warning(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(rows, {"final": 400})
        assert "mid-curriculum" not in latch.format_latch_line(report["final"])
