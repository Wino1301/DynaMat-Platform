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
  carries the five raw loss terms untransformed (the page plots those
  same columns, so any rescaling here would read as an unrelated
  quantity), resolves the model-keyed direct-loss column for both JC
  and ZA runs, and carries the caller's parameter columns — ``None``
  for any the run never logged.
- ``loss_trajectory(stride=N)`` reads the whole log at the trainer's
  console cadence instead of summarising it, always keeping the phase
  starts and the final epoch and labelling only those.
- ``latch_report`` reads the lambda values at each stage's stored
  epoch, expresses ``lambda_phys`` as a fraction of the run's maximum,
  and flags ``mid_curriculum`` strictly below the Phase-3 start.
- ``latch_report`` degrades to an all-``None`` entry when a stage has
  no checkpoint or the epoch is absent from the log.
- ``format_latch_line`` names the epoch, phase, ramp fraction, and the
  mid-curriculum warning.
"""

from __future__ import annotations

import pytest

from dynamat.models.calibration.pinn.assessment import latch


#: Johnson-Cook parameter columns, as the wizard passes them.
_JC_PARAMS = ("A", "B", "n", "C", "m")

#: ``TrainingLogger.epoch_columns`` order: prefix, parameters, one
#: ``delta`` per parameter, then ``converged``.  The delta block is
#: what :func:`latch.param_columns` counts back from, so the fixtures
#: carry it verbatim.
def _header(prefix: str, params: tuple[str, ...]) -> str:
    deltas = ",".join(f"delta_{i}" for i in range(len(params)))
    return f"{prefix},{','.join(params)},{deltas},converged"


def _row(prefix: str, params: tuple[float, ...], converged: str) -> str:
    values = ",".join(f"{v}" for v in params)
    deltas = ",".join("0.01" for _ in params)
    return f"{prefix},{values},{deltas},{converged}"


# Campaign-era header (runs 016-066): includes the since-removed
# flat-T* prior columns, which live on in on-disk CSVs — the reader
# must tolerate them without mirroring them into the report.
_MODERN_PREFIX = (
    "epoch,phase,lambda_phys,lambda_phys_off,lambda_temp_flat,"
    "L_data_raw,L_phys_raw,L_jc_direct_raw,L_phys_off_raw,L_bound_raw,"
    "L_temp_flat_raw,RMSE_JC"
)
_MODERN_HEADER = _header(_MODERN_PREFIX, _JC_PARAMS)
_LEGACY_HEADER = (
    "epoch,phase,lambda_phys,lambda_phys_off,"
    "L_data_raw,L_phys_off_raw,RMSE_JC,converged"
)
#: Zerilli-Armstrong run: direct loss and parameters are keyed to ZA.
_ZA_PARAMS = ("C1", "C2", "C3", "C4", "C5")
_ZA_HEADER = _header(
    "epoch,phase,L_data_raw,L_phys_raw,L_za_direct_raw,L_phys_off_raw,"
    "L_bound_raw",
    _ZA_PARAMS,
)


def _write_modern(tmp_path):
    """Three-phase run: P1 at 0, P2 at 100, P3 at 300, final at 400."""
    rows = [
        _row("0,1,0.0,0.0,3.0,1000.0,50.0,80.0,0.0,0.0,0.5,10.0",
             (300.0, 1000.0, 0.5, 0.02, 1.0), "False"),
        _row("100,2,0.02,0.05,3.0,400.0,40.0,70.0,10000.0,1.5,0.02,9.0",
             (310.0, 1010.0, 0.51, 0.021, 1.01), "False"),
        _row("200,2,0.15,0.20,3.0,250.0,30.0,60.0,4900.0,1.0,0.01,8.5",
             (320.0, 1020.0, 0.52, 0.022, 1.02), "False"),
        _row("300,3,0.30,0.25,3.0,300.0,20.0,50.0,900.0,0.5,0.005,8.0",
             (330.0, 1030.0, 0.53, 0.023, 1.03), "False"),
        _row("400,3,0.30,0.25,3.0,320.0,10.0,40.0,400.0,0.25,0.004,8.1",
             (340.0, 1040.0, 0.54, 0.024, 1.04), "True"),
    ]
    path = tmp_path / "epoch_metrics.csv"
    path.write_text("\n".join([_MODERN_HEADER, *rows]) + "\n")
    return path


def _write_za(tmp_path):
    """Two-phase Zerilli-Armstrong run."""
    rows = [
        _row("0,1,900.0,45.0,75.0,0.0,0.0",
             (120.0, 900.0, 0.004, 0.0002, 0.3), "False"),
        _row("50,2,300.0,25.0,55.0,600.0,0.8",
             (125.0, 910.0, 0.0041, 0.00021, 0.31), "True"),
    ]
    path = tmp_path / "epoch_metrics.csv"
    path.write_text("\n".join([_ZA_HEADER, *rows]) + "\n")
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
# param_columns
# ============================================================================

class TestParamColumns:

    def test_jc_names_are_read_off_the_column_order(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        assert latch.param_columns(rows) == _JC_PARAMS

    def test_za_run_reports_za_names(self, tmp_path):
        """The reload case: no dataset attached, log names the model."""
        rows = latch.read_epoch_metrics(_write_za(tmp_path))
        assert latch.param_columns(rows) == ("C1", "C2", "C3", "C4", "C5")

    def test_log_without_delta_columns_yields_empty(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_legacy(tmp_path))
        assert latch.param_columns(rows) == ()

    def test_empty_rows_yield_empty(self):
        assert latch.param_columns([]) == ()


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

    def test_every_figure_loss_column_is_carried_untransformed(self, tmp_path):
        """The table is a slice through the plotted curves, not a rescale."""
        rows = latch.loss_trajectory(latch.read_epoch_metrics(_write_modern(tmp_path)))
        by_epoch = {r["epoch"]: r for r in rows}
        losses = by_epoch[100]["losses"]
        assert set(losses) == set(latch.TRAJECTORY_LOSS_COLUMNS)
        assert losses["L_data_raw"] == pytest.approx(400.0)
        assert losses["L_phys_raw"] == pytest.approx(40.0)
        assert losses["L_phys_off_raw"] == pytest.approx(10000.0)
        assert losses["L_bound_raw"] == pytest.approx(1.5)

    def test_model_keyed_direct_loss_resolves_for_jc_and_za(self, tmp_path):
        jc = latch.loss_trajectory(latch.read_epoch_metrics(_write_modern(tmp_path)))
        assert jc[1]["losses"]["L_model_direct_raw"] == pytest.approx(70.0)

        za_dir = tmp_path / "za"
        za_dir.mkdir()
        za = latch.loss_trajectory(latch.read_epoch_metrics(_write_za(za_dir)))
        assert za[1]["losses"]["L_model_direct_raw"] == pytest.approx(55.0)

    def test_params_are_carried_under_the_names_the_caller_asks_for(self, tmp_path):
        rows = latch.loss_trajectory(
            latch.read_epoch_metrics(_write_modern(tmp_path)), _JC_PARAMS,
        )
        by_epoch = {r["epoch"]: r for r in rows}
        assert by_epoch[0]["params"] == {
            "A": pytest.approx(300.0), "B": pytest.approx(1000.0),
            "n": pytest.approx(0.5), "C": pytest.approx(0.02),
            "m": pytest.approx(1.0),
        }
        assert by_epoch[400]["params"]["A"] == pytest.approx(340.0)

    def test_za_params_come_back_under_za_names(self, tmp_path):
        rows = latch.loss_trajectory(
            latch.read_epoch_metrics(_write_za(tmp_path)),
            ("C1", "C2", "C3", "C4", "C5"),
        )
        assert rows[-1]["params"]["C1"] == pytest.approx(125.0)
        assert rows[-1]["params"]["C5"] == pytest.approx(0.31)

    def test_param_column_the_run_never_logged_is_none(self, tmp_path):
        """A JC log asked for ZA parameters: keys present, values null."""
        rows = latch.loss_trajectory(
            latch.read_epoch_metrics(_write_modern(tmp_path)), ("C1", "C2"),
        )
        assert all(r["params"] == {"C1": None, "C2": None} for r in rows)

    def test_no_param_names_yields_empty_params(self, tmp_path):
        rows = latch.loss_trajectory(latch.read_epoch_metrics(_write_modern(tmp_path)))
        assert all(r["params"] == {} for r in rows)

    def test_loss_column_the_run_never_logged_is_none(self, tmp_path):
        rows = latch.loss_trajectory(latch.read_epoch_metrics(_write_legacy(tmp_path)))
        assert all(r["losses"]["L_bound_raw"] is None for r in rows)
        assert all(r["losses"]["L_data_raw"] is not None for r in rows)

    def test_final_row_is_not_duplicated_when_it_starts_a_phase(self, tmp_path):
        path = tmp_path / "epoch_metrics.csv"
        path.write_text("\n".join([
            _MODERN_HEADER,
            _row("0,1,0.0,0.0,3.0,1000.0,50.0,80.0,0.0,0.0,0.5,10.0",
                 (300.0, 1000.0, 0.5, 0.02, 1.0), "False"),
            _row("100,2,0.3,0.25,3.0,300.0,20.0,50.0,900.0,0.5,0.01,8.0",
                 (330.0, 1030.0, 0.53, 0.023, 1.03), "True"),
        ]) + "\n")
        rows = latch.loss_trajectory(latch.read_epoch_metrics(path))
        assert [r["epoch"] for r in rows] == [0, 100]
        assert rows[-1]["label"] == "Phase 2 start"

    def test_empty_rows_yield_empty_trajectory(self):
        assert latch.loss_trajectory([]) == []


# ============================================================================
# loss_trajectory(stride=...)
# ============================================================================

def _write_dense(tmp_path, n_epochs=500, phase2=200, phase3=400):
    """One row per epoch, as the trainer actually writes it."""
    lines = [_MODERN_HEADER]
    for epoch in range(n_epochs):
        phase = 1 if epoch < phase2 else (2 if epoch < phase3 else 3)
        lines.append(_row(
            f"{epoch},{phase},0.1,0.1,3.0,{1000.0 - epoch},50.0,80.0,"
            f"10.0,1.0,0.02,9.0",
            (300.0 + epoch, 1000.0, 0.5, 0.02, 1.0), "False",
        ))
    path = tmp_path / "epoch_metrics.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


class TestLossTrajectoryStride:

    def test_stride_samples_the_log_at_the_console_cadence(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_dense(tmp_path))
        out = latch.loss_trajectory(rows, stride=100)
        # 0/100/…/400 by cadence, plus the 499 final row.
        assert [r["epoch"] for r in out] == [0, 100, 200, 300, 400, 499]

    def test_phase_starts_and_final_survive_an_unaligned_stride(self, tmp_path):
        rows = latch.read_epoch_metrics(
            _write_dense(tmp_path, n_epochs=500, phase2=137, phase3=411),
        )
        epochs = [r["epoch"] for r in latch.loss_trajectory(rows, stride=100)]
        assert {0, 137, 411, 499} <= set(epochs)

    def test_only_boundaries_and_final_are_labelled(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_dense(tmp_path))
        out = latch.loss_trajectory(rows, stride=100)
        labelled = {r["epoch"]: r["label"] for r in out if r["label"]}
        assert labelled == {
            0: "Phase 1 start", 200: "Phase 2 start",
            400: "Phase 3 start", 499: "Final",
        }

    def test_stride_one_keeps_every_row(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_dense(tmp_path, n_epochs=50))
        assert len(latch.loss_trajectory(rows, stride=1)) == 50

    def test_stride_carries_losses_and_params_like_the_summary(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_dense(tmp_path))
        out = latch.loss_trajectory(rows, _JC_PARAMS, stride=100)
        assert out[1]["losses"]["L_data_raw"] == pytest.approx(900.0)
        assert out[1]["params"]["A"] == pytest.approx(400.0)

    def test_default_still_returns_the_boundary_summary(self, tmp_path):
        rows = latch.read_epoch_metrics(_write_dense(tmp_path))
        assert [r["epoch"] for r in latch.loss_trajectory(rows)] == [
            0, 200, 400, 499,
        ]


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

    def test_campaign_era_temp_flat_columns_are_tolerated_not_mirrored(
        self, tmp_path,
    ):
        """CSVs from runs 016-066 carry the removed prior's columns.

        The reader must load them without error, and the report must
        not carry the retired ``lambda_temp_flat`` key — the column
        stays on disk as history, the latch report describes the
        current lambda set only.
        """
        rows = latch.read_epoch_metrics(_write_modern(tmp_path))
        report = latch.latch_report(rows, {"best_data": 100})
        assert "lambda_temp_flat" not in report["best_data"]
        assert report["best_data"]["lambda_phys"] == pytest.approx(0.02)

    def test_pre_016_run_reads_without_the_flat_temperature_columns(
        self, tmp_path,
    ):
        rows = latch.read_epoch_metrics(_write_legacy(tmp_path))
        report = latch.latch_report(rows, {"best_data": 100})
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
