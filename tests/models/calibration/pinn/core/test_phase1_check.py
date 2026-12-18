"""Tests for the Phase-1 temperature-branch check.

At the end of the data-only Phase 1 the trainer reads how far the
temperature branch rises over the T* box
(:meth:`SeparableNetwork.temperature_branch_ratio`).  Above
``PHASE1_THERMAL_RATIO_LIMIT`` it always logs a warning, and when it was
built with ``abort_on_phase1_swap`` it stops there.

Pins:
- the ratio reads the branch at the two ends of the normalized T* axis,
  is unaffected by anchoring, and is NaN when the bottom value is not
  positive;
- a flagged run stops at ``phase1_epochs`` only when abort is armed,
  and keeps its ``phase1_end`` checkpoint;
- a run below the limit, an undefined ratio, or a ratio that cannot be
  read never stops;
- the limit is the run's own (``cfg.phase1_thermal_ratio_limit``), and
  a run with none is read but not checked;
- ``run_single_calibration`` returns an aborted run without assessing
  it;
- the assessor re-reads the same ratio from the run's ``phase1_end``
  checkpoint, under the trainer's name or the exported one.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.assessment.model_assessor import (  # noqa: E402
    ModelAssessor,
)
from dynamat.models.calibration.pinn.core import training as training_mod  # noqa: E402
from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.network import SeparableNetwork  # noqa: E402
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)

_PHASE1 = 5
_MAX = 12


def _make_test(rate: float, seed: int) -> CalibTestData:
    rng = np.random.default_rng(seed)
    n = 60
    strain = np.linspace(0.0, 0.3, n)
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}", specimen_id=f"S{seed}",
        time=np.linspace(0.0, 1e-4, n),
        stress=300.0 + 400.0 * strain ** 0.3 + rng.normal(0.0, 1.0, n),
        strain=strain,
        strain_rate=np.full(n, rate),
        T_star=0.25 * strain,
        w_point=np.ones(n),
        loading_start=0, loading_end=n - 1,
        assessment_start=0, assessment_end=n - 1,
        w_test=1.0,
    )


def _make_dataset() -> CalibrationDataset:
    bounds = ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    })
    return CalibrationDataset(
        material_uri="dyn:TestMaterial", material_name="TestMaterial",
        tests=[_make_test(500.0, 0), _make_test(3000.0, 1)],
        manifest=[],
        density=2700.0, specific_heat=896.0,
        melting_point=933.0, T_room=293.0,
        jc_bounds=bounds, edot_ref=2000.0,
    )


def _make_config() -> TrainingConfig:
    return TrainingConfig(
        branch_dims=(4, 4), coupling_dims=None,
        activation="tanh", output_activation="softplus",
        phase1_epochs=_PHASE1, phase2_start=_PHASE1, phase3_start=9,
        max_epochs=_MAX,
        lr_initial=1e-3, lr_final=1e-5, ema_alpha=0.05,
        lambda_phys=0.3, lambda_constitutive_direct=1.0,
        lambda_phys_off=0.1, lambda_bound=1.0,
        constitutive_optimizer="sgd", constitutive_lr=1e-2,
        constitutive_lr_final=1e-4, constitutive_momentum=0.0,
        constitutive_grad_clip=10.0,
        on_trajectory_n_points=60, collocation_early_strain=0.05,
        collocation_early_frac=0.5, on_trajectory_resample_interval=0,
        off_trajectory_n_points=50, off_trajectory_resample_interval=0,
        log_interval=200, convergence_check_interval=200, seed=123,
    )


def _trainer(tmp_path, abort: bool) -> PINNTrainer:
    return PINNTrainer(
        _make_dataset(), _make_config(), output_dir=tmp_path,
        abort_on_phase1_swap=abort,
    )


@pytest.fixture
def reading(monkeypatch):
    """Pin the ratio the trainer reads; set ``reading.value`` per test."""
    class _Reading:
        value: float | Exception = 1.5

    r = _Reading()

    def _ratio(self):
        if isinstance(r.value, Exception):
            raise r.value
        return r.value

    monkeypatch.setattr(SeparableNetwork, "temperature_branch_ratio", _ratio)
    return r


# ----------------------------------------------------------------------
# SeparableNetwork.temperature_branch_ratio
# ----------------------------------------------------------------------

def _net_with_branch(weight: float, bias: float, anchor: bool = False):
    """Network whose T* branch is exactly ``weight * x + bias``."""
    net = SeparableNetwork(
        anchor_branches=anchor, anchor_edot_ref=1000.0 if anchor else None,
    )
    net.set_normalization((0.0, 0.3), (100.0, 4000.0), (0.0, 0.15))
    lin = torch.nn.Linear(1, 1)
    with torch.no_grad():
        lin.weight.fill_(weight)
        lin.bias.fill_(bias)
    net.branch_Tstar = lin
    return net


class TestRatio:

    def test_reads_the_two_ends_of_the_box(self):
        assert _net_with_branch(2.0, 1.0).temperature_branch_ratio() == (
            pytest.approx(3.0)
        )

    def test_softening_reads_below_one(self):
        ratio = _net_with_branch(-0.15, 1.0).temperature_branch_ratio()
        assert ratio == pytest.approx(0.85)

    def test_anchoring_does_not_move_it(self):
        assert _net_with_branch(
            2.0, 1.0, anchor=True,
        ).temperature_branch_ratio() == pytest.approx(3.0)

    def test_non_positive_bottom_is_nan(self):
        assert math.isnan(_net_with_branch(1.0, -0.5).temperature_branch_ratio())

    def test_default_branch_gives_a_finite_positive_ratio(self):
        """The real branch ends in softplus, so the bottom is positive."""
        net = SeparableNetwork()
        net.set_normalization((0.0, 0.3), (100.0, 4000.0), (0.0, 0.15))
        ratio = net.temperature_branch_ratio()
        assert math.isfinite(ratio) and ratio > 0.0

    def test_unset_normalization_raises(self):
        with pytest.raises(RuntimeError, match="set_normalization"):
            SeparableNetwork().temperature_branch_ratio()


# ----------------------------------------------------------------------
# The trainer's check
# ----------------------------------------------------------------------

class TestTrainerCheck:

    def test_flagged_run_stops_at_phase1_end_when_armed(
        self, tmp_path, reading, caplog,
    ):
        reading.value = 5.0
        with caplog.at_level(logging.WARNING, logger=training_mod.__name__):
            result = _trainer(tmp_path, abort=True).train()
        assert result.phase1_aborted
        assert result.final_epoch == _PHASE1
        assert result.phase1_thermal_ratio == 5.0
        assert (tmp_path / "checkpoint_phase1_end.pt").exists()
        assert any("Stopping here" in r.getMessage() for r in caplog.records)

    def test_flagged_run_trains_on_with_a_warning_when_not_armed(
        self, tmp_path, reading, caplog,
    ):
        reading.value = 5.0
        with caplog.at_level(logging.WARNING, logger=training_mod.__name__):
            result = _trainer(tmp_path, abort=False).train()
        assert not result.phase1_aborted
        assert result.final_epoch == _MAX - 1
        assert result.phase1_thermal_ratio == 5.0
        warnings = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and "Phase-1 check" in r.getMessage()
        ]
        assert len(warnings) == 1
        assert "Training continues" in warnings[0].getMessage()

    def test_ratio_at_the_limit_does_not_stop(self, tmp_path, reading, caplog):
        reading.value = training_mod.PHASE1_THERMAL_RATIO_LIMIT
        with caplog.at_level(logging.WARNING, logger=training_mod.__name__):
            result = _trainer(tmp_path, abort=True).train()
        assert not result.phase1_aborted
        assert result.final_epoch == _MAX - 1
        assert not any("Phase-1 check" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("value", [float("nan"), RuntimeError("boom")])
    def test_unreadable_ratio_never_stops(self, tmp_path, reading, value):
        reading.value = value
        result = _trainer(tmp_path, abort=True).train()
        assert not result.phase1_aborted
        assert result.final_epoch == _MAX - 1
        assert math.isnan(result.phase1_thermal_ratio)

    def test_the_runs_own_limit_decides(self, tmp_path, reading):
        reading.value = 5.0
        cfg = replace(_make_config(), phase1_thermal_ratio_limit=10.0)
        result = PINNTrainer(
            _make_dataset(), cfg, output_dir=tmp_path,
            abort_on_phase1_swap=True,
        ).train()
        assert not result.phase1_aborted
        assert result.final_epoch == _MAX - 1

    def test_no_limit_is_read_but_not_checked(self, tmp_path, reading, caplog):
        reading.value = 50.0
        cfg = replace(_make_config(), phase1_thermal_ratio_limit=None)
        with caplog.at_level(logging.INFO, logger=training_mod.__name__):
            result = PINNTrainer(
                _make_dataset(), cfg, output_dir=tmp_path,
                abort_on_phase1_swap=True,
            ).train()
        assert not result.phase1_aborted
        assert result.final_epoch == _MAX - 1
        assert result.phase1_thermal_ratio == 50.0
        msgs = [r for r in caplog.records if "Phase-1 check" in r.getMessage()]
        assert [r.levelno for r in msgs] == [logging.INFO]
        assert "not checked" in msgs[0].getMessage()

    def test_live_reading_matches_the_checkpoint(self, tmp_path):
        """No stub: the trainer's value is the phase1_end network's."""
        trainer = _trainer(tmp_path, abort=False)
        result = trainer.train()
        payload = torch.load(
            tmp_path / "checkpoint_phase1_end.pt", weights_only=False,
        )
        trainer.network.load_state_dict(payload["network_state"])
        assert result.phase1_thermal_ratio == pytest.approx(
            trainer.network.temperature_branch_ratio(), rel=1e-6,
        )


class TestRunSingleCalibration:

    def test_aborted_run_is_returned_unassessed(self, tmp_path, reading):
        from dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker import (
            run_single_calibration,
        )

        reading.value = 5.0
        out = run_single_calibration(
            _make_dataset(), _make_config(), tmp_path, "cpu",
            threading.Event(), abort_on_phase1_swap=True,
        )
        assert out["phase1_aborted"] is True
        assert out["phase1_thermal_ratio"] == 5.0
        assert out["stopped_early"] is False
        assert out["assessment"] is None


# ----------------------------------------------------------------------
# The assessor's re-read
# ----------------------------------------------------------------------

class TestAssessorReRead:

    @pytest.fixture
    def trained(self, tmp_path):
        trainer = _trainer(tmp_path, abort=False)
        return trainer, trainer.train()

    def test_reads_the_phase1_checkpoint_not_the_deliverable(
        self, tmp_path, trained,
    ):
        trainer, result = trained
        assessor = ModelAssessor(
            trainer.network, trainer.parameter_layer, trainer.dataset,
            tmp_path, "cpu",
        )
        assert assessor._phase1_thermal_ratio() == pytest.approx(
            result.phase1_thermal_ratio, rel=1e-6,
        )

    def test_finds_the_exported_file_name(self, tmp_path, trained):
        trainer, result = trained
        (tmp_path / "checkpoint_phase1_end.pt").rename(
            tmp_path / "JCPINN_X_001_checkpoint_phase1_end.pt",
        )
        assessor = ModelAssessor(
            trainer.network, trainer.parameter_layer, trainer.dataset,
            tmp_path, "cpu",
        )
        assert assessor._phase1_thermal_ratio() == pytest.approx(
            result.phase1_thermal_ratio, rel=1e-6,
        )

    def test_no_checkpoint_reads_none(self, tmp_path, trained):
        trainer, _ = trained
        (tmp_path / "checkpoint_phase1_end.pt").unlink()
        assessor = ModelAssessor(
            trainer.network, trainer.parameter_layer, trainer.dataset,
            tmp_path, "cpu",
        )
        assert assessor._phase1_thermal_ratio() is None

    def test_lands_in_the_summary(self, tmp_path, trained):
        trainer, result = trained
        summary = ModelAssessor(
            trainer.network, trainer.parameter_layer, trainer.dataset,
            tmp_path, "cpu",
        ).assess()["summary"]
        assert summary["surface_phase1_thermal_ratio"] == pytest.approx(
            result.phase1_thermal_ratio, rel=1e-6,
        )
