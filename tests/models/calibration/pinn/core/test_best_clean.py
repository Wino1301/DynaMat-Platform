"""Tests for the phase-3 clean-surface latch (``best_clean`` checkpoint).

The latch captures the phase-3 sweet spot the SS316 campaign located
between ``phase3_start`` and the LR floor (run 051): the epoch window
where the NN has acquired rate monotonicity but not yet collapsed onto
the constitutive surface.  ``PINNTrainer._probe_clean`` evaluates a
fixed 48-point (eps, edot, T*) mesh and requires monotonicity plus a
live rate response; the train loop latches the lowest data loss among
clean phase-3 metrics epochs into ``checkpoint_best_clean.pt``.

Validates that:
- The probe mesh spans the loading-window data envelope, with its rate
  sweep on the run's sustained-rate box rather than the ramp-up tail.
- The probe accepts an ordered surface with real spread, and rejects
  both an inverted surface and a rate-flat degenerate one (the run
  025/035 trap).
- The latch fires only in phase 3, writes a loadable checkpoint whose
  stored epoch is >= ``phase3_start``, and records ``best_clean_loss``
  in the payload and the :class:`TrainingResult`.
- ``from_checkpoint`` restores the latch marker; pre-feature
  checkpoints (no ``best_clean_loss`` key) resume with a fresh latch.
- The assessment battery's stage table includes the new checkpoint.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core import training as training_mod  # noqa: E402
from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.calibration.pinn.forward.checkpoint import (  # noqa: E402
    load_constitutive_model,
)
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)


def _make_test(rate: float, seed: int) -> CalibTestData:
    rng = np.random.default_rng(seed)
    n = 60
    time = np.linspace(0.0, 1e-4, n)
    strain = np.linspace(0.0, 0.3, n)
    stress = 300.0 + 400.0 * strain ** 0.3 + rng.normal(0.0, 1.0, n)
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}", specimen_id=f"S{seed}",
        time=time, stress=stress, strain=strain,
        strain_rate=np.full(n, rate),
        T_star=0.25 * strain,
        w_point=np.ones(n),
        loading_start=0, loading_end=n - 1,
        assessment_start=0, assessment_end=n - 1,
        w_test=1.0,
    )


def _make_dataset(edot_ref: float = 2000.0) -> CalibrationDataset:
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
        jc_bounds=bounds, edot_ref=edot_ref,
    )


def _make_config(**overrides) -> TrainingConfig:
    base = dict(
        branch_dims=(4, 4), coupling_dims=None,
        activation="tanh", output_activation="softplus",
        phase1_epochs=5, phase2_start=5, phase3_start=20,
        max_epochs=40,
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
        # Probe every epoch so a 40-epoch run has phase-3 probe epochs.
        metrics_interval=1,
    )
    base.update(overrides)
    return TrainingConfig(**base)


def _make_trainer(tmp_path, **cfg_overrides) -> PINNTrainer:
    return PINNTrainer(
        _make_dataset(), _make_config(**cfg_overrides), output_dir=tmp_path,
    )


class _StubNetwork:
    """Callable standing in for the network in probe unit tests.

    Returns a stress surface built from the probe's own (eps, edot)
    inputs: ``sigma = base(eps) * rate_factor(edot)`` with a
    configurable rate slope, so monotonicity and spread are exact.
    """

    def __init__(self, rate_slope: float):
        self.rate_slope = rate_slope

    def __call__(self, eps, edot, tstar):
        base = 300.0 + 400.0 * eps
        factor = 1.0 + self.rate_slope * torch.log(edot / edot.min())
        return base * factor


class TestProbeMesh:

    def test_mesh_spans_data_envelope(self, tmp_path):
        trainer = _make_trainer(tmp_path)
        n_pts = (training_mod._CLEAN_PROBE_STRAINS
                 * training_mod._CLEAN_PROBE_RATES)
        assert trainer._probe_eps.shape == (n_pts,)
        assert trainer._probe_edot.shape == (n_pts,)
        assert trainer._probe_tstar.shape == (n_pts,)
        eps = trainer._probe_eps.cpu().numpy()
        edot = trainer._probe_edot.cpu().numpy()
        assert eps.min() == pytest.approx(
            training_mod._CLEAN_PROBE_STRAIN_FLOOR)
        assert eps.max() == pytest.approx(0.3, rel=1e-5)
        assert edot.min() == pytest.approx(500.0, rel=1e-5)
        assert edot.max() == pytest.approx(3000.0, rel=1e-5)
        # T* is slaved to strain in the fixture (T* = 0.25 eps), so the
        # interpolated trajectory must reproduce it at every mesh point.
        np.testing.assert_allclose(
            trainer._probe_tstar.cpu().numpy(), 0.25 * eps, atol=1e-4,
        )

    def test_rate_sweep_uses_sustained_floor_not_ramp(self, tmp_path):
        """The probe sweeps the run's rate box, not the ramp-up tail.

        Each test ramps from 50/s up to its sustained rate inside the
        loading window.  The pooled in-window minimum is then 50/s, but
        no test sustains it and no loss term supervises it; the probe
        must start at the sustained floor (the slowest test's median
        rate), the same edge ``_input_box`` gives the network.
        """
        tests = []
        for i, rate in enumerate([500.0, 1000.0, 3000.0]):
            t = _make_test(rate, seed=i)
            ramp = np.full(len(t.strain_rate), rate)
            ramp[:5] = np.linspace(50.0, rate, 5)
            t.strain_rate = ramp
            tests.append(t)
        trainer = PINNTrainer(
            replace(_make_dataset(), tests=tests), _make_config(),
            output_dir=tmp_path,
        )
        edot = trainer._probe_edot.cpu().numpy()
        (_, (lo, hi), _) = trainer._input_box()
        assert lo == pytest.approx(500.0, rel=1e-5)
        assert edot.min() == pytest.approx(lo, rel=1e-5)
        assert edot.max() == pytest.approx(hi, rel=1e-5)
        assert edot.min() > 50.0 * 5

    def test_mesh_follows_the_runs_rules(self, tmp_path):
        """The probe reads its rules from the config the run records."""
        trainer = _make_trainer(
            tmp_path, clean_probe_strains=3, clean_probe_rates=4,
            clean_probe_strain_floor=0.05, clean_spread_strain=0.2,
        )
        assert trainer._probe_eps.shape == (12,)
        strains = np.unique(trainer._probe_eps.cpu().numpy())
        assert len(strains) == 3
        assert strains.min() == pytest.approx(0.05)
        assert len(np.unique(trainer._probe_edot.cpu().numpy())) == 4
        row = trainer._probe_spread_row
        assert abs(strains[row] - 0.2) == pytest.approx(
            np.min(np.abs(strains - 0.2)))

    def test_spread_row_is_nearest_reference_strain(self, tmp_path):
        trainer = _make_trainer(tmp_path)
        strains = np.unique(trainer._probe_eps.cpu().numpy())
        row = trainer._probe_spread_row
        ref = training_mod._CLEAN_SPREAD_STRAIN
        assert abs(strains[row] - ref) == pytest.approx(
            np.min(np.abs(strains - ref)))


class TestProbeClean:

    def test_ordered_surface_with_spread_passes(self, tmp_path):
        trainer = _make_trainer(tmp_path)
        trainer.network = _StubNetwork(rate_slope=0.05)  # ~9% over decade
        assert trainer._probe_clean() is True

    def test_rate_flat_degenerate_fails_spread_floor(self, tmp_path):
        # Monotone within tolerance but spread ~0 — the run 025/035
        # trivial solution must NOT count as clean.
        trainer = _make_trainer(tmp_path)
        trainer.network = _StubNetwork(rate_slope=0.0)
        assert trainer._probe_clean() is False

    def test_spread_floor_is_the_runs_own(self, tmp_path):
        # ~9% spread: clean against the 2% default, not against 50%.
        trainer = _make_trainer(tmp_path, clean_min_spread=0.5)
        trainer.network = _StubNetwork(rate_slope=0.05)
        assert trainer._probe_clean() is False

    def test_inverted_surface_fails(self, tmp_path):
        trainer = _make_trainer(tmp_path)
        trainer.network = _StubNetwork(rate_slope=-0.05)
        assert trainer._probe_clean() is False


class TestLatch:

    @pytest.fixture(scope="class")
    def trained(self, tmp_path_factory):
        """Train with the probe forced clean — the latch machinery under test."""
        tmp = tmp_path_factory.mktemp("best_clean")
        trainer = _make_trainer(tmp)
        trainer._probe_clean = lambda: True
        result = trainer.train()
        return trainer, result

    def test_checkpoint_written_and_loadable(self, trained):
        trainer, _result = trained
        path = trainer.output_dir / "checkpoint_best_clean.pt"
        assert path.exists()
        network, layer = load_constitutive_model(path)
        assert network is not None and layer is not None

    def test_latch_epoch_in_phase_3(self, trained):
        trainer, _result = trained
        payload = torch.load(
            trainer.output_dir / "checkpoint_best_clean.pt",
            map_location="cpu", weights_only=False,
        )
        assert payload["epoch"] >= trainer.cfg.phase3_start
        assert math.isfinite(payload["best_clean_loss"])

    def test_result_carries_best_clean_loss(self, trained):
        trainer, result = trained
        assert math.isfinite(result.best_clean_loss)
        assert result.best_clean_loss == trainer._best_clean_loss

    def test_never_clean_run_writes_no_checkpoint(self, tmp_path):
        trainer = _make_trainer(tmp_path)
        trainer._probe_clean = lambda: False
        result = trainer.train()
        assert not (trainer.output_dir / "checkpoint_best_clean.pt").exists()
        assert result.best_clean_loss == float("inf")


class TestResume:

    def test_marker_restored_from_checkpoint(self, tmp_path):
        trainer = _make_trainer(tmp_path)
        trainer._probe_clean = lambda: True
        trainer.train()
        resumed = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", _make_dataset(),
        )
        assert resumed._best_clean_loss == trainer._best_clean_loss
        assert math.isfinite(resumed._best_clean_loss)

    def test_pre_feature_checkpoint_resumes_fresh(self, tmp_path):
        trainer = _make_trainer(tmp_path)
        trainer.train()
        path = tmp_path / "checkpoint_final.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        del payload["best_clean_loss"]
        torch.save(payload, path)
        resumed = PINNTrainer.from_checkpoint(path, _make_dataset())
        assert resumed._best_clean_loss == float("inf")


class TestBatteryIntegration:

    def test_stage_table_includes_best_clean(self):
        from dynamat.models.calibration.pinn.assessment.run_battery import (
            CHECKPOINT_FILENAMES,
        )
        assert ("best_clean", "checkpoint_best_clean.pt") in CHECKPOINT_FILENAMES

    def test_latch_stages_include_best_clean(self):
        from dynamat.models.calibration.pinn.assessment.latch import LATCH_STAGES
        assert "best_clean" in LATCH_STAGES
