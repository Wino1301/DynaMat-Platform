"""Tests for the flat-temperature prior wiring in ``PINNTrainer``.

``lambda_temp_flat`` adds ``compute_temp_flat_penalty`` on the
``branch_Tstar`` outputs over a fixed T* grid — constant from epoch 0,
unramped, outside the EMA normalization (see
:attr:`TrainingConfig.lambda_temp_flat`).  The synthetic dataset here
reproduces the leakage-prone shape of the SS316 campaign: T* rides
along with strain (adiabatic reconstruction), so without the prior the
temperature branch is free to absorb strain hardening.

Validates that:
- The trainer precomputes the normalized T* grid + reference input.
- ``L_temp_flat_raw`` / ``lambda_temp_flat`` land in the epoch history.
- ``lambda_temp_flat = 0`` (default) skips the term entirely.
- With the prior active, the trained ``f_temp`` branch ends flatter
  than the unregularized twin (fixed seed, deterministic comparison).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)


def _make_test(rate: float, seed: int) -> CalibTestData:
    """Synthetic test with T* slaved to strain — the leakage-prone shape."""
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
        T_star=0.25 * strain,          # corr(eps, T*) = 1, as in adiabatic SHPB
        w_point=np.ones(n),
        loading_start=0, loading_end=n - 1,
        assessment_start=0, assessment_end=n - 1,
        w_test=1.0, W_spec=1.0, E_bal=1.0, specimen_volume_m3=1e-7,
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
        jc_bounds=bounds, edot_ref=1.0,
    )


def _make_config(lambda_temp_flat: float, max_epochs: int = 40) -> TrainingConfig:
    return TrainingConfig(
        branch_dims=(4, 4), coupling_dims=None,
        activation="tanh", output_activation="softplus",
        phase1_epochs=5, phase2_start=5, phase3_start=20,
        max_epochs=max_epochs,
        lr_initial=1e-3, lr_final=1e-5, ema_alpha=0.05,
        lambda_phys=0.3, lambda_constitutive_direct=1.0,
        lambda_phys_off=0.1, lambda_bound=1.0,
        lambda_temp_flat=lambda_temp_flat,
        constitutive_optimizer="sgd", constitutive_lr=1e-2,
        constitutive_lr_final=1e-4, constitutive_momentum=0.0,
        constitutive_grad_clip=10.0,
        collocation_ratio=0.5, collocation_early_strain=0.05,
        collocation_early_frac=0.5, on_trajectory_resample_interval=0,
        off_trajectory_n_points=50, off_trajectory_resample_interval=0,
        log_interval=200, convergence_check_interval=200, seed=123,
    )


def _branch_flatness(trainer: PINNTrainer) -> float:
    """max/min of f_temp over the trainer's own T* grid."""
    with torch.no_grad():
        f = trainer.network.branch_Tstar(trainer._treg_x).squeeze(-1)
    return float(f.max() / f.min())


def _last_logged_row(trainer) -> dict[str, float]:
    """Final row of the trainer's ``logs/epoch_metrics.csv``.

    The penalty columns are log columns, not convergence state, so they
    live in the CSV.  ``trainer._history`` carries only what
    ``_check_convergence`` reads — the two raw losses and the
    constitutive parameters — since it is built once per epoch while the
    CSV follows ``metrics_interval``.  The trainer always logs the final
    epoch, so this is the same row the assertions read before.
    """
    from dynamat.models.calibration.pinn.assessment.latch import (
        read_epoch_metrics,
    )
    rows = read_epoch_metrics(trainer.output_dir / "logs" / "epoch_metrics.csv")
    assert rows, "no epoch_metrics rows written"
    return rows[-1]


class TestTempFlatPriorWiring:

    @pytest.fixture(scope="class")
    def trained(self, tmp_path_factory):
        trainer = PINNTrainer(
            _make_dataset(), _make_config(lambda_temp_flat=0.5),
            output_dir=tmp_path_factory.mktemp("treg_on"),
        )
        trainer.train()
        return trainer

    def test_grid_precomputed(self, trained):
        assert trained._treg_x.shape == (trained._TEMP_FLAT_GRID_POINTS, 1)
        assert trained._treg_ref_x.shape == (1, 1)
        # Reference is physical T* = 0 == the dataset minimum here.
        assert trained._treg_ref_x.item() == pytest.approx(0.0, abs=1e-6)

    def test_log_carries_penalty_columns(self, trained):
        row = _last_logged_row(trained)
        assert row["lambda_temp_flat"] == 0.5
        assert np.isfinite(row["L_temp_flat_raw"])
        assert row["L_temp_flat_raw"] >= 0.0

    def test_penalty_matches_manual_recompute(self, trained):
        from dynamat.models.calibration.pinn.core.losses import (
            compute_temp_flat_penalty,
        )
        with torch.no_grad():
            f = trained.network.branch_Tstar(trained._treg_x).squeeze(-1)
            ref = trained.network.branch_Tstar(trained._treg_ref_x).squeeze(-1)
        manual = compute_temp_flat_penalty(f, ref).item()
        # The logged value is computed before the epoch's optimizer
        # step; the recompute sees post-step weights — one Adam step
        # of drift is expected, so pin agreement loosely.
        assert manual == pytest.approx(
            _last_logged_row(trained)["L_temp_flat_raw"], rel=5e-2,
        )


class TestTempFlatPriorOffByDefault:

    def test_zero_lambda_skips_term(self, tmp_path):
        trainer = PINNTrainer(
            _make_dataset(), _make_config(lambda_temp_flat=0.0),
            output_dir=tmp_path,
        )
        trainer.train()
        row = _last_logged_row(trainer)
        assert row["lambda_temp_flat"] == 0.0
        assert row["L_temp_flat_raw"] == 0.0


class TestTempFlatPriorEffect:

    def test_prior_flattens_branch_vs_unregularized_twin(self, tmp_path):
        """Same data, same seed, only λ_temp_flat differs — the
        regularized branch must end at least as flat.  On this dataset
        T* is perfectly collinear with strain, so the data loss cannot
        oppose the flattening (the tie-break claim, pinned)."""
        t_off = PINNTrainer(
            _make_dataset(), _make_config(lambda_temp_flat=0.0, max_epochs=80),
            output_dir=tmp_path / "off",
        )
        t_off.train()
        t_on = PINNTrainer(
            _make_dataset(), _make_config(lambda_temp_flat=2.0, max_epochs=80),
            output_dir=tmp_path / "on",
        )
        t_on.train()
        assert _branch_flatness(t_on) <= _branch_flatness(t_off) + 1e-6
