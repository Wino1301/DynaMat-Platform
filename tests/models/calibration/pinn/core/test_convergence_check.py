"""Tests for ``PINNTrainer._check_convergence`` and the converged state.

Two defects motivated this module, both of which made "Converged at epoch
K" mean nothing:

1. **Trivial-zero pass.**  The loss comparisons were wrapped in
   ``if prev > 0``, so a term with no signal was silently *skipped*
   rather than vetoing.  Across phase 1 the physics term is never
   computed — the ramp weight is 0, so ``L_phys`` logs a structural
   ``0.0`` — and the constitutive parameters receive no gradient at all,
   so the physics test was skipped and the parameter test compared frozen
   values against themselves.  The only live test was the data loss,
   which by the end of a long data-only warm-up has plateaued by
   construction.  Every run therefore latched at its first check epoch:
   three of the four SS316 runs on disk report epoch 4001 against
   ``phase2_start=4000``.  Same trap as the ``best_phys`` latch fixed in
   213d42d.

2. **Latch, not state.**  The call site was guarded by ``not converged``,
   so the first pass stuck permanently.  Run 007 latched at 7601 and
   ``C`` kept moving for the remaining 10,400 epochs.

The verdict now vetoes on absent signal, and ``converged`` reports the
state at the end of the run with ``convergence_epoch`` marking where the
current uninterrupted stretch began.

The tests drive ``_check_convergence`` against a synthetic ``_history``
rather than a real run: the predicate is a pure function of that list, so
building the history directly pins each veto independently.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import (  # noqa: E402
    PINNTrainer,
    _window_means,
)
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,
)

N = 10  # convergence_check_interval


def _make_test(n_points: int = 80, seed: int = 0) -> CalibTestData:
    rng = np.random.default_rng(seed)
    strain = np.linspace(0.0, 0.3, n_points)
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}", specimen_id=f"S{seed}",
        time=np.linspace(0.0, 1e-4, n_points),
        stress=300.0 + 400.0 * strain ** 0.3 + rng.normal(0.0, 1.0, n_points),
        strain=strain,
        strain_rate=np.full(n_points, 3000.0),
        T_star=np.zeros(n_points),
        w_point=np.ones(n_points),
        loading_start=0, loading_end=n_points - 1,
        assessment_start=0, assessment_end=n_points - 1,
        w_test=1.0, W_spec=1.0, E_bal=1.0, specimen_volume_m3=1e-7,
    )


@pytest.fixture
def dataset() -> CalibrationDataset:
    return CalibrationDataset(
        material_uri="dyn:TestMaterial", material_name="TestMaterial",
        tests=[_make_test(seed=0), _make_test(seed=1)], manifest=[],
        density=2700.0, specific_heat=896.0, melting_point=933.0, T_room=293.0,
        jc_bounds=ParameterBounds(bounds={
            "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
            "C": (0.001, 0.1), "m": (0.5, 2.0),
        }),
        edot_ref=1.0,
    )


@pytest.fixture
def trainer(dataset, tmp_path) -> PINNTrainer:
    cfg = TrainingConfig(
        branch_dims=(4, 4), coupling_dims=(4,),
        activation="tanh", output_activation="softplus",
        phase1_epochs=5, phase2_start=5, phase3_start=15, max_epochs=40,
        lr_initial=1e-3, lr_final=1e-5, ema_alpha=0.05,
        lambda_phys=0.3, lambda_constitutive_direct=1.0,
        lambda_phys_off=0.1, lambda_bound=1.0,
        constitutive_optimizer="sgd", constitutive_lr=1e-2,
        constitutive_lr_final=1e-4, constitutive_momentum=0.0,
        constitutive_grad_clip=10.0,
        collocation_ratio=0.5, collocation_early_strain=0.05,
        collocation_early_frac=0.5,
        on_trajectory_resample_interval=0,
        off_trajectory_n_points=50, off_trajectory_resample_interval=0,
        log_interval=10, convergence_check_interval=N, seed=123,
        # Keep every parameter mid-corridor so the sigmoid health test
        # never becomes the reason a case fails.
        sigmoid_corridor=(0.01, 0.99),
    )
    return PINNTrainer(dataset=dataset, config=cfg, output_dir=tmp_path,
                       device="cpu", seed=cfg.seed)


def _history(trainer, *, rows=2 * N, data=100.0, phys=50.0,
             lambda_phys=0.3, params=None, data_drift=0.0, param_drift=0.0):
    """Build a synthetic ``_history``; drifts apply to the recent half."""
    names = trainer.model.param_names
    base = params if params is not None else {p: 1.0 for p in names}
    out = []
    for i in range(rows):
        late = i >= rows // 2
        row = {
            "epoch": i,
            "L_data_raw": data * (1.0 + data_drift) if late else data,
            "L_phys_raw": phys,
            "lambda_phys": lambda_phys,
        }
        for p in names:
            row[p] = base[p] * (1.0 + param_drift) if late else base[p]
        out.append(row)
    return out


class TestPhysicsMustBeLive:
    """Absent signal is a veto, not a silent pass — the epoch-4001 bug."""

    def test_inactive_ramp_blocks_convergence(self, trainer):
        """The phase-1 shape: zero ramp weight, zero physics loss, frozen
        parameters, plateaued data loss.  This used to return True."""
        trainer._history = _history(trainer, phys=0.0, lambda_phys=0.0)
        assert trainer._check_convergence() is False

    def test_partially_inactive_window_blocks_convergence(self, trainer):
        """One un-ramped epoch anywhere in the span is enough to veto.

        The span straddling ``phase2_start`` compares a phase-1 half
        against a phase-2 half — different objectives, not a stability
        measurement.
        """
        hist = _history(trainer)
        hist[0]["lambda_phys"] = 0.0
        hist[0]["L_phys_raw"] = 0.0
        trainer._history = hist
        assert trainer._check_convergence() is False

    def test_legacy_history_without_the_key_blocks_convergence(self, trainer):
        """Checkpoints predating ``lambda_phys`` re-earn the verdict.

        Conservative by design: a resumed run waits out one 2N window
        rather than inheriting a verdict it cannot substantiate.
        """
        hist = _history(trainer)
        for row in hist:
            del row["lambda_phys"]
        trainer._history = hist
        assert trainer._check_convergence() is False

    def test_live_ramp_and_stable_everything_converges(self, trainer):
        """The positive control — the vetoes must not be unsatisfiable."""
        trainer._history = _history(trainer)
        assert trainer._check_convergence() is True


class TestVetoes:

    def test_short_history_blocks_convergence(self, trainer):
        trainer._history = _history(trainer, rows=2 * N - 1)
        assert trainer._check_convergence() is False

    def test_moving_data_loss_blocks_convergence(self, trainer):
        trainer._history = _history(trainer, data_drift=0.5)
        assert trainer._check_convergence() is False

    def test_moving_parameter_blocks_convergence(self, trainer):
        trainer._history = _history(trainer, param_drift=0.5)
        assert trainer._check_convergence() is False

    def test_degenerate_zero_data_loss_blocks_convergence(self, trainer):
        """A zero baseline is degenerate, not stable."""
        trainer._history = _history(trainer, data=0.0)
        assert trainer._check_convergence() is False

    def test_zero_physics_loss_with_live_ramp_blocks_convergence(self, trainer):
        """Ramp on but the loss identically 0 is still no signal."""
        trainer._history = _history(trainer, phys=0.0)
        assert trainer._check_convergence() is False

    def test_parameter_at_zero_is_exempt_not_a_veto(self, trainer):
        """ZA's C5 pinned to 0 has no meaningful relative change."""
        names = trainer.model.param_names
        params = {p: 1.0 for p in names}
        params[names[0]] = 0.0
        trainer._history = _history(trainer, params=params)
        assert trainer._check_convergence() is True

    def test_sigmoid_outside_corridor_blocks_convergence(self, trainer):
        trainer._history = _history(trainer)
        trainer.cfg.sigmoid_corridor = (0.999, 0.9999)
        assert trainer._check_convergence() is False


class TestConvergedIsAStateNotALatch:
    """``converged`` reflects the end of the run, not the first pass."""

    def test_drifting_back_out_clears_the_verdict(self, dataset, tmp_path):
        """A run that satisfies the test then drifts must report False.

        Driven through ``train()`` with a stub predicate: converged for
        the first checks, then not.  Under the old ``not converged``
        guard the first True stuck and the run reported that epoch.
        """
        cfg = TrainingConfig(
            branch_dims=(4, 4), coupling_dims=(4,),
            activation="tanh", output_activation="softplus",
            phase1_epochs=5, phase2_start=5, phase3_start=15, max_epochs=60,
            lr_initial=1e-3, lr_final=1e-5, ema_alpha=0.05,
            lambda_phys=0.3, lambda_constitutive_direct=1.0,
            lambda_phys_off=0.1, lambda_bound=1.0,
            constitutive_optimizer="sgd", constitutive_lr=1e-2,
            constitutive_lr_final=1e-4, constitutive_momentum=0.0,
            constitutive_grad_clip=10.0,
            collocation_ratio=0.5, collocation_early_strain=0.05,
            collocation_early_frac=0.5,
            on_trajectory_resample_interval=0,
            off_trajectory_n_points=50, off_trajectory_resample_interval=0,
            log_interval=10, convergence_check_interval=10, seed=123,
        )
        trainer = PINNTrainer(dataset=dataset, config=cfg,
                              output_dir=tmp_path, device="cpu", seed=cfg.seed)
        verdicts = iter([True, True, False, False, False, False, False])
        trainer._check_convergence = lambda: next(verdicts, False)

        result = trainer.train()
        assert result.converged is False
        assert result.convergence_epoch is None

    def test_recovering_reports_the_latest_stretch(self, dataset, tmp_path):
        """Converged → out → converged again dates the *current* stretch."""
        cfg = TrainingConfig(
            branch_dims=(4, 4), coupling_dims=(4,),
            activation="tanh", output_activation="softplus",
            phase1_epochs=5, phase2_start=5, phase3_start=15, max_epochs=60,
            lr_initial=1e-3, lr_final=1e-5, ema_alpha=0.05,
            lambda_phys=0.3, lambda_constitutive_direct=1.0,
            lambda_phys_off=0.1, lambda_bound=1.0,
            constitutive_optimizer="sgd", constitutive_lr=1e-2,
            constitutive_lr_final=1e-4, constitutive_momentum=0.0,
            constitutive_grad_clip=10.0,
            collocation_ratio=0.5, collocation_early_strain=0.05,
            collocation_early_frac=0.5,
            on_trajectory_resample_interval=0,
            off_trajectory_n_points=50, off_trajectory_resample_interval=0,
            log_interval=10, convergence_check_interval=10, seed=123,
        )
        trainer = PINNTrainer(dataset=dataset, config=cfg,
                              output_dir=tmp_path, device="cpu", seed=cfg.seed)
        # Checks fire at epochs 10, 20, 30, 40, 50.
        verdicts = iter([True, False, False, True, True])
        trainer._check_convergence = lambda: next(verdicts, False)

        result = trainer.train()
        assert result.converged is True
        assert result.convergence_epoch == 40, (
            "reported the abandoned first stretch instead of the current one"
        )


class TestWindowMeans:

    def test_matches_numpy_per_key(self):
        rows = [{"a": float(i), "b": float(i * i)} for i in range(50)]
        got = _window_means(rows, ("a", "b"))
        assert got["a"] == pytest.approx(np.mean([r["a"] for r in rows]))
        assert got["b"] == pytest.approx(np.mean([r["b"] for r in rows]))

    def test_empty_window_does_not_divide_by_zero(self):
        assert _window_means([], ("a",)) == {"a": 0.0}
