"""Tests for PINNTrainer warm-start (save -> from_checkpoint -> resume).

The warm-start surface is the wizards "Continue Training" feature.  A
checkpoint saved mid-training must restore enough state -- model
weights, both optimizers, EMA loss balancer, torch / CUDA / numpy
RNGs, per-epoch history, best-loss markers -- that a continued session
produces **bit-for-bit identical** JC parameter values to a single
straight-through run (modulo CUDA non-determinism; tests run on CPU
to make this deterministic).

Validates that:
- :meth:`PINNTrainer._save_checkpoint` writes all the warm-start
  keys documented in its docstring.
- :meth:`PINNTrainer.from_checkpoint` restores:
  - network + JC layer weights (forward parity at restore time);
  - both optimizer states (Adam moments + SGD momentum buffers);
  - EMA normaliser running averages;
  - torch + numpy RNG states (so collocation resamples line up);
  - per-epoch ``_history`` and ``_best_*_loss`` markers (so
    convergence + best-checkpoint tracking continue on the unified
    cumulative timeline);
  - original seed + reconstructed ``TrainingConfig``.
- A 0 -> 2K straight-through run matches save@K + resume -> 2K to a
  tight float tolerance on the JC parameter values (the load-bearing
  reproducibility assertion).
- Curriculum boundary semantics are cumulative: phase / lambda / LR
  evaluated by the continued :meth:`train` use the global epoch index
  (covered indirectly via the bit-for-bit parameter match -- any
  curriculum drift between the two runs would diverge them).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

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


# ============================================================================
# Fixtures
# ============================================================================


def _make_test(n_points: int = 80, seed: int = 0) -> CalibTestData:
    """Synthetic ``TestData`` shaped enough for the trainers data prep."""
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 1e-4, n_points)
    strain = np.linspace(0.0, 0.3, n_points)
    base_stress = 300.0 + 400.0 * strain ** 0.3
    stress = base_stress + rng.normal(0.0, 1.0, n_points)
    strain_rate = np.full(n_points, 3000.0)
    T_star = np.zeros(n_points)
    w_point = np.ones(n_points)

    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}",
        specimen_id=f"S{seed}",
        time=time,
        stress=stress,
        strain=strain,
        strain_rate=strain_rate,
        T_star=T_star,
        w_point=w_point,
        loading_start=0,
        loading_end=n_points - 1,
        assessment_start=0,
        assessment_end=n_points - 1,
        w_test=1.0,
    )


@pytest.fixture
def dataset() -> CalibrationDataset:
    """Tiny 2-test calibration dataset sufficient for trainer warm-up."""
    bounds = ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    })
    return CalibrationDataset(
        material_uri="dyn:TestMaterial",
        material_name="TestMaterial",
        tests=[_make_test(seed=0), _make_test(seed=1)],
        manifest=[],
        density=2700.0,
        specific_heat=896.0,
        melting_point=933.0,
        T_room=293.0,
        jc_bounds=bounds,
        edot_ref=1.0,
    )


def _make_config(
    *,
    max_epochs: int,
    phase1_epochs: int = 20,
    phase3_start: int = 60,
) -> TrainingConfig:
    """Tiny config -- small net, fast curriculum, short total epochs.

    Phase boundaries default to (20, 60) â€” valid for the reproducibility
    runs (max_epochs in [100, 200]).  Smoke tests with smaller
    ``max_epochs`` pass tighter overrides via the kwargs.  The
    reproducibility test is sensitive to identical phase boundaries
    across the full and resumed runs, so keep them fixed there.
    """
    return TrainingConfig(
        branch_dims=(4, 4),
        coupling_dims=(4,),
        activation="tanh",
        output_activation="softplus",
        phase1_epochs=phase1_epochs,
        phase2_start=phase1_epochs,
        phase3_start=phase3_start,
        max_epochs=max_epochs,
        lr_initial=1e-3,
        lr_final=1e-5,
        ema_alpha=0.05,
        lambda_phys=0.3,
        lambda_constitutive_direct=1.0,
        lambda_phys_off=0.1,
        lambda_bound=1.0,
        constitutive_optimizer="sgd",
        constitutive_lr=1e-2,
        constitutive_lr_final=1e-4,
        constitutive_momentum=0.0,
        constitutive_grad_clip=10.0,
        on_trajectory_n_points=80,
        collocation_early_strain=0.05,
        collocation_early_frac=0.5,
        on_trajectory_resample_interval=0,
        off_trajectory_n_points=50,
        off_trajectory_resample_interval=0,
        log_interval=200,
        convergence_check_interval=200,
        seed=123,
    )


def _run_full(dataset, tmp_path, *, max_epochs):
    """Helper: train straight-through and return ``(params, trainer)``."""
    cfg = _make_config(max_epochs=max_epochs)
    trainer = PINNTrainer(
        dataset=dataset, config=cfg,
        output_dir=tmp_path / "full", device="cpu", seed=cfg.seed,
    )
    result = trainer.train()
    return result.jc_params, trainer


# ============================================================================
# Checkpoint payload
# ============================================================================

class TestCheckpointPayload:
    """``_save_checkpoint`` writes every warm-start key."""

    def test_payload_keys_present(self, dataset, tmp_path):
        cfg = _make_config(max_epochs=5, phase1_epochs=1, phase3_start=2)
        trainer = PINNTrainer(
            dataset=dataset, config=cfg,
            output_dir=tmp_path, device="cpu", seed=cfg.seed,
        )
        trainer._save_checkpoint("smoke", epoch=0)
        ckpt = torch.load(tmp_path / "checkpoint_smoke.pt", weights_only=False)
        for key in (
            "network_state", "jc_layer_state",
            "opt_nn_state", "opt_jc_state",
            "ema_state",
            "torch_rng", "numpy_rng",
            "history", "seed", "config",
            "best_data_loss", "best_phys_loss",
        ):
            assert key in ckpt, f"missing key: {key}"

    def test_config_roundtrips_through_asdict(self, dataset, tmp_path):
        cfg = _make_config(max_epochs=5, phase1_epochs=1, phase3_start=2)
        trainer = PINNTrainer(
            dataset=dataset, config=cfg,
            output_dir=tmp_path, device="cpu", seed=cfg.seed,
        )
        trainer._save_checkpoint("cfg", epoch=0)
        ckpt = torch.load(tmp_path / "checkpoint_cfg.pt", weights_only=False)
        restored = TrainingConfig(**ckpt["config"])
        assert dataclasses.asdict(restored) == dataclasses.asdict(cfg)

    def test_history_serialised_as_list(self, dataset, tmp_path):
        cfg = _make_config(max_epochs=5, phase1_epochs=1, phase3_start=2)
        trainer = PINNTrainer(
            dataset=dataset, config=cfg,
            output_dir=tmp_path, device="cpu", seed=cfg.seed,
        )
        trainer.train()
        ckpt = torch.load(tmp_path / "checkpoint_final.pt", weights_only=False)
        assert isinstance(ckpt["history"], list)
        assert len(ckpt["history"]) == cfg.max_epochs


# ============================================================================
# Reproducibility -- load-bearing
# ============================================================================

class TestReproducibility:
    """Save@K + resume -> 2K matches 0 -> 2K to a tight float tolerance."""

    K = 100
    TOTAL = 200

    @pytest.fixture
    def full_run(self, dataset, tmp_path):
        """Straight 0 -> TOTAL run, returning final JC params."""
        params, _ = _run_full(dataset, tmp_path, max_epochs=self.TOTAL)
        return params

    @pytest.fixture
    def resumed_run(self, dataset, tmp_path):
        """Train 0 to K via stop_event, then warm-start to TOTAL.

        First session uses ``max_epochs=TOTAL`` (same as the full run)
        so the cosine LR schedule resolves against the identical
        horizon; ``get_lr`` divides by ``(max_epochs - phase3_start)``,
        so changing max_epochs mid-training would retroactively shift
        the LR schedule and break bit-for-bit parity.  Cancellation
        via ``threading.Event`` is the wizards actual stop pattern;
        warm-start ergonomically rides on top of it.
        """
        import threading

        cfg = _make_config(max_epochs=self.TOTAL)
        ckpt_dir = tmp_path / "resume"
        ckpt_dir.mkdir()
        stop = threading.Event()
        trainer = PINNTrainer(
            dataset=dataset, config=cfg,
            output_dir=ckpt_dir, device="cpu", seed=cfg.seed,
            stop_event=stop,
        )
        # Trip stop_event once K completed epochs are in _history.
        # The loop polls is_set at the TOP of each iteration, so this
        # breaks out before epoch K runs.
        orig_is_set = stop.is_set
        K = self.K

        def is_set_after_k():
            return orig_is_set() or len(trainer._history) >= K

        stop.is_set = is_set_after_k  # type: ignore[method-assign]
        trainer.train()

        resumed = PINNTrainer.from_checkpoint(
            ckpt_dir / "checkpoint_final.pt",
            dataset=dataset, device="cpu",
        )
        # max_epochs already restored from checkpoint config (TOTAL);
        # continued train() iterates range(_start_epoch, max_epochs)
        # so the LR schedule resolves against the same horizon as the
        # full run.
        result = resumed.train()
        return result.jc_params

    def test_jc_params_match(self, full_run, resumed_run):
        for name in ("A", "B", "n", "C", "m"):
            assert full_run[name] == pytest.approx(
                resumed_run[name], abs=1e-5
            ), f"{name} diverged: full={full_run[name]} resumed={resumed_run[name]}"


# ============================================================================
# Individual state restoration
# ============================================================================

class TestStateRestoration:
    """Each piece of warm-start state restores intact."""

    @pytest.fixture
    def saved_trainer(self, dataset, tmp_path):
        """Train a few epochs, save a checkpoint, return the live trainer."""
        cfg = _make_config(max_epochs=30, phase1_epochs=5, phase3_start=15)
        trainer = PINNTrainer(
            dataset=dataset, config=cfg,
            output_dir=tmp_path, device="cpu", seed=cfg.seed,
        )
        trainer.train()
        return trainer

    def test_optimizer_nn_state_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        before = saved_trainer.opt_nn.state_dict()
        after = restored.opt_nn.state_dict()
        assert before["param_groups"] == after["param_groups"]
        assert set(before["state"].keys()) == set(after["state"].keys())
        for k, v_before in before["state"].items():
            v_after = after["state"][k]
            for field in ("exp_avg", "exp_avg_sq"):
                if field in v_before:
                    assert torch.equal(v_before[field], v_after[field]), \
                        f"{field} mismatch for param {k}"

    def test_optimizer_jc_state_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        before = saved_trainer.opt_jc.state_dict()
        after = restored.opt_jc.state_dict()
        assert before["param_groups"] == after["param_groups"]
        assert set(before["state"].keys()) == set(after["state"].keys())

    def test_ema_state_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        assert saved_trainer.ema.get_emas() == restored.ema.get_emas()
        assert saved_trainer.ema.alpha == restored.ema.alpha

    def test_history_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        assert len(restored._history) == len(saved_trainer._history)
        for h_a, h_b in zip(saved_trainer._history, restored._history):
            assert h_a.keys() == h_b.keys()
            for k in h_a:
                if isinstance(h_a[k], float) and not isinstance(h_a[k], bool):
                    if math.isnan(h_a[k]):
                        assert math.isnan(h_b[k])
                    else:
                        assert h_a[k] == pytest.approx(h_b[k], rel=1e-12, abs=1e-12)
                else:
                    assert h_a[k] == h_b[k]

    def test_best_losses_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        assert restored._best_data_loss == saved_trainer._best_data_loss
        assert restored._best_phys_loss == saved_trainer._best_phys_loss

    def test_seed_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        assert restored.seed == saved_trainer.seed

    def test_config_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        assert dataclasses.asdict(restored.cfg) == dataclasses.asdict(saved_trainer.cfg)

    def test_network_weights_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        x_eps = torch.linspace(0.0, 0.2, 10)
        x_edot = torch.full((10,), 3000.0)
        x_T = torch.zeros(10)
        with torch.no_grad():
            y_before = saved_trainer.network(x_eps, x_edot, x_T)
            y_after = restored.network(x_eps, x_edot, x_T)
        assert torch.allclose(y_before, y_after, atol=1e-7)

    def test_jc_params_restored(self, saved_trainer, dataset, tmp_path):
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset=dataset, device="cpu",
        )
        before = saved_trainer.parameter_layer.get_params()
        after = restored.parameter_layer.get_params()
        for k in before:
            assert before[k] == pytest.approx(after[k], abs=1e-7)


# ============================================================================
# EMA state-dict primitives (symmetric with torch idiom)
# ============================================================================

class TestEMAStateDict:

    def test_state_dict_roundtrips(self):
        from dynamat.models.calibration.pinn.core.ema_normalizer import EMANormalizer

        norm = EMANormalizer(n_losses=3, alpha=0.05)
        norm.normalize(0, torch.tensor(7.0))
        norm.normalize(1, torch.tensor(2.0))
        snap = norm.state_dict()

        # Snapshot is a defensive copy -- mutating it must not affect state.
        snap["ema"][0] = 999.0
        assert norm.ema[0] != 999.0

        restored = EMANormalizer(n_losses=3, alpha=0.9)
        restored.load_state_dict(norm.state_dict())
        assert restored.ema == norm.ema
        assert restored.alpha == norm.alpha

    def test_load_state_dict_length_mismatch_raises(self):
        from dynamat.models.calibration.pinn.core.ema_normalizer import EMANormalizer

        norm = EMANormalizer(n_losses=3)
        with pytest.raises(ValueError, match="ema length mismatch"):
            norm.load_state_dict({"alpha": 0.1, "ema": [1.0, 2.0]})

# ============================================================================
# output_dir: the continued run must not eat its parent's logs
# ============================================================================

class TestContinuedRunDoesNotTruncateParentLogs:
    """``from_checkpoint(output_dir=...)`` keeps the parent run's logs.

    ``TrainingLogger`` opens its four CSVs with mode ``"w"``, and
    ``PINNTrainer.__init__`` builds one immediately.  A trainer
    constructed against the checkpoint's own folder therefore empties the
    PARENT run's ``logs/`` before any post-hoc redirect can run — which is
    what happened to JCPINN_SS316_005: all four logs came back as bare
    headers, recoverable only because the data repo keeps them in LFS
    (commit 1bf2f42).  The GUI worker's redirect-after-construction was
    the bug; the destination now goes in through the constructor.
    """

    LOGS = ("epoch_metrics.csv", "gradient_norms.csv",
            "per_layer_gradient_norms.csv", "network_health.csv")

    @pytest.fixture
    def parent(self, dataset, tmp_path):
        """A completed run with populated logs."""
        parent_dir = tmp_path / "parent"
        cfg = _make_config(max_epochs=30, phase1_epochs=5, phase3_start=15)
        trainer = PINNTrainer(
            dataset=dataset, config=cfg,
            output_dir=parent_dir, device="cpu", seed=cfg.seed,
        )
        trainer.train()
        trainer.logger.close()
        rows = {
            n: sum(1 for _ in (parent_dir / "logs" / n).open())
            for n in self.LOGS
        }
        assert rows["epoch_metrics.csv"] > 1, "fixture wrote no epoch rows"
        return parent_dir, rows

    def test_parent_logs_survive_a_continued_run(
        self, parent, dataset, tmp_path,
    ):
        parent_dir, before = parent
        PINNTrainer.from_checkpoint(
            parent_dir / "checkpoint_final.pt", dataset=dataset,
            output_dir=tmp_path / "child", device="cpu",
        )
        after = {
            n: sum(1 for _ in (parent_dir / "logs" / n).open())
            for n in self.LOGS
        }
        assert after == before

    def test_continued_run_logs_into_the_new_directory(
        self, parent, dataset, tmp_path,
    ):
        parent_dir, _ = parent
        child = tmp_path / "child"
        trainer = PINNTrainer.from_checkpoint(
            parent_dir / "checkpoint_final.pt", dataset=dataset,
            output_dir=child, device="cpu",
        )
        assert trainer.output_dir == child
        assert trainer.logger.logs_dir == child / "logs"

    def test_omitting_output_dir_still_warns(
        self, parent, dataset, caplog,
    ):
        # Back-compat path for notebook callers — preserved, but loud.
        parent_dir, _ = parent
        import logging
        with caplog.at_level(logging.WARNING):
            PINNTrainer.from_checkpoint(
                parent_dir / "checkpoint_final.pt", dataset=dataset,
                device="cpu",
            )
        assert any("output_dir" in r.message for r in caplog.records)

    def test_logger_warns_before_clobbering_a_populated_log(
        self, parent, caplog,
    ):
        from dynamat.models.calibration.pinn.core.logger import TrainingLogger
        import logging
        parent_dir, before = parent
        with caplog.at_level(logging.WARNING):
            TrainingLogger(parent_dir).close()
        msgs = [r.message for r in caplog.records]
        assert any("truncating" in m and "epoch_metrics.csv" in m
                   for m in msgs)
        # The row count is named so the loss is greppable after the fact.
        assert any(str(before["epoch_metrics.csv"] - 1) in m for m in msgs)

    def test_fresh_directory_does_not_warn(self, tmp_path, caplog):
        from dynamat.models.calibration.pinn.core.logger import TrainingLogger
        import logging
        with caplog.at_level(logging.WARNING):
            TrainingLogger(tmp_path / "fresh").close()
        assert not any("truncating" in r.message for r in caplog.records)
