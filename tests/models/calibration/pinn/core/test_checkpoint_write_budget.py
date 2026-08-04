"""Tests for deferred ``best_*`` checkpointing and bounded history payloads.

``best_data`` / ``best_phys`` improve on a large fraction of early epochs,
and each write serialised the *entire* per-epoch history — which grows every
epoch.  Together that made a run's checkpoint write volume quadratic in
epoch count (a 8.2K-epoch production run wrote 41 GB into a 13 MB folder).

Two changes cap it, and this module guards both:

- **Deferral** — a new best is snapshotted in memory by
  :meth:`PINNTrainer._stage_checkpoint` and published on the
  ``log_interval`` cadence by :meth:`PINNTrainer._flush_checkpoints`, plus
  unconditionally at the end of :meth:`train`.  The *selected* epoch must
  stay exact: the snapshot has to describe the epoch it is tagged with, not
  whatever the model drifted to before the flush.
- **Bounded history** — checkpoints carry only the
  ``2 * convergence_check_interval`` tail that :meth:`_check_convergence`
  reads, plus a ``history_len`` scalar for the cumulative epoch count.
  Checkpoints written before this split carry the full history and no
  ``history_len``, and must still resume at the right epoch.

The bit-for-bit save/resume reproducibility assertion lives in
``test_warm_start.py``; this module covers only the write-budget surface.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,
)


# ============================================================================
# Fixtures
# ============================================================================


def _make_test(n_points: int = 80, seed: int = 0) -> CalibTestData:
    """Synthetic ``TestData`` shaped enough for the trainer's data prep."""
    rng = np.random.default_rng(seed)
    strain = np.linspace(0.0, 0.3, n_points)
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}",
        specimen_id=f"S{seed}",
        time=np.linspace(0.0, 1e-4, n_points),
        stress=300.0 + 400.0 * strain ** 0.3 + rng.normal(0.0, 1.0, n_points),
        strain=strain,
        strain_rate=np.full(n_points, 3000.0),
        T_star=np.zeros(n_points),
        w_point=np.ones(n_points),
        loading_start=0,
        loading_end=n_points - 1,
        assessment_start=0,
        assessment_end=n_points - 1,
        w_test=1.0,
        W_spec=1.0,
        E_bal=1.0,
        specimen_volume_m3=1e-7,
    )


@pytest.fixture
def dataset() -> CalibrationDataset:
    """Tiny 2-test calibration dataset sufficient for trainer warm-up."""
    return CalibrationDataset(
        material_uri="dyn:TestMaterial",
        material_name="TestMaterial",
        tests=[_make_test(seed=0), _make_test(seed=1)],
        manifest=[],
        density=2700.0,
        specific_heat=896.0,
        melting_point=933.0,
        T_room=293.0,
        jc_bounds=ParameterBounds(bounds={
            "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
            "C": (0.001, 0.1), "m": (0.5, 2.0),
        }),
        edot_ref=1.0,
    )


def _cfg(*, max_epochs: int, log_interval: int = 25,
         convergence_check_interval: int = 10):
    """Tiny net + fast curriculum; the two cadence knobs are the subject.

    Phase boundaries scale down with ``max_epochs`` so the very short runs
    used by the deferral tests still satisfy
    ``phase1 <= phase2_start < phase3_start <= max_epochs``.
    """
    from dynamat.models.calibration.pinn.core.config import TrainingConfig
    phase1 = max(1, min(5, max_epochs // 4))
    phase3 = max(phase1 + 1, min(15, max_epochs // 2))
    return TrainingConfig(
        branch_dims=(4, 4), coupling_dims=(4,),
        activation="tanh", output_activation="softplus",
        phase1_epochs=phase1, phase2_start=phase1, phase3_start=phase3,
        max_epochs=max_epochs,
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
        log_interval=log_interval,
        convergence_check_interval=convergence_check_interval,
        seed=123,
    )


def _trainer(dataset, tmp_path, cfg):
    return PINNTrainer(
        dataset=dataset, config=cfg,
        output_dir=tmp_path, device="cpu", seed=cfg.seed,
    )


# ============================================================================
# Deferral
# ============================================================================

class TestBestCheckpointsAreDeferred:
    """New bests are staged in memory and published on the log cadence."""

    def test_write_count_is_bounded_by_log_interval(
        self, dataset, tmp_path, monkeypatch,
    ):
        """Total ``.pt`` writes scale with flushes, not with improvements.

        The pre-change path wrote on every improvement, so the count tracked
        how often the loss happened to tick down — hundreds of writes over a
        few hundred epochs.  Now it is bounded by the number of log epochs
        (one flush each, at most two files per flush) plus the one-shot
        phase / final checkpoints.
        """
        epochs, interval = 200, 25
        calls: list = []
        real_save = torch.save
        monkeypatch.setattr(
            torch, "save",
            lambda obj, f, *a, **kw: (calls.append(f), real_save(obj, f, *a, **kw))[1],
        )

        _trainer(dataset, tmp_path, _cfg(max_epochs=epochs,
                                         log_interval=interval)).train()

        flushes = epochs // interval + 1
        ceiling = 2 * flushes + 4  # 2 best tags per flush + 3 phase + final
        assert len(calls) <= ceiling, (
            f"{len(calls)} writes over {epochs} epochs exceeds the "
            f"{ceiling}-write budget for log_interval={interval}"
        )

    def test_staged_snapshot_describes_its_tagged_epoch(
        self, dataset, tmp_path,
    ):
        """A staged payload must not track the model forward to flush time.

        This is the deep-copy contract.  If the snapshot aliased the live
        tensors, the ``best_data`` file would hold whatever weights the
        model drifted to by the next log epoch — silently publishing a
        non-best model under the best tag.
        """
        trainer = _trainer(dataset, tmp_path, _cfg(max_epochs=5))
        trainer._stage_checkpoint("best_data", epoch=3)
        staged = {
            k: v.detach().clone()
            for k, v in trainer.network.state_dict().items()
        }

        # Drift the live model well away from the staged state.
        with torch.no_grad():
            for param in trainer.network.parameters():
                param.add_(1.0)
        trainer._flush_checkpoints()

        ckpt = torch.load(tmp_path / "checkpoint_best_data.pt",
                          weights_only=False)
        assert ckpt["epoch"] == 3
        for key, expected in staged.items():
            assert torch.equal(ckpt["network_state"][key], expected), (
                f"{key} tracked the live tensor instead of the snapshot"
            )

    def test_early_stop_publishes_bests_from_the_partial_interval(
        self, dataset, tmp_path,
    ):
        """A cancelled run must not drop bests staged since the last log epoch.

        ``log_interval`` is set beyond ``max_epochs`` and the run is stopped
        at epoch 8, so no in-loop flush ever fires — only the unconditional
        flush at the end of ``train`` can publish the staged best.
        """
        import threading

        stop = threading.Event()
        cfg = _cfg(max_epochs=1000, log_interval=1000)
        trainer = PINNTrainer(
            dataset=dataset, config=cfg, output_dir=tmp_path,
            device="cpu", seed=cfg.seed, stop_event=stop,
        )
        real_log_epoch = trainer.logger.log_epoch

        def log_epoch(metrics):
            if metrics["epoch"] >= 8:
                stop.set()
            return real_log_epoch(metrics)

        trainer.logger.log_epoch = log_epoch
        trainer.train()

        assert (tmp_path / "checkpoint_best_data.pt").exists(), (
            "staged best was lost when the run was cancelled"
        )
        assert not trainer._pending_ckpts, "staging area left dirty"

    def test_publish_is_atomic(self, dataset, tmp_path):
        """No ``.tmp`` residue, and every published file loads cleanly.

        ``torch.save`` truncates in place, so a reader that opened the file
        mid-write saw a truncated pickle.  Publishing via rename removes
        that window.
        """
        _trainer(dataset, tmp_path, _cfg(max_epochs=60)).train()

        assert list(tmp_path.glob("*.tmp")) == []
        written = sorted(tmp_path.glob("checkpoint_*.pt"))
        assert written, "no checkpoints written"
        for path in written:
            torch.load(path, weights_only=False)  # raises if truncated


# ============================================================================
# Bounded history payload
# ============================================================================

class TestHistoryPayloadIsBounded:
    """Checkpoints carry a history tail plus a cumulative-length scalar."""

    def test_history_is_capped_but_length_is_cumulative(
        self, dataset, tmp_path,
    ):
        epochs, window = 120, 10
        cfg = _cfg(max_epochs=epochs, convergence_check_interval=window)
        _trainer(dataset, tmp_path, cfg).train()

        ckpt = torch.load(tmp_path / "checkpoint_final.pt", weights_only=False)
        assert len(ckpt["history"]) == 2 * window
        assert ckpt["history_len"] == epochs

    def test_tail_covers_the_convergence_window(self, dataset, tmp_path):
        """The retained tail is exactly what ``_check_convergence`` reads."""
        window = 10
        cfg = _cfg(max_epochs=120, convergence_check_interval=window)
        _trainer(dataset, tmp_path, cfg).train()

        ckpt = torch.load(tmp_path / "checkpoint_final.pt", weights_only=False)
        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset, device="cpu",
        )
        assert len(restored._history) >= 2 * window, (
            "restored tail is too short to evaluate convergence"
        )
        # The check runs rather than abstaining on a short history.
        assert restored._check_convergence() in (True, False)
        assert ckpt["history_len"] == restored._start_epoch


class TestLegacyCheckpointsStillResume:
    """Pre-split checkpoints carry a full history and no ``history_len``."""

    def test_resume_epoch_falls_back_to_history_length(
        self, dataset, tmp_path,
    ):
        cfg = _cfg(max_epochs=40)
        _trainer(dataset, tmp_path, cfg).train()

        # Rewrite in the legacy shape: full history, no ``history_len``.
        path = tmp_path / "checkpoint_final.pt"
        ckpt = torch.load(path, weights_only=False)
        legacy_len = ckpt.pop("history_len")
        ckpt["history"] = [dict(ckpt["history"][0]) for _ in range(legacy_len)]
        torch.save(ckpt, path)

        restored = PINNTrainer.from_checkpoint(path, dataset, device="cpu")
        assert restored._start_epoch == legacy_len
        assert restored._history_offset == 0
        assert len(restored._history) == legacy_len

    def test_new_checkpoint_resumes_at_the_same_epoch_as_legacy(
        self, dataset, tmp_path,
    ):
        """The tail/offset split must not shift the resume point."""
        cfg = _cfg(max_epochs=40)
        _trainer(dataset, tmp_path, cfg).train()
        path = tmp_path / "checkpoint_final.pt"

        new_start = PINNTrainer.from_checkpoint(
            path, dataset, device="cpu",
        )._start_epoch

        ckpt = torch.load(path, weights_only=False)
        legacy_len = ckpt.pop("history_len")
        ckpt["history"] = [dict(ckpt["history"][0]) for _ in range(legacy_len)]
        torch.save(ckpt, path)
        legacy_start = PINNTrainer.from_checkpoint(
            path, dataset, device="cpu",
        )._start_epoch

        assert new_start == legacy_start == cfg.max_epochs

    def test_offset_keeps_cumulative_count_across_a_resume(
        self, dataset, tmp_path,
    ):
        """A checkpoint taken after a warm start reports total epochs, not the tail."""
        first = _cfg(max_epochs=40, convergence_check_interval=10)
        _trainer(dataset, tmp_path, first).train()

        restored = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", dataset, device="cpu",
        )
        restored.cfg = dataclasses.replace(restored.cfg, max_epochs=60)
        restored.output_dir = tmp_path / "continued"
        restored.output_dir.mkdir()
        restored.logger = restored.logger.__class__(restored.output_dir)
        restored.train()

        ckpt = torch.load(restored.output_dir / "checkpoint_final.pt",
                          weights_only=False)
        assert ckpt["history_len"] == 60, (
            "cumulative count lost the pre-resume epochs"
        )
