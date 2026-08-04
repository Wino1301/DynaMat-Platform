"""Tests for the ``metrics_interval`` epoch-metrics CSV cadence.

Assembling one ``logs/epoch_metrics.csv`` row costs ~19 blocking GPU
syncs — one ``.item()`` per loss term plus the constitutive-parameter
transfer.  Writing a row per epoch made a 20k-epoch run pay 20k of them
for a curve that reads the same at a few hundred points.

``TrainingConfig.metrics_interval`` thins the file.  ``None`` (the
default) follows ``log_interval``.  Two invariants make the thinning
safe, and this module guards both:

- **Convergence is unaffected.**  ``_check_convergence`` averages the two
  raw losses *and every constitutive parameter* over its window, so the
  trainer keeps a per-epoch ``_history`` independent of the CSV cadence.
  ``convergence_check_interval`` therefore keeps meaning epochs, not rows.
- **Log epochs and phase boundaries are always written.**  Downstream
  readers stride the CSV by *epoch value*
  (``latch.build_trajectory``'s ``epoch % stride``, the live progress
  poll's ``ep % log_interval``) and label phase starts, so those rows
  have to exist whatever the interval is.
"""

from __future__ import annotations

import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,
)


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


PHASE1, PHASE3 = 5, 15


def _cfg(**kw) -> TrainingConfig:
    base = dict(
        branch_dims=(4, 4), coupling_dims=(4,),
        activation="tanh", output_activation="softplus",
        phase1_epochs=PHASE1, phase2_start=PHASE1, phase3_start=PHASE3,
        max_epochs=200,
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
        log_interval=50, convergence_check_interval=10, seed=123,
    )
    base.update(kw)
    return TrainingConfig(**base)


def _epochs_in_csv(run_dir) -> list[int]:
    with open(run_dir / "logs" / "epoch_metrics.csv", newline="") as fh:
        return [int(row["epoch"]) for row in csv.DictReader(fh)]


class TestCadence:

    def test_default_is_twenty(self, dataset, tmp_path):
        cfg = _cfg()
        assert cfg.metrics_interval == 20
        PINNTrainer(dataset=dataset, config=cfg, output_dir=tmp_path,
                    device="cpu", seed=cfg.seed).train()

        epochs = _epochs_in_csv(tmp_path)
        expected = sorted({
            *range(0, cfg.max_epochs, 20),
            *range(0, cfg.max_epochs, cfg.log_interval),
            cfg.max_epochs - 1, PHASE1, PHASE3,
        })
        assert epochs == expected

    def test_explicit_none_follows_log_interval(self, dataset, tmp_path):
        cfg = _cfg(metrics_interval=None)
        PINNTrainer(dataset=dataset, config=cfg, output_dir=tmp_path,
                    device="cpu", seed=cfg.seed).train()

        epochs = _epochs_in_csv(tmp_path)
        expected = sorted({
            *range(0, cfg.max_epochs, cfg.log_interval),
            cfg.max_epochs - 1, PHASE1, PHASE3,
        })
        assert epochs == expected

    def test_explicit_interval_thins_the_file(self, dataset, tmp_path):
        cfg = _cfg(metrics_interval=10)
        PINNTrainer(dataset=dataset, config=cfg, output_dir=tmp_path,
                    device="cpu", seed=cfg.seed).train()

        epochs = _epochs_in_csv(tmp_path)
        expected = sorted({
            *range(0, cfg.max_epochs, 10),
            *range(0, cfg.max_epochs, cfg.log_interval),
            cfg.max_epochs - 1, PHASE1, PHASE3,
        })
        assert epochs == expected

    def test_interval_of_one_writes_every_epoch(self, dataset, tmp_path):
        """The pre-change behaviour stays available."""
        cfg = _cfg(metrics_interval=1)
        PINNTrainer(dataset=dataset, config=cfg, output_dir=tmp_path,
                    device="cpu", seed=cfg.seed).train()
        assert _epochs_in_csv(tmp_path) == list(range(cfg.max_epochs))

    def test_large_interval_still_keeps_the_required_rows(
        self, dataset, tmp_path,
    ):
        """Even beyond ``max_epochs``, log epochs and phase starts survive.

        These are the rows downstream readers address by epoch value, so
        they must not be thinnable away.
        """
        cfg = _cfg(metrics_interval=100_000)
        PINNTrainer(dataset=dataset, config=cfg, output_dir=tmp_path,
                    device="cpu", seed=cfg.seed).train()

        epochs = _epochs_in_csv(tmp_path)
        for required in (0, PHASE1, PHASE3, cfg.max_epochs - 1):
            assert required in epochs
        for log_epoch in range(0, cfg.max_epochs, cfg.log_interval):
            assert log_epoch in epochs

    def test_thinned_rows_carry_the_full_column_set(self, dataset, tmp_path):
        """Thinning drops rows, never columns."""
        dense = tmp_path / "dense"
        dense.mkdir()
        PINNTrainer(dataset=dataset, config=_cfg(metrics_interval=1),
                    output_dir=dense, device="cpu", seed=123).train()
        thin = tmp_path / "thin"
        thin.mkdir()
        PINNTrainer(dataset=dataset, config=_cfg(metrics_interval=25),
                    output_dir=thin, device="cpu", seed=123).train()

        def header(d):
            with open(d / "logs" / "epoch_metrics.csv", newline="") as fh:
                return next(csv.reader(fh))
        assert header(dense) == header(thin)


class TestConvergenceIsIndependentOfTheCadence:

    def test_history_stays_per_epoch(self, dataset, tmp_path):
        cfg = _cfg(metrics_interval=50)
        trainer = PINNTrainer(dataset=dataset, config=cfg,
                              output_dir=tmp_path, device="cpu", seed=cfg.seed)
        trainer.train()
        assert len(trainer._history) == cfg.max_epochs, (
            "history followed the CSV cadence; convergence_check_interval "
            "would silently start meaning rows instead of epochs"
        )

    def test_history_carries_every_field_the_check_reads(
        self, dataset, tmp_path,
    ):
        cfg = _cfg(metrics_interval=50)
        trainer = PINNTrainer(dataset=dataset, config=cfg,
                              output_dir=tmp_path, device="cpu", seed=cfg.seed)
        trainer.train()
        entry = trainer._history[-1]
        for key in ("L_data_raw", "L_phys_raw", *trainer.model.param_names):
            assert key in entry, f"_check_convergence would KeyError on {key}"
        assert trainer._check_convergence() in (True, False)

    def test_convergence_verdict_matches_across_cadences(
        self, dataset, tmp_path,
    ):
        """Same seed and config, different CSV cadence → same verdict.

        The cadence must not be able to change what the run concludes.
        """
        verdicts = []
        for interval in (1, 37):
            out = tmp_path / f"i{interval}"
            out.mkdir()
            result = PINNTrainer(
                dataset=dataset, config=_cfg(metrics_interval=interval),
                output_dir=out, device="cpu", seed=123,
            ).train()
            verdicts.append((result.converged, result.convergence_epoch))
        assert verdicts[0] == verdicts[1]


class TestConfigValidation:

    @pytest.mark.parametrize("bad", [0, -1, -100])
    def test_non_positive_interval_rejected(self, bad):
        with pytest.raises(ValueError, match="metrics_interval"):
            _cfg(metrics_interval=bad)

    def test_none_is_accepted(self):
        assert _cfg(metrics_interval=None).metrics_interval is None
