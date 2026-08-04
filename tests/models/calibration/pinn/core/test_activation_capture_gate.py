"""Tests for the activation-stat capture gate.

Every activation layer's forward hook captured ``act_mean`` / ``act_std`` /
``frac_saturated``, and each is a ``.item()`` — a blocking GPU sync *inside*
the forward pass.  On a ~30-activation-layer network that is ~90 pipeline
drains per epoch, for numbers the trainer reads only on log epochs.  Under
three concurrent runs sharing one GPU it profiled as the single largest cost
in ``train()``.

:meth:`SeparableNetwork.set_activation_capture` gates the capture, and the
trainer enables it exactly on log epochs.  The invariant this module guards
is that gating changes *no logged value* — ``network_health.csv`` must come
out identical to the ungated run.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core import network as netmod  # noqa: E402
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


def _cfg(max_epochs: int = 60, log_interval: int = 20) -> TrainingConfig:
    return TrainingConfig(
        branch_dims=(4, 4), coupling_dims=(4,),
        activation="tanh", output_activation="softplus",
        phase1_epochs=5, phase2_start=5, phase3_start=15,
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
        log_interval=log_interval, convergence_check_interval=10,
        seed=123,
    )


class TestGateDoesNotChangeLoggedValues:
    """The optimisation is only sound if the health CSV is unchanged."""

    def test_network_health_csv_is_identical_with_and_without_the_gate(
        self, dataset, tmp_path, monkeypatch,
    ):
        cfg = _cfg()

        gated_dir = tmp_path / "gated"
        gated_dir.mkdir()
        PINNTrainer(dataset=dataset, config=cfg, output_dir=gated_dir,
                    device="cpu", seed=cfg.seed).train()

        # Pre-gate behaviour: capture on every forward regardless of epoch.
        original = netmod.SeparableNetwork.set_activation_capture
        monkeypatch.setattr(
            netmod.SeparableNetwork, "set_activation_capture",
            lambda self, enabled: original(self, True),
        )
        ungated_dir = tmp_path / "ungated"
        ungated_dir.mkdir()
        PINNTrainer(dataset=dataset, config=cfg, output_dir=ungated_dir,
                    device="cpu", seed=cfg.seed).train()

        gated = (gated_dir / "logs" / "network_health.csv").read_text()
        ungated = (ungated_dir / "logs" / "network_health.csv").read_text()
        assert gated == ungated, "gating the hooks changed the logged health rows"
        assert gated.count("\n") > 1, "health CSV is empty — test proves nothing"


class TestCaptureGate:
    """Direct behaviour of the gate on the network."""

    def test_capture_defaults_on(self, dataset, tmp_path):
        """A network used without the trainer behaves as it did before."""
        trainer = PINNTrainer(dataset=dataset, config=_cfg(),
                              output_dir=tmp_path, device="cpu", seed=1)
        assert trainer.network._capture_activations is True

    def test_disabled_capture_records_nothing(self, dataset, tmp_path):
        trainer = PINNTrainer(dataset=dataset, config=_cfg(),
                              output_dir=tmp_path, device="cpu", seed=1)
        net = trainer.network
        net.clear_activation_stats()
        net.set_activation_capture(False)
        net(trainer._batch_strain, trainer._batch_strain_rate,
            trainer._batch_T_star)
        assert net.get_activation_stats() == []

    def test_enabled_capture_records_every_activation_layer(
        self, dataset, tmp_path,
    ):
        trainer = PINNTrainer(dataset=dataset, config=_cfg(),
                              output_dir=tmp_path, device="cpu", seed=1)
        net = trainer.network
        net.clear_activation_stats()
        net.set_activation_capture(True)
        net(trainer._batch_strain, trainer._batch_strain_rate,
            trainer._batch_T_star)
        stats = net.get_activation_stats()
        assert stats, "capture enabled but nothing recorded"
        for row in stats:
            assert set(row) == {
                "layer_idx", "act_mean", "act_std", "frac_saturated",
            }

    def test_trainer_enables_capture_only_on_log_epochs(
        self, dataset, tmp_path,
    ):
        """The gate follows ``is_log_epoch``, so health rows still land."""
        cfg = _cfg(max_epochs=40, log_interval=10)
        seen: list[tuple[int, bool]] = []
        original = netmod.SeparableNetwork.set_activation_capture

        def spy(self, enabled):
            seen.append(enabled)
            return original(self, enabled)

        netmod.SeparableNetwork.set_activation_capture = spy
        try:
            PINNTrainer(dataset=dataset, config=cfg, output_dir=tmp_path,
                        device="cpu", seed=cfg.seed).train()
        finally:
            netmod.SeparableNetwork.set_activation_capture = original

        assert len(seen) == cfg.max_epochs
        enabled_epochs = [i for i, on in enumerate(seen) if on]
        expected = [i for i in range(cfg.max_epochs)
                    if i % cfg.log_interval == 0 or i == cfg.max_epochs - 1]
        assert enabled_epochs == expected


class TestCloneState:
    """``_clone_state`` replaces ``copy.deepcopy`` in checkpoint staging."""

    def test_matches_deepcopy_and_is_independent(self, dataset, tmp_path):
        import copy

        trainer = PINNTrainer(dataset=dataset, config=_cfg(max_epochs=20),
                              output_dir=tmp_path, device="cpu", seed=1)
        trainer.train()
        live = {
            k: trainer._ckpt_payload("bench", 0)[k]
            for k in PINNTrainer._CKPT_LIVE_KEYS
        }
        cloned = PINNTrainer._clone_state(live)
        reference = copy.deepcopy(live)

        def same(a, b):
            if torch.is_tensor(a):
                return torch.equal(a, b)
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
            if isinstance(a, (list, tuple)):
                return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
            return a == b

        assert same(cloned, reference)

        # Mutating the live model must not reach the clone.
        before = PINNTrainer._clone_state(cloned)
        with torch.no_grad():
            for param in trainer.network.parameters():
                param.add_(1.0)
        assert same(cloned, before), "clone aliased the live tensors"

    def test_shares_immutable_scalars(self):
        payload = {"a": 1, "b": [2.0, "x", None], "c": (3,)}
        assert PINNTrainer._clone_state(payload) == payload
