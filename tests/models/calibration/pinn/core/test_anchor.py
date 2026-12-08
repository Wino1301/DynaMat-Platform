"""Tests for branch anchoring in ``PINNTrainer``.

``anchor_branches`` gauge-fixes the separable backbone —
``f_rate(edot_ref) = f_temp(0) = 1`` by construction, with the stress
scale living entirely in ``f_eps`` (`TrainingConfig.anchor_branches`).
(The companion ``temp_freeze_epochs`` knob this file also covered was
removed 2026-08-05 together with the flat-T* prior — the SS316
campaign closed on anchoring + the clean-surface latch instead.)

Validates that:
- The trainer builds an anchored network wired to the dataset's
  ``edot_ref``, and the anchor points evaluate to exactly 1.
- Checkpoints persist the anchor metadata and
  ``load_constitutive_model`` reproduces the trainer's own stress
  surface bit-for-bit.
- ``best_phys`` can no longer latch on the trivial ``L_phys = 0.0`` at
  the Phase-2 boundary (the epoch-4000 dud of SS316 runs 019-031).
- The default (`anchor_branches=False`) preserves the legacy forward
  pass.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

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
    )
    base.update(overrides)
    return TrainingConfig(**base)


def _anchored_factors(network, edot_ref: float):
    """(f_rate at edot_ref, f_temp at T* = 0) through the network's own path."""
    from dynamat.models.calibration.pinn.assessment.run_battery import (
        evaluate_components,
    )
    comp = evaluate_components(
        network, np.array([0.1]), np.array([edot_ref]), np.array([0.0]),
    )
    return float(comp["f_rate"][0]), float(comp["f_temp"][0])


class TestAnchoredTraining:

    @pytest.fixture(scope="class")
    def trained(self, tmp_path_factory):
        trainer = PINNTrainer(
            _make_dataset(), _make_config(anchor_branches=True),
            output_dir=tmp_path_factory.mktemp("anchored"),
        )
        trainer.train()
        return trainer

    def test_network_wired_to_dataset_edot_ref(self, trained):
        assert trained.network.anchor_branches is True
        assert trained.network.anchor_edot_ref == pytest.approx(2000.0)

    def test_anchor_points_evaluate_to_one(self, trained):
        f_rate_ref, f_temp_ref = _anchored_factors(trained.network, 2000.0)
        assert f_rate_ref == pytest.approx(1.0, abs=1e-6)
        assert f_temp_ref == pytest.approx(1.0, abs=1e-6)

    def test_checkpoint_roundtrip_preserves_anchoring(self, trained):
        path = trained.output_dir / "checkpoint_final.pt"
        network, _layer = load_constitutive_model(path)
        assert network.anchor_branches is True
        assert network.anchor_edot_ref == pytest.approx(2000.0)
        eps = torch.linspace(0.01, 0.3, 20)
        rate = torch.full((20,), 1200.0)
        ts = torch.linspace(0.0, 0.07, 20)
        with torch.no_grad():
            expected = trained.network(eps, rate, ts)
            restored = network(eps, rate, ts)
        assert torch.allclose(expected, restored, atol=1e-6)

    def test_best_phys_latches_after_ramp_start(self, trained):
        """The Phase-2-boundary trivial latch is gone.

        At exactly ``phase2_start`` the ramp weight is 0, ``L_phys`` is
        never computed, and the old bare ``phase >= 2`` guard latched
        best_phys on that 0.0 forever — every SS316 run 019-031 shipped
        ``best_phys == phase1_end`` because of it.
        """
        ckpt = torch.load(
            trained.output_dir / "checkpoint_best_phys.pt",
            map_location="cpu", weights_only=False,
        )
        assert ckpt["epoch"] > trained.cfg.phase2_start

    def test_default_config_stays_unanchored(self, tmp_path):
        trainer = PINNTrainer(
            _make_dataset(), _make_config(), output_dir=tmp_path,
        )
        assert trainer.network.anchor_branches is False
        assert trainer.network.branch_anchor_values() is None
