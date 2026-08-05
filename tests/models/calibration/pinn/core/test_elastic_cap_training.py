"""Tests for the opt-in elastic cap inside the data-facing training losses.

``TrainingConfig.elastic_cap_training`` applies the platform's elastic-cap
rule ``sigma = min(E * max(eps, 0), sigma_head)`` to the NN prediction
entering ``L_data`` and the constitutive prediction entering
``L_model_direct``.  ``torch.minimum`` routes gradients through the
selected branch only, so sub-crossover data points stop reaching the
heads — the surgical version of the ``min_strain_threshold`` gate (run
049's C collapse was toe data reaching the head), and the alignment of
the training objective with assessment, which already scores capped
predictions.

Validates that:
- The flag defaults off and a flag-off trainer's cap is a passthrough.
- Arming the flag without an elastic modulus on the dataset raises at
  construction (fail loud, not silently uncapped).
- ``_apply_train_cap`` computes the elementwise min and kills the
  gradient exactly where the elastic line wins.
- The physics losses stay uncapped (only the two data-facing sites call
  the helper).
- The flag round-trips through the checkpoint config so
  ``from_checkpoint`` reconstructs a capped trainer.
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

_E_MPA = 70000.0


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
        w_test=1.0, W_spec=1.0, E_bal=1.0, specimen_volume_m3=1e-7,
    )


def _make_dataset(elastic_modulus: float | None = _E_MPA) -> CalibrationDataset:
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
        elastic_modulus=elastic_modulus,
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
        collocation_ratio=0.5, collocation_early_strain=0.05,
        collocation_early_frac=0.5, on_trajectory_resample_interval=0,
        off_trajectory_n_points=50, off_trajectory_resample_interval=0,
        log_interval=200, convergence_check_interval=200, seed=123,
    )
    base.update(overrides)
    return TrainingConfig(**base)


class TestConstruction:

    def test_default_off_is_passthrough(self, tmp_path):
        trainer = PINNTrainer(_make_dataset(), _make_config(), output_dir=tmp_path)
        assert trainer._cap_E is None
        sigma = torch.tensor([1000.0, 2000.0])
        eps = torch.tensor([0.001, 0.2])
        out = trainer._apply_train_cap(sigma, eps)
        assert out is sigma  # identity, not a copy

    def test_flag_on_arms_cap_from_dataset(self, tmp_path):
        trainer = PINNTrainer(
            _make_dataset(), _make_config(elastic_cap_training=True),
            output_dir=tmp_path,
        )
        assert trainer._cap_E == pytest.approx(_E_MPA)

    def test_flag_on_without_modulus_raises(self, tmp_path):
        with pytest.raises(ValueError, match="hasElasticModulus"):
            PINNTrainer(
                _make_dataset(elastic_modulus=None),
                _make_config(elastic_cap_training=True),
                output_dir=tmp_path,
            )


class TestCapRule:

    @pytest.fixture()
    def capped(self, tmp_path):
        return PINNTrainer(
            _make_dataset(), _make_config(elastic_cap_training=True),
            output_dir=tmp_path,
        )

    def test_elementwise_min(self, capped):
        # eps 0.001 -> elastic line at 70 MPa wins; eps 0.2 -> head wins.
        sigma = torch.tensor([1000.0, 500.0])
        eps = torch.tensor([0.001, 0.2])
        out = capped._apply_train_cap(sigma, eps)
        assert out.tolist() == pytest.approx([70.0, 500.0])

    def test_negative_strain_caps_at_zero(self, capped):
        # max(eps, 0) inside the rule: a pre-trigger negative strain
        # sample caps the prediction at 0, never at a negative stress.
        sigma = torch.tensor([300.0])
        eps = torch.tensor([-0.01])
        assert capped._apply_train_cap(sigma, eps).item() == pytest.approx(0.0)

    def test_gradient_killed_only_where_elastic_wins(self, capped):
        sigma = torch.tensor([1000.0, 500.0], requires_grad=True)
        eps = torch.tensor([0.001, 0.2])
        capped._apply_train_cap(sigma, eps).sum().backward()
        # Elastic branch selected at eps=0.001 -> zero grad to the head;
        # head branch selected at eps=0.2 -> full grad.
        assert sigma.grad.tolist() == pytest.approx([0.0, 1.0])

    def test_physics_losses_stay_uncapped(self, capped):
        # The helper is called from exactly two sites: the batched data
        # loss and the direct model-to-data loss.  Pin that contract at
        # the source level so a future edit capping L_phys/L_phys_off
        # fails here.
        import inspect

        from dynamat.models.calibration.pinn.core import training as t
        src = inspect.getsource(t.PINNTrainer.train)
        assert src.count("_apply_train_cap") == 2

    def test_capped_training_runs_end_to_end(self, capped):
        result = capped.train()
        assert result.final_epoch == capped.cfg.max_epochs - 1


class TestCheckpointRoundTrip:

    def test_flag_survives_resume(self, tmp_path):
        trainer = PINNTrainer(
            _make_dataset(), _make_config(elastic_cap_training=True),
            output_dir=tmp_path,
        )
        trainer.train()
        resumed = PINNTrainer.from_checkpoint(
            tmp_path / "checkpoint_final.pt", _make_dataset(),
        )
        assert resumed.cfg.elastic_cap_training is True
        assert resumed._cap_E == pytest.approx(_E_MPA)
