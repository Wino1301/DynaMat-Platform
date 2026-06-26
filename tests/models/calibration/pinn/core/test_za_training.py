"""Headless Zerilli-Armstrong (FCC) PINN training smoke test — P4d-pinn.

The PINN half of the P4 gate: ``PINNTrainer(..., model=ZA_FCC)`` trains
end-to-end on a synthetic FCC dataset without crashing and produces the six
FCC parameters.  This exercises the model-agnostic
:class:`ParameterLayer` (param-set + ``stress_torch`` driven by the passed
model) and the trainer's ``ModelContext`` construction from the dataset's
``T_room`` / ``melting_point`` (the ZA absolute-temperature reconstruction).

This is a *runs-headless* check, not a recovery check — a few epochs on a
tiny network is enough to prove the integration is wired; calibration
quality (and the separable-backbone-vs-ZA-surface adequacy flagged in the
design) is a training-quality question handled elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.constitutive import (  # noqa: E402
    ModelContext,
    ParameterBounds,
    get_model,
    za_stress_fcc_np,
)
from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,
)


_TRUTH = {"C1": 120.0, "C2": 400.0, "C3": 0.002, "C4": 0.0003, "C5": 80.0, "m": 0.45}
_T_ROOM = 293.0
_T_MELT = 900.0
_BOUNDS = {"C1": (1.0, 1500.0), "C2": (1.0, 6000.0), "C3": (1e-4, 0.02),
           "C4": (1e-5, 0.005), "C5": (1.0, 1500.0), "m": (0.05, 1.5)}
_FCC_NAMES = ("C1", "C2", "C3", "C4", "C5", "m")


def _make_za_test(rate: float, seed: int) -> CalibTestData:
    """Synthetic FCC test bundle generated from the ZA backend."""
    ctx = ModelContext(edot_ref=1.0, T_room=_T_ROOM, T_melt=_T_MELT)
    eps = np.linspace(0.02, 0.30, 40)
    Tstar = 0.5 * eps                       # ramp up to ~0.15
    edot = np.full_like(eps, rate)
    stress = za_stress_fcc_np(_TRUTH, eps, edot, Tstar, ctx)
    n = len(eps)
    return CalibTestData(
        test_uri=f"http://x/test/{seed}", specimen_uri=f"http://x/spec/{seed}",
        test_id=f"T{seed}", specimen_id=f"S{seed}",
        time=np.linspace(0.0, 1e-4, n),
        stress=stress, strain=eps, strain_rate=edot, T_star=Tstar,
        w_point=np.ones(n),
        loading_start=0, loading_end=n - 1,
        assessment_start=0, assessment_end=n - 1,
        w_test=1.0, W_spec=1.0, E_bal=1.0, specimen_volume_m3=1e-7,
    )


def _make_dataset() -> CalibrationDataset:
    return CalibrationDataset(
        material_uri="dyn:_TestFCCMaterial", material_name="TestFCC",
        tests=[_make_za_test(rate, i) for i, rate in enumerate((500.0, 2000.0, 8000.0))],
        manifest=[],
        density=2700.0, specific_heat=900.0,
        melting_point=_T_MELT, T_room=_T_ROOM,
        jc_bounds=ParameterBounds(bounds=dict(_BOUNDS)),
        edot_ref=1.0,
    )


def _tiny_config() -> TrainingConfig:
    return TrainingConfig(
        branch_dims=(4, 4), coupling_dims=(4,),
        activation="tanh", output_activation="softplus",
        phase1_epochs=2, phase2_start=2, phase3_start=4, max_epochs=6,
        lr_initial=1e-3, lr_final=1e-5, ema_alpha=0.05,
        lambda_phys=0.3, lambda_constitutive_direct=1.0, lambda_phys_off=0.1,
        lambda_bound=1.0,
        constitutive_optimizer="sgd", constitutive_lr=1e-2, constitutive_lr_final=1e-4, constitutive_momentum=0.0,
        constitutive_grad_clip=10.0,
        collocation_ratio=0.5, collocation_early_strain=0.05,
        collocation_early_frac=0.5, on_trajectory_resample_interval=0,
        off_trajectory_n_points=50, off_trajectory_resample_interval=0,
        log_interval=200, convergence_check_interval=200, seed=123,
    )


class TestZAFccPinnSmoke:

    @pytest.fixture(scope="class")
    def trained(self, tmp_path_factory):
        out = tmp_path_factory.mktemp("za_pinn")
        trainer = PINNTrainer(
            dataset=_make_dataset(), config=_tiny_config(),
            output_dir=out, device="cpu", seed=123,
            model=get_model("zerilli_armstrong_fcc"),
        )
        result = trainer.train()
        return trainer, result

    def test_layer_carries_six_fcc_params(self, trained):
        trainer, _ = trained
        assert trainer.parameter_layer.param_names == _FCC_NAMES
        assert tuple(trainer.parameter_layer.theta_min.shape) == (6,)

    def test_trainer_holds_resolved_model(self, trained):
        trainer, _ = trained
        assert trainer.model.key == "zerilli_armstrong_fcc"

    def test_produces_six_finite_params(self, trained):
        _, result = trained
        assert set(result.jc_params) == set(_FCC_NAMES)
        for name, value in result.jc_params.items():
            assert np.isfinite(value), name

    def test_params_stay_within_bounds(self, trained):
        _, result = trained
        for name in _FCC_NAMES:
            lo, hi = _BOUNDS[name]
            assert lo <= result.jc_params[name] <= hi, name
