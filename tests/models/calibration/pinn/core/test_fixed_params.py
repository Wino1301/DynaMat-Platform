"""Tests for the model-agnostic fixed-parameter mechanism.

``TrainingConfig.fixed_params`` / ``ParameterLayer.set_fixed_params``
hold a user-chosen subset of constitutive parameters at exact physical
values for the whole run: the forward pass substitutes the stored value
via ``torch.where`` and a gradient hook zeroes the fixed δ components,
so no loss — stress path or bound penalty — can move them.

Validates that:
- Fixed values are exact in ``get_params`` and in the stress forward.
- No gradient reaches fixed δ entries (stress loss + full-δ bound
  penalty); free entries still receive gradient.
- Unknown names and out-of-bounds values raise ``ValueError``.
- ``parse_fixed_params`` / ``format_fixed_params`` round-trip.
- A trained run leaves the fixed parameter untouched while the free
  ones move, and both checkpoint paths (``load_constitutive_model``,
  ``PINNTrainer.from_checkpoint``) restore the fixed set exactly.
- ``HessianUncertainty`` excludes fixed parameters: SE 0, flag
  ``"fixed"``, free-subspace statistics finite.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.assessment.uncertainty import (  # noqa: E402
    HessianUncertainty,
)
from dynamat.models.calibration.pinn.core.config import (  # noqa: E402
    TrainingConfig,
    format_fixed_params,
    parse_fixed_params,
)
from dynamat.models.calibration.pinn.core.losses import (  # noqa: E402
    compute_bound_penalty,
)
from dynamat.models.calibration.pinn.core.parameter_layer import (  # noqa: E402
    ParameterLayer,
)
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.calibration.pinn.forward.checkpoint import (  # noqa: E402
    load_constitutive_model,
)
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)

_BOUNDS = {
    "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
    "C": (0.001, 0.1), "m": (0.5, 2.0),
}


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


def _make_dataset(edot_ref: float = 2000.0) -> CalibrationDataset:
    return CalibrationDataset(
        material_uri="dyn:TestMaterial", material_name="TestMaterial",
        tests=[_make_test(500.0, 0), _make_test(3000.0, 1)],
        manifest=[],
        density=2700.0, specific_heat=896.0,
        melting_point=933.0, T_room=293.0,
        jc_bounds=ParameterBounds(bounds=dict(_BOUNDS)), edot_ref=edot_ref,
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


class TestParameterLayerFixed:

    def test_fixed_value_is_exact(self):
        """Exact at the layer's float32 storage precision (all buffers
        are float32); a float32-representable value round-trips
        bit-for-bit, an arbitrary one lands on its float32 neighbour
        once and never drifts."""
        layer = ParameterLayer(_BOUNDS, fixed_params={"A": 317.31})
        assert layer.get_params()["A"] == float(np.float32(317.31))
        assert layer.fixed_params == {"A": 317.31}
        assert layer.free_delta.shape == (4,)

    def test_forward_uses_fixed_value(self):
        """All-fixed layer: forward equals the JC equation at those θ."""
        theta = {"A": 300.0, "B": 400.0, "n": 0.3, "C": 0.02, "m": 1.0}
        layer = ParameterLayer(_BOUNDS, fixed_params=theta)
        eps = torch.linspace(0.01, 0.3, 15)
        edot = torch.full((15,), 1000.0)
        ts = torch.linspace(0.0, 0.07, 15)
        with torch.no_grad():
            got = layer(eps, edot, ts)
            expected = layer.model.stress_torch(
                {k: torch.tensor(v) for k, v in theta.items()},
                eps, edot, ts, layer.ctx,
            )
        assert torch.allclose(got, expected, atol=1e-5)

    def test_no_gradient_reaches_fixed_entries(self):
        """Stress loss + full-δ bound penalty: fixed δ grad is exactly 0.

        A is fixed at 110 — sigmoid position 0.025, *outside* the
        default (0.10, 0.90) corridor — so the full-δ bound penalty
        actively pushes on its δ component and only the gradient hook
        keeps it at zero (the ``torch.where`` substitution alone blocks
        the stress path, not the penalty path).
        """
        layer = ParameterLayer(_BOUNDS, fixed_params={"A": 110.0, "m": 1.0})
        eps = torch.linspace(0.01, 0.3, 15)
        edot = torch.full((15,), 1000.0)
        ts = torch.linspace(0.0, 0.07, 15)
        loss = layer(eps, edot, ts).mean() + compute_bound_penalty(layer.delta)
        loss.backward()
        grad = layer.delta.grad
        assert grad is not None
        assert grad[0].item() == 0.0          # A fixed
        assert grad[4].item() == 0.0          # m fixed
        assert any(grad[i].item() != 0.0 for i in (1, 2, 3))  # B, n, C free

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="not a parameter"):
            ParameterLayer(_BOUNDS, fixed_params={"Q": 1.0})

    def test_out_of_bounds_value_raises(self):
        with pytest.raises(ValueError, match="outside bounds"):
            ParameterLayer(_BOUNDS, fixed_params={"A": 700.0})

    def test_clearing_fixed_params_restores_training(self):
        layer = ParameterLayer(_BOUNDS, fixed_params={"A": 300.0})
        layer.set_fixed_params(None)
        assert layer.fixed_params == {}
        assert layer.free_delta.shape == (5,)
        eps = torch.linspace(0.01, 0.3, 5)
        loss = layer(eps, torch.full((5,), 1000.0), torch.zeros(5)).mean()
        loss.backward()
        assert layer.delta.grad[0].item() != 0.0


class TestConfigAndSerialization:

    def test_parse_format_roundtrip(self):
        fixed = {"A": 575.0, "m": 1.0}
        assert parse_fixed_params(format_fixed_params(fixed)) == fixed

    def test_parse_tolerates_gui_input(self):
        assert parse_fixed_params(" A = 575, m=1 ") == {"A": 575.0, "m": 1.0}

    def test_parse_empty_and_none_sentinel(self):
        assert parse_fixed_params("") is None
        assert parse_fixed_params("  ") is None
        assert parse_fixed_params("none") is None
        assert parse_fixed_params(None) is None
        assert format_fixed_params(None) == ""

    def test_parse_malformed_raises(self):
        with pytest.raises(ValueError):
            parse_fixed_params("A:575")
        with pytest.raises(ValueError):
            parse_fixed_params("A=abc")

    def test_config_validates_fixed_params(self):
        with pytest.raises(ValueError, match="not numeric"):
            _make_config(fixed_params={"A": "high"})
        with pytest.raises(ValueError, match="finite"):
            _make_config(fixed_params={"A": float("nan")})
        cfg = _make_config(fixed_params={"A": 300.0})
        assert cfg.fixed_params == {"A": 300.0}


class TestTrainedFixed:

    @pytest.fixture(scope="class")
    def trained(self, tmp_path_factory):
        trainer = PINNTrainer(
            _make_dataset(), _make_config(fixed_params={"A": 300.0}),
            output_dir=tmp_path_factory.mktemp("fixed"),
        )
        trainer.train()
        return trainer

    def test_fixed_param_never_moves(self, trained):
        assert trained.parameter_layer.get_params()["A"] == pytest.approx(
            300.0, abs=0.0,
        )

    def test_free_params_still_train(self, trained):
        raw = trained.parameter_layer.get_raw()
        # Midpoint init is δ=0; any free parameter that stayed exactly 0
        # over 40 epochs of nonzero LR would mean no gradient flowed.
        assert any(raw[p] != 0.0 for p in ("B", "n", "C"))

    def test_checkpoint_roundtrip_forward_loader(self, trained):
        path = trained.output_dir / "checkpoint_final.pt"
        _network, layer = load_constitutive_model(path)
        assert layer.fixed_params == {"A": 300.0}
        assert layer.get_params()["A"] == pytest.approx(300.0, abs=0.0)
        assert layer.get_params() == pytest.approx(
            trained.parameter_layer.get_params(),
        )

    def test_checkpoint_roundtrip_warm_start(self, trained, tmp_path):
        path = trained.output_dir / "checkpoint_final.pt"
        trainer2 = PINNTrainer.from_checkpoint(path, _make_dataset())
        assert trainer2.parameter_layer.fixed_params == {"A": 300.0}
        assert trainer2.parameter_layer.get_params()["A"] == pytest.approx(
            300.0, abs=0.0,
        )

    def test_uncertainty_reports_fixed(self, trained):
        td = trained.dataset.tests[0]
        eps = torch.tensor(td.strain, dtype=torch.float32)
        edot = torch.tensor(td.strain_rate, dtype=torch.float32)
        ts = torch.tensor(td.T_star, dtype=torch.float32)
        obs = torch.tensor(td.stress, dtype=torch.float32)
        result = HessianUncertainty(trained.parameter_layer).compute(
            eps, edot, ts, sigma_obs=obs,
        )
        assert not result.get("failed", False)
        assert result["standard_errors"]["A"] == 0.0
        assert result["identifiability_flags"]["A"] == "fixed"
        for name in ("B", "n", "C", "m"):
            assert np.isfinite(result["standard_errors"][name])
            assert result["identifiability_flags"][name] != "fixed"
        assert result["covariance_matrix"].shape == (5, 5)
        assert np.all(result["covariance_matrix"][0, :] == 0.0)
        assert result["correlation_matrix"][0, 0] == 1.0
