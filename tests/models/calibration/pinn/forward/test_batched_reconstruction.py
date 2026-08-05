"""Tests for the batched dense-output reconstruction in the forward solver.

:func:`constitutive_predict` reconstructed stress with one single-point
NN query per dense-output sample — ``n_eval`` of them, 1000 by default.
Those points are all known before any of them are needed (they come out
of ``sol.sol(t_eval)``, already integrated), so the loop collapses to a
single batched forward pass with **no** change to the numbers.  It was
~12% of a solve.

The other three query sites stay single-point because they are genuinely
sequential: both ODE right-hand sides need each result to pick the next
adaptive step, and :func:`shpb_predict`'s reconstruction feeds
``edot_recon`` forward into the next iteration.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.network import SeparableNetwork  # noqa: E402
from dynamat.models.calibration.pinn.forward import solver as sv  # noqa: E402
from dynamat.models.calibration.pinn.forward.inputs import (  # noqa: E402
    MaterialProperties,
)
from dynamat.models.calibration.pinn.forward.solver import (  # noqa: E402
    _query_nn_batch,
    _query_nn_no_grad,
    constitutive_predict,
)


@pytest.fixture
def network():
    torch.manual_seed(1234)
    net = SeparableNetwork(branch_dims=(8, 8), coupling_dims=(8,),
                           activation="silu", output_activation="softplus")
    net.set_normalization(eps_range=(0.0, 0.5), edot_range=(1.0, 5000.0),
                          Tstar_range=(0.0, 0.5))
    return net.eval()


@pytest.fixture
def material():
    return MaterialProperties(
        density=7900.0, specific_heat=500.0, melting_point=1700.0,
        T_room=293.0, beta=0.9, elastic_modulus=193000.0,
    )


class TestQueryBatchMatchesSinglePoint:
    """The batched helper must agree with the single-point one exactly."""

    def test_agrees_pointwise(self, network):
        eps = np.array([1e-10, 0.01, 0.05, 0.2, 0.45])
        edot = np.array([1.0, 100.0, 1000.0, 3000.0, 5000.0])
        Tstar = np.array([0.0, 0.05, 0.1, 0.3, 0.49])

        batched = _query_nn_batch(network, eps, edot, Tstar, "cpu")
        singles = np.array([
            _query_nn_no_grad(network, float(e), float(d), float(t), "cpu")
            for e, d, t in zip(eps, edot, Tstar)
        ])
        np.testing.assert_allclose(batched, singles, rtol=1e-6, atol=1e-6)

    def test_returns_one_value_per_point(self, network):
        n = 37
        out = _query_nn_batch(
            network, np.full(n, 0.1), np.full(n, 1000.0), np.full(n, 0.1),
            "cpu",
        )
        assert out.shape == (n,)


class TestReconstructionUnchanged:
    """End-to-end: batching must not move the predicted trajectory."""

    def test_matches_the_per_point_loop(self, network, material, monkeypatch):
        kwargs = dict(strain_rate_profile=1000.0, material=material,
                      t_span=(0.0, 3e-4), n_eval=200, device="cpu")
        batched = constitutive_predict(network, **kwargs)

        # Force the old path: a batch helper that loops one point at a time.
        def one_at_a_time(net, eps, edot, Tstar, device):
            return np.array([
                _query_nn_no_grad(net, float(e), float(d), float(t), device)
                for e, d, t in zip(np.atleast_1d(eps), np.atleast_1d(edot),
                                   np.atleast_1d(Tstar))
            ])
        monkeypatch.setattr(sv, "_query_nn_batch", one_at_a_time)
        looped = constitutive_predict(network, **kwargs)

        np.testing.assert_allclose(batched.stress, looped.stress,
                                   rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(batched.strain, looped.strain)
        np.testing.assert_allclose(batched.T_star, looped.T_star)

    def test_elastic_cap_still_applied(self, network, material):
        """The cap is the reason the batch path needs elastic_cap_array."""
        res = constitutive_predict(
            network, 1000.0, material, (0.0, 3e-4), n_eval=200, device="cpu",
        )
        limit = material.elastic_modulus * np.maximum(res.strain, 0.0)
        assert np.all(res.stress <= limit + 1e-6)

    def test_no_cap_when_modulus_is_none(self, network, material):
        import dataclasses
        mat = dataclasses.replace(material, elastic_modulus=None)
        res = constitutive_predict(
            network, 1000.0, mat, (0.0, 3e-4), n_eval=100, device="cpu",
        )
        assert res.stress.shape == (100,)
        assert np.all(np.isfinite(res.stress))
