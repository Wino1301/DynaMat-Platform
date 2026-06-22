"""Tests for dynamat.models.constitutive — single-source JC equation + registry.

The ``constitutive`` package holds the Johnson-Cook flow-stress
equation once, with two backends (numpy + torch) that both consume a
name-keyed ``theta`` mapping, plus a key → :class:`ConstitutiveModel`
registry.  The two delegating consumers (``JC_fit.core.jc_model`` and
``JC_PINN.core.jc_layer``) are covered by their own test modules; here
we pin the contract of the shared layer itself.

Validates that:
- ``JC_PARAM_NAMES`` is the canonical ``("A", "B", "n", "C", "m")``.
- ``jc_stress_np`` reduces to ``A + B·eps^n`` at the reference state
  (``edot = edot_ref``, ``Tstar = 0``).
- ``jc_stress_np`` and ``jc_stress_torch`` agree to tight tolerance on
  a grid spanning strain / rate / temperature (the parity invariant
  that keeps PINN and Fit parameter values transferable).
- ``jc_stress_torch`` carries gradients back to a ``requires_grad``
  theta value.
- The registry resolves ``"johnson_cook"`` to ``JOHNSON_COOK``, lists
  it in ``available_models``, raises ``KeyError`` on an unknown key,
  and raises ``ValueError`` on duplicate registration.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.models.constitutive import (
    JC_PARAM_NAMES,
    JOHNSON_COOK,
    ConstitutiveModel,
    available_models,
    get_model,
    jc_stress_np,
    jc_stress_torch,
    register_model,
)

_THETA = {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}


# ============================================================================
# Parameter names
# ============================================================================

class TestParamNames:

    def test_is_canonical_ordering(self):
        assert JC_PARAM_NAMES == ("A", "B", "n", "C", "m")

    def test_model_param_names_match(self):
        assert JOHNSON_COOK.param_names == JC_PARAM_NAMES


# ============================================================================
# Numpy backend — reference state
# ============================================================================

class TestNumpyReferenceState:

    def test_reduces_to_hardening_law(self):
        # edot = edot_ref -> rate factor 1; Tstar = 0 -> thermal 1.
        eps = np.array([0.05, 0.1, 0.2])
        edot = np.ones_like(eps)
        Tstar = np.zeros_like(eps)
        out = jc_stress_np(_THETA, eps, edot, Tstar, edot_ref=1.0)
        expected = _THETA["A"] + _THETA["B"] * eps ** _THETA["n"]
        np.testing.assert_allclose(out, expected, rtol=1e-9)


# ============================================================================
# np <-> torch parity
# ============================================================================

class TestParity:

    def test_backends_agree_on_grid(self):
        torch = pytest.importorskip("torch")

        eps_ax = np.array([0.0, 1e-3, 0.05, 0.2, 0.5])
        edot_ax = np.array([1e-6, 1.0, 100.0, 5000.0])
        ts_ax = np.array([0.0, 0.25, 0.6, 1.0])
        grid = [
            (e, ed, t)
            for e in eps_ax for ed in edot_ax for t in ts_ax
        ]
        eps = np.array([g[0] for g in grid])
        edot = np.array([g[1] for g in grid])
        Tstar = np.array([g[2] for g in grid])

        edot_ref = 2000.0
        np_out = jc_stress_np(_THETA, eps, edot, Tstar, edot_ref)

        theta_t = {k: torch.tensor(float(v)) for k, v in _THETA.items()}
        torch_out = jc_stress_torch(
            theta_t,
            torch.tensor(eps),
            torch.tensor(edot),
            torch.tensor(Tstar),
            edot_ref,
        ).numpy()

        np.testing.assert_allclose(torch_out, np_out, rtol=1e-6, atol=1e-6)

    def test_torch_backend_is_differentiable(self):
        torch = pytest.importorskip("torch")

        theta_t = {
            k: torch.tensor(float(v), requires_grad=True)
            for k, v in _THETA.items()
        }
        eps = torch.tensor([0.1])
        edot = torch.tensor([1000.0])
        Tstar = torch.tensor([0.2])
        out = jc_stress_torch(theta_t, eps, edot, Tstar, edot_ref=1.0)
        out.sum().backward()
        # Stress depends on every parameter -> all grads populated.
        for name, t in theta_t.items():
            assert t.grad is not None, name


# ============================================================================
# Registry
# ============================================================================

class TestRegistry:

    def test_resolves_johnson_cook(self):
        assert get_model("johnson_cook") is JOHNSON_COOK

    def test_johnson_cook_listed(self):
        assert "johnson_cook" in available_models()

    def test_unknown_key_raises_keyerror(self):
        with pytest.raises(KeyError):
            get_model("zerilli_armstrong_fcc")

    def test_duplicate_registration_raises(self):
        dup = ConstitutiveModel(
            key="johnson_cook",
            family="johnson_cook",
            param_names=JC_PARAM_NAMES,
            display_name="dup",
            stress_np=jc_stress_np,
            stress_torch=jc_stress_torch,
        )
        with pytest.raises(ValueError):
            register_model(dup)
