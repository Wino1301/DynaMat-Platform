"""Tests for dynamat.models.constitutive.zerilli_armstrong — MAT_065 stress.

Pins the P4a flow-stress backends (FCC + BCC, numpy + torch) pinned from
``docs/mat_065_ref.pdf``:

    FCC: sigma = C1 + ( C2*eps**m * exp[(-C3 + C4*ln(edot*))*T] + C5 ) * mu
    BCC: sigma = C1 + C2*exp[(-C3 + C4*ln(edot*))*T] + ( C5*eps**n + C6 ) * mu

with edot* = |edot|/edot_ref, T = T_room + clip(Tstar,0,1)*(T_melt-T_room),
mu(T)/mu(293) = B1 + B2*T + B3*T**2.

Validates that:
- A hand-computed FCC single point matches ``za_stress_fcc_np`` to tight
  tolerance (pins the equation arithmetic + the absolute-T reconstruction).
- numpy and torch backends agree on a strain/rate/temperature grid for both
  branches (the parity invariant that keeps any FCC/BCC layer transferable).
- The torch backends carry gradients back to a ``requires_grad`` theta value.
- The mu ratio actually scales the thermal/hardening block (turning off the
  T-dependence via mu_coeffs=(1,0,0) is distinguishable from a T-dependent one).
- BCC's bare thermal term is NOT mu-scaled (the documented branch asymmetry).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dynamat.models.constitutive import (
    ZERILLI_ARMSTRONG_BCC,
    ZERILLI_ARMSTRONG_FCC,
    ModelContext,
    za_stress_bcc_np,
    za_stress_bcc_torch,
    za_stress_fcc_np,
    za_stress_fcc_torch,
)

_FCC_THETA = {"C1": 120.0, "C2": 800.0, "C3": 0.003, "C4": 4e-4, "C5": 60.0, "m": 0.4}
_BCC_THETA = {
    "C1": 150.0, "C2": 500.0, "C3": 0.004, "C4": 3e-4,
    "C5": 900.0, "C6": 40.0, "n": 0.5,
}
_MU = (0.95, 3e-4, -2e-7)  # B1, B2, B3 — a genuinely T-dependent shear modulus
_T_ROOM = 293.0
_T_MELT = 1000.0


# ============================================================================
# Equation arithmetic — hand-computed reference point
# ============================================================================

class TestFCCReferencePoint:

    def test_hand_computed_single_point(self):
        theta = {"C1": 100.0, "C2": 50.0, "C3": 0.001, "C4": 0.0001,
                 "C5": 20.0, "m": 0.5}
        eps = np.array([0.04])      # eps**0.5 = 0.2
        edot = np.array([1000.0])   # edot_ref 1.0 -> edot* = 1000
        Tstar = np.array([0.0])     # T = T_room = 293 K
        out = za_stress_fcc_np(
            theta, eps, edot, Tstar,
            ModelContext(edot_ref=1.0, T_room=293.0, T_melt=900.0,
                         mu_coeffs=(1.0, 0.0, 0.0)),
        )
        expo = (-0.001 + 0.0001 * math.log(1000.0)) * 293.0
        expected = 100.0 + (50.0 * 0.2 * math.exp(expo) + 20.0)
        assert out[0] == pytest.approx(expected, rel=1e-9)


# ============================================================================
# numpy <-> torch parity
# ============================================================================

class TestParity:

    @staticmethod
    def _grid():
        rng = np.random.default_rng(0)
        eps = rng.uniform(0.0, 0.4, 60)
        edot = rng.uniform(1e2, 1e4, 60)
        Tstar = rng.uniform(0.0, 1.0, 60)
        return eps, edot, Tstar

    def _check(self, theta, f_np, f_torch):
        torch = pytest.importorskip("torch")
        eps, edot, Tstar = self._grid()
        ctx = ModelContext(edot_ref=1.0, T_room=_T_ROOM, T_melt=_T_MELT,
                           mu_coeffs=_MU)
        np_out = f_np(theta, eps, edot, Tstar, ctx)
        theta_t = {k: torch.tensor(float(v), dtype=torch.float64)
                   for k, v in theta.items()}
        torch_out = f_torch(
            theta_t, torch.tensor(eps), torch.tensor(edot), torch.tensor(Tstar),
            ctx,
        ).numpy()
        np.testing.assert_allclose(torch_out, np_out, rtol=1e-9, atol=1e-9)

    def test_fcc_backends_agree(self):
        self._check(_FCC_THETA, za_stress_fcc_np, za_stress_fcc_torch)

    def test_bcc_backends_agree(self):
        self._check(_BCC_THETA, za_stress_bcc_np, za_stress_bcc_torch)


# ============================================================================
# Differentiability
# ============================================================================

class TestDifferentiable:

    def _check(self, theta, f_torch):
        torch = pytest.importorskip("torch")
        theta_t = {k: torch.tensor(float(v), requires_grad=True)
                   for k, v in theta.items()}
        out = f_torch(
            theta_t, torch.tensor([0.1]), torch.tensor([1000.0]),
            torch.tensor([0.3]),
            ModelContext(edot_ref=1.0, T_room=_T_ROOM, T_melt=_T_MELT,
                         mu_coeffs=_MU),
        )
        out.sum().backward()
        for name, t in theta_t.items():
            assert t.grad is not None, name

    def test_fcc_differentiable(self):
        self._check(_FCC_THETA, za_stress_fcc_torch)

    def test_bcc_differentiable(self):
        self._check(_BCC_THETA, za_stress_bcc_torch)


# ============================================================================
# Branch structure / mu-ratio behaviour
# ============================================================================

class TestBranchStructure:

    def test_mu_ratio_scales_when_temperature_dependent(self):
        # A non-trivial (B2, B3) at elevated T changes the stress vs the
        # temperature-independent default — the mu ratio is wired in.
        eps = np.array([0.1]); edot = np.array([2000.0]); Tstar = np.array([0.5])
        flat = za_stress_fcc_np(_FCC_THETA, eps, edot, Tstar,
                                ModelContext(T_melt=_T_MELT, mu_coeffs=(1.0, 0.0, 0.0)))
        tdep = za_stress_fcc_np(_FCC_THETA, eps, edot, Tstar,
                                ModelContext(T_melt=_T_MELT, mu_coeffs=_MU))
        assert not np.isclose(flat[0], tdep[0])

    def test_bcc_bare_thermal_term_is_not_mu_scaled(self):
        # Documented branch asymmetry: in BCC, mu scales only the
        # (C5*eps**n + C6) hardening block, not the bare C2*exp(...) term.
        # Zero the hardening block (C5=C6=0) and mu must drop out entirely.
        theta = dict(_BCC_THETA, C5=0.0, C6=0.0)
        eps = np.array([0.2]); edot = np.array([3000.0]); Tstar = np.array([0.4])
        a = za_stress_bcc_np(theta, eps, edot, Tstar,
                             ModelContext(T_melt=_T_MELT, mu_coeffs=(1.0, 0.0, 0.0)))
        b = za_stress_bcc_np(theta, eps, edot, Tstar,
                             ModelContext(T_melt=_T_MELT, mu_coeffs=_MU))
        np.testing.assert_allclose(a, b, rtol=1e-12)

    def test_descriptor_stress_backends_wired(self):
        assert ZERILLI_ARMSTRONG_FCC.stress_np is za_stress_fcc_np
        assert ZERILLI_ARMSTRONG_FCC.stress_torch is za_stress_fcc_torch
        assert ZERILLI_ARMSTRONG_BCC.stress_np is za_stress_bcc_np
        assert ZERILLI_ARMSTRONG_BCC.stress_torch is za_stress_bcc_torch

    def test_descriptor_deck_and_activity_vocab(self):
        # ZA has no native LS-DYNA tabulated card (analytic MAT_065 only),
        # so tabulated_card is None — the wizard writes a surrogate, not a
        # MAT_224 instance.  Activity/ensemble classes are the ZA siblings.
        for m in (ZERILLI_ARMSTRONG_FCC, ZERILLI_ARMSTRONG_BCC):
            assert m.tabulated_card is None
            assert m.activity_class == "dyn:ZACalibrationActivity"
            assert m.ensemble_activity_class == "dyn:ZAEnsembleCalibrationActivity"
            assert m.ensemble_card_class == "dyn:ZAEnsembleParameterCard"
            assert m.bounds_link_prop == "dyn:usedZABounds"

    def test_analytic_stress_column(self):
        # Both ZA variants emit the sigma_za series (dyn:ZAPredictedStress).
        assert ZERILLI_ARMSTRONG_FCC.stress_column == "sigma_za"
        assert ZERILLI_ARMSTRONG_BCC.stress_column == "sigma_za"

    def test_requires_t_melt(self):
        # ZA reconstructs absolute T, so a context without T_melt (the
        # DEFAULT_CONTEXT) raises rather than producing a silent NaN.
        eps = np.array([0.1]); edot = np.array([1000.0]); Tstar = np.array([0.3])
        with pytest.raises(ValueError, match="T_melt"):
            za_stress_fcc_np(_FCC_THETA, eps, edot, Tstar, ModelContext())
