"""Tests for dynamat.models.calibration.pinn.assessment.uncertainty.

Gauss-Newton Hessian uncertainty for the PINN's bounded parameters.
This is the PINN half of the cross-method comparison whose Fit
counterpart is ``fit.assessment.uncertainty``; both feed
``qudt:standardUncertainty`` and the identifiability flags, so the two
have to agree on what a standard error means.

Tests build a real ``ParameterLayer`` over synthetic data rather than
stubbing the Jacobian — the whole point of the module is the autograd
path through the sigmoid bound transform, and a stub would exercise
none of it.

Validates that:
- ``compute`` returns every documented ``UncertaintyResult`` key, sized
  to the active model's parameter set.
- **Covariance scaling matches the textbook NLS estimator**
  ``Cov = SSR/(N - p) · (JᵀJ)⁻¹``.  ``H_GN`` is the Hessian of the
  *mean* loss, so routing that estimator through it carries a factor 2
  (``s² = 2·L*/(N - p)``); dropping it understates every SE by √2.
- Subsampling above ``MAX_HESSIAN_PTS`` leaves the SE statistically
  unchanged — ``H`` is a mean Hessian, so it estimates full-data
  curvature from a subsample with no rescaling.
- ``profile_loss`` is evaluated on the full input even when the
  Jacobian was subsampled.
- The δ→θ chain rule ``SE_θ = SE_δ · |(θ_max - θ_min)·σ(δ)(1 - σ(δ))|``
  is applied, so a parameter pinned near a bound reports a small
  θ-space SE.
- The correlation matrix has an exactly-unit diagonal and is invariant
  to the variance scale (it depends only on ``H``), so the
  identifiability flags cannot move when ``s²`` does.
- Identifiability flags: ``"unidentifiable"`` above the 0.95
  correlation threshold, ``"prior_dominated"`` outside the sigmoid
  corridor, else ``"identified"``; the corridor is caller-threaded and
  ``identifiability_flag_m`` aliases the ``m`` entry.
- Rank deficiency surfaces as large-but-finite SE (the ridge), never as
  zeros — the documented anti-``pinv`` property.
- Fail-soft contract: empty input and a NaN-producing Jacobian both
  return ``_empty_result`` with the full key set plus ``failed`` /
  ``failure_reason``, and never raise.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.constitutive import ModelContext, get_model  # noqa: E402
from dynamat.models.calibration.pinn.assessment.uncertainty import (  # noqa: E402
    HessianUncertainty,
)
from dynamat.models.calibration.pinn.core.parameter_layer import (  # noqa: E402
    ParameterLayer,
)

JC_BOUNDS = {
    "A": (200.0, 600.0), "B": (400.0, 1600.0), "n": (0.1, 0.9),
    "C": (0.0, 0.12), "m": (0.5, 1.5),
}
JC_INIT = {"A": 400.0, "B": 900.0, "n": 0.4, "C": 0.02, "m": 1.0}
EDOT_REF = 2000.0
NOISE_MPA = 12.0


def _make_layer(bounds=None, init=None, edot_ref=EDOT_REF):
    return ParameterLayer(
        bounds or JC_BOUNDS, edot_ref=edot_ref, init_params=init or JC_INIT,
    )


def _make_inputs(n, seed=0, tstar_max=0.08):
    """Synthetic campaign-shaped inputs: strain, log-uniform rate, low T*."""
    g = torch.Generator().manual_seed(seed)
    eps = torch.rand(n, generator=g) * 0.35 + 0.01
    log_lo, log_hi = np.log(500.0), np.log(2500.0)
    edot = torch.exp(torch.rand(n, generator=g) * (log_hi - log_lo) + log_lo)
    Tstar = torch.rand(n, generator=g) * tstar_max
    return eps, edot, Tstar


def _make_observations(layer, eps, edot, Tstar, noise=NOISE_MPA, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        clean = layer(eps, edot, Tstar)
    return clean + noise * torch.randn(len(eps), generator=g)


def _textbook_se(layer, eps, edot, Tstar, sigma_obs):
    """SE from the textbook NLS estimator, on the module's own Jacobian.

    ``Cov = s²·(JᵀJ)⁻¹`` with ``s² = SSR/(N - p)``, then chain-ruled into
    θ-space.  Deliberately re-derived here rather than reusing the
    module's intermediate values — this is the independent oracle the
    scaling test compares against.
    """
    names = list(layer.param_names)
    theta_min = layer.theta_min.double()
    theta_max = layer.theta_max.double()
    eps_d = torch.clamp(eps, min=1e-6).double()
    edot_d = torch.clamp(torch.abs(edot), min=1e-3).double()
    Ts_d = torch.clamp(Tstar, min=1e-6, max=1.0 - 1e-7).double()
    delta = layer.delta.data.double().clone().requires_grad_(True)

    def predict(d):
        tv = theta_min + (theta_max - theta_min) * torch.sigmoid(d)
        theta = {nm: tv[i] for i, nm in enumerate(names)}
        return layer.model.stress_torch(theta, eps_d, edot_d, Ts_d, layer.ctx)

    J = torch.autograd.functional.jacobian(predict, delta).detach().numpy()
    with torch.no_grad():
        resid = (sigma_obs.double() - predict(delta).detach()).numpy()

    p = len(names)
    s2 = float(np.sum(resid ** 2)) / (len(eps) - p)
    cov = s2 * np.linalg.inv(J.T @ J)

    sig = torch.sigmoid(layer.delta).detach().numpy()
    chain = (layer.theta_max.numpy() - layer.theta_min.numpy()) * sig * (1.0 - sig)
    return np.sqrt(np.diag(cov)) * np.abs(chain)


# ============================================================================
# Result shape
# ============================================================================

class TestResultShape:

    def test_all_documented_keys_present(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(2000)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar, sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        for key in ("standard_errors", "covariance_matrix", "correlation_matrix",
                    "hessian_rank", "hessian_eigvals", "profile_loss",
                    "identifiability_flags", "identifiability_flag_m"):
            assert key in res

    def test_matrices_sized_to_parameter_set(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(1500)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar, sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        p = len(layer.param_names)
        assert res["covariance_matrix"].shape == (p, p)
        assert res["correlation_matrix"].shape == (p, p)
        assert set(res["standard_errors"]) == set(layer.param_names)
        assert len(res["hessian_eigvals"]) == p

    def test_eigenvalues_ascending_and_psd(self):
        # J^T J is PSD by construction — the whole reason Gauss-Newton is
        # used instead of the true second derivative.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(1500)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar, sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        eig = res["hessian_eigvals"]
        assert eig == sorted(eig)
        assert min(eig) >= -1e-9

    def test_standard_errors_finite_and_positive(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(2000)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar, sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        for name, se in res["standard_errors"].items():
            assert np.isfinite(se), name
            assert se > 0.0, name


# ============================================================================
# Covariance scaling
# ============================================================================

class TestCovarianceScaling:
    """The estimator must be the textbook NLS one, not half of it.

    ``H_GN = (2/N)·JᵀJ`` is the Hessian of the *mean* loss and ``L*`` is
    likewise a mean, so ``Cov = s²·H⁻¹`` needs ``s² = 2·L*/(N - p)`` to
    reproduce ``SSR/(N - p)·(JᵀJ)⁻¹``.  Using ``L*/(N - p)`` yields
    exactly half the variance and understates every SE by √2 — invisible
    without an independent oracle, which is what these tests supply.
    """

    def test_matches_textbook_nls_estimator(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(4000)
        sigma_obs = _make_observations(layer, eps, edot, Tstar)
        res = HessianUncertainty(layer).compute(eps, edot, Tstar, sigma_obs=sigma_obs)
        expected = _textbook_se(layer, eps, edot, Tstar, sigma_obs)
        for i, name in enumerate(layer.param_names):
            assert res["standard_errors"][name] == pytest.approx(
                expected[i], rel=1e-6,
            ), name

    def test_recovers_the_known_noise_scale(self):
        # With Gaussian noise of known sd, s² estimates the noise variance.
        # Pins the absolute scale, not just agreement with the oracle.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(6000, seed=3)
        sigma_obs = _make_observations(layer, eps, edot, Tstar, noise=NOISE_MPA)
        res = HessianUncertainty(layer).compute(eps, edot, Tstar, sigma_obs=sigma_obs)
        # profile_loss is the mean squared residual -> the noise variance.
        assert res["profile_loss"] == pytest.approx(NOISE_MPA ** 2, rel=0.10)

    def test_se_scales_linearly_with_noise(self):
        # Doubling the residual scale doubles every SE: s² is quadratic in
        # the residual and SE takes its square root.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(3000, seed=5)
        hu = HessianUncertainty(layer)
        base = hu.compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar, noise=10.0, seed=9),
        )
        doubled = hu.compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar, noise=20.0, seed=9),
        )
        for name in layer.param_names:
            ratio = doubled["standard_errors"][name] / base["standard_errors"][name]
            assert ratio == pytest.approx(2.0, rel=0.05), name


# ============================================================================
# Subsampling
# ============================================================================

class TestSubsampling:

    def test_profile_loss_uses_full_input(self, monkeypatch):
        # Documented: the Jacobian subsamples, the profile loss does not.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(3000, seed=11)
        sigma_obs = _make_observations(layer, eps, edot, Tstar)
        hu = HessianUncertainty(layer)
        monkeypatch.setattr(HessianUncertainty, "MAX_HESSIAN_PTS", 500)
        res = hu.compute(eps, edot, Tstar, sigma_obs=sigma_obs)

        with torch.no_grad():
            expected = torch.mean(
                (sigma_obs - layer(eps, edot, Tstar)) ** 2
            ).item()
        assert res["profile_loss"] == pytest.approx(expected, rel=1e-9)

    def test_subsampled_se_matches_full_data_se(self, monkeypatch):
        # H is a MEAN Hessian, so a subsample estimates full-data curvature
        # with no rescaling.  If a stray N_h factor were introduced these
        # would differ by orders of magnitude, not percent.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(8000, seed=13)
        sigma_obs = _make_observations(layer, eps, edot, Tstar)
        hu = HessianUncertainty(layer)

        full = hu.compute(eps, edot, Tstar, sigma_obs=sigma_obs)
        monkeypatch.setattr(HessianUncertainty, "MAX_HESSIAN_PTS", 2000)
        sub = hu.compute(eps, edot, Tstar, sigma_obs=sigma_obs)

        for name in layer.param_names:
            assert sub["standard_errors"][name] == pytest.approx(
                full["standard_errors"][name], rel=0.05,
            ), name


# ============================================================================
# delta -> theta chain rule
# ============================================================================

class TestChainRule:

    def test_se_theta_is_se_delta_times_sigmoid_derivative(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(2500, seed=17)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        sig = torch.sigmoid(layer.delta).detach().numpy()
        span = layer.theta_max.numpy() - layer.theta_min.numpy()
        chain = span * sig * (1.0 - sig)
        se_delta = np.sqrt(np.diag(res["covariance_matrix"]))
        for i, name in enumerate(layer.param_names):
            assert res["standard_errors"][name] == pytest.approx(
                se_delta[i] * abs(chain[i]), rel=1e-9,
            ), name

    def test_bound_transform_does_not_manufacture_precision(self):
        # The sigmoid derivative collapses near a corridor edge, which
        # looks like it should shrink a pinned parameter's theta-space SE.
        # It does not, and that matters: the SAME sigma(delta)(1-sigma(delta))
        # factor sits inside the Jacobian, so the delta-space curvature
        # falls by exactly the amount the chain rule multiplies back.  For
        # a parameter the model is linear in (A), SE_theta is therefore
        # invariant to where delta sits.  A small SE on a pinned parameter
        # is neither manufactured by the transform nor hidden by it.
        centred = _make_layer()
        pinned = _make_layer()
        with torch.no_grad():
            pinned.delta[0] = 4.0          # sigmoid ~ 0.982, near the wall

        eps, edot, Tstar = _make_inputs(2500, seed=19)
        res_c = HessianUncertainty(centred).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(centred, eps, edot, Tstar),
        )
        res_p = HessianUncertainty(pinned).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(pinned, eps, edot, Tstar),
        )
        sig_c = float(torch.sigmoid(centred.delta[0]))
        sig_p = float(torch.sigmoid(pinned.delta[0]))
        chain_c = sig_c * (1 - sig_c)
        chain_p = sig_p * (1 - sig_p)
        # The chain factor really does collapse by better than 10x ...
        assert chain_p < 0.1 * chain_c
        # ... while the reported theta-space SE barely moves.
        assert res_p["standard_errors"]["A"] == pytest.approx(
            res_c["standard_errors"]["A"], rel=0.02,
        )
        # The cancellation lives in the delta-space SE, which grows by
        # very nearly the reciprocal of the chain-factor ratio.
        se_delta_c = np.sqrt(np.diag(res_c["covariance_matrix"]))[0]
        se_delta_p = np.sqrt(np.diag(res_p["covariance_matrix"]))[0]
        assert se_delta_p / se_delta_c == pytest.approx(chain_c / chain_p, rel=0.05)


# ============================================================================
# Correlation matrix
# ============================================================================

class TestCorrelationMatrix:

    def test_diagonal_is_exactly_one(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(2000, seed=23)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        R = res["correlation_matrix"]
        assert np.allclose(np.diag(R), 1.0, atol=0.0)

    def test_symmetric_and_bounded(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(2000, seed=29)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        R = res["correlation_matrix"]
        assert np.allclose(R, R.T, atol=1e-10)
        assert np.all(np.abs(R) <= 1.0 + 1e-9)

    def test_invariant_to_the_variance_scale(self):
        # R = Cov / outer(sqrt(diag), sqrt(diag)) cancels any scalar
        # multiplying Cov, so changing the residual scale must not move a
        # single correlation — and therefore cannot move a flag.  This is
        # what makes the identifiability verdict independent of s².
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(3000, seed=31)
        hu = HessianUncertainty(layer)
        quiet = hu.compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar, noise=2.0, seed=41),
        )
        loud = hu.compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar, noise=40.0, seed=41),
        )
        assert np.allclose(
            quiet["correlation_matrix"], loud["correlation_matrix"], atol=1e-9,
        )
        assert quiet["identifiability_flags"] == loud["identifiability_flags"]


# ============================================================================
# Identifiability flags
# ============================================================================

class TestIdentifiabilityFlags:

    def test_one_flag_per_parameter_and_m_alias(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(2000, seed=37)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        assert set(res["identifiability_flags"]) == set(layer.param_names)
        assert res["identifiability_flag_m"] == res["identifiability_flags"]["m"]

    def test_pinned_parameter_flagged_prior_dominated(self):
        # sigmoid(delta) outside the corridor -> the bound set the value,
        # not the data.
        layer = _make_layer()
        with torch.no_grad():
            layer.delta[3] = 3.0           # sigmoid ~ 0.953 > 0.90
        eps, edot, Tstar = _make_inputs(2000, seed=43)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        assert res["identifiability_flags"]["C"] in (
            "prior_dominated", "unidentifiable",
        )

    def test_corridor_is_caller_threaded(self):
        # The ensemble runner passes cfg.sigmoid_corridor so this flag
        # agrees with the convergence-healthy check.  Deliberately framed
        # over the whole flag set rather than one parameter: correlation
        # outranks the corridor (see the precedence test below), so a
        # single named parameter may already be unidentifiable.
        layer = _make_layer()
        with torch.no_grad():
            layer.delta[0] = 1.0           # sigmoid ~ 0.731
        eps, edot, Tstar = _make_inputs(2000, seed=47)
        hu = HessianUncertainty(layer)
        sigma_obs = _make_observations(layer, eps, edot, Tstar)

        # Derive the "everything outside" band from the layer rather than
        # hardcoding one: a midpoint-initialised parameter sits at exactly
        # sigmoid = 0.5, so any hand-picked narrow band risks containing it.
        sig = torch.sigmoid(layer.delta).detach().numpy()
        low = float(sig.max()) + 0.01
        assert low < 0.99, "fixture pinned a parameter too close to the wall"

        everything_inside = hu.compute(
            eps, edot, Tstar, sigma_obs=sigma_obs, sigmoid_corridor=(0.0, 1.0),
        )["identifiability_flags"]
        everything_outside = hu.compute(
            eps, edot, Tstar, sigma_obs=sigma_obs, sigmoid_corridor=(low, low + 0.01),
        )["identifiability_flags"]

        assert "prior_dominated" not in everything_inside.values()
        # Whatever the correlation test did not already claim is now pinned.
        survivors = {n for n, f in everything_inside.items() if f == "identified"}
        assert survivors, "fixture produced no correlation-clean parameter"
        for name in survivors:
            assert everything_outside[name] == "prior_dominated", name

    def test_correlation_outranks_the_corridor(self):
        # Precedence in _per_param_flags: a parameter that is both
        # collinear and pinned reports "unidentifiable".  Pinned tells you
        # the prior set the value; collinear tells you the data could not
        # have set it however the prior were placed, which is the stronger
        # statement.
        from dynamat.models.calibration.pinn.assessment.uncertainty import (
            _per_param_flags,
        )
        R = np.array([[1.0, 0.99], [0.99, 1.0]])
        sig = np.array([0.98, 0.98])       # both outside a (0.1, 0.9) corridor
        flags = _per_param_flags(
            R, sig, ["A", "B"],
            corr_threshold=0.95, corridor_low=0.10, corridor_high=0.90,
        )
        assert flags == {"A": "unidentifiable", "B": "unidentifiable"}

    def test_flag_tiers_on_a_clean_correlation_matrix(self):
        from dynamat.models.calibration.pinn.assessment.uncertainty import (
            _per_param_flags,
        )
        R = np.eye(3)
        flags = _per_param_flags(
            R, np.array([0.5, 0.05, 0.95]), ["A", "B", "n"],
            corr_threshold=0.95, corridor_low=0.10, corridor_high=0.90,
        )
        assert flags == {
            "A": "identified",          # centred
            "B": "prior_dominated",     # below the corridor
            "n": "prior_dominated",     # above the corridor
        }

    def test_default_corridor_matches_training_config(self):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        assert (HessianUncertainty.DEFAULT_SIGMOID_CORRIDOR
                == tuple(TrainingConfig().sigmoid_corridor))


# ============================================================================
# Rank deficiency + ridge
# ============================================================================

class TestRankAndRidge:

    def test_flat_temperature_makes_m_unidentifiable_not_zero(self):
        # T* ~ 0 across every point: the (1 - T*^m) factor carries almost
        # no information about m.  The documented contract is that this
        # surfaces as a LARGE SE (ridge) rather than a zero (pinv).
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(3000, seed=53, tstar_max=1e-5)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        se_m = res["standard_errors"]["m"]
        assert se_m > 0.0
        assert np.isfinite(se_m)
        # m's SE dwarfs the well-constrained hardening parameters'.
        assert se_m > 100.0 * res["standard_errors"]["n"]

    def test_rank_reported_against_the_ridge_tolerance(self):
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(3000, seed=59, tstar_max=1e-5)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        p = len(layer.param_names)
        assert 0 <= res["hessian_rank"] <= p
        eig = np.asarray(res["hessian_eigvals"])
        ridge = HessianUncertainty.RIDGE_RCOND * eig[-1]
        assert res["hessian_rank"] == int(np.sum(eig > ridge))


# ============================================================================
# Fail-soft contract
# ============================================================================

class TestFailSoft:

    def test_empty_input_returns_empty_result(self):
        layer = _make_layer()
        empty = torch.empty(0)
        res = HessianUncertainty(layer).compute(empty, empty, empty)
        assert res["failed"] is True
        assert res["failure_reason"] == "empty_input"

    def test_nan_input_routes_to_empty_result_without_raising(self):
        # NaN survives the clamps into the Jacobian; the documented
        # contract is a NaN-filled result, never an exception.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(500, seed=61)
        eps = eps.clone()
        eps[0] = float("nan")
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=torch.zeros(len(eps)),
        )
        assert res["failed"] is True
        assert res["failure_reason"] == "jacobian_nan_inf"
        assert all(np.isnan(v) for v in res["standard_errors"].values())

    def test_empty_result_carries_the_full_success_key_set(self):
        # Consumers index without KeyError guards, so the failure path
        # must not drop keys.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(800, seed=67)
        ok = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        bad = HessianUncertainty(layer)._empty_result(reason="synthetic")
        assert set(ok).issubset(set(bad))
        assert set(bad) - set(ok) == {"failed", "failure_reason"}

    def test_empty_result_sized_to_the_model_parameter_set(self):
        layer = _make_layer()
        res = HessianUncertainty(layer)._empty_result()
        p = len(layer.param_names)
        assert res["covariance_matrix"].shape == (p, p)
        assert set(res["standard_errors"]) == set(layer.param_names)
        assert res["hessian_rank"] == 0
        assert res["hessian_eigvals"] == []

    def test_sigma_obs_defaults_to_zeros(self):
        # Documented fallback: no observations -> curvature-only estimate
        # against a zero target, which must still produce a finite result.
        layer = _make_layer()
        eps, edot, Tstar = _make_inputs(1000, seed=71)
        res = HessianUncertainty(layer).compute(eps, edot, Tstar)
        assert "failed" not in res
        assert np.isfinite(res["profile_loss"])


# ============================================================================
# Model-agnostic parameter set
# ============================================================================

class TestModelAgnostic:

    def test_za_fcc_reports_six_parameters(self):
        # The module reads param_names off the layer rather than assuming
        # JC's five — the migration that made ZA runs possible.
        za = get_model("zerilli_armstrong_fcc")
        bounds = {"C1": (1.0, 1500.0), "C2": (1.0, 6000.0), "C3": (1e-4, 0.02),
                  "C4": (1e-5, 0.005), "C5": (1.0, 1500.0), "m": (0.05, 1.5)}
        ctx = ModelContext(edot_ref=1.0, T_room=293.0, T_melt=900.0)
        layer = ParameterLayer(
            bounds, edot_ref=1.0, model=za, ctx=ctx,
            init_params={"C1": 120.0, "C2": 400.0, "C3": 0.002,
                         "C4": 0.0003, "C5": 80.0, "m": 0.45},
        )
        eps, edot, Tstar = _make_inputs(1500, seed=73)
        res = HessianUncertainty(layer).compute(
            eps, edot, Tstar,
            sigma_obs=_make_observations(layer, eps, edot, Tstar),
        )
        assert set(res["standard_errors"]) == set(bounds)
        assert res["covariance_matrix"].shape == (6, 6)
        assert set(res["identifiability_flags"]) == set(bounds)
