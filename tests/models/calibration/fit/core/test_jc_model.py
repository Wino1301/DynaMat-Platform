"""Tests for dynamat.models.calibration.fit.core.jc_model.

Pure-NumPy Johnson-Cook flow-stress equation.  The standard
closed-form
``σ = (A + B·ε^n) · (1 + C·ln(ε̇/ε̇₀)) · (1 − T*^m)`` with three
numerical guards (small-strain clamp, minimum strain-rate floor,
homologous-temperature ceiling) that mirror the torch JC layer so
parameters transfer between calibration methods.

Validates that:
- ``PARAM_NAMES`` is the canonical ``("A", "B", "n", "C", "m")``
  ordering.
- ``jc_stress`` at the reference state (``eps=eps_dot_0``, ``T*=0``)
  reduces to the hardening law ``A + B·ε^n``.
- ``jc_stress`` at unit ``T*=0``, ``eps_dot=eps_dot_0`` matches the
  closed-form hand calculation for known parameter vectors.
- The rate sensitivity term ``1 + C·ln(ε̇/ε̇₀)`` is positive +
  monotone in ``eps_dot``.
- The thermal-softening term ``1 - T*^m`` drives stress to zero as
  ``T* → 1``.
- ``eps_safe`` guard: zero / negative strains produce finite stress
  (clamped to 1e-10 internally).
- ``edot_safe`` guard: |eps_dot| is floored at ``_EDOT_FLOOR`` (1e-3)
  before the log — NOT clamped up to ``eps_dot_0`` — so sub-reference
  rates are genuinely rate-softened (lever arm on C preserved) and
  the rate factor is floored at ``_RATE_FACTOR_FLOOR`` (0.05) so the
  JC product never receives a non-positive factor.
- ``Tstar_safe`` guard: ``T* ≥ 1`` is clipped to ``1 - 1e-7`` so the
  thermal term never goes to zero exactly.
- ``jc_stress_callable`` returns a function with the documented
  ``(eps, eps_dot, T_star)`` signature and bakes the parameters into
  the closure.
- ``jc_stress_callable`` requires every key in ``PARAM_NAMES``.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.models.calibration.fit.core.jc_model import (
    _EDOT_FLOOR,
    _RATE_FACTOR_FLOOR,
    PARAM_NAMES,
    jc_stress,
    jc_stress_callable,
)


# ============================================================================
# PARAM_NAMES
# ============================================================================

class TestParamNames:

    def test_is_canonical_ordering(self):
        assert PARAM_NAMES == ("A", "B", "n", "C", "m")

    def test_is_tuple(self):
        # Tuple (not list) — immutable ordering contract.
        assert isinstance(PARAM_NAMES, tuple)

    def test_has_five_entries(self):
        assert len(PARAM_NAMES) == 5


# ============================================================================
# jc_stress — reference-state evaluation
# ============================================================================

class TestJCStressReferenceState:

    def test_hardening_only_at_reference_state(self):
        # At eps_dot = eps_dot_0 -> rate factor = 1.0.
        # At T* = 0           -> thermal factor = 1.0.
        # So jc_stress = A + B * eps**n.
        params = np.array([250.0, 100.0, 0.3, 0.014, 1.0])
        eps = np.array([0.1, 0.2, 0.3])
        eps_dot = np.ones_like(eps)
        T_star = np.zeros_like(eps)

        result = jc_stress(params, eps, eps_dot, T_star, eps_dot_0=1.0)
        expected = 250.0 + 100.0 * eps ** 0.3
        np.testing.assert_allclose(result, expected, rtol=1e-9)

    def test_zero_strain_produces_yield_only(self):
        # At eps = 0 (clamped to 1e-10), B*eps^n → 0.  Stress ≈ A.
        params = np.array([250.0, 100.0, 0.3, 0.014, 1.0])
        eps = np.zeros(3)
        eps_dot = np.ones_like(eps)
        T_star = np.zeros_like(eps)

        result = jc_stress(params, eps, eps_dot, T_star, eps_dot_0=1.0)
        # B * (1e-10)^0.3 is small but non-zero -> allow loose tolerance.
        np.testing.assert_allclose(result, 250.0, atol=1.0)


# ============================================================================
# Rate sensitivity term
# ============================================================================

class TestRateSensitivity:

    def test_rate_factor_is_one_at_reference_rate(self):
        # ln(1) = 0 -> rate factor = 1.0.
        params = np.array([100.0, 50.0, 0.3, 0.05, 1.0])
        eps = np.array([0.1])
        T_star = np.zeros_like(eps)

        result = jc_stress(params, eps, np.array([1.0]), T_star, eps_dot_0=1.0)
        hardening = 100.0 + 50.0 * (0.1 ** 0.3)
        assert result[0] == pytest.approx(hardening, rel=1e-9)

    def test_higher_rate_increases_stress_when_C_positive(self):
        params = np.array([100.0, 50.0, 0.3, 0.05, 1.0])
        eps = np.array([0.1])
        T_star = np.zeros_like(eps)

        slow = jc_stress(params, eps, np.array([1.0]), T_star, eps_dot_0=1.0)
        fast = jc_stress(params, eps, np.array([1000.0]), T_star, eps_dot_0=1.0)
        assert fast[0] > slow[0]

    def test_negative_eps_dot_uses_absolute_value(self):
        # |eps_dot| is taken internally; negative input == positive input.
        params = np.array([100.0, 50.0, 0.3, 0.05, 1.0])
        eps = np.array([0.1])
        T_star = np.zeros_like(eps)

        positive = jc_stress(
            params, eps, np.array([1000.0]), T_star, eps_dot_0=1.0,
        )
        negative = jc_stress(
            params, eps, np.array([-1000.0]), T_star, eps_dot_0=1.0,
        )
        np.testing.assert_allclose(positive, negative, rtol=1e-12)


# ============================================================================
# Thermal softening
# ============================================================================

class TestThermalSoftening:

    def test_t_star_zero_no_softening(self):
        # T* = 0 -> thermal factor = 1.0.
        params = np.array([100.0, 50.0, 0.3, 0.0, 1.0])  # C=0 -> no rate term
        eps = np.array([0.1])
        T_star = np.zeros_like(eps)

        result = jc_stress(params, eps, np.array([1.0]), T_star, eps_dot_0=1.0)
        hardening = 100.0 + 50.0 * (0.1 ** 0.3)
        assert result[0] == pytest.approx(hardening, rel=1e-9)

    def test_higher_t_star_reduces_stress(self):
        params = np.array([100.0, 50.0, 0.3, 0.0, 1.0])
        eps = np.array([0.1])

        cold = jc_stress(params, eps, np.array([1.0]),
                         np.array([0.0]), eps_dot_0=1.0)
        hot = jc_stress(params, eps, np.array([1.0]),
                        np.array([0.5]), eps_dot_0=1.0)
        assert hot[0] < cold[0]

    def test_t_star_at_one_clipped_below_unity(self):
        # T* = 1 would give thermal = 0 (infinite softening); guard
        # clips to 1 - 1e-7 so thermal stays > 0.
        params = np.array([100.0, 50.0, 0.3, 0.0, 1.0])
        eps = np.array([0.1])

        result = jc_stress(params, eps, np.array([1.0]),
                           np.array([1.0]), eps_dot_0=1.0)
        # Result should be tiny but strictly positive.
        assert result[0] > 0.0
        assert result[0] < 0.01 * (100.0 + 50.0)


# ============================================================================
# Numerical guards
# ============================================================================

class TestNumericalGuards:

    def test_negative_strain_clamped_to_safe(self):
        # eps < 0 -> clamped to 1e-10 -> finite stress.
        params = np.array([100.0, 50.0, 0.3, 0.05, 1.0])
        result = jc_stress(
            params, np.array([-0.5]), np.array([1.0]),
            np.array([0.0]), eps_dot_0=1.0,
        )
        assert np.isfinite(result).all()

    def test_zero_strain_rate_floored_at_edot_floor(self):
        # eps_dot = 0 -> |eps_dot| floored at _EDOT_FLOOR (1e-3) before
        # the log; the rate factor reflects the floor value rather than
        # being clamped up to eps_dot_0 (sub-reference rates keep their
        # lever arm on C).
        params = np.array([100.0, 50.0, 0.3, 0.05, 1.0])
        eps = np.array([0.1])
        result = jc_stress(
            params, eps, np.array([0.0]), np.array([0.0]), eps_dot_0=1.0,
        )
        hardening = 100.0 + 50.0 * (0.1 ** 0.3)
        rate = max(1.0 + 0.05 * np.log(_EDOT_FLOOR / 1.0), _RATE_FACTOR_FLOOR)
        assert result[0] == pytest.approx(hardening * rate, rel=1e-9)
        assert np.isfinite(result).all()

    def test_sub_reference_rates_not_flattened(self):
        # Two different rates below eps_dot_0 give two different
        # stresses (the old clamp-to-eps_dot_0 collapsed them both to
        # the at-reference stress).
        params = np.array([100.0, 50.0, 0.3, 0.05, 1.0])
        eps = np.array([0.1])
        T_star = np.array([0.0])
        low = jc_stress(params, eps, np.array([100.0]), T_star, eps_dot_0=2000.0)
        mid = jc_stress(params, eps, np.array([500.0]), T_star, eps_dot_0=2000.0)
        ref = jc_stress(params, eps, np.array([2000.0]), T_star, eps_dot_0=2000.0)
        assert low[0] < mid[0] < ref[0]

    def test_rate_factor_never_nonpositive(self):
        # Extreme low rate + high C -> unclamped factor negative ->
        # floored at _RATE_FACTOR_FLOOR so the product stays positive.
        params = np.array([100.0, 50.0, 0.3, 0.1, 1.0])
        eps = np.array([0.1])
        result = jc_stress(
            params, eps, np.array([1e-6]), np.array([0.0]), eps_dot_0=2000.0,
        )
        hardening = 100.0 + 50.0 * (0.1 ** 0.3)
        assert result[0] == pytest.approx(hardening * _RATE_FACTOR_FLOOR, rel=1e-9)
        assert result[0] > 0.0

    def test_negative_t_star_clipped_to_zero(self):
        # T* < 0 -> clipped to 0 -> thermal = 1.0.
        params = np.array([100.0, 50.0, 0.3, 0.0, 1.0])
        eps = np.array([0.1])

        result = jc_stress(
            params, eps, np.array([1.0]), np.array([-0.5]), eps_dot_0=1.0,
        )
        # Same as T* = 0.
        no_thermal = jc_stress(
            params, eps, np.array([1.0]), np.array([0.0]), eps_dot_0=1.0,
        )
        np.testing.assert_allclose(result, no_thermal, rtol=1e-12)


# ============================================================================
# jc_stress_callable
# ============================================================================

class TestJCStressCallable:

    def test_returns_callable(self):
        params = {"A": 100.0, "B": 50.0, "n": 0.3, "C": 0.05, "m": 1.0}
        sigma = jc_stress_callable(params)
        assert callable(sigma)

    def test_matches_direct_jc_stress(self):
        params_dict = {"A": 100.0, "B": 50.0, "n": 0.3, "C": 0.05, "m": 1.0}
        params_arr = np.array(
            [params_dict[k] for k in PARAM_NAMES]
        )
        eps = np.array([0.1, 0.2, 0.3])
        eps_dot = np.array([10.0, 100.0, 1000.0])
        T_star = np.array([0.0, 0.2, 0.5])

        sigma = jc_stress_callable(params_dict, eps_dot_0=1.0)
        from_callable = sigma(eps, eps_dot, T_star)
        direct = jc_stress(params_arr, eps, eps_dot, T_star, eps_dot_0=1.0)
        np.testing.assert_allclose(from_callable, direct, rtol=1e-12)

    def test_missing_param_key_raises(self):
        # Closure constructor reads every PARAM_NAMES key from the dict;
        # a missing key produces KeyError.
        incomplete = {"A": 100.0, "B": 50.0, "n": 0.3}  # missing C, m
        with pytest.raises(KeyError):
            jc_stress_callable(incomplete)

    def test_signature_takes_three_arrays(self):
        params = {"A": 100.0, "B": 50.0, "n": 0.3, "C": 0.05, "m": 1.0}
        sigma = jc_stress_callable(params)

        eps = np.array([0.1])
        eps_dot = np.array([1.0])
        T_star = np.array([0.0])
        result = sigma(eps, eps_dot, T_star)
        assert result.shape == (1,)
        assert np.isfinite(result).all()

    def test_eps_dot_0_propagates_to_underlying_jc_stress(self):
        # Different eps_dot_0 -> different rate factor for the same eps_dot.
        params = {"A": 100.0, "B": 50.0, "n": 0.3, "C": 0.05, "m": 1.0}
        sigma_ref_1 = jc_stress_callable(params, eps_dot_0=1.0)
        sigma_ref_10 = jc_stress_callable(params, eps_dot_0=10.0)

        eps = np.array([0.1])
        eps_dot = np.array([100.0])
        T_star = np.array([0.0])
        # At eps_dot=100: ref=1 gives ln(100)=4.6; ref=10 gives ln(10)=2.3.
        result_1 = sigma_ref_1(eps, eps_dot, T_star)
        result_10 = sigma_ref_10(eps, eps_dot, T_star)
        assert result_1[0] != result_10[0]
        assert result_1[0] > result_10[0]  # higher ratio -> larger rate factor
