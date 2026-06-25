"""Tests for dynamat.models.calibration.pinn.core.jc_layer.

``JCParameterLayer`` wraps the JC equation in a torch module with
sigmoid-bounded parameters.  The trainer optimises 5 raw deltas;
the layer maps them through the corridor ``θ = θ_min + (θ_max-θ_min)·σ(δ)``.

Validates that:
- ``PARAM_NAMES`` is the canonical ``("A", "B", "n", "C", "m")``
  ordering.
- Default-construction midpoint init: ``sigmoid(0) = 0.5`` -> θ at
  midpoint of each bound; ``delta`` is all zeros.
- ``init_params`` warm-start: inverts known θ values through the
  sigmoid; missing keys fall back to midpoint (delta=0); θ outside
  bounds raises ``ValueError``.
- ``random_init=True`` samples ``sigmoid(δ) ~ U(0, 1)``; respects
  ``torch.manual_seed`` (reproducible per seed).
- ``init_params`` AND ``random_init`` together raise ``ValueError``
  (documented mutual exclusion).
- ``get_params``: returns bounded θ values keyed by name; every
  value stays within its corridor.
- ``get_raw``: returns the unconstrained δ values.
- ``get_sigmoid_values``: returns ``sigmoid(δ)`` values keyed by
  name; values lie in ``(0, 1)``.
- ``forward`` evaluation:
  - At reference state (``edot=edot_ref``, ``Tstar=0``) reduces to
    ``A + B·ε^n``.
  - Rate term ``1 + C·ln(edot/edot_ref)`` is monotone in edot.
  - Thermal softening ``1 - Tstar^m`` drives stress to ~0 at Tstar=1.
- Numerical safety clamps:
  - ``eps`` clamped at 1e-10 (avoid pow(0, n) issues).
  - ``|edot|`` floored at ``_EDOT_FLOOR`` (1e-3) before the log —
    NOT at ``edot_ref``: sub-reference rates are genuinely
    rate-softened, not flattened, so the low-rate group keeps its
    lever arm on C under dynamic-convention bounds cards.
  - rate factor ``1 + C·ln(edot/edot_ref)`` floored at
    ``_RATE_FACTOR_FLOOR`` (0.05) so the JC product never receives
    a zero or negative factor.
  - ``Tstar`` clamped at ``1 - 1e-7`` (avoid pow(1, m) = 1 exactly
    which would zero the thermal term for chain rule).
- Forward output requires gradient when ``delta.requires_grad``
  (the whole point of the differentiable layer).
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.jc_layer import (  # noqa: E402
    _EDOT_FLOOR,
    _RATE_FACTOR_FLOOR,
    JCParameterLayer,
)


_BOUNDS = {
    "A": (100.0, 500.0),
    "B": (50.0, 500.0),
    "n": (0.05, 1.0),
    "C": (0.001, 0.1),
    "m": (0.5, 2.0),
}


# ============================================================================
# PARAM_NAMES
# ============================================================================

class TestParamNames:

    def test_canonical_ordering(self):
        assert JCParameterLayer.PARAM_NAMES == ("A", "B", "n", "C", "m")


# ============================================================================
# Default construction — midpoint init
# ============================================================================

class TestMidpointInit:

    def test_delta_starts_at_zero(self):
        layer = JCParameterLayer(_BOUNDS)
        d = layer.delta.detach()
        torch.testing.assert_close(d, torch.zeros(5))

    def test_sigmoid_values_all_half(self):
        layer = JCParameterLayer(_BOUNDS)
        sigs = layer.get_sigmoid_values()
        for v in sigs.values():
            assert v == pytest.approx(0.5, rel=1e-6)

    def test_theta_at_midpoint_of_each_bound(self):
        layer = JCParameterLayer(_BOUNDS)
        params = layer.get_params()
        for name, (lo, hi) in _BOUNDS.items():
            assert params[name] == pytest.approx((lo + hi) / 2, rel=1e-6)


# ============================================================================
# Warm-start init
# ============================================================================

class TestInitParams:

    def test_known_theta_inverts_through_sigmoid(self):
        # Recover δ such that θ matches the supplied init.
        init = {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}
        layer = JCParameterLayer(_BOUNDS, init_params=init)
        params = layer.get_params()
        for name, expected in init.items():
            assert params[name] == pytest.approx(expected, rel=1e-4)

    def test_missing_key_falls_back_to_midpoint(self):
        # Only A supplied; rest fall back to δ=0 (midpoint).
        init = {"A": 250.0}
        layer = JCParameterLayer(_BOUNDS, init_params=init)
        params = layer.get_params()
        assert params["A"] == pytest.approx(250.0, rel=1e-4)
        # B / n / C / m at midpoint.
        assert params["B"] == pytest.approx((50 + 500) / 2, rel=1e-4)
        assert params["m"] == pytest.approx((0.5 + 2.0) / 2, rel=1e-4)

    def test_out_of_bounds_value_raises(self):
        init = {"A": 1000.0}  # > 500 upper bound
        with pytest.raises(ValueError):
            JCParameterLayer(_BOUNDS, init_params=init)

    def test_below_lower_bound_raises(self):
        init = {"n": 0.01}  # < 0.05 lower bound
        with pytest.raises(ValueError):
            JCParameterLayer(_BOUNDS, init_params=init)


# ============================================================================
# Random init
# ============================================================================

class TestRandomInit:

    def test_respects_torch_seed_reproducibility(self):
        torch.manual_seed(7)
        layer_a = JCParameterLayer(_BOUNDS, random_init=True)
        torch.manual_seed(7)
        layer_b = JCParameterLayer(_BOUNDS, random_init=True)
        torch.testing.assert_close(layer_a.delta, layer_b.delta)

    def test_different_seeds_yield_different_deltas(self):
        torch.manual_seed(1)
        layer_a = JCParameterLayer(_BOUNDS, random_init=True)
        torch.manual_seed(2)
        layer_b = JCParameterLayer(_BOUNDS, random_init=True)
        assert not torch.equal(layer_a.delta, layer_b.delta)

    def test_random_thetas_within_bounds(self):
        torch.manual_seed(0)
        layer = JCParameterLayer(_BOUNDS, random_init=True)
        params = layer.get_params()
        for name, (lo, hi) in _BOUNDS.items():
            assert lo <= params[name] <= hi


# ============================================================================
# Mutual exclusion of init modes
# ============================================================================

class TestInitMutualExclusion:

    def test_both_init_params_and_random_raises(self):
        with pytest.raises(ValueError):
            JCParameterLayer(
                _BOUNDS,
                init_params={"A": 250.0},
                random_init=True,
            )


# ============================================================================
# Forward evaluation
# ============================================================================

class TestForward:

    def test_reference_state_reduces_to_hardening(self):
        # At edot = edot_ref and Tstar = 0:
        # rate factor = 1, thermal = 1 -> stress = A + B*eps^n.
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
            edot_ref=1.0,
        )
        eps = torch.tensor([0.1])
        edot = torch.tensor([1.0])  # = edot_ref -> ln(1) = 0
        Tstar = torch.tensor([0.0])
        out = layer(eps, edot, Tstar).item()
        expected = 250.0 + 100.0 * 0.1 ** 0.3
        assert out == pytest.approx(expected, rel=1e-4)

    def test_higher_rate_increases_stress_when_C_positive(self):
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.05, "m": 1.0},
        )
        eps = torch.tensor([0.1])
        Tstar = torch.tensor([0.0])
        slow = layer(eps, torch.tensor([1.0]), Tstar).item()
        fast = layer(eps, torch.tensor([1000.0]), Tstar).item()
        assert fast > slow

    def test_higher_t_star_reduces_stress(self):
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.001, "m": 1.0},
        )
        eps = torch.tensor([0.1])
        edot = torch.tensor([1.0])
        cold = layer(eps, edot, torch.tensor([0.0])).item()
        hot = layer(eps, edot, torch.tensor([0.5])).item()
        assert hot < cold

    def test_output_is_differentiable(self):
        # Layer's whole purpose: gradient should flow through delta.
        layer = JCParameterLayer(_BOUNDS)
        eps = torch.tensor([0.1])
        edot = torch.tensor([1.0])
        Tstar = torch.tensor([0.0])
        out = layer(eps, edot, Tstar)
        out.sum().backward()
        assert layer.delta.grad is not None
        # Non-zero gradient (the prediction depends on every delta).
        assert torch.abs(layer.delta.grad).max().item() > 0.0


# ============================================================================
# Numerical clamps
# ============================================================================

class TestNumericalClamps:

    def test_zero_strain_clamped(self):
        # eps = 0 -> clamp to 1e-10 -> hardening = A + B*tiny.
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.001, "m": 1.0},
        )
        eps = torch.tensor([0.0])
        edot = torch.tensor([1.0])
        Tstar = torch.tensor([0.0])
        out = layer(eps, edot, Tstar).item()
        assert math.isfinite(out)
        # B*(1e-10)^0.3 is tiny; stress ≈ 250.
        assert out == pytest.approx(250.0, abs=1.0)

    def test_negative_edot_uses_absolute_value(self):
        # |edot| taken before log.
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.05, "m": 1.0},
        )
        eps = torch.tensor([0.1])
        Tstar = torch.tensor([0.0])
        pos = layer(eps, torch.tensor([1000.0]), Tstar).item()
        neg = layer(eps, torch.tensor([-1000.0]), Tstar).item()
        assert pos == pytest.approx(neg, rel=1e-4)

    def test_sub_reference_rates_not_flattened(self):
        # Rates below edot_ref must NOT collapse to the same stress —
        # the old clamp-to-edot_ref flattened the entire low-rate
        # striker group under a dynamic-convention reference (2000 /s),
        # erasing its lever arm on C.
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.05, "m": 1.0},
            edot_ref=2000.0,
        )
        eps = torch.tensor([0.1])
        Tstar = torch.tensor([0.0])
        low = layer(eps, torch.tensor([100.0]), Tstar).item()
        mid = layer(eps, torch.tensor([500.0]), Tstar).item()
        ref = layer(eps, torch.tensor([2000.0]), Tstar).item()
        # Two different sub-reference rates give different stresses,
        # both genuinely rate-softened below the at-reference stress.
        assert low < mid < ref
        hardening = 250.0 + 100.0 * 0.1 ** 0.3
        expected_low = hardening * (1.0 + 0.05 * math.log(100.0 / 2000.0))
        assert low == pytest.approx(expected_low, rel=1e-4)

    def test_zero_rate_floored_at_edot_floor(self):
        # edot = 0 -> |edot| floored at _EDOT_FLOOR before the log
        # (prevents log(0)); the rate factor reflects the floor value.
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.05, "m": 1.0},
            edot_ref=1.0,
        )
        eps = torch.tensor([0.1])
        Tstar = torch.tensor([0.0])
        out = layer(eps, torch.tensor([0.0]), Tstar).item()
        hardening = 250.0 + 100.0 * 0.1 ** 0.3
        rate = max(1.0 + 0.05 * math.log(_EDOT_FLOOR / 1.0), _RATE_FACTOR_FLOOR)
        assert out == pytest.approx(hardening * rate, rel=1e-4)
        assert math.isfinite(out)

    def test_rate_factor_never_nonpositive(self):
        # Extreme low rate + high C would push (1 + C·ln(edot/edot_ref))
        # negative; the _RATE_FACTOR_FLOOR clamp keeps it at 0.05 so the
        # JC product never receives a zero or negative factor.
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.1, "m": 1.0},
            edot_ref=2000.0,
        )
        eps = torch.tensor([0.1])
        Tstar = torch.tensor([0.0])
        # Unclamped factor: 1 + 0.1·ln(1e-3 / 2000) ≈ -0.45 → floored.
        out = layer(eps, torch.tensor([1e-6]), Tstar).item()
        hardening = 250.0 + 100.0 * 0.1 ** 0.3
        assert out == pytest.approx(hardening * _RATE_FACTOR_FLOOR, rel=1e-4)
        assert out > 0.0

    def test_tstar_at_one_clipped_below_unity(self):
        # Tstar = 1 would give thermal = 0; clamp to 1-1e-7 keeps it > 0.
        layer = JCParameterLayer(
            _BOUNDS,
            init_params={"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.001, "m": 1.0},
        )
        eps = torch.tensor([0.1])
        edot = torch.tensor([1.0])
        out = layer(eps, edot, torch.tensor([1.0])).item()
        # Result tiny but strictly positive.
        assert out > 0.0
        assert math.isfinite(out)


# ============================================================================
# Getters
# ============================================================================

class TestGetters:

    def test_get_params_keyed_by_param_names(self):
        layer = JCParameterLayer(_BOUNDS)
        params = layer.get_params()
        assert set(params.keys()) == set(JCParameterLayer.PARAM_NAMES)

    def test_get_raw_returns_delta(self):
        layer = JCParameterLayer(_BOUNDS)
        raw = layer.get_raw()
        # Midpoint init -> all zeros.
        for v in raw.values():
            assert v == 0.0

    def test_get_sigmoid_values_in_unit_interval(self):
        layer = JCParameterLayer(_BOUNDS)
        sigs = layer.get_sigmoid_values()
        for v in sigs.values():
            assert 0.0 < v < 1.0

    def test_get_params_in_corridor(self):
        layer = JCParameterLayer(_BOUNDS)
        params = layer.get_params()
        for name, (lo, hi) in _BOUNDS.items():
            assert lo <= params[name] <= hi
