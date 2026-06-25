"""Tests for dynamat.models.calibration.pinn.core.losses.

Four pure-tensor loss primitives for the JC-PINN 3-phase
curriculum.  Tests pin both the closed-form formula and the
gradient-flow shape (which parameters receive non-zero gradients)
since the trainer's correctness depends on those signatures.

Validates that:
- ``compute_data_loss`` returns ``sum((sigma_nn - sigma_obs)**2 ·
  w_point · w_test) / max(w_point.sum(), 1.0)``.
- ``compute_data_loss`` denominator is clamped at 1.0 (no
  amplification when most points are masked).
- ``compute_data_loss`` per-test weight scales the loss linearly.
- ``compute_physics_loss`` returns simple MSE of the two
  collocation predictions.
- ``compute_model_direct_loss`` returns MSE between JC prediction
  and observed stress (no weighting).
- ``compute_bound_penalty``: zero when ``sigmoid(δ)`` stays inside
  ``[inner_low, inner_high]``; rises quadratically outside; sums
  over every element of ``delta``.
- ``compute_bound_penalty`` defaults match
  ``TrainingConfig.sigmoid_corridor`` (``inner_low=0.10`` /
  ``inner_high=0.90``) so direct callers get the canonical band.
- Gradient flow: ``compute_data_loss`` produces a gradient on
  ``sigma_nn`` (NN-only); ``compute_physics_loss`` propagates to
  both predictions; ``compute_model_direct_loss`` propagates to
  ``sigma_jc``; ``compute_bound_penalty`` propagates to ``delta``.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.losses import (  # noqa: E402
    compute_bound_penalty,
    compute_data_loss,
    compute_model_direct_loss,
    compute_physics_loss,
)


# ============================================================================
# compute_data_loss
# ============================================================================

class TestDataLoss:

    def test_zero_when_predictions_match(self):
        sigma_nn = torch.tensor([1.0, 2.0, 3.0])
        sigma_obs = torch.tensor([1.0, 2.0, 3.0])
        w_point = torch.ones(3)
        out = compute_data_loss(sigma_nn, sigma_obs, w_point).item()
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_closed_form_unit_weights(self):
        # weighted MSE with all-ones weights = sum(r^2) / N.
        sigma_nn = torch.tensor([2.0, 3.0, 4.0])
        sigma_obs = torch.tensor([1.0, 2.0, 3.0])
        w_point = torch.ones(3)
        out = compute_data_loss(sigma_nn, sigma_obs, w_point).item()
        # residuals all 1.0; sum(1 * 1 * 1) / max(3, 1) = 1.0.
        assert out == pytest.approx(1.0, rel=1e-6)

    def test_w_test_scales_loss(self):
        sigma_nn = torch.tensor([2.0, 3.0, 4.0])
        sigma_obs = torch.tensor([1.0, 2.0, 3.0])
        w_point = torch.ones(3)
        base = compute_data_loss(sigma_nn, sigma_obs, w_point, w_test=1.0).item()
        doubled = compute_data_loss(sigma_nn, sigma_obs, w_point, w_test=2.0).item()
        assert doubled == pytest.approx(2.0 * base, rel=1e-6)

    def test_zero_w_point_at_a_point_excludes_it(self):
        # Point 0 has w=0 -> contribution is zero; only the other points count.
        sigma_nn = torch.tensor([100.0, 2.0, 3.0])  # bogus first point
        sigma_obs = torch.tensor([1.0, 2.0, 3.0])
        w_point = torch.tensor([0.0, 1.0, 1.0])
        out = compute_data_loss(sigma_nn, sigma_obs, w_point).item()
        # Only points 1,2 contribute -> both residuals 0 -> loss = 0.
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_denominator_clamped_at_one(self):
        # All zero w_point -> sum(weighted)=0, denom clamped to 1, loss = 0.
        sigma_nn = torch.tensor([10.0, 20.0])
        sigma_obs = torch.tensor([1.0, 2.0])
        w_point = torch.zeros(2)
        out = compute_data_loss(sigma_nn, sigma_obs, w_point).item()
        # No amplification: weighted-residual sum is 0; denom = 1.
        assert out == 0.0
        assert math.isfinite(out)

    def test_gradient_flows_to_sigma_nn(self):
        # Document the NN-only gradient flow contract.
        sigma_nn = torch.tensor([2.0, 3.0], requires_grad=True)
        sigma_obs = torch.tensor([1.0, 2.0])
        w_point = torch.ones(2)
        loss = compute_data_loss(sigma_nn, sigma_obs, w_point)
        loss.backward()
        assert sigma_nn.grad is not None
        assert torch.abs(sigma_nn.grad).max().item() > 0.0


# ============================================================================
# compute_physics_loss
# ============================================================================

class TestPhysicsLoss:

    def test_zero_when_predictions_match(self):
        a = torch.tensor([1.0, 2.0, 3.0])
        out = compute_physics_loss(a, a).item()
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_simple_mse_formula(self):
        a = torch.tensor([2.0, 3.0])
        b = torch.tensor([1.0, 1.0])
        # residuals [1, 2] -> mean(1 + 4) = 2.5.
        out = compute_physics_loss(a, b).item()
        assert out == pytest.approx(2.5, rel=1e-6)

    def test_gradient_flows_to_both_predictions(self):
        # Trainer choses what to detach; the raw function propagates to both.
        a = torch.tensor([2.0, 3.0], requires_grad=True)
        b = torch.tensor([1.0, 1.0], requires_grad=True)
        loss = compute_physics_loss(a, b)
        loss.backward()
        assert a.grad is not None
        assert b.grad is not None


# ============================================================================
# compute_model_direct_loss
# ============================================================================

class TestJcDirectLoss:

    def test_zero_when_predictions_match(self):
        a = torch.tensor([1.0, 2.0])
        out = compute_model_direct_loss(a, a).item()
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_simple_mse_formula(self):
        sigma_jc = torch.tensor([3.0, 5.0])
        sigma_obs = torch.tensor([1.0, 2.0])
        # residuals [2, 3] -> mean(4 + 9) = 6.5.
        out = compute_model_direct_loss(sigma_jc, sigma_obs).item()
        assert out == pytest.approx(6.5, rel=1e-6)

    def test_gradient_flows_to_sigma_jc(self):
        sigma_jc = torch.tensor([3.0], requires_grad=True)
        sigma_obs = torch.tensor([1.0])
        loss = compute_model_direct_loss(sigma_jc, sigma_obs)
        loss.backward()
        assert sigma_jc.grad is not None


# ============================================================================
# compute_bound_penalty
# ============================================================================

class TestBoundPenalty:

    def test_zero_inside_corridor(self):
        # sigmoid(0) = 0.5 -> inside [0.10, 0.90] -> zero penalty.
        delta = torch.zeros(5)
        out = compute_bound_penalty(delta).item()
        assert out == 0.0

    def test_default_corridor_matches_training_config(self):
        # Defaults: inner_low=0.10, inner_high=0.90 per source.
        # sigmoid(δ) = 0.10 is on the boundary -> still zero penalty
        # (the clamp(low - sig, min=0) is exactly zero at sig=low).
        # Choose δ such that sigmoid(δ) = 0.10.
        delta = torch.tensor([math.log(0.1 / 0.9)])
        out = compute_bound_penalty(delta).item()
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_below_low_threshold_quadratic_penalty(self):
        # sigmoid(δ) = 0.05; low = 0.10 -> excess = 0.05 -> penalty = 0.0025.
        delta = torch.tensor([math.log(0.05 / 0.95)])
        out = compute_bound_penalty(delta).item()
        assert out == pytest.approx((0.10 - 0.05) ** 2, abs=1e-5)

    def test_above_high_threshold_quadratic_penalty(self):
        # sigmoid(δ) = 0.95; high = 0.90 -> excess = 0.05.
        delta = torch.tensor([math.log(0.95 / 0.05)])
        out = compute_bound_penalty(delta).item()
        assert out == pytest.approx((0.95 - 0.90) ** 2, abs=1e-5)

    def test_sums_over_all_elements(self):
        # Two elements both at sig = 0.05 -> each contributes 0.0025; total 0.005.
        delta = torch.tensor([math.log(0.05 / 0.95), math.log(0.05 / 0.95)])
        out = compute_bound_penalty(delta).item()
        assert out == pytest.approx(2 * (0.10 - 0.05) ** 2, abs=1e-5)

    def test_custom_corridor_bounds(self):
        # Tighten corridor to [0.20, 0.80]; sigmoid(0) = 0.5 still inside.
        delta = torch.zeros(5)
        out = compute_bound_penalty(delta, inner_low=0.20, inner_high=0.80)
        assert out.item() == 0.0

    def test_gradient_flows_to_delta(self):
        # Penalty must be differentiable w.r.t. delta — the trainer
        # backprops through it.
        delta = torch.tensor([3.0], requires_grad=True)  # sigmoid ≈ 0.95
        loss = compute_bound_penalty(delta)
        loss.backward()
        assert delta.grad is not None
        assert delta.grad.item() != 0.0

    def test_quadratic_growth_rate(self):
        # Penalty grows as (excess)^2; at excess=0.10 it's 4x the
        # penalty at excess=0.05.
        d_small = torch.tensor([math.log(0.05 / 0.95)])
        d_large = torch.tensor([math.log(0.00 / 1.00 + 1e-9)])
        # sig(d_large) ≈ 1e-9 ≈ 0; excess = 0.10.
        p_small = compute_bound_penalty(d_small).item()
        p_large = compute_bound_penalty(d_large).item()
        # Quadratic: p_large should be ~4x p_small.
        assert p_large == pytest.approx(4.0 * p_small, rel=1e-3)
