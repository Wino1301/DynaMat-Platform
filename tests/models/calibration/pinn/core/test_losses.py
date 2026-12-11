"""Tests for dynamat.models.calibration.pinn.core.losses.

Four pure-tensor loss primitives for the PINN 3-phase
curriculum.  Tests pin both the closed-form formula and the
gradient-flow shape (which parameters receive non-zero gradients)
since the trainer's correctness depends on those signatures.

Validates that:
- ``build_window_weights`` normalizes each test's mask by its own
  clamped in-window sum and by the test count, so every test's
  in-window points sum to ``1 / n_tests`` regardless of length.
- ``build_window_weights`` denominator is clamped at 1.0 (no
  amplification when most points are masked).
- ``build_window_weights`` per-test trust scalar scales that test's
  weights linearly, and defaults to the 1.0 placeholder.
- ``compute_data_loss`` returns ``sum((sigma_nn - sigma_obs)**2 ·
  w_norm)`` — a plain weighted sum, since the normalization is
  already carried by the weights.
- The pair reproduces the mean over tests of each test's own
  window-normalized weighted MSE (the campaign-balancing contract
  the trainer depends on).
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
- ``compute_scaling_loss`` compares log-stress differences across the
  pairs the trainer lays out as (first half, second half): zero for any
  NN of the form g(eps) x the model's rate/T* factors, blind to a
  common rescale of the NN, ``ln(2)**2`` for a pair whose NN ratio is
  twice the model's, finite at zero stress (floor clamp), and refuses
  inputs that do not hold whole pairs.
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
    build_window_weights,
    compute_bound_penalty,
    compute_data_loss,
    compute_model_direct_loss,
    compute_physics_loss,
    compute_scaling_loss,
)


# ============================================================================
# build_window_weights
# ============================================================================

class TestBuildWindowWeights:

    def test_each_test_sums_to_one_over_n_tests(self):
        # Two tests of very different length: the long one records more
        # in-window samples but must not carry more of the data loss.
        w_points = [torch.ones(4), torch.ones(40)]
        w_norm = build_window_weights(w_points)
        assert w_norm[:4].sum().item() == pytest.approx(0.5, rel=1e-6)
        assert w_norm[4:].sum().item() == pytest.approx(0.5, rel=1e-6)

    def test_masked_points_carry_zero_weight(self):
        # Out-of-window points keep weight 0; the in-window ones still
        # sum to 1/n_tests, so masking redistributes rather than leaks.
        w_points = [torch.tensor([0.0, 1.0, 1.0, 0.0])]
        w_norm = build_window_weights(w_points)
        assert w_norm[0].item() == 0.0
        assert w_norm[3].item() == 0.0
        assert w_norm.sum().item() == pytest.approx(1.0, rel=1e-6)

    def test_denominator_clamped_at_one(self):
        # Fully masked test -> weight sum 0, denom clamped to 1.  Without
        # the clamp a near-empty window divides by ~0 and its residuals
        # would dominate the campaign.
        w_norm = build_window_weights([torch.zeros(5), torch.ones(5)])
        assert w_norm[:5].sum().item() == 0.0
        assert torch.isfinite(w_norm).all()

    def test_below_floor_sum_is_not_amplified(self):
        # Single in-window point: raw sum 1.0 hits the floor exactly, so
        # the weight is 1/n_tests, never inflated.
        w_norm = build_window_weights([torch.tensor([0.0, 1.0, 0.0])])
        assert w_norm[1].item() == pytest.approx(1.0, rel=1e-6)

    def test_w_test_scales_that_test_only(self):
        base = build_window_weights([torch.ones(3), torch.ones(3)])
        scaled = build_window_weights(
            [torch.ones(3), torch.ones(3)], w_tests=[2.0, 1.0],
        )
        assert scaled[:3].sum().item() == pytest.approx(
            2.0 * base[:3].sum().item(), rel=1e-6,
        )
        assert scaled[3:].sum().item() == pytest.approx(
            base[3:].sum().item(), rel=1e-6,
        )

    def test_w_test_defaults_to_unit_placeholder(self):
        # w_test is a declared placeholder pinned at 1.0; omitting it
        # must match passing it explicitly.
        w_points = [torch.ones(3), torch.tensor([1.0, 1.0, 0.0])]
        implicit = build_window_weights(w_points)
        explicit = build_window_weights(w_points, w_tests=[1.0, 1.0])
        assert torch.allclose(implicit, explicit)

    def test_empty_test_list_raises(self):
        with pytest.raises(ValueError, match="at least one test"):
            build_window_weights([])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="w_tests"):
            build_window_weights([torch.ones(3)], w_tests=[1.0, 1.0])


# ============================================================================
# compute_data_loss
# ============================================================================

class TestDataLoss:

    def test_zero_when_predictions_match(self):
        sigma_nn = torch.tensor([1.0, 2.0, 3.0])
        sigma_obs = torch.tensor([1.0, 2.0, 3.0])
        w_norm = build_window_weights([torch.ones(3)])
        out = compute_data_loss(sigma_nn, sigma_obs, w_norm).item()
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_closed_form_single_test(self):
        # One test, all-ones mask: weights are 1/N, so the loss reduces
        # to the plain mean squared residual.
        sigma_nn = torch.tensor([2.0, 3.0, 4.0])
        sigma_obs = torch.tensor([1.0, 2.0, 3.0])
        w_norm = build_window_weights([torch.ones(3)])
        out = compute_data_loss(sigma_nn, sigma_obs, w_norm).item()
        # residuals all 1.0; sum(1 * 1/3) = 1.0.
        assert out == pytest.approx(1.0, rel=1e-6)

    def test_is_a_plain_weighted_sum(self):
        # The weights carry the normalization; the loss must not divide
        # a second time.
        sigma_nn = torch.tensor([3.0, 5.0])
        sigma_obs = torch.tensor([1.0, 1.0])
        w_norm = torch.tensor([0.25, 0.75])
        out = compute_data_loss(sigma_nn, sigma_obs, w_norm).item()
        assert out == pytest.approx(0.25 * 4.0 + 0.75 * 16.0, rel=1e-6)

    def test_zero_weight_at_a_point_excludes_it(self):
        # Point 0 is out of window -> its residual cannot reach the loss.
        sigma_nn = torch.tensor([100.0, 2.0, 3.0])  # bogus first point
        sigma_obs = torch.tensor([1.0, 2.0, 3.0])
        w_norm = build_window_weights([torch.tensor([0.0, 1.0, 1.0])])
        out = compute_data_loss(sigma_nn, sigma_obs, w_norm).item()
        # Only points 1,2 contribute -> both residuals 0 -> loss = 0.
        assert out == pytest.approx(0.0, abs=1e-6)

    def test_fully_masked_campaign_is_finite_zero(self):
        sigma_nn = torch.tensor([10.0, 20.0])
        sigma_obs = torch.tensor([1.0, 2.0])
        w_norm = build_window_weights([torch.zeros(2)])
        out = compute_data_loss(sigma_nn, sigma_obs, w_norm).item()
        assert out == 0.0
        assert math.isfinite(out)

    def test_matches_mean_of_per_test_weighted_mse(self):
        # The contract the trainer relies on: the batched form equals the
        # mean over tests of each test's own window-normalized weighted
        # MSE.  Unequal lengths and a partial mask on purpose.
        masks = [torch.tensor([0.0, 1.0, 1.0, 1.0]), torch.tensor([1.0, 1.0])]
        preds = [torch.tensor([9.0, 2.0, 4.0, 1.0]), torch.tensor([5.0, 2.0])]
        obs = [torch.tensor([1.0, 1.0, 1.0, 1.0]), torch.tensor([1.0, 1.0])]

        per_test = [
            (((p - o) ** 2 * m).sum() / torch.clamp(m.sum(), min=1.0)).item()
            for p, o, m in zip(preds, obs, masks)
        ]
        expected = sum(per_test) / len(per_test)

        batched = compute_data_loss(
            torch.cat(preds), torch.cat(obs), build_window_weights(masks),
        ).item()
        assert batched == pytest.approx(expected, rel=1e-6)

    def test_gradient_flows_to_sigma_nn(self):
        # Document the NN-only gradient flow contract.
        sigma_nn = torch.tensor([2.0, 3.0], requires_grad=True)
        sigma_obs = torch.tensor([1.0, 2.0])
        w_norm = build_window_weights([torch.ones(2)])
        loss = compute_data_loss(sigma_nn, sigma_obs, w_norm)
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
# compute_scaling_loss
# ============================================================================

def _jc(eps, rate, ts, A=600.0, B=300.0, n=0.4, C=0.07, m=1.0, ref=1275.0):
    return (A + B * eps ** n) * (1 + C * torch.log(rate / ref)) * (1 - ts ** m)


def _pairs(n_pairs=64, seed=0):
    """Pairs sharing a strain, laid out (a members, b members)."""
    g = torch.Generator().manual_seed(seed)
    eps = torch.rand(n_pairs, generator=g) * 0.3 + 0.002
    rate = torch.exp(torch.rand(2 * n_pairs, generator=g) * math.log(40.0)) * 100.0
    ts = torch.rand(2 * n_pairs, generator=g) * 0.15
    return torch.cat([eps, eps]), rate, ts


class TestScalingLoss:

    def test_zero_for_any_strain_shape_times_model_factors(self):
        eps, rate, ts = _pairs()
        model = _jc(eps, rate, ts)
        # A strain shape JC cannot make (saturating), same rate/T* factors.
        g = 550.0 + 200.0 * (1 - torch.exp(-eps / 0.02))
        nn_ = g * (1 + 0.07 * torch.log(rate / 1275.0)) * (1 - ts)
        assert compute_scaling_loss(nn_, model).item() == pytest.approx(0.0, abs=1e-10)

    def test_blind_to_a_common_rescale_of_the_nn(self):
        eps, rate, ts = _pairs()
        model = _jc(eps, rate, ts)
        nn_ = _jc(eps, rate, ts, C=0.03)
        base = compute_scaling_loss(nn_, model).item()
        assert compute_scaling_loss(1.7 * nn_, model).item() == pytest.approx(base, rel=1e-5)

    def test_positive_when_the_rate_response_differs(self):
        eps, rate, ts = _pairs()
        model = _jc(eps, rate, ts, C=0.07)
        assert compute_scaling_loss(_jc(eps, rate, ts, C=0.02), model).item() > 1e-5

    def test_positive_when_the_thermal_response_differs(self):
        eps, rate, ts = _pairs()
        model = _jc(eps, rate, ts, m=1.0)
        assert compute_scaling_loss(_jc(eps, rate, ts, m=0.5), model).item() > 1e-5

    def test_closed_form_for_one_pair(self):
        # NN ratio 2, model ratio 1: r = ln 2.
        nn_ = torch.tensor([200.0, 100.0])
        model = torch.tensor([300.0, 300.0])
        assert compute_scaling_loss(nn_, model).item() == pytest.approx(math.log(2.0) ** 2, rel=1e-6)

    def test_zero_stress_is_clamped_not_infinite(self):
        nn_ = torch.tensor([0.0, 100.0])
        model = torch.tensor([100.0, 100.0])
        out = compute_scaling_loss(nn_, model).item()
        assert math.isfinite(out)
        assert out == pytest.approx(math.log(100.0) ** 2, rel=1e-6)

    @pytest.mark.parametrize("n", [0, 3])
    def test_refuses_lengths_that_are_not_whole_pairs(self, n):
        x = torch.ones(n)
        with pytest.raises(ValueError, match="whole pairs"):
            compute_scaling_loss(x, x)

    def test_refuses_mismatched_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            compute_scaling_loss(torch.ones(4), torch.ones(6))

    def test_gradient_reaches_the_nn(self):
        nn_ = torch.tensor([200.0, 100.0], requires_grad=True)
        model = torch.tensor([300.0, 300.0])
        compute_scaling_loss(nn_, model).backward()
        assert nn_.grad is not None and torch.any(nn_.grad != 0)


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
