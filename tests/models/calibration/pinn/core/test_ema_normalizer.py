"""Tests for dynamat.models.calibration.pinn.core.ema_normalizer.

``EMANormalizer`` equalises loss-term magnitudes for the JC-PINN
trainer.  Pure-torch utility — operates on scalar tensors.

Validates that:
- Default construction: 5 EMAs initialised to 1.0.
- ``alpha`` and ``n_losses`` propagate to attributes.
- ``normalize`` divides by the current EMA and updates it via the
  documented recurrence ``ema = (1-α) * ema + α * raw``.
- The update runs under ``torch.no_grad`` (returned tensor stays
  differentiable through the numerator; the EMA itself is a
  plain Python float).
- Denominator carries the documented ``1e-8`` floor (zero-EMA guard).
- ``get_emas`` returns a defensive copy — caller mutation does not
  affect internal state.
- After many updates with a stationary raw value, EMA converges
  toward that value.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.ema_normalizer import EMANormalizer  # noqa: E402


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_default_five_losses(self):
        norm = EMANormalizer()
        assert len(norm.ema) == 5

    def test_default_alpha(self):
        norm = EMANormalizer()
        assert norm.alpha == 0.01

    def test_explicit_n_losses(self):
        norm = EMANormalizer(n_losses=8)
        assert len(norm.ema) == 8

    def test_explicit_alpha(self):
        norm = EMANormalizer(alpha=0.1)
        assert norm.alpha == 0.1

    def test_emas_initialised_to_one(self):
        norm = EMANormalizer(n_losses=3)
        for x in norm.ema:
            assert x == 1.0


# ============================================================================
# normalize — recurrence + return value
# ============================================================================

class TestNormalize:

    def test_first_call_returns_raw_divided_by_initial_ema(self):
        # EMA starts at 1.0; first call's denominator is the post-update EMA.
        # post = (1 - 0.01) * 1 + 0.01 * 5 = 1.04
        # return = 5 / (1.04 + 1e-8) ≈ 4.807692...
        norm = EMANormalizer(n_losses=1, alpha=0.01)
        loss = torch.tensor(5.0)
        out = norm.normalize(0, loss).item()
        post_ema = 0.99 * 1.0 + 0.01 * 5.0
        expected = 5.0 / (post_ema + 1e-8)
        assert out == pytest.approx(expected, rel=1e-5)

    def test_ema_updated_in_place(self):
        norm = EMANormalizer(n_losses=1, alpha=0.5)
        loss = torch.tensor(10.0)
        norm.normalize(0, loss)
        # post = 0.5 * 1 + 0.5 * 10 = 5.5
        assert norm.ema[0] == pytest.approx(5.5, rel=1e-9)

    def test_alpha_zero_freezes_ema(self):
        # alpha = 0 -> EMA never updates.
        norm = EMANormalizer(n_losses=1, alpha=0.0)
        norm.normalize(0, torch.tensor(100.0))
        assert norm.ema[0] == 1.0
        norm.normalize(0, torch.tensor(50.0))
        assert norm.ema[0] == 1.0

    def test_alpha_one_replaces_ema_with_raw(self):
        # alpha = 1 -> EMA = raw on every call (no smoothing).
        norm = EMANormalizer(n_losses=1, alpha=1.0)
        norm.normalize(0, torch.tensor(7.5))
        assert norm.ema[0] == pytest.approx(7.5, rel=1e-9)

    def test_multiple_loss_indices_tracked_independently(self):
        norm = EMANormalizer(n_losses=3, alpha=0.5)
        norm.normalize(0, torch.tensor(10.0))
        norm.normalize(2, torch.tensor(20.0))
        # Index 1 untouched.
        assert norm.ema[0] == pytest.approx(5.5, rel=1e-9)
        assert norm.ema[1] == 1.0
        assert norm.ema[2] == pytest.approx(10.5, rel=1e-9)

    def test_converges_to_stationary_raw_value(self):
        # After many updates of the same raw value, EMA should
        # approach that value.
        norm = EMANormalizer(n_losses=1, alpha=0.1)
        for _ in range(500):
            norm.normalize(0, torch.tensor(2.5))
        assert norm.ema[0] == pytest.approx(2.5, rel=1e-3)

    def test_zero_raw_does_not_break_denominator(self):
        # Pathological case: raw = 0 -> EMA tends to 0 -> denominator
        # would be 0 without the 1e-8 floor.  Source adds 1e-8 guard.
        norm = EMANormalizer(n_losses=1, alpha=1.0)  # alpha=1 forces ema = raw
        out = norm.normalize(0, torch.tensor(0.0))
        # Denominator = 0 + 1e-8; loss numerator = 0 -> out = 0.
        assert out.item() == 0.0
        # If the 1e-8 guard were absent we'd get NaN / inf.
        assert math.isfinite(out.item())


# ============================================================================
# Return tensor is still differentiable
# ============================================================================

class TestDifferentiability:

    def test_returned_tensor_carries_grad(self):
        # Tensor with requires_grad through the normalize path:
        # gradient should flow back through the numerator.
        norm = EMANormalizer(n_losses=1, alpha=0.01)
        x = torch.tensor(5.0, requires_grad=True)
        out = norm.normalize(0, x)
        out.backward()
        # Non-zero gradient on x.
        assert x.grad is not None
        assert x.grad.item() != 0.0


# ============================================================================
# get_emas defensive copy
# ============================================================================

class TestGetEmas:

    def test_returns_list_of_floats(self):
        norm = EMANormalizer(n_losses=3)
        snapshot = norm.get_emas()
        assert isinstance(snapshot, list)
        assert all(isinstance(x, float) for x in snapshot)

    def test_returned_list_is_defensive_copy(self):
        norm = EMANormalizer(n_losses=3)
        snapshot = norm.get_emas()
        snapshot[0] = 999.0
        # Internal state untouched.
        assert norm.ema[0] == 1.0

    def test_snapshot_reflects_state_at_call_time(self):
        norm = EMANormalizer(n_losses=2, alpha=0.5)
        norm.normalize(0, torch.tensor(10.0))
        snap = norm.get_emas()
        assert snap[0] == pytest.approx(5.5, rel=1e-9)
        norm.normalize(0, torch.tensor(20.0))
        # snap should not change after a later normalize().
        assert snap[0] == pytest.approx(5.5, rel=1e-9)
