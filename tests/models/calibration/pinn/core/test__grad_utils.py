"""Tests for dynamat.models.calibration.pinn.core._grad_utils.

Pure-function torch-parameter gradient utilities lifted from the
trainer (Tier-C F2 of the doc pass).  All three functions are
shape-agnostic and produce plain ``float`` outputs.

Validates that:
- ``grad_norm`` returns the L2 norm of the concatenated gradient
  across an iterable of parameters; matches the closed-form
  ``sqrt(sum(||p.grad||_2^2))``.
- ``grad_norm`` skips parameters whose ``grad`` is ``None``
  (untouched in the latest ``backward()``).
- ``grad_norm`` returns ``0.0`` when no parameter has a gradient.
- ``grad_max`` returns the L∞ norm (max absolute gradient
  component) across all parameters; skips ``None`` grads; returns
  ``0.0`` for the all-None case.
- ``per_layer_grad_norms`` produces one row per Linear layer with
  the documented three keys (``sub_network`` / ``layer`` /
  ``grad_norm``); layers without a weight gradient return 0.0
  for ``grad_norm``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from dynamat.models.calibration.pinn.core._grad_utils import (  # noqa: E402
    grad_max,
    grad_norm,
    per_layer_grad_norms,
)


def _seed_grads(params, value=1.0):
    for p in params:
        p.grad = torch.full_like(p.data, value)


# ============================================================================
# grad_norm
# ============================================================================

class TestGradNorm:

    def test_zero_when_no_grads(self):
        p = nn.Parameter(torch.zeros(5))
        assert grad_norm([p]) == 0.0

    def test_single_param_uniform_grad(self):
        # grad = ones(5) -> norm^2 = 5 -> norm = sqrt(5).
        p = nn.Parameter(torch.zeros(5))
        p.grad = torch.ones(5)
        assert grad_norm([p]) == pytest.approx(5.0 ** 0.5, rel=1e-6)

    def test_two_params_sums_squared_norms(self):
        # p1.grad = ones(3) -> norm^2 = 3
        # p2.grad = ones(4) -> norm^2 = 4
        # total = sqrt(3 + 4) = sqrt(7)
        p1 = nn.Parameter(torch.zeros(3))
        p2 = nn.Parameter(torch.zeros(4))
        p1.grad = torch.ones(3)
        p2.grad = torch.ones(4)
        assert grad_norm([p1, p2]) == pytest.approx(7.0 ** 0.5, rel=1e-6)

    def test_skips_none_grads(self):
        # First param has no grad; only the second contributes.
        p1 = nn.Parameter(torch.zeros(5))  # grad is None
        p2 = nn.Parameter(torch.zeros(5))
        p2.grad = torch.ones(5)
        # Only p2 contributes -> sqrt(5).
        assert grad_norm([p1, p2]) == pytest.approx(5.0 ** 0.5, rel=1e-6)

    def test_empty_iterable_returns_zero(self):
        assert grad_norm([]) == 0.0

    def test_returns_plain_python_float(self):
        p = nn.Parameter(torch.zeros(1))
        p.grad = torch.ones(1)
        assert type(grad_norm([p])) is float


# ============================================================================
# grad_max
# ============================================================================

class TestGradMax:

    def test_zero_when_no_grads(self):
        p = nn.Parameter(torch.zeros(5))
        assert grad_max([p]) == 0.0

    def test_single_param_max(self):
        p = nn.Parameter(torch.zeros(5))
        p.grad = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        assert grad_max([p]) == pytest.approx(5.0, rel=1e-6)

    def test_takes_absolute_value(self):
        p = nn.Parameter(torch.zeros(3))
        p.grad = torch.tensor([-7.0, 2.0, -1.0])
        assert grad_max([p]) == pytest.approx(7.0, rel=1e-6)

    def test_max_across_two_params(self):
        p1 = nn.Parameter(torch.zeros(3))
        p2 = nn.Parameter(torch.zeros(3))
        p1.grad = torch.tensor([1.0, 2.0, 3.0])
        p2.grad = torch.tensor([-10.0, 0.5, 0.5])
        assert grad_max([p1, p2]) == pytest.approx(10.0, rel=1e-6)

    def test_skips_none_grads(self):
        p1 = nn.Parameter(torch.zeros(5))
        p2 = nn.Parameter(torch.zeros(3))
        p2.grad = torch.tensor([1.0, 5.0, 2.0])
        assert grad_max([p1, p2]) == pytest.approx(5.0, rel=1e-6)

    def test_returns_plain_python_float(self):
        p = nn.Parameter(torch.zeros(1))
        p.grad = torch.ones(1)
        assert type(grad_max([p])) is float


# ============================================================================
# per_layer_grad_norms
# ============================================================================

class _StubNetwork:
    """Minimal stand-in for SeparableNetwork.get_linear_layers_named."""

    def __init__(self, layers: list[tuple[str, str, nn.Linear]]):
        self._layers = layers

    def get_linear_layers_named(self):
        return self._layers


class TestPerLayerGradNorms:

    def test_one_row_per_linear_layer(self):
        l1 = nn.Linear(4, 8)
        l2 = nn.Linear(8, 2)
        net = _StubNetwork([("branch_eps", "W1", l1),
                            ("branch_eps", "Wout", l2)])
        rows = per_layer_grad_norms(net)
        assert len(rows) == 2

    def test_documented_keys_per_row(self):
        l1 = nn.Linear(4, 8)
        net = _StubNetwork([("branch_eps", "W1", l1)])
        rows = per_layer_grad_norms(net)
        assert set(rows[0].keys()) == {"sub_network", "layer", "grad_norm"}

    def test_grad_norm_zero_when_weight_grad_none(self):
        l1 = nn.Linear(4, 8)
        net = _StubNetwork([("branch_eps", "W1", l1)])
        # No backward pass run -> weight.grad is None.
        rows = per_layer_grad_norms(net)
        assert rows[0]["grad_norm"] == 0.0

    def test_grad_norm_l2_of_weight_grad(self):
        l1 = nn.Linear(2, 3)
        # weight shape (3, 2); seed all-ones grad -> sqrt(6).
        l1.weight.grad = torch.ones_like(l1.weight)
        net = _StubNetwork([("branch_eps", "W1", l1)])
        rows = per_layer_grad_norms(net)
        assert rows[0]["grad_norm"] == pytest.approx(6.0 ** 0.5, rel=1e-6)

    def test_sub_network_and_layer_propagate(self):
        l1 = nn.Linear(2, 3)
        net = _StubNetwork([("coupling", "Wout", l1)])
        rows = per_layer_grad_norms(net)
        assert rows[0]["sub_network"] == "coupling"
        assert rows[0]["layer"] == "Wout"

    def test_grad_norm_is_python_float(self):
        l1 = nn.Linear(2, 3)
        l1.weight.grad = torch.ones_like(l1.weight)
        net = _StubNetwork([("branch_eps", "W1", l1)])
        rows = per_layer_grad_norms(net)
        assert type(rows[0]["grad_norm"]) is float
