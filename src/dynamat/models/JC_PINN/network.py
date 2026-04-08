"""JC-PINN neural network: maps (ε, ε̇, T*) → σ̂ (always positive).

Two architectures:
  - JCPINNNetwork: Standard MLP (3→hidden→1).
  - SeparableNetwork: Multiplicative 1D branches + additive coupling correction.
    σ̂ = softplus(f_ε(ε) × f_rate(ε̇) × f_temp(T*) + δ(ε, ε̇, T*))
"""

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


# ======================================================================
# Shared helpers
# ======================================================================

_ACT_MAP = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}
_OUT_ACT_MAP = {"softplus": nn.Softplus, "relu": nn.ReLU}


def _compute_norm_buffers(eps_range, edot_range, Tstar_range, device):
    """Return (mins, ranges) tensors for input normalization."""
    log_edot_min = math.log(max(edot_range[0], 1.0))
    log_edot_max = math.log(max(edot_range[1], 1.0 + 1e-8))
    mins = torch.tensor(
        [eps_range[0], log_edot_min, Tstar_range[0]],
        dtype=torch.float32, device=device,
    )
    ranges = torch.tensor([
        max(eps_range[1] - eps_range[0], 1e-8),
        max(log_edot_max - log_edot_min, 1e-8),
        max(Tstar_range[1] - Tstar_range[0], 1e-8),
    ], dtype=torch.float32, device=device)
    return mins, ranges


def _normalize_inputs(eps, edot, Tstar, input_min, input_range):
    """Log-scale ε̇, stack, and normalize to ~[0,1]."""
    log_edot = torch.log(torch.clamp(torch.abs(edot), min=1.0))
    x = torch.stack([eps, log_edot, Tstar], dim=-1)  # (N, 3)
    if input_min is not None:
        x = (x - input_min) / input_range
    return x


def _build_sequential(in_dim, hidden_dims, act_cls, out_dim=1,
                       out_act_cls=None):
    """Build a Sequential stack: Linear-Act-...-Linear[-OutAct]."""
    layers: list = []
    d = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(act_cls())
        d = h
    layers.append(nn.Linear(d, out_dim))
    if out_act_cls is not None:
        layers.append(out_act_cls())
    return nn.Sequential(*layers)


def _register_act_hooks(sequential, stats_list, hooks_list, tag_offset=0):
    """Register activation-stat hooks on all activation layers in a Sequential."""
    layer_idx = tag_offset
    for module in sequential:
        if isinstance(module, (nn.Tanh, nn.ReLU, nn.SiLU, nn.Softplus)):
            tag = layer_idx
            layer_idx += 1

            def hook_fn(mod, inp, out, _tag=tag):
                with torch.no_grad():
                    vals = out.detach()
                    stats_list.append({
                        "layer_idx": _tag,
                        "act_mean": vals.mean().item(),
                        "act_std": vals.std().item(),
                        "frac_saturated": (vals.abs() > 0.95).float().mean().item(),
                    })

            hooks_list.append(module.register_forward_hook(hook_fn))
    return layer_idx


# ======================================================================
# JCPINNNetwork — standard MLP
# ======================================================================

class JCPINNNetwork(nn.Module):
    """Feed-forward network for constitutive-space stress prediction.

    Input:  (ε, ε̇, T*) — 3D, internally normalized to ~[0,1].
    Hidden: 3×64 tanh layers (default).
    Output: σ̂ via softplus (strictly positive).
    """

    def __init__(self, hidden_dims=(64, 64, 64), activation="tanh",
                 output_activation="softplus"):
        super().__init__()
        self.register_buffer("_input_min", None)
        self.register_buffer("_input_range", None)

        act = _ACT_MAP[activation]
        out_act = _OUT_ACT_MAP[output_activation]
        self.net = _build_sequential(3, hidden_dims, act, out_dim=1,
                                     out_act_cls=out_act)

        self._activation_stats: List[Dict[str, float]] = []
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def set_normalization(self, eps_range, edot_range, Tstar_range):
        """Store input ranges for normalization."""
        device = next(self.parameters()).device
        mins, ranges = _compute_norm_buffers(eps_range, edot_range,
                                             Tstar_range, device)
        self.register_buffer("_input_min", mins)
        self.register_buffer("_input_range", ranges)

    def forward(self, eps, edot, Tstar):
        """Forward pass: (ε, ε̇, T*) → σ̂ (N,)."""
        x = _normalize_inputs(eps, edot, Tstar,
                              self._input_min, self._input_range)
        return self.net(x).squeeze(-1)

    # ------------------------------------------------------------------
    # Activation hooks for network health diagnostics
    # ------------------------------------------------------------------

    def register_activation_hooks(self):
        """Register forward hooks on activation layers to capture stats."""
        self.remove_activation_hooks()
        _register_act_hooks(self.net, self._activation_stats, self._hooks)

    def get_activation_stats(self) -> List[Dict[str, float]]:
        return list(self._activation_stats)

    def clear_activation_stats(self):
        # Clear in-place so hook closures still reference the same list
        self._activation_stats.clear()

    def remove_activation_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._activation_stats.clear()

    def get_linear_layers(self) -> List[nn.Linear]:
        """Return all Linear layers in order (for per-layer gradient norms)."""
        return [m for m in self.net if isinstance(m, nn.Linear)]


# ======================================================================
# SeparableNetwork — multiplicative backbone + coupling correction
# ======================================================================

class SeparableNetwork(nn.Module):
    """Separable-backbone network for constitutive-space stress prediction.

    Architecture::

        σ̂ = softplus( f_ε(ε) × f_rate(ε̇) × f_temp(T*) + δ(ε, ε̇, T*) )

    Each 1D branch (f_ε, f_rate, f_temp) receives a single normalized
    scalar and outputs a positive factor via softplus.  Because each
    branch sees its input's full range across all tests, the network can
    generalize to unseen (ε, ε̇, T*) combinations — the key advantage
    over a monolithic MLP when training data is on-trajectory only.

    The coupling network δ captures non-separable deviations (e.g.
    strain-rate–temperature interaction) where data supports them.
    Its output is unconstrained (can be positive or negative).

    Args:
        branch_dims: Hidden layer widths for each 1D branch.
        coupling_dims: Hidden layer widths for the 3→1 coupling network.
        activation: Hidden activation function name.
        output_activation: Final output activation (applied to the sum).
    """

    def __init__(
        self,
        branch_dims: Tuple[int, ...] = (32, 32),
        coupling_dims: Tuple[int, ...] = (16, 16),
        activation: str = "silu",
        output_activation: str = "softplus",
    ):
        super().__init__()
        self.register_buffer("_input_min", None)
        self.register_buffer("_input_range", None)

        act = _ACT_MAP[activation]
        out_act = _OUT_ACT_MAP[output_activation]

        # 1D branches: scalar → softplus-positive factor
        self.branch_eps = _build_sequential(
            1, branch_dims, act, out_dim=1, out_act_cls=nn.Softplus,
        )
        self.branch_edot = _build_sequential(
            1, branch_dims, act, out_dim=1, out_act_cls=nn.Softplus,
        )
        self.branch_Tstar = _build_sequential(
            1, branch_dims, act, out_dim=1, out_act_cls=nn.Softplus,
        )

        # Coupling network: (ε, ε̇, T*) → raw correction scalar
        self.coupling = _build_sequential(
            3, coupling_dims, act, out_dim=1, out_act_cls=None,
        )

        # Final output activation
        self.out_act = out_act()

        self._activation_stats: List[Dict[str, float]] = []
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def set_normalization(self, eps_range, edot_range, Tstar_range):
        """Store input ranges for normalization."""
        device = next(self.parameters()).device
        mins, ranges = _compute_norm_buffers(eps_range, edot_range,
                                             Tstar_range, device)
        self.register_buffer("_input_min", mins)
        self.register_buffer("_input_range", ranges)

    def forward(self, eps, edot, Tstar):
        """Forward pass: (ε, ε̇, T*) → σ̂ (N,).

        Computes the multiplicative backbone and additive coupling,
        then applies softplus to ensure positivity.
        """
        x = _normalize_inputs(eps, edot, Tstar,
                              self._input_min, self._input_range)

        # 1D branches — each receives a single normalized feature
        f_eps = self.branch_eps(x[..., 0:1]).squeeze(-1)       # (N,)
        f_edot = self.branch_edot(x[..., 1:2]).squeeze(-1)     # (N,)
        f_Tstar = self.branch_Tstar(x[..., 2:3]).squeeze(-1)   # (N,)

        # Coupling correction — receives all 3 features
        delta = self.coupling(x).squeeze(-1)                   # (N,)

        # Multiplicative backbone + additive correction → softplus
        return self.out_act(f_eps * f_edot * f_Tstar + delta)

    # ------------------------------------------------------------------
    # Activation hooks
    # ------------------------------------------------------------------

    def register_activation_hooks(self):
        """Register forward hooks on activation layers in all sub-networks."""
        self.remove_activation_hooks()
        offset = 0
        for seq in (self.branch_eps, self.branch_edot,
                    self.branch_Tstar, self.coupling):
            offset = _register_act_hooks(
                seq, self._activation_stats, self._hooks, tag_offset=offset,
            )

    def get_activation_stats(self) -> List[Dict[str, float]]:
        return list(self._activation_stats)

    def clear_activation_stats(self):
        self._activation_stats.clear()

    def remove_activation_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._activation_stats.clear()

    def get_linear_layers(self) -> List[nn.Linear]:
        """Return all Linear layers across all sub-networks."""
        linears = []
        for seq in (self.branch_eps, self.branch_edot,
                    self.branch_Tstar, self.coupling):
            linears.extend(m for m in seq if isinstance(m, nn.Linear))
        return linears
