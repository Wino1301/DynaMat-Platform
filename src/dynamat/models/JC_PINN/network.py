"""JC-PINN neural network: maps (ε, ε̇, T*) → σ̂ (always positive)."""

from typing import Dict, List

import torch
import torch.nn as nn


class JCPINNNetwork(nn.Module):
    """Feed-forward network for constitutive-space stress prediction.

    Input:  (ε, ε̇, T*) — 3D, internally normalized to ~[0,1].
    Hidden: 3×64 tanh layers.
    Output: σ̂ via softplus (strictly positive).
    """

    def __init__(self, hidden_dims=(64, 64, 64), activation="tanh",
                 output_activation="softplus"):
        super().__init__()
        self.register_buffer("_input_min", None)  # set by set_normalization
        self.register_buffer("_input_range", None)

        act = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        out_act = {"softplus": nn.Softplus, "relu": nn.ReLU}[output_activation]

        layers = []
        in_dim = 3
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(act())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        layers.append(out_act())

        self.net = nn.Sequential(*layers)

        # Activation hook state
        self._activation_stats: List[Dict[str, float]] = []
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def set_normalization(self, eps_range, edot_range, Tstar_range):
        """Store input ranges for normalization.

        ε and T* are linearly scaled to [0, 1].
        ε̇ is log-scaled then linearly normalized (rates span orders of magnitude).

        Args:
            eps_range: (min, max) for strain.
            edot_range: (min, max) for strain rate.
            Tstar_range: (min, max) for T*.
        """
        import math
        log_edot_min = math.log(max(edot_range[0], 1.0))
        log_edot_max = math.log(max(edot_range[1], 1.0 + 1e-8))

        # Determine device from existing parameters
        device = next(self.parameters()).device

        mins = torch.tensor([eps_range[0], log_edot_min, Tstar_range[0]],
                            dtype=torch.float32, device=device)
        ranges = torch.tensor([
            max(eps_range[1] - eps_range[0], 1e-8),
            max(log_edot_max - log_edot_min, 1e-8),
            max(Tstar_range[1] - Tstar_range[0], 1e-8),
        ], dtype=torch.float32, device=device)
        self.register_buffer("_input_min", mins)
        self.register_buffer("_input_range", ranges)

    def forward(self, eps, edot, Tstar):
        """Forward pass.

        Args:
            eps: Strain tensor (N,).
            edot: Strain rate tensor (N,).
            Tstar: Homologous temperature tensor (N,).

        Returns:
            σ̂ tensor (N,) — predicted stress in MPa.
        """
        # Log-scale strain rate before normalization (matches set_normalization)
        log_edot = torch.log(torch.clamp(torch.abs(edot), min=1.0))
        x = torch.stack([eps, log_edot, Tstar], dim=-1)  # (N, 3)
        if self._input_min is not None:
            x = (x - self._input_min) / self._input_range
        out = self.net(x)  # (N, 1)
        return out.squeeze(-1)

    # ------------------------------------------------------------------
    # Activation hooks for network health diagnostics
    # ------------------------------------------------------------------

    def register_activation_hooks(self):
        """Register forward hooks on activation layers to capture stats.

        Hooks record mean, std, and fraction saturated (|val| > 0.95)
        for each tanh activation layer.  Call clear_activation_stats()
        before each forward pass, then get_activation_stats() after.
        """
        self.remove_activation_hooks()
        self._activation_stats = []

        layer_idx = 0
        for i, module in enumerate(self.net):
            if isinstance(module, (nn.Tanh, nn.ReLU, nn.SiLU)):
                tag = layer_idx  # capture for closure
                layer_idx += 1

                def hook_fn(mod, inp, out, _tag=tag):
                    with torch.no_grad():
                        vals = out.detach()
                        self._activation_stats.append({
                            "layer_idx": _tag,
                            "act_mean": vals.mean().item(),
                            "act_std": vals.std().item(),
                            "frac_saturated": (vals.abs() > 0.95).float().mean().item(),
                        })

                h = module.register_forward_hook(hook_fn)
                self._hooks.append(h)

    def get_activation_stats(self) -> List[Dict[str, float]]:
        """Return activation stats collected during the last forward pass."""
        return list(self._activation_stats)

    def clear_activation_stats(self):
        """Clear stored activation stats before the next forward pass."""
        self._activation_stats = []

    def remove_activation_hooks(self):
        """Remove all registered activation hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._activation_stats = []

    def get_linear_layers(self) -> List[nn.Linear]:
        """Return all Linear layers in order (for per-layer gradient norms)."""
        return [m for m in self.net if isinstance(m, nn.Linear)]
