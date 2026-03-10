"""JC-PINN neural network: maps (ε, ε̇, T*) → σ̂ (always positive)."""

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
        self._input_min = None  # set by set_normalization
        self._input_range = None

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

        mins = torch.tensor([eps_range[0], log_edot_min, Tstar_range[0]],
                            dtype=torch.float32)
        ranges = torch.tensor([
            max(eps_range[1] - eps_range[0], 1e-8),
            max(log_edot_max - log_edot_min, 1e-8),
            max(Tstar_range[1] - Tstar_range[0], 1e-8),
        ], dtype=torch.float32)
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
