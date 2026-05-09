"""JCParameterLayer: bounded JC parameters via sigmoid mapping.

Raw parameters δ ∈ ℝ⁵ (unconstrained nn.Parameter) are mapped to
physical parameters θ = θ_min + (θ_max − θ_min) · σ(δ), where σ is
the logistic sigmoid.

JC equation (standard rate term):
    σ_JC = (A + B·ε^n) · (1 + C·ln(ε̇/ε̇₀)) · (1 − T*^m)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple


class JCParameterLayer(nn.Module):
    """Differentiable Johnson-Cook equation with sigmoid-bounded parameters.

    Args:
        bounds: Dict mapping parameter names to (min, max) tuples.
                Keys must include: 'A', 'B', 'n', 'C', 'm'.
        edot_ref: Reference strain rate ε̇₀ (default 1.0 /s).
    """

    PARAM_NAMES = ("A", "B", "n", "C", "m")

    def __init__(self, bounds: Dict[str, Tuple[float, float]], edot_ref: float = 1.0):
        super().__init__()
        self.edot_ref = edot_ref

        # Store bounds as buffers (not trainable)
        mins = torch.tensor([bounds[p][0] for p in self.PARAM_NAMES], dtype=torch.float32)
        maxs = torch.tensor([bounds[p][1] for p in self.PARAM_NAMES], dtype=torch.float32)
        self.register_buffer("theta_min", mins)
        self.register_buffer("theta_max", maxs)

        # Raw unconstrained parameters δ — initialized at 0 → sigmoid(0)=0.5 → midpoint
        self.delta = nn.Parameter(torch.zeros(5))

    def _bounded_params(self) -> torch.Tensor:
        """Map δ → θ via sigmoid."""
        return self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(self.delta)

    def forward(self, eps: torch.Tensor, edot: torch.Tensor,
                Tstar: torch.Tensor) -> torch.Tensor:
        """Evaluate the standard JC equation.

        Args:
            eps: True strain (N,).
            edot: True strain rate /s (N,).
            Tstar: Homologous temperature (N,).

        Returns:
            σ_JC in MPa (N,).
        """
        theta = self._bounded_params()
        A, B, n, C, m = theta[0], theta[1], theta[2], theta[3], theta[4]

        # Strain hardening: (A + B·ε^n)
        # Clamp eps to avoid numerical issues with fractional exponents
        eps_safe = torch.clamp(eps, min=1e-10)
        hardening = A + B * torch.pow(eps_safe, n)

        # Rate sensitivity: (1 + C·ln(ε̇/ε̇₀))
        edot_safe = torch.clamp(torch.abs(edot), min=self.edot_ref)
        rate = 1.0 + C * torch.log(edot_safe / self.edot_ref)

        # Thermal softening: (1 − T*^m)
        Tstar_safe = torch.clamp(Tstar, min=0.0, max=1.0 - 1e-7)
        thermal = 1.0 - torch.pow(Tstar_safe, m)

        return hardening * rate * thermal

    def get_params(self) -> Dict[str, float]:
        """Return current bounded parameter values as a dict."""
        theta = self._bounded_params().detach().cpu()
        return {name: float(theta[i]) for i, name in enumerate(self.PARAM_NAMES)}

    def get_raw(self) -> Dict[str, float]:
        """Return raw (unbounded) δ values."""
        d = self.delta.detach().cpu()
        return {name: float(d[i]) for i, name in enumerate(self.PARAM_NAMES)}

    def get_sigmoid_values(self) -> Dict[str, float]:
        """Return sigmoid(δ) values — should be ∈ [0.05, 0.95] for well-identified params."""
        s = torch.sigmoid(self.delta).detach().cpu()
        return {name: float(s[i]) for i, name in enumerate(self.PARAM_NAMES)}
