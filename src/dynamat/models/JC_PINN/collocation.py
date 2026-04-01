"""Collocation point sampler for physics loss evaluation."""

import torch
import math


class CollocationSampler:
    """Generate collocation points for physics loss.

    Uniform in ε and T*, log-uniform in ε̇.  Resampled each epoch.

    Args:
        strain_range: (min, max) for strain.
        strain_rate_range: (min, max) for strain rate (/s).
        T_star_range: (min, max) for T*.
        ratio: Collocation-to-data ratio.
    """

    def __init__(self, strain_range, strain_rate_range, T_star_range, ratio=3,
                 fixed: bool = False):
        self.eps_min, self.eps_max = strain_range
        self.edot_min, self.edot_max = max(strain_rate_range[0], 1.0), strain_rate_range[1]
        self.Tstar_min, self.Tstar_max = T_star_range
        self.ratio = ratio
        self.fixed = fixed
        self._cache = None  # Populated on first sample() call when fixed=True

    def sample(self, n_data_points: int, device: torch.device = None):
        """Sample collocation points.

        When ``fixed=True``, points are drawn once and reused every epoch
        to eliminate stochastic gradient noise on the JC parameters.

        Args:
            n_data_points: Number of real data points (collocation = ratio × this).
            device: Torch device.

        Returns:
            (eps_col, edot_col, Tstar_col) — each (M,) tensors.
        """
        if self.fixed and self._cache is not None:
            return self._cache

        M = max(1, int(self.ratio * n_data_points))
        device = device or torch.device("cpu")

        eps = torch.rand(M, device=device) * (self.eps_max - self.eps_min) + self.eps_min

        # Log-uniform sampling for strain rate
        log_min = math.log(self.edot_min)
        log_max = math.log(self.edot_max)
        edot = torch.exp(torch.rand(M, device=device) * (log_max - log_min) + log_min)

        Tstar = torch.rand(M, device=device) * (self.Tstar_max - self.Tstar_min) + self.Tstar_min

        if self.fixed:
            self._cache = (eps, edot, Tstar)

        return eps, edot, Tstar
