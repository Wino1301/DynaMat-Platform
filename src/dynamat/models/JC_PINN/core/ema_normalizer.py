"""EMA loss normalizer for multi-objective training."""

import torch


class EMANormalizer:
    """Exponential Moving Average normalizer for loss balancing.

    Each loss is divided by its running EMA to equalize magnitudes.
    EMA starts at 1.0 and updates with ``torch.no_grad()``.

    Args:
        n_losses: Number of loss terms to track.
        alpha: EMA smoothing factor (0 = no update, 1 = instant).
    """

    def __init__(self, n_losses: int = 4, alpha: float = 0.01):
        self.alpha = alpha
        self.ema = [1.0] * n_losses

    def normalize(self, loss_idx: int, loss_val: torch.Tensor) -> torch.Tensor:
        """Normalize a loss by its EMA and update the running average.

        Args:
            loss_idx: Index of this loss term.
            loss_val: Raw loss tensor (scalar).

        Returns:
            Normalized loss tensor.
        """
        raw = loss_val.detach().item()
        with torch.no_grad():
            self.ema[loss_idx] = (1.0 - self.alpha) * self.ema[loss_idx] + self.alpha * raw
        return loss_val / (self.ema[loss_idx] + 1e-8)

    def get_emas(self):
        """Return current EMA values."""
        return list(self.ema)
