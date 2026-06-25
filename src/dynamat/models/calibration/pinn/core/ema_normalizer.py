"""EMA loss normalizer for multi-objective JC-PINN training.

Role
----
Equalizes loss-term magnitudes across the five JC-PINN losses (data,
physics, jc_direct, phys_off, bound) by dividing each by its running
exponential moving average.  Without normalization, losses with
naturally-larger raw values would dominate the gradient signal even
when their relative importance (set by the lambda schedule in
:mod:`dynamat.models.calibration.pinn.core.training`) is small.

Ontology Terms
--------------
None — pure-numeric utility consumed only by the trainer.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — sole consumer; calls
  :meth:`EMANormalizer.normalize` once per loss term per epoch.
- :mod:`dynamat.models.calibration.pinn.core.losses` — produces the raw loss
  tensors that flow through this normalizer.

Public API
----------
- :class:`EMANormalizer`
"""

import torch


class EMANormalizer:
    """Exponential Moving Average normalizer for loss balancing.

    Each loss is divided by its running EMA so that all normalized
    losses carry roughly the same magnitude regardless of their raw
    scale.  EMAs start at 1.0 and update under :func:`torch.no_grad`
    so the running average itself does not contribute to gradients.

    Parameters
    ----------
    n_losses : int, default 5
        Number of loss terms to track.  Default matches the trainer's
        5-loss schedule (data, physics-on, jc_direct, physics-off,
        bound).
    alpha : float, default 0.01
        EMA smoothing factor in ``(0, 1]``.  ``0`` disables updates
        (EMA frozen at initial value); ``1`` makes the EMA equal to
        the latest raw value (no smoothing).  Trainer default is
        ``0.01`` (≈100-epoch effective window).

    Attributes
    ----------
    alpha : float
        Stored smoothing factor.
    ema : list[float]
        Per-loss running averages, length ``n_losses``.

    Notes
    -----
    A small constant ``1e-8`` is added to the EMA in the denominator
    of :meth:`normalize` to guard against division by zero in the
    pathological case of a loss term being identically zero.
    """

    def __init__(self, n_losses: int = 5, alpha: float = 0.01):
        self.alpha = alpha
        self.ema = [1.0] * n_losses

    def normalize(self, loss_idx: int, loss_val: torch.Tensor) -> torch.Tensor:
        """Normalize a loss by its EMA and update the running average.

        Parameters
        ----------
        loss_idx : int
            Index of this loss term in ``self.ema``.
        loss_val : torch.Tensor
            Raw scalar loss tensor (must be 0-d or have a single
            element so ``.item()`` works).

        Returns
        -------
        torch.Tensor
            Normalized loss tensor (raw value divided by current EMA);
            still differentiable, since only the EMA update path is
            wrapped in ``torch.no_grad``.
        """
        raw = loss_val.detach().item()
        with torch.no_grad():
            self.ema[loss_idx] = (1.0 - self.alpha) * self.ema[loss_idx] + self.alpha * raw
        return loss_val / (self.ema[loss_idx] + 1e-8)

    def get_emas(self) -> list[float]:
        """Return a copy of the current EMA values.

        Returns
        -------
        list[float]
            Snapshot of ``self.ema`` (defensive copy — caller mutation
            does not affect internal state).
        """
        return list(self.ema)

    def state_dict(self) -> dict:
        """Return a serialisable snapshot of the normalizer state.

        Symmetric with ``torch.nn.Module.state_dict`` /
        ``torch.optim.Optimizer.state_dict`` — intended to be saved
        inside a training checkpoint and restored on warm-start so
        that the loss balancing resumes exactly where it left off
        (no EMA cold-start transient).

        Returns
        -------
        dict
            Defensive copy containing ``alpha`` (smoothing factor) and
            ``ema`` (per-loss running averages).
        """
        return {"alpha": self.alpha, "ema": list(self.ema)}

    def load_state_dict(self, state: dict) -> None:
        """Restore normalizer state from a prior :meth:`state_dict`.

        Parameters
        ----------
        state : dict
            Dictionary produced by :meth:`state_dict`.  Must contain
            ``alpha`` (float) and ``ema`` (list of floats whose length
            equals the normalizer's ``n_losses``).

        Raises
        ------
        ValueError
            If ``ema`` length does not match the current
            ``len(self.ema)`` (would silently desync loss-index ↔ EMA
            mapping).
        """
        ema = list(state["ema"])
        if len(ema) != len(self.ema):
            raise ValueError(
                f"ema length mismatch: expected {len(self.ema)}, got {len(ema)}"
            )
        self.alpha = float(state["alpha"])
        self.ema = ema
