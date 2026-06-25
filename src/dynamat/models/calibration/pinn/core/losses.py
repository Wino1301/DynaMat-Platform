"""Loss functions for JC-PINN training.

Role
----
Pure-function loss primitives consumed by the trainer's three-phase
curriculum.  Each loss has a different gradient-flow signature, which
the trainer relies on to keep the NN and JC parameters learning from
the right signals at the right phases:

================  =====================  ==================================
Function          Gradient flows to      Trainer phase
================  =====================  ==================================
data              NN weights φ only      Phase 1+ (always active)
physics           NN φ AND JC params δ   Phase 2+ (lambda ramps from 0)
jc_direct         JC params δ only       Phase 2+ (lambda ramps from 0)
bound (penalty)   JC params δ only       Phase 2+ (constant lambda)
================  =====================  ==================================

The "off-trajectory physics" variant of the physics loss is applied by
the trainer with the JC tensor detached, giving NN-only gradient flow
— see :mod:`dynamat.models.calibration.pinn.core.training` for that wiring.
The four functions exposed here are gradient-flow-agnostic; the
trainer chooses what to detach.

Ontology Terms
--------------
None — pure-tensor utilities.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — sole consumer; see the
  ``train()`` loop for the per-phase lambda weighting and detach
  strategy that distinguishes on-trajectory from off-trajectory
  physics losses.  The trainer passes ``self.parameter_layer.delta`` into
  :func:`compute_bound_penalty`; this module has no dependency on
  the JC layer class itself.

Public API
----------
- :func:`compute_data_loss`
- :func:`compute_physics_loss`
- :func:`compute_model_direct_loss`
- :func:`compute_bound_penalty`
"""

import torch


def compute_data_loss(
    sigma_nn: torch.Tensor,
    sigma_obs: torch.Tensor,
    w_point: torch.Tensor,
    w_test: float = 1.0,
) -> torch.Tensor:
    """Weighted MSE between NN prediction and observed stress.

    Gradient flows to NN weights φ only — the trainer uses this loss
    to teach the network to fit observed data without contaminating
    the JC parameter δ updates with data-fit signal.

    Parameters
    ----------
    sigma_nn : torch.Tensor
        NN predicted stress, shape ``(N,)``.
    sigma_obs : torch.Tensor
        Observed stress, shape ``(N,)``.
    w_point : torch.Tensor
        Per-point weight (typically a science-window mask blended
        with a smooth ramp), shape ``(N,)``.
    w_test : float, default 1.0
        Per-test weight scalar — used by the trainer to balance tests
        of unequal length.

    Returns
    -------
    torch.Tensor
        Scalar loss tensor.  Normalized by ``max(w_point.sum(), 1.0)``
        so the loss does not collapse to zero when all per-point
        weights are tiny (clamping to 1.0 also prevents division
        amplification when most points are masked out).
    """
    residual = (sigma_nn - sigma_obs) ** 2
    weighted = residual * w_point * w_test
    denom = torch.clamp(w_point.sum(), min=1.0)
    return weighted.sum() / denom


def compute_physics_loss(
    sigma_nn_col: torch.Tensor,
    sigma_model_col: torch.Tensor,
) -> torch.Tensor:
    """MSE between NN and JC predictions at collocation points.

    Gradient flow depends on the trainer's caller.  Standard usage:

    - **On-trajectory physics** — ``sigma_nn_col`` is detached;
      gradient flows only to JC params δ (NN stays data-driven).
    - **Off-trajectory physics** — ``sigma_model_col`` is detached;
      gradient flows only to NN weights φ (NN learns to match JC
      where data doesn't constrain it).

    See ``training.py`` for the exact detach calls.

    Parameters
    ----------
    sigma_nn_col : torch.Tensor
        NN stress at collocation points, shape ``(M,)``.
    sigma_model_col : torch.Tensor
        JC stress at collocation points, shape ``(M,)``.

    Returns
    -------
    torch.Tensor
        Scalar mean-squared error.
    """
    return torch.mean((sigma_nn_col - sigma_model_col) ** 2)


def compute_model_direct_loss(
    sigma_model: torch.Tensor,
    sigma_obs: torch.Tensor,
) -> torch.Tensor:
    """MSE between JC prediction and observed stress at valid-window points.

    Gives JC parameters a direct gradient from observed data,
    bypassing the NN intermediary.  Valid-window points are those
    inside the loading window (``w_point > 0``) — the trainer slices
    them out in :meth:`PINNTrainer._prepare_data`.

    Parameters
    ----------
    sigma_model : torch.Tensor
        JC predicted stress at valid-window points, shape ``(K,)``.
    sigma_obs : torch.Tensor
        Observed stress at valid-window points, shape ``(K,)``.

    Returns
    -------
    torch.Tensor
        Scalar mean-squared error.
    """
    return torch.mean((sigma_model - sigma_obs) ** 2)


def compute_bound_penalty(
    delta: torch.Tensor,
    inner_low: float = 0.10,
    inner_high: float = 0.90,
) -> torch.Tensor:
    """Soft-wall penalty activating only near sigmoid bounds.

    Zero cost when ``sigmoid(δ) ∈ [inner_low, inner_high]``.  Outside
    that corridor the penalty rises quadratically, discouraging
    parameters from drifting to bounds without strong data support.

    The penalty is computed in *sigmoid space* rather than the
    physical θ space, so it is invariant under bound widening: the
    sigmoid stays in ``(0, 1)`` regardless of the physical
    ``(theta_min, theta_max)`` mapping applied downstream.

    Mathematically generic: any sigmoid-bounded parameter tensor will
    do.  The JC-PINN trainer threads
    ``TrainingConfig.sigmoid_corridor`` into both this call and
    :meth:`PINNTrainer._check_convergence`, so "penalty active" and
    "convergence refused" agree exactly.

    Parameters
    ----------
    delta : torch.Tensor
        The unbounded sigmoid-space coordinates — typically
        :attr:`ParameterLayer.delta`, a length-5 :class:`nn.Parameter`.
        Any shape is accepted; the penalty is summed over all elements.
    inner_low : float, default 0.10
        Lower sigmoid threshold below which the quadratic penalty
        activates.  Defaults match
        :data:`TrainingConfig.sigmoid_corridor` so direct callers
        (notebooks, tests) get the canonical band.
    inner_high : float, default 0.90
        Upper sigmoid threshold above which the quadratic penalty
        activates.

    Returns
    -------
    torch.Tensor
        Scalar penalty (sum over all elements of ``delta``).
    """
    sig = torch.sigmoid(delta)
    penalty_low = torch.clamp(inner_low - sig, min=0.0) ** 2
    penalty_high = torch.clamp(sig - inner_high, min=0.0) ** 2
    return torch.sum(penalty_low + penalty_high)
