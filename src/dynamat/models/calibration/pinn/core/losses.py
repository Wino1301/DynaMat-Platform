"""Loss functions for PINN training.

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
model_direct      JC params δ only       Phase 2+ (lambda ramps from 0)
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
- :func:`build_window_weights`
- :func:`compute_data_loss`
- :func:`compute_physics_loss`
- :func:`compute_model_direct_loss`
- :func:`compute_bound_penalty`
- :func:`compute_temp_flat_penalty`
"""

from __future__ import annotations

from typing import Sequence

import torch

#: Floor on a test's in-window weight sum.  Without it a test whose
#: window is almost entirely masked out divides by a near-zero
#: denominator and its few surviving residuals dominate the campaign.
_WEIGHT_SUM_FLOOR = 1.0

#: Per-test trust scalar.  Declared placeholder pinned at 1.0 — the
#: weighting hook exists so a calibration trust card can drive it, but
#: no card supplies one yet, so every test enters the data loss with
#: equal trust.  Duration balancing is done by the per-test
#: normalization in :func:`build_window_weights`, not by this scalar.
_W_TEST_PLACEHOLDER = 1.0


def build_window_weights(
    w_points: Sequence[torch.Tensor],
    w_tests: Sequence[float] | None = None,
) -> torch.Tensor:
    r"""Normalize per-test window masks into batched data-loss weights.

    Implements

    .. math::
        w^{\mathrm{norm}}_i =
            \frac{w_i \, w^{\mathrm{test}}_k}
                 {\max\left(\sum_{i \in k} w_i,\ 1\right)\, N_{\mathrm{tests}}}

    where :math:`w_i \in \{0, 1\}` is the loader's binary loading-window
    mask at point :math:`i` and :math:`k` is the test that point belongs
    to.  The in-window points of any one test therefore sum to
    :math:`1/N_{\mathrm{tests}}`: a long pulse records more samples inside
    its own window than a short one, and without the per-test division
    the longest tests would take over the data loss.  A longer loading
    duration buys resolution along a curve, not influence over the fit.

    Parameters
    ----------
    w_points : sequence of torch.Tensor
        One binary window mask per test, each shape ``(N_k,)``, in the
        order the caller concatenates its data tensors.  Authored
        upstream by
        :class:`~dynamat.ontology.query.calibration_experiment_loader.CalibrationExperimentLoader`
        and consumed as-is — no re-gating here.
    w_tests : sequence of float, optional
        Per-test trust scalars aligned with ``w_points``.  Defaults to
        ``1.0`` for every test; see ``_W_TEST_PLACEHOLDER``.

    Returns
    -------
    torch.Tensor
        Concatenated normalized weights, shape ``(sum(N_k),)``, ready to
        pass to :func:`compute_data_loss` alongside the batched
        prediction and observation tensors.

    Raises
    ------
    ValueError
        If ``w_points`` is empty, or ``w_tests`` is supplied with a
        different length.
    """
    n_tests = len(w_points)
    if n_tests == 0:
        raise ValueError("build_window_weights requires at least one test")
    if w_tests is None:
        w_tests = [_W_TEST_PLACEHOLDER] * n_tests
    elif len(w_tests) != n_tests:
        raise ValueError(
            f"w_tests has {len(w_tests)} entries but w_points has {n_tests}"
        )

    parts = []
    for w, w_test in zip(w_points, w_tests):
        denom = torch.clamp(w.sum(), min=_WEIGHT_SUM_FLOOR)
        parts.append(w * float(w_test) / (denom * n_tests))
    return torch.cat(parts)


def compute_data_loss(
    sigma_nn: torch.Tensor,
    sigma_obs: torch.Tensor,
    w_norm: torch.Tensor,
) -> torch.Tensor:
    r"""Weighted squared error between NN prediction and observed stress.

    .. math::
        L_{\mathrm{data}} = \sum_i w^{\mathrm{norm}}_i
            \left(\hat\sigma_i - \sigma_{\mathrm{obs},i}\right)^2

    evaluated over every data point of every test at once.  The weights
    already carry the per-test normalization, so this is a plain
    weighted sum, not a further-averaged mean; build them with
    :func:`build_window_weights`.

    Gradient flows to NN weights φ only — ``sigma_obs`` and ``w_norm``
    are constants, so the trainer uses this loss to teach the network to
    fit observed data without contaminating the JC parameter δ updates
    with data-fit signal.

    Parameters
    ----------
    sigma_nn : torch.Tensor
        NN predicted stress for the concatenated campaign, shape ``(N,)``.
    sigma_obs : torch.Tensor
        Observed stress, same shape and point order.
    w_norm : torch.Tensor
        Per-point normalized weights from :func:`build_window_weights`,
        same shape.  Zero outside each test's loading window, so masked
        points contribute nothing.

    Returns
    -------
    torch.Tensor
        Scalar loss tensor.  This is the only one of the five loss terms
        that is weighted, because it is the only one evaluated on tests
        that do not share a common length.
    """
    residual_sq = (sigma_nn - sigma_obs) ** 2
    return (residual_sq * w_norm).sum()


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
    do.  The PINN trainer threads
    ``TrainingConfig.sigmoid_corridor`` into both this call and
    :meth:`PINNTrainer._check_convergence`, so "penalty active" and
    "convergence refused" agree exactly.

    Parameters
    ----------
    delta : torch.Tensor
        The unbounded sigmoid-space coordinates — typically
        :attr:`ParameterLayer.delta`, a length-5 :class:`nn.Parameter`
        (the trainer passes :attr:`ParameterLayer.free_delta` so
        parameters fixed by the user contribute no penalty).  Any shape
        is accepted — including empty, which costs zero; the penalty is
        summed over all elements.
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


def compute_temp_flat_penalty(
    f_temp: torch.Tensor,
    f_temp_ref: torch.Tensor,
) -> torch.Tensor:
    """Flat-temperature prior: penalize ``f_temp`` deviating from its T*=0 value.

    ``mean((f_temp / f_temp_ref - 1)²)`` — the mean squared *fractional*
    deviation of the temperature branch from its reference (cold) value.
    A perfectly flat branch costs zero; a branch drifting x% from its
    cold value costs ~(x/100)² per point, so pathological excursions
    (x1.3-x1.7, the T*-leakage regime) cost 15-45x more than a
    physically plausible thermal trend (<= x1.085 over the SS316
    campaign's T* range).

    The ratio form makes the penalty invariant to the arbitrary scale
    split between the separable branches (the product ``6 x 10`` and
    ``12 x 5`` describe the same surface); only the branch's *shape*
    is penalized.  It is a *prior*, not a constraint: on a dataset
    where T* varies independently, the data-loss gradient from a real
    thermal trend dwarfs the penalty on a few-percent deviation and
    wins.  On the SS316 campaign data — where T* is >99% explained by
    strain and the data loss is indifferent to which branch carries
    the shared variance — the penalty breaks the tie toward the strain
    branch at zero data-fit cost.

    Dimensionless by construction, so callers add it to the total loss
    **without** EMA normalization: renormalizing a satisfiable penalty
    back to O(1) would apply constant flattening pressure regardless of
    how flat the branch already is.

    Parameters
    ----------
    f_temp : torch.Tensor
        Temperature-branch outputs on a T* evaluation grid, shape
        ``(N,)``.  The PINN trainer evaluates
        ``network.branch_Tstar`` on a fixed grid spanning the
        dataset's T* range.
    f_temp_ref : torch.Tensor
        Branch output at the reference temperature, shape ``(1,)`` or
        scalar.  The trainer uses physical ``T* = 0`` (room
        temperature), matching the constitutive convention that the
        thermal factor is 1 there (JC: ``1 - T*^m = 1``).

    Returns
    -------
    torch.Tensor
        Scalar penalty, ``>= 0``; exactly 0 for a flat branch.
    """
    return torch.mean((f_temp / f_temp_ref - 1.0) ** 2)
