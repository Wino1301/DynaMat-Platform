"""Four loss functions for JC-PINN training."""

import torch
from typing import Optional


def compute_data_loss(
    sigma_nn: torch.Tensor,
    sigma_obs: torch.Tensor,
    w_point: torch.Tensor,
    w_test: float = 1.0,
) -> torch.Tensor:
    """Weighted MSE between NN prediction and observed stress.

    Gradient flows to NN weights φ only (not JC params δ).

    Args:
        sigma_nn: NN predicted stress (N,).
        sigma_obs: Observed stress (N,).
        w_point: Per-point science-window weight (N,).
        w_test: Per-test weight scalar.
    """
    residual = (sigma_nn - sigma_obs) ** 2
    weighted = residual * w_point * w_test
    denom = torch.clamp(w_point.sum(), min=1.0)
    return weighted.sum() / denom


def compute_physics_loss(
    sigma_nn_col: torch.Tensor,
    sigma_jc_col: torch.Tensor,
) -> torch.Tensor:
    """MSE between NN and JC at collocation points.

    Gradient flows to both φ (NN) and δ (JC params).

    Args:
        sigma_nn_col: NN stress at collocation points (M,).
        sigma_jc_col: JC stress at collocation points (M,).
    """
    return torch.mean((sigma_nn_col - sigma_jc_col) ** 2)


def compute_energy_loss(
    sigma_nn: torch.Tensor,
    edot: torch.Tensor,
    time: torch.Tensor,
    W_spec: torch.Tensor,
    g_ebal: float = 1.0,
    V_s: float = 1.0,
) -> torch.Tensor:
    """Energy balance loss: predicted vs observed specific work.

    W_pred = V_s · ∫ σ̂ · |ε̇| dt  (trapezoidal, scaled by specimen volume)
    W_spec = ∫ σ_obs · |ε̇| dt  (precomputed, same V_s scaling expected)

    The relative-squared-error form is kept for numerical stability
    (W values span orders of magnitude depending on specimen size).

    Args:
        sigma_nn: NN stress predictions (N,).
        edot: Strain rate (N,).
        time: Time array in seconds (N,).
        W_spec: Observed specific work (scalar tensor).
        g_ebal: Energy balance gating weight from g(E_bal).
        V_s: Specimen volume in m³.
    """
    integrand = sigma_nn * torch.abs(edot)
    # Trapezoidal integration
    dt = time[1:] - time[:-1]
    avg_integrand = 0.5 * (integrand[1:] + integrand[:-1])
    W_pred = V_s * torch.sum(avg_integrand * dt)

    return g_ebal * ((W_pred - W_spec) / (torch.abs(W_spec) + 1e-8)) ** 2


def compute_jc_direct_loss(
    sigma_jc: torch.Tensor,
    sigma_obs: torch.Tensor,
) -> torch.Tensor:
    """MSE between JC prediction and observed stress at valid-window data points.

    Gives JC parameters a direct gradient from observed data,
    bypassing the NN intermediary.

    Args:
        sigma_jc: JC predicted stress at valid-window points (K,).
        sigma_obs: Observed stress at valid-window points (K,).
    """
    return torch.mean((sigma_jc - sigma_obs) ** 2)


def compute_reg_loss(jc_layer) -> torch.Tensor:
    """L2 regularization on raw JC parameters δ.

    Keeps δ near 0 (sigmoid midpoint) to prevent extreme parameter values.
    """
    return torch.sum(jc_layer.delta ** 2)


def compute_bound_penalty(
    jc_layer,
    inner_low: float = 0.10,
    inner_high: float = 0.90,
) -> torch.Tensor:
    """Soft-wall penalty that activates only near sigmoid bounds.

    Zero cost when sigmoid(δ) ∈ [inner_low, inner_high].  Outside that
    corridor the penalty rises quadratically, discouraging parameters
    from drifting to bounds without strong data support.

    Args:
        jc_layer: JCParameterLayer with ``.delta`` parameter.
        inner_low:  Lower sigmoid threshold (default 0.10).
        inner_high: Upper sigmoid threshold (default 0.90).

    Returns:
        Scalar penalty (sum over all 5 JC parameters).
    """
    sig = torch.sigmoid(jc_layer.delta)
    penalty_low = torch.clamp(inner_low - sig, min=0.0) ** 2
    penalty_high = torch.clamp(sig - inner_high, min=0.0) ** 2
    return torch.sum(penalty_low + penalty_high)
