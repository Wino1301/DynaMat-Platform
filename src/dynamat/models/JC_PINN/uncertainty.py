"""Hessian-based uncertainty estimation for JC parameters."""

import logging
from typing import Dict, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class HessianUncertainty:
    """Compute standard errors via profile-likelihood Hessian.

    Profile loss: L_profile(θ) = MSE(σ_JC(θ), σ_obs)
    evaluated at valid-window data points against observed stress.

    Hessian → Covariance → SE:
        s² = L_profile(θ*) / (N − 5)
        Cov = s² · H⁻¹
        SE = √diag(Cov)

    The Hessian is always computed on CPU in float64 to avoid CUDA
    numerical issues with ``torch.pow`` in the second backward pass.

    Args:
        jc_layer: Trained JCParameterLayer.
        device: Torch device (used for profile loss only; Hessian runs on CPU).
    """

    def __init__(self, jc_layer, device="cpu", **kwargs):
        self.jc_layer = jc_layer
        self.device = torch.device(device)

    def compute(
        self,
        eps: torch.Tensor,
        edot: torch.Tensor,
        Tstar: torch.Tensor,
        sigma_obs: torch.Tensor = None,
        n_col: int = 10000,
    ) -> Dict:
        """Compute Hessian-based uncertainty estimates.

        Args:
            eps: Strain points (M,).
            edot: Strain rate points (M,).
            Tstar: T* points (M,).
            sigma_obs: Observed stress (M,). If provided, profile loss
                is computed against data; otherwise falls back to zeros.
            n_col: Number of points (used for DoF calculation).

        Returns:
            Dict with keys:
                'standard_errors': {A: se, B: se, ...}
                'covariance_matrix': 5×5 numpy array
                'correlation_matrix': 5×5 numpy array
                'profile_loss': float
                'identifiability_flag_m': str
        """
        if sigma_obs is None:
            sigma_obs = torch.zeros_like(eps)

        target = sigma_obs.detach()
        n_pts = len(eps)

        # Subsample for Hessian efficiency (full data not needed for curvature)
        max_hessian_pts = 20000
        if n_pts > max_hessian_pts:
            idx = np.random.choice(n_pts, max_hessian_pts, replace=False)
            idx.sort()
            eps_h = eps[idx]
            edot_h = edot[idx]
            Tstar_h = Tstar[idx]
            target_h = target[idx]
        else:
            eps_h = eps
            edot_h = edot
            Tstar_h = Tstar
            target_h = target

        # Move to CPU float64 for Hessian numerical stability.
        # CUDA float32 autograd through torch.pow(x, n) with small x
        # can produce NaN in the second backward pass.
        # Clamp floors must be strictly positive for torch.pow(x, n) to
        # have finite second derivatives: d²(x^n)/dn² = x^n·ln(x)² which
        # is NaN at x=0 because ln(0)=-inf.
        eps_safe = torch.clamp(eps_h, min=1e-6).cpu().double()
        edot_safe = torch.clamp(
            torch.abs(edot_h), min=self.jc_layer.edot_ref,
        ).cpu().double()
        Tstar_safe = torch.clamp(Tstar_h, min=1e-6, max=1.0 - 1e-7).cpu().double()
        target_cpu = target_h.cpu().double()

        # Buffers on CPU float64
        theta_min = self.jc_layer.theta_min.cpu().double()
        theta_max = self.jc_layer.theta_max.cpu().double()
        edot_ref = self.jc_layer.edot_ref

        # Compute Hessian at current δ* using inline JC (preserves autograd graph)
        delta_star = self.jc_layer.delta.data.cpu().double().clone().requires_grad_(True)

        def loss_fn(d):
            theta = theta_min + (theta_max - theta_min) * torch.sigmoid(d)
            A, B, n, C, m = theta[0], theta[1], theta[2], theta[3], theta[4]
            hardening = A + B * torch.pow(eps_safe, n)
            rate = 1.0 + C * torch.log(edot_safe / edot_ref)
            thermal = 1.0 - torch.pow(Tstar_safe, m)
            sigma_jc = hardening * rate * thermal
            return torch.mean((target_cpu - sigma_jc) ** 2)

        try:
            H = torch.autograd.functional.hessian(loss_fn, delta_star)
            H = H.detach().numpy()
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Hessian computation failed: {e}", exc_info=True)
            return self._empty_result(reason=f"hessian_failed: {e}")

        # Check for NaN/Inf in Hessian
        if np.any(np.isnan(H)) or np.any(np.isinf(H)):
            logger.warning(
                f"Hessian contains NaN/Inf (diag={np.diag(H)}). "
                "Returning empty result."
            )
            return self._empty_result(reason="hessian_nan_inf")

        # Profile loss at optimum (full data, on original device)
        with torch.no_grad():
            sigma_jc_star = self.jc_layer(eps, edot, Tstar)
            L_star = torch.mean((target - sigma_jc_star) ** 2).item()

        # Variance estimate: s² = L* / (N - p)
        p = 5  # number of parameters
        dof = max(n_pts - p, 1)
        s2 = L_star / dof

        # Covariance = s² · H⁻¹
        try:
            H_inv = np.linalg.inv(H)
            Cov = s2 * H_inv
        except np.linalg.LinAlgError:
            logger.warning("Hessian is singular — using pseudo-inverse")
            H_inv = np.linalg.pinv(H)
            Cov = s2 * H_inv

        # Standard errors
        diag_cov = np.diag(Cov)
        se_raw = np.sqrt(np.maximum(diag_cov, 0.0))

        # Map SE from δ-space to θ-space via chain rule:
        # ∂θ/∂δ = (θ_max - θ_min) · σ(δ) · (1 - σ(δ))
        sig_vals = torch.sigmoid(self.jc_layer.delta).detach().cpu().numpy()
        theta_min_np = self.jc_layer.theta_min.cpu().numpy()
        theta_max_np = self.jc_layer.theta_max.cpu().numpy()
        jacobian = (theta_max_np - theta_min_np) * sig_vals * (1.0 - sig_vals)

        se_theta = se_raw * np.abs(jacobian)

        param_names = list(self.jc_layer.PARAM_NAMES)
        standard_errors = {name: float(se_theta[i]) for i, name in enumerate(param_names)}

        # Correlation matrix
        diag_se = np.sqrt(np.maximum(diag_cov, 1e-20))
        R = Cov / np.outer(diag_se, diag_se)
        np.fill_diagonal(R, 1.0)

        # Identifiability flag for m
        m_idx = param_names.index("m")
        max_corr_m = 0.0
        for i in range(5):
            if i != m_idx:
                max_corr_m = max(max_corr_m, abs(R[m_idx, i]))

        if max_corr_m > 0.95:
            flag_m = "unidentifiable"
        elif sig_vals[m_idx] < 0.05 or sig_vals[m_idx] > 0.95:
            flag_m = "prior_dominated"
        else:
            flag_m = "identified"

        logger.info(
            f"Hessian: cond={np.linalg.cond(H):.2e}, "
            f"diag={np.diag(H)}, "
            f"SE(θ)={[f'{v:.4f}' for v in se_theta]}"
        )

        return {
            "standard_errors": standard_errors,
            "covariance_matrix": Cov,
            "correlation_matrix": R,
            "profile_loss": L_star,
            "identifiability_flag_m": flag_m,
        }

    @staticmethod
    def _empty_result(reason: str = "unknown") -> Dict:
        names = ("A", "B", "n", "C", "m")
        return {
            "standard_errors": {n: float("nan") for n in names},
            "covariance_matrix": np.full((5, 5), float("nan")),
            "correlation_matrix": np.full((5, 5), float("nan")),
            "profile_loss": float("nan"),
            "identifiability_flag_m": "unidentifiable",
            "failed": True,
            "failure_reason": reason,
        }
