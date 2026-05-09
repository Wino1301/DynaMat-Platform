"""Hessian-based uncertainty estimation for JC parameters."""

import logging
from typing import Dict, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class HessianUncertainty:
    """Compute standard errors via Gauss-Newton Hessian of the profile loss.

    Profile residuals: r_i(δ) = σ_JC_i(δ) - σ_obs_i
    Profile loss:      L(δ) = (1/N) Σ r_i²

    Gauss-Newton Hessian (always positive semi-definite):
        H_GN = (2/N) · J^T · J       where J[i,k] = ∂r_i/∂δ_k
    Covariance / SE (δ-space):
        s² = L(δ*) / (N − 5)
        Cov_δ = s² · H_GN⁺           (pinv for degenerate directions)
        SE_δ  = √diag(Cov_δ)
    Chain rule to θ-space through the sigmoid bound transform:
        ∂θ/∂δ = (θ_max - θ_min) · σ(δ) · (1 - σ(δ))

    Why Gauss-Newton (not the true Hessian): training minimizes a joint
    loss (data, phys, bound, ...), so δ* is not a stationary point of the
    profile loss alone. The true ∂²L/∂δ² at a non-stationary point can be
    indefinite, yielding negative covariance diagonals that get clipped to
    zero. J^T J is PSD by construction and gives meaningful SEs even when
    the profile and joint optima disagree.

    Directions truly unidentifiable by the data (e.g. ``m`` when T* is
    small across all tests) surface as very large SE or large correlation,
    not as zeros — exactly the desired diagnostic behaviour.

    Computed on CPU in float64 to avoid CUDA float32 autograd issues with
    ``torch.pow`` near singular inputs.

    Args:
        jc_layer: Trained JCParameterLayer.
        device: Torch device (used for profile loss only; H runs on CPU).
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

        # Gauss-Newton Hessian: H ≈ (2/N) · J^T · J, where
        # J[i,k] = ∂σ_JC_i/∂δ_k is the Jacobian of the JC prediction w.r.t.
        # the unconstrained delta parameters.  Always PSD, numerically
        # stable, and independent of whether δ* is a stationary point of
        # the profile loss.
        delta_star = self.jc_layer.delta.data.cpu().double().clone().requires_grad_(True)

        def predict_fn(d):
            theta = theta_min + (theta_max - theta_min) * torch.sigmoid(d)
            A, B, n, C, m = theta[0], theta[1], theta[2], theta[3], theta[4]
            hardening = A + B * torch.pow(eps_safe, n)
            rate = 1.0 + C * torch.log(edot_safe / edot_ref)
            thermal = 1.0 - torch.pow(Tstar_safe, m)
            return hardening * rate * thermal  # (M,)

        try:
            J = torch.autograd.functional.jacobian(predict_fn, delta_star)
            J = J.detach().numpy()
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Jacobian computation failed: {e}", exc_info=True)
            return self._empty_result(reason=f"jacobian_failed: {e}")

        if np.any(np.isnan(J)) or np.any(np.isinf(J)):
            logger.warning(
                "Jacobian contains NaN/Inf. Returning empty result."
            )
            return self._empty_result(reason="jacobian_nan_inf")

        N_h = J.shape[0]
        H = (2.0 / N_h) * (J.T @ J)

        # Profile loss at optimum (full data, on original device)
        with torch.no_grad():
            sigma_jc_star = self.jc_layer(eps, edot, Tstar)
            L_star = torch.mean((target - sigma_jc_star) ** 2).item()

        # Variance estimate: s² = L* / (N - p)
        p = 5  # number of parameters
        dof = max(n_pts - p, 1)
        s2 = L_star / dof

        # Covariance = s² · H⁻¹.  For unidentifiable directions (near-null
        # eigenvalues of J^T J), naive pinv crushes SE to zero — the
        # opposite of the desired signal.  Apply ridge regularization
        # proportional to the largest eigenvalue so null directions become
        # large finite SEs that loudly flag the unidentifiability.
        eigvals = np.linalg.eigvalsh(H)          # ascending, all ≥ 0 for PSD H
        lam_max = float(eigvals[-1])
        rcond = 1e-10
        ridge = rcond * lam_max
        rank = int(np.sum(eigvals > ridge))
        try:
            H_inv = np.linalg.inv(H + ridge * np.eye(5))
        except np.linalg.LinAlgError:
            logger.warning("Ridge-regularized Hessian still singular — using pinv")
            H_inv = np.linalg.pinv(H + ridge * np.eye(5))
        Cov = s2 * H_inv

        if rank < 5:
            logger.info(
                f"Gauss-Newton H rank-deficient: rank={rank}/5, "
                f"eigvals={eigvals}, λ_max={lam_max:.3e}. "
                f"Unidentifiable directions will show large SE."
            )

        # Standard errors (all PSD → non-negative by construction; floor as safety)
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
            f"Gauss-Newton H: rank={rank}/5, cond={np.linalg.cond(H):.2e}, "
            f"diag={np.diag(H)}, "
            f"SE(θ)={[f'{v:.4f}' for v in se_theta]}"
        )

        return {
            "standard_errors": standard_errors,
            "covariance_matrix": Cov,
            "correlation_matrix": R,
            "hessian_rank": rank,
            "hessian_eigvals": eigvals.tolist(),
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
