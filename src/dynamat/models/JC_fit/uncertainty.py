"""Jacobian-based covariance and standard errors from least_squares result."""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .jc_model import PARAM_NAMES

logger = logging.getLogger(__name__)


@dataclass
class UncertaintyResult:
    """Uncertainty estimates from the Jacobian of least_squares."""
    standard_errors: Dict[str, float]
    covariance_matrix: np.ndarray      # (5, 5)
    correlation_matrix: np.ndarray     # (5, 5)
    residual_variance: float
    identifiability_flag_m: str


def compute_uncertainty(result) -> UncertaintyResult:
    """Compute covariance and standard errors from a FitResult.

    Uses the Jacobian from scipy.optimize.least_squares:
        s^2 = sum(r^2) / (N - p)
        Cov = s^2 * inv(J^T J)
        SE = sqrt(diag(Cov))

    Args:
        result: FitResult with .jacobian, .residuals, .n_points.

    Returns:
        UncertaintyResult with SE, covariance, correlation, and identifiability flag.
    """
    J = result.jacobian
    r = result.residuals
    p = len(PARAM_NAMES)  # 5
    N = result.n_points

    # Residual variance
    dof = max(N - p, 1)
    s2 = float(np.sum(r ** 2) / dof)

    # Covariance matrix
    JtJ = J.T @ J
    try:
        Cov = s2 * np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        logger.warning("J^T J is singular — using pseudo-inverse")
        Cov = s2 * np.linalg.pinv(JtJ)

    # Standard errors
    se_vals = np.sqrt(np.maximum(np.diag(Cov), 0.0))
    standard_errors = {name: float(se_vals[i]) for i, name in enumerate(PARAM_NAMES)}

    # Correlation matrix
    diag_se = np.sqrt(np.maximum(np.diag(Cov), 1e-20))
    D_inv = np.diag(1.0 / diag_se)
    R = D_inv @ Cov @ D_inv
    np.fill_diagonal(R, 1.0)

    # Identifiability flag for m
    m_idx = PARAM_NAMES.index("m")
    max_corr_m = 0.0
    for i in range(p):
        if i != m_idx:
            max_corr_m = max(max_corr_m, abs(R[m_idx, i]))

    m_value = result.params.get("m", 0.0)
    relative_se = standard_errors["m"] / abs(m_value) if abs(m_value) > 1e-12 else float("inf")

    if max_corr_m > 0.95:
        flag_m = "unidentifiable"
    elif relative_se > 0.5:
        flag_m = "poorly_identified"
    else:
        flag_m = "identified"

    return UncertaintyResult(
        standard_errors=standard_errors,
        covariance_matrix=Cov,
        correlation_matrix=R,
        residual_variance=s2,
        identifiability_flag_m=flag_m,
    )
