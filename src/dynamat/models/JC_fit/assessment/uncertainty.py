"""Jacobian-based covariance and standard errors for a JC least-squares fit.

Role
----
Standard nonlinear-regression uncertainty estimate.  Given a
:class:`FitResult` from :mod:`dynamat.models.JC_fit.core.fit`,
computes:

- **Residual variance** ``s² = Σ r² / (N − p)``.
- **Covariance matrix** ``Cov = s² · (JᵀJ)⁻¹`` with a pseudo-inverse
  fallback when ``JᵀJ`` is singular.
- **Standard errors** ``SE = √diag(Cov)``.
- **Correlation matrix** ``R = D⁻¹ · Cov · D⁻¹`` (diagonal forced to 1
  in case of small-SE numerical noise).
- **Identifiability flag for m** — classifies the thermal-softening
  exponent as ``"identified"`` / ``"poorly_identified"`` /
  ``"unidentifiable"`` based on its correlation with other parameters
  and its relative standard error.

This is the JC_fit counterpart of
:class:`dynamat.models.JC_PINN.assessment.HessianUncertainty`; both
write the same ``qudt:standardUncertainty`` triples to the
:class:`dyn:JCParameterCard` plus the same
``dyn:hasIdentifiabilityFlag_M`` flag — so the cross-method
identifiability comparison is apples-to-apples.

Ontology Terms
--------------
None directly read or written.  Outputs feed
:mod:`dynamat.models.JC_fit.io.writer` which serialises the
standard errors as ``qudt:standardUncertainty`` literals on each
JC-parameter ``qudt:QuantityValue`` BNode and emits
``dyn:hasIdentifiabilityFlag_M`` on the parameter card.

Related Modules
---------------
- :mod:`dynamat.models.JC_fit.core.fit` — :class:`FitResult` source
  of the Jacobian + residuals.
- :mod:`dynamat.models.JC_fit.io.writer` — consumes
  :class:`UncertaintyResult.standard_errors` + ``identifiability_flag_m``.
- :mod:`dynamat.models.JC_PINN.assessment.uncertainty` — torch / autograd
  Hessian sibling; produces the same fields from a different
  computation path.

Public API
----------
- :class:`UncertaintyResult`
- :func:`compute_uncertainty`

Notes
-----
**Identifiability thresholds.**  The flag is "unidentifiable" when
``max |R_mi|`` (over the other four parameters) exceeds 0.95 —
strong correlation indicates the fit can trade ``m`` for another
parameter with negligible cost change.  It's "poorly_identified" when
``SE(m) / |m| > 0.5`` — large relative SE indicates ``m`` is weakly
determined by the data.  Otherwise "identified".  These thresholds
match JC_PINN's same flag computation so the cross-method comparison
agrees on what counts as a problem.
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core.jc_model import PARAM_NAMES

if TYPE_CHECKING:
    from ..core.fit import FitResult

logger = logging.getLogger(__name__)


@dataclass
class UncertaintyResult:
    """Jacobian-based uncertainty estimates for a JC fit.

    Attributes
    ----------
    standard_errors : dict[str, float]
        ``√diag(Cov)`` keyed by parameter name.
    covariance_matrix : np.ndarray
        Parameter covariance estimate, shape ``(5, 5)``.
    correlation_matrix : np.ndarray
        Parameter correlation matrix, shape ``(5, 5)``; diagonal
        forced to 1.0 to absorb small-SE numerical noise.
    residual_variance : float
        ``s² = Σ r² / (N − 5)``.
    identifiability_flag_m : str
        One of ``"identified"``, ``"poorly_identified"``,
        ``"unidentifiable"`` (see module Notes for thresholds).
    """

    standard_errors: dict[str, float]
    covariance_matrix: np.ndarray
    correlation_matrix: np.ndarray
    residual_variance: float
    identifiability_flag_m: str


def compute_uncertainty(result: "FitResult") -> UncertaintyResult:
    """Compute covariance and standard errors from a fit result.

    Uses the Jacobian + residuals returned by ``scipy.optimize.least_squares``:

    .. math::
       s^2 = \\frac{1}{N - p} \\sum r^2, \\quad
       \\text{Cov} = s^2 (J^T J)^{-1}, \\quad
       \\text{SE} = \\sqrt{\\text{diag}(\\text{Cov})}

    Parameters
    ----------
    result : FitResult
        Must carry ``.jacobian`` (shape ``(N, p)``), ``.residuals``
        (shape ``(N,)``), ``.n_points`` (``N``), and ``.params``
        (for the identifiability flag's relative-SE comparison).

    Returns
    -------
    UncertaintyResult
        Standard errors, covariance, correlation, residual variance,
        and ``identifiability_flag_m``.

    Notes
    -----
    When ``JᵀJ`` is singular the function falls back to ``pinv`` and
    logs a warning rather than raising — keeps the assessor usable
    even when the Jacobian is rank-deficient (e.g. one parameter at
    a bound).  Downstream consumers should still treat a warning here
    as a calibration smell.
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
