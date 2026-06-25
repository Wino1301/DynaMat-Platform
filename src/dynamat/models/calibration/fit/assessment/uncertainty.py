"""Jacobian-based covariance and standard errors for a JC least-squares fit.

Role
----
Standard nonlinear-regression uncertainty estimate.  Given a
:class:`FitResult` from :mod:`dynamat.models.calibration.fit.core.fit`,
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
:class:`dynamat.models.calibration.pinn.assessment.HessianUncertainty`; both
write the same ``qudt:standardUncertainty`` triples to the
:class:`dyn:JCParameterCard` plus the same
``dyn:hasIdentifiabilityFlag_M`` flag — so the cross-method
identifiability comparison is apples-to-apples.

Ontology Terms
--------------
None directly read or written.  Outputs feed
:mod:`dynamat.models.calibration.fit.io.writer` which serialises the
standard errors as ``qudt:standardUncertainty`` literals on each
JC-parameter ``qudt:QuantityValue`` BNode and emits
``dyn:hasIdentifiabilityFlag_M`` on the parameter card.

Related Modules
---------------
- :mod:`dynamat.models.calibration.fit.core.fit` — :class:`FitResult` source
  of the Jacobian + residuals.
- :mod:`dynamat.models.calibration.fit.io.writer` — consumes
  :class:`UncertaintyResult.standard_errors` + ``identifiability_flag_m``.
- :mod:`dynamat.models.calibration.pinn.assessment.uncertainty` — torch / autograd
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
        ``s² = Σ r² / (N − p)``.
    identifiability_flags : dict[str, str]
        Per-parameter flag, each one of ``"identified"`` /
        ``"poorly_identified"`` / ``"unidentifiable"`` (see module Notes for
        thresholds).  Generalises the old ``m``-only flag to every model
        parameter (JC: A/B/n/C/m; ZA: C1…).
    identifiability_flag_m : str
        Back-compat alias for ``identifiability_flags["m"]`` (absent →
        ``"unidentifiable"``).
    """

    standard_errors: dict[str, float]
    covariance_matrix: np.ndarray
    correlation_matrix: np.ndarray
    residual_variance: float
    identifiability_flags: dict[str, str]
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
    # Model-driven parameter set: the fit keys result.params by the active
    # model's param_names (JC A/B/n/C/m; ZA C1…); fall back to JC names for a
    # malformed/empty result.
    param_names = list(result.params.keys()) or list(PARAM_NAMES)
    p = len(param_names)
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
    standard_errors = {name: float(se_vals[i]) for i, name in enumerate(param_names)}

    # Correlation matrix
    diag_se = np.sqrt(np.maximum(np.diag(Cov), 1e-20))
    D_inv = np.diag(1.0 / diag_se)
    R = D_inv @ Cov @ D_inv
    np.fill_diagonal(R, 1.0)

    # Per-parameter identifiability flags (generalises the old m-only flag):
    # "unidentifiable" when collinear with another parameter (|corr| > 0.95),
    # "poorly_identified" when the relative SE exceeds 0.5, else "identified".
    identifiability_flags: dict[str, str] = {}
    for idx, name in enumerate(param_names):
        max_corr = max(
            (abs(float(R[idx, j])) for j in range(p) if j != idx),
            default=0.0,
        )
        value = result.params.get(name, 0.0)
        rel_se = (
            standard_errors[name] / abs(value)
            if abs(value) > 1e-12 else float("inf")
        )
        if max_corr > 0.95:
            identifiability_flags[name] = "unidentifiable"
        elif rel_se > 0.5:
            identifiability_flags[name] = "poorly_identified"
        else:
            identifiability_flags[name] = "identified"
    # Back-compat: the JC m-flag is the m entry (absent for ZA-BCC).
    flag_m = identifiability_flags.get("m", "unidentifiable")

    return UncertaintyResult(
        standard_errors=standard_errors,
        covariance_matrix=Cov,
        correlation_matrix=R,
        residual_variance=s2,
        identifiability_flags=identifiability_flags,
        identifiability_flag_m=flag_m,
    )
