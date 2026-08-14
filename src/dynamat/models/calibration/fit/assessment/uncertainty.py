"""Jacobian-based covariance and standard errors for a JC least-squares fit.

Role
----
Standard nonlinear-regression uncertainty estimate.  Given a
:class:`FitResult` from :mod:`dynamat.models.calibration.fit.core.fit`,
computes:

- **Residual variance** ``s² = Σ r² / (N − p)``, where ``N`` is
  ``FitResult.n_effective`` — the points inside their test's loading
  window, not the full array length (see Notes).
- **Covariance matrix** ``Cov = s² · (JᵀJ)⁻¹`` with a pseudo-inverse
  fallback when ``JᵀJ`` is singular.
- **Standard errors** ``SE = √diag(Cov)``.
- **Correlation matrix** ``R = D⁻¹ · Cov · D⁻¹`` (diagonal forced to 1
  in case of small-SE numerical noise).
- **Identifiability flag for m** — classifies the thermal-softening
  exponent as ``"identified"`` / ``"poorly_identified"`` /
  ``"unidentifiable"`` based on its correlation with other parameters
  and its relative standard error.

This is the Fit counterpart of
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
match the PINN's same flag computation so the cross-method comparison
agrees on what counts as a problem.

**Degrees of freedom count weighted observations, not array length.**
The fit's residual vector spans every point of every test, but
``w_point`` is a binary loading-window mask, so points outside the
window carry weight zero and contribute exactly nothing to ``Σ r²``.
Dividing by ``len(residuals) − p`` would therefore deflate ``s²`` by the
in-window fraction and shrink every standard error by its square root.
On the 24-test SS316 campaign, 50.8 % of samples are in-window, so every
reported SE came out a factor 0.713 too small.  That is a direct error in
the published error bar, and because the middle identifiability tier is
the relative-SE test ``SE/|θ| > 0.5``, a deflation of this size can also
flip a flag — on SS316 it does not, since the four flagged parameters
trip the 0.95 correlation route instead.  ``FitResult.n_effective``
carries the honest count.
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from dynamat.models.constitutive import JOHNSON_COOK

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
        ``"poorly_identified"`` / ``"unidentifiable"`` / ``"fixed"``
        (see module Notes for thresholds).  Generalises the old
        ``m``-only flag to every model parameter (JC: A/B/n/C/m; ZA:
        C1…).  ``"fixed"`` means the parameter was pinned rather than
        estimated, so identifiability does not apply — it matches the
        PINN's vocabulary for the same situation.
    identifiability_flag_m : str
        Back-compat alias for ``identifiability_flags["m"]``, scoped to
        the Johnson-Cook thermal-softening exponent.  ``""`` when the
        model has no ``m`` (Zerilli-Armstrong BCC) — a model without the
        parameter gets *no claim*, not a default verdict.  Note ZA-FCC's
        ``m`` is the strain exponent, a different quantity; the writer
        emits ``dyn:hasIdentifiabilityFlag_M`` for the Johnson-Cook
        family only.  Every model's per-parameter flags travel in
        ``identifiability_flags``.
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
        Must carry ``.jacobian`` (shape ``(N, p_free)``), ``.residuals``
        (shape ``(N,)``), ``.n_points`` (``N``), and ``.params``
        (for the identifiability flag's relative-SE comparison).
        ``.fixed_params`` names the subset that was pinned rather than
        fitted; it is read defensively (absent → nothing fixed) so a
        :class:`FitResult` built by older code still works.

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

    **Fixed parameters.**  Anything in ``result.fixed_params`` was never
    optimised: it has no Jacobian column, consumes no degree of freedom,
    and gets ``SE = 0`` with flag ``"fixed"``.  ``p`` in ``s² = Σr²/(N −
    p)`` counts the free subset only — which is why fixing a parameter
    must remove it from the optimised vector rather than pin its bounds.
    A pinned-by-bounds parameter would keep its (near-zero) column,
    making ``JᵀJ`` singular *and* leaving ``p`` overcounted, so every
    other parameter's SE would come out wrong too.  The returned
    matrices are padded back to the full parameter set, so callers can
    keep indexing them positionally against the model's parameter order.
    """
    J = result.jacobian
    r = result.residuals
    # Model-driven parameter set: the fit keys result.params by the active
    # model's param_names (JC A/B/n/C/m; ZA C1…); fall back to JC names for a
    # malformed/empty result.
    param_names = list(result.params.keys()) or list(JOHNSON_COOK.param_names)

    # Fixed parameters were never optimised: the Jacobian has no column
    # for them, they consume no degree of freedom, and their standard
    # error is exactly 0.  Everything below is computed over the FREE
    # subset and expanded back to the full parameter set at the end, so
    # the returned matrices stay indexable by ``param_names``.
    fixed = dict(getattr(result, "fixed_params", None) or {})
    free_names = [name for name in param_names if name not in fixed]
    p = len(free_names)

    # Observation count for the residual variance is the number of points
    # that actually entered the objective, NOT the array length.  w_point
    # is a binary loading-window mask, so out-of-window residuals are
    # identically zero: counting them adds nothing to Σr² while inflating
    # the denominator, which deflates s² and every SE derived from it.
    N = result.n_effective or result.n_points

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

    # Standard errors (free subset; fixed entries filled in below)
    se_vals = np.sqrt(np.maximum(np.diag(Cov), 0.0))
    standard_errors = {name: float(se_vals[i]) for i, name in enumerate(free_names)}

    # Correlation matrix
    diag_se = np.sqrt(np.maximum(np.diag(Cov), 1e-20))
    D_inv = np.diag(1.0 / diag_se)
    R = D_inv @ Cov @ D_inv
    np.fill_diagonal(R, 1.0)

    if fixed:
        # Expand both matrices back to the full parameter set so
        # consumers can index them by ``param_names`` regardless of what
        # was pinned.  A fixed parameter has zero variance and zero
        # covariance with everything; its correlation row is 0 off the
        # diagonal and 1 on it (a constant is perfectly correlated with
        # itself and with nothing else).
        Cov, R = _expand_fixed(Cov, R, param_names, free_names)
        standard_errors.update({name: 0.0 for name in fixed})
        standard_errors = {name: standard_errors[name] for name in param_names}
        p = len(param_names)

    # Per-parameter identifiability flags (generalises the old m-only flag):
    # "unidentifiable" when collinear with another parameter (|corr| > 0.95),
    # "poorly_identified" when the relative SE exceeds 0.5, else "identified".
    identifiability_flags: dict[str, str] = {}
    for idx, name in enumerate(param_names):
        if name in fixed:
            # Not estimated, so not identifiable-or-not: it was chosen.
            # Matches the PINN's flag vocabulary for a pinned parameter.
            identifiability_flags[name] = "fixed"
            continue
        max_corr = max(
            (abs(float(R[idx, j])) for j in range(p)
             if j != idx and param_names[j] not in fixed),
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
    # Back-compat: the JC m-flag is the m entry.  Empty string when the
    # model has no "m" (ZA-BCC): the previous "unidentifiable" default
    # fabricated a diagnostic verdict about a parameter that does not
    # exist, and the writer emitted it onto the ZA card.  The writer now
    # gates this on the Johnson-Cook family; the empty value is the
    # second guard, so a non-JC consumer reading the dataclass directly
    # also sees "no claim" rather than a false one.
    flag_m = identifiability_flags.get("m", "")

    return UncertaintyResult(
        standard_errors=standard_errors,
        covariance_matrix=Cov,
        correlation_matrix=R,
        residual_variance=s2,
        identifiability_flags=identifiability_flags,
        identifiability_flag_m=flag_m,
    )


def _expand_fixed(
    Cov: np.ndarray,
    R: np.ndarray,
    param_names: list[str],
    free_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Re-insert zero rows/columns for fixed parameters.

    ``Cov`` and ``R`` come out of the estimator sized for the free
    subset.  Consumers (the training-card JSON, the Parameter
    Correlation tab, the TTL writer) index them positionally against the
    model's full ``param_names``, so they have to be padded back before
    they leave :func:`compute_uncertainty`.

    A fixed parameter is a constant: zero variance, zero covariance with
    every other parameter, and a correlation of 1 with itself and 0 with
    everything else.

    Parameters
    ----------
    Cov, R : numpy.ndarray
        Covariance and correlation over the free subset, both
        ``(p_free, p_free)``.
    param_names : list[str]
        Full model-canonical parameter order.
    free_names : list[str]
        The optimised subset, in ``param_names`` order.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(Cov_full, R_full)``, both ``(p_all, p_all)``.
    """
    n = len(param_names)
    pos = {name: i for i, name in enumerate(param_names)}
    idx = [pos[name] for name in free_names]

    Cov_full = np.zeros((n, n), dtype=float)
    R_full = np.zeros((n, n), dtype=float)
    grid = np.ix_(idx, idx)
    Cov_full[grid] = Cov
    R_full[grid] = R
    np.fill_diagonal(R_full, 1.0)
    return Cov_full, R_full
