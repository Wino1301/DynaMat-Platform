"""Nonlinear least-squares Johnson-Cook fit via scipy.

Role
----
Fits the five Johnson-Cook parameters ``(A, B, n, C, m)`` to a
:class:`CalibrationDataset` by minimising the per-point weighted
residual

::

    r_i = √(w_point_i · w_test_i) · (σ_JC(ε_i, ε̇_i, T*_i; θ) − σ_obs_i)

over the concatenation of every test's loading window.  The
parameter vector is constrained to the loader-resolved
``dataset.jc_bounds`` corridor via scipy's box-constrained ``trf``
(trust region reflective; default) method; ``dogbox`` (rectangular
trust region) is also accepted via :class:`JCFitConfig`.  scipy's
``lm`` algorithm is intentionally excluded — it does not accept
``bounds=`` and the JC parameter corridor is physically meaningful,
so dropping the bounds isn't a safe diagnostic option here.

Designed as the **baseline** calibration method for cross-checking
:class:`dynamat.models.JC_PINN.core.training.JCPINNTrainer`: same
inputs (a :class:`CalibrationDataset`), same outputs (a card-shaped
parameter dict), same bounds + per-point weighting + reference
strain rate.  When the PINN and the simplified fit converge to
materially different JC vectors for the same material, **that's a
signal worth investigating** (loss-landscape multimodality, weight
schedule influence on the PINN, or a JC-form-adequacy issue).

Ontology Terms
--------------
None directly — :func:`fit_jc_parameters` is pure numerical work.
Outputs (``FitResult.params``, ``FitResult.jacobian``) feed
:mod:`dynamat.models.JC_fit.assessment.uncertainty` and
:mod:`dynamat.models.JC_fit.io.writer` which carry the ontology
coupling.

Related Modules
---------------
- :mod:`dynamat.models.JC_fit.core.jc_model` — :func:`jc_stress`
  is the residual function's inner predictor.
- :mod:`dynamat.models.JC_fit.assessment.uncertainty` — consumes
  :class:`FitResult.jacobian` for the covariance + SE calculation.
- :mod:`dynamat.models.JC_fit.io.writer` — consumes the full
  :class:`FitResult` plus the dataset for TTL + JSON output.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  upstream :class:`CalibrationDataset` source.
- :mod:`dynamat.models.JC_PINN.core.training` — sibling calibration
  method; same `CalibrationDataset` input, different optimiser.

Public API
----------
- :class:`JCFitConfig`
- :class:`FitResult`
- :func:`fit_jc_parameters`
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

from .jc_model import PARAM_NAMES, jc_stress

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)


@dataclass
class JCFitConfig:
    """Configuration for the scipy least-squares optimiser.

    Attributes
    ----------
    method : str, default "trf"
        scipy ``least_squares`` algorithm.  Must be ``"trf"`` (trust
        region reflective; the default + recommended for
        box-constrained problems) or ``"dogbox"`` (rectangular trust
        region; also bound-supporting).  scipy's ``"lm"`` is
        unsupported here — it doesn't accept ``bounds=`` and the JC
        parameter bounds are physically meaningful; passing ``"lm"``
        raises ``ValueError`` from scipy.  Ontology counterpart:
        :class:`dyn:hasOptimizerMethod`.
    ftol : float, default 1e-8
        Tolerance for termination by the change of the cost function.
    xtol : float, default 1e-8
        Tolerance for termination by the change of the independent
        variables.
    gtol : float, default 1e-8
        Tolerance for termination by the norm of the gradient.
    max_nfev : int or None, default None
        Maximum number of residual evaluations.  ``None`` (or 0) lets
        scipy pick a method-specific default.
    verbose : int, default 0
        scipy verbosity level — 0 silent, 1 termination report, 2
        per-iteration trace.  Notebook usage typically sets ``1``.
        Not currently shadowed in the ontology (purely a console-output
        knob; CSV diagnostics expose the same information through
        :class:`FitResult`).
    """

    method: str = "trf"
    ftol: float = 1e-8
    xtol: float = 1e-8
    gtol: float = 1e-8
    max_nfev: int | None = None
    verbose: int = 0


@dataclass
class FitResult:
    """Result of a single JC least-squares fit.

    Attributes
    ----------
    params : dict[str, float]
        Fitted parameter values keyed by name.
    params_array : np.ndarray
        Same values in :data:`PARAM_NAMES` order, shape ``(5,)``.
    jacobian : np.ndarray
        Final Jacobian at the solution, shape ``(N, 5)``.  Consumed
        by :mod:`assessment.uncertainty` for the covariance estimate.
    residuals : np.ndarray
        Final per-point weighted residuals, shape ``(N,)``.
    cost : float
        Final objective value ``0.5 · Σ r²``.
    optimality : float
        scipy's first-order optimality measure at termination.
    nfev : int
        Number of residual evaluations consumed.
    njev : int
        Number of Jacobian evaluations consumed.
    success : bool
        scipy ``result.success`` flag.
    message : str
        scipy termination message.
    n_tests : int
        Number of tests in the source :class:`CalibrationDataset`.
    n_points : int
        Total point count across all tests (``= len(residuals)``).
    """

    params: dict[str, float]
    params_array: np.ndarray
    jacobian: np.ndarray
    residuals: np.ndarray
    cost: float
    optimality: float
    nfev: int
    njev: int
    success: bool
    message: str
    n_tests: int
    n_points: int


def fit_jc_parameters(
    dataset: "CalibrationDataset",
    config: JCFitConfig | None = None,
) -> FitResult:
    """Fit JC parameters to a calibration dataset via least squares.

    Concatenates every test's strain / strain-rate / T* / stress
    arrays into single flat vectors, applies the combined
    ``√(w_point · w_test)`` weighting, and minimises the squared
    residual under the dataset's JC bounds.  Initial guess is the
    midpoint of each parameter's ``[lower, upper]`` corridor.

    Parameters
    ----------
    dataset : CalibrationDataset
        Output of :class:`CalibrationExperimentLoader`.  Must carry
        ``.tests`` (each with ``strain`` / ``strain_rate`` / ``T_star``
        / ``stress`` / ``w_point`` / ``w_test``), ``.jc_bounds`` (the
        ``(A.[0..1], B.[0..1], n.[0..1], C.[0..1], m.[0..1])`` corridor),
        and an optional ``.edot_ref`` attribute (defaults to 1.0 /s
        when absent).
    config : JCFitConfig, optional
        Optimiser configuration.  ``None`` (default) uses the
        :class:`JCFitConfig` factory defaults (``trf``, tol 1e-8).

    Returns
    -------
    FitResult
        Fitted parameters + scipy diagnostics + Jacobian for the
        downstream uncertainty calculation.

    Notes
    -----
    The midpoint initial guess matches JC_PINN's default JC-parameter
    init (sigmoid(0) = 0.5 → midpoint of the same corridor), so a
    side-by-side run of the two methods on the same dataset starts
    from the same parameter values.
    """
    if config is None:
        config = JCFitConfig()

    # Build the box corridor by iterating PARAM_NAMES via getattr rather
    # than unpacking the five JC attributes positionally, so a model with
    # a different parameter set needs no change here.
    bounds = dataset.jc_bounds
    lower = np.array([getattr(bounds, name)[0] for name in PARAM_NAMES])
    upper = np.array([getattr(bounds, name)[1] for name in PARAM_NAMES])
    x0 = 0.5 * (lower + upper)

    edot_ref = getattr(dataset, "edot_ref", 1.0)

    # Build concatenated arrays for all tests
    eps_all, edot_all, Ts_all, stress_all, w_point_all, w_test_all = [], [], [], [], [], []
    for test in dataset.tests:
        n = len(test.stress)
        eps_all.append(test.strain)
        edot_all.append(test.strain_rate)
        Ts_all.append(test.T_star)
        stress_all.append(test.stress)
        w_point_all.append(test.w_point)
        w_test_all.append(np.full(n, test.w_test))

    eps_cat = np.concatenate(eps_all)
    edot_cat = np.concatenate(edot_all)
    Ts_cat = np.concatenate(Ts_all)
    stress_cat = np.concatenate(stress_all)
    w_point_cat = np.concatenate(w_point_all)
    w_test_cat = np.concatenate(w_test_all)

    # Combined weight: sqrt(w_point) * sqrt(w_test)
    w_combined = np.sqrt(w_point_cat) * np.sqrt(w_test_cat)

    def residual_fn(params):
        sigma_jc = jc_stress(params, eps_cat, edot_cat, Ts_cat, edot_ref)
        return w_combined * (sigma_jc - stress_cat)

    result = least_squares(
        residual_fn,
        x0,
        bounds=(lower, upper),
        method=config.method,
        ftol=config.ftol,
        xtol=config.xtol,
        gtol=config.gtol,
        max_nfev=config.max_nfev,
        verbose=config.verbose,
    )

    params_dict = {name: float(result.x[i]) for i, name in enumerate(PARAM_NAMES)}

    logger.info(
        "JC fit %s: A=%.2f B=%.2f n=%.4f C=%.6f m=%.4f | cost=%.4f nfev=%d",
        "converged" if result.success else "FAILED",
        params_dict["A"], params_dict["B"], params_dict["n"],
        params_dict["C"], params_dict["m"], result.cost, result.nfev,
    )

    return FitResult(
        params=params_dict,
        params_array=result.x.copy(),
        jacobian=result.jac.copy(),
        residuals=result.fun.copy(),
        cost=float(result.cost),
        optimality=float(result.optimality),
        nfev=result.nfev,
        njev=result.njev,
        success=result.success,
        message=result.message,
        n_tests=len(dataset.tests),
        n_points=len(stress_cat),
    )
