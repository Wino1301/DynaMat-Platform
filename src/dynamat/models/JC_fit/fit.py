"""Least-squares JC parameter fitting via scipy.optimize.least_squares."""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.optimize import least_squares

from .jc_model import PARAM_NAMES, jc_stress

logger = logging.getLogger(__name__)


@dataclass
class JCFitConfig:
    """Configuration for the least-squares optimizer."""
    method: str = "trf"
    ftol: float = 1e-8
    xtol: float = 1e-8
    gtol: float = 1e-8
    max_nfev: Optional[int] = None
    verbose: int = 0


@dataclass
class FitResult:
    """Result of a JC least-squares fit."""
    params: Dict[str, float]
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


def fit_jc_parameters(dataset, config: Optional[JCFitConfig] = None) -> FitResult:
    """Fit JC parameters to a CalibrationDataset via least squares.

    Args:
        dataset: CalibrationDataset with .tests and .jc_bounds.
        config: Optional optimizer configuration.

    Returns:
        FitResult with fitted parameters, Jacobian, and diagnostics.
    """
    if config is None:
        config = JCFitConfig()

    bounds = dataset.jc_bounds
    lower = np.array([bounds.A[0], bounds.B[0], bounds.n[0], bounds.C[0], bounds.m[0]])
    upper = np.array([bounds.A[1], bounds.B[1], bounds.n[1], bounds.C[1], bounds.m[1]])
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
        f"JC fit {'converged' if result.success else 'FAILED'}: "
        f"A={params_dict['A']:.2f} B={params_dict['B']:.2f} "
        f"n={params_dict['n']:.4f} C={params_dict['C']:.6f} "
        f"m={params_dict['m']:.4f} | cost={result.cost:.4f} nfev={result.nfev}"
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
