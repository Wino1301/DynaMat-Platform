"""Shared NumPy metric primitives for calibration assessment.

Role
----
Six pure-NumPy scalar metrics consumed by both calibration assessors
to ensure the PINN and Fit methods measure fit quality identically:

- :func:`rmse` — root mean squared error.
- :func:`nrmse` — RMSE normalised by observed range.
- :func:`concordance_correlation` — Lin's CCC (stricter than Pearson;
  penalises bias via the mean-difference term).
- :func:`mean_bias` — mean signed error (``pred - obs``).
- :func:`max_abs_error` — worst-case absolute residual.
- :func:`autocorrelation_lag1` — lag-1 autocorrelation of a residual
  series.  Diagnostic for serial structure in residuals.

All six accept ``np.ndarray`` inputs and return Python ``float``;
each handles its own degenerate case (too few points, zero variance)
without raising so callers can apply them inside aggregation loops
without per-test guards.

Lives in :mod:`dynamat.models.calibration.io` because both
:mod:`dynamat.models.calibration.pinn.assessment.model_assessor` and
:mod:`dynamat.models.calibration.fit.assessment.diagnostics` consume from
here — the cross-method calibration parity contract closed by
Decision 6 puts shared primitives alongside the shared writers.
The underscore prefix marks the module as an internal helper
surface (consumed by sibling packages, not re-exported as public
API).

Ontology Terms
--------------
None directly — these are pure numerical helpers.  The DQV metrics
emitted by the writers (``dyn:RMSEMetric``, ``dyn:NRMSEMetric``,
``dyn:CCCMetric``, ``dyn:MeanBiasMetric``, ``dyn:MaxAbsErrorMetric``,
``dyn:ResidualAutocorrDataMetric``) carry values computed by these
functions but the URI mapping is owned by the assessment modules
themselves, not here.

Public API
----------
- :func:`rmse`
- :func:`nrmse`
- :func:`concordance_correlation`
- :func:`mean_bias`
- :func:`max_abs_error`
- :func:`autocorrelation_lag1`

Notes
-----
Module-private name (underscore prefix) — consumed by the PINN's
:class:`ModelAssessor` and Fit's :func:`assess_fit`; not part of
:mod:`dynamat.models.calibration.io`'s public ``__all__``.  Promote
to a public ``metrics`` submodule if a third consumer outside the
calibration subpackage appears.
"""

import numpy as np


def rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    """Root mean squared error.

    Parameters
    ----------
    pred : np.ndarray
        Predicted values, shape ``(N,)``.
    obs : np.ndarray
        Observed values, same shape as ``pred``.

    Returns
    -------
    float
        ``sqrt(mean((pred - obs)**2))``.
    """
    return float(np.sqrt(np.mean((pred - obs) ** 2)))


def nrmse(pred: np.ndarray, obs: np.ndarray) -> float:
    """RMSE normalised by the observed range.

    Parameters
    ----------
    pred : np.ndarray
        Predicted values, shape ``(N,)``.
    obs : np.ndarray
        Observed values, same shape as ``pred``.

    Returns
    -------
    float
        ``rmse(pred, obs) / (max(obs) - min(obs))``.  Returns ``0.0``
        when the observed range collapses to numerical zero (constant
        signal) so the metric is safe inside aggregation loops.
    """
    obs_range = float(np.max(obs) - np.min(obs))
    if obs_range < 1e-12:
        return 0.0
    return rmse(pred, obs) / obs_range


def concordance_correlation(pred: np.ndarray, obs: np.ndarray) -> float:
    """Lin's Concordance Correlation Coefficient.

    ``CCC = 2·cov(pred, obs) / (var(pred) + var(obs) + (mean(pred) − mean(obs))²)``.
    Equals 1 for perfect agreement, 0 for no concordance, -1 for
    perfect anticorrelation.  Stricter than Pearson correlation
    because the mean-difference term penalises bias.

    Parameters
    ----------
    pred : np.ndarray
        Predicted values, shape ``(N,)``.
    obs : np.ndarray
        Observed values, same shape as ``pred``.

    Returns
    -------
    float
        Concordance correlation coefficient.  Returns ``0.0`` for
        fewer than 2 points and ``1.0`` for the degenerate case where
        the denominator collapses to numerical zero (both signals
        constant).
    """
    if len(pred) < 2:
        return 0.0
    mu_p, mu_o = np.mean(pred), np.mean(obs)
    var_p, var_o = np.var(pred), np.var(obs)
    cov = np.mean((pred - mu_p) * (obs - mu_o))
    denom = var_p + var_o + (mu_p - mu_o) ** 2
    if denom < 1e-12:
        return 1.0
    return float(2.0 * cov / denom)


def mean_bias(pred: np.ndarray, obs: np.ndarray) -> float:
    """Mean signed error (``pred - obs``).

    Parameters
    ----------
    pred : np.ndarray
        Predicted values, shape ``(N,)``.
    obs : np.ndarray
        Observed values, same shape as ``pred``.

    Returns
    -------
    float
        ``mean(pred - obs)``.  Positive values indicate systematic
        overprediction; negative values indicate underprediction.
    """
    return float(np.mean(pred - obs))


def max_abs_error(pred: np.ndarray, obs: np.ndarray) -> float:
    """Worst-case absolute residual.

    Parameters
    ----------
    pred : np.ndarray
        Predicted values, shape ``(N,)``.
    obs : np.ndarray
        Observed values, same shape as ``pred``.

    Returns
    -------
    float
        ``max(|pred - obs|)``.  Catches localised failures that aggregate
        metrics like RMSE smooth over.
    """
    return float(np.max(np.abs(pred - obs)))


def autocorrelation_lag1(residuals: np.ndarray) -> float:
    """Lag-1 autocorrelation of a residual series.

    Diagnostic for whether residuals carry serial structure (a well-fit
    model should produce ~uncorrelated residuals; ``|ρ|`` close to 1
    signals systematic miss).

    Parameters
    ----------
    residuals : np.ndarray
        Residual values, shape ``(N,)``.

    Returns
    -------
    float
        ``sum(r[:-1] * r[1:]) / sum(r**2)`` where ``r = residuals - mean(residuals)``.
        Returns ``0.0`` for fewer than 3 points or when residuals are
        identically zero (denominator collapse).
    """
    if len(residuals) < 3:
        return 0.0
    r = residuals - np.mean(residuals)
    denom = np.sum(r ** 2)
    if denom < 1e-12:
        return 0.0
    return float(np.sum(r[:-1] * r[1:]) / denom)
