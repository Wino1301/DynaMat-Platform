"""The quality values a parameter card states, and the summary keys they come from.

Every writer of a card (the fit diagnostics, the PINN ensemble runner and its
consensus, the calibration wizard, the seed-card rewrite) turns an assessment
summary into ``dqv:QualityMeasurement`` payloads with
:func:`quality_measurements`, and the run-folder loader turns a card's values
back into summary keys with :func:`quality_summary`.  One table,
:data:`QUALITY_METRICS`, serves both directions: a metric added to it is
written, read back and kept on a re-save everywhere at once.

A card that held tests out of training also states the six fit-quality
metrics (:data:`FIT_QUALITY_METRICS`) over them, each measurement
``dqv:computedOn`` the run's validation set: :func:`validation_measurements`.
A card's measurement without ``dqv:computedOn`` is over the training tests.

Ontology Terms
--------------
Names, for the writers and readers:

- ``dyn:RMSEMetric`` / ``dyn:NRMSEMetric`` / ``dyn:CCCMetric`` /
  ``dyn:MeanBiasMetric`` / ``dyn:MaxAbsErrorMetric`` /
  ``dyn:ResidualAutocorrDataMetric`` -- the six fit-quality metrics every
  card states.
- ``dyn:Surface*Metric`` (24) -- the Surface Physicality gate's criteria and
  verdict (``dyn:SurfaceGateMetric``), stated by PINN cards; see
  :mod:`dynamat.models.calibration.pinn.assessment.surface_gate`.
- ``dqv:computedOn`` -- on a validation measurement, the run's
  ``dyn:ValidationSet``.

Public API
----------
- :data:`QUALITY_METRICS`
- :data:`FIT_QUALITY_METRICS`
- :class:`QualityMeasurement`
- :func:`quality_measurements`
- :func:`validation_measurements`
- :func:`quality_summary`
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NotRequired, TypedDict

#: The six fit-quality metrics: summary key -> prefixed DQV metric URI.
#: Per-test metrics reduced across tests, so a card states them over its
#: training tests and, when it held some out, over its validation set.
FIT_QUALITY_METRICS: tuple[tuple[str, str], ...] = (
    ("RMSE_median",                     "dyn:RMSEMetric"),
    ("NRMSE_median",                    "dyn:NRMSEMetric"),
    ("CCC_median",                      "dyn:CCCMetric"),
    ("mean_bias_median",                "dyn:MeanBiasMetric"),
    ("max_abs_error_median",            "dyn:MaxAbsErrorMetric"),
    ("rho_e_median",                    "dyn:ResidualAutocorrDataMetric"),
)

#: Assessment-summary key -> prefixed DQV metric URI, in the order cards
#: state them.  The summary keys are the assessors' (``*_median`` from the
#: fit and PINN assessors and the consensus; ``surface_*`` folded in by
#: ``ModelAssessor.assess`` from the surface gate).
QUALITY_METRICS: tuple[tuple[str, str], ...] = FIT_QUALITY_METRICS + (
    ("surface_rate_inversions",         "dyn:SurfaceRateInversionMetric"),
    ("surface_max_inversion_depth_mpa", "dyn:SurfaceInversionDepthMetric"),
    ("surface_rate_spread_frac",        "dyn:SurfaceRateSpreadMetric"),
    ("surface_f_eps_monotone",          "dyn:SurfaceFEpsMonotoneMetric"),
    ("surface_f_rate_fall",             "dyn:SurfaceFRateMonotoneMetric"),
    ("surface_f_temp_ratio",            "dyn:SurfaceFTempDirectionMetric"),
    ("surface_f_temp_rebound",          "dyn:SurfaceFTempReboundMetric"),
    ("surface_delta_swing_mpa",         "dyn:SurfaceDeltaSwingMetric"),
    ("surface_delta_dominance",         "dyn:SurfaceDeltaDominanceMetric"),
    ("surface_delta_nonlinearity",      "dyn:SurfaceDeltaNonlinearityMetric"),
    ("surface_delta_rate_order",        "dyn:SurfaceDeltaRateOrderMetric"),
    ("surface_delta_strain_reversal",   "dyn:SurfaceDeltaStrainReversalMetric"),
    ("surface_delta_band_crossings",    "dyn:SurfaceDeltaBandCrossingMetric"),
    ("surface_delta_knee_share",        "dyn:SurfaceDeltaKneeShareMetric"),
    ("surface_backbone_rate_share",     "dyn:SurfaceBackboneRateShareMetric"),
    ("surface_backbone_strain_share",   "dyn:SurfaceBackboneStrainShareMetric"),
    ("surface_forward_bias_share",      "dyn:SurfaceForwardBiasShareMetric"),
    ("surface_forward_bias_mpa",        "dyn:SurfaceForwardBiasMetric"),
    ("surface_solver_rmse_mpa",         "dyn:SurfaceSolverRMSEMetric"),
    ("surface_solver_fast_rmse_ratio",  "dyn:SurfaceSolverFastRMSERatioMetric"),
    ("surface_solver_early_rate_trend", "dyn:SurfaceSolverEarlyRateTrendMetric"),
    ("surface_solver_late_rate_trend",  "dyn:SurfaceSolverLateRateTrendMetric"),
    ("surface_phase1_thermal_ratio",    "dyn:SurfacePhase1ThermalRatioMetric"),
    ("surface_gate_passed",             "dyn:SurfaceGateMetric"),
)

#: Metric local name (as a card reader gives it) -> summary key.
_SUMMARY_KEY_BY_METRIC: dict[str, str] = {
    uri.split(":", 1)[1]: key for key, uri in QUALITY_METRICS
}


class QualityMeasurement(TypedDict):
    """One ``dqv:QualityMeasurement`` payload for the card writers.

    ``computed_on`` (a validation measurement only) is the URI of the
    tests it was computed on, written as ``dqv:computedOn``; absent, the
    measurement is over the training tests.
    """

    metric_uri: str
    value: float
    computed_on: NotRequired[str]


def quality_measurements(summary: Mapping[str, Any]) -> list[QualityMeasurement]:
    """
    The quality measurements a card states for an assessment *summary*.

    Parameters
    ----------
    summary : mapping
        An assessor's summary.  A key that is absent or ``None`` (a gate
        that could not evaluate, a fit run's missing surface criteria) gives
        no measurement.

    Returns
    -------
    list of QualityMeasurement
        In the order of :data:`QUALITY_METRICS`.
    """
    return [{"metric_uri": uri, "value": summary[key]}
            for key, uri in QUALITY_METRICS if summary.get(key) is not None]


def validation_measurements(
    summary: Mapping[str, Any] | None, validation_set_uri: str,
) -> list[QualityMeasurement]:
    """
    The fit-quality measurements a card states over its validation set.

    Parameters
    ----------
    summary : mapping or None
        The assessor's ``validation_summary``: the held-out tests scored
        as the training tests are.  ``None`` (nothing held out) gives none.
    validation_set_uri : str
        The run's ``dyn:ValidationSet``
        (:func:`~dynamat.models.calibration.io.run_names.validation_set_uri`).

    Returns
    -------
    list of QualityMeasurement
        In the order of :data:`FIT_QUALITY_METRICS`, each ``computed_on``
        the set.
    """
    if not summary:
        return []
    return [{"metric_uri": uri, "value": summary[key], "computed_on": validation_set_uri}
            for key, uri in FIT_QUALITY_METRICS if summary.get(key) is not None]


def quality_summary(values: Mapping[str, float]) -> dict[str, float]:
    """
    Summary keys for the quality values a card states.

    Parameters
    ----------
    values : mapping of str to float
        Metric local name (``"SurfaceGateMetric"``) to value, as
        ``_run_folder_loader._read_dqv_metrics`` reads a card.

    Returns
    -------
    dict of str to float
        The summary key of each metric in :data:`QUALITY_METRICS`; a metric
        outside the table is left out (the caller decides how to report it).
    """
    return {_SUMMARY_KEY_BY_METRIC[name]: value for name, value in values.items()
            if name in _SUMMARY_KEY_BY_METRIC}
