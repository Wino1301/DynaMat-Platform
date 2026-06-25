"""JC_fit post-fit assessment: uncertainty + per-test fit quality.

Role
----
Two diagnostic modules that consume a :class:`FitResult` and
:class:`CalibrationDataset` and produce the per-card assessment
fields the writer serialises onto :class:`dyn:JCParameterCard`:

- :mod:`.uncertainty` — Jacobian-based covariance + standard errors +
  correlation + ``identifiability_flag_m``.  Same fields as
  :mod:`dynamat.models.calibration.pinn.assessment.uncertainty` so the
  cross-method comparison is apples-to-apples.
- :mod:`.diagnostics` — per-test fit quality (RMSE / NRMSE / Lin's
  CCC / mean bias / max abs error / lag-1 residual autocorrelation)
  + median ± IQR aggregate + DQV metric list.  Scalar primitives come
  from :mod:`dynamat.models.calibration.io._metrics` (shared with
  JC_PINN's :class:`ModelAssessor`).

CSV emission is split from the compute path:
:func:`assess_fit` is pure (returns a :class:`DiagnosticsResult`);
:func:`write_assessment_csvs` is the explicit IO entry (Tier-C C of
the doc pass).

Ontology Terms
--------------
- :class:`qudt:standardUncertainty` — emitted by the writer using
  :class:`UncertaintyResult.standard_errors`.
- :class:`dyn:hasIdentifiabilityFlag_M` — emitted by the writer
  using :class:`UncertaintyResult.identifiability_flag_m`.
- :class:`dyn:RMSEMetric` / :class:`dyn:NRMSEMetric` /
  :class:`dyn:CCCMetric` / :class:`dyn:MeanBiasMetric` /
  :class:`dyn:MaxAbsErrorMetric` /
  :class:`dyn:ResidualAutocorrDataMetric` — the six DQV metric URIs
  carried by :class:`DiagnosticsResult.dqv_metrics`.

Public API
----------
- :class:`UncertaintyResult`
- :func:`compute_uncertainty`
- :class:`DiagnosticsResult`
- :func:`assess_fit`
- :func:`write_assessment_csvs`
"""

from .diagnostics import DiagnosticsResult, assess_fit, write_assessment_csvs
from .uncertainty import UncertaintyResult, compute_uncertainty

__all__ = [
    "UncertaintyResult",
    "compute_uncertainty",
    "DiagnosticsResult",
    "assess_fit",
    "write_assessment_csvs",
]
