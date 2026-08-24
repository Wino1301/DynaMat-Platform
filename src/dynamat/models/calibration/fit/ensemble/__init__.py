"""Ensemble runs for the SimplifiedFit calibration method.

Role
----
A scipy least-squares fit is deterministic, so an "ensemble" here can
not mean the PINN's seed sweep.  Two modes, answering different
questions and *not* interchangeable:

``bootstrap``
    Resamples whole tests with replacement and refits.  The replicate
    standard deviation is the calibration's standard error of record —
    it supersedes the analytic ``s²(JᵀJ)⁻¹`` estimate on the parameter
    card, because that estimate assumes iid homoscedastic residuals at
    an interior optimum and SHPB data satisfies none of those.

``multistart``
    Varies the optimiser's starting point over the same data.  The
    spread describes the objective surface, not sampling, so this mode
    produces **no** standard error — it answers "is this optimum
    unique?" and nothing else.

See :mod:`.resample` for why the bootstrap resamples tests rather than
points, and :mod:`._aggregation` for why the bootstrap point estimate is
the original-data fit rather than the replicate median.

Ontology Terms
--------------
- ``dyn:SimplifiedFit`` — the calibration method these runs belong to
- ``dyn:EnsembleCalibrationActivity`` — the activity an ensemble records
- ``dyn:EnsembleParameterCard`` — the aggregated parameter card written

Related Modules
---------------
- :mod:`dynamat.models.calibration.fit` — the single-fit method this
  wraps
- :mod:`dynamat.models.calibration.io` — the activity + card writers
- :mod:`dynamat.models.calibration.bounds` — supplies the corridors each
  member fit is constrained by

Public API
----------
- :class:`FitEnsembleConfig` / :class:`FitEnsembleResult` /
  :func:`run_fit_ensemble`
- :class:`BootstrapSummary` / :class:`MultistartSummary`
- :func:`bootstrap_indices` / :func:`multistart_points` /
  :func:`resample_dataset`
- :data:`MODE_BOOTSTRAP` / :data:`MODE_MULTISTART` /
  :data:`ENSEMBLE_MODES`
"""

from __future__ import annotations

from ._aggregation import (
    BootstrapSummary,
    MultistartSummary,
    summarise_bootstrap,
    summarise_multistart,
)
from .resample import (
    ENSEMBLE_MODES,
    MODE_BOOTSTRAP,
    MODE_MULTISTART,
    bootstrap_indices,
    multistart_points,
    resample_dataset,
)
from .runner import (
    DEFAULT_N_MEMBERS,
    SOURCE_BOOTSTRAP,
    SOURCE_JACOBIAN,
    FitEnsembleConfig,
    FitEnsembleResult,
    run_fit_ensemble,
)

__all__ = [
    "BootstrapSummary",
    "MultistartSummary",
    "summarise_bootstrap",
    "summarise_multistart",
    "ENSEMBLE_MODES",
    "MODE_BOOTSTRAP",
    "MODE_MULTISTART",
    "bootstrap_indices",
    "multistart_points",
    "resample_dataset",
    "DEFAULT_N_MEMBERS",
    "SOURCE_BOOTSTRAP",
    "SOURCE_JACOBIAN",
    "FitEnsembleConfig",
    "FitEnsembleResult",
    "run_fit_ensemble",
]
