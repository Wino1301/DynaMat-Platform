"""PINN post-training diagnostics: per-test fit, parameter SE, surfaces.

Role
----
Three independent post-training assessors that share a common input
contract (trained :class:`SeparableNetwork` +
:class:`ParameterLayer` + a :class:`CalibrationDataset`) and write
CSV artefacts under ``output_dir/assessment/`` (residuals, summary
metrics) and ``output_dir/surfaces/`` (constitutive surface grids):

- :class:`ModelAssessor` — per-test fit-quality (RMSE / NRMSE / CCC /
  bias / max / lag-1 autocorrelation) + JC adequacy (NN-vs-JC
  residual statistics) + median ± IQR aggregate.
- :class:`HessianUncertainty` — Gauss-Newton-Hessian-based 1-σ
  standard errors + 5×5 covariance / correlation matrices + ``m``
  identifiability flag.
- :class:`SurfaceGenerator` — constitutive surface CSVs (σ vs ε,
  σ vs ε̇, NN-vs-JC residual surface, ∂σ-sensitivity grid, per-test
  trajectory predictions).

Two further modules are function-level rather than class-level and
serve the wizard's per-run diagnostic battery:

- :mod:`.run_battery` — branch profiles + ratios, coupling swing,
  per-band rate monotonicity with depth in MPa, counterfactual
  attribution of inversions, hardening attribution, NN-vs-analytic
  probes, and the hidden-unit saturation / dead-capacity profile.
  Pure functions over a loaded network.
- :mod:`.latch` — torch-free ``logs/epoch_metrics.csv`` reader: the
  phase-boundary loss trajectory and the ``best_data`` /
  ``best_phys`` / ``final`` latch report.
- :mod:`.surface_gate` — the physics acceptance gate
  (:func:`evaluate_surface_gate`): dense-grid generalisation of the
  trainer's ``best_clean`` probe, folded into the assessment summary
  by :class:`ModelAssessor` and emitted as the seven Surface
  Physicality DQV metrics the ensemble merge screens members by.

All three are torch-dependent and accept the same ``elastic_modulus``
kwarg (in MPa); when provided, σ outputs are capped at the elastic
limit ``E · max(ε, 0)`` so CSVs reflect post-yield behaviour only.

Ontology Terms
--------------
None directly read or written.  Outputs feed downstream RDF writers:

- :class:`ModelAssessor` metrics → ``dqv:QualityMeasurement`` BNodes
  on the :class:`dyn:JCParameterCard` (via
  :mod:`dynamat.models.calibration.io.ttl_writer`); this includes the
  seven ``dyn:Surface*Metric`` gate values of
  ``dyn:SurfacePhysicalityDimension`` (see :mod:`.surface_gate`).
- :class:`HessianUncertainty` SE values →
  ``qudt:standardUncertainty`` literals on each JC parameter
  :class:`qudt:QuantityValue` BNode; ``identifiability_flag_m`` →
  ``dyn:hasIdentifiabilityFlag_M`` literal.
- :class:`SurfaceGenerator` CSV paths → ``dyn:AnalysisFile``
  instances referenced via ``dyn:hasFilePath``.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core` — provides the trained network
  and JC layer consumed by every class here.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — sequencer that
  calls all three classes per seed and aggregates the
  :class:`HessianUncertainty` SE across seeds via the median-seed
  rule for the ensemble parameter card.
- :mod:`dynamat.models.calibration.io.ttl_writer` — consumes assessor
  output (metrics dict, ``standard_errors`` dict,
  ``identifiability_flag_m``) for the calibration-activity +
  parameter-card TTL.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker`
  — GUI worker that runs the same three assessors for a single-seed
  calibration via the wizard.
- :mod:`dynamat.models.calibration.pinn.core.config.TrainingConfig` — the
  trainer's ``sigmoid_corridor`` field threads into
  :meth:`HessianUncertainty.compute` so the ``prior_dominated`` flag
  agrees with the convergence-healthy check.

Public API
----------
- :class:`ModelAssessor`
- :class:`TestMetrics`
- :class:`AssessmentResult`
- :class:`EnsembleAssessor`
- :class:`EnsembleTestMetrics`
- :class:`EnsembleAssessmentResult`
- :class:`HessianUncertainty`
- :func:`build_cluster_inputs`
- :class:`UncertaintyResult`
- :class:`SurfaceGenerator`
- :class:`EnsembleSurfaceGenerator`
- :func:`binned_rates`
- :func:`evaluate_surface_gate` / :class:`SurfaceGateResult`
- :data:`SNAPSHOT_STAGES` / :func:`available_snapshot_stages` /
  :class:`SnapshotBundle` / :func:`rederive_snapshot` — checkpoint
  snapshot re-derivation (see :mod:`.snapshot`)
- :mod:`run_battery` (module — see its own ``Public API`` section)
- :mod:`latch` (module — see its own ``Public API`` section)
"""

from . import latch, run_battery
from .ensemble_assessor import (
    EnsembleAssessmentResult,
    EnsembleAssessor,
    EnsembleTestMetrics,
)
from .model_assessor import AssessmentResult, ModelAssessor, TestMetrics
from .snapshot import (
    SNAPSHOT_STAGES,
    SnapshotBundle,
    available_snapshot_stages,
    rederive_snapshot,
)
from .surface_gate import (
    JC_SURFACE_PROFILE,
    ZA_SURFACE_PROFILE,
    SurfaceGateResult,
    SurfaceProfile,
    evaluate_surface_gate,
    profile_for_model,
    profile_from_individual_uri,
    profile_individual_uri,
)
from .surfaces import EnsembleSurfaceGenerator, SurfaceGenerator, binned_rates
from .uncertainty import (
    HessianUncertainty,
    UncertaintyResult,
    build_cluster_inputs,
)

__all__ = [
    "ModelAssessor",
    "TestMetrics",
    "AssessmentResult",
    "EnsembleAssessor",
    "EnsembleTestMetrics",
    "EnsembleAssessmentResult",
    "HessianUncertainty",
    "build_cluster_inputs",
    "UncertaintyResult",
    "EnsembleSurfaceGenerator",
    "SurfaceGenerator",
    "binned_rates",
    "JC_SURFACE_PROFILE",
    "ZA_SURFACE_PROFILE",
    "SurfaceGateResult",
    "SurfaceProfile",
    "evaluate_surface_gate",
    "profile_for_model",
    "profile_individual_uri",
    "profile_from_individual_uri",
    "SNAPSHOT_STAGES",
    "SnapshotBundle",
    "available_snapshot_stages",
    "rederive_snapshot",
    "latch",
    "run_battery",
]
