"""PINN: Physics-Informed Neural Network for Johnson-Cook calibration.

Role
----
End-to-end calibration of the Johnson-Cook flow-stress model from
SHPB compression test data via a Physics-Informed Neural Network.
The package owns four subpackages plus a leaf helper module:

- :mod:`.core` — numerical + orchestration core: separable
  network, differentiable JC layer, loss primitives, EMA balancer,
  CSV logger, curriculum schedules, 3-phase trainer.
- :mod:`.assessment` — post-training diagnostics: per-test fit,
  Hessian-based parameter SE + identifiability, constitutive
  surface CSVs.
- :mod:`.forward` — forward prediction: checkpoint loading,
  Level 1 constitutive ODE, Level 2 SHPB ODE with incident /
  reflected / transmitted pulses.
- :mod:`.ensemble` — multi-seed orchestration + inference:
  training runner (per-seed pipeline + aggregation) and predictor
  (multi-checkpoint loading + Mode 1 / Mode 2 averaged predictions).
- :mod:`._elastic` — leaf helper module (scalar + vectorised
  ``σ = min(E·ε, σ_model)`` rule shared across forward, assessment,
  and ensemble).

RDF (TTL) + JSON persistence for per-seed and ensemble-level
:class:`dyn:JCCalibrationActivity` / :class:`dyn:JCParameterCard`
artefacts now lives in the sibling package
:mod:`dynamat.models.calibration.io` so the schema is shared with
:mod:`dynamat.models.calibration.fit` rather than owned by this package
(Decision 6).  The PINN package re-exports the calibration-side writers
eagerly via this ``__init__`` for callers' convenience.

Torch-dependent modules are imported lazily via ``__getattr__`` so
callers that only need :class:`TrainingConfig` / :class:`TrainingLogger`
/ the writers (TTL + JSON) can import this package without a PyTorch
installation.  All 5 eager symbols (:class:`TrainingConfig`,
:class:`TrainingLogger`, :class:`CalibrationTTLWriter`,
:class:`TrainingCardWriter`, :data:`JC_PARAM_MAP`) are torch-free.

Ontology Terms
--------------
Direct ontology coupling lives in the shared
:mod:`dynamat.models.calibration.io` (TTL writers) and
:mod:`.core.config` (every ``TrainingConfig`` field shadows a
``dyn:PINNHyperparameterConfig`` property — coupling map in
:meth:`calibration.io.ttl_writer.CalibrationTTLWriter._load_hyperparameter_schema`,
which reads :class:`dyn:PINNHyperparameterConfig` properties annotated
with ``gui:hasFieldName`` directly from the ontology graph).  Key URIs
emitted:

- ``dyn:JCCalibrationActivity`` / ``dyn:EnsembleCalibrationActivity``
- ``dyn:JCParameterCard`` / ``dyn:EnsembleParameterCard``
- ``dyn:PINNHyperparameterConfig`` (BNode carrying 35 hyperparameter
  properties — 34 domain-bound + ``dyn:hasSeed``)
- ``dyn:CalibrationConfig`` (BNode carrying DQV gating + loader
  data-window knobs)
- ``dyn:ParamSpreadMetric`` / ``dyn:SurfaceUncertaintyMetric`` /
  ``dyn:AdequacyConcordanceMetric`` (ensemble DQV)
- ``dyn:hasEnsembleIQR`` on each ensemble-card JC parameter QV BNode
- ``dyn:hasIdentifiabilityFlag_M`` on every parameter card
- ``qudt:QuantityValue`` for every measurement (JC parameter values,
  applicability bounds, uncertainty)
- ``dyn:hasSigmoidCorridorLow`` / ``dyn:hasSigmoidCorridorHigh`` —
  unified penalty + convergence band threaded from
  :class:`TrainingConfig` through the trainer + uncertainty diagnostic
- ``dyn:hasRandomConstitutiveInit`` — constitutive parameter initialisation mode

Related Modules
---------------
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  upstream loader producing the :class:`CalibrationDataset` consumed
  by :class:`PINNTrainer` + :class:`EnsembleRunner` +
  :class:`EnsemblePredictor` + :func:`material_from_dataset`.
- :mod:`dynamat.gui.parsers.rdf_core` — canonical platform
  ``qudt:QuantityValue`` BNode builder consumed by the TTL writers
  (Decision 7 of the doc pass).
- :mod:`dynamat.ontology.OntologyManager` — required by both TTL
  writers; reads namespaces + prefix bindings from
  ``ontology_manager.namespace_manager`` (Decision 8).
- :mod:`dynamat.ontology.qudt.QUDTConverter` — MPa↔Pa boundary
  resolver used by the forward solver (lazy-cached on first call
  when no converter is explicitly threaded in).
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration` —
  GUI wizard driving the trainer in a background thread; consumes
  the ensemble runner via the worker class.
- :mod:`dynamat.models.calibration.fit` — sibling-package consumer of the
  shared calibration writers in :mod:`dynamat.models.calibration.io`
  (Decision 6, closed 2026-05-13 — both packages import the writers
  from there as peers).

Public API
----------
Eager (torch-free):

- :class:`TrainingConfig`, :class:`TrainingLogger`
- :class:`CalibrationTTLWriter`, :class:`TrainingCardWriter`
- :data:`JC_PARAM_MAP`

Lazy (torch + scipy required, imported on first attribute access):

Core training:

- :class:`SeparableNetwork`, :class:`ParameterLayer`,
  :class:`EMANormalizer`
- :class:`PINNTrainer`, :class:`TrainingResult`
- :func:`build_window_weights`, :func:`compute_data_loss`,
  :func:`compute_physics_loss`, :func:`compute_model_direct_loss`,
  :func:`compute_bound_penalty`
- :func:`grad_norm`, :func:`grad_max`, :func:`per_layer_grad_norms`

Assessment:

- :class:`ModelAssessor`, :class:`HessianUncertainty`,
  :class:`SurfaceGenerator`
- :class:`TestMetrics`, :class:`AssessmentResult`,
  :class:`UncertaintyResult` (TypedDicts)

Forward:

- :class:`MaterialProperties`, :class:`BarConfig`,
  :class:`SpecimenGeometry`, :class:`StrikerPulse`,
  :class:`MeasuredPulse`
- :class:`ConstitutivePredictionResult`,
  :class:`SHPBPredictionResult`
- :func:`load_constitutive_model`, :func:`material_from_dataset`
- :func:`constitutive_predict`, :func:`constitutive_predict_multi`,
  :func:`shpb_predict`

Ensemble:

- :class:`EnsembleConfig`, :class:`EnsembleRunner`,
  :class:`EnsembleResult`, :class:`SeedResult`
- :class:`EnsemblePredictor`, :class:`EnsemblePrediction`,
  :class:`Mode1Curve`, :class:`Mode2Curve`
- :func:`aggregate_params`

IO:

- :class:`EnsembleTTLWriter`

Notes
-----
**Lazy-import contract.**  The ``__getattr__`` hook materialises
torch-dependent symbols on first attribute access; an import that
only touches eager symbols (``TrainingConfig`` etc.) never pulls in
PyTorch.  All 5 eager symbols are torch-free at module-load time
(rdflib + json + numpy only).
"""

from typing import Any

# Eager (torch-free) imports.  Loadable on a Python install that
# lacks PyTorch entirely — useful for TTL/JSON writer call sites,
# notebook bootstraps that resolve config before constructing the
# trainer, and the GUI wizard's pre-training validation phase.
from .core.config import TrainingConfig
from .core.logger import TrainingLogger
from ..io.json_writer import TrainingCardWriter
from ..io.ttl_writer import JC_PARAM_MAP, CalibrationTTLWriter


# Lazy-import table.  Every entry below resolves on first attribute
# access via the ``__getattr__`` hook — keeps the eager-import
# surface torch-free while still presenting a single flat package
# namespace to consumers (notebooks, GUI workers, ensemble runners).
_LAZY = {
    # --- Core training (.core) ---
    "SeparableNetwork":              ".core.network",
    "ParameterLayer":              ".core.parameter_layer",
    "EMANormalizer":                 ".core.ema_normalizer",
    "PINNTrainer":                 ".core.training",
    "TrainingResult":                ".core.training",
    "build_window_weights":          ".core.losses",
    "compute_data_loss":             ".core.losses",
    "compute_physics_loss":          ".core.losses",
    "compute_model_direct_loss":        ".core.losses",
    "compute_bound_penalty":         ".core.losses",
    "grad_norm":                     ".core._grad_utils",
    "grad_max":                      ".core._grad_utils",
    "per_layer_grad_norms":          ".core._grad_utils",

    # --- Assessment (.assessment) ---
    "ModelAssessor":                 ".assessment.model_assessor",
    "HessianUncertainty":            ".assessment.uncertainty",
    "SurfaceGenerator":              ".assessment.surfaces",
    "TestMetrics":                   ".assessment.model_assessor",
    "AssessmentResult":              ".assessment.model_assessor",
    "UncertaintyResult":             ".assessment.uncertainty",
    "build_cluster_inputs":          ".assessment.uncertainty",
    "SNAPSHOT_STAGES":               ".assessment.snapshot",
    "SnapshotBundle":                ".assessment.snapshot",
    "available_snapshot_stages":     ".assessment.snapshot",
    "rederive_snapshot":             ".assessment.snapshot",

    # --- Forward inputs (dataclasses, .forward.inputs) ---
    "MaterialProperties":            ".forward.inputs",
    "BarConfig":                     ".forward.inputs",
    "SpecimenGeometry":              ".forward.inputs",
    "StrikerPulse":                  ".forward.inputs",
    "MeasuredPulse":                 ".forward.inputs",

    # --- Forward checkpoint (.forward.checkpoint) ---
    "load_constitutive_model":       ".forward.checkpoint",
    "material_from_dataset":         ".forward.checkpoint",

    # --- Forward solver (.forward.solver) ---
    "ConstitutivePredictionResult":  ".forward.solver",
    "SHPBPredictionResult":          ".forward.solver",
    "constitutive_predict":          ".forward.solver",
    "constitutive_predict_multi":    ".forward.solver",
    "shpb_predict":                  ".forward.solver",

    # --- Ensemble training (.ensemble.runner) ---
    "EnsembleConfig":                ".ensemble.runner",
    "EnsembleRunner":                ".ensemble.runner",
    "EnsembleResult":                ".ensemble.runner",
    "SeedResult":                    ".ensemble.runner",

    # --- Ensemble prediction (.ensemble.predictor) ---
    "EnsemblePredictor":             ".ensemble.predictor",
    "EnsemblePrediction":            ".ensemble.predictor",
    "Mode1Curve":                    ".ensemble.predictor",
    "Mode2Curve":                    ".ensemble.predictor",

    # --- Ensemble aggregation primitives (.ensemble._aggregation) ---
    "aggregate_params":           ".ensemble._aggregation",
    "param_spread":               ".ensemble._aggregation",
    "adequacy_concordance":       ".ensemble._aggregation",
    "surface_uncertainty_grid":   ".ensemble._aggregation",

    # --- Ensemble snapshot re-derivation (.ensemble.snapshot) ---
    "DEFAULT_ENSEMBLE_STAGE":        ".ensemble.snapshot",
    "SeedSnapshot":                  ".ensemble.snapshot",
    "EnsembleSnapshotBundle":        ".ensemble.snapshot",
    "available_ensemble_stages":     ".ensemble.snapshot",
    "rederive_seed_snapshot":        ".ensemble.snapshot",
    "rederive_ensemble_snapshot":    ".ensemble.snapshot",

    # --- Ensemble TTL writer (lives in the sibling calibration.io package) ---
    "EnsembleTTLWriter":             "..io.ensemble_writer",
}


__all__ = [
    # Eager
    "TrainingConfig",
    "TrainingLogger",
    "CalibrationTTLWriter",
    "TrainingCardWriter",
    "JC_PARAM_MAP",
    # Lazy (sorted alphabetically for the public-facing surface)
    *sorted(_LAZY.keys()),
]


def __getattr__(name: str) -> Any:
    """Lazy import for torch-dependent classes + functions.

    Resolves on first attribute access via :data:`_LAZY`; subsequent
    accesses are served from the module's normal namespace because
    ``importlib.import_module`` caches the submodule.

    Raises
    ------
    AttributeError
        If ``name`` is not in :data:`_LAZY` and not in the eager
        imports — matches Python's default attribute-access
        semantics so dir() / autocomplete behave correctly.
    """
    if name in _LAZY:
        import importlib
        mod = importlib.import_module(_LAZY[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
