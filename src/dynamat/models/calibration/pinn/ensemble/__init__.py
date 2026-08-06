"""PINN multi-seed ensemble: training runner + prediction predictor.

Role
----
Three modules that together turn an N-seed PINN training run into
ensemble-level consensus parameters with quality metrics:

- :mod:`._aggregation` — pure-function aggregation primitives shared
  by :class:`EnsembleRunner` and :class:`EnsemblePredictor`:
  per-parameter median + IQR + the "median seed" selection (the seed
  whose JC parameter vector minimises an IQR-weighted L1 distance
  from the per-param median).  Torch-free.
- :mod:`.runner` — :class:`EnsembleRunner` orchestrates N-seed
  training end-to-end (train → assess → uncertainty → surfaces →
  per-seed TTL + JSON) and aggregates the per-seed results into an
  :class:`EnsembleResult` with three DQV metrics
  (:data:`dyn:ParamSpreadMetric`, :data:`dyn:SurfaceUncertaintyMetric`,
  :data:`dyn:AdequacyConcordanceMetric`).  Supports an **Ensemble**
  mode (same config, varying seed) and a **Sweep** mode (varying
  ``TrainingConfig`` per run via ``config_overrides``).
- :mod:`.snapshot` — stage re-derivation.  Every seed's derived
  artefacts (head, SE, assessment CSVs, surface CSVs) come from one
  checkpoint stage, defaulting to ``best_clean``
  (:data:`.snapshot.DEFAULT_ENSEMBLE_STAGE`) rather than the final
  epoch; :func:`.snapshot.rederive_ensemble_snapshot` is also the
  retrofit path the Export page runs over an already-exported
  ensemble.
- :mod:`.predictor` — :class:`EnsemblePredictor` loads N already-
  trained checkpoints from disk and produces ensemble-averaged
  predictions in two modes: Mode 1 (aggregate trajectory curve via
  pointwise median across seeds along each test's actual
  ``(ε, ε̇, T*)``) and Mode 2 (rate-indexed forward table → MAT_224
  Table 1 LS-DYNA load curves).

The runner is the **training** side of the ensemble pipeline; the
predictor is the **inference** side.  They share the JC parameter
aggregation primitive (median + IQR + median-seed-index) via
``_aggregation.aggregate_params`` so consensus calculations are
identical across both call paths.

Cancellation / GUI progress: :class:`EnsembleRunner` accepts a
``stop_event: threading.Event`` (checked between seeds and
propagated into each per-seed :class:`PINNTrainer` for
between-epoch cancellation) and an ``on_seed_start`` callback for
the GUI to update its live ``epoch_metrics.csv`` watch.

Ontology Terms
--------------
Direct writes to the calibration RDF graph happen through the
:mod:`io` writers; the ensemble subpackage assembles the dicts they
consume.  Key URIs emitted by the runner's pipeline (full inventory
in :mod:`calibration.io.ttl_writer` / :mod:`calibration.io.ensemble_writer`):

- ``dyn:JCCalibrationActivity`` — one per seed.
- ``dyn:EnsembleCalibrationActivity`` — one per ensemble.
- ``dyn:JCParameterCard`` — one per seed (``is_active=False``).
- ``dyn:EnsembleParameterCard`` — one per ensemble (``is_active=True``).
- ``dyn:ParamSpreadMetric`` — max CV across the 5 JC parameters.
- ``dyn:SurfaceUncertaintyMetric`` — median IQR of ``σ̂`` across
  seeds over a 50×20 ``(ε, ε̇)`` grid at ``T*=0``.
- ``dyn:AdequacyConcordanceMetric`` — fraction of seeds whose
  median per-test ``|ρ_r|`` falls below
  :data:`runner.ADEQUACY_RHO_R_THRESHOLD` (default 0.3).
- Plus ``qudt:QuantityValue`` BNodes for each JC parameter on the
  cards, with ``qudt:standardUncertainty`` literals from the
  median-seed Hessian SE and ``dyn:hasEnsembleIQR`` on the ensemble
  card.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core` — supplies
  :class:`PINNTrainer` + :class:`TrainingConfig` consumed by every
  per-seed pipeline.
- :mod:`dynamat.models.calibration.pinn.assessment` — supplies
  :class:`ModelAssessor`, :class:`HessianUncertainty`,
  :class:`SurfaceGenerator` for the per-seed assessment phase;
  :class:`AssessmentResult` + :class:`UncertaintyResult` TypedDicts
  populate :class:`SeedResult` fields.
- :mod:`dynamat.models.calibration.pinn.forward` — supplies
  :func:`load_constitutive_model` (consumed by :class:`EnsemblePredictor`)
  and :func:`constitutive_predict` (drives Mode 2 forward predictions).
- :mod:`dynamat.models.calibration.io` — writes per-seed + ensemble TTL +
  JSON outputs from the dicts assembled by :class:`EnsembleRunner`.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker`
  — GUI worker that drives :class:`EnsembleRunner` in a background
  thread with the ``stop_event`` + ``on_seed_start`` callbacks.

Public API
----------
- :class:`EnsembleConfig`
- :class:`EnsembleRunner`
- :class:`EnsembleResult`
- :class:`SeedResult`
- :class:`EnsemblePredictor`
- :class:`EnsemblePrediction`
- :class:`Mode1Curve`
- :class:`Mode2Curve`
- :func:`aggregate_params`
- :func:`aggregate_ensemble`
- :func:`assess_consensus`
- :data:`DEFAULT_ENSEMBLE_STAGE`
- :class:`SeedSnapshot`
- :class:`EnsembleSnapshotBundle`
- :func:`available_ensemble_stages`
- :func:`rederive_seed_snapshot`
- :func:`rederive_ensemble_snapshot`
"""

from ._aggregation import aggregate_ensemble, aggregate_params, assess_consensus
from .predictor import (
    EnsemblePrediction,
    EnsemblePredictor,
    Mode1Curve,
    Mode2Curve,
)
from .runner import (
    EnsembleConfig,
    EnsembleResult,
    EnsembleRunner,
    SeedResult,
)
from .snapshot import (
    DEFAULT_ENSEMBLE_STAGE,
    EnsembleSnapshotBundle,
    SeedSnapshot,
    available_ensemble_stages,
    rederive_ensemble_snapshot,
    rederive_seed_snapshot,
)

__all__ = [
    "EnsembleConfig",
    "EnsembleRunner",
    "EnsembleResult",
    "SeedResult",
    "EnsemblePredictor",
    "EnsemblePrediction",
    "Mode1Curve",
    "Mode2Curve",
    "aggregate_params",
    "aggregate_ensemble",
    "assess_consensus",
    "DEFAULT_ENSEMBLE_STAGE",
    "SeedSnapshot",
    "EnsembleSnapshotBundle",
    "available_ensemble_stages",
    "rederive_ensemble_snapshot",
    "rederive_seed_snapshot",
]
