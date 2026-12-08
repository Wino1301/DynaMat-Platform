"""PINN forward solver: dataclasses + checkpoint loading + ODE prediction.

Role
----
Three modules that together let a trained PINN
:class:`SeparableNetwork` + :class:`ParameterLayer` predict
material response at arbitrary ``(ε, ε̇, T*)`` conditions:

- :mod:`.inputs` — five SI-unit dataclasses
  (:class:`MaterialProperties`, :class:`BarConfig`,
  :class:`SpecimenGeometry`, :class:`StrikerPulse`,
  :class:`MeasuredPulse`) that describe the experimental setup.
  Pure-dataclass module — no torch, no scipy, no RDF coupling.
- :mod:`.checkpoint` — :func:`load_constitutive_model` reconstructs
  a trained network + JC layer from a ``.pt`` checkpoint;
  :func:`material_from_dataset` adapts a
  :class:`CalibrationDataset` to a :class:`MaterialProperties`.
  Torch imported lazily so the dataclasses + adapter stay
  torch-free.
- :mod:`.solver` — :func:`constitutive_predict` (Level 1: ODE
  integration at a prescribed strain-rate profile, no wave
  mechanics) and :func:`shpb_predict` (Level 2: equilibrium-based
  ODE that simulates an SHPB experiment with incident / reflected /
  transmitted pulses).  Both take a trained network or any
  :class:`~dynamat.models.constitutive.StressSource`, and integrate and
  report true strain.  Both use scipy ``solve_ivp`` over a
  positive-compressive convention; results land in
  :class:`ConstitutivePredictionResult` /
  :class:`SHPBPredictionResult` dataclasses.

The solver shares two pure-math helpers between its Level 1 and
Level 2 paths — :func:`elastic_cap` (scalar elastic-limit
``σ = min(E·ε, σ_model)`` applied after a single NN query per step)
and :func:`_equilibrium_decompose` (SHPB stress-equilibrium
decomposition into transmitted / reflected strains + strain rate).
Both helpers replace previously-inlined logic that queried the NN
twice on the post-yield path; the consolidation reduces NN-query
cost ~2× when an ``elastic_modulus`` is provided.

MPa↔Pa conversion is resolved through the platform's
:class:`QUDTConverter` (lazy-cached at module scope when no
converter is explicitly threaded in) — no hardcoded conversion
constants.

Ontology Terms
--------------
None directly read or written by this package.  Outputs feed:

- :class:`dyn:AnalysisFile` — MAT_224 export tables, prediction
  CSVs land as ``dyn:hasFilePath`` references on
  :class:`dyn:AnalysisFile` individuals by downstream consumers
  (notebooks, :class:`EnsemblePredictor`).
- :class:`qudt:QuantityValue` — the result dataclasses' ``stress``
  field is reported in MPa, aligning with the
  ``dyn:hasFlowStress`` QV BNode unit convention.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.network` — supplies the trained
  :class:`SeparableNetwork`; ``forward(eps, edot, Tstar)`` invoked
  at every solver ODE-RHS evaluation.
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` — supplies the
  trained :class:`ParameterLayer`; reconstructed alongside the
  network from the checkpoint.
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` — primary
  consumer; calls :func:`load_constitutive_model` per checkpoint
  and :func:`constitutive_predict` per rate for Mode 2 forward
  predictions.
- :mod:`dynamat.ontology.qudt.QUDTConverter` — canonical MPa↔Pa
  conversion source; threaded into the solver via the optional
  ``converter`` kwarg.  When ``None``, the solver instantiates a
  module-cached singleton.
- :mod:`dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset`
  — :func:`material_from_dataset` reads material properties +
  optional elastic modulus from this dataclass.

Public API
----------
Dataclasses (eager — no torch dependency):

- :class:`MaterialProperties`
- :class:`BarConfig`
- :class:`SpecimenGeometry`
- :class:`StrikerPulse`
- :class:`MeasuredPulse`
- :class:`ConstitutivePredictionResult`
- :class:`SHPBPredictionResult`
- :class:`NetworkStress`

Functions (lazy — torch + scipy required):

- :func:`load_constitutive_model`
- :func:`material_from_dataset`
- :func:`constitutive_predict`
- :func:`constitutive_predict_multi`
- :func:`shpb_predict`

Notes
-----
**Perf hotspot — Tier-C E (deferred)**: :func:`_query_nn_no_grad`
inside scipy's adaptive-step ODE RHS issues ~10k+ NN queries per
:func:`shpb_predict` integration.  Acceptable for current SHPB
workloads (<10s per integration on CPU); flagged in
:mod:`.solver`'s module Notes as a known optimisation opportunity.
The :func:`elastic_cap` + :func:`_equilibrium_decompose`
helper extraction in this pass halves the per-step NN-query cost on
the post-yield path (2→1 query per step) by routing the four
call sites through a single elastic-cap helper, and sets up a
single-site fix for the deferred E refactor when its pickup signal
fires (``shpb_predict`` slowness blocks a workflow).
"""

from .checkpoint import load_constitutive_model, material_from_dataset
from .inputs import (
    BarConfig,
    MaterialProperties,
    MeasuredPulse,
    SpecimenGeometry,
    StrikerPulse,
)
from .solver import (
    ConstitutivePredictionResult,
    NetworkStress,
    SHPBPredictionResult,
    constitutive_predict,
    constitutive_predict_multi,
    shpb_predict,
)

__all__ = [
    # Dataclasses
    "MaterialProperties",
    "BarConfig",
    "SpecimenGeometry",
    "StrikerPulse",
    "MeasuredPulse",
    "ConstitutivePredictionResult",
    "SHPBPredictionResult",
    "NetworkStress",
    # Functions
    "load_constitutive_model",
    "material_from_dataset",
    "constitutive_predict",
    "constitutive_predict_multi",
    "shpb_predict",
]
