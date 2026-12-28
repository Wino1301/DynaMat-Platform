# PINN

End-to-end calibration of the Johnson-Cook flow-stress model from SHPB compression test data via a Physics-Informed Neural Network — training, assessment, forward prediction, multi-seed ensembling, and RDF + JSON persistence.

## Role in the Platform

`models.calibration.pinn` is the PINN calibration pipeline.  It takes a `CalibrationDataset` produced by `dynamat.ontology.query.calibration_experiment_loader` (SHPB compression tests with DQV-gated trust cards, material properties from the ontology, JC parameter bounds from per-material individuals), trains a Physics-Informed Neural Network that simultaneously fits the data and respects the closed-form Johnson-Cook constitutive equation, and emits a calibrated `dyn:JCParameterCard` plus per-seed + ensemble-level reproducibility artefacts.

The package is organised into five subpackages plus one leaf helper:

| Subpackage | Purpose | Detailed README |
|---|---|---|
| **`core/`** | Numerical core: separable network, differentiable JC layer, loss primitives, EMA balancer, CSV logger, curriculum schedules, 3-phase trainer | [`core/README.md`](core/README.md) |
| **`assessment/`** | Post-training diagnostics: per-test fit + JC adequacy, cluster-robust parameter SE + identifiability, constitutive surface CSVs | [`assessment/README.md`](assessment/README.md) |
| **`forward/`** | Forward prediction: checkpoint loading, Level 1 constitutive ODE, Level 2 SHPB ODE with incident/reflected/transmitted pulses | [`forward/README.md`](forward/README.md) |
| **`ensemble/`** | Multi-seed orchestration (training-mode runner) + multi-checkpoint inference (aggregate trajectory + MAT_224 prediction) | [`ensemble/README.md`](ensemble/README.md) |

RDF (TTL) + JSON persistence for per-seed and ensemble-level `dyn:JCCalibrationActivity` / `dyn:JCParameterCard` artefacts now lives in the sibling package [`models.calibration.io`](../io/README.md) (Decision 6 of the doc pass) so the schema is shared with `models.calibration.fit` rather than owned by the PINN.  This package's root `__init__` still re-exports the calibration-side writers eagerly for caller convenience.

Plus **`_elastic.py`** — a leaf helper module owning the `σ = min(E·max(ε, 0), σ_model)` elastic-cap rule.  Two pure-function helpers (scalar `elastic_cap` + vectorised `elastic_cap_array`); consumed by `forward.solver`, `assessment.model_assessor`, `assessment.surfaces`, and `ensemble.predictor`.  Torch-free, no imports back into the PINN — lift-able to `models/_elastic.py` if a future material-model subpackage (e.g. Fit) needs the same rule.

### Three-phase training curriculum

`PINNTrainer` runs a 3-phase curriculum that lets the network learn the data first, then enforces the JC constitutive constraint:

- **Phase 1** (`[0, phase1_epochs)`) — data-only warm-up; only `L_data` is active.  The network fits observed stress; JC parameters drift only via the bound penalty.
- **Phase 2** (`[phase2_start, phase3_start)`) — physics ramp.  `L_phys`, `L_jc_direct`, `L_phys_off` ramp linearly from 0 to their full `cfg` values.  `L_bound` switches on at full strength.
- **Phase 3** (`[phase3_start, max_epochs)`) — full-weight + cosine LR annealing on both NN (Adam) and JC (SGD or Adam) optimisers.

The five-loss architecture (data / physics / jc_direct / phys_off / bound) is balanced by `EMANormalizer`; gradient flow decisions are documented in `core/losses.py` and the `core/README.md`.

### Dual-mode usage

The package is consumed in two modes:

1. **Notebook standalone** — `JC_PINN_Calibration.ipynb` / `JC_PINN_Evaluation.ipynb` / `JC_PINN_Ensemble.ipynb` import `TrainingConfig`, `PINNTrainer`, `EnsembleRunner`, `EnsemblePredictor` etc. from this package directly.  The eager-import surface (config + writer + JC_PARAM_MAP) works without torch, useful for resolving + serialising config before launching training.
2. **GUI wizard** — the calibration wizard at `dynamat.gui.widgets.analysis.strength_model_calibration` drives `EnsembleRunner` in a background thread via the `training_worker` class.  The runner accepts a `threading.Event` (cancellation) + an `on_seed_start` callback (live `epoch_metrics.csv` watch) for clean GUI integration.

## Ontology Terms Used

The package is the source of truth for the PINN ontology coupling.  Direct writes happen through the `calibration.io.ttl_writer` / `calibration.io.ensemble_writer` modules; `core.config.TrainingConfig` shadows the field set serialised by those writers via the `gui:hasFieldName` annotation on each `dyn:PINNHyperparameterConfig` property (resolved at write time by `CalibrationTTLWriter._load_hyperparameter_schema`).

**Classes**:
- `dyn:JCCalibrationActivity` — per-seed PROV-O activity.
- `dyn:EnsembleCalibrationActivity` — ensemble-level activity with `prov:wasInformedBy` links to its seeds, tests and analyses.
- `dyn:JCParameterCard` — per-seed fitted-parameters output (`is_active=False`).
- `dyn:EnsembleParameterCard` — consensus card (`is_active=True`) with `prov:hadMember` to seed cards.
- `dyn:PINNHyperparameterConfig` — BNode carrying 33 training hyperparameter properties.
- `dyn:CalibrationConfig` — BNode carrying DQV gating + loader data-window knobs.
- `dyn:AnalysisFile` — referenced CSV outputs with `dyn:hasFilePath`.
- `qudt:QuantityValue` — every measurement (parameter values, uncertainty); `dyn:BoundsQuantityValue` — the applicability ranges.
- `dyn:ActivationFunction` / `dyn:OutputActivation` / `dyn:Optimizer` — enumerated choice classes whose individuals back the dropdowns on the wizard's Training Configuration page.  Each individual carries `dyn:hasTorchName` (e.g. `"silu"`, `"softplus"`, `"sgd"`) — the literal the trainer/`network._ACT_MAP` dispatches on.  Activity TTL records the URI (e.g. `dyn:hasActivation dyn:Activation_SiLU`) so the chosen function is queryable, not an opaque string.

**Properties** (training/curriculum/optimiser):
- `dyn:hasBranchDims`, `dyn:hasCouplingDims`, `dyn:hasActivation`, `dyn:hasOutputActivation`, `dyn:hasPhase1Epochs`, `dyn:hasPhase2Start`, `dyn:hasPhase3Start`, `dyn:hasMaxEpochs`, `dyn:hasLearningRateInitial`, `dyn:hasLearningRateFinal`, `dyn:hasJCOptimizer`, `dyn:hasJCLearningRate`, `dyn:hasJCLearningRateFinal`, `dyn:hasJCMomentum`, `dyn:hasJCGradientClip`, `dyn:hasEMAAlpha`, `dyn:hasLambdaPhysics`, `dyn:hasLambdaJCDirect`, `dyn:hasLambdaPhysicsOff`, `dyn:hasLambdaBound`, `dyn:hasOnTrajectoryNPoints`, `dyn:hasCollocationEarlyStrain`, `dyn:hasCollocationEarlyFraction`, `dyn:hasOffTrajectoryNPoints`, `dyn:hasConvergenceCheckInterval`, `dyn:hasDataLossRelTol`, `dyn:hasPhysicsLossRelTol`, `dyn:hasParamRelTol`, `dyn:hasSigmoidCorridorLow`, `dyn:hasSigmoidCorridorHigh`, `dyn:hasLogInterval`, `dyn:hasRandomJCInit`, `dyn:hasSeed`.

**Properties** (parameter cards):
- `dyn:hasJCYieldStrength`, `dyn:hasHardeningConstant`, `dyn:hasJCHardeningExponent`, `dyn:hasStrainRateCoefficient`, `dyn:hasThermalSofteningCoefficient` — the 5 JC parameters (A/n are gray-zone subproperties of the shared material parents).
- `dyn:forMaterial`, `dyn:isActive`, `dyn:hasIdentifiabilityFlag_M`, `dyn:hasApplicableStrainRange` / `dyn:hasApplicableStrainRateRange` / `dyn:hasApplicableTstarRange`, `dyn:hasEnsembleIQR`.

**DQV metrics** (ensemble cards):
- `dyn:ParamSpreadMetric` — max CV across the 5 JC parameters.
- `dyn:SurfaceUncertaintyMetric` — median IQR of `σ̂` across seeds.
- `dyn:AdequacyConcordanceMetric` — fraction of seeds with `|ρ_r| < 0.3`.

**PROV-O**:
- `prov:startedAtTime`, `prov:endedAtTime`, `prov:used`, `prov:generated`, `prov:wasGeneratedBy`, `prov:wasInformedBy`, `prov:hadMember`.

**Upstream** (read via the loader):
- `dyn:hasMaterial`, `dyn:hasFlowStress`, `dyn:hasStrain`, `dyn:hasStrainRate`, `dyn:hasAdiabaticTempRise`, `dyn:hasDensity`, `dyn:hasSpecificHeat`, `dyn:hasMeltingPoint`, `dyn:hasElasticModulus`.

## Public API

Eager (torch-free, importable without PyTorch):

| Symbol | Purpose |
|---|---|
| `TrainingConfig` | Single-source-of-truth dataclass for every PINN hyperparameter |
| `TrainingLogger` | Manages the four training CSVs (`epoch_metrics`, `gradient_norms`, `per_layer_gradient_norms`, `network_health`) |
| `CalibrationTTLWriter` | Per-seed `dyn:JCCalibrationActivity` + `dyn:JCParameterCard` TTL writer |
| `TrainingCardWriter` | Pure-JSON reproducibility-card writer |
| `JC_PARAM_MAP` | Shared `{A,B,n,C,m}` → `(ontology_prop, quantity_kind, unit)` table |

Lazy (torch + scipy required, materialised on first attribute access):

| Subpackage | Symbols |
|---|---|
| **Core training** | `SeparableNetwork`, `ParameterLayer`, `EMANormalizer`, `PINNTrainer`, `TrainingResult`, `compute_data_loss`, `compute_physics_loss`, `compute_model_direct_loss`, `compute_bound_penalty`, `grad_norm`, `grad_max`, `per_layer_grad_norms` |
| **Assessment** | `ModelAssessor`, `HessianUncertainty`, `SurfaceGenerator`, `build_cluster_inputs`, `TestMetrics`, `AssessmentResult`, `UncertaintyResult` |
| **Forward** | `MaterialProperties`, `BarConfig`, `SpecimenGeometry`, `StrikerPulse`, `MeasuredPulse`, `ConstitutivePredictionResult`, `SHPBPredictionResult`, `load_constitutive_model`, `material_from_dataset`, `constitutive_predict`, `shpb_predict` |
| **Ensemble** | `EnsembleConfig`, `EnsembleRunner`, `EnsembleResult`, `SeedResult`, `EnsemblePredictor`, `EnsemblePrediction`, `Mode1Curve`, `Mode2Curve`, `aggregate_jc_params` |
| **IO** | `EnsembleTTLWriter` |

## Usage

### Single-seed training (notebook standalone)

```python
from pathlib import Path
from dynamat.ontology import OntologyManager
from dynamat.ontology.query import CalibrationExperimentLoader
from dynamat.models.calibration.pinn import TrainingConfig, PINNTrainer

om = OntologyManager()
dataset = CalibrationExperimentLoader(om).load("dyn:A356")

cfg = TrainingConfig(
    max_epochs=5000, phase1_epochs=500, phase3_start=2000,
    lambda_phys=0.3, lambda_jc_direct=1.0,
    sigmoid_corridor=(0.10, 0.90),
    seed=42,
)
trainer = PINNTrainer(dataset, cfg, output_dir=Path("runs/A356_seed42"))
result = trainer.train()
print(f"Final JC params: {result.jc_params}")
```

### Multi-seed ensemble (training-mode)

```python
from dynamat.models.calibration.pinn import EnsembleRunner, EnsembleConfig

ens_cfg = EnsembleConfig(
    n_seeds=5,
    seeds=[42, 123, 256, 512, 789],
    training_config=cfg,
)
runner = EnsembleRunner(
    dataset, ens_cfg, output_dir=Path("runs/A356_ensemble"),
    ontology_manager=om, device="cpu",
    created_by="dyn:User_ErwinCazares",  # required
)
ensemble_result = runner.run()
print(f"Consensus: {ensemble_result.consensus_params}")
print(f"DQV metrics: spread={ensemble_result.param_spread:.4f}, "
      f"concordance={ensemble_result.adequacy_concordance:.2f}")
```

### Multi-checkpoint inference (post-training)

```python
from dynamat.models.calibration.pinn import EnsemblePredictor

predictor = EnsemblePredictor(
    dataset=dataset,
    checkpoint_dirs=[Path("runs/A356_ensemble") / f"seed_{i:02d}" for i in range(1, 6)],
    config=cfg,
    device="cpu",
)
prediction = predictor.predict(
    output_dir=Path("runs/A356_ensemble/predictions"),
    target_strain=2.0,
    rate_step=500,
)
# prediction.mode1 → aggregate trajectory curve
# prediction.mode2 → dict[rate, Mode2Curve] for MAT_224 export
```

### Forward solver (planning or post-test)

```python
from dynamat.models.calibration.pinn import (
    load_constitutive_model, material_from_dataset,
    BarConfig, SpecimenGeometry, StrikerPulse, shpb_predict,
)

network, parameter_layer = load_constitutive_model(
    Path("runs/A356_seed42/checkpoint_final.pt"), device="cpu",
)
material = material_from_dataset(dataset)
bar = BarConfig(wave_speed=4953.3, elastic_modulus=2e11,
                area=2.84e-4, density=8050.0)
specimen = SpecimenGeometry(height=6.5e-3, area=1.27e-4)
pulse = StrikerPulse(v_striker=20.0, L_striker=0.4572, bar_wave_speed=4953.3)

result = shpb_predict(
    network=network, bar=bar, specimen=specimen, material=material,
    striker_pulse=pulse,
)
```

### GUI wizard mode

The calibration wizard at `dynamat.gui.widgets.analysis.strength_model_calibration` constructs `EnsembleRunner` with:
- `stop_event: threading.Event` — cancellation between seeds + propagated to each per-seed `PINNTrainer` for between-epoch cancellation.
- `on_seed_start: Callable[[int, int, Path], None]` — fires before each seed is trained with the about-to-be-created `epoch_metrics.csv` path, so the GUI's live-CSV-watch can attach without polling the filesystem.

See `gui.widgets.analysis.strength_model_calibration.workers.training_worker` for the canonical GUI integration pattern.

## Dependencies

**Upstream** (imports from):
- `torch` (lazy; required to materialise any class outside the eager set).
- `numpy`, `scipy.integrate`, `scipy.interpolate` — numerical core, ODE solvers.
- `rdflib` — TTL serialisation.
- `dynamat.ontology.OntologyManager` — required by both TTL writers.
- `dynamat.ontology.qudt.QUDTConverter` — MPa↔Pa boundary resolver in `forward.solver`.
- `dynamat.gui.parsers.rdf_core.create_quantity_value` — canonical platform QV BNode builder consumed by `calibration.io.ttl_writer._jc_param_qv`.
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — input dataclass.

**Downstream** (imported by):
- `dynamat.gui.widgets.analysis.strength_model_calibration` — calibration wizard pages + GUI worker.
- `dynamat.models.calibration.fit.io.writer` — sibling-package consumer of the TTL + JSON writers in `dynamat.models.calibration.io` (Decision 6, closed — `calibration.io` is the shared schema source of truth).
- Notebooks under `notebooks/JC-PINN/` — `JC_PINN_Calibration.ipynb` (single-seed), `JC_PINN_Ensemble.ipynb` (multi-seed), `JC_PINN_Evaluation.ipynb` (multi-checkpoint inference).

## Notes / Gotchas

**Eager-import surface is torch-free.**  Only 5 symbols (`TrainingConfig`, `TrainingLogger`, `CalibrationTTLWriter`, `TrainingCardWriter`, `JC_PARAM_MAP`) resolve at module-load time; the lazy table covers everything torch-dependent.  Consumers that only need to construct + serialise a `TrainingConfig` (e.g., the GUI's pre-training validation phase) can import this package without PyTorch installed.

**Unified `sigmoid_corridor` field** (post-C1 Item 2) drives both `compute_bound_penalty`'s active range AND `PINNTrainer._check_convergence`'s healthy-band test.  Default `(0.10, 0.90)`; widen toward `(0.05, 0.95)` to let parameters settle nearer their physical bounds; narrow toward `(0.20, 0.80)` for a more aggressive midpoint bias.  Threaded through `HessianUncertainty.compute(sigmoid_corridor=...)` so the `prior_dominated` identifiability flag agrees with the convergence-healthy check by default.

**JC parameter initialisation has three modes** (post-C1 Item 7).  Default is midpoint (`δ=0` → `sigmoid=0.5`).  Opt-in via `TrainingConfig.random_jc_init=True` for per-seed random init within bounds.  Opt-in via `PINNTrainer(..., init_params={"A": ..., "B": ...})` for warm-start from a known parameter set (partial dicts allowed; missing keys default to midpoint).  Random + warm-start are mutually exclusive.

**Defaults match the canonical calibration notebook** (post-C1 Item 4).  `branch_dims=(16, 16)`, `coupling_dims=(16, 16)`, `activation="silu"`, `output_activation="softplus"`, `EMANormalizer.n_losses=5`.  Direct-construction defaults (`SeparableNetwork()`, `EMANormalizer()`) yield the same architecture as the trainer.

**Checkpoints carry 11 keys** (post-C1 Item 3).  Network + JC layer state dicts, JC params + sigmoid values, tag, **epoch**, architecture metadata (branch_dims / coupling_dims / activation / output_activation), `edot_ref`.  Optimiser state was dropped — no resume path exists; `JC_PINN_Evaluation.ipynb` reads `epoch` to populate `TrainingResult.final_epoch` correctly post-fix.

**`elastic_cap` is the single source for `σ = min(E·ε, σ_model)`** (post-C4 Item M).  Scalar and vectorised forms in `_elastic.py`; consumed by `forward.solver._constitutive_predict / _shpb_predict`, `assessment.model_assessor`, `assessment.surfaces`, `ensemble.predictor._predict_mode1` (4 consumer methods, 8 call sites across the package).  No inline copies remain anywhere in the package.

**Both TTL writers require an `OntologyManager`** (Decision 8).  `CalibrationTTLWriter(None)` raises `ValueError` loudly.  The writer reads namespaces + prefix bindings from `ontology_manager.namespace_manager`; there's no fallback to a hardcoded namespace map.  `EnsembleTTLWriter` inherits from `CalibrationTTLWriter` (Tier-C B) so the same constraint applies.

**QV BNode creation routes through `rdf_core.create_quantity_value`** (Decision 7).  The TTL writers do NOT construct `qudt:QuantityValue` BNodes via direct rdflib triples — every QV emission goes through the platform helper.  `_jc_param_qv` is a thin wrapper that filters NaN uncertainties and forwards the rest.

**Aggregation primitive shared between training + inference paths** (post-C4 Item A).  `aggregate_params(per_seed) -> (median, iqr, median_seed_index)` in `_aggregation.py` is the single audit point for cross-seed median + IQR + median-seed-selection math.  Consumed by both `EnsembleRunner._aggregate` and `EnsemblePredictor._extract_jc_params`.

### Deferred Tier-C items (parking lot)

The doc-pass plan deliberately deferred these — they're not "wontfix" but scope cuts to keep the pass focused on documentation + small-surface fixes.  All have explicit pickup signals; the parking lot lives in `memory/project_jcpinn_doc_pass_plan.md`.

- **Tier-C E** (`forward.solver._query_nn_no_grad` perf hotspot): ~10k+ NN queries per `shpb_predict` integration via scipy's adaptive-step ODE RHS.  C3 + C4 helper extractions halved per-step NN queries on the post-yield path (the 4 call sites now route through a single elastic-cap helper) — the future fix is now a single-site change.  Pickup signal: when `shpb_predict` slowness blocks a workflow.
- **Tier-C F3 / F4** (deeper `core.training.PINNTrainer` refactor): extract convergence + diagnostics (F3, ~250 LOC) or full split incl. data prep (F4, overkill).  Pickup signal: when `training.py` readability becomes a concrete maintainer blocker.
- **Tier-C H** (surface-uncertainty grid overlap): `EnsembleRunner._compute_surface_uncertainty` builds a 50×20 `(ε, ε̇)` meshgrid that overlaps `SurfaceGenerator.generate_residual_surface`'s construction.  Different aggregation semantics (across-seed vs per-model); shared scaffolding deferred until a third grid diagnostic asks for the same shape.
- ~~**Tier-C I**~~ (`_PINN_HYPERPARAMETER_MAP` → ontology-driven) — Closed 2026-05-13.  Each `dyn:PINNHyperparameterConfig` property now carries `gui:hasFieldName "<TrainingConfig field>"`; the writer's `CalibrationTTLWriter._load_hyperparameter_schema` SPARQL-queries them at write time and uses `rdfs:range` directly as the XSD datatype.  Code-side `_CONVERTER_OVERRIDES` retains the four irreducible non-trivial coercions (tuple-to-comma-string for `branch_dims`/`coupling_dims`, low/high extraction for `sigmoid_corridor`).  Picked up 2 previously-silently-omitted properties (`hasOnTrajectoryResampleInterval`, `hasOffTrajectoryResampleInterval`) — they're now serialised correctly.
- ~~**Decision 6**~~ (calibration.fit ↔ calibration.pinn.io boundary) — Closed 2026-05-13.  Writers lifted to `models/calibration/io/`; `calibration.pinn.io` deleted.  `calibration/pinn/__init__` still re-exports the four eager symbols (`CalibrationTTLWriter`, `EnsembleTTLWriter`, `TrainingCardWriter`, `JC_PARAM_MAP`) so existing consumers don't break.  `calibration/fit/io/writer.py` imports from `dynamat.models.calibration.io.*` directly.  Schema is now shared, not parent-owned.
- ~~**Decision 10**~~ (`models/__init__.py` + `calibration_defaults.py`) — Closed 2026-05-13.  `models/__init__.py` now carries a full module docstring + eager re-exports `MEASUREMENT_CRITERIA_DEFAULTS` (and, until 2026-12-28, the label-gate defaults) for notebook + GUI discoverability.  A new `models/README.md` documents the four-way layout (`calibration/pinn/` + `calibration/fit/` + `calibration/io/` + `calibration_defaults.py`) and the peer-consumer contract closed by Decision 6.

## See Also

- `improvements/JC-PINN.md` — design doc (curriculum, loss formulation, architectural choices encoded in this package).
- `notebooks/JC-PINN/JC_PINN_Calibration.ipynb` — single-seed calibration walk-through.
- `notebooks/JC-PINN/JC_PINN_Ensemble.ipynb` — multi-seed ensemble walk-through.
- `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` — post-training evaluation + MAT_224 export.
- `src/dynamat/ontology/class_properties/hyperparameter_config_class.ttl` — ontology side of the `dyn:PINNHyperparameterConfig` coupling.
- `src/dynamat/ontology/shapes/jc_calibration_shapes.ttl` — SHACL shapes validating the TTL output.
- `src/dynamat/models/calibration/fit/` — sibling calibration package (Decision 6 boundary; will pass through the same doc-pass procedure when it gets its turn).
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-subpackage commit log for the doc pass this README closes.
