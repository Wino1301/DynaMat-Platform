# PINN Ensemble

Multi-seed training orchestration + prediction aggregation for the PINN — produces consensus parameters + DQV quality metrics for the ensemble parameter card.

## Role in the Platform

`models.calibration.pinn.ensemble` is the top of the PINN training pipeline.  Where `core/` trains one seed end-to-end, `assessment/` evaluates one trained model, and `forward/` predicts from one trained model, **`ensemble/` coordinates N of them and aggregates the results**.  Three modules:

1. **`_aggregation.py`** — pure-function aggregation primitive `aggregate_jc_params(per_seed) -> (median, iqr, median_seed_index)` shared by both the runner and the predictor.  Median seed = `argmin_i Σ_p |p_i − median_p| / max(iqr_p, 1.0)` (IQR-weighted L1 distance from the per-param median).  Torch-free; consumed by both call paths so consensus calculations are identical.

2. **`runner.py`** — `EnsembleRunner` trains N seeds end-to-end through the full per-seed pipeline:
   1. Train via `PINNTrainer`.
   2. Assess fit-quality + JC adequacy via `ModelAssessor`.
   3. Compute Hessian SE via `HessianUncertainty` (with `cfg.sigmoid_corridor` threaded through so the `prior_dominated` diagnostic uses the same band as the convergence-healthy check).
   4. Generate constitutive surface CSVs via `SurfaceGenerator` (with the dataset's `elastic_modulus` threaded through so per-seed surfaces are consistently capped).
   5. Write per-seed `calibration_activity.ttl` + `parameter_card.ttl` + `training_card.json`.

   After all seeds complete, `_aggregate()` computes:
   - **Consensus parameters** = per-param median across seeds (via `aggregate_jc_params`).
   - **Consensus SE** = the median seed's Hessian SE (rather than averaging SE across seeds — averaging biases the estimate toward the more-identifiable seeds).
   - **Param spread** = max coefficient of variation across the 5 JC parameters → `dyn:Metric_ParamSpread`.
   - **Surface uncertainty** = median IQR of `σ̂` across seeds on a 50×20 `(ε, ε̇)` grid at `T*=0` → `dyn:Metric_SurfaceUncertainty`.
   - **Adequacy concordance** = fraction of seeds whose median per-test `|ρ_r|` falls below `ADEQUACY_RHO_R_THRESHOLD` (default 0.3) → `dyn:Metric_AdequacyConcordance`.

   Two modes:
   - **Ensemble** (default) — same `TrainingConfig` per seed, varying the random seed only.  Quantifies optimiser / init epistemic uncertainty.
   - **Sweep** — vary `TrainingConfig` per run via `config_overrides` (a list of dicts applied via `dataclasses.replace`).  Useful for hyperparameter comparison; `EnsembleRunner.print_comparison` formats the results.

   Cancellation / GUI progress: the runner accepts a `stop_event: threading.Event` (polled between seeds and propagated into each per-seed trainer for between-epoch cancellation) and an `on_seed_start: Callable[[int, int, Path], None]` callback the GUI uses to update its live `epoch_metrics.csv` watch.

3. **`predictor.py`** — `EnsemblePredictor` is the **inference** counterpart: it loads N already-trained checkpoints from disk (via `forward.checkpoint.load_constitutive_model`) and produces ensemble-averaged predictions in two modes:
   - **Mode 1 — aggregate trajectory curve** — each seed's network is evaluated along every test's actual `(ε, ε̇, T*)` trajectory, interpolated onto a common strain grid, then pointwise-median'd across seeds.  Captures NN behaviour under the experimental trajectories the seeds were trained on.  The vectorised elastic cap goes through the shared `_elastic.elastic_cap_array` helper.
   - **Mode 2 — rate-indexed forward table** — each seed runs `constitutive_predict` at each prescribed constant strain rate (with adiabatic heating); pointwise-median'd across seeds.  Produces MAT_224 Table 1 — the LS-DYNA-consumable load-curve table.

   JC parameter aggregation (median ± IQR + median-seed selection) is shared with `EnsembleRunner` via `_aggregation.aggregate_jc_params` — both paths produce identical consensus.

## Ontology Terms Used

**Direct writes** flow through `calibration.io.ttl_writer` / `calibration.io.ensemble_writer` (see those modules for the full inventory).  The ensemble subpackage assembles the input dicts for the writers; key URIs emitted by the pipeline:

- **`dyn:JCCalibrationActivity`** — one per seed; produced by `_run_single_seed` step 5.
- **`dyn:EnsembleCalibrationActivity`** — one per ensemble; aggregates all seed activity URIs via `prov:hadMember`.
- **`dyn:JCParameterCard`** — one per seed (`is_active=False`); carries the seed's JC parameters + Hessian SE.
- **`dyn:EnsembleParameterCard`** — one per ensemble (`is_active=True`); carries consensus parameters + median-seed SE + ensemble IQR + the three DQV metrics.
- **`dyn:Metric_ParamSpread`** — max CV across the 5 JC params (via `dqv:QualityMeasurement`).
- **`dyn:Metric_SurfaceUncertainty`** — median IQR of `σ̂` over a 50×20 grid (MPa).
- **`dyn:Metric_AdequacyConcordance`** — fraction of adequate seeds.
- **`qudt:QuantityValue`** — JC parameter values; carry `qudt:standardUncertainty` (median-seed Hessian SE) and `dyn:hasEnsembleIQR` (cross-seed IQR) on the ensemble card.

Upstream the runner reads:
- **`dyn:hasMaterial`**, **`dyn:hasFlowStress`**, **`dyn:hasStrain`**, **`dyn:hasStrainRate`**, **`dyn:hasAdiabaticTempRise`** — via the loader-populated `dataset.tests`.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `EnsembleConfig` | dataclass | Configures the runner — seeds, training-config base, optional sweep overrides + labels |
| `EnsembleRunner` | class | Orchestrates N-seed training + aggregation end-to-end |
| `EnsembleResult` | dataclass | Aggregated output — consensus params, IQR, 3 DQV metrics, median-seed index |
| `SeedResult` | dataclass | Per-seed output (`training_result`, `assessment`, `uncertainty`, plus IDs) |
| `EnsemblePredictor` | class | Loads N checkpoints from disk + produces ensemble-averaged predictions |
| `EnsemblePrediction` | dataclass | Combined predictor output (JC consensus + Mode 1 + Mode 2 curves) |
| `Mode1Curve` | dataclass | Aggregate trajectory curve (Mode 1) |
| `Mode2Curve` | dataclass | Single-rate forward curve (Mode 2; `rate: int`) |
| `aggregate_jc_params(per_seed)` | function | Shared aggregation primitive: median + IQR + median-seed-index |

## Usage

**Training-mode ensemble**:
```python
from pathlib import Path
from dynamat.ontology import OntologyManager
from dynamat.ontology.query import CalibrationExperimentLoader
from dynamat.models.calibration.pinn.core import TrainingConfig
from dynamat.models.calibration.pinn.ensemble import EnsembleRunner, EnsembleConfig

om = OntologyManager()
dataset = CalibrationExperimentLoader(om).load("dyn:A356")

cfg = TrainingConfig(max_epochs=5000, random_jc_init=True, seed=42)
ens_cfg = EnsembleConfig(
    n_seeds=5,
    seeds=[42, 123, 256, 512, 789],
    training_config=cfg,
)
runner = EnsembleRunner(
    dataset, ens_cfg, output_dir=Path("runs/A356_ensemble"),
    ontology_manager=om, device="cpu",
)
result = runner.run()
print(f"Consensus: {result.consensus_params}")
print(f"Param spread: {result.param_spread:.4f}")
```

**Inference-mode prediction** (loads checkpoints written by `EnsembleRunner.run`):
```python
from dynamat.models.calibration.pinn.ensemble import EnsemblePredictor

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
# prediction.mode2 is a dict[int, Mode2Curve] keyed by strain rate (/s) —
# rates auto-detected from dataset.strain_rate_range, rounded to rate_step.
```

GUI integration uses `stop_event` + `on_seed_start`; see `gui.widgets.analysis.strength_model_calibration.workers.training_worker`.

## Dependencies

**Upstream** (imports from):
- `torch`, `numpy`, `scipy.interpolate.interp1d` — model forward + interpolation.
- `dynamat.models.calibration.pinn._elastic.elastic_cap_array` — vectorised elastic cap (consumed in `predictor._predict_mode1`).
- `dynamat.models.calibration.pinn.core.config.TrainingConfig` — per-seed training config.
- `dynamat.models.calibration.pinn.core.training.PINNTrainer` — per-seed trainer (lazy import inside `_run_single_seed`).
- `dynamat.models.calibration.pinn.assessment.{ModelAssessor, HessianUncertainty, SurfaceGenerator}` — per-seed assessment + uncertainty + surfaces (lazy).
- `dynamat.models.calibration.pinn.forward.{load_constitutive_model, constitutive_predict, material_from_dataset}` — predictor inference path (lazy).
- `dynamat.models.calibration.io.{ttl_writer, ensemble_writer, json_writer}` — RDF + JSON output writers (lazy).
- `dynamat.ontology.OntologyManager` — type-only via `TYPE_CHECKING`; required at runtime when the runner's TTL-writing path fires.

**Downstream** (imported by):
- `dynamat.models.calibration.pinn.__init__` — re-exports every public symbol lazily.
- `dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker` — GUI worker that drives `EnsembleRunner` in a background thread.
- Notebooks under `notebooks/JC-PINN/` — `JC_PINN_Ensemble.ipynb` (training-mode) and `JC_PINN_Evaluation.ipynb` (inference-mode via `EnsemblePredictor`).

## Notes / Gotchas

- **Shared aggregation primitive.**  `aggregate_jc_params(per_seed) -> (median, iqr, median_seed_index)` in `_aggregation.py` is the single audit point for median / IQR / median-seed math.  Consumed by both `EnsembleRunner._aggregate` (consensus parameter card) and `EnsemblePredictor._extract_jc_params` (consensus predictions).  The median-seed selection minimises an IQR-weighted L1 distance from the per-param median, so different parameter scales (A in MPa, n dimensionless, C ~ 0.01) contribute commensurably.
- **Consensus SE = median-seed SE, not averaged.**  `EnsembleResult.consensus_se` is the Hessian SE of the median seed only, not an across-seed average.  Averaging biases toward the more-identifiable seeds; reporting the median seed's SE preserves a single coherent (parameter, SE) pair on the ensemble card.  IQR across seeds is reported separately via `dyn:hasEnsembleIQR`.
- **`OntologyManager` is required at runtime for TTL writing.**  `EnsembleRunner(..., ontology_manager=None)` constructs OK but every TTL-writing path inside `_run_single_seed` will raise `ValueError` when `CalibrationTTLWriter(self.om)` validates its `ontology_manager` arg.  Fail-soft pattern in `_run_sequential` catches and rolls into `failed_seeds`; the runner then raises `RuntimeError` from `run()` when fewer than 3 seeds succeeded.
- **`sigmoid_corridor` threaded through to per-seed Hessian.**  The trainer's `cfg.sigmoid_corridor` is passed into `HessianUncertainty.compute(..., sigmoid_corridor=cfg.sigmoid_corridor)` so the `prior_dominated` identifiability flag agrees with the convergence-healthy check.  (Item 5 of the C2 audit.)
- **`elastic_modulus` threaded through to per-seed surfaces.**  `SurfaceGenerator(..., elastic_modulus=getattr(dataset, "elastic_modulus", None))` ensures per-seed σ surfaces are capped consistently with the per-seed model assessor.  Without this, ensemble surface CSVs would be uncapped while single-seed GUI runs were capped.  (Item 4 of the C2 audit.)
- **Cancellation propagation: trainer + runner share `stop_event`.**  `EnsembleRunner.stop_event` is checked between seeds *and* forwarded into each per-seed `PINNTrainer` for between-epoch cancellation.  The `on_seed_start` callback fires before each seed is trained, with the live `epoch_metrics.csv` path so the GUI can update its CSV-watch without polling the filesystem.
- **`_aggregate` returns `(EnsembleResult, surface_grid_data)` — no hidden state.**  Previous versions stashed the per-point grid data on `self._surface_grid_data` as a side effect; this leaked an implicit coupling between `_aggregate` and `_write_surface_uncertainty_csv`.  The tuple-return makes the data flow explicit; the writer accepts the grid as an explicit arg.
- **`SeedResult.{training_result, assessment, uncertainty}`** carry `TrainingResult`, `AssessmentResult`, `UncertaintyResult` types via `TYPE_CHECKING` imports — consumers get static knowledge of the dict shapes without forcing eager imports.
- **`Mode2Curve.rate: int`** matches the `int` keys of `EnsemblePrediction.mode2`.  Previous `float` mismatch is closed.
- **`ADEQUACY_RHO_R_THRESHOLD = 0.3` is the conventional cutoff** used in the calibration audit notes for "JC functional form is adequate".  Module-level constant rather than inline magic number so a future tune-up lands in one place.
- **Tier-C H (deferred)**: `_compute_surface_uncertainty`'s 50×20 grid overlaps `SurfaceGenerator.generate_residual_surface`'s construction.  Different aggregation semantics (across-seed median vs per-model NN−JC residual); cross-reference in the runner method's Notes.  Defer until a third grid-based diagnostic needs the shared scaffolding.

## See Also

- `src/dynamat/models/calibration/pinn/_elastic.py` — shared `elastic_cap_array` consumed by `predictor._predict_mode1`.
- `src/dynamat/models/calibration/pinn/core/` — supplies the trainer + per-seed `TrainingResult`.
- `src/dynamat/models/calibration/pinn/assessment/` — supplies the per-seed assessor + uncertainty + surface generators.
- `src/dynamat/models/calibration/pinn/forward/` — supplies the checkpoint loader + `constitutive_predict` (predictor's Mode 2 driver).
- `src/dynamat/models/calibration/io/` — RDF + JSON writers consumed by `EnsembleRunner._run_single_seed` + `_write_ensemble_outputs`.
- `notebooks/JC-PINN/JC_PINN_Ensemble.ipynb` — training-mode walk-through.
- `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` — inference-mode walk-through (via `EnsemblePredictor`).
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-file commit log for the doc pass this README closes the ensemble leg of.
