# PINN Ensemble

Multi-seed training orchestration + prediction aggregation for the PINN — produces consensus parameters + DQV quality metrics for the ensemble parameter card.

## Role in the Platform

`models.calibration.pinn.ensemble` is the top of the PINN training pipeline.  Where `core/` trains one seed end-to-end, `assessment/` evaluates one trained model, and `forward/` predicts from one trained model, **`ensemble/` coordinates N of them and aggregates the results**.  Four modules:

1. **`_aggregation.py`** — the pure-function consensus primitives, shared by the runner, the predictor and the snapshot rebuild so consensus math has a single audit point:
   - `aggregate_params(per_seed) -> (median, iqr, median_seed_index)`.  Median seed = `argmin_i Σ_p |p_i − median_p| / iqr_safe_p` (IQR-weighted L1 distance from the per-param median).
   - `param_spread(per_seed) -> float` — max coefficient of variation.
   - `adequacy_concordance(assessments) -> float` — gates on each seed's median per-test `adequacy_ratio` (`RMSE_r / RMSE`, threshold 1.0); `seed_rho_r_median(assessment)` survives as an ungated CSV diagnostic (rho_r is structurally ~1 at SHPB sampling density, so the pre-2026-08-05 `rho_r < 0.3` gate could never fire).
   - `surface_uncertainty_grid(networks, dataset) -> (median_iqr, grid_rows)`.
   - `select_aggregation_indices(stages, requested_stage)` — the stage-filtered subset rule (exclude never-latched fallback seeds; aggregate everyone when fewer than 3 latched).
   - `majority_flags(flag_dicts)` — per-parameter majority identifiability vote, pessimistic tie-break.
   - `assess_consensus(params, dataset, model, ctx)` — fit metrics of the exact consensus vector, evaluated through `model.stress_np` against the experimental data (no NN; same six metrics and semantics as the SimplifiedFit card, through the same `calibration.io._metrics.fit_quality_row`).  The dataset's validation tests are scored apart (`validation_per_test` / `validation_summary`), which the ensemble card states `dqv:computedOn` the run's validation set.
   - `aggregate_ensemble(...)` — the one-call composition of all of the above; both `EnsembleRunner._aggregate` and `snapshot.aggregate_snapshot_consensus` delegate to it, so a rebuilt consensus and a freshly-trained one cannot drift.

   Torch is imported lazily inside the primitives that need it, so the median / spread / concordance math stays torch-free.

2. **`snapshot.py`** — stage re-derivation.  Every seed's derived artefacts come from **one checkpoint stage**, `EnsembleConfig.snapshot_stage`, defaulting to `best_clean` rather than `final` (`DEFAULT_ENSEMBLE_STAGE`): across the SS316 campaign the final-epoch head drifts off the starved-delta / NLLS consensus while the phase-3 clean latch stays on it, so a median over `best_clean` heads is the more consistent aggregate.

   - `resolve_seed_stage(seed_dir, stage)` — the requested stage, or `final` when this seed never latched it.  `best_clean` is a latch, so a partial ensemble is normal; falling back beats dropping a seed (which can push the ensemble under its 3-seed minimum after N full trainings) or failing the run.
   - `rederive_seed_snapshot(...) -> SeedSnapshot` — one seed, recording both the requested and effective stage.
   - `rederive_ensemble_snapshot(seed_dirs, stage, dataset, ...) -> EnsembleSnapshotBundle` — the N-seed fan-out plus a consensus recomputed through the primitives above.  Used by the wizard's Export page as the retrofit path over an already-exported ensemble; `EnsembleSnapshotBundle.is_mixed` / `.fallback_seeds` / `.stage_summary()` report the stage coverage.
   - `rewrite_seed_cards(...)` — rewrites each member's `parameter_card.ttl` + `training_card.json` after a retrofit, so an ensemble card claiming `best_clean` never sits beside members describing the final epoch.

3. **`runner.py`** — `EnsembleRunner` trains N seeds end-to-end through the full per-seed pipeline.

   **Seed slate.**  `EnsembleConfig.seeds` is normally left `None` and *derived*: `__post_init__` spawns it from `training_config.root_seed` via `core.config.spawn_seeds`, so **one integer reproduces the whole ensemble**.  Until 2026-08-06 the members came from `secrets.randbelow`, which is unreproducible from any input — the seeds were recorded on each member's card but could never be regenerated, so re-running a published ensemble meant reading N cards and re-entering them by hand.  An explicit list is still honoured and **is** the member count: `__post_init__` raises when `len(seeds) != n_seeds` rather than silently truncating (before that date `labels` was generated from `n_seeds` while the run loop walked `seeds`, so a mismatch left the member count on disk disagreeing with the one recorded on the activity).  Repeated seeds are refused — identical seeds train identical runs and would pull the across-seed median and IQR toward that value while presenting as independent evidence.

   Each member's spawned seed is stamped onto its own config copy (`dc_replace(cfg, seed=seed)`) before training.  The trainer already took it as a kwarg, but the config is what the per-seed hyperparameter BNode is written from, so leaving the base value there made every member's TTL claim the same seed while its parameter card carried the real one.  `root_seed` is deliberately *not* replaced: every member shares it, and that is what makes the ensemble regenerable from any one of its cards.

   1. Train via `PINNTrainer`.
   2. Re-derive from `config.snapshot_stage` via `snapshot.rederive_seed_snapshot`, which runs `ModelAssessor` (with the dataset's `elastic_modulus`), `HessianUncertainty` (with `cfg.sigmoid_corridor` threaded through so the `prior_dominated` diagnostic uses the same band as the convergence-healthy check) and `SurfaceGenerator` (sliced at `T*_ref` from `dynamat.ontology.query.resolve_surface_tstar_ref`: an explicit `EnsembleConfig.surface_tstar_ref`, else the run's pin, the bounds card's value, then the dataset mid-envelope; the rule every wizard page applies) against that stage's checkpoint.
   3. Patch the `TrainingResult`'s `network` / `parameter_layer` / `jc_params` / `sigmoid_values` with the snapshot's, so every downstream consumer — consensus aggregation, the CSV writers, the wizard's per-seed diagnostic plots — describes one network.  `converged` / `convergence_epoch` are left alone: those are facts about the training run, not about the exported network.
   4. Write per-seed `calibration_activity.ttl` + `parameter_card.ttl` + `training_card.json`, with the seed's *effective* stage as `dyn:hasExportSnapshot`.

   After all seeds complete, `_aggregate()` delegates to `aggregate_ensemble` (over the snapshot heads of the **stage-matched seed subset** — never-latched fallback seeds are excluded from the statistics but keep their per-seed artefacts and `s1..sN` CSV columns):
   - **Consensus parameters** = per-param median across aggregated seeds (via `aggregate_params`).
   - **Card uncertainty** = the across-seed IQR (`qudt:standardUncertainty` AND `dyn:hasEnsembleIQR`).  The median seed's Hessian SE survives only in `training_card.json` (`consensus_se`) for diagnostics — the SS316 campaign measured it understating the seed-to-seed spread by 50-100×, so it must not be quoted as the ensemble's uncertainty.
   - **Consensus assessment** = `assess_consensus` fit metrics of the exact consensus vector → the card's `dyn:RMSEMetric` etc. + `ensemble_summary/consensus_assessment.csv`; over the validation set, the same metrics `dqv:computedOn` it.  Each activity's config names the set the dataset held out (`_config_with_snapshot`), whatever the caller's config says, so a card never names a set its activity does not write.  The component-wise median mixes parameters from different seeds, so its fit is measured, not assumed.
   - **Identifiability flags** = per-parameter majority vote across aggregated seeds.
   - **Param spread** = max coefficient of variation across the model's parameters → `dyn:ParamSpreadMetric`.
   - **Surface uncertainty** = median IQR of `σ̂` across aggregated seeds on a 50×20 `(ε, ε̇)` grid at `T*=0` → `dyn:SurfaceUncertaintyMetric`.
   - **Adequacy concordance** = fraction of aggregated seeds whose median per-test `adequacy_ratio` falls below `ADEQUACY_RATIO_THRESHOLD` (1.0) → `dyn:AdequacyConcordanceMetric`.

   Two modes:
   - **Ensemble** (default) — same `TrainingConfig` per seed, varying the random seed only.  Quantifies optimiser / init epistemic uncertainty.
   - **Sweep** — vary `TrainingConfig` per run via `config_overrides` (a list of dicts applied via `dataclasses.replace`).  Useful for hyperparameter comparison; `EnsembleRunner.print_comparison` formats the results.

   Cancellation / GUI progress: the runner accepts a `stop_event: threading.Event` (polled between seeds and propagated into each per-seed trainer for between-epoch cancellation) and an `on_seed_start: Callable[[int, int, Path], None]` callback the GUI uses to update its live `epoch_metrics.csv` watch.

4. **`predictor.py`** — `EnsemblePredictor` is the **inference** counterpart: it loads N already-trained checkpoints from disk (via `forward.checkpoint.load_constitutive_model`) and produces ensemble-averaged predictions in two modes:
   - **Mode 1 — aggregate trajectory curve** — each seed's network is evaluated along every test's actual `(ε, ε̇, T*)` trajectory, interpolated onto a common strain grid, then pointwise-median'd across seeds.  Captures NN behaviour under the experimental trajectories the seeds were trained on.  The vectorised elastic cap goes through the shared `_elastic.elastic_cap_array` helper.
   - **Mode 2 — rate-indexed forward table** — each seed runs `constitutive_predict` at each prescribed constant strain rate (with adiabatic heating); pointwise-median'd across seeds.  Produces MAT_224 Table 1 — the LS-DYNA-consumable load-curve table.

   JC parameter aggregation (median ± IQR + median-seed selection) is shared with `EnsembleRunner` via `_aggregation.aggregate_params` — both paths produce identical consensus.

## Ontology Terms Used

**Direct writes** flow through `calibration.io.ttl_writer` / `calibration.io.ensemble_writer` (see those modules for the full inventory).  The ensemble subpackage assembles the input dicts for the writers; key URIs emitted by the pipeline:

- **`dyn:JCCalibrationActivity`** — one per seed; produced by `_run_single_seed` step 5.
- **`dyn:EnsembleCalibrationActivity`** — one per ensemble; aggregates all seed activity URIs via `prov:hadMember`.
- **`dyn:JCParameterCard`** — one per seed (`is_active=False`); carries the seed's JC parameters + Hessian SE.
- **`dyn:EnsembleParameterCard`** — one per ensemble (`is_active=True`); carries consensus parameters + median-seed SE + ensemble IQR + the three DQV metrics.
- **`dyn:ParamSpreadMetric`** — max CV across the 5 JC params (via `dqv:QualityMeasurement`).
- **`dyn:SurfaceUncertaintyMetric`** — median IQR of `σ̂` over a 50×20 grid (MPa).
- **`dyn:AdequacyConcordanceMetric`** — fraction of adequate seeds.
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
| `aggregate_params(per_seed)` | function | Shared aggregation primitive: median + IQR + median-seed-index |
| `param_spread(per_seed)` | function | Max coefficient of variation → `dyn:ParamSpreadMetric` |
| `adequacy_concordance(assessments)` | function | Fraction of adequate seeds (adequacy_ratio < 1.0) → `dyn:AdequacyConcordanceMetric` |
| `surface_uncertainty_grid(networks, dataset)` | function | Cross-seed σ̂ IQR grid → `dyn:SurfaceUncertaintyMetric` + CSV rows |
| `aggregate_ensemble(...)` | function | One-call consensus composition (subset filter + median/IQR + flags + re-assessment) |
| `assess_consensus(params, dataset, ...)` | function | Fit metrics of the consensus vector (constitutive vs data, no NN) |
| `DEFAULT_ENSEMBLE_STAGE` | constant | `"best_clean"` — the stage an ensemble derives from unless told otherwise |
| `resolve_seed_stage(seed_dir, stage)` | function | Requested stage, or `"final"` when this seed never latched it |
| `available_ensemble_stages(seed_dirs)` | function | Stages at least one seed can serve, canonical order |
| `SeedSnapshot` | dataclass | One seed's re-derivation + the stage it actually used |
| `EnsembleSnapshotBundle` | dataclass | N-seed re-derivation + the consensus recomputed from it |
| `rederive_seed_snapshot(...)` | function | Re-derive one seed at a stage, with fallback |
| `rederive_ensemble_snapshot(...)` | function | Re-derive every seed + re-aggregate (the Export-page retrofit) |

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
    created_by="dyn:User_ErwinCazares",  # required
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

- **Shared aggregation primitive.**  `aggregate_params(per_seed) -> (median, iqr, median_seed_index)` in `_aggregation.py` is the single audit point for median / IQR / median-seed math.  Consumed by both `EnsembleRunner._aggregate` (consensus parameter card) and `EnsemblePredictor._extract_jc_params` (consensus predictions).  The median-seed selection minimises an IQR-weighted L1 distance from the per-param median, so different parameter scales (A in MPa, n dimensionless, C ~ 0.01) contribute commensurably.
- **Card uncertainty = across-seed IQR; `consensus_se` is diagnostics-only.**  Since 2026-08-05 the ensemble card's `qudt:standardUncertainty` carries the per-parameter IQR (also on `dyn:hasEnsembleIQR`), because the SS316 campaign measured the median seed's Hessian SE understating the seed-to-seed spread by 50-100× (C: SE ±2.3e-4 vs range 0.018–0.049).  `EnsembleResult.consensus_se` still holds the median seed's SE for `training_card.json` / notebook diagnostics — do not quote it as the ensemble's uncertainty.
- **`created_by` is required.**  Every activity and card the runner writes records its creator (`dyn:hasCreatedBy`) and every activity its operator (`dyn:hasUser`, review finding H8); `EnsembleRunner(..., created_by=None)` raises `ValueError` at construction, before any training.  `rewrite_seed_cards(..., modified_by=user)` keeps each seed card's creation stamps and records the retrofit user as modifier.
- **`OntologyManager` is required at runtime for TTL writing.**  `EnsembleRunner(..., ontology_manager=None)` constructs OK but every TTL-writing path inside `_run_single_seed` will raise `ValueError` when `CalibrationTTLWriter(self.om)` validates its `ontology_manager` arg.  Fail-soft pattern in `_run_sequential` catches and rolls into `failed_seeds`; the runner then raises `RuntimeError` from `run()` when fewer than 3 seeds succeeded.
- **`sigmoid_corridor` threaded through to per-seed Hessian.**  The trainer's `cfg.sigmoid_corridor` is passed into `HessianUncertainty.compute(..., sigmoid_corridor=cfg.sigmoid_corridor)` so the `prior_dominated` identifiability flag agrees with the convergence-healthy check.  (Item 5 of the C2 audit.)
- **`elastic_modulus` threaded through to per-seed surfaces.**  `SurfaceGenerator(..., elastic_modulus=getattr(dataset, "elastic_modulus", None))` ensures per-seed σ surfaces are capped consistently with the per-seed model assessor.  Without this, ensemble surface CSVs would be uncapped while single-seed GUI runs were capped.  (Item 4 of the C2 audit.)
- **Cancellation propagation: trainer + runner share `stop_event`.**  `EnsembleRunner.stop_event` is checked between seeds *and* forwarded into each per-seed `PINNTrainer` for between-epoch cancellation.  The `on_seed_start` callback fires before each seed is trained, with the live `epoch_metrics.csv` path so the GUI can update its CSV-watch without polling the filesystem.
- **`_aggregate` returns `(EnsembleResult, surface_grid_data)` — no hidden state.**  Previous versions stashed the per-point grid data on `self._surface_grid_data` as a side effect; this leaked an implicit coupling between `_aggregate` and `_write_surface_uncertainty_csv`.  The tuple-return makes the data flow explicit; the writer accepts the grid as an explicit arg.
- **`SeedResult.{training_result, assessment, uncertainty}`** carry `TrainingResult`, `AssessmentResult`, `UncertaintyResult` types via `TYPE_CHECKING` imports — consumers get static knowledge of the dict shapes without forcing eager imports.
- **`Mode2Curve.rate: int`** matches the `int` keys of `EnsemblePrediction.mode2`.  Previous `float` mismatch is closed.
- **The adequacy gate is `adequacy_ratio < 1.0`, not rho_r.**  `ADEQUACY_RHO_R_THRESHOLD = 0.3` survives only as an ungated diagnostic label: at 25k points/test the lag-1 autocorrelation of residuals between two smooth curves is ~1 by construction, so the rho_r gate flagged literally every seed of every SS316 run inadequate.  `ADEQUACY_RATIO_THRESHOLD = 1.0` gates on `RMSE_r / RMSE` (sampling-density-independent, observed range 0.09–0.28) — "the constitutive form loses less accuracy against the NN than the NN loses against the data".
- **Ensembles derive from `best_clean`, not `final`.**  `EnsembleConfig.snapshot_stage` defaults to the phase-3 clean latch.  A median over final-epoch heads was the historical behaviour and is what the SS316 campaign showed drifting off the starved-delta / NLLS consensus; the clean latch stays on it.  Pass `snapshot_stage="final"` to restore the old behaviour explicitly.
- **Per-seed stage fallback is deliberate, and recorded.**  A seed with no `checkpoint_best_clean.pt` uses `final`.  Dropping it risks the 3-seed minimum after N full trainings; failing the run wastes them.  The fallback surfaces in `SeedResult.snapshot_stage`, in that seed's own `dyn:hasExportSnapshot`, in the `snapshot` column of `ensemble_summary/adequacy_concordance.csv`, in the ensemble JSON's `snapshot_stages` / `mixed_snapshot`, and in an Export-page confirm dialog.  `EnsembleResult.snapshot_stage` is what was *asked for*; `EnsembleResult.snapshot_stages()` is what each seed *served*.
- **`run_name` switches the writers to prefixed filenames.**  A fresh run writes bare `calibration_activity.ttl` etc. into its temp tree and the GUI finalize step adds the `<run_name>_` prefix at copy time.  A retrofit writes into an already-finalized folder, where `_prefix_top_level_files` skips a rename whose target exists — leaving a stale prefixed card beside a fresh bare one (the single-seed failure mode fixed in `4b2a4007`).  `EnsembleRunner(..., run_name=...)` routes every top-level write through `_artefact_path` instead.
- **Tier-C H (resolved)**: the 50×20 cross-seed grid that overlapped `SurfaceGenerator.generate_residual_surface`'s construction now lives in `_aggregation.surface_uncertainty_grid`, shared by the runner and the snapshot rebuild.  The semantic difference stands — across-seed IQR at each grid point vs per-model NN−JC residual within one seed — so the two remain separate functions rather than one parameterised helper.
- **The activity TTL lists `surfaces/` when the folder exists** (`_ensemble_surface_files`).  The inline path never writes ensemble-level surfaces, so this is normally empty; the ensemble merge (`state/ensemble_merge.py` on the GUI side) generates cross-member OOD surfaces (`EnsembleSurfaceGenerator`) into the destination *before* driving the writers, and the TTL names what the folder ships.

## See Also

- `src/dynamat/models/calibration/pinn/_elastic.py` — shared `elastic_cap_array` consumed by `predictor._predict_mode1`.
- `src/dynamat/models/calibration/pinn/core/` — supplies the trainer + per-seed `TrainingResult`.
- `src/dynamat/models/calibration/pinn/assessment/` — supplies the per-seed assessor + uncertainty + surface generators.
- `src/dynamat/models/calibration/pinn/forward/` — supplies the checkpoint loader + `constitutive_predict` (predictor's Mode 2 driver).
- `src/dynamat/models/calibration/io/` — RDF + JSON writers consumed by `EnsembleRunner._run_single_seed` + `_write_ensemble_outputs`.
- `notebooks/JC-PINN/JC_PINN_Ensemble.ipynb` — training-mode walk-through.
- `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` — inference-mode walk-through (via `EnsemblePredictor`).
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-file commit log for the doc pass this README closes the ensemble leg of.
