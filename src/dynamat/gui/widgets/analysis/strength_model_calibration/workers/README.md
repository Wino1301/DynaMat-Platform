# Background Workers

`QThread` subclasses that keep the GUI responsive during long-running work — data loading, model training, snapshot rebuilds, and post-hoc ensemble assembly. Each worker exposes `pyqtSignal`s the page subscribes to.

## Role in the Platform

- **`data_loader_worker.py`** — `DataLoaderWorker` wraps `CalibrationExperimentLoader.load`. Used by Page 2 ("Dataset Exploration"). The loader does SPARQL discovery + CSV parsing + adiabatic-temperature-rise computation + science-window resolution — none of which should run on the Qt main thread, especially when the dataset spans 10+ tests across multiple CSV files.

- **`training_worker.py`** — `TrainingWorker` wraps `PINNTrainer` (single-seed) or `EnsembleRunner` (multi-seed). Used by Page 3 ("Training Configuration"). Training can take minutes; the worker exposes `stop_requested` (a `threading.Event`) for cooperative cancellation between epochs and `active_csv_path` so the page can poll `epoch_metrics.csv` for live progress display.

Both workers handle their own exception envelope — uncaught errors are caught + formatted as tracebacks + re-emitted as `finished_error` signals so the page can show a dialog without the application crashing.

## Ontology Terms Used

None directly. Both workers hand off to lower-level pipelines (`CalibrationExperimentLoader`, `PINNTrainer`, `EnsembleRunner`) which carry the ontology coupling internally.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `DataLoaderWorker(om, material_uri, ...) ` | class | Wraps `CalibrationExperimentLoader.load` |
| `TrainingWorker(dataset, training_config, output_dir, ensemble_enabled, ensemble_size, ontology_manager, parent)` | class | Wraps `PINNTrainer` or `EnsembleRunner` |
| `SnapshotRebuildWorker(run_dir, stage, dataset, training_config, model, ctx, device, parent)` | class | Wraps `assessment.snapshot.rederive_snapshot` — re-derives the card head / SE / assessment / surfaces from a stage checkpoint for the Export page's snapshot selector (`finished_ok(SnapshotBundle)` / `finished_error(str)`) |
| `EnsembleBuildWorker(member_dirs, ontology_manager, stage, device, parent)` | class | Wraps `state._ensemble_builder.build_posthoc_ensemble_state` — assembles a post-hoc ensemble from selected finalized single-seed runs for the launcher's Build Ensemble action (`finished_ok(CalibrationState)` / `finished_error(str)` / per-member `progress(int, int, str)`) |

### Signals

`DataLoaderWorker`:
- `finished_ok(CalibrationDataset)` — emitted on success.
- `finished_error(str)` — emitted with formatted traceback on failure.
- `status(str)` — progress messages.

`TrainingWorker`:
- `seed_started(int, int)` — emitted before each seed in ensemble mode, with `(seed_idx, total)`.
- `finished_ok(dict)` — emitted with `{training_result, assessment, uncertainty, output_dir, stopped_early}` on success.
- `finished_error(str)` — emitted with formatted traceback on failure.

### Public attributes

`TrainingWorker.stop_requested` — `threading.Event`; set by the page when the user clicks Stop Early.  Both the trainer (between epochs) and the runner (between seeds, between epochs) poll it.

`TrainingWorker.active_csv_path` — `Path | None`; the currently-active `epoch_metrics.csv` the page polls for live progress.  In ensemble mode this rotates as each seed starts.

## Usage

```python
# Data-loader worker (from Page 2)
self._worker = DataLoaderWorker(
    self.ontology_manager,
    material_uri=self.state.material_uri,
    quality_measurement_criteria=self.state.quality_measurement_criteria,
    quality_assessment_criteria=self.state.quality_assessment_criteria,
    batch_uris=self.state.batch_uris,
    parent=self,
)
self._worker.finished_ok.connect(self._on_data_loaded)
self._worker.finished_error.connect(self._on_data_error)
self._worker.status.connect(lambda msg: self.set_status(msg))
self._worker.start()

# Training worker (from Page 3)
self._worker = TrainingWorker(
    dataset=self.state.dataset,
    training_config=training_config,
    output_dir=output_dir,
    ensemble_enabled=self.state.ensemble_enabled,
    ensemble_size=self.state.ensemble_size,
    ontology_manager=self.ontology_manager,
    parent=self,
)
self._worker.seed_started.connect(self._on_seed_started)
self._worker.finished_ok.connect(self._on_training_finished)
self._worker.finished_error.connect(self._on_training_error)
self._worker.start()
```

## Dependencies

**Upstream**:
- `PyQt6.QtCore.QThread` / `pyqtSignal` — Qt thread + signal types.
- `dynamat.ontology.query.CalibrationExperimentLoader` — loader the data worker wraps.
- `dynamat.models.calibration.pinn` (lazy facade) — `PINNTrainer`, `ModelAssessor`, `HessianUncertainty`, `SurfaceGenerator`, `EnsembleConfig`, `EnsembleRunner`.

**Downstream consumers**:
- `pages.dataset_exploration_page.DatasetExplorationPage` — owns `DataLoaderWorker`.
- `pages.training_config_page.TrainingConfigPage` — owns `TrainingWorker`.

## Notes

- **Cooperative cancellation, not pre-emption.** `TrainingWorker.stop_requested` is a `threading.Event`; the trainer / runner check it between epochs. The GUI can request a stop but can't force one mid-epoch — fine for typical 100-epoch runs but worth knowing if a future training mode introduces 10+ second epochs.
- **Elastic modulus passes through in MPa.** The ontology stores `dyn:hasElasticModulus` as a QV BNode with `unit:MegaPA` (see `material_individuals.ttl`) and `CalibrationExperimentLoader._get_material_properties` extracts the numeric value as-is into `dataset.elastic_modulus`. The worker hands it to `ModelAssessor` / `SurfaceGenerator` without conversion. A previous incarnation of this worker assumed GPa and called a `_gpa_to_mpa(self.dataset.elastic_modulus_gpa)` helper — both the attribute name and the conversion were wrong; the helper has been removed.
- **All `dynamat.models.calibration.pinn` imports go through the lazy facade.** `from dynamat.models.calibration.pinn import ModelAssessor, ...` instead of the long path `dynamat.models.calibration.pinn.assessment.model_assessor.ModelAssessor`; lets the PINN package author rewire internals without breaking the GUI worker (Tier-C 4).
- **`TrainingWorker` dispatches PINN vs SimplifiedFit by config type.** When `training_config` is a `JCFitConfig`, `run()` short-circuits to `_run_simplified_fit` — a CPU / torch-free `fit_jc_parameters` → `compute_uncertainty` → `assess_fit` chain that returns the same result-dict contract the PINN paths emit (`training_result` = `FitResult`; `uncertainty` / `assessment` as Fit-shaped dicts the writer reads via `.get(...)`). It runs synchronously in seconds, so there is no epoch CSV, `stop_event`, or `active_csv_path` (Page 3's poll no-ops when the latter is `None`), and no ensemble / warm-start branch. The PINN paths (`_run_single` / `_run_continued` / `_run_ensemble`) construct `PINNTrainer` / `EnsembleRunner` as before.
- **Active-CSV tracking.** `active_csv_path` is set immediately after the trainer (single-seed) or runner (per-seed via `on_seed_start` callback) constructs its logger. Page 3's `_poll_training_progress` reads this attribute on a 500-ms timer.

## See Also

- `src/dynamat/models/calibration/pinn/core/training.py` — `PINNTrainer` (single-seed).
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — `EnsembleRunner` (multi-seed).
- `src/dynamat/ontology/query/calibration_experiment_loader.py` — the loader the data worker wraps.
