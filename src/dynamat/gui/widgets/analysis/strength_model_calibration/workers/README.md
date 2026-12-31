# Background Workers

`QThread` subclasses that keep the GUI responsive during long-running data loading and model training. Each worker exposes `pyqtSignal`s the page subscribes to.

## Role in the Platform

- **`data_loader_worker.py`** — `DataLoaderWorker` wraps `CalibrationExperimentLoader.load`. Used by Page 2 ("Dataset Exploration"). The loader does SPARQL discovery + CSV parsing + adiabatic-temperature-rise computation + science-window resolution — none of which should run on the Qt main thread, especially when the dataset spans 10+ tests across multiple CSV files.

- **`training_worker.py`** — `TrainingWorker` wraps one calibration run: `PINNTrainer` cold/warm-start (Continue) or the SimplifiedFit scipy path. Used by Page 3 ("Training Configuration"). Training can take minutes; the worker exposes `stop_requested` (a `threading.Event`) for cooperative cancellation between epochs and `active_csv_path` so the page can poll `epoch_metrics.csv` for live progress display.  The single-seed pipeline itself is the module-level `run_single_calibration` (train → assess → uncertainty → surfaces), shared with the campaign worker.  The inline ensemble path (`EnsembleRunner` dispatched from this worker) retired 2026-08-10.

- **`campaign_worker.py`** — `CampaignWorker` runs a seed campaign: the same config across sequential seeds (form seed, then +1 per member), one independent single-seed run after another, each auto-exported through the same validate-first gate the Export page applies (`state.campaign.export_campaign_member`).  Per-member failure containment (a diverged training or blocked export is a report row, not a campaign abort); Stop lands mid-epoch and between members; the wizard state is never touched from the thread — members export through `dataclasses.replace` clones.  With `state.discard_failing_members` on (Page 3's "Discard Gate Failures"), members failing the surface gate are dropped before they claim a slot and reported as `gate_discarded` — a distinct status from `export_blocked`, so a working filter never reads as a malfunction.  The same flag arms the trainer's Phase-1 check (`abort_on_phase1_swap`): a member whose temperature branch rose more than 3× over the T* box by the end of Phase 1 stops there and is reported as `phase1_discarded`.  With the flag off it trains on, and its row's detail carries the warning.  The ensemble is built afterwards from the gate-passing runs via the model browser's merge.

Both workers handle their own exception envelope — uncaught errors are caught + formatted as tracebacks + re-emitted as `finished_error` signals so the page can show a dialog without the application crashing.

## Ontology Terms Used

None directly. Both workers hand off to lower-level pipelines (`CalibrationExperimentLoader`, `PINNTrainer`, `EnsembleRunner`) which carry the ontology coupling internally.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `DataLoaderWorker(om, material_uri, ...) ` | class | Wraps `CalibrationExperimentLoader.load` |
| `TrainingWorker(dataset, training_config, output_dir, parent, parent_checkpoint_path)` | class | One calibration run: `PINNTrainer` cold/warm-start or SimplifiedFit |
| `run_single_calibration(dataset, training_config, output_dir, device, stop_event, on_csv_path)` | function | The Qt-free single-seed pipeline both workers share |
| `CampaignWorker(state, ontology_manager, created_by, parent)` | class | Sequential seed campaign with gated unattended exports |
| `SnapshotRebuildWorker(run_dir, stage, dataset, training_config, model, ctx, device, parent)` | class | Wraps `assessment.snapshot.rederive_snapshot` — re-derives the card head / SE / assessment / surfaces from a stage checkpoint for the Export page's snapshot selector (`finished_ok(SnapshotBundle)` / `finished_error(str)`) |

### Signals

`DataLoaderWorker`:
- `finished_ok(CalibrationDataset)` — emitted on success.
- `finished_error(str)` — emitted with formatted traceback on failure.
- `status(str)` — progress messages.

`TrainingWorker`:
- `seed_started(int, int)` — emitted once with `(1, 1)` (kept two-arg for the shared page handler).
- `finished_ok(dict)` — emitted with `{training_result, assessment, uncertainty, output_dir, derived_stage, stopped_early}` on success.
- `finished_error(str)` — emitted with formatted traceback on failure.

`CampaignWorker`:
- `seed_started(int, int)` — `(member_idx, total)` before each member, same contract as `TrainingWorker` so the page handler is reused.
- `member_finished(dict)` — one report row (`state.campaign.build_report_row`) as each member settles, pass or fail.
- `finished_ok(dict)` — `{report, last_result, last_destination, stopped_early}`; `last_result` is the last *exported* member's result dict.
- `finished_error(str)` — traceback of an error outside the per-member containment.

### Public attributes

`stop_requested` (both workers) — `threading.Event`; set by the page when the user clicks Stop Early.  The trainer polls it between epochs; the campaign additionally checks it between members.

`active_csv_path` (both workers) — `Path | None`; the currently-active `epoch_metrics.csv` the page polls for live progress.  In a campaign this rotates as each member starts.

## Usage

```python
# Data-loader worker (from Page 2)
self._worker = DataLoaderWorker(
    self.ontology_manager,
    material_uri=self.state.material_uri,
    quality_measurement_criteria=self.state.quality_measurement_criteria,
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
    parent=self,
)
self._worker.seed_started.connect(self._on_seed_started)
self._worker.finished_ok.connect(self._on_training_finished)
self._worker.finished_error.connect(self._on_training_error)
self._worker.start()

# Campaign worker (from Page 3, campaign toggle on)
self._worker = CampaignWorker(
    state=self.state, ontology_manager=self.ontology_manager,
    created_by=current_user, parent=self,
)
self._worker.seed_started.connect(self._on_seed_started)
self._worker.member_finished.connect(self._on_member_finished)
self._worker.finished_ok.connect(self._on_campaign_finished)
self._worker.finished_error.connect(self._on_training_error)
self._worker.start()
```

## Dependencies

**Upstream**:
- `PyQt6.QtCore.QThread` / `pyqtSignal` — Qt thread + signal types.
- `dynamat.ontology.query.CalibrationExperimentLoader` — loader the data worker wraps.
- `dynamat.models.calibration.pinn` (lazy facade) — `PINNTrainer`, `ModelAssessor`, `HessianUncertainty`, `SurfaceGenerator`.
- `state.campaign` — the campaign worker's per-member unattended export + report rows.
- `dynamat.models.calibration.pinn.core.config.sequential_seeds` — the campaign's member-seed rule.

**Downstream consumers**:
- `pages.dataset_exploration_page.DatasetExplorationPage` — owns `DataLoaderWorker`.
- `pages.training_config_page.TrainingConfigPage` — owns `TrainingWorker` and `CampaignWorker` (dispatch on the campaign toggle).

## Notes

- **Cooperative cancellation, not pre-emption.** `stop_requested` is a `threading.Event`; the trainer checks it between epochs (the campaign also between members). The GUI can request a stop but can't force one mid-epoch — fine for typical 100-epoch runs but worth knowing if a future training mode introduces 10+ second epochs.  A stopped campaign keeps every member already exported and reports them.
- **Elastic modulus passes through in MPa.** The ontology stores `dyn:hasElasticModulus` as a QV BNode with `unit:MegaPA` (see `material_individuals.ttl`) and `CalibrationExperimentLoader._get_material_properties` extracts the numeric value as-is into `dataset.elastic_modulus`. The worker hands it to `ModelAssessor` / `SurfaceGenerator` without conversion. A previous incarnation of this worker assumed GPa and called a `_gpa_to_mpa(self.dataset.elastic_modulus_gpa)` helper — both the attribute name and the conversion were wrong; the helper has been removed.
- **All `dynamat.models.calibration.pinn` imports go through the lazy facade.** `from dynamat.models.calibration.pinn import ModelAssessor, ...` instead of the long path `dynamat.models.calibration.pinn.assessment.model_assessor.ModelAssessor`; lets the PINN package author rewire internals without breaking the GUI worker (Tier-C 4).
- **`TrainingWorker` dispatches PINN vs SimplifiedFit by config type.** When `training_config` is a `JCFitConfig`, `run()` short-circuits to `_run_simplified_fit` — a CPU / torch-free `fit_parameters` → `compute_uncertainty` → `assess_fit` chain that returns the same result-dict contract the PINN paths emit (`training_result` = `FitResult`; `uncertainty` / `assessment` as Fit-shaped dicts the writer reads via `.get(...)`). It runs synchronously in seconds, so there is no epoch CSV, `stop_event`, or `active_csv_path` (Page 3's poll no-ops when the latter is `None`), and no warm-start branch. The PINN paths (`_run_single` / `_run_continued`) delegate to `run_single_calibration`.
- **Active-CSV tracking.** `active_csv_path` is set immediately after each trainer constructs its logger (via the `on_csv_path` callback of `run_single_calibration`). Page 3's `_poll_training_progress` reads this attribute on a 500-ms timer.
- **Campaign exports are validate-first, per member.** Each member goes slot-resolve → prepare → card-vs-checkpoint pre-flight → per-file SHACL (`state._export_validation`) → finalize; a failure raises before finalize, so a non-conforming member never reaches the calibration tree — it becomes a report row instead, and its staged temp tree is left for diagnosis.

## See Also

- `src/dynamat/models/calibration/pinn/core/training.py` — `PINNTrainer` (single-seed).
- `../state/campaign.py` — the campaign's unattended-export half.
- `../state/ensemble_merge.py` — where the campaign's passers become an ensemble.
- `src/dynamat/ontology/query/calibration_experiment_loader.py` — the loader the data worker wraps.
