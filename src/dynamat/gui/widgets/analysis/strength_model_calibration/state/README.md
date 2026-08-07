# State + Export Helper

`CalibrationState` (the shared dataclass) and `export_calibration_session` (the unified-writer export helper). Two modules; one for shared mutable state, one for write-time IO.

## Role in the Platform

- **`calibration_state.py`** — `CalibrationState` is the single shared object the wizard threads through every page. Each page writes results into state; downstream pages read from state. Form data lives as `{property_uri: value}` dicts so adding an ontology property automatically extends the form without a state edit; runtime objects (dataset, training result, assessment, uncertainty) are typed via `TYPE_CHECKING` so the state module stays importable without torch / scipy / rdflib at module-load time.
- **`calibration_writer.py`** — `export_calibration_session(state, om, destination)` is the single export entry point. Mirrors `notebooks/JC-PINN/JC_Simplified_Fit.ipynb`'s `write_outputs(...)` call line-for-line so the GUI emits byte-equivalent RDF + JSON to the notebook path. Branches on `state.is_ensemble()`:
  - **Single-seed**: writes TTL + JSON fresh into `state.output_dir`, then copies the tree to destination.
  - **Ensemble**: `EnsembleRunner.run()` already wrote TTL + JSON during training; helper only copies the tree (Decision 5 of the calibration plan).

## Ontology Terms Used

`CalibrationState` itself holds prefixed URIs as plain strings — no direct triples written. The export helper assembles input dicts that the `calibration.io` writers consume; URIs that flow through include:

- `dyn:JCCalibrationActivity`, `dyn:JCParameterCard` — emitted by the writer when the helper calls `write_activity` / `write_parameter_card`.
- `dyn:hasMethod` literal `"PINN"` or `"SimplifiedFit"` — selected from `state.method_uri`.
- `dyn:hasHyperparameterConfig` BNode of type `dyn:PINNHyperparameterConfig` or `dyn:SimplifiedFitHyperparameterConfig` — dispatched by the writer's `_SCHEMA_SPECS` registry.
- `dyn:CalibrationConfig` BNode — built from `state.calibration_config_form_data`.
- `dyn:hasApplicability` QV BNodes (3 conditions: dimensionless strain + per-sec strain-rate + dimensionless T*) — built by `_build_applicability` in the export helper.
- `dqv:QualityMeasurement` BNodes for the 6 standard fit-quality metrics — built by `_derive_dqv_metrics` from `state.assessment.summary`.
- `qudt:standardUncertainty` literals on each JC parameter QV BNode — from `state.uncertainty["standard_errors"]`.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `CalibrationState` | dataclass | Wizard-wide shared state |
| `SELECTED_MODEL_ENSEMBLE` | constant | Sentinel string (`"ensemble"`) for `state.selected_model_id` meaning "the ensemble aggregate row" |
| `export_calibration_session(state, om, destination) -> Path` | function | Single export entry; dispatches by mode |
| `set_run_active(run_dir, *, active=True) -> int` | function | Move `dyn:isActive` on an already-exported run; returns how many other cards the singleton sweep demoted |

`CalibrationState` accessors worth pinning:

| Method | Purpose |
|---|---|
| `is_ensemble()` | `True` when the training result carries `consensus_params` (i.e. came from `EnsembleResult`). |
| `is_ensemble_row_selected()` | `True` when the model browser's aggregate row is the active model.  The single source of that rule: Pages 4 / 5 / 6 / 11 use it to switch between bare-value and median±IQR cell rendering, Pages 7 / 9 to pick the artefact source.  Code reading `state.selected_model_id` must call this rather than compare `SELECTED_MODEL_ENSEMBLE` itself; the sentinel is only compared directly when inspecting a `model_selected` signal payload before state is read. |
| `active_seed_index()` | Resolves `selected_model_id` to a concrete int.  Returns `None` for single-seed; the selected seed index for per-seed; the median-seed fallback for the ensemble row.  Pages 4 / 9 / 10 / 11 use this for views that can't render an aggregate (single-network forward solves, surface CSV reads). |
| `get_ensemble_assessment()` | Lazy-computed (and cached on `state.ensemble_assessment`) cross-seed assessment via `EnsembleAssessor`.  Cleared by `reset_from_training`.  Shared across pages so the median + IQR computation runs at most once per training session. |
| `get_jc_params()` / `get_standard_errors()` | Method-aware accessors (PINN / SimplifiedFit / ensemble). |
| `reset_from_training()` | Clears the training-chain fields (config, result, assessment, uncertainty, output_dir, forward_predictions, exported_file_path, `selected_model_id`, `ensemble_assessment`, `session_trained`) and the `"results"` `page_graphs` entry.
| `has_unexported_run()` | `session_trained and exported_file_path is None` — the gate condition for the wizard's exit guard (`CalibrationWizard.confirm_discard_unexported`, consulted by both Finish and Cancel).  `session_trained` is set only by `TrainingConfigPage._on_training_finished`, so it separates a live run — whose artefacts sit in a `tempfile.mkdtemp` tree reachable only through `output_dir` — from one reconstructed by `from_run_folder`, which is already on disk under the calibration root and has nothing to lose on exit. |

## Usage

```python
from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    CalibrationState, export_calibration_session,
)

# CalibrationState is constructed by the wizard, not by user code.
state = CalibrationState()
# ... pages mutate state during the workflow ...

# Export entry point — typically called from the evaluation page's Save button.
output_path = export_calibration_session(state, ontology_manager, destination="/path/to/save")
```

## Dependencies

**Upstream**:
- `dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter` — emits the TTLs.
- `dynamat.models.calibration.io.json_writer.TrainingCardWriter` — emits the JSON.
- `dynamat.models.calibration.pinn.core.config.TrainingConfig` — referenced via `TYPE_CHECKING` for state field typing.
- `dynamat.models.calibration.pinn.{core.training, ensemble.runner, assessment.{model_assessor, uncertainty}}` — same, for `TrainingResult` / `EnsembleResult` / `AssessmentResult` / `UncertaintyResult`.
- `dynamat.models.calibration.fit.core.fit` — same, for `JCFitConfig` / `FitResult`.
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — same, for `state.dataset`.

**Downstream consumers**:
- All four wizard pages (state is the common bus).
- `evaluation_page._on_save_card` — only call site of `export_calibration_session`.

## Notes

- **Form data is dict-shaped.** `pinn_form_data`, `simplified_form_data`, and `calibration_config_form_data` are `{property_uri: value}` dicts so adding an ontology property automatically extends the corresponding form on next render. Don't add typed accessors for individual hyperparameter fields — read through `state.get_active_form_data()` or directly out of the dict at consumption time.
- **`state.training_config` carries different dataclass types by method.** `TrainingConfig` for PINN runs, `JCFitConfig` for SimplifiedFit runs. The export helper inspects `state.method_uri` (or falls back to type checks) to build the JSON optimizer block. Always use `getattr(cfg, field, default)` rather than typed attribute access to handle the dual-type contract.
- **`state.is_ensemble()` checks for `consensus_params`.** This is the distinguishing field on `EnsembleResult` vs `TrainingResult`/`FitResult`. Any future result class that needs to participate in the ensemble branch should expose `consensus_params` to opt in.
- **Single-seed export writes the activity TTL freshly because the trainer doesn't.** `PINNTrainer.train()` writes CSVs + checkpoint but stops short of the RDF + JSON artefacts. The runner DOES write everything for ensemble mode — so the helper has to dispatch.
- **The `dyn:isActive` singleton is enforced in code, not SHACL.** One card per material carries `dyn:isActive true`; both writers of that flag — `finalize_calibration_export` (the Export page checkbox) and `set_run_active` (the Model Browser's Set / Clear Active) — go through `_demote_cards_under`, which walks `<material>/{single_seed,ensemble}/**/*.ttl` and demotes everything outside the promoted run. SHACL would need an `sh:sparql` constraint scoped across all cards of one material to say the same thing. A promote that reports more than one demotion means the tree had drifted past the singleton (hand edit, cross-machine merge) and the action just repaired it. Clearing leaves the material with *no* active card — legitimate, and it blocks that material in the FEA Batch Runner until something is promoted.
- **`_build_applicability` is duplicated in three places** (PINN runner, Fit writer, this helper). All three implementations are byte-identical. Promoting it to `calibration.io` as a shared helper is deferred — small Tier-C item parked in the doc-pass plan.
- **`_copy_tree` uses `shutil.copytree(src, dest, dirs_exist_ok=True)`.** Source contents land flat under destination (source basename is not preserved as a subfolder).
- **In-place finalize is a same-path no-op.** When `destination` resolves to `state.output_dir` itself — the Export page's *Re-export (update run in place)* on a loaded run after a snapshot rebuild — `finalize_calibration_export` skips both `_copy_tree` (which would raise `SameFileError`) and `_prefix_top_level_files` (the files already carry the run prefix); `prepare_calibration_artefacts` has already rewritten the cards in place with the folder's own name/URIs.
- **`export_snapshot` in the training-card JSON mirrors `dyn:hasExportSnapshot`.** `_build_json_data` reads it from `calibration_config_form_data`; `None` means the derived artefacts are the as-trained final-epoch numbers. The pre-flight (`_artefact_preflight._compare_snapshot_params`) blocks an export whose JSON head disagrees with the pinned stage's checkpoint payload.

## See Also

- `src/dynamat/models/calibration/io/README.md` — the writers `calibration_writer.py` delegates to.
- `src/dynamat/models/calibration/fit/io/writer.py` — notebook-side export with the exact same dict-assembly shape this helper mirrors.
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — ensemble-side internal writes (the helper's "skip" branch leans on these).
