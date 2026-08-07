# State + Export Helper

`CalibrationState` (the shared dataclass) and `export_calibration_session` (the unified-writer export helper). Two public modules — one for shared mutable state, one for write-time IO — plus internal helpers: `_run_folder_loader.py` (Load/Fork/Continue reconstruction), `_artefact_preflight.py` (pre-SHACL export guards), `_ensemble_eligibility.py` (Build Ensemble selection rules), and `_ensemble_builder.py` (post-hoc ensemble assembly).

## Role in the Platform

- **`calibration_state.py`** — `CalibrationState` is the single shared object the wizard threads through every page. Each page writes results into state; downstream pages read from state. Form data lives as `{property_uri: value}` dicts so adding an ontology property automatically extends the form without a state edit; runtime objects (dataset, training result, assessment, uncertainty) are typed via `TYPE_CHECKING` so the state module stays importable without torch / scipy / rdflib at module-load time.
- **`calibration_writer.py`** — `export_calibration_session(state, om, destination)` is the single export entry point. Mirrors `notebooks/JC-PINN/JC_Simplified_Fit.ipynb`'s `write_outputs(...)` call line-for-line so the GUI emits byte-equivalent RDF + JSON to the notebook path. Branches on `state.is_ensemble()`:
  - **Single-seed**: writes TTL + JSON fresh into `state.output_dir`, then copies the tree to destination.
  - **Ensemble (trained)**: `EnsembleRunner.run()` already wrote TTL + JSON during training; helper only copies the tree (Decision 5 of the calibration plan), scattering each staged seed into a fresh `single_seed/` slot with placeholder-URI rewriting.
  - **Ensemble (post-hoc, `state.is_posthoc_ensemble()`)**: members are *already* finalized single-seed runs. Prepare writes only the ensemble-level artefacts (activity + card + JSON + `ensemble_summary/` CSVs) through `EnsembleRunner`'s writers in write-only mode, with `prov:hadMember` / `prov:wasInformedBy` pointing at the members' existing URIs; finalize copies the staging root excluding the `member_NN/` scratch dirs. No seed re-export, no URI rewriting.
- **`_ensemble_eligibility.py`** — `evaluate_ensemble_selection(run_dirs)` vets a Build Ensemble selection: blockers (mixed material / bounds / model / architecture / fixed-parameter pins, non-PINN, nested ensembles, < 3 members, missing checkpoints) refuse; warnings (dataset / config divergence, mixed snapshot stages, repeated seeds) require user confirmation. Architecture is blocked for schema + comparability reasons — the consensus math itself (component-wise parameter medians, pointwise surface medians) never averages network weights.
- **`_ensemble_builder.py`** — `build_posthoc_ensemble_state(member_dirs, om)` assembles an ensemble-shaped `CalibrationState` from finalized runs: union dataset (a test is excluded only when every member excluded it), per-member re-derivation at the members' shared snapshot stage against **staged checkpoint copies** (member folders are never written), consensus + consensus assessment computed at build time. Run off-thread by `workers/ensemble_build_worker.py`.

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

`CalibrationState` accessors worth pinning:

| Method | Purpose |
|---|---|
| `is_ensemble()` | `True` when the training result carries `consensus_params` (i.e. came from `EnsembleResult`). |
| `is_posthoc_ensemble()` | `True` when the state was assembled by the launcher's Build Ensemble action (`ensemble_members` set — member run/card/activity identities for the export writer's prov links; `posthoc_bundle` carries the build's snapshot bundle). Every post-hoc ensemble is an ensemble, not vice versa; the export path branches on it. |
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
- **`_build_applicability` is duplicated in three places** (PINN runner, Fit writer, this helper). All three implementations are byte-identical. Promoting it to `calibration.io` as a shared helper is deferred — small Tier-C item parked in the doc-pass plan.
- **`_copy_tree` uses `shutil.copytree(src, dest, dirs_exist_ok=True)`.** Source contents land flat under destination (source basename is not preserved as a subfolder).
- **In-place finalize is a same-path no-op.** When `destination` resolves to `state.output_dir` itself — the Export page's *Re-export (update run in place)* on a loaded run after a snapshot rebuild — `finalize_calibration_export` skips both `_copy_tree` (which would raise `SameFileError`) and `_prefix_top_level_files` (the files already carry the run prefix); `prepare_calibration_artefacts` has already rewritten the cards in place with the folder's own name/URIs.
- **`export_snapshot` in the training-card JSON mirrors `dyn:hasExportSnapshot`.** `_build_json_data` reads it from `calibration_config_form_data`; `None` means the derived artefacts are the as-trained final-epoch numbers. The pre-flight (`_artefact_preflight._compare_snapshot_params`) blocks an export whose JSON head disagrees with the pinned stage's checkpoint payload.

## See Also

- `src/dynamat/models/calibration/io/README.md` — the writers `calibration_writer.py` delegates to.
- `src/dynamat/models/calibration/fit/io/writer.py` — notebook-side export with the exact same dict-assembly shape this helper mirrors.
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — ensemble-side internal writes (the helper's "skip" branch leans on these).
