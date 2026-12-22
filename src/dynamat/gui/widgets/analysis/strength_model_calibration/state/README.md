# State + Export Helper

`CalibrationState` (the shared dataclass) and `export_calibration_session` (the unified-writer export helper). Two modules; one for shared mutable state, one for write-time IO.

## Role in the Platform

- **`calibration_state.py`** — `CalibrationState` is the single shared object the wizard threads through every page. Each page writes results into state; downstream pages read from state. Form data lives as `{property_uri: value}` dicts so adding an ontology property automatically extends the form without a state edit; runtime objects (dataset, training result, assessment, uncertainty) are typed via `TYPE_CHECKING` so the state module stays importable without torch / scipy / rdflib at module-load time.
- **`calibration_writer.py`** — `export_calibration_session(state, om, destination)` is the single export entry point. Mirrors `notebooks/JC-PINN/JC_Simplified_Fit.ipynb`'s `write_outputs(...)` call line-for-line so the GUI emits byte-equivalent RDF + JSON to the notebook path. Branches on `state.is_ensemble()`:
  - **Single-seed**: writes TTL + JSON fresh into `state.output_dir`, then copies the tree to destination.
  - **Ensemble**: `EnsembleRunner.run()` already wrote TTL + JSON during training; helper only copies the tree (Decision 5 of the calibration plan).

- **`ensemble_merge.py`** — builds an ensemble from N already-exported single-seed runs instead of training seeds inline. Reconstructs each member (reusing the Load path's `_reconstruct_seed_results`), drives `EnsembleRunner._aggregate` + `_write_ensemble_outputs` unchanged, and writes into a fresh `ensemble/<run>/` slot. Because the members are already final runs in their final folders, the ensemble card's `prov:hadMember` links point at their real card URIs and **nothing needs moving or renaming** — the inline path's `seed_NN/` staging, placeholder URIs, and export-time scatter exist only to undo a layout merging never creates. One artefact goes beyond the inline path: `surfaces/` at the ensemble root (`EnsembleSurfaceGenerator` — pointwise-median NN across the aggregated members vs the consensus-vector analytic surface), written **before** the TTL so the activity lists it; generation failure is logged and swallowed (the page can recompute on demand).
- **`campaign.py`** — the seed campaign's unattended per-member export: `export_campaign_member(member_state, om, created_by, discard_failing_gate)` runs optional gate check → slot-claim → `prepare_calibration_artefacts` → `verify_staged_artefacts` → per-file SHACL → `finalize_calibration_export`, raising `CampaignExportBlocked` (with reasons) *before* finalize on any pre-flight issue or violation, so a non-conforming member never reaches the calibration tree.  `discard_failing_gate` (`dyn:hasDiscardFailingMembers`, default off) additionally refuses a member whose surface gate failed — checked before the slot is claimed so a discard burns no run number, and never triggered by an *absent* gate value, since unknown is not failed.  `build_report_row` quotes the Surface Physicality gate criteria off the assessment summary (absent keys read `None` — "gate unknown", never fabricated).  `mark as active` is never set by a campaign.
- **`run_renumber.py`** — moves an already-exported single-seed run to a different `NNN` slot. A seed campaign allocates sequentially and most members fail their gate, so once the failures are deleted the survivors sit in a sparse range that `_next_run_sequence` (which returns `max + 1`) will never reclaim. The move is a **rename**, not a second export: the file prefixes and the `dyn:<run>_Calib*` URIs come from the folder name while the trainer tree on disk still carries the old token, so pointing a destination elsewhere would leave two identities in one folder. `check_renumberable` answers every filesystem + graph question first; `renumber_run` then drives `sync.reconcile.rename_calibration_run` and sweeps referrers across the calibration, specimen **and batch** roots (an FEA `SimRun` bundle records `prov:used <card_uri>`).
- **`_export_validation.py`** — the per-file-with-cross-reference-closure SHACL pass (`validate_export_tree` + `build_type_index` / `augment_with_cross_refs`), extracted from the Export page 2026-08-10 so the interactive export and the campaign's unattended one run the identical gate.

## Ontology Terms Used

`CalibrationState` itself holds prefixed URIs as plain strings — no direct triples written. The export helper assembles input dicts that the `calibration.io` writers consume; URIs that flow through include:

- `dyn:JCCalibrationActivity`, `dyn:JCParameterCard` — emitted by the writer when the helper calls `write_activity` / `write_parameter_card`.
- `dyn:hasMethod` literal `"PINN"` or `"SimplifiedFit"` — selected from `state.method_uri`.
- `dyn:hasHyperparameterConfig` BNode of type `dyn:PINNHyperparameterConfig` or `dyn:SimplifiedFitHyperparameterConfig` — dispatched by the writer's `_SCHEMA_SPECS` registry.
- `dyn:CalibrationConfig` BNode — built from `state.build_calibration_config_dict()`: the form fields plus the dataset selection (gates, batches, excluded tests).
- `dyn:hasApplicableStrainRange` / `dyn:hasApplicableStrainRateRange` / `dyn:hasApplicableTstarRange` corridors — built by the shared `calibration.io.applicability_conditions`.
- `dqv:QualityMeasurement` BNodes for the 6 standard fit-quality metrics — built by `_derive_dqv_metrics` from `state.assessment.summary`.
- `qudt:standardUncertainty` literals on each JC parameter QV BNode — from `state.uncertainty["standard_errors"]`.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `CalibrationState` | dataclass | Wizard-wide shared state |
| `SELECTED_MODEL_ENSEMBLE` | constant | Sentinel string (`"ensemble"`) for `state.selected_model_id` meaning "the ensemble aggregate row" |
| `export_calibration_session(state, om, destination) -> Path` | function | Single export entry; dispatches by mode |
| `set_run_active(run_dir, *, active=True) -> int` | function | Move `dyn:isActive` on an already-exported run; returns how many other cards the singleton sweep demoted |
| `check_mergeable(run_dirs, *, allow_mismatch=False) -> MergeVerdict` | function | Mergeability pre-flight over cheap per-run identity reads |
| `merge_runs_into_ensemble(run_dirs, om, ...) -> (Path, CalibrationState)` | function | Aggregate N exported runs into a new ensemble folder |
| `MergeVerdict` / `MergeBlocked` | dataclass / exception | Verdict carries blockers + warnings + the parsed identities; the exception carries the verdict |
| `check_renumberable(run_dir, sequence, om) -> RenumberVerdict` | function | Read-only pre-flight for moving a run to another slot |
| `renumber_run(run_dir, sequence, om, *, verdict=None) -> RenumberResult` | function | Rename the run, free the slot, retarget every referrer |
| `RenumberVerdict` / `RenumberResult` / `RenumberBlocked` | dataclass / dataclass / exception | Blockers + confirm-level warnings + the occupant; what the move actually did; the refusal |
| `export_campaign_member(member_state, om, created_by, discard_failing_gate) -> Path` | function | Unattended validate-first export of one campaign member; optionally discards gate failures |
| `build_report_row(seed, run_name, status, summary, detail) -> dict` | function | One campaign-report row: verdict + gate criteria |
| `CampaignExportBlocked` | exception | Pre-flight / SHACL refusal, carrying its reasons |
| `validate_export_tree(destination, om) -> dict[Path, ValidationResult]` | function | Per-file SHACL with cross-reference closure (shared by page + campaign) |

`CalibrationState` accessors worth pinning:

| Method | Purpose |
|---|---|
| `is_ensemble()` | `True` when the training result carries `consensus_params` (i.e. came from `EnsembleResult`). |
| `is_ensemble_row_selected()` | `True` when the model browser's aggregate row is the active model.  The single source of that rule: Pages 4 / 5 / 6 / 11 use it to switch between bare-value and median±IQR cell rendering, Pages 7 / 9 to pick the artefact source.  Code reading `state.selected_model_id` must call this rather than compare `SELECTED_MODEL_ENSEMBLE` itself; the sentinel is only compared directly when inspecting a `model_selected` signal payload before state is read. |
| `active_seed_index()` | Resolves `selected_model_id` to a concrete int.  Returns `None` for single-seed; the selected seed index for per-seed; the median-seed fallback for the ensemble row.  Pages 4 / 9 / 10 / 11 use this for views that can't render an aggregate (single-network forward solves, surface CSV reads). |
| `get_ensemble_assessment()` | Lazy-computed (and cached on `state.ensemble_assessment`) cross-seed assessment via `EnsembleAssessor`.  Cleared by `reset_from_training`.  Shared across pages so the median + IQR computation runs at most once per training session. |
| `get_params()` / `get_standard_errors()` | Method-aware accessors (PINN / SimplifiedFit / ensemble). |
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

- **A reopened run holds the network its card describes.**  `from_run_folder` loads the network, JC layer, `jc_params` and `sigmoid_values` from the checkpoint the card was exported from (`network_checkpoint`: the training card's `export_snapshot`, `final` for a run older than the snapshot choice), as a snapshot Rebuild leaves the state (`apply_single_seed_bundle`); the epoch counters and best losses stay `checkpoint_final.pt`'s.  A run naming a snapshot whose checkpoint is missing does not load (an ensemble member is skipped).  Until 2026-12-22 the loader read `checkpoint_final.pt` only: on the 53 stored PINN runs exported from `best_clean`, a re-save without a Rebuild wrote the last epoch's parameters under the `best_clean` label, and "Build Ensemble from selection" (which reloads its members here) took the consensus over their last epochs.  In 6 of the 8 SS316 ensembles (JC 001/002/004, ZA 001/002/004) most members entered the consensus with their last epoch's parameters rather than their cards'.
- **The estimator stamp must survive the reload round trip.**  `calibration_writer._uncertainty_source` resolves `dyn:hasUncertaintySource` from exactly two keys — the Fit path's explicit `uncertainty_source`, else the PINN's `uncertainty_basis` — so `_run_folder_loader._reconstruct_uncertainty` must restore both.  It previously restored neither, which meant reopening a run and re-exporting it silently dropped the triple: the SE values stayed cluster-robust while the card's *label* reverted to the i.i.d. reading of an absent stamp, a 50–80× misstatement with nothing to warn on.  The training card JSON also carries `standard_errors_curvature`, `n_clusters` and `robust_correlation_matrix`, none of which are recoverable from the TTL card: the first reproduces pre-2026-08-25 figures, the second gives the `t(G−1)` critical value a sandwich interval needs, the third is the only record that clustering changed the *shape* of the uncertainty rather than just its scale.

- **Form data is dict-shaped.** `pinn_form_data`, `simplified_form_data`, and `calibration_config_form_data` are `{property_uri: value}` dicts so adding an ontology property automatically extends the corresponding form on next render. Don't add typed accessors for individual hyperparameter fields — read through `state.get_active_form_data()` or directly out of the dict at consumption time.
- **`state.training_config` carries different dataclass types by method.** `TrainingConfig` for PINN runs, `JCFitConfig` for SimplifiedFit runs. The export helper inspects `state.method_uri` (or falls back to type checks) to build the JSON optimizer block. Always use `getattr(cfg, field, default)` rather than typed attribute access to handle the dual-type contract.
- **`state.is_ensemble()` checks for `consensus_params`.** This is the distinguishing field on `EnsembleResult` vs `TrainingResult`/`FitResult`. Any future result class that needs to participate in the ensemble branch should expose `consensus_params` to opt in.
- **Single-seed export writes the activity TTL freshly because the trainer doesn't.** `PINNTrainer.train()` writes CSVs + checkpoint but stops short of the RDF + JSON artefacts. The runner DOES write everything for ensemble mode — so the helper has to dispatch.
- **The mergeability contract splits structural from comparability.** Fewer than three members, mixed materials, mixed constitutive models, and duplicate seeds are *never* overridable — the aggregation is undefined across them (different parameter names, different material) or the spread it reports is a fiction (the same network counted twice). Mixed methods, bounds cards, dataset selections, DQV gates, or snapshot stages are real risks to the meaning of the consensus but a knowing user may have a reason, so `allow_mismatch=True` downgrades them to warnings — recorded on the verdict, never silenced. The Model Browser reads the split by re-checking with the override: if that clears every blocker the mismatch is offered as a question, otherwise it is refused outright.
- **A merged ensemble is not promoted.** `merge_runs_into_ensemble` never sets `dyn:isActive`; promotion stays a separate deliberate act through `set_run_active`, so a fresh ensemble cannot silently become what the FEA deck builder pulls.
- **A reopened run holds the tests it recorded (2026-12-19).** The gates also find the tests saved since the run, and the metrics the wizard recomputes would then describe another dataset than the card. `_keep_run_tests` leaves out every test that is not on the run's own list (`run_inputs.run_tests`) and adds it to `state.excluded_test_uris`, so loading the data again on Page 2 does not bring it back. Ensembles merged before that date recorded no selection at all; `_load_ensemble` reads their first member's. The merge and the in-place rebuild now record it.
- **A reopened run is compared with today's files (2026-12-15).** `load_run_folder` reloads the dataset from disk, so the curves it shows may not be the ones the run was fitted to. `state.input_check` (`RunInputCheck`) says how many of the recorded input files changed, and (2026-12-22) which of the cards it recorded the values of hold other values now or cannot be found: its bounds cards (a derivation folder of the material in the run's calibration root, else the ontology graph) and the card it was forked or continued from (in its run folder beside this one, `_card_values_now`); the page the run opens on and the dataset page show its one-line summary. Nothing is blocked, and a run without checksums says that a change cannot be detected. `check_mergeable` warns, at no tier, when members read different versions of a file.
- **The surface gate screens merge members.** A member whose card records `dyn:SurfaceGateMetric` = 0.0 blocks at the comparability tier (a median over a degenerate surface corrupts both the consensus and the IQR; `allow_mismatch` downgrades to a recorded warning), while a member with *no* gate record — exported before the gate landed — warns without blocking, with a pointer to rebuild its assessment.
- **Campaign clones, never the live state.** `export_campaign_member` mutates the state it is given exactly like an interactive export would (`exported_file_path` stamped by finalize) — the campaign worker therefore hands it `dataclasses.replace` clones with parent pointers cleared and the derived snapshot recorded, and folds only the last exported member back into the wizard.
- **The `dyn:isActive` singleton is enforced in code, not SHACL.** One card per material carries `dyn:isActive true`; both writers of that flag — `finalize_calibration_export` (the Export page checkbox) and `set_run_active` (the Model Browser's Set / Clear Active) — go through `_demote_cards_under`, which walks `<material>/{single_seed,ensemble}/**/*.ttl` and demotes everything outside the promoted run. SHACL would need an `sh:sparql` constraint scoped across all cards of one material to say the same thing. A promote that reports more than one demotion means the tree had drifted past the singleton (hand edit, cross-machine merge) and the action just repaired it. Clearing leaves the material with *no* active card — legitimate, and it blocks that material in the FEA Batch Runner until something is promoted.
- **`_copy_tree` uses `shutil.copytree(src, dest, dirs_exist_ok=True)`.** Source contents land flat under destination (source basename is not preserved as a subfolder).
- **In-place finalize is a same-path no-op.** When `destination` resolves to `state.output_dir` itself — the Export page's *Re-export (update run in place)* on a loaded run after a snapshot rebuild — `finalize_calibration_export` skips both `_copy_tree` (which would raise `SameFileError`) and `_prefix_top_level_files` (the files already carry the run prefix); `prepare_calibration_artefacts` has already rewritten the cards in place with the folder's own name/URIs.
- **Renumber asks `prov:hadMember` twice, and answers the two halves differently.** Moving a run that *is* an ensemble member is allowed — `rewrite_referrers` retargets the link in the same pass, so nothing dangles, and the user is told which ensembles were touched. Replacing a run that is an ensemble member is **refused**: its card URI is derived from its folder name, so overwriting the slot leaves the ensemble's `prov:hadMember` resolving to a different run's card under the same URI — silent member substitution that no later check can detect. Deleting such a run is already blocked on the Model Browser; replacing it is strictly worse than deleting it, since a delete at least leaves a *detectable* dangling reference. One `ensembles_referencing_any` lookup over both card URIs answers both questions.
- **The occupant of a target slot is moved aside, not deleted, until the rename succeeds.** Freeing an occupied slot destroys a run the user never selected for deletion, so `renumber_run` renames it to a `__replaced` sibling first and only calls `safe_delete_path` once the move has landed; a failed rename puts it back. The move itself needs no such rollback — the rename engine is idempotent (a term already rewritten replaces to itself, a file already renamed no longer matches), so a pass interrupted by a locked checkpoint completes on a retry.
- **A loaded run written again in place keeps its provenance.** An in-place re-export of a single-seed run and `rewrite_ensemble_artefacts` re-derive the card from a checkpoint; nothing is trained. The writers describe a new run (now, the current user, the running code, the files as they are today), so `_run_facts_kept` puts back what the stored records said of the run: start time, creation stamps, operator, commit, tests and input checksums, bounds card, parent run and card, and any `rdfs:comment` on the record (`_RUN_FACTS`, absent ones included). The modification stamps name who rebuilt it and when, and `dyn:isActive` is kept too. Until 2026-12-18 a rebuild replaced all of these. A new link that states something of the run itself goes into `_RUN_FACTS`. The per-seed activities of an ensemble are edited in place (`set_seed_export_snapshot`), which keeps every triple.
- **A new run records the cards it rests on as it read them (2026-12-22).** `_build_activity_data` passes the dataset's bounds card checksum (`bounds_digests`, from `ParameterBounds.value_digest`), and `_build_card_data` the parent's (`parent_card_digest`, set by the launcher's Fork and Continue from `CalibrationRunSummary.card_digest`). An ensemble merge passes the checksum its members agree on for each card (`ensemble_merge._bounds_digests`; `RunIdentity.bounds_digests`), none where they differ. `_RUN_FACTS` keeps the card's `prov:qualifiedDerivation` with its `prov:wasDerivedFrom`, so an in-place rewrite says what the parent held when the run started, not what it holds now.
- **Renumber rewrites TTL and JSON content, filenames everywhere, and CSV content nowhere.** Inherited from `_rename_bundle`. `ensemble_summary/*.csv` keys on seed labels (`seed_01`) rather than run names, so nothing on disk today embeds the token in CSV *text* — a future writer that emits run names into a CSV would need the engine widened, not `run_renumber`. `renumber_run` sweeps the renamed folder afterwards and reports anything still carrying the old token, so a missed rewrite surfaces rather than passing as success.
- **`export_snapshot` in the training-card JSON mirrors `dyn:hasExportSnapshot`.** `_build_json_data` reads it from `calibration_config_form_data`; `None` means the derived artefacts are the as-trained final-epoch numbers. The pre-flight (`_artefact_preflight._compare_snapshot_params`) blocks an export whose JSON head disagrees with the pinned stage's checkpoint payload.

## See Also

- `src/dynamat/models/calibration/io/README.md` — the writers `calibration_writer.py` delegates to.
- `src/dynamat/models/calibration/fit/io/writer.py` — notebook-side export with the exact same dict-assembly shape this helper mirrors.
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — ensemble-side internal writes (the helper's "skip" branch leans on these).
