# Wizard Pages

Eleven pages for the strength-model calibration workflow. Each subclasses `BaseWizardPage` (from `gui/widgets/base/base_wizard_page.py`); page-specific UI goes in `_setup_ui()`, navigation is gated by `validatePage()`. The former Page 8 (`SurfacesPage`, in-distribution trajectory predictions) was consolidated into Page 6 (Residual Overlay) on 2026-05-18 — both surfaced the same observed/NN/JC arrays. Page ID 7 is intentionally vacant to keep downstream IDs stable.

## Role in the Platform

Each page corresponds to one stage of the user-facing workflow. The four-page core (DQV Setup → Dataset Exploration → Training Configuration → Evaluation, closed 2026-05-13 commit `5b3c893`) was extended across 2026-05-15 → 2026-05-17 with eight evaluation pages mirroring `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` §5 – §8.1 plus the dedicated Export page (commit `f0b5a07`). New pages append rather than reshuffle; existing integer page IDs in `constants.py` stay stable so any external consumer that hardcoded them keeps working.

| Page | File | Stage |
|---|---|---|
| 1 — DQV Setup | `dqv_setup_page.py` | Material + manufacturing-method + specimen-batch filters, DQV metric gates, assessment label gates, JC bounds preview, CalibrationConfig form. **No data loading yet.** |
| 2 — Dataset Exploration | `dataset_exploration_page.py` | Horizontal split: Load Data button + manifest table on the left (scrollable both axes), three preview tabs on the right — Stress-Strain by Strain Rate, Adiabatic Heating Coverage, Loading Windows (excluded segments greyed). Each tab carries a `ColormapLegend` so the rate-encoding is shown as a labelled gradient strip rather than crammed into the plot title. Selecting a manifest row highlights that test across all three tabs — the selected curve is drawn last at full opacity, every other test dims to alpha 0.2 while keeping its strain-rate colour, and a selection-info strip below the table names the test (excluded rows say so instead of leaving a dead highlight). The manifest's **Include** column is a checkbox: unchecking a row drops that test from the training set, re-deriving `state.dataset` from the pristine load so the normalisation ranges follow the survivors and the plots update immediately. Gate-excluded rows are locked (their arrays were never loaded, and overturning a gate belongs on Page 1). Back navigation preserves Page 1's gate config, and the exclusion set survives Load / Fork / Continue via `dyn:hasExcludedTest`. |
| 3 — Training Configuration | `training_config_page.py` | Method selector (PINN / SimplifiedFit), hyperparameter form auto-built from the ontology, ensemble toggle, live progress via CSV poll. |
| 4 — Evaluation | `evaluation_page.py` | Two columns. Left: model browser (ensemble only), parameter card (values + SE + identifiability), Assessment Summary header, Loss Trajectory table + checkpoint-latch line. The trajectory table is the training log itself — one row per logged epoch at the run's `log_interval` cadence (stride widens if that would overrun 1000 rows; the group title names the cadence on screen), columns Stage / Epoch / Phase / the five raw loss terms the figure plots / the active model's parameters. It reads the whole run because a reloaded run has no training-progress page to go back to. Right: seven diagnostic tabs — Loss Curves, Parameter Trajectories, RMSE Tracking, Parameter Position, Aggregate σ-ε (notebook cell 11), Parameter Uncertainty (cell 14 left), Parameter Correlation. Save Parameter Card button moved to the dedicated Export page. |
| 5 — Model Assessor | `model_assessor_page.py` | Per-test metrics table (RMSE / NRMSE / CCC / mean bias / rho_e / adequacy) + three fit-quality tabs: RMSE vs Rate, CCC vs Rate, Adequacy Distribution (real `ax.hist`). Mirrors notebook cell 8. |
| 6 — Residual Overlay | `residual_overlay_page.py` | Per-test metrics table on the left drives a single observed/NN/JC overlay plot on the right; row click switches tests. Top / bottom CCC rows tinted green / red on populate (same heuristic as Page 7). Mirrors notebook cell 9. |
| 7 — Model Evolution | `model_browser_page.py` | Per-model **checkpoint-progression** view for the active model.  Left pane hosts the shared `ModelBrowserWidget` (ensemble only) + test selector + Compute Predictions button + JC-params-by-checkpoint strip; right pane holds four checkpoint progression tabs (Phase 1 End → Phase 2 Mid → Phase 3 Start → Final).  Single-seed runs hide the browser entirely — there's only one model.  Mirrors notebook cell 10.  Class name retained as `ModelBrowserPage` for wizard-registration stability; the user-facing title is "Model Evolution". |
| 8 — Branch Decomposition | `branch_decomposition_page.py` | Per-factor view of `sigma = out_act(f_eps · f_edot · f_temp + delta)`. Left (scrolled, tables stretched to the pane width): checkpoint picker + Decompose button, swept-envelope echo, branch `max/min` ratio table (ratio + monotonicity, unjudged), coupling-contribution table (δ across six rates at four low strains, last column `max − min`; the word "swing" was dropped as opaque) with a worst-row / pure-separable note under it, and a hidden-unit capacity table (units, dead, saturated per sub-network from `saturation_profile`, per-layer split on each Dead cell's tooltip) with a summary line naming any sub-network past a third dead. Right: five tabs — one profile plot per branch (log-x on the rate tab) plus δ vs ε̇ (curve per strain, log-x) and δ vs ε (curve per rate), both evaluated at the reference trajectory's T\*. Chains explicitly to Page 15. |
| 9 — OOD Surfaces | `ood_surfaces_page.py` | Four constitutive-surface tabs over the synthetic ε / ε̇ grids: σ vs ε (plasma rate-coded), σ vs ε̇ (viridis strain-coded, log-x), NN − JC residual heatmap (`pcolormesh` with diverging RdBu), and dσ/dε strain hardening rate. Mirrors notebook cells 20 / 22 / 24 / 26 (§7.2 – §7.5). |
| 10 — Forward Predictions | `forward_predictions_page.py` | Synthetic-rate forward trajectories across the dataset rate envelope + MAT_224 export. Left pane: solver parameters, detected-rate echo, full-width Compute Predictions button, and under it the Diagnostics block (per-strain-band rate-monotonicity table + spread and attribution lines). Right pane: three rate-coded tabs — Stress-Strain (with faded training-data scatter underlay), Stress vs Time, Adiabatic Heating. Mirrors notebook cells 28-29 (§8 first half). |
| 11 — Forward Validation | `forward_validation_page.py` | Per-test forward-solver predictions along each test's measured strain-rate profile; row click runs `constitutive_predict` on the science-window time bounds and refreshes σ-ε + T* tabs. Mirrors notebook cell 31 (§8.1). |
| 12 — Export | `export_page.py` | Read-only summary card on the left (material, method, JC parameter table, key metrics, applicability ranges, destination path) + two-tab right pane (Artefacts list, SHACL Validation issue list). Export button gates TTL + JSON write via `export_calibration_session`, trainer-tree copy, MAT_224 emission (when Page 10's predictions are cached), and `pyshacl.validate` on every freshly written graph. Single write-time gate for the entire calibration session. |
| 15 — Trajectory Probes | `manifold_probes_page.py` | Reached from Page 8, returns to Page 9 (appended id, stable-ids convention — the module, class, and `PAGE_MANIFOLD_PROBES` constant keep the old name; nothing user-facing says "manifold"). Control bar (checkpoint picker + Run Probes) over three table columns: where the hardening comes from along the median-rate test (cumulative ln gain per branch), NN vs model inside the tested range at low strain, NN vs model at three corners outside it. Numbers only — no pass/fail lines. |

## Ontology Terms Used

Pages 1 and 3 are the ontology-heavy ones; Pages 4 – 12 are display-only or writer-mediated — Pages 4 – 11 surface in-memory dataclasses (`TrainingResult`, `EnsembleResult`, `AssessmentResult`) and on-disk artefacts (CSV / checkpoint files); Page 12 writes TTL but delegates every triple to `CalibrationTTLWriter` rather than touching URIs in page code.

- **Page 1 (DQV Setup)** —
  - `dyn:Material` — material combo populated via `om.domain_queries.get_instances_of_class`.
  - `dyn:SpecimenBatchID` + `dyn:hasManufacturingMethod` — SPARQL-queried to populate the method checklist and the batch checklist below it. Checking methods narrows the batch list; the resolved filter is the intersection of the two (`_resolve_batch_filter`). An empty intersection blocks Next rather than reaching the loader, where a falsy filter would silently widen back to every batch.
  - `dyn:hasSpecimenBatchFilter` — the resolved filter, written on the run's `dyn:CalibrationConfig` and read back by `_run_folder_loader._parse_batch_filter`.
  - `dyn:JCBoundsIndividual` (Level 1 / Level 2) — read via `CalibrationExperimentLoader._resolve_jc_bounds` for the bounds preview.
  - `dyn:CalibrationConfig` — auto-built form via `CustomizableFormBuilder`.
- **Page 2 (Dataset Exploration)** —
  - `dyn:hasExcludedTest` — the manual exclusion set built from the manifest table's Include checkboxes, written on the run's `dyn:CalibrationConfig` and read back by `_run_folder_loader._parse_excluded_tests`. Applied *after* the load through `CalibrationDataset.with_exclusions` (it narrows the discovered set, not the discovery query), which is why `_reload_dataset` replays it separately from the batch filter. Gate-excluded tests are never listed — those rows are locked in the UI.
  - `dyn:Metric_FBC_Plateau` — the DQV metric surfaced in the manifest's FBC column.
  - Otherwise consumes the gates Page 1 saved to state and passes them to the loader worker.
- **Page 3 (Training Configuration)** —
  - `dyn:PINNHyperparameterConfig` / `dyn:SimplifiedFitHyperparameterConfig` — auto-built forms.
  - `dyn:PINN` / `dyn:SimplifiedFit` method individuals — method combo data.
  - `dyn:ActivationFunction` / `dyn:OutputActivation` / `dyn:Optimizer` — enumerated choice classes whose individuals back the activation / output-activation / JC-optimizer dropdowns on the PINN form. Each individual carries `dyn:hasTorchName` so the form returns a URI and `_build_pinn_training_config` translates it to the trainer's string identifier.
- **Pages 4 – 11** — none directly; all inputs come from in-memory state or assessor / surface-generator CSVs.
- **Page 12 (Export)** — none referenced in the page code itself; SHACL validation runs against the canonical platform shapes graph loaded via `SHACLValidator`, and every triple flows through `CalibrationTTLWriter` invoked by `export_calibration_session`.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `DQVSetupPage(state, om, qudt_manager, parent)` | class | Page 1 |
| `DatasetExplorationPage(state, om, qudt_manager, parent)` | class | Page 2 |
| `TrainingConfigPage(state, om, qudt_manager, parent)` | class | Page 3 |
| `EvaluationPage(state, om, qudt_manager, parent)` | class | Page 4 |
| `ModelAssessorPage(state, om, qudt_manager, parent)` | class | Page 5 |
| `ResidualOverlayPage(state, om, qudt_manager, parent)` | class | Page 6 |
| `ModelBrowserPage(state, om, qudt_manager, parent)` | class | Page 7 (Model Evolution) |
| `TABLE_METRICS`, `format_metric_cell` | constants / fn | Shared per-test table schema in `_metric_table.py` — consumed by Pages 5 / 6 / 11. |
| `OODSurfacesPage(state, om, qudt_manager, parent)` | class | Page 9 |
| `ForwardPredictionsPage(state, om, qudt_manager, parent)` | class | Page 10 |
| `ForwardValidationPage(state, om, qudt_manager, parent)` | class | Page 11 |
| `ExportPage(state, om, qudt_manager, parent)` | class | Page 12 |

Pages are instantiated by `calibration_wizard.CalibrationWizard._create_pages` and never by user code directly.

## Dependencies

**Upstream**:
- `gui.widgets.base.base_wizard_page.BaseWizardPage` — common scaffolding.
- `gui.widgets.plotting.TraceSpec` — direct construction when a trace needs `marker` (Pages 5 / 8 / 9 / 10 / 11) or non-default style fields not exposed by `SignalSpec`.
- `gui.widgets.plotting.plot_residual_overlay_arrays` — shared σ_obs / σ_NN / σ_JC overlay primitive used by Pages 6 (CSV variant) and 7 (array variant from loaded checkpoints).
- `gui.widgets.plotting.residual_csv_path_for` — slug-matching helper aligned with `ModelAssessor._write_residual_csv` (Page 6).
- `gui.widgets.plotting.ColormapLegend` — rate / strain encoding strips used by Pages 2 / 9 / 10.
- `gui.widgets.analysis.shared.components.{SignalSpec, multi_signal_specs}` — convenience wrappers for the simple line plots on Pages 2 / 4.
- `gui.widgets.analysis.shared.gates.{MetricGateWidget, AssessmentGateWidget}` — DQV gate widgets (Page 1).
- `gui.builders.customizable_form_builder.CustomizableFormBuilder` — auto-builds CalibrationConfig + PINN/SimplifiedFit hyperparameter forms.
- `state.calibration_state.CalibrationState` — passed to every page constructor.
- `state.calibration_writer.export_calibration_session` — called by Page 12 Export on user click (Save button was removed from Page 4 in `fbf01d5` and re-homed here in `f0b5a07`).
- `core.SHACLValidator` / `core.ValidationSeverity` — Page 12 only; loads the platform shapes graph and tags issues by severity.
- `rdflib.Graph` — Page 12 only; re-parses each written TTL file for SHACL validation.
- `workers.data_loader_worker.DataLoaderWorker` — Page 2 only.
- `workers.training_worker.TrainingWorker` — Page 3 only.
- `dynamat.models.calibration.pinn.forward.checkpoint.{load_constitutive_model, material_from_dataset}` — Pages 7 / 10 / 11 only.
- `dynamat.models.calibration.pinn.forward.solver.constitutive_predict` — Pages 10 / 11 only.
- `dynamat.models.calibration.pinn._elastic.elastic_cap_array` — Page 7 only.

**Downstream consumers**:
- `calibration_wizard.CalibrationWizard` — owns all 11 page instances.

## Notes

- **Page lifecycle.** `BaseWizardPage.initializePage` runs `_clear_display → _restore_params → _on_page_ready`. `validatePage` returns `False` to block Next; `cleanupPage` fires on Back navigation. Pages persist as widget instances for the wizard's lifetime — gate / form widget state is automatically preserved across Back/Next navigation.
- **State hand-off between pages.** Page 1's `_save_state` populates `state.quality_measurement_criteria`, `state.quality_assessment_criteria`, `state.batch_uris`, `state.selected_method_uris`, and `state.calibration_config_form_data`. Page 2 reads these on `_on_load_data` and writes back `state.dataset` plus `state.excluded_test_uris`. Pages 3 – 11 read training results from state (`training_result`, `assessment`, `output_dir`). No direct page-to-page references.
- **Manual exclusion is a dataset transform, not a display filter.** Page 2's Include checkboxes re-derive `state.dataset` through `CalibrationDataset.with_exclusions`, so every downstream consumer — trainer, fit, assessors, ensemble predictor — sees only the kept tests and none of them needs to know exclusion exists. The transform is what recomputes `strain_range` / `strain_rate_range` / `T_star_range`, which scale the network's inputs: hiding rows in the table alone would leave the network normalising against data it is never shown.
- **Long-running operations live in workers, not pages.** Page 2 hands off to `DataLoaderWorker`; Page 3 hands off to `TrainingWorker`. Pages 7 and 10 run the trained network synchronously on user click; the cost is gated behind an explicit Compute Predictions button to avoid blocking on row clicks.
- **`validatePage` semantics.**
  - Page 1: material selected.
  - Page 2: dataset loaded with at least one included test. An empty set is reported against its cause — "the gates rejected everything" points back to Page 1, "you unchecked everything" points at the manifest table.
  - Page 3: training completed (not still running).
  - Pages 4 – 11: always allow advancing (informational pages).
  - Page 12: Finish is not gated on the write succeeding (the user can re-attempt without reopening the wizard), but it *is* gated on a confirmation when the run was trained this session and never exported — `validatePage` delegates to `CalibrationWizard.confirm_discard_unexported`. See the exit-guard note below.
- **Exit guard on an unexported run.** Finish and Cancel are both destructive: `CalibrationWizard._on_wizard_finished` answers either one with `_restart_for_new_calibration()`, which swaps in a fresh `CalibrationState` and tears down every page. The trainer writes into `tempfile.mkdtemp(prefix="jcpinn_")` (Page 3), so `state.output_dir` is the only handle on the checkpoints, logs, surfaces, and assessment a run produced — dropping it means recovering the files by hand from the temp tree. `CalibrationState.has_unexported_run()` (`session_trained and exported_file_path is None`) is the gate condition; `confirm_discard_unexported` prompts with the temp path named and Return-to-Wizard as the default button. Both exits consult it — Finish through `ExportPage.validatePage`, Cancel / Esc / window-close through `CalibrationWizard.reject`. `session_trained` is set only by `TrainingConfigPage._on_training_finished` and cleared by `reset_from_training`, so a run loaded read-only via `from_run_folder` (already on disk) never prompts, and a successful export clears the guard — the post-export Finish still lands on a blank launcher exactly as before.
- **Table-plot pair pattern.** Pages 2 / 5 / 6 / 7 / 11 share the same shape — `QTableWidget` on the left (single-row selection), `QTabWidget` (or 2-tab pair) on the right, row click drives a render handler that reads a `_per_test_cache` / `_model_cache` / `_manifest_cache`. Sorting is toggled off during every populate loop to dodge Qt's only-1-row-survives bug when `insertRow` triggers a resort mid-insert.
- **Sortable metric columns need a numeric sort key.** `QTableWidgetItem` sorts its display text, so `"9.50"` lands after `"12.30"` and `"100.00"` before `"9.50"`. Pages 5 / 6 / 11 build their metric cells with `_metric_table.metric_cell_item`, which pairs the formatted text with the float from `central_value` on a `NumericTableItem` (wizard-root `_table_items.py`, shared with `CalibrationBrowsePanel`). The key travels beside the text rather than being parsed back out of it, so decorated cells (`"—"`, `"12.30 ± 1.50"`) still sort on the underlying value — ensemble cells sort on the median, missing values sink to the bottom.
- **Row → cache lookup goes through a user-data role, never the row index.** On a sortable table the two diverge, and not only after the user clicks a header: `setSortingEnabled(True)` at the end of a populate immediately re-sorts by the indicator column, so the auto-selected row 0 on landing already points at a different test than `cache[0]`. Pages 6 / 11 stamp the cache index onto each row's column-0 item with `_metric_table.tag_row_index` and resolve it back with `metrics_at`; `CalibrationBrowsePanel` uses the same idiom under its own `_SUMMARY_ROLE`. Both pages then call `sortItems(0, AscendingOrder)` explicitly so the landing order is a stated choice rather than Qt's implicit one. Symptom when this is skipped: the plot (Page 6) or the forward solve (Page 11) acts on a different test than the highlighted row.
- **Highlight-in-population variant (Page 2).** Where Pages 5 / 6 / 11 re-render *only* the selected test, Page 2 keeps the whole population on screen and restyles it: the selected test draws last at `linewidth=2.5, alpha=1.0`, everything else at `linewidth=0.8, alpha=0.2` with its strain-rate colour intact so the `ColormapLegend` keeps its meaning. The plot widgets expose no per-trace restyle across both backends and `add_trace` takes no `zorder`, so the highlight is applied by clearing and re-adding in highlight-last order. A `_populating` flag suppresses the handler during `setRowCount(0)`, and the redraw reads `_rendered_dataset` rather than `state.dataset` so the plots can never disagree with the rows being clicked.
- **Selection-info strip colours.** Empty / nothing-selected state uses `color: #cccccc; font-style: italic; padding: 4px;` (light gray italic); once a selection lands the style switches to `color: white; padding: 4px;` (plain white). The dark status panel washes out black text — established on Page 6 and reused on Pages 2 / 8 / 11.
- **Network-device idiom.** Pages that run the trained network at plot time (Pages 4 aggregate σ-ε, 7, 10, 11) read the device via `next(network.parameters()).device` instead of pinning CPU; training may leave the network on CUDA and feeding CPU tensors raises a runtime error.
- **Ensemble model selection.** Pages 4 / 5 / 7 / 9 / 10 / 11 host the shared `ModelBrowserWidget` (in `../widgets/`) on their left panel for ensemble runs — first widget on the panel, hidden entirely on single-seed runs.  Selection writes `state.selected_model_id` (an int for per-seed, the `SELECTED_MODEL_ENSEMBLE = "ensemble"` sentinel for the aggregate row, default `None` → aggregate).  Every page reads two `CalibrationState` accessors — `state.is_ensemble_row_selected()` and `state.active_seed_index()` — for the dispatch; no page re-derives the rule by comparing the sentinel to `state.selected_model_id` (Pages 7 / 9 / 11 were converged onto the accessor after their inline copies drifted out of step with Page 4's).  A direct sentinel comparison is correct in exactly one place: a `model_selected` handler inspecting the *emitted payload* before reading state.  Ensemble-row selection on aggregate-capable views (per-test tables, Page 4 time-series plots) uses `EnsembleAssessor` cross-seed medians + IQR; views that can't render an aggregate (Hessian uncertainty bars, surfaces CSV reads, single-network forward solves) fall back to the median seed (`result.median_seed_index`).  Page 6 has no widget by design — it always overlays N seeds on the ensemble row so the user can spot which seeds track each test.
- **Per-test metric table schema.** The 6-column table on Pages 5 / 6 / 11 is defined once in `_metric_table.py`: `TABLE_METRICS` (column field + format spec) and `format_metric_cell` (median±IQR / bare-value / em-dash dispatch).  Previously copy-pasted into each consumer page with byte-for-byte mirror docstrings.
- **Compute-button gating.** Cheap operations (CSV parse + render) auto-update on row click (Pages 5 / 6 / 8 / 9 / 11). Heavy operations (multiple ODE solves, checkpoint loads) are explicitly button-gated (Pages 7 / 10). Established when an early Page 7 auto-compute version locked up the wizard.
- **Top / bottom CCC tinting on ensembles.** Page 7's model table tints `k = max(1, min(3, N // 4))` rows green / red by `CCC_median` so the user can spot best / worst performers without sorting. Skipped entirely when `N < 2`.
- **`dqv_setup_page` reaches into `CalibrationExperimentLoader._resolve_jc_bounds`** (a private method) to populate the bounds preview. Tier-C 8 from the plan — defer the promotion of `_resolve_jc_bounds` to public API until a second consumer outside the loader needs it.
- **Training-config page hardcodes 30+ default values** in `_build_pinn_training_config` and `_build_simplified_fit_config`. Tier-C 7 of the doc-pass plan — defer the schema-driven refactor until the writer's `_load_hyperparameter_schema` is promoted to public API (a separate cross-module lift).
- **Page numbering quirk.** The user has habitually said "page 3" when meaning Page 4 (Evaluation). Page 3 (Training Configuration) has no plot surface — config + live log only. Plot-related "page 3" requests route to Page 4 by convention; commit messages call out the swap.

## See Also

- `src/dynamat/gui/widgets/base/base_wizard_page.py` — shared scaffolding.
- `src/dynamat/gui/widgets/plotting/README.md` — shared rendering primitives (`plot_residual_overlay`, `ColormapLegend`, `TraceSpec`).
- `src/dynamat/gui/widgets/analysis/shpb/pages/` — sister-wizard pages (SHPB analysis; 8 pages with the same `BaseWizardPage` parent).
- `src/dynamat/gui/widgets/analysis/strength_model_calibration/state/README.md` — `CalibrationState` field reference + export helper details.
- `~/.claude/projects/D--DynaMat-Platform/memory/project_calibration_wizard_evaluation_pages.md` — Pages 4-11 build log, TODOs, and notebook-cell coverage map.
- `~/.claude/projects/D--DynaMat-Platform/memory/feedback_calibration_wizard_patterns.md` — page-architecture conventions captured from the 2026-05-15 → 2026-05-16 session.
