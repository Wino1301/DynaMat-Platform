# Wizard Pages

Four pages for the JC-PINN calibration workflow. Each subclasses `BaseWizardPage` (from `gui/widgets/base/base_wizard_page.py`); page-specific UI goes in `_setup_ui()`, navigation is gated by `validatePage()`.

## Role in the Platform

Each page corresponds to one stage of the user-facing workflow. The four-page split (closed 2026-05-13, commit `5b3c893`) replaced an earlier 3-page version where Page 1 was cramped — filter + gates + bounds + plot + load button all on one panel.

| Page | File | Stage |
|---|---|---|
| 1 — DQV Setup | `dqv_setup_page.py` | Material + manufacturing filter, DQV metric gates, assessment label gates, JC bounds preview, CalibrationConfig form. **No data loading yet.** |
| 2 — Dataset Exploration | `dataset_exploration_page.py` | Horizontal split: Load Data button + manifest table on the left (scrollable both axes), three preview tabs on the right — Stress-Strain by Strain Rate, Adiabatic Heating Coverage, Loading Windows (excluded segments greyed). Each tab carries a `ColormapLegend` so the rate-encoding is shown as a labelled gradient strip rather than crammed into the plot title. Back navigation preserves Page 1's gate config. |
| 3 — Training Configuration | `training_config_page.py` | Method selector (PINN / SimplifiedFit), hyperparameter form auto-built from the ontology, ensemble toggle, live progress via CSV poll. |
| 4 — Evaluation | `evaluation_page.py` | Parameter card (values + SE + identifiability), per-test metrics table, visualization tabs, Save button delegating to the unified writer helper. |

## Ontology Terms Used

Each page touches a different slice of the ontology:

- **Page 1 (DQV Setup)** —
  - `dyn:Material` — material combo populated via `om.domain_queries.get_instances_of_class`.
  - `dyn:SpecimenBatchID` + `dyn:hasManufacturingMethod` — SPARQL-queried to populate the method checklist.
  - `dyn:JCBoundsIndividual` (Level 1 / Level 2) — read via `CalibrationExperimentLoader._resolve_jc_bounds` for the bounds preview.
  - `dyn:CalibrationConfig` — auto-built form via `CustomizableFormBuilder`.
- **Page 2 (Dataset Exploration)** — none directly; consumes the gates Page 1 saved to state and passes them to the loader worker.
- **Page 3 (Training Configuration)** —
  - `dyn:PINNHyperparameterConfig` / `dyn:SimplifiedFitHyperparameterConfig` — auto-built forms.
  - `dyn:PINN` / `dyn:SimplifiedFit` method individuals — method combo data.
  - `dyn:ActivationFunction` / `dyn:OutputActivation` / `dyn:Optimizer` — enumerated choice classes whose individuals back the activation / output-activation / JC-optimizer dropdowns on the PINN form. Each individual carries `dyn:hasTorchName` so the form returns a URI and `_build_pinn_training_config` translates it to the trainer's string identifier.
- **Page 4 (Evaluation)** — none directly; reads metrics from state, delegates export to `state.calibration_writer`.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `DQVSetupPage(state, om, qudt_manager, parent)` | class | Page 1 |
| `DatasetExplorationPage(state, om, qudt_manager, parent)` | class | Page 2 |
| `TrainingConfigPage(state, om, qudt_manager, parent)` | class | Page 3 |
| `EvaluationPage(state, om, qudt_manager, parent)` | class | Page 4 |

Pages are instantiated by `calibration_wizard.CalibrationWizard._create_pages` and never by user code directly.

## Dependencies

**Upstream**:
- `gui.widgets.base.base_wizard_page.BaseWizardPage` — common scaffolding.
- `gui.widgets.analysis.shared.gates.{MetricGateWidget, AssessmentGateWidget}` — DQV gate widgets (Page 1).
- `gui.builders.customizable_form_builder.CustomizableFormBuilder` — auto-builds CalibrationConfig + PINN/SimplifiedFit hyperparameter forms.
- `state.calibration_state.CalibrationState` — passed to every page constructor.
- `state.calibration_writer.export_calibration_session` — called by `evaluation_page._on_save_card` (Page 4 only).
- `workers.data_loader_worker.DataLoaderWorker` — Page 2 only.
- `workers.training_worker.TrainingWorker` — Page 3 only.

**Downstream consumers**:
- `calibration_wizard.CalibrationWizard` — owns all 4 page instances.

## Notes

- **Page lifecycle.** `BaseWizardPage.initializePage` runs `_clear_display → _restore_params → _on_page_ready`. `validatePage` returns `False` to block Next; `cleanupPage` fires on Back navigation. Pages persist as widget instances for the wizard's lifetime — gate / form widget state is automatically preserved across Back/Next navigation.
- **State hand-off between pages.** Page 1's `_save_state` populates `state.quality_measurement_criteria`, `state.quality_assessment_criteria`, `state.batch_uris`, `state.selected_method_uris`, and `state.calibration_config_form_data`. Page 2 reads these on `_on_load_data`. Pages 3 and 4 read training results from state. No direct page-to-page references.
- **Long-running operations live in workers, not pages.** Page 2 hands off to `DataLoaderWorker`; Page 3 hands off to `TrainingWorker`. Pages connect to worker signals (`finished_ok`, `finished_error`, `status`) and update UI in slots.
- **`validatePage` semantics.**
  - Page 1: material selected.
  - Page 2: dataset loaded with at least one included test.
  - Page 3: training completed (not still running).
  - Page 4: always allow Finish.
- **`dqv_setup_page` reaches into `CalibrationExperimentLoader._resolve_jc_bounds`** (a private method) to populate the bounds preview. Tier-C 8 from the plan — defer the promotion of `_resolve_jc_bounds` to public API until a second consumer outside the loader needs it.
- **Training-config page hardcodes 30+ default values** in `_build_pinn_training_config` and `_build_simplified_fit_config`. Tier-C 7 of the doc-pass plan — defer the schema-driven refactor until the writer's `_load_hyperparameter_schema` is promoted to public API (a separate cross-module lift).
- **The visualization tabs on `evaluation_page` build all four (Stress-Strain / Surfaces / Residuals / Convergence)** but only Stress-Strain + Convergence are populated by `_on_page_ready`. Wiring the Surfaces + Residuals tabs to the assessor's CSV outputs is parked — it's an additive feature, not a regression from the prior code path.

## See Also

- `src/dynamat/gui/widgets/base/base_wizard_page.py` — shared scaffolding.
- `src/dynamat/gui/widgets/analysis/shpb/pages/` — sister-wizard pages (SHPB analysis; 8 pages with the same `BaseWizardPage` parent).
- `src/dynamat/gui/widgets/analysis/strength_model_calibration/state/README.md` — `CalibrationState` field reference + export helper details.
