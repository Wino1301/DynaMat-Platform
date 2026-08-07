# Strength-Model Calibration Wizard

11-page QWizard for constitutive-model calibration — Johnson-Cook or Zerilli-Armstrong via the model registry — using the PINN or simplified-fit methods. The core four pages (DQV → dataset exploration → training → evaluation) drive the workflow; pages 5-11 mirror `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` §5 – §8.1 (model assessor → residual overlay → model browser → in-distribution surfaces → out-of-distribution surfaces → forward predictions → forward validation). Sister wizard to `analysis/shpb/`; both share the `analysis/shared/` primitives (state, page base, components, gates, SHACL contract).

## Role in the Platform

`gui/widgets/analysis/strength_model_calibration` is the desktop face of every model in `dynamat.models.calibration.{pinn, fit, io}`. The wizard runs from the activity toolbar's "Calibration" action — pick a material, configure DQV gates, load tests, pick a method + hyperparameters, run training, review parameters + metrics, and export.

Three subpackages plus the wizard container, constants, and module facade:

| Subpackage | Purpose | Detailed README |
|---|---|---|
| **`pages/`** | Eleven wizard pages — four-page core (DQV → exploration → training → evaluation) + six evaluation pages (model assessor / residual overlay / model browser / OOD surfaces / forward predictions / forward validation) + the Export write-time gate. (Former Page 8 "Surfaces" consolidated into Page 6 on 2026-05-18 since both surfaced the same observed/NN/JC arrays.) | [`pages/README.md`](pages/README.md) |
| **`state/`** | Shared `CalibrationState` dataclass + the unified export helper that mirrors notebook-precedent write calls | [`state/README.md`](state/README.md) |
| **`workers/`** | `QThread` subclasses (data loader, trainer, snapshot rebuild, post-hoc ensemble build) so the GUI stays responsive | [`workers/README.md`](workers/README.md) |

Plus:
- **`calibration_wizard.py`** — the `QWizard` container.
- **`constants.py`** — ontology URIs and page-id integers.
- **`__init__.py`** — exports `CalibrationWizard` + `CalibrationState`.

## Ontology Terms Used

**None directly read or written by the page UI code.** The wizard drives ontology coupling through three downstream layers:

- **`dyn:CalibrationConfig`** — auto-built form on Page 1 via `CustomizableFormBuilder` (3 DataWindow properties: `hasStressDropFraction`, `hasMinStressThreshold`, `hasMinStrainThreshold` — the knobs the loader actually consumes). Serialised by the writer's `_write_calibration_config` at export.
- **`dyn:PINNHyperparameterConfig`** / **`dyn:SimplifiedFitHyperparameterConfig`** — auto-built forms on Page 3 driven by the same builder. Serialised by the writer's method-aware `_write_hyperparameter_config` dispatch (the Tier-C E mechanism from `bf6c4f9`).
- **`dyn:ActivationFunction`** / **`dyn:OutputActivation`** / **`dyn:Optimizer`** — enumerated choice classes; each has named individuals (`dyn:Activation_SiLU`, `dyn:OutputActivation_Softplus`, `dyn:Optimizer_SGD`, …) carrying a `dyn:hasTorchName` literal. Back the three dropdowns on Page 3's PINN form (`hasActivation` / `hasOutputActivation` / `hasJCOptimizer`).  `_build_pinn_training_config` resolves the chosen URI → `dyn:hasTorchName` string before constructing `TrainingConfig`; the writer reverses the lookup on emit so the activity TTL carries the URI (`prov:used dyn:Activation_SiLU`) rather than an opaque string.
- **`dyn:JCCalibrationActivity`** / **`dyn:JCParameterCard`** — emitted at export time by the unified writer pipeline (`state/calibration_writer.py`).
- **DQV gates** — `MetricGateWidget` and `AssessmentGateWidget` (from `analysis/shared/gates/`) build the dicts the loader consumes.
- **`dyn:hasManufacturingMethod`** / **`dyn:SpecimenBatchID`** — SPARQL-queried on Page 1 to populate the manufacturing-method and specimen-batch checklists. The two filters intersect into one `batch_uris` list.
- **`dyn:hasSpecimenBatchFilter`** — written on the run's `dyn:CalibrationConfig` so the resolved batch filter round-trips: Load / Fork restores the checklist, and the reloaded dataset rediscovers the same tests. Absent = every batch.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `CalibrationWizard(ontology_manager, qudt_manager=None, main_window=None, parent=None)` | class | Top-level `QWizard` container instantiated by `main_window._show_calibration_activity` |
| `CalibrationState` | dataclass | Shared state passed between pages; carries form data + runtime results |

## Usage

The wizard is reached through the activity toolbar today; programmatic construction looks like this:

```python
from PyQt6.QtWidgets import QApplication
from dynamat.ontology import OntologyManager
from dynamat.gui.widgets.analysis.strength_model_calibration import CalibrationWizard

app = QApplication([])
om = OntologyManager()
wizard = CalibrationWizard(om)
wizard.show()
app.exec()
```

The wizard emits `calibration_completed(Path)` when the user saves and `calibration_cancelled` when they cancel.

## Dependencies

**Upstream**:
- `PyQt6` — widget framework.
- `dynamat.ontology.OntologyManager` — passed to every page for SPARQL + form building.
- `dynamat.ontology.qudt` — supplies `QUDTManager` to other consumers; the training worker no longer needs the converter directly because `dataset.elastic_modulus` is already in MPa as stored in the ontology.
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationExperimentLoader` — the data loader the data-loader worker wraps.
- `dynamat.models.calibration.pinn` — lazy facade re-exporting `PINNTrainer`, `ModelAssessor`, `HessianUncertainty`, `SurfaceGenerator`, `EnsembleRunner`, `EnsembleConfig`, `TrainingConfig`.
- `dynamat.models.calibration.fit.core.fit.JCFitConfig` — config dataclass for the SimplifiedFit branch (worker integration pending).
- `dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter` / `json_writer.TrainingCardWriter` — invoked by the export helper.
- `dynamat.gui.widgets.base.base_wizard_page.BaseWizardPage` — page scaffolding (layout helpers, plot factory, status bar, lifecycle template).
- `dynamat.gui.widgets.builders.customizable_form_builder.CustomizableFormBuilder` — auto-builds the three ontology-driven forms (CalibrationConfig + PINNHyperparameterConfig + SimplifiedFitHyperparameterConfig).
- `dynamat.gui.widgets.analysis.shared.gates.{MetricGateWidget, AssessmentGateWidget}` — DQV gate widgets used on Page 1.
- `dynamat.gui.widgets.plotting.ColormapLegend` — rate-coded colormap strip stacked under each of Page 2's three preview tabs (no portable colorbar API across the matplotlib/plotly backends, so the encoding lives in a Qt-native sibling widget).

**Downstream consumers**:
- `dynamat.gui.main_window._show_calibration_activity` — instantiates the wizard when the user clicks the toolbar's Calibration action.

## Notes

- **Entry point is the top activity toolbar.** `main_window.py` registers a `QAction` in the single top toolbar that dispatches to `_show_calibration_activity → CalibrationWizard(...)`.
- **Export goes through the unified writer.** `state.calibration_writer.export_calibration_session` mirrors `notebooks/JC-PINN/JC_Simplified_Fit.ipynb` line-for-line; GUI users and notebook users emit identical RDF + JSON. The Save Parameter Card button was removed from Page 4 in `fbf01d5` and re-homed on the dedicated Page 12 Export gate in `f0b5a07`, which also runs SHACL validation on every freshly written graph via `pyshacl`.
- **Single-seed vs ensemble export branch.** Single-seed writes TTL + JSON fresh from the in-memory state (the trainer wrote only CSVs + checkpoint). Ensemble skips the write step entirely (the `EnsembleRunner` already wrote everything during training) and only copies the output tree. See Decision 5 in `memory/project_strength_model_calibration_plan.md`.
- **State typing via TYPE_CHECKING.** `CalibrationState` field types refer to dataclasses from `calibration.pinn` / `calibration.fit` / `calibration.io` via `TYPE_CHECKING` only; the state module stays importable without torch / scipy / rdflib at module-load time.
- **Cooperative training cancellation.** `TrainingWorker.stop_requested` is a `threading.Event` the page sets when the user clicks Stop Early; both `PINNTrainer` and `EnsembleRunner` poll it between epochs / between seeds (Decision 9 of the PINN doc pass).
- **No CSS / theming.** Pages use Qt's default styles; visual polish is out of scope for the analysis subtree and lives in the main window's stylesheet if anywhere.
- **SimplifiedFit GUI worker support is partial.** Page 3's form selector switches to the SimplifiedFit form, and `_build_simplified_fit_config` returns a valid `JCFitConfig`, but `training_worker._run_single` / `_run_ensemble` only wrap `PINNTrainer` / `EnsembleRunner`. Wiring `fit_jc_parameters` through the worker is deferred; the export helper already handles the dispatch when it lands.

## See Also

- `src/dynamat/gui/widgets/analysis/shpb/` — sibling 8-page SHPB analysis wizard.
- `src/dynamat/gui/widgets/analysis/shared/` — shared page primitives (state, gates, components).
- `src/dynamat/models/calibration/io/README.md` — the cross-method writer package consumed at export.
- `notebooks/JC-PINN/JC_PINN_Calibration.ipynb` / `JC_Simplified_Fit.ipynb` — the notebook precedent the GUI mirrors.
- `memory/project_strength_model_calibration_plan.md` — pass plan + per-commit status table.
- `src/dynamat/gui/widgets/analysis/strength_model_calibration/widgets/README.md` — shared model-browser widget used by Pages 4 / 5 / 7 / 9 / 10 / 11 on ensemble runs.
- `memory/project_calibration_wizard_evaluation_pages.md` — build log for the eight new evaluation pages (5-12) plus the page-by-page TODO list (§8.2 SHPB solver, top/bottom CCC highlight on Page 6, etc).  The ensemble-aware Model Browser landed 2026-05-21.
- `memory/feedback_calibration_wizard_patterns.md` — durable page-architecture conventions distilled from the 2026-05-15 → 2026-05-16 session (table-plot pair, sort toggle, white selection labels, network-device idiom, ensemble median-seed fallback, compute-button gating).
