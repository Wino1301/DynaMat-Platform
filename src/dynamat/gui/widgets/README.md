# GUI Widgets

PyQt6 widget library for the DynaMat platform — chrome, ontology-driven forms, base primitives, and analysis wizards.

## Role in the Platform

This package is the entire user-facing surface of the desktop application. It composes ontology-driven forms over `OntologyManager`, hosts the SHPB and calibration wizards, and provides every base primitive (measurement input, entity selector, plotting backends) the rest of the GUI consumes. Widget code is presentational only — RDF serialisation lives in `gui/parsers/`, ontology queries in `ontology/`. The widgets refactor plan (`memory/project_widgets_refactor_plan.md`) tracks the planned reorganisation; this README reflects the **current** layout, which still has the SHPB and calibration wizards at the package root.

## Ontology Terms Used

Classes:
- `dyn:User` — populates the current-user combo in the main-window top toolbar
- `skos:Concept` — queried by `AssessmentGateWidget` for fitness / diagnostic labels
- `dqv:Metric` — queried by `MetricGateWidget` for threshold-based gates

Properties:
- `dyn:hasCreatedBy` / `dyn:hasModifiedBy` — set from the user URI surfaced by `MainWindow.get_current_user`
- `gui:hasFormGroup` / `gui:hasGroupOrder` — control grouping and ordering in `MetricGateWidget`
- `dqv:expectedDataType` — selects integer vs float threshold widget in `MetricGateWidget`

Vocabulary:
- `sh:Violation` / `sh:Warning` / `sh:Info` — drive section grouping and the "Save Anyway" gate in `ValidationResultsDialog`

## Public API

Chrome (root level):
- `ValidationResultsDialog` — modal SHACL save-time outcome dialog

Quality-gate editors (re-exported from `analysis.shared.gates`):
- `AssessmentGateWidget` — `skos:Concept` fitness/diagnostic gate editor
- `MetricGateWidget` — `dqv:Metric` operator+threshold gate editor

Forms:
- `SpecimenFormWidget` — ontology-driven specimen instance form (re-exported from `forms.specimen_form`)
- `IndividualManagerWidget` — generic catalog-individual editor (re-exported from `forms.individual_manager`)

Base primitives (re-exported):
- `QuantityValueWidget` — numeric input with unit dropdown, builds `qudt:QuantityValue` BNodes
- `EntitySelectorWidget` / `EntitySelectorDialog` / `EntitySelectorConfig` — searchable picker for ontology individuals

Wizards:
- `SHPBAnalysisWizard` — multi-page SHPB experimental + elastic test analysis (lives at `analysis/shpb/`; re-exported here for backward compatibility)

Submodules:
- `base` — universal widget primitives (entity_selector, property_display, raw_data_loader, base_wizard_page, and the measurement-widget family: measurement_widget, quantity_value_widget, provenanced_quantity_value_widget, bounds_quantity_value_widget)
- `plotting` — backend-agnostic plotting widgets (Matplotlib + Plotly behind `BasePlotWidget`); see `plotting/README.md`
- `forms` — `SpecimenFormWidget`, `IndividualManagerWidget`
- `analysis` — analysis-pathway wizards and shared infrastructure: `analysis/shpb/` (SHPB experimental + elastic), `analysis/strength_model_calibration/` (strength-model calibration), `analysis/shared/` (`pages/`, `components/`, `gates/`, plus the Phase 0 state / page base / SHACL contract)

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.widgets import SpecimenFormWidget, ValidationResultsDialog
from PyQt6.QtWidgets import QApplication

app = QApplication([])
om = OntologyManager()

form = SpecimenFormWidget(om)
form.show()
```

The current-user combo lives on the main-window top toolbar; widgets that
need the active `dyn:User` URI call `main_window.get_current_user()` from
their `main_window` reference rather than wiring to a chrome-level signal.

## Dependencies

- **Upstream** (what this module imports from):
  - `PyQt6` — Qt 6 widget toolkit
  - `dynamat.ontology` — `OntologyManager`, namespace + domain queries
  - `dynamat.gui.core` — `ValidationResult`, `ValidationIssue`, widget factory primitives
  - `dynamat.gui.builders` — ontology-driven form builders consumed by `forms/`
  - `dynamat.gui.parsers` — RDF writers used at save time
- **Downstream** (what imports this module):
  - `main.py` — wires the application together
  - notebook entry points that embed individual widgets (`SpecimenFormWidget`, `SHPBAnalysisWizard`)

## Notes / Gotchas

- **Both wizards now live under `analysis/`.** `SHPBAnalysisWizard` is re-exported from the package root for backward compatibility (Phase 5a relocation). The strength-model calibration wizard moved to `analysis/strength_model_calibration/` in Phase 6 and is imported via its full path; new code should follow suit.
- **`AssessmentGateWidget` and `MetricGateWidget` now live under `analysis/shared/gates/`** (Phase 5h). The package root re-exports both for backward-compatible imports; new code should import from `dynamat.gui.widgets.analysis.shared.gates`.
- **`ValidationResultsDialog` renders every save gate's result**. All gates run the same engine, `dynamat.ontology.input_contract.InputContract` (re-exported by `analysis.shared`): the form writers through `gui.parsers.rdf_core.validate_graph`, which already returns the dialog's `ValidationResult`, and the wizard export pages directly, which adapt its `ValidationReport` (`ValidationReport.to_validation_result()` does the conversion; the two export pages still carry private copies of it).
- **All ontology lookups go through `OntologyManager`** — never construct an `rdflib.Graph` directly inside a widget. The QUDT cache, namespace map, and shape graph are all owned by the manager.

## See Also

- `src/dynamat/gui/widgets/base/README.md` — base primitives
- `src/dynamat/gui/widgets/plotting/README.md` — plotting subpackage (Phase 3 promotion)
- `src/dynamat/gui/widgets/analysis/shared/README.md` — Phase 0 shared analysis infrastructure
- `src/dynamat/gui/builders/README.md` — ontology-driven form construction
- `src/dynamat/gui/parsers/README.md` — RDF write pipeline
- `memory/project_widgets_refactor_plan.md` — plan for the in-progress widgets reorganisation
