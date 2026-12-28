# Analysis Shared Gates

Quality-gate editor reused across analysis wizards.

## Role in the Platform

Houses the pathway-agnostic gate editor that any analysis wizard composes against to select input tests:

- `MetricGateWidget` — operator + threshold editor for `dqv:Metric` instances. Used to gate experiments on numeric quality measures (e.g. force-balance plateau ratio ≥ 0.95).

The editor is presentational: it reads class metadata from the injected `OntologyManager`, renders appropriate Qt controls, and returns user choices via `get_criteria() -> dict`. The wizard or downstream loader (e.g. `CalibrationExperimentLoader`) interprets those criteria.

Relocated here in Phase 5h of the widgets refactor — it was always pathway-shared infrastructure, never top-level chrome.

## Ontology Terms Used

Classes:
- `dqv:Metric` — driver class for `MetricGateWidget`

Properties:
- `gui:hasFormGroup` / `gui:hasGroupOrder` — control grouping and ordering inside `MetricGateWidget`
- `dqv:expectedDataType` — selects integer vs float spinbox for the threshold widget
- `rdfs:label` — surface-level display text

## Public API

Classes:
- `MetricGateWidget(ontology_manager, parent=None)` — emits `criteria_changed`; `get_criteria() -> dict[str, tuple[str, float]]`

## Usage

```python
from dynamat.gui.widgets.analysis.shared.gates import MetricGateWidget

metric_gate = MetricGateWidget(ontology_manager)

layout.addWidget(metric_gate)

# When the user clicks "Apply Filters"
loader_criteria = metric_gate.get_criteria()
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `dynamat.ontology` — `OntologyManager` for class metadata + SPARQL
- **Downstream**:
  - `dynamat.gui.widgets.analysis.strength_model_calibration.pages.dqv_setup_page` — primary consumer (calibration wizard page 1)
  - `dynamat.gui.widgets` — re-exports the widget at the package root for backward-compatible import paths

## Notes / Gotchas

- **A test is selected on numbers only.** The label gate (`AssessmentGateWidget`) left with the quality labels on 2026-12-28.
- **The gate emits `criteria_changed`.** Connect to that signal to refresh downstream filters live; or read `get_criteria()` once on Apply.
- **The gate does not validate ontology completeness.** If a `dqv:Metric` has no `dqv:expectedDataType`, the widget defaults to `QDoubleSpinBox`. Authoring SHACL shapes that enforce this annotation is the ontology layer's job, not the widget's.
- **Logging:** `logging.getLogger("dynamat.gui.widgets.analysis.shared.gates")`.

## See Also

- `src/dynamat/gui/widgets/analysis/shared/README.md` — Phase 0 wizard infrastructure
- `src/dynamat/ontology/query/calibration_experiment_loader.py` — consumer of `get_criteria()` output
- `memory/project_widgets_refactor_plan.md` — refactor plan
