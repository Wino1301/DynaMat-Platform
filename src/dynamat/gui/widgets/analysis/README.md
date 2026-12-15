# Analysis Pathway Widgets

Top-level namespace for analysis wizards (SHPB, strength-model calibration) and the cross-pathway infrastructure they share.

## Role in the Platform

`analysis/` is the home for every multi-page experiment-analysis workflow in DynaMat. Each pathway lives in its own subpackage (`shpb/`, `strength_model_calibration/`); `shared/` provides the substrate every pathway composes against — a dynamic state container, a wizard-page base with slot dependencies, a write-time SHACL gate, plus the reusable pages, components, and quality-gate editors built up through Phases 5e–5h of the widgets refactor.

The split keeps pathway-specific logic isolated from cross-pathway primitives: a new pathway (plate-impact, quasi-static tensile, …) only needs to compose pages against `shared/` rather than fork SHPB. Phase 0 introduced the foundation; Phase 5a relocated SHPB here from `widgets/shpb/`; Phase 6 relocated calibration here from `widgets/calibration/`.

## Ontology Terms Used

Classes:
- `dyn:SHPBCompression` — pathway target class for SHPB experimental + elastic runs
- `dyn:Specimen` — selected on stage 1 of every material-test pathway
- `dyn:Material` — driver class for calibration's strength-model fit

Properties:
- `dyn:performedOn` — slot URI written by `SpecimenSelectionPageBase`
- `dyn:hasTestType` — slot URI distinguishing experimental vs elastic SHPB pathways

Patterns:
- `qudt:QuantityValue` — measurement values stored in `_slots` are dicts conforming to this BNode shape
- `REQUIRES` / `PROVIDES` slot-dependency declaration on every page (Phase 5c) — the wizard composer reads them to verify pathway compatibility

## Public API

Subpackages:
- `shared` — Phase 0 foundation primitives (`AnalysisStateBase`; `InputContract`, re-exported from `dynamat.ontology.input_contract`) plus reusable `pages/`, `components/`, and `gates/`
- `shpb` — SHPB analysis wizard (experimental + elastic test pathways, 9 pages)
- `strength_model_calibration` — strength-model calibration wizard (3 pages)
- `shot_predictor` — plan SHPB shots, compare recorded ones with their predictions (one tab, no wizard, saves nothing)

The package itself re-exports nothing; consumers import from the subpackages directly.

## Usage

```python
# SHPB experimental pathway entry point
from dynamat.gui.widgets.analysis.shpb import SHPBAnalysisWizard

# Strength-model calibration entry point
from dynamat.gui.widgets.analysis.strength_model_calibration import (
    CalibrationWizard, CalibrationState,
)

# Cross-pathway primitives
from dynamat.gui.widgets.analysis.shared import (
    AnalysisStateBase, InputContract,
    SpecimenSelectionPageBase,
)
from dynamat.gui.widgets.analysis.shared.components import (
    SignalSpec, multi_signal_specs,
    render_trust_card, FitnessAssessmentPanel,
)
from dynamat.gui.widgets.analysis.shared.gates import (
    MetricGateWidget, AssessmentGateWidget,
)
```

## Dependencies

- **Upstream**:
  - `dynamat.gui.widgets.base` — `BaseWizardPage` and the universal primitives every page composes
  - `dynamat.gui.widgets.plotting` — backend-agnostic plotting widgets via `BasePlotWidget`
  - `dynamat.ontology` — class metadata, SPARQL queries, SHACL shapes, QUDT
  - `dynamat.gui.parsers` — `rdf_core` for graph construction at write time
- **Downstream**:
  - `dynamat.gui.main_window` — instantiates each wizard from the corresponding activity panel
  - notebook entry points that exercise individual pathways

## Notes / Gotchas

- **Three-tier validation cadence.** Pages do widget-level readiness checks; the wizard enforces the slot dependencies each page declares as `BaseWizardPage.REQUIRES`/`PROVIDES` before every forward transition (`SHPBAnalysisWizard.validateCurrentPage`); `InputContract` runs full SHACL validation only at save time. Phase 5e.5 ripped out the per-page SHACL chain that previously lived on `BaseWizardPage`.
- **Pathway-agnostic shared/ code.** Anything under `shared/` must remain duck-typed against the state object — never reach into SHPB-specific attributes. Pathway specifics belong in the subclass.
- **Phase 4.5 `plot_traces` is the canonical plot recipe.** All pages here build `list[TraceSpec]` (or use `multi_signal_specs`) and dispatch via `plot_traces(specs)`; the imperative `clear → add_trace × N → fill_between → enable_grid → enable_legend → refresh` recipe is gone.

## See Also

- `src/dynamat/gui/widgets/analysis/shared/README.md` — foundation primitives
- `src/dynamat/gui/widgets/analysis/shpb/README.md` — SHPB wizard architecture
- `src/dynamat/gui/widgets/analysis/strength_model_calibration/__init__.py` — calibration wizard module docstring (full README pending a future calibration-internal pass)
- `memory/project_widgets_refactor_plan.md` — refactor plan
