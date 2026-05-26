# GUI Base Widgets

Universal widget primitives every form, wizard, and dialog composes against.

## Role in the Platform

Houses the platform's reusable widget building blocks: a measurement input that produces `qudt:QuantityValue` BNodes, ontology-driven entity selectors and property displays, raw-data import with column-to-series mapping, and a domain-agnostic wizard-page base used by both the SHPB and strength-model calibration wizards. Every primitive here is presentational only — ontology I/O is delegated to `OntologyManager`, RDF serialisation to `gui/parsers/`. The plotting primitives live in the sibling `plotting/` subpackage and are documented separately (Phase 3 of the widgets refactor).

This README covers Phase 2 of the widgets refactor — everything in `base/` *except* `plotting/`.

## Ontology Terms Used

Classes:
- `qudt:QuantityValue` — BNode shape produced by `QuantityValueWidget`
- `dyn:User`, `dyn:Specimen`, `dyn:IncidentBar` (and any other class) — possible targets for `EntitySelectorWidget`
- `dyn:ColumnSeparator` — drives the separator dropdown in `DataFileWidget`

Properties:
- `qudt:numericValue` / `qudt:unit` / `qudt:hasQuantityKind` / `qudt:standardUncertainty` — the QV BNode shape `QuantityValueWidget` builds
- `gui:hasSelectorRole` — drives the column / filter / detail split in `EntitySelectorWidget`
- `gui:hasDisplayName` / `gui:hasDisplayOrder` — drives label / row order in `PropertyDisplayWidget` and `RawDataLoaderWidget` separator combo
- `dyn:hasRawSeries` — drives the required-series list in `RawDataLoaderWidget`
- `dyn:hasDefaultColumnName` — drives auto-mapping by column name
- `dyn:hasDelimiterCharacter` — supplies the actual separator string
- `dyn:hasMaterial` — typical follow-link key for `PropertyDisplayWidget`

Patterns:
- `qudt:QuantityValue` BNodes — every measurement passes through this shape
- `rdfs:subClassOf` walking — done explicitly by `EntitySelectorWidget` for filter dropdown population

## Public API

Universal primitives:
- `QuantityValueWidget` — value spinbox + QUDT unit dropdown + optional uncertainty
- `BaseWizardPage` — domain-agnostic wizard-page base with state access, plot factory, form save/restore, RDF graph construction, cumulative SHACL validation, and dialog conveniences
- `DYN_NS` — the platform's `dyn:` namespace as a string constant (re-exported from `base_wizard_page`)

Entity selector (`base/entity_selector/`):
- `EntitySelectorConfig` — config dataclass; `from_ontology()` builds it from `gui:hasSelectorRole` annotations
- `SelectionMode` — `SINGLE` or `MULTIPLE`
- `EntitySelectorWidget` — embeddable selector
- `EntitySelectorDialog` — modal wrapper; `select_entity()` is the one-shot static method
- `FilterPanel` / `DetailsPanel` — composable child widgets, also reusable standalone

Property display (`base/property_display/`):
- `PropertyDisplayConfig` — config dataclass; `from_ontology()` builds it from `gui:hasDisplayName` annotations
- `PropertyDisplayWidget` — read-only two-column display

Raw-data loader (`base/raw_data_loader/`):
- `RawDataLoaderConfig` — config dataclass; ontology-driven (`test_class_uri`) or manual (`required_series`)
- `RawDataLoaderWidget` — file load + column mapping + preview
- `DataFileWidget` — standalone file-selection sub-widget (separator + skip rows)

Plotting (covered separately in `base/plotting/README.md`):
- `BasePlotWidget`, `MatplotlibPlotWidget`, `PlotlyPlotWidget`, `DataSeriesWidget`, `SeriesMetadataResolver`, `create_plot_widget`, `get_available_backends`, `is_backend_available`, `PlottingConfig`

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.widgets.base import (
    QuantityValueWidget,
    EntitySelectorConfig, EntitySelectorDialog,
    PropertyDisplayConfig, PropertyDisplayWidget,
    RawDataLoaderConfig, RawDataLoaderWidget,
)

om = OntologyManager()

# 1. Measurement input — produces dyn:hasOriginalLength QV BNode
length_input = QuantityValueWidget(
    quantity_kind="qkdv:Length",
    default_unit="unit:MilliM",
    show_uncertainty=True,
)
data = length_input.getData()
# {"value": 6.34, "unit": "unit:MilliM", "quantity_kind": "qkdv:Length",
#  "pattern": "quantity_value", "uncertainty": 0.01}

# 2. Open an entity-selector dialog (driven by gui:hasSelectorRole)
config = EntitySelectorConfig.from_ontology(
    class_uri="https://dynamat.utep.edu/ontology#Specimen",
    ontology_manager=om,
)
selected = EntitySelectorDialog.select_entity(
    config=config, query_builder=qb, ontology_manager=om,
)

# 3. Display a bar's material properties via follow-link
display = PropertyDisplayWidget(
    config=PropertyDisplayConfig(
        title="Bar Material",
        properties=["dyn:hasWaveSpeed", "dyn:hasElasticModulus"],
        follow_links={
            "dyn:hasMaterial": ["dyn:hasWaveSpeed", "dyn:hasElasticModulus"],
        },
    ),
    ontology_manager=om,
)
display.setIndividual("dyn:IncidentBar_SC350_8ft_0375in")

# 4. Ingest a raw CSV with column mapping driven by dyn:hasRawSeries
loader = RawDataLoaderWidget(
    config=RawDataLoaderConfig(test_class_uri="dyn:SHPBCompression"),
    ontology_manager=om,
    qudt_manager=om.qudt_manager,
)
loader.data_loaded.connect(handle_load)
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `rdflib` — used by `BaseWizardPage` for graph construction
  - `pandas`, `numpy` — used by `RawDataLoaderWidget` for tabular data
  - `dynamat.ontology` — `OntologyManager`, `domain_queries`, `qudt`
  - `dynamat.gui.parsers` — `rdf_core` consumed by `BaseWizardPage._build_graph_from_form_data`
  - `dynamat.gui.widgets.analysis.shared.input_contract` — `InputContract` consumed at write-time only (single SHACL gate; per-page validation removed in Phase 5e.5). Pages now record their RDF contributions via `BaseWizardPage._record_page_graph`.
- **Downstream**:
  - `dynamat.gui.widgets.analysis.shpb` — SHPB wizard, via `BaseSHPBPage(BaseWizardPage)`
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — calibration wizard, three pages inherit `BaseWizardPage` directly
  - `dynamat.gui.widgets.forms` — forms compose `QuantityValueWidget`, `EntitySelectorDialog`
  - `dynamat.gui.builders` — form builder instantiates `QuantityValueWidget` per ontology property
  - Validation results dialog re-exported from `widgets.validation_results_dialog`

## Notes / Gotchas

- **`BaseWizardPage` is already domain-agnostic.** The Phase 0 plan called for splitting it; inspection found the existing class is exactly the state-aware piece that SHPB and calibration both need (state type is duck-typed). The `WizardPage` foundation in `gui/widgets/analysis/shared/` is the future replacement for new code; `BaseWizardPage` stays as the migration target until Phase 5 / Phase 6 land.
- **`QuantityValueWidget.setReadOnly` cascades** to spinbox + uncertainty (`setReadOnly`) and the unit combo (`setEnabled(False)`). Phase 2 fixed a duplicate `setReadOnly` definition that previously masked the docstring-rich one.
- **`EntitySelectorWidget` filters via SPARQL, not Python.** When filters change the widget re-queries via `query_builder.filter_instances`; the search box does cheap client-side row hiding within the loaded set.
- **`PropertyDisplayWidget` has two modes.** Ontology-driven (`setIndividual`) requires both `config` and `ontology_manager`; legacy (`setData`) accepts a precomputed dict and is used by `DependencyManager` constraints.
- **`RawDataLoaderWidget` auto-maps columns in two passes.** Name-match against `dyn:hasDefaultColumnName` first (case-insensitive); fall through to position for any unmatched series.
- **Logging:** every widget logs to its own module logger. Enable debug visibility with `logging.getLogger("dynamat.gui.widgets.base").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/base/entity_selector/README.md` — entity selector deep-dive
- `src/dynamat/gui/widgets/base/property_display/README.md` — property display deep-dive
- `src/dynamat/gui/widgets/base/raw_data_loader/README.md` — raw data loader deep-dive
- `src/dynamat/gui/widgets/analysis/shared/README.md` — Phase 0 wizard foundation
- `src/dynamat/gui/parsers/rdf_core.py` — RDF helpers consumed by `BaseWizardPage`
- `memory/project_widgets_refactor_plan.md` — refactor plan for the broader reorganisation
