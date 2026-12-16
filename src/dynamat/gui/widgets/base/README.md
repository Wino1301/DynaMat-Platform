# GUI Base Widgets

Universal widget primitives every form, wizard, and dialog composes against.

## Role in the Platform

Houses the platform's reusable widget building blocks: the measurement-widget family (a point input that produces `qudt:QuantityValue` BNodes and a corridor input that produces `dyn:BoundsQuantityValue` (`qudt:lowerBound` / `qudt:upperBound`) BNodes, sharing the `MeasurementWidget` base), ontology-driven entity selectors and property displays, raw-data import with column-to-series mapping, and a domain-agnostic wizard-page base used by both the SHPB and strength-model calibration wizards. Every primitive here is presentational only — ontology I/O is delegated to `OntologyManager`, RDF serialisation to `gui/parsers/`. The plotting primitives live in the sibling `plotting/` subpackage and are documented separately (Phase 3 of the widgets refactor).

This README covers Phase 2 of the widgets refactor — everything in `base/` *except* `plotting/`.

## Ontology Terms Used

Classes:
- `qudt:QuantityValue` — BNode shape produced by `QuantityValueWidget`
- `dyn:JCParameterBounds` — catalog class whose Johnson-Cook paths render as `BoundsQuantityValueWidget` corridors (via `dyn:BoundsQuantityValueShape`)
- `dyn:User`, `dyn:Specimen`, `dyn:IncidentBar` (and any other class) — possible targets for `EntitySelectorWidget`
- `dyn:ColumnSeparator` — drives the separator dropdown in `DataFileWidget`

Properties:
- `qudt:numericValue` / `qudt:unit` / `qudt:hasQuantityKind` / `qudt:standardUncertainty` — the QV BNode shape `QuantityValueWidget` builds
- `dyn:BoundsQuantityValue` (`qudt:lowerBound` / `qudt:upperBound`) — the corridor BNode shape `BoundsQuantityValueWidget` builds (typed by `rdf_core.create_bounds_quantity_value`)
- `dc:source` / `dc:bibliographicCitation` / `dc:contributor` / `dc:created` — the provenance row of `ProvenancedQuantityValueWidget`
- `dyn:SpecifiedValue` / `dyn:MeasuredValue` / `dyn:DeterminedValue` — the value role every measurement widget carries (`role` / `setRole`, `getData()['role']`); `ProvenancedQuantityValueWidget` shows it in a role combo offering the property's `dyn:hasValueRoleOrder`
- `gui:hasSelectorRole` — drives the column / filter / detail split in `EntitySelectorWidget`
- `gui:hasDisplayName` / `gui:hasDisplayOrder` — drives label / row order in `PropertyDisplayWidget` and `RawDataLoaderWidget` separator combo
- `dyn:hasRawSeries` / `dyn:hasOptionalRawSeries` — drive the required-series list and the optional rows in `RawDataLoaderWidget`
- `dyn:hasDefaultColumnName` — drives auto-mapping by column name
- `dyn:hasDelimiterCharacter` — supplies the actual separator string
- `dyn:hasMaterial` — typical follow-link key for `PropertyDisplayWidget`

Patterns:
- `qudt:QuantityValue` BNodes — every measurement passes through this shape
- `rdfs:subClassOf` walking — done explicitly by `EntitySelectorWidget` for filter dropdown population

## Public API

Measurement widgets (one family):

| Class | Module | `DATA_PATTERN` | Shape |
|---|---|---|---|
| `MeasurementWidget` | `measurement_widget.py` | `""` | Base. Shared, concrete unit machinery (unit combo, QUDT population + default matching, `getUnit` / `getUnitSymbol` / `setUnit` / `setUnitBySymbol`, `unitChanged` + `dataChanged` wiring); value-side stubs (`getData` / `setData` / `clear`, range, read-only / enabled) each member implements |
| `QuantityValueWidget` | `quantity_value_widget.py` | `"quantity_value"` | Point value: value spinbox + QUDT unit dropdown + optional uncertainty; `source()` / `setSource()` provenance-source slot |
| `ProvenancedQuantityValueWidget` | `provenanced_quantity_value_widget.py` | `"quantity_value"` | Point value + provenance row (role, `dc:source`, citation, contributor); catalog forms only |
| `BoundsQuantityValueWidget` | `bounds_quantity_value_widget.py` | `"bounds"` | Corridor: lower + upper spinboxes + unit dropdown; not a `QuantityValueWidget` |

Measurement helpers:
- `UncertaintySpinBox` (`uncertainty_spinbox.py`) — the uncertainty field of both point-value widgets: holds every value (set by a calculation, loaded, or typed) rounded to 6 significant figures and shows the decimals that needs (`dynamat.ontology.core.precision`, the rule the calculated value fields follow; decided 2026-10-12).  A fixed 6-decimal spinbox rounded a `7.18e-8 m2` uncertainty to zero.  At its minimum (0.0, "not entered") the field is blank: `textFromValue` returns `""` there, display only, so `value()` stays 0.0 and the hosts' `getData()` still reports `uncertainty` None.  The hosts used to ask for the blank with `setSpecialValueText("")`, which Qt ignores (an empty special-value text switches the feature off), so a zero showed `0.000000` until 2026-10-13.  To clear a filled uncertainty, type `0` (intended, decided 2026-10-13); deleting the text and leaving the field restores the previous value, because Qt treats empty input as intermediate.

Universal primitives:
- `BaseWizardPage` — domain-agnostic wizard-page base with state access, plot factory, form save/restore, RDF graph construction, cumulative SHACL validation, and dialog conveniences
- `DYN_NS` — the platform's `dyn:` namespace as a string constant (re-exported from `base_wizard_page`)
- `tasks.TaskRunner` / `tasks.TaskWorker` — runs a page's slow calls on one worker thread, in order: a newer task replaces a waiting one of its name, results and progress arrive on the GUI thread, `stop()` is cooperative. Import from `dynamat.gui.widgets.base.tasks`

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
    MeasurementWidget, QuantityValueWidget, BoundsQuantityValueWidget,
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

# 1b. Corridor input — produces a dyn:BoundsQuantityValue (lowerBound / upperBound) BNode.
#     Same constructor signature, so the widget factory builds either.
corridor = BoundsQuantityValueWidget(quantity_kind="qkdv:ForcePerArea")
corridor.setData({"lower_bound": 100.0, "upper_bound": 500.0})
# Code that only needs "a measurement widget" dispatches on the base:
for w in (length_input, corridor):
    assert isinstance(w, MeasurementWidget)
    w.setReadOnly(True)                     # locks the whole widget
    print(w.getData()["pattern"], w.getUnit())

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
  - `dynamat.ontology.input_contract` (re-exported by `analysis.shared`) — `InputContract` consumed at write-time only (single SHACL gate; per-page validation removed in Phase 5e.5). Pages now record their RDF contributions via `BaseWizardPage._record_page_graph`.
- **Downstream**:
  - `dynamat.gui.widgets.analysis.shpb` — SHPB wizard, via `BaseSHPBPage(BaseWizardPage)`
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — calibration wizard, three pages inherit `BaseWizardPage` directly
  - `dynamat.gui.widgets.forms` — forms compose `QuantityValueWidget`, `EntitySelectorDialog`
  - `dynamat.gui.widgets.analysis.shot_predictor`, `dynamat.gui.widgets.visualization` — `tasks.TaskRunner`
  - `dynamat.gui.builders` / `dynamat.gui.core.widget_factory` — instantiate `QuantityValueWidget` / `ProvenancedQuantityValueWidget` / `BoundsQuantityValueWidget` per ontology property
  - `dynamat.gui.dependencies.widget_values`, `dynamat.gui.core.data_handler` — dispatch on `MeasurementWidget` (family) and `QuantityValueWidget` (point-only paths)
  - Validation results dialog re-exported from `widgets.validation_results_dialog`

## Notes / Gotchas

- **`BaseWizardPage` is already domain-agnostic.** The Phase 0 plan called for splitting it; inspection found the existing class is exactly the state-aware piece that SHPB and calibration both need (state type is duck-typed). The `WizardPage` foundation in `gui/widgets/analysis/shared/` is the future replacement for new code; `BaseWizardPage` stays as the migration target until Phase 5 / Phase 6 land.
- **`QuantityValueWidget.setReadOnly` cascades** to spinbox + uncertainty (`setReadOnly`) and the unit combo (`setEnabled(False)`). Phase 2 fixed a duplicate `setReadOnly` definition that previously masked the docstring-rich one. `BoundsQuantityValueWidget.setReadOnly` does the same for both bound spinboxes.
- **Measurement widgets are one family; dispatch on the base unless you need the point value.** `QuantityValueWidget` (and through it `ProvenancedQuantityValueWidget`) and `BoundsQuantityValueWidget` inherit `MeasurementWidget`. Code that only needs "a measurement widget" (unit read / write, dict data I/O, reset, trigger wiring, `BaseWizardPage` view-mode lock) tests `isinstance(w, MeasurementWidget)`, so a new measurement shape (e.g. an image threshold corridor) needs no new branch. Code that needs the scalar `getValue` / `setValue` or the uncertainty spinbox tests `isinstance(w, QuantityValueWidget)`; the corridor is deliberately not a subclass. Every such point-only site is listed in `_POINT_ONLY_SITES` in `tests/gui/widgets/base/test_measurement_widget.py`, and an AST walk over `src/dynamat/gui` fails on any unlisted one. That file also checks that each member overrides the whole value-side surface: those methods are `NotImplementedError` stubs on a plain class, not an ABC, because PyQt6's `sip.wrappertype` metaclass conflicts with `ABCMeta`.
- **Unit machinery is shared code on `MeasurementWidget`; value and data semantics are per member.** The base owns the unit combo (`_build_unit_combobox`), its population from QUDT unit records with default matching by exact URI, `is_default` flag or `NamespaceManager.normalize_qudt_uri`-normalised URI (`_populate_units`, `_normalize_uri`), the four unit accessors, and the combo's `unitChanged` (symbol) / `dataChanged` wiring (`_connect_unit_signals`). `setUnit` matches a `unit:` CURIE and its full QUDT URI alike (both sides through `normalize_qudt_uri`); an unknown unit URI or symbol raises `ValueError` from `setUnit` / `setUnitBySymbol` / `setData`, and `setData` checks the unit before writing any value. An unmatched unit used to leave the old selection in place, so after `clear()` (index 0, `cm`) a `unit:MilliM` value of 10 was saved as 100 mm. A widget with no unit choices drops a named unit with a warning instead (it holds no unit to misread into; the writer refuses its unitless `getData`). Members build their layout around the base's combo and implement only `getData` / `setData` / `clear`, range, and the read-only / enabled cascades. `test_measurement_widget.py` fails if a member redefines any shared unit method. One behaviour for an empty unit list: the combo is hidden and empty, so `getUnit()` and `getUnitSymbol()` both return `""`. The point value used to show a visible `"unit"` placeholder item instead. The factory never builds a unitless point value, so only the SHPB raw-data page's voltage fields, when their QUDT lookup fails, could reach that branch.
- **Every measurement widget carries its value role.** `MeasurementWidget.role` / `setRole` hold `"Specified"`, `"Measured"` or `"Determined"` (`dynamat.ontology.value_roles`); `getData` emits `role` when it is set and `setData` restores it (a dict without `role` clears it), so a stored `dyn:DeterminedValue` survives a form load and save instead of being re-typed with the property's entry role by `rdf_core.create_quantity_value`. An unknown word raises `ValueError`. On the point value a hand edit of the value clears the role (the typed value is the entry role's), as it clears "Computed"; programmatic writes keep it. The corridor keeps its role across edits. `ProvenancedQuantityValueWidget` overrides the slot with its role combo: the widget factory calls `setRoleChoices(prop.value_role_order, prop.value_role, prop.value_role_literature)` (from `PropertyMetadata`), the combo opens on the entry role and, until a role is picked or loaded, follows the source ("Literature" shows the property's `dyn:hasLiteratureValueRole`: a bar's catalogue size is Specified), a hand edit keeps the user's pick, and a `"Consensus"` / `"Computed"` source selects Determined and disables the combo. A loaded role the property does not list is shown as an extra item rather than changed (the save gate reports it). `tests/gui/widgets/base/test_measurement_widget.py` pins `role` / `setRole` as shared on the base, with the provenanced combo as the one override.
- **The point value carries a `dc:source` slot; "Computed" marks an engine-filled value.** `QuantityValueWidget.setSource` / `source` hold the source text `getData` emits as `source` (written as `dc:source` by `rdf_core.create_quantity_value`); `setData` restores it from a loaded dict. The calculation engine sets `"Computed"` (`dynamat.ontology.types.COMPUTED_SOURCE`) on every target it fills (`DependencyManager._action_calculate` via `widget_values.set_widget_source`). A user edit of the value spinbox clears "Computed" (a hand-overridden value is no longer computed), as does a `setData` dict without `source`; programmatic writes (`setValue`, `setData`, `clear`, range / decimals setters that clamp or round) run under a guard and do not. `ProvenancedQuantityValueWidget` keeps the slot in its source combo: "Computed" appears as a transient item with the combo disabled and is never a pickable category, so the IndividualManager save gate (any non-empty source) accepts an engine-filled Bar cross-section. A source change no longer releases a `gui:isReadOnly` field's read-only cascade (the Consensus-lock release used to re-enable the value spinbox on any source change). No `prov:wasGeneratedBy` from the widget: a form value has no activity node at save time.
- **`BaseWizardPage` view mode locks a measurement widget as one unit.** The recursive walk calls the widget's own `setReadOnly` and does not descend into its spinboxes / combo, so restoration follows the widget's cascade (including the provenance row).
- **`EntitySelectorWidget` filters via SPARQL, not Python.** When filters change the widget re-queries via `query_builder.filter_instances`; the search box does cheap client-side row hiding within the loaded set.
- **`PropertyDisplayWidget` has two modes.** Ontology-driven (`setIndividual`) requires both `config` and `ontology_manager`; legacy (`setData`) accepts a precomputed dict and is used by `DependencyManager` constraints.
- **`RawDataLoaderWidget` auto-maps columns in two passes.** Name-match against `dyn:hasDefaultColumnName` first (case-insensitive); fall through to position for any unmatched series.
- **Measurement pattern strings have one home.** `QuantityValueWidget.DATA_PATTERN` and `BoundsQuantityValueWidget.DATA_PATTERN` are bound to `dynamat.ontology.query.quantity_helpers.QUANTITY_VALUE_PATTERN` / `BOUNDS_PATTERN`, the same constants every graph reader, the index formatter and the two payload builders in `gui/parsers` (`lattice_writer_helpers.py`, `simulation_writer.py`) use. A widget emits, a writer serialises and a reader recovers the same tag object; `tests/gui/widgets/base/test_measurement_widget.py::TestDataPattern` pins both the identity and the wire spelling (`"quantity_value"` / `"bounds"`), so changing the string means changing it once.
- **Logging:** every widget logs to its own module logger. Enable debug visibility with `logging.getLogger("dynamat.gui.widgets.base").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/base/entity_selector/README.md` — entity selector deep-dive
- `src/dynamat/gui/widgets/base/property_display/README.md` — property display deep-dive
- `src/dynamat/gui/widgets/base/raw_data_loader/README.md` — raw data loader deep-dive
- `src/dynamat/gui/widgets/analysis/shared/README.md` — Phase 0 wizard foundation
- `src/dynamat/gui/parsers/rdf_core.py` — RDF helpers consumed by `BaseWizardPage`
- `memory/project_widgets_refactor_plan.md` — refactor plan for the broader reorganisation
