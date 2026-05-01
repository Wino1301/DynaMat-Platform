# Entity Selector

Reusable picker for ontology individuals — embedded widget + modal dialog, driven by `gui:hasSelectorRole` annotations.

## Role in the Platform

The platform's canonical "load existing instance" UI. Every form, wizard, and dialog that needs to pick a `dyn:Specimen`, `dyn:IncidentBar`, `dyn:User`, or any other ontology class composes against this package. Driven by `gui:hasSelectorRole` annotations on properties — change the TTL annotations and the selector reflows columns / filters / details without code changes. Filtering goes through SPARQL via the platform's `InstanceQueryBuilder`; client-side search is layered on top for cheap row hiding.

## Ontology Terms Used

Properties:
- `gui:hasSelectorRole` — annotation on properties picking whether they appear as `"column"`, `"filter"`, or `"detail"` in the selector
- `gui:hasDisplayName` — drives column / filter / detail row labels
- `rdfs:label` — fallback display label for URI cell values
- `rdfs:range` — used by `FilterPanel` to find the class whose individuals populate filter dropdowns

Classes:
- Whatever class URI the consumer passes (e.g. `dyn:Specimen`, `dyn:IncidentBar`) — the table's target class

## Public API

Configuration:
- `EntitySelectorConfig` — dataclass; build via `from_ontology()` (preferred) or by hand
- `SelectionMode` — `SINGLE` (default) or `MULTIPLE`

Composable parts:
- `FilterPanel` — filter dropdowns + search box + refresh button; reusable standalone
- `DetailsPanel` — bottom property grid; reusable standalone

Main widgets:
- `EntitySelectorWidget` — embeddable selector
- `EntitySelectorDialog` — modal wrapper; `EntitySelectorDialog.select_entity(...)` is the one-shot static helper

Re-exported from parent packages: `from dynamat.gui.widgets.base import EntitySelectorWidget, EntitySelectorDialog, ...`

## Usage

```python
from dynamat.gui.widgets.base.entity_selector import (
    EntitySelectorConfig, EntitySelectorDialog,
)

# Ontology-driven config — columns, details, filters all from gui:hasSelectorRole
config = EntitySelectorConfig.from_ontology(
    class_uri="https://dynamat.utep.edu/ontology#Specimen",
    ontology_manager=om,
    show_details_panel=True,
)

# One-shot modal pick
data = EntitySelectorDialog.select_entity(
    config=config,
    query_builder=qb,
    ontology_manager=om,
    title="Load Existing Specimen",
    parent=self,
)
if data:
    self.load_specimen(data)
```

For embedded use:

```python
from dynamat.gui.widgets.base.entity_selector import EntitySelectorWidget

selector = EntitySelectorWidget(config, query_builder=qb, ontology_manager=om)
selector.entity_selected.connect(self._on_entity_selected)  # double-click
selector.selection_changed.connect(self._on_selection_preview)  # single-click
layout.addWidget(selector)
```

Manual config (without ontology annotations):

```python
config = EntitySelectorConfig(
    class_uri="https://dynamat.utep.edu/ontology#Specimen",
    display_properties=["dyn:hasSpecimenID", "dyn:hasMaterial"],
    filter_properties=["dyn:hasMaterial"],
)
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `dynamat.ontology` — `OntologyManager` for filter dropdown population, `rdfs:label` resolution, `gui:hasSelectorRole` queries
  - `dynamat.ontology.query.instance_query` — `InstanceQueryBuilder` consumed for `find_all_instances` / `filter_instances` / `load_full_instance_data`
- **Downstream**:
  - `dynamat.gui.widgets.forms.specimen_form` — "Load Existing" affordance
  - `dynamat.gui.widgets.shpb.pages.specimen_selection_page` — SHPB wizard's specimen picker
  - Future analysis pathways via `analysis.shared.specimen_selection_page` (Phase 5)

## Notes / Gotchas

- **Filtering is SPARQL, search is client-side.** Filter dropdown changes trigger a re-query through `query_builder.filter_instances`; the search box does case-insensitive substring matching on the already-loaded rows (no re-query). Two different cost profiles, one widget.
- **Selection auto-loads full data for the details panel.** When a row is selected, the widget calls `query_builder.load_full_instance_data(uri)` to populate the details panel — the table cache only contains display properties.
- **Filter dropdowns are populated by walking `rdfs:range`.** `FilterPanel._infer_range_class` extracts the property's range from the URI pattern (`hasX` → `X`); the widget then loads instances of that class with subclasses included. Works correctly for properties following the platform's naming convention; manual `populate_filter_options` is the escape hatch.
- **Value formatting handles URIs, QV dicts, and bare values.** Cell text is built by `_format_cell_value` (table) and `_format_value` (details panel). URI cells query `rdfs:label` first; on miss, fall back to a Title-Case-formatted local name (handles `SS316_A356` → `SS316 A356`, `CylindricalShape` → `Cylindrical Shape`). Measurement dicts render as `"value unit"`.
- **Logging:** enable debug visibility with `logging.getLogger("dynamat.gui.widgets.base.entity_selector").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/base/README.md` — base widgets overview
- `src/dynamat/gui/widgets/base/property_display/README.md` — sibling read-only display
- `src/dynamat/ontology/query/instance_query.py` — query backend
