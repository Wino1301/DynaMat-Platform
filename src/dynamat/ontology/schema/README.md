# Schema

Ontology-to-GUI form metadata: dataclasses describing classes / properties / units, and the builder that produces them from SPARQL.

## Role in the Platform

<!-- TODO: 2-5 sentences on why this module exists, what consumes it, what it consumes. Draft follows — edit to taste. -->

The `schema` package is where ontology-driven form construction lives. `metadata.py` holds the dataclasses (`PropertyMetadata`, `ClassMetadata`, `UnitInfo`) that the GUI widget factory and form builders consume; `gui_schema_builder.py` holds `GUISchemaBuilder`, which queries the ontology graph and populates those dataclasses. Splitting the data shapes from the producer lets widget code import the types without pulling the SPARQL, QUDT, and cache machinery the builder needs.

## Ontology Terms Used

Classes:
- `owl:FunctionalProperty` — detected via an `ASK` query; reflected on `PropertyMetadata.is_functional`

Properties (RDFS / OWL):
- `rdfs:domain` — drives class-to-property discovery (including inherited via `rdfs:subClassOf*`)
- `rdfs:range` — resolved into `PropertyMetadata.data_type` and `range_class`
- `rdfs:subClassOf` — traversed for inherited properties and recorded in `ClassMetadata.parent_classes`
- `rdfs:label` — populates `display_name` / `label` fallback chain
- `rdfs:comment` — populates `description`
- `rdf:type` — used to enumerate individuals of a property's range class for combo-box values

Properties (GUI annotations — `gui:`):
- `gui:hasDisplayName` — widget label
- `gui:hasFormGroup` — section a property belongs to; properties without this annotation are filtered out of forms
- `gui:hasDisplayOrder` — ordering within a form group
- `gui:hasGroupOrder` — ordering of groups within a form; **required** on every property that carries `gui:hasFormGroup` (see Notes)
- `gui:isReadOnly` — renders the widget as read-only
- `gui:hasDefaultValue` — initial widget value
- `gui:hasSelectorRole` — marks a property as `column`, `detail`, or `filter` in selector dialogs

Properties (DynaMat — `dyn:`):
- `dyn:isRequired` — field required at save time
- `dyn:hasMinValue` / `dyn:hasMaxValue` — numeric bounds
- `dyn:hasUnit` — canonical storage unit; the unit combo opens on it (other compatible units are display-only)
- `dyn:hasValueRole` / `dyn:hasValueRoleOrder` / `dyn:hasLiteratureValueRole` — a measurement's entry role, the roles it holds and the role of its "Literature" values, read through `dynamat.ontology.value_roles` into `PropertyMetadata.value_role` / `value_role_order` / `value_role_literature` (the role list is an RDF list, read from the executor's graph rather than the SPARQL row); the widget factory sets the catalog role combo from them
- `dyn:hasWidgetType` — explicit widget override (bypasses type-based inference); a text widget (`line_edit` / `text_area`) also makes the property a string field whatever its range (`dyn:hasKTrials`, stored as a `dyn:KTrialsValue` node per source since 2026-10-19, is edited as text)

Properties (QUDT):
- `qudt:hasQuantityKind` — drives compatible-unit expansion via `QUDTManager`

## Public API

Dataclasses (from `dynamat.ontology.schema.metadata`):
- `UnitInfo` — a QUDT unit (`symbol`, `uri`, `name`, `quantity_kind`, `is_default`)
- `PropertyMetadata` — full metadata for one property, including resolved data type, GUI hints, bounds, and pre-expanded compatible units
- `ClassMetadata` — top-level payload for a class: identity, parent chain, ordered property list, and `form_groups` mapping. Exposes `get_required_properties()` and `get_ordered_groups()` (applies `order_form_groups` to the class's `form_groups`).

Function (from `dynamat.ontology.schema.metadata`):
- `order_form_groups(form_groups) -> list[str]` — the one form-group ordering rule: groups by their minimum `gui:hasGroupOrder`, empty groups last, ties alphabetical (case-insensitive); raises `TypeError` naming the group and properties when a property has `group_order=None`. `ClassMetadata.get_ordered_groups()` and `gui.builders.layout_manager.get_group_display_order` both delegate to it.

Builder (from `dynamat.ontology.schema.gui_schema_builder`):
- `GUISchemaBuilder(sparql_executor, namespace_manager, cache, qudt_manager)` — produces `ClassMetadata` bundles. Public methods:
  - `get_class_metadata_for_form(class_uri)` — the main entry point used by the form builder
  - `get_selector_roles(class_uri)` — properties grouped by `gui:hasSelectorRole`
  - `get_display_properties(class_uri)` — properties that carry `gui:hasDisplayName`, sorted
  - `get_statistics()` — accumulated build / extraction / unit-lookup counters
  - `get_class_metadata_summary()` — condensed summary dict

Exceptions (from `dynamat.ontology.schema.gui_schema_builder`):
- `MissingGroupOrderError(ValueError)` — a class's form properties lack `gui:hasGroupOrder`; carries `class_uri` and `property_uris` (every violator of the class at once)

TypedDicts (local to `gui_schema_builder.py`, returned by public methods):
- `SelectorRoleEntry`, `DisplayPropertyEntry` — row shapes
- `SchemaBuilderStatistics`, `SchemaBuilderSummary` — diagnostic payloads

The package-level `dynamat.ontology.schema` re-exports `UnitInfo`, `PropertyMetadata`, `ClassMetadata`, and `GUISchemaBuilder`. The top-level `dynamat.ontology` re-exports the same four names for the shortest public import path.

## Usage

```python
from dynamat.ontology import OntologyManager, PropertyMetadata, ClassMetadata

# The builder is already constructed by OntologyManager
manager = OntologyManager()

# Get the full form schema for a dyn:Specimen
meta: ClassMetadata = manager.get_class_metadata_for_form("dyn:Specimen")
print(f"{meta.name}: {len(meta.properties)} properties in {len(meta.form_groups)} groups")

# Iterate ordered groups and pick widgets
for group_name in meta.get_ordered_groups():
    print(f"\n[{group_name}]")
    for prop in meta.form_groups[group_name]:
        prop: PropertyMetadata
        print(f"  {prop.display_name} -> {prop.suggested_widget_type}")
        if prop.is_measurement_property:
            default = next((u for u in prop.compatible_units if u.is_default), None)
            print(f"    default unit: {default.symbol if default else '(none)'}")

# Selector-dialog metadata
roles = manager.gui_schema_builder.get_selector_roles(
    "https://dynamat.utep.edu/ontology#Specimen"
)
print(f"\nSelector roles: {sorted(roles.keys())}")
```

## Dependencies

- **Upstream** (imported by this module):
  - `dynamat.ontology.core` — `NamespaceManager` for prefixed-URI resolution
  - `dynamat.ontology.query` — `SPARQLExecutor` for all metadata queries
  - `dynamat.ontology.cache` — `MetadataCache` for memoised `ClassMetadata` payloads
  - `dynamat.ontology.qudt` — `QUDTManager` for compatible-unit expansion
  - `dynamat.config` — `Config.USE_SCHEMA_CACHE` toggle (lazy local import to avoid cycles)
- **Downstream** (imports this module):
  - `dynamat.ontology.manager` — constructs the `GUISchemaBuilder` and exposes `get_class_metadata_for_form`
  - `dynamat.ontology` (package `__init__`) — re-exports dataclasses + builder for the short public path
  - `dynamat.ontology.cache.metadata_cache` — stores / retrieves `ClassMetadata` instances
  - `dynamat.gui.core.widget_factory` — reads `PropertyMetadata` to pick widget types
  - `dynamat.gui.core.form_manager` — consumes `ClassMetadata` to drive form construction
  - `dynamat.gui.core.data_handler` — reads `PropertyMetadata` during data marshalling
  - `dynamat.gui.builders.group_builder` — builds form groups from `PropertyMetadata`
  - `dynamat.gui.builders.default_group_builder` — default group rendering
  - `dynamat.gui.builders.layout_manager` — arranges widgets using `PropertyMetadata.group_order`
  - `dynamat.gui.widgets.base.quantity_value_widget` — consumes `UnitInfo` entries for the unit combo

## Notes / Gotchas

- **Properties without `gui:hasFormGroup` are silently dropped** during `_get_class_properties_for_class`. This is intentional — forms only show annotated properties — but it means a missing annotation yields no error, just a missing widget.
- **`gui:hasGroupOrder` is required on every form property, and the check is enforced.**  `_get_class_properties_for_class` collects every property that has `gui:hasFormGroup` but no `gui:hasGroupOrder` and raises `MissingGroupOrderError` once per class build, naming all of them.  There is no switch and no fallback order: the class's form does not build until every form property is annotated (enforced since 2026-09-23, after the ontology backfill annotated the last 62 properties across 30 classes).  `TestGroupOrderCoverage` in `tests/ontology/schema/test_gui_schema_builder.py` runs the check over every class of the real ontology.  The value is the position of the property's *group*: a group sits at the smallest value among its properties, so give every property of a group the same value.  Downstream, `gui.builders.layout_manager.get_group_display_order` raises a `TypeError` naming the group and properties if a `PropertyMetadata` with `group_order=None` still reaches it.
- **Cache invalidation is external.** `MetadataCache` does not auto-invalidate; `OntologyManager.reload_ontology()` / `clear_caches()` are what clear it. Callers should not try to flush the cache themselves.
- **SPARQL queries here interpolate URIs via f-strings.** Tracked in the `project_sparql_fstring_hardening` memo — deferred to a dedicated cross-module pass.
- **The builder's `get_selector_roles` / `get_display_properties` rely on `SPARQLExecutor` to prepend `PREFIX` declarations** from the `NamespaceManager` registry. Do not add manual `PREFIX gui: …` blocks to new queries in this module.
- **`ClassMetadata.form_groups` is sorted at construction**, not on read. Reordering properties inside a group post-construction won't reflect in `get_ordered_groups()` unless you re-sort.

<!-- TODO: add any additional invariants or historical context worth preserving. -->

## See Also

- `src/dynamat/ontology/README.md` — top-level module overview (directory tree + architecture)
- `src/dynamat/ontology/core/README.md` — `NamespaceManager` documentation
- `src/dynamat/ontology/query/README.md` — `SPARQLExecutor` and prefix-injection behaviour
- `src/dynamat/ontology/cache/README.md` — cache contract and invalidation rules
- `src/dynamat/ontology/qudt/README.md` — QUDT units and `QUDTManager.normalize_unit_uri`
- `docs/DOCUMENTATION_STANDARDS.md` — the standard this README conforms to
