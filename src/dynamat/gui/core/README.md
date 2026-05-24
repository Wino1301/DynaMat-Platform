# GUI Core

Ontology-driven form generation — widget factory, form orchestration, value I/O, SHACL validation.

## Role in the Platform

Top-of-flow for every form the platform renders.  Reads a class URI,
pulls `ClassMetadata` / `PropertyMetadata` from the ontology schema
layer, and turns them into a live PyQt6 form the user fills in.  Holds
four components that concern only the form itself — the sibling
`gui/builders` owns layout composition, `gui/dependencies` owns
inter-field reactivity, and `gui/widgets` owns the custom widgets.

1. **`WidgetFactory`** maps a property's metadata (`data_type`,
   `quantity_kind`, `suggested_widget_type`, `is_read_only`) to a
   concrete PyQt6 widget.  Measurement properties with a `qudt:QuantityValue`
   range become a `QuantityValueWidget`; object properties fetch their
   range instances via `DomainQueries` and populate a combo or
   multi-select; scalar types fall through to `QLineEdit` / `QSpinBox` /
   `QDateEdit` / `QCheckBox`.
2. **`FormManager`** orchestrates end-to-end: asks `OntologyManager`
   for metadata, drives `WidgetFactory`, hands the widget dict to
   `gui.builders.LayoutManager` for grouping and ordering, and caches
   the built form keyed by class URI.  Cache invalidation is
   `OntologyManager.reload_count`-driven — no observer pattern.
3. **`FormDataHandler`** is the per-widget-type value I/O primitive:
   extracts user input into a `dict`, populates a form from a saved
   dict, resets every widget type to its empty state (compound
   `QuantityValueWidget` included), and runs a required-fields
   tripwire before SHACL takes over.
4. **`SHACLValidator`** loads every `*_shapes.ttl` from
   `dynamat/ontology/shapes/` via pyshacl and parses the result graph
   into `ValidationResult` / `ValidationIssue` with severity split —
   only `sh:Violation` blocks a save; `sh:Warning` and `sh:Info` are
   surfaced to the caller as advisory.

## Ontology Terms Used

Classes:
- `qudt:QuantityValue` — pattern recognised by `WidgetFactory` to mint a `QuantityValueWidget` for any property annotated with that range.
- `sh:ValidationResult` — per-issue node produced by pyshacl; `SHACLValidator` queries this graph to build `ValidationIssue` objects.

Properties:
- `qudt:hasQuantityKind` — property annotation read by `WidgetFactory` to pre-select the unit family on measurement widgets.
- `dyn:hasUnit` — property annotation read by `WidgetFactory` to pre-select the default unit on measurement widgets.
- `sh:resultSeverity`, `sh:resultMessage`, `sh:focusNode`, `sh:resultPath`, `sh:value`, `sh:sourceShape` — predicates on `sh:ValidationResult`; mapped into `ValidationIssue` fields.

Severity vocabulary:
- `sh:Violation` — blocks the save; enumerated as `ValidationSeverity.VIOLATION`.
- `sh:Warning` — advisory; `ValidationSeverity.WARNING`.
- `sh:Info` — informational; `ValidationSeverity.INFO`.

The module itself does not declare or query any `dyn:` class URIs —
every class URI is supplied by the caller.  Form-annotation
properties (`gui:hasDisplayName`, `gui:hasFormGroup`, etc.) are
consumed by the schema layer upstream, not here.

## Public API

Classes:
- `WidgetFactory` — per-property widget construction with unit/quantity-kind awareness and bounded error logging
- `FormManager` — class URI → built form; per-form cache invalidated against `OntologyManager.reload_count`
- `FormStyle` — layout-style enum (`GROUPED`, `SIMPLE`, `TWO_COLUMN`, `TABBED`) passed through to the builders
- `FormField` — dataclass binding a PyQt widget to its property metadata (URI, label, group, required flag, label widget reference)
- `FormDataHandler` — extract / populate / reset / validate per widget type (see `reset_widget_value` for the full widget-type matrix)
- `SHACLValidator` — pyshacl wrapper loading `dynamat/ontology/shapes/*_shapes.ttl`
- `ValidationResult` — container with `violations` / `warnings` / `infos` and the `has_blocking_issues()` gate
- `ValidationIssue` — one SHACL result node with severity, message, focus node, path, value, source shape
- `ValidationSeverity` — enum mirroring `sh:Violation` / `sh:Warning` / `sh:Info`

Functions:
- `resolve_widget_type(data_type, suggested, is_readonly, has_units, is_object)` — pure helper exposing `WidgetFactory`'s widget-type decision; exported so the schema layer can mirror the logic when it needs to know the target widget ahead of construction

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.core import FormManager, FormStyle, FormDataHandler, SHACLValidator

om = OntologyManager()
fm = FormManager(om)

# Build a grouped form for a specimen.
form = fm.create_form("dyn:Specimen", style=FormStyle.GROUPED, use_cache=True)

# Extract what the user filled in (hidden / placeholder fields excluded).
handler = FormDataHandler()
data = handler.extract_form_data(form)

# Required-fields tripwire before the write path picks up.
tripwire = handler.validate_form_data(form)
if tripwire:
    for field, messages in tripwire.items():
        print(field, "→", "; ".join(messages))

# SHACL is driven by the write path, not here — but the validator is
# available directly for callers that already have an RDF graph.
validator = SHACLValidator(om)
result = validator.validate(some_rdf_graph)
if result.has_blocking_issues():
    for issue in result.violations:
        print("blocked:", issue.get_display_message())
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.ontology.manager.OntologyManager` — supplies `ClassMetadata` / `PropertyMetadata` and the `reload_count` sentinel driving `FormManager` cache invalidation
  - `dynamat.ontology.schema` — the `ClassMetadata` / `PropertyMetadata` dataclasses consumed by every component here
  - `dynamat.ontology.core.NamespaceManager` — `extract_local_name(uri)` for combo-default resolution and validation-issue display
  - `dynamat.ontology.types.InstanceResult` — the `{uri, name, label}` payload `WidgetFactory` consumes from `DomainQueries.get_instances_of_class`
  - `PyQt6.QtWidgets` — widget classes; `rdflib` + `pyshacl` — SHACL validation
- **Downstream** (what imports this module):
  - `dynamat.gui.builders.*` — `FormManager`, `FormField` consumed by `ontology_form_builder`, `layout_manager`, `group_builder`, `customizable_form_builder`
  - `dynamat.gui.parsers.instance_writer` — `SHACLValidator` + `ValidationResult` used to gate saves
  - `dynamat.gui.widgets.validation_results_dialog` — renders `ValidationResult` / `ValidationIssue` / `ValidationSeverity` into a GUI dialog
  - `dynamat.ontology` (package `__init__`) — re-exports `SHACLValidator` / `ValidationResult` / `ValidationIssue` at the ontology root for convenience (one-way cross-layer re-export; no cycle because the imports are deferred)

## Notes / Gotchas

- **Cache invalidation is sentinel-driven, not observer-based.**  `FormManager._form_cache` snapshots `OntologyManager.reload_count` on write and re-checks on read; when the live count moves ahead, the cache is cleared lazily.  Added in commit `863cbef` to replace stale cached forms after `reload_ontology()` without listener plumbing.
- **`validate_form_data` is a required-fields tripwire, not a validator.**  All cross-field / type / range / pattern rules belong in SHACL shapes and land at the write-path save gate.  The tripwire exists so the form can block obviously-incomplete submissions before building an RDF graph.
- **`extract_form_data` excludes hidden and placeholder-valued widgets.**  A field hidden by the dependency manager contributes no entry to the dict; a combo showing `"(Select…)"` or an empty string produces no entry either.  Callers must treat the absence of a key as "not set", not "empty".
- **`reset_widget_value` (not `set_widget_value(widget, "")`) is the correct reset primitive.**  The text-only approach silently failed on numeric / boolean / date widgets and is retired.  `FormManager.clear_form` delegates here.  Added in commit `d3f17b1`.
- **`QuantityValueWidget.setReadOnly(bool)` cascades to sub-widgets.**  Spinbox + uncertainty go to `setReadOnly`; unit combo goes to `setEnabled(False)`.  `WidgetFactory._apply_common_properties` picks it up via the generic `hasattr(widget, 'setReadOnly')` branch.  Added in commit `02be5bc`.
- **QListWidget reset removes load-time-injected items.**  `_set_list_widget_value` falls back to injecting a `QListWidgetItem` when a loaded value (e.g. `dyn:hasSHPBCompressionTest` / `dyn:hasModel`) refers to an instance not in the widget's catalog-populated set.  Injected items are tagged with `_INJECTED_ITEM_ROLE` (`Qt.ItemDataRole.UserRole + 1`); `reset_widget_value` strips them on reset so the previous specimen's test / model links don't leak onto the next form.  Catalog items survive the reset.  Added 2026-05-24 — without it, "New specimen" left the loaded specimen's test files visible on the list.
- **`WidgetFactory(provenance_enabled=False)` is the default; only `IndividualManagerWidget` opts in.**  QV properties annotated `gui:requiresProvenance true` (catalog Material / StrainGauge / etc.) render as the cousin `ProvenancedQuantityValueWidget` (with `dc:source` combo + citation + contributor row) only when the factory was constructed with `provenance_enabled=True`.  Every other form (Specimen, tests, lattice) gets plain `QuantityValueWidget` for the same properties — the catalog editor authors values, other forms reference them.  Flag threads through `OntologyFormBuilder(..., provenance_enabled=...)` → `FormManager(..., provenance_enabled=...)` → `WidgetFactory(..., provenance_enabled=...)`.  Added 2026-05-24.
- **`LayoutManager` is imported lazily inside `FormManager.__init__`.**  `gui.builders` depends on `gui.core` at module load; the lazy import at construction time avoids the cycle.  Every other `gui.builders` reach into `gui.core` is resolved at import time without issue.
- **SHACL shape loading is eager, not lazy.**  Constructing `SHACLValidator` reads every `*_shapes.ttl` under `dynamat/ontology/shapes/` once.  Reuse one validator per session.

## See Also

- `src/dynamat/gui/parsers/README.md` — sibling package providing the write side (`InstanceWriter` / `IndividualWriter` / `rdf_core`); consumes `SHACLValidator`
- `src/dynamat/gui/builders/` — layout composition layer that consumes `FormManager` + `FormField` (README pending pass refresh)
- `src/dynamat/gui/dependencies/` — inter-field reactivity; consumes `FormDataHandler` for hide / show
- `src/dynamat/gui/widgets/` — custom widgets used by `WidgetFactory` (notably `QuantityValueWidget`)
- `src/dynamat/ontology/schema/README.md` — upstream producer of `ClassMetadata` / `PropertyMetadata`
- `docs/DOCUMENTATION_STANDARDS.md` — NumPy-style docstring + README conventions applied here
