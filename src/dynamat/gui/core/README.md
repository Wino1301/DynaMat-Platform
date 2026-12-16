# GUI Core

Ontology-driven form generation — widget factory, form orchestration, value I/O.

## Role in the Platform

Top-of-flow for every form the platform renders.  Reads a class URI,
pulls `ClassMetadata` / `PropertyMetadata` from the ontology schema
layer, and turns them into a live PyQt6 form the user fills in.  Holds
three components that concern only the form itself — the sibling
`gui/builders` owns layout composition, `gui/dependencies` owns
inter-field reactivity, and `gui/widgets` owns the custom widgets.

1. **`WidgetFactory`** maps a property's metadata (`data_type`,
   `quantity_kind`, `suggested_widget_type`, `is_read_only`) to a
   concrete PyQt6 widget.  Measurement properties with a `qudt:QuantityValue`
   range become a `QuantityValueWidget`; object properties fetch their
   range instances via `DomainQueries` and populate a combo or
   multi-select; scalar types fall through to `QLineEdit` / `QSpinBox` /
   `QDateEdit` / `QCheckBox`.  Every build also yields a
   `WidgetBuildReport` (defined in `widget_ledger.py`): per property,
   the widget type the ontology *requested* against the widget type
   and class actually *created*.
2. **`FormManager`** orchestrates end-to-end: asks `OntologyManager`
   for metadata, drives `WidgetFactory`, hands the widget dict to
   `gui.builders.LayoutManager` for grouping and ordering, checks by
   identity that every created widget *landed* in the form, and
   caches `ClassMetadata` (not forms) keyed by class URI.  Cache
   invalidation is `OntologyManager.reload_count`-driven — no
   observer pattern.
3. **`FormDataHandler`** is the per-widget-type value I/O primitive:
   extracts user input into a `dict`, populates a form from a saved
   dict, resets every widget type to its empty state (every compound
   `MeasurementWidget` included), and runs a required-fields
   tripwire before SHACL takes over.

Every form widget these components hand out carries the same nine
plain attributes — the **form-widget contract** defined in
`form_contract.py` (`FORM_WIDGET_CONTRACT`), written by one function
(`attach_form_contract`) and checked by another
(`validate_form_contract`) at the end of both `gui.builders`
`build_form` facades.

SHACL validation is **no longer part of this package.**  `SHACLValidator`,
`ValidationResult`, `ValidationIssue` and `ValidationSeverity` moved to
`dynamat.ontology.validation` — nothing in them needs Qt, and the shapes they
load live under `dynamat/ontology/shapes/`, so the ontology layer owns them.
Import from there:

```python
from dynamat.ontology import SHACLValidator, ValidationSeverity
```

## Ontology Terms Used

Classes:
- `qudt:QuantityValue` — pattern recognised by `WidgetFactory` to mint a `QuantityValueWidget` for any property annotated with that range.

Properties:
- `qudt:hasQuantityKind` — property annotation read by `WidgetFactory` to pre-select the unit family on measurement widgets.
- `dyn:hasUnit` — property annotation read by `WidgetFactory` to pre-select the default unit on measurement widgets.

The `sh:` result and severity vocabulary is documented with the code that reads it, in `src/dynamat/ontology/README.md`.

The module itself does not declare or query any `dyn:` class URIs —
every class URI is supplied by the caller.  Form-annotation
properties (`gui:hasDisplayName`, `gui:hasFormGroup`, etc.) are
consumed by the schema layer upstream, not here.

## Public API

Classes:
- `WidgetFactory` — per-property widget construction with unit/quantity-kind awareness; `get_statistics()` is a spec-shaped view of `last_build`.  Per-build surface (public):
  - `record_build(label="")` — context manager; every `create_widget` / `create_widgets_for_properties` call inside the block adds to one `WidgetBuildReport`, published as `last_build` when the outermost block exits.  A nested `record_build` joins the open build (yields the same report; its label is ignored).  Consumers: `FormManager.create_form` and `CustomizableFormBuilder.build_form`.
  - `last_build` — the most recent build's `WidgetBuildReport`, or `None` before the first build; replaced, never merged.
- `WidgetBuildReport` — one build's requested → created → landed reconciliation: `label`, `records`, `requested_by_type`, `created_by_type`, `mismatches`, `errors`, `population_counts`, `not_landed`, `total_landed`, `has_problems`, `reconcile_landed(form)`, `summary()`, `problem_summary()`, `log_to(logger)`.  Every form returned by `FormManager.create_form` / `CustomizableFormBuilder.build_form` carries its build's report as `form.build_report` (`None` on the error form)
- `WidgetBuildRecord` — frozen per-property record: `property_uri`, `property_name`, `requested_type`, `decision_path`, `created_type`, `created_class`, `is_error`, `message`, `population`, `is_mismatch`
- `FormManager` — class URI → built form carrying `build_report`; metadata cache invalidated against `OntologyManager.reload_count`
- `FormStyle` — layout-style enum (`GROUPED`, `SIMPLE`, `TWO_COLUMN`, `TABBED`) passed through to the builders
- `FormField` — dataclass binding a PyQt widget to its property metadata (URI, label, group, required flag, label widget reference)
- `FormDataHandler` — extract / populate / reset / validate per widget type (see `reset_widget_value` for the full widget-type matrix)
- `FormContractError` — `AttributeError` subclass raised by `validate_form_contract`; its message names the widget class and every missing attribute

The four SHACL types (`SHACLValidator`, `ValidationResult`, `ValidationIssue`, `ValidationSeverity`) are **not** exported here — see `dynamat.ontology.validation`.

Functions:
- `attach_form_contract(widget, *, class_uri, class_metadata, form_style, widgets_created, form_fields, groups_created, widgets_added, build_report) -> None` — the single writer of the form-widget contract; sets all nine attributes (`creation_timestamp = datetime.now()`).  Callers: `FormManager.create_form` (success, layout fallback, error widget), `CustomizableFormBuilder.build_form`, `OntologyFormBuilder._create_error_form`
- `validate_form_contract(widget) -> None` — raises `FormContractError` unless every `FORM_WIDGET_CONTRACT` attribute is present (presence only, not values)
- `is_rule_hidden(widget) -> bool` (module-level in `data_handler`, not re-exported) — whether a form rule explicitly hid a field widget (the explicit hidden state, not on-screen visibility)
- `coerce_qdate(value) -> QDate | None` (module-level in `data_handler`, not re-exported) — the form layer's one date coercion
- `resolve_widget_type(prop) -> tuple[str, str]` — pure helper exposing `WidgetFactory`'s widget-type decision as `(widget_type, decision_path)`; exported so the schema layer can mirror the logic when it needs to know the target widget ahead of construction
- `refresh_catalog_fields(root, ontology_manager) -> int` (module-level in `widget_factory`, not re-exported) — refills every catalog dropdown (`object_combo` / `object_multi_select`: an object property with a `range_class`) on the forms under `root` from the current graph, one query per range class; a selection still present is restored with signals blocked (no rule fires), one whose individual is gone falls back to the first entry with signals on.  Fills with the full range: filters are re-applied by `reapply_filters_on_open_forms` (`gui.dependencies.dependency_manager`).  Caller: `MainWindow._on_ontology_reloaded` (Catalog Editor save / delete)

Constants:
- `FORM_WIDGET_CONTRACT` — `tuple[str, ...]` of the nine form-widget attributes: `form_fields`, `class_uri`, `class_metadata`, `form_style`, `widgets_created`, `widgets_added`, `groups_created`, `build_report`, `creation_timestamp`

Types:
- `PopulationOutcome` — `Literal['success', 'empty', 'failed']`, the instance-query outcome recorded on `object_combo` / `object_multi_select` records

## Usage

```python
from dynamat.ontology import OntologyManager, SHACLValidator
from dynamat.gui.core import FormManager, FormStyle, FormDataHandler

om = OntologyManager()
fm = FormManager(om)

# Build a grouped form for a specimen.
form = fm.create_form("dyn:Specimen", style=FormStyle.GROUPED)

# Per-build debugger signal: requested -> created -> landed.
report = form.build_report
print(report.summary())   # Form dyn:Specimen: requested 52 -> created 52 (unit_value 28, ...) -> landed 52
for record in report.mismatches:
    print(record.property_name, record.requested_type, "->", record.created_type, record.message)

# The same report is the factory's last build; get_statistics() is its JSON view.
assert fm.widget_factory.last_build is report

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

Grouping several factory calls into one build (what `CustomizableFormBuilder` does for its per-group loop):

```python
from dynamat.gui.builders import LayoutManager
from dynamat.gui.core import WidgetFactory

factory = WidgetFactory(om)
meta = om.get_class_metadata_for_form("dyn:Specimen")
widgets = {}
with factory.record_build("dyn:Specimen") as report:
    for prop in meta.properties:
        widgets[prop.uri] = factory.create_widget(prop)  # joins the open build
form = LayoutManager().create_grouped_form(meta.form_groups, widgets)
report.reconcile_landed(form)
print(factory.last_build.summary())  # report is factory.last_build once the block exits
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.ontology.manager.OntologyManager` — supplies `ClassMetadata` / `PropertyMetadata` and the `reload_count` sentinel driving `FormManager` cache invalidation
  - `dynamat.ontology.schema` — the `ClassMetadata` / `PropertyMetadata` dataclasses consumed by every component here
  - `dynamat.ontology.core.NamespaceManager` — `extract_local_name(uri)` for combo-default resolution and validation-issue display
  - `dynamat.ontology.types.InstanceResult` — the `{uri, name, label}` payload `WidgetFactory` consumes from `DomainQueries.get_instances_of_class`
  - `PyQt6.QtWidgets` — widget classes; `rdflib` — RDF terms.  `pyshacl` is **not** a dependency of this package any more; it moved with `SHACLValidator` to `dynamat.ontology.validation`
- **Downstream** (what imports this module):
  - `dynamat.gui.builders.*` — `FormManager`, `FormField` consumed by `ontology_form_builder`, `layout_manager`, `group_builder`, `customizable_form_builder`

  `dynamat.ontology` no longer imports anything from this package.  It used to re-export `SHACLValidator` from here, which inverted the layering and meant every headless ontology consumer loaded PyQt6

## Notes / Gotchas

- **The form-widget contract is flat attributes, enforced at the facades.**  The nine `FORM_WIDGET_CONTRACT` attributes stay plain Python attributes on the returned `QWidget` (no typed container), and consumers — `FormDataHandler`, `DependencyManager`, `SpecimenFormWidget` — read them without `hasattr` guards.  `form_fields` is `dict[str, FormField]`; `class_uri` the class the form was built for; `class_metadata` its `ClassMetadata`; `form_style` the dispatched `FormStyle` (`None` for `CustomizableFormBuilder` forms and error forms); `widgets_created` the factory's widget count; `widgets_added` the fields wired into the layout; `groups_created` the non-empty groups rendered; `build_report` the build's `WidgetBuildReport` (`None` on error forms); `creation_timestamp` the `datetime` at which `attach_form_contract` ran.  `OntologyFormBuilder.build_form` and `CustomizableFormBuilder.build_form` call `validate_form_contract` outside their error-converting `try`, so a miss raises `FormContractError` to the caller rather than turning into an error form.  `form_contract.py` has no runtime imports from the package, so `data_handler.py` (which `form_manager.py` imports) could import it without a cycle — a contract defined in `form_manager.py` could not be.
- **`FormDataHandler` reads `form_widget.form_fields` directly.**  Its four form-level methods (`extract_form_data`, `populate_form_data`, `validate_form_data`, `get_form_summary`) no longer `hasattr`-guard the attribute.  A non-form widget (e.g. `None` before a page builds its form) still gets the old return value — `{}`, `False`, a `"form"` error entry, an `"error"` summary key — through each method's existing outer `except`, now with an `ERROR` log naming the `AttributeError`.

- **Cache invalidation is sentinel-driven, not observer-based.**  `FormManager._metadata_cache` snapshots `OntologyManager.reload_count` on write and re-checks on read; when the live count moves ahead, the cache is cleared lazily.  Added in commit `863cbef` to replace stale cached forms after `reload_ontology()` without listener plumbing; the form-widget cache it originally guarded has since been removed, so only `ClassMetadata` is cached.
- **The ledger types live in `widget_ledger.py`, apart from the factory.**  `WidgetBuildRecord` / `WidgetBuildReport` / `PopulationOutcome` moved out of `widget_factory.py` (which had grown to ~1,400 lines) into `widget_ledger.py`.  The dependency is one-way — the factory imports the ledger, never the reverse (pinned by `tests/gui/core/test_widget_ledger.py`) — and the ledger has no runtime Qt dependency (`QWidget` is a type-hint-only import), so records and reports can be built and inspected without a `QApplication`.  Importing it through the `dynamat.gui.core` package still loads PyQt6, because the package `__init__` imports the factory.  The `get_statistics()` TypedDicts stay in `widget_factory.py`: `get_statistics()` is their only producer and their `configuration` section describes the factory, not a build.
- **Widget diagnostics are per build, not per session.**  Each `create_widgets_for_properties` call, top-level `create_widget` call, or `record_build()` block produces a fresh `WidgetBuildReport` that replaces `WidgetFactory.last_build`; nothing accumulates across forms (the former session-cumulative counters and `get_widget_type_coverage()` were removed).  `FormManager.create_form` and `CustomizableFormBuilder.build_form` run the landed check, attach the report as `form.build_report`, and log one `INFO` line per build — `Form dyn:Specimen: requested 52 -> created 52 (unit_value 28, object_combo 13, ...) -> landed 52` — plus one `WARNING` naming any property whose created type differs from the requested one, that fell back to an error label, whose instance query failed, or that did not land.  Arrows are ASCII so the line survives a cp1252 Windows console.
- **The empty-layout fallback is triggered by an identity check.**  `create_form` falls back to a flat `QFormLayout` only when *none* of the created widgets is a descendant of the returned form (`QWidget.isAncestorOf`).  The class-inventory count it replaced (`_count_widgets_in_form`) also counted sub-widgets of compound widgets (a 52-field Specimen form scored 163) and scored label-only / multi-select-only forms as empty.
- **A `unit_value` that cannot be built degrades visibly.**  `_create_quantity_value_widget` raises when the property has no compatible units or the widget fails to construct; the factory then builds a double spin box and records the `unit_value -> double_spinbox` mismatch, instead of degrading silently inside the creator.
- **`validate_form_data` is a required-fields tripwire, not a validator.**  All cross-field / type / range / pattern rules belong in SHACL shapes and land at the write-path save gate.  The tripwire exists so the form can block obviously-incomplete submissions before building an RDF graph.  A field the form rules hid is skipped (decided 2026-10-09): it is never saved, so it cannot be required; the test is the widget's explicit hidden state (`is_rule_hidden`), so a form not on screen yet is still checked.
- **`extract_form_data` excludes hidden and placeholder-valued widgets.**  A field hidden by the dependency manager contributes no entry to the dict; a combo showing `"(Select…)"` or an empty string produces no entry either.  Callers must treat the absence of a key as "not set", not "empty".  With `ignore_visibility=True` (a form on an inactive tab or a wizard page not shown yet, where no widget `isVisible()`) every field is read except one a rule hid: `is_rule_hidden(widget)` is the explicit hidden state (`isHidden()` plus Qt's `WA_WState_ExplicitShowHide`), which only `DependencyManager` sets on a field widget.  The calibration Training Config page relies on both halves: it reads before it is shown, and the save gate rejects a run holding the campaign fields `gui:calibration_c002` hides in single-seed mode (decided 2026-10-09; the read used to include them).
- **A measurement field opens on its `gui:hasDefaultValue` (2026-10-19).**  `WidgetFactory._create_quantity_value_widget` sets the default (in the property's default unit, as `form_defaults.typed_default` types it for the headless services); until then no form-built measurement field carried one.  The SHPB analysis settings `dyn:hasPulsePoints`, `dyn:hasFrontThreshold` and `dyn:hasSegmentPoints` became unitless measurement fields that day (operator value pairs, `mechanical/shpb/io/operator_values.py`) and keep their defaults (15000, 0.08, 25000).
- **A spinbox zero is a value once something set it (2026-10-16).**  A plain `QSpinBox` / `QDoubleSpinBox` has no blank state, so a zero at its minimum reads as "not filled" only while nothing set it: `is_value_set(widget)` (a Qt dynamic property, as `is_rule_hidden` is the widget's explicit state).  `mark_value_set` marks it: `WidgetFactory` for a field with a `gui:hasDefaultValue` (the default is a value, 0 included), `FormDataHandler.set_widget_value` (a loaded record, a template), `dependencies.widget_values.set_widget_value` (a rule), and `track_operator_edits` (a change while the widget has focus); `reset_widget_value` and `widget_values.reset_widget_to_default` clear it.  A zero off the minimum (a negative `dyn:hasMinValue`) was always a value; measurement widgets keep the minimum-only rule.  Until 2026-10-16 every zero at the minimum was dropped: the SHPB wizard never wrote the zero-default `dyn:hasRampMatchWeight` / `dyn:hasInitialLinearityWeight` / `dyn:hasSegmentSignTolerance`, an operator's `dyn:hasFBCWeight` 0 was searched as the legacy 0.35, and re-saving any record dropped its stored zeros.  What changed per form: the seven zero-default fields (`dyn:AlignmentParams` x2, `dyn:SegmentationParams` x1, `dyn:PINNHyperparameterConfig` `hasConstitutiveMomentum` / `hasOn|OffTrajectoryResampleInterval`, `dyn:SimplifiedFitHyperparameterConfig` `hasResampleSeed`) are now read back (their consumers' own defaults are the same 0); a zero a record or the operator set on any form is kept.  The lattice design writer's hkl / origin-offset zero backfill (`geometry_design_writer`) still covers untouched fields.
- **One date coercion.**  `coerce_qdate` (ISO string, `date`, `datetime`, `QDate` -> `QDate` or `None`) backs `FormDataHandler`'s date loading and `dependencies.widget_values.set_widget_value`'s `QDateEdit` branch, through which a batch's `dyn:hasManufacturedDate` is populated onto the specimen form.
- **`reset_widget_value` (not `set_widget_value(widget, "")`) is the correct reset primitive.**  The text-only approach silently failed on numeric / boolean / date widgets and is retired.  `FormManager.clear_form` delegates here.  Added in commit `d3f17b1`.
- **`QuantityValueWidget.setReadOnly(bool)` cascades to sub-widgets.**  Spinbox + uncertainty go to `setReadOnly`; unit combo goes to `setEnabled(False)`.  `WidgetFactory._apply_common_properties` picks it up via the generic `hasattr(widget, 'setReadOnly')` branch.  Added in commit `02be5bc`.
- **`FormDataHandler` dispatches measurement widgets on the family base.**  `_is_measurement_widget` (any `MeasurementWidget`: point value, provenanced point value, bounds corridor) routes `get_widget_value` to `getData()`, `reset_widget_value` to `clear()`, and a dict write in `set_widget_value` to `setData()`; it must run before the compound-widget fallback, which would read only the first child spinbox.  `_is_quantity_value_widget` survives only for the one point-only path, a bare-scalar write (`setValue`); a scalar written to a corridor returns `False`.  The separate `_is_bounds_widget` probe and `_extract_quantity_value_widget_value` are gone.
- **QListWidget reset removes load-time-injected items.**  `_set_list_widget_value` falls back to injecting a `QListWidgetItem` when a loaded value (e.g. `dyn:hasSHPBCompressionTest` / `dyn:hasModel`) refers to an instance not in the widget's catalog-populated set.  Injected items are tagged with `_INJECTED_ITEM_ROLE` (`Qt.ItemDataRole.UserRole + 1`); `reset_widget_value` strips them on reset so the previous specimen's test / model links don't leak onto the next form.  Catalog items survive the reset.  Added 2026-05-24 — without it, "New specimen" left the loaded specimen's test files visible on the list.
- **`WidgetFactory(provenance_enabled=False)` is the default; only `IndividualManagerWidget` opts in.**  QV properties annotated `gui:requiresProvenance true` (catalog Material / StrainGauge / etc.) render as the cousin `ProvenancedQuantityValueWidget` (with `dc:source` combo + citation + contributor row) only when the factory was constructed with `provenance_enabled=True`.  Every other form (Specimen, tests, lattice) gets plain `QuantityValueWidget` for the same properties — the catalog editor authors values, other forms reference them.  Flag threads through `OntologyFormBuilder(..., provenance_enabled=...)` → `FormManager(..., provenance_enabled=...)` → `WidgetFactory(..., provenance_enabled=...)`.  Added 2026-05-24.  The factory also sets the cousin's role combo from `PropertyMetadata.value_role_order` / `value_role` / `value_role_literature` (`setRoleChoices`), so a catalog value is saved as `dyn:SpecifiedValue`, `dyn:MeasuredValue` or `dyn:DeterminedValue` by the user's pick (the plain widget leaves the role to the writer).
- **`LayoutManager` is imported lazily inside `FormManager.__init__`.**  `gui.builders` depends on `gui.core` at module load; the lazy import at construction time avoids the cycle.  Every other `gui.builders` reach into `gui.core` is resolved at import time without issue.
- **SHACL validation lives in `dynamat.ontology.validation`, not here.**  It moved out of `gui/core/form_validator.py` because nothing in it needs Qt and the shapes it loads are ontology assets; `ontology/__init__` re-exporting it from the GUI was a layering inversion that forced PyQt6 into every headless import.  Shape loading is still eager — constructing `SHACLValidator` reads every `*_shapes.ttl` under `dynamat/ontology/shapes/` once — so reuse one validator per session.  No save path uses `SHACLValidator` any more: form saves validate through `gui.parsers.rdf_core.validate_graph` on the `InputContract` engine (see `src/dynamat/ontology/README.md`, *Two SHACL engines*).

## See Also

- `src/dynamat/gui/parsers/README.md` — sibling package providing the write side (`InstanceWriter` / `IndividualWriter` / `rdf_core`); its save gate `rdf_core.validate_graph` runs `InputContract` from `dynamat.ontology`
- `src/dynamat/gui/builders/` — layout composition layer that consumes `FormManager` + `FormField` (README pending pass refresh)
- `src/dynamat/gui/dependencies/` — inter-field reactivity; consumes `FormDataHandler` for hide / show
- `src/dynamat/gui/widgets/` — custom widgets used by `WidgetFactory` (notably `QuantityValueWidget`)
- `src/dynamat/ontology/schema/README.md` — upstream producer of `ClassMetadata` / `PropertyMetadata`
- `docs/DOCUMENTATION_STANDARDS.md` — NumPy-style docstring + README conventions applied here
