# GUI Builders

Form-building orchestration for ontology-driven PyQt6 forms — facades, layout composition, per-group renderers.

## Role in the Platform

Composition layer that sits on top of `gui/core` and assembles a fully populated form from class metadata.  A consumer holds one `OntologyFormBuilder` (or `CustomizableFormBuilder` when individual groups need bespoke rendering), calls `build_form(class_uri)`, and receives a PyQt6 widget carrying the nine-attribute form-widget contract (`form_fields` / `class_uri` / `class_metadata` / `form_style` / `widgets_created` / `widgets_added` / `groups_created` / `build_report` / `creation_timestamp`), which both facades check before returning.  This package owns layout composition only — widget construction, value I/O, and SHACL validation live in the sibling `gui/core`, inter-field reactivity lives in `gui/dependencies`, and custom widgets live in `gui/widgets`.

1. **`OntologyFormBuilder`** is the default facade.  Wraps `FormManager` for widget creation and optionally a `DependencyManager` for constraint-driven reactivity, exposes one `build_form(class_uri)` entry point, and tracks per-class build/error counters surfaced via `get_statistics()` / `get_form_statistics()` / `analyze_form_complexity()`.  Build failures never propagate to the caller — they surface through four channels (logged traceback, `_form_errors` counter, embedded red error widget, internal exception).  The one exception is a form-widget contract miss, a programming error that raises `FormContractError` (see Notes).
2. **`CustomizableFormBuilder`** subclasses `OntologyFormBuilder` and swaps the single-shot `FormManager.create_form` call for a per-group dispatch loop.  Consumers register `GroupBuilder` instances keyed by `gui:hasFormGroup` annotation value; the loop dispatches each group to its registered builder or falls back to `DefaultGroupBuilder`.  Adds three affordances on top of the parent: per-group renderer registration, `include_groups` / `exclude_groups` filters at form-build time, and a `use_scroll_area` toggle for nesting inside an outer scroll context.
3. **`LayoutManager`** consumes `FormManager`'s widget dict and lays it out into one of four containers — grouped `QGroupBox` (default), tabbed `QTabWidget`, two-column, or a single fallback group called *Properties*.  Every entry point — including the error-label fallback — attaches the same three layout-owned attributes (`form_fields` / `groups_created` / `widgets_added`) so callers never need to guard with `hasattr`.  Also hosts the package-internal formatter helpers (`format_group_name`, `sort_properties_by_display_order`, `build_field_label_text`, etc.) shared with `DefaultGroupBuilder` and `CustomizableFormBuilder` so all three layers render identically.
4. **`GroupBuilder` + `DefaultGroupBuilder`** define the per-group rendering contract used by `CustomizableFormBuilder`.  Subclasses own a single group container (typically `QGroupBox` + `QFormLayout`), construct widgets via the shared `WidgetFactory`, and return `(group_widget, form_fields_dict)`.  The consuming `CustomizableFormBuilder._build_grouped_form` merges per-group dicts and attaches the merged result to the top-level form widget — implementations MUST NOT attach `form_fields` themselves.

## Ontology Terms Used

Properties:
- `gui:hasFormGroup` — annotation read by `CustomizableFormBuilder._build_grouped_form` when dispatching groups to registered renderers; the `group_name` argument passed to `GroupBuilder.build_group` is the value of this annotation as surfaced by the schema layer.

Patterns:
- **Form-widget contract** — every widget returned from `build_form`, including the error form, carries the nine attributes named by `FORM_WIDGET_CONTRACT` in `dynamat.gui.core.form_contract`.  `attach_form_contract` is the single writer (used by `FormManager`, `CustomizableFormBuilder.build_form` and `OntologyFormBuilder._create_error_form`); `validate_form_contract` is the check both facades run.  `LayoutManager`'s four entry points and `CustomizableFormBuilder._build_grouped_form` set only the three layout-owned attributes, which the writer's callers pass through.

The module itself does not declare or query any `dyn:` class URIs — every class URI is supplied by the caller (representative values include `dyn:Specimen`, `dyn:SHPBTestingConfiguration`, `dyn:Material` from the `gui/widgets/*` consumers).  Property-level form annotations (`gui:hasDisplayName`, `gui:hasGroupOrder`, `gui:hasDisplayOrder`) are consumed by the schema layer upstream and reach this layer pre-resolved as `PropertyMetadata` fields.

## Public API

Classes:
- `OntologyFormBuilder` — default facade; one `build_form(class_uri)` entry point with always-on per-class build/error counters and optional constraint-driven dependency wiring
- `CustomizableFormBuilder` — subclass of `OntologyFormBuilder` adding per-group renderer registration (`register_group_builder` / `unregister_group_builder`), group filtering (`include_groups` / `exclude_groups`), and a scroll-area toggle on `build_form`
- `LayoutManager` — composes a `{group: [PropertyMetadata]}` mapping plus a `{property_uri: QWidget}` mapping into a fully laid-out form via one of four `create_*_form` entry points
- `GroupBuilder` — abstract base class for per-group rendering; subclasses own a single group container and return `(QWidget, dict[str, FormField])`
- `DefaultGroupBuilder` — concrete `QGroupBox` + `QFormLayout` implementation used as the fallback when no custom builder is registered

The six module-level helpers in `layout_manager` (`format_group_name`, `format_property_name`, `sort_properties_by_display_order`, `get_group_display_order`, `build_field_label_text`, `make_error_label`) are intentionally **not** part of `__all__`.  They are package-internal sharing surface for `DefaultGroupBuilder` and `CustomizableFormBuilder`, not stable public API.  `get_group_display_order` is a thin delegate to `dynamat.ontology.schema.metadata.order_form_groups`, which owns the ordering rule.

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.builders import (
    OntologyFormBuilder, CustomizableFormBuilder,
    GroupBuilder, DefaultGroupBuilder,
)

om = OntologyManager()

# --- Default facade: standard QGroupBox-per-group rendering --------------
builder = OntologyFormBuilder(om)
form = builder.build_form("dyn:Specimen")
# All nine contract attributes are attached (form.form_fields, form.class_uri,
# form.build_report, ...); build_form raises FormContractError if one is missing.

# Form data round-trip (delegates to FormDataHandler in gui.core).
# set_form_data loads in loading mode and ends with one full rule pass, so
# the result does not depend on the order of data's keys.
data = builder.get_form_data(form)
builder.set_form_data(form, data)

# Required-fields tripwire before SHACL takes over at the write path
errors = builder.validate_form(form)

# Build counters / error counters / per-class telemetry
stats = builder.get_statistics()              # dict with execution + health
profile = builder.analyze_form_complexity("dyn:Specimen")  # FormComplexity TypedDict


# --- Custom per-group rendering for one wizard page ----------------------
class EquipmentPropertiesGroupBuilder(GroupBuilder):
    """Custom group: ontology-driven fields PLUS an intermediate display."""

    def build_group(self, group_name, properties, parent=None):
        # 1. Build the standard QGroupBox half via the helper
        widgets = self.create_widgets_for_group(properties)
        # 2. Compose the container, populate the FormField dict ...
        # 3. Return (container_widget, form_fields_dict) — DO NOT attach
        #    form_fields onto the container; CustomizableFormBuilder does that
        #    at the top-level form widget after merging across groups.
        ...

custom = CustomizableFormBuilder(om)
custom.register_group_builder(
    "EquipmentConfiguration",                           # gui:hasFormGroup value
    EquipmentPropertiesGroupBuilder(custom.widget_factory),
)
form = custom.build_form(
    "dyn:SHPBTestingConfiguration",
    exclude_groups={"AdvancedDiagnostics"},
    use_scroll_area=False,                              # already in an outer scroll
)
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config.Config` — supplies the default `constraints/` directory probed by `OntologyFormBuilder._has_default_constraints`
  - `dynamat.ontology.OntologyManager`, `ClassMetadata`, `PropertyMetadata` — class-metadata source consumed by every facade and renderer
  - `dynamat.gui.core.FormManager` — widget creation engine wrapped by `OntologyFormBuilder`
  - `dynamat.gui.core.attach_form_contract` / `validate_form_contract` — the form-widget contract writer and check (from `gui/core/form_contract.py`)
  - `dynamat.gui.core.FormField` — dataclass returned by every `GroupBuilder.build_group` and `LayoutManager` entry point
  - `dynamat.gui.core.widget_factory.WidgetFactory` — per-property widget construction; `GroupBuilder.create_widgets_for_group` delegates to it
  - `dynamat.gui.dependencies.dependency_manager.DependencyManager` — lazy-imported inside `OntologyFormBuilder._init_dependency_manager` to break the `gui.builders` ↔ `gui.dependencies` cycle
  - `PyQt6.QtWidgets` — `QGroupBox`, `QFormLayout`, `QTabWidget`, `QScrollArea`, `QVBoxLayout`, `QLabel`, `QWidget`
- **Downstream** (what imports this module):
  - `dynamat.gui` (package `__init__`) — re-exports `OntologyFormBuilder` / `LayoutManager`
  - `dynamat.gui.widgets.forms.specimen_form` — uses `OntologyFormBuilder` for the specimen-form pane
  - `dynamat.gui.widgets.forms.individual_manager` — uses `OntologyFormBuilder` for catalog-individual editing
  - `dynamat.gui.widgets.analysis.shpb.pages.*` — five SHPB wizard pages (`segmentation`, `pulse_detection`, `alignment`, `equipment`, `export`) each instantiate `CustomizableFormBuilder` despite registering zero custom group builders today (see Notes)
  - `dynamat.gui.widgets.analysis.strength_model_calibration.pages.training_config_page` — PINN training configuration page; instantiates two `CustomizableFormBuilder`s (one per training-mode subform)
  - `dynamat.gui.core.form_manager` — lazy reverse-dependency: `FormManager.__init__` and `FormManager._create_fallback_form` lazily import `LayoutManager` and `build_field_label_text` to avoid the load-order cycle

## Notes / Gotchas

- **The nine-attribute form-widget contract is the public API surface, and it is enforced.**  Every widget returned by `build_form` (success path), the error form (`_create_error_form`), and the layout fallback (`FormManager._create_fallback_form`) carries `form_fields` / `class_uri` / `class_metadata` / `form_style` / `widgets_created` / `widgets_added` / `groups_created` / `build_report` / `creation_timestamp`, all written by `attach_form_contract`.  `build_report` is the per-build `WidgetBuildReport` (`None` on error forms); `creation_timestamp` is the `datetime` the writer ran.  Both facades call `validate_form_contract` on the widget they are about to return, outside their error-converting `try`, so a missing attribute raises `FormContractError` (an `AttributeError` subclass naming every missing attribute) instead of turning into an error form — a miss is a programming error.  Downstream callers read the attributes without `hasattr` guards.  The error form carries the caller's `class_uri`, empty `form_fields`, `None` metadata / style / report, and zero counts.  `CustomizableFormBuilder` always sets `form_style = None` because dispatch is per-group, not `FormStyle`-driven.
- **Group ordering is decided on the metadata side; a group whose properties lack `group_order` raises a named `TypeError`.**  `get_group_display_order` delegates to `order_form_groups` in `ontology/schema/metadata.py` — the same function behind `ClassMetadata.get_ordered_groups()` — so the layout layer and the metadata cannot disagree on order.  It kept its `form_groups`-dict signature because `LayoutManager` and `CustomizableFormBuilder` hold only that mapping (tabbed and two-column forms recurse on sub-mappings).  Groups sort by the minimum `group_order` of their properties, empty groups last, ties alphabetical; if any property of a non-empty group has `group_order=None` (no `gui:hasGroupOrder`) it raises `TypeError("Cannot order form group 'X': 2 of its 2 properties have no gui:hasGroupOrder (group_order is None): hasA, hasB")` instead of the opaque `min()` / sort failure it used to surface.  Properties from the schema layer never reach it that way — `GUISchemaBuilder` checks `gui:hasGroupOrder` at the source (see `ontology/schema/README.md`) — so the error means hand-built `PropertyMetadata`.
- **Both facades attach `build_report`.**  Successful builds also carry `build_report`, the per-build requested → created → landed `WidgetBuildReport` from `gui/core` (see its README): `OntologyFormBuilder` gets it from `FormManager.create_form`; `CustomizableFormBuilder.build_form` wraps its group loop in `WidgetFactory.record_build(class_uri)`, so every widget a group builder obtains from the shared factory joins one report, then runs the landed check against the finished form and logs the same one-line summary.  On that path `widgets_created` is the report's widget count and `widgets_added` the number of returned `FormField` entries; widgets a custom `GroupBuilder` constructs without the factory are outside the report.  Error forms carry `build_report = None`.
- **`CustomizableFormBuilder` inherits from `OntologyFormBuilder`** as of commit `d47d977`; the prior standalone implementation was merged into a facade subclass.  Build telemetry, dependency wiring, error-form fallback, loading mode, `set_form_data` loading-mode wrapping (with its closing full rule pass), and the form-data round-trip surface (`get_form_data` / `set_form_data` / `validate_form` / `clear_form` / `is_form_modified`) are all inherited unchanged.  The override is `build_form` (per-group dispatch loop replaces the single-shot `FormManager.create_form` call) plus the three new affordances.
- **No Qt signals.**  `OntologyFormBuilder` was a `QObject` with `form_created` / `form_error` signals through commit `12cb967`; both were dropped (zero subscribers anywhere in src/, tests/, tools/, notebooks/) and the class is now a plain Python class.  Build failures still surface through four channels — logged traceback, `_form_errors` counter (see `get_statistics()`), embedded red error widget, internal exception — only the unused signal-broadcast channel was removed.
- **`register_group_builder` has no in-tree consumers as of 2026-04-24.**  Every SHPB page and the PINN training-config page constructs a `CustomizableFormBuilder` but never registers a custom renderer, so all groups currently render via `DefaultGroupBuilder` exactly as `OntologyFormBuilder` would have.  The hooks remain as a forward-looking extension point; if no consumer materialises by the next `gui/builders` audit, switching those pages back to `OntologyFormBuilder` would let `CustomizableFormBuilder` retire entirely.
- **`LayoutManager` is imported lazily inside `FormManager`.**  `gui.builders` depends on `gui.core` at module load; the lazy import inside `FormManager.__init__` (and a second lazy import for the `build_field_label_text` helper inside `FormManager._create_fallback_form`) keeps both packages loadable.  The two reverse-dependency sites use the long-path `..builders.layout_manager import build_field_label_text` form because that helper is package-internal and intentionally not in `__all__`.
- **Activity forms inherit two groups that some pages must drop with `exclude_groups`.**  `dyn:Activity` declares `dyn:performedOn` (group `Identification`) and `dyn:hasUser` (group `UserSelection`), so every activity subclass inherits both.  The SHPB equipment page excludes `UserSelection` (the user is injected from the main window).  On the calibration activities (`dyn:CalibrationActivity` and its JC / ZA / ensemble subclasses), `dyn:ModelGenerationActivity` and `dyn:SHPBSimulationActivity` the `Identification` group must stay hidden (user decision 2026-09-23): none of those runs is performed on one specimen through `dyn:performedOn`.  `UserSelection` applies to them since review finding H8 (2026-09-30): `dyn:hasUser` is the one operator predicate, `dyn:ActivityShape` requires it on every activity, and their writers record the current user as `dyn:hasUser` and `dyn:hasCreatedBy` (model generation and simulation used `dyn:hasOperator` before).  No page builds a form for these classes today; any future page that does passes `exclude_groups={"Identification"}`, the idiom `equipment_page.py` uses.  The intent is also recorded on each base class's `rdfs:comment`.
- **`GroupBuilder` ownership rule**: subclasses own the group container only.  They MUST NOT attach `form_fields` / `groups_created` / `widgets_added` to their returned widget — those attributes belong on the top-level form widget that the consuming `CustomizableFormBuilder._build_grouped_form` builds after merging per-group dicts.  Violating this rule causes the top-level form's contract to silently shadow the per-group container's same-named attribute.

## See Also

- `src/dynamat/gui/core/README.md` — sibling package providing `WidgetFactory`, `FormManager`, `FormField`, `FormDataHandler`, and `SHACLValidator`; this package's facades wrap `FormManager` and consume `FormField`
- `src/dynamat/gui/parsers/README.md` — write-side counterpart; `InstanceWriter` / `IndividualWriter` consume the form-data dicts produced by `OntologyFormBuilder.get_form_data`
- `src/dynamat/gui/dependencies/` — optional constraint-driven reactivity layer attached by `OntologyFormBuilder._init_dependency_manager`
- `src/dynamat/gui/widgets/shpb/pages/README.md` — SHPB wizard pages; primary downstream consumer of `CustomizableFormBuilder`
- `src/dynamat/ontology/schema/README.md` — upstream producer of the `ClassMetadata` / `PropertyMetadata` consumed here, including the `gui:hasFormGroup` annotation surfacing
- `docs/DOCUMENTATION_STANDARDS.md` — NumPy-style docstring + README conventions applied here
