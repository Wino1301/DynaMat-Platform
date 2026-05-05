# GUI Builders

Form-building orchestration for ontology-driven PyQt6 forms — facades, layout composition, per-group renderers.

## Role in the Platform

Composition layer that sits on top of `gui/core` and assembles a fully populated form from class metadata.  A consumer holds one `OntologyFormBuilder` (or `CustomizableFormBuilder` when individual groups need bespoke rendering), calls `build_form(class_uri)`, and receives a PyQt6 widget with the standard 8-attribute contract attached (`form_fields` / `class_uri` / `class_metadata` / `form_style` / `layout_style` / `widgets_created` / `widgets_added` / `groups_created`).  This package owns layout composition only — widget construction, value I/O, and SHACL validation live in the sibling `gui/core`, inter-field reactivity lives in `gui/dependencies`, and custom widgets live in `gui/widgets`.

1. **`OntologyFormBuilder`** is the default facade.  Wraps `FormManager` for widget creation and optionally a `DependencyManager` for constraint-driven reactivity, exposes one `build_form(class_uri)` entry point, and tracks per-class build/error counters surfaced via `get_statistics()` / `get_form_statistics()` / `analyze_form_complexity()`.  Build failures never propagate to the caller — they surface through four channels (logged traceback, `_form_errors` counter, embedded red error widget, internal exception).
2. **`CustomizableFormBuilder`** subclasses `OntologyFormBuilder` and swaps the single-shot `FormManager.create_form` call for a per-group dispatch loop.  Consumers register `GroupBuilder` instances keyed by `gui:hasFormGroup` annotation value; the loop dispatches each group to its registered builder or falls back to `DefaultGroupBuilder`.  Adds three affordances on top of the parent: per-group renderer registration, `include_groups` / `exclude_groups` filters at form-build time, and a `use_scroll_area` toggle for nesting inside an outer scroll context.
3. **`LayoutManager`** consumes `FormManager`'s widget dict and lays it out into one of four containers — grouped `QGroupBox` (default), tabbed `QTabWidget`, two-column, or a single fallback group called *Properties*.  Every entry point — including the error-label fallback — attaches the same three layout-owned attributes (`form_fields` / `groups_created` / `widgets_added`) so callers never need to guard with `hasattr`.  Also hosts the package-internal formatter helpers (`format_group_name`, `sort_properties_by_display_order`, `build_field_label_text`, etc.) shared with `DefaultGroupBuilder` and `CustomizableFormBuilder` so all three layers render identically.
4. **`GroupBuilder` + `DefaultGroupBuilder`** define the per-group rendering contract used by `CustomizableFormBuilder`.  Subclasses own a single group container (typically `QGroupBox` + `QFormLayout`), construct widgets via the shared `WidgetFactory`, and return `(group_widget, form_fields_dict)`.  The consuming `CustomizableFormBuilder._build_grouped_form` merges per-group dicts and attaches the merged result to the top-level form widget — implementations MUST NOT attach `form_fields` themselves.

## Ontology Terms Used

Properties:
- `gui:hasFormGroup` — annotation read by `CustomizableFormBuilder._build_grouped_form` when dispatching groups to registered renderers; the `group_name` argument passed to `GroupBuilder.build_group` is the value of this annotation as surfaced by the schema layer.

Patterns:
- Standard **8-attribute form-widget contract** (`form_fields` / `class_uri` / `class_metadata` / `form_style` / `layout_style` / `widgets_created` / `widgets_added` / `groups_created`) — every widget returned from `build_form`, including the error-form fallback, carries this attribute set.  See `FormManager._attach_form_attributes` for the canonical writer; this package's two facades and `LayoutManager`'s four entry points all conform.

The module itself does not declare or query any `dyn:` class URIs — every class URI is supplied by the caller (representative values include `dyn:Specimen`, `dyn:SHPBTestingConfiguration`, `dyn:Material` from the `gui/widgets/*` consumers).  Property-level form annotations (`gui:hasDisplayName`, `gui:hasGroupOrder`, `gui:hasDisplayOrder`) are consumed by the schema layer upstream and reach this layer pre-resolved as `PropertyMetadata` fields.

## Public API

Classes:
- `OntologyFormBuilder` — default facade; one `build_form(class_uri)` entry point with always-on per-class build/error counters and optional constraint-driven dependency wiring
- `CustomizableFormBuilder` — subclass of `OntologyFormBuilder` adding per-group renderer registration (`register_group_builder` / `unregister_group_builder`), group filtering (`include_groups` / `exclude_groups`), and a scroll-area toggle on `build_form`
- `LayoutManager` — composes a `{group: [PropertyMetadata]}` mapping plus a `{property_uri: QWidget}` mapping into a fully laid-out form via one of four `create_*_form` entry points
- `LayoutStyle` — tracking-tag enum (`GROUPED_FORM`, `TABBED_FORM`, `SINGLE_COLUMN`, `TWO_COLUMN`, `GRID_LAYOUT`); the dispatch enum used by `FormManager` is `FormStyle` in `gui.core`
- `GroupBuilder` — abstract base class for per-group rendering; subclasses own a single group container and return `(QWidget, dict[str, FormField])`
- `DefaultGroupBuilder` — concrete `QGroupBox` + `QFormLayout` implementation used as the fallback when no custom builder is registered

The six module-level helpers in `layout_manager` (`format_group_name`, `format_property_name`, `sort_properties_by_display_order`, `get_group_display_order`, `build_field_label_text`, `make_error_label`) are intentionally **not** part of `__all__`.  They are package-internal sharing surface for `DefaultGroupBuilder` and `CustomizableFormBuilder`, not stable public API.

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
# form.form_fields, form.class_uri, form.groups_created, ... all attached

# Form data round-trip (delegates to FormDataHandler in gui.core)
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
  - `dynamat.gui.core.FormField` — dataclass returned by every `GroupBuilder.build_group` and `LayoutManager` entry point
  - `dynamat.gui.core.widget_factory.WidgetFactory` — per-property widget construction; `GroupBuilder.create_widgets_for_group` delegates to it
  - `dynamat.gui.dependencies.dependency_manager.DependencyManager` — lazy-imported inside `OntologyFormBuilder._init_dependency_manager` to break the `gui.builders` ↔ `gui.dependencies` cycle
  - `PyQt6.QtWidgets` — `QGroupBox`, `QFormLayout`, `QTabWidget`, `QScrollArea`, `QVBoxLayout`, `QLabel`, `QWidget`
- **Downstream** (what imports this module):
  - `dynamat.gui` (package `__init__`) — re-exports `OntologyFormBuilder` / `LayoutManager` / `LayoutStyle`
  - `dynamat.gui.widgets.forms.specimen_form` — uses `OntologyFormBuilder` + `LayoutStyle` for the specimen-form pane
  - `dynamat.gui.widgets.forms.individual_manager` — uses `OntologyFormBuilder` for catalog-individual editing
  - `dynamat.gui.widgets.analysis.shpb.pages.*` — six SHPB wizard pages (`segmentation`, `pulse_detection`, `alignment`, `tukey_window`, `equipment`, `export`) each instantiate `CustomizableFormBuilder` despite registering zero custom group builders today (see Notes)
  - `dynamat.gui.widgets.analysis.strength_model_calibration.pages.training_config_page` — JC-PINN training configuration page; instantiates two `CustomizableFormBuilder`s (one per training-mode subform)
  - `dynamat.gui.core.form_manager` — lazy reverse-dependency: `FormManager.__init__` and `FormManager._create_fallback_form` lazily import `LayoutManager` and `build_field_label_text` to avoid the load-order cycle

## Notes / Gotchas

- **Form-widget 8-attribute contract is the public API surface.**  Every widget returned by `build_form` (success path), the error-form fallback (`_create_error_form`), and the layout-fallback (`_create_fallback_form`) carries `form_fields` / `class_uri` / `class_metadata` / `form_style` / `layout_style` / `widgets_created` / `widgets_added` / `groups_created`.  Downstream callers can rely on attribute presence without `hasattr` guards (commit `4a6da26`).  `CustomizableFormBuilder` always sets `form_style = layout_style = None` because dispatch is per-group, not `FormStyle`-driven.
- **`CustomizableFormBuilder` inherits from `OntologyFormBuilder`** as of commit `d47d977`; the prior standalone implementation was merged into a facade subclass.  Build telemetry, dependency wiring, error-form fallback, loading mode, `set_form_data` loading-mode wrapping, and the form-data round-trip surface (`get_form_data` / `set_form_data` / `validate_form` / `clear_form` / `is_form_modified`) are all inherited unchanged.  The override is `build_form` (per-group dispatch loop replaces the single-shot `FormManager.create_form` call) plus the three new affordances.
- **`LayoutStyle` ≠ `FormStyle`.**  `LayoutStyle` (here) is a tracking-tag enum kept on form widgets for telemetry.  The enum `FormManager` actually dispatches against is `FormStyle` in `gui.core`.  Dual-enum consolidation is queued separately; consumers today should pass `FormStyle` to `FormManager` and treat `LayoutStyle` as a read-only tag on the returned form widget.
- **No Qt signals.**  `OntologyFormBuilder` was a `QObject` with `form_created` / `form_error` signals through commit `12cb967`; both were dropped (zero subscribers anywhere in src/, tests/, tools/, notebooks/) and the class is now a plain Python class.  Build failures still surface through four channels — logged traceback, `_form_errors` counter (see `get_statistics()`), embedded red error widget, internal exception — only the unused signal-broadcast channel was removed.
- **`register_group_builder` has no in-tree consumers as of 2026-04-24.**  Every SHPB page and the JC-PINN training-config page constructs a `CustomizableFormBuilder` but never registers a custom renderer, so all groups currently render via `DefaultGroupBuilder` exactly as `OntologyFormBuilder` would have.  The hooks remain as a forward-looking extension point; if no consumer materialises by the next `gui/builders` audit, switching those pages back to `OntologyFormBuilder` would let `CustomizableFormBuilder` retire entirely.
- **`LayoutManager` is imported lazily inside `FormManager`.**  `gui.builders` depends on `gui.core` at module load; the lazy import inside `FormManager.__init__` (and a second lazy import for the `build_field_label_text` helper inside `FormManager._create_fallback_form`) keeps both packages loadable.  The two reverse-dependency sites use the long-path `..builders.layout_manager import build_field_label_text` form because that helper is package-internal and intentionally not in `__all__`.
- **`GroupBuilder` ownership rule**: subclasses own the group container only.  They MUST NOT attach `form_fields` / `groups_created` / `widgets_added` to their returned widget — those attributes belong on the top-level form widget that the consuming `CustomizableFormBuilder._build_grouped_form` builds after merging per-group dicts.  Violating this rule causes the top-level form's contract to silently shadow the per-group container's same-named attribute.

## See Also

- `src/dynamat/gui/core/README.md` — sibling package providing `WidgetFactory`, `FormManager`, `FormField`, `FormDataHandler`, and `SHACLValidator`; this package's facades wrap `FormManager` and consume `FormField`
- `src/dynamat/gui/parsers/README.md` — write-side counterpart; `InstanceWriter` / `IndividualWriter` consume the form-data dicts produced by `OntologyFormBuilder.get_form_data`
- `src/dynamat/gui/dependencies/` — optional constraint-driven reactivity layer attached by `OntologyFormBuilder._init_dependency_manager`
- `src/dynamat/gui/widgets/shpb/pages/README.md` — SHPB wizard pages; primary downstream consumer of `CustomizableFormBuilder`
- `src/dynamat/ontology/schema/README.md` — upstream producer of the `ClassMetadata` / `PropertyMetadata` consumed here, including the `gui:hasFormGroup` annotation surfacing
- `docs/DOCUMENTATION_STANDARDS.md` — NumPy-style docstring + README conventions applied here
