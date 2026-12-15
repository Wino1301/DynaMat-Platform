# DynaMat GUI

PyQt6 desktop layer that turns the DynaMat ontology into interactive forms, validation feedback, and analysis wizards.

## Role in the Platform

The GUI is the only point of contact most users have with DynaMat. Its central principle is *ontology-first*: every form, dropdown, and validation message is derived from RDF metadata loaded by `dynamat.ontology.OntologyManager`. Edit a property's `gui:hasFormGroup` annotation and the form regroups itself; add a `qudt:hasQuantityKind` and the field grows a unit dropdown; author a `gui:Constraint` and the field gains conditional visibility, calculation, generation, or population behaviour — all without touching Python.

The package is split into four cooperating subpackages plus an application chrome layer. `core/` builds the widgets and runs SHACL validation; `builders/` orchestrates layout and exposes the public form façade; `dependencies/` evaluates TTL-defined constraints in real time; `widgets/` ships the universal primitives (entity selector, quantity-value input, plotting, raw-data loader) and the analysis pathways (SHPB, strength-model calibration). `app.py` and `main_window.py` host the QApplication and the activity-driven main window.

## Ontology Terms Used

Classes:
- `dyn:Specimen` — primary form target rendered by `SpecimenFormWidget`
- `qudt:QuantityValue` — measurement BNode shape produced by every measurement input
- `dyn:SHPBCompression` — pathway target class for the SHPB wizard
- `gui:Constraint` — TTL-driven form behaviour rule consumed by the dependency manager

Properties:
- `gui:hasFormGroup` / `gui:hasGroupOrder` / `gui:hasDisplayOrder` — drive form grouping and ordering
- `gui:hasDisplayName` — surfaced as field labels
- `qudt:hasQuantityKind` / `dyn:hasUnit` — drive the unit dropdown of `QuantityValueWidget`
- `gui:triggers` / `gui:whenValue` / `gui:triggerLogic` — constraint condition declarations
- `gui:showFields` / `gui:hideFields` / `gui:calculationFunction` / `gui:generationTemplate` / `gui:populateFields` — constraint operations

Patterns:
- `qudt:QuantityValue` BNode (stored value + unit + quantity kind + optional uncertainty + optional provenance) — see `dynamat.gui.parsers.rdf_core.create_quantity_value`
- Three-tier validation: widget-level (immediate), slot-dependency (`BaseWizardPage.REQUIRES`/`PROVIDES`, enforced by the wizard on each forward transition), write-time SHACL (`InputContract.validate_graph`)

## Public API

Application chrome:
- `DynaMatApp` — `QApplication` subclass; owns the ontology singleton and applies the dark Fusion palette
- `MainWindow` — main window with ribbon, activity toolbar, action panel, terminal, and a content frame that swaps between five activities

Form-building façade:
- `OntologyFormBuilder` — top-level entry point; `build_form(class_uri, style=FormStyle.GROUPED) -> QWidget`, plus `get_form_data` / `set_form_data` / `validate_form`
- `LayoutManager` — layout strategies (grouped, tabbed, two-column, single-group); dispatched by `FormManager` on `FormStyle`

Core form primitives:
- `WidgetFactory` — creates Qt widgets from `PropertyMetadata`; `record_build(label)` / `last_build` expose each build's requested → created → landed `WidgetBuildReport`, which every built form also carries as `form.build_report` (see `core/README.md`)
- `FormManager` / `FormField` — orchestrates form creation and tracks `{property_uri → widget}` bindings
- `FormDataHandler` — extracts / populates / validates form data across every widget type

Dependency / calculation engines:
- `DependencyManager` — loads `gui:Constraint` instances from TTL and wires Qt signals to evaluators
- `CalculationEngine` — built-in arithmetic for derived fields (areas, volumes, density, stress, unit conversion); pluggable via `register_calculation`

Widgets:
- `QuantityValueWidget` — value spinbox + QUDT unit dropdown + optional uncertainty; produces a `qudt:QuantityValue` dict on `getData()`
- Rest of the measurement family (import from `dynamat.gui.widgets.base`): `MeasurementWidget` (shared base; dispatch on it for "any measurement widget"), `ProvenancedQuantityValueWidget` (point value + provenance row, catalog forms), `BoundsQuantityValueWidget` (`qudt:lowerBound` / `qudt:upperBound` corridor, `pattern: "bounds"`)
- `SpecimenFormWidget` — full-screen specimen editor (toolbar with New / Load / Validate / Save)

Subpackages (each with its own README):
- `core/`, `builders/`, `dependencies/`, `widgets/` — see per-package documentation for deeper APIs

## Usage

Run the desktop application:

```python
from dynamat.gui import DynaMatApp
import sys

app = DynaMatApp(sys.argv)
sys.exit(app.run())
```

Build a form programmatically (no main window):

```python
from PyQt6.QtWidgets import QApplication
from dynamat.ontology import OntologyManager
from dynamat.gui import OntologyFormBuilder

app = QApplication([])
om = OntologyManager()
builder = OntologyFormBuilder(om)

form = builder.build_form("dyn:Specimen")
form.show()

# After the user fills it in:
data = builder.get_form_data(form)
# {'dyn:hasSpecimenID': 'DYNML-A356-00001',
#  'dyn:hasMaterial': 'dyn:Al6061_T6',
#  'dyn:hasOriginalLength': {'value': 6.34, 'unit': 'unit:MilliM',
#                             'unit_symbol': 'mm'},
#  ...}

errors = builder.validate_form(form)
```

Define a constraint in TTL (loaded automatically from `dynamat/ontology/constraints/`):

```turtle
@prefix gui: <https://dynamat.utep.edu/ontology/gui#> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .

# When the specimen shape is cylindrical, show diameter+height,
# hide length+width, and auto-compute the cross section.
gui:specimen_c005 a gui:Constraint ;
    gui:forClass dyn:Specimen ;
    gui:triggers (dyn:hasShape dyn:hasOriginalDiameter) ;
    gui:triggerLogic gui:ALL ;
    gui:whenValue (dyn:CylindricalShape gui:anyValue) ;
    gui:showFields (dyn:hasOriginalDiameter dyn:hasOriginalHeight) ;
    gui:hideFields (dyn:hasOriginalLength dyn:hasOriginalWidth) ;
    gui:calculationFunction "circular_area_from_diameter" ;
    gui:calculationTarget dyn:hasOriginalCrossSection ;
    gui:calculationInputs (dyn:hasOriginalDiameter) ;
    gui:priority 5 .
```

Launch the SHPB analysis wizard:

```python
from dynamat.gui.widgets.analysis.shpb import SHPBAnalysisWizard

wizard = SHPBAnalysisWizard(om, main_window=None, parent=None)
wizard.show()
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widget toolkit
  - `rdflib` — graph + SPARQL engine for ontology queries and constraint TTL
  - `pyshacl` — write-time SHACL validation via `InputContract`
  - `numpy`, `pandas` — runtime data containers in the analysis wizards
  - `matplotlib` — default plotting backend; `plotly` + `PyQtWebEngine` optional
  - `dynamat.ontology` — class metadata, SPARQL queries, QUDT, SHACL shapes
  - `dynamat.gui.parsers` — `rdf_core` (graph + QV BNode helpers), `instance_writer`, `individual_writer`
- **Downstream**:
  - `main.py` — wires the application together at process start
  - notebooks under `notebooks/` that embed individual widgets

## Notes / Gotchas

- **`__init__.py` is a lazy ([PEP 562](https://peps.python.org/pep-0562/)) facade, and that is load-bearing.** Every re-export materialises on first attribute access, so importing this package costs nothing by itself. Python runs a package's `__init__` before any submodule, so an eager facade here meant `from dynamat.gui.parsers.rdf_core import create_quantity_value` — a pure-rdflib helper — pulled in the whole desktop application (~3 s, 144 modules) and flipped matplotlib's backend to `QtAgg` via `widgets.plotting.matplotlib_plot_widget`. Headless consumers (`models.calibration.io.ttl_writer`, `mechanical.shpb.io`, `ontology.query.reference_check`) and the JC-PINN notebooks all paid for a facade they never touch. `gui/parsers/__init__.py` is lazy for the same reason. Pinned by `tests/gui/test_lazy_facade.py`; do not reintroduce module-level imports in either file.
- **`widgets/plotting/__init__.py` is lazy too, for the startup path rather than the headless one.** Every wizard page inherits `BaseWizardPage`, which reached `plotting` at module scope — so matplotlib, plotly, pandas and pyarrow all loaded before the main window painted, on a landing screen that draws nothing. Making the facade lazy and moving five call sites to function scope cut `import dynamat.gui.widgets.forms.specimen_form` from 2751 ms to 2161 ms (median of 5). **Anything on the startup path must import plotting symbols inside the function that plots** — a module-level `from ...plotting import X` forces resolution and defeats the facade. Pinned by `TestPlottingFacadeIsLazy`. Three heavy doors remain open elsewhere and still load these packages at startup: `widgets/base/raw_data_loader/data_file_widget` → pandas (~508 ms), `widgets/analysis/shpb` → `mechanical.shpb.core.pulse_windows` → scipy (~349 ms), and `widgets/lattice/manufacturing_form_widget` → matplotlib (~157 ms).
- **The `widgets ↔ dependencies` import cycle is real, and is now broken at two call sites.** `dependencies/widget_values.py` imports the base widgets at module scope (for `isinstance` dispatch), so anything that imports `dependencies` first walks into `widgets` and back. The eager facade used to hide this by always loading `widgets` first. Two edges now defer their import to call time — `widgets/base/base_wizard_page.py` (`set_widget_enabled`) and `widgets/analysis/shpb/pages/equipment_page.py` (`DependencyManager`, `TYPE_CHECKING` for the annotation). Moving either back to module scope makes `import dynamat.gui.dependencies` fail; `TestSubpackagesImportStandalone` catches it. The underlying layering inversion — infrastructure (`dependencies`) importing UI (`widgets`) — is still there and wants its own pass.
- **`QuantityValueWidget.getData()` returns a `{value, unit, unit_symbol}` dict** — that's the *widget surface*. The persisted form is a `qudt:QuantityValue` BNode created by `rdf_core.create_quantity_value`, which adds `numericValue` / `unit` / `quantity_kind` / `standardUncertainty` / optional `dc:source` + `prov:wasDerivedFrom`, and types the node with its value role (`dyn:SpecifiedValue` / `dyn:MeasuredValue` / `dyn:DeterminedValue`). Do not write the widget's flat dict directly into RDF — always go through `rdf_core`.
- **Three-tier validation cadence in the wizards**: pages do widget-level readiness checks; the wizard enforces the slot dependencies each page declares as `BaseWizardPage.REQUIRES` / `PROVIDES` before every forward transition; full SHACL validation only fires at save time inside `InputContract` (`dynamat.ontology.input_contract`, re-exported by `analysis/shared`). Per-page SHACL chains were ripped out in Phase 5e.5 — do not reintroduce them.
- **Ontology reload propagation is sentinel-driven.** `FormManager._metadata_cache` (it caches `ClassMetadata`, not forms) snapshots `OntologyManager.reload_count` and invalidates lazily on next read. There is no observer / listener pattern; trigger reloads through `OntologyManager.reload_ontology()` and let the sentinel do the work.
- **One canonical `gui:` namespace.** Both form-annotation terms (`gui:hasFormGroup`, `gui:hasDisplayName`, …) and constraint terms (`gui:Constraint`, `gui:triggers`, `gui:showFields`, …) live under `https://dynamat.utep.edu/ontology/gui#`. There is no name overlap between the 11 annotation terms and the 26 constraint terms; both are bound by `NamespaceManager` and resolved consistently across the platform.
- **Activities are cached, not destroyed.** `MainWindow._switch_activity` hides cached widgets rather than deleting them, so re-selecting an activity preserves in-progress state. The exception is the visualisation placeholder, which is a stub.
- **Refresh Catalog rebuilds the cached activities.** The toolbar action between the hub read-out and the user selector (`MainWindow._refresh_catalog`) is for records saved outside the process (the headless `dynamat catalog|specimen|shpb|design` CLIs, an agent): it reloads the ontology graph and the specimen / test indices, refills the user selector keeping its selection, and discards every cached activity (the current one rebuilt at once, the others on their next visit), since pages fill their dropdowns once at construction. A page with a running worker thread, held as a Qt child or as a plain attribute, is kept and named in the status bar: destroying a running `QThread` aborts the process. Unsaved entries on rebuilt pages are lost; the confirm says so.
- **A Catalog Editor save refills the open forms in place.** After the editor's save or delete reloads the graph, its `ontology_reloaded` signal reaches `MainWindow._on_ontology_reloaded`, which refills every catalog dropdown of the ontology forms on every cached page (`refresh_catalog_fields`, selections kept), re-applies the dropdown filter rules (`reapply_filters_on_open_forms`) and refills the user selector. No page is rebuilt, so nothing typed is lost. Dropdowns a page fills in its own code, outside the ontology forms, still need Refresh Catalog.

## See Also

- `src/dynamat/gui/core/README.md` — widget factory, form manager, data handler, SHACL validator
- `src/dynamat/gui/builders/README.md` — `OntologyFormBuilder` and layout strategies
- `src/dynamat/gui/dependencies/README.md` — Qt executor of the `gui:` rules (the Qt-free engines live in `src/dynamat/ontology/rules/README.md`)
- `src/dynamat/gui/widgets/README.md` — base primitives, plotting, forms, analysis pathways
- `src/dynamat/gui/widgets/analysis/README.md` — analysis-pathway namespace (SHPB + calibration + shared)
- `src/dynamat/gui/parsers/rdf_core.py` — `create_quantity_value` and the canonical RDF write helpers
- `docs/DOCUMENTATION_STANDARDS.md` — docstring + README conventions
- `docs/tier_c_refactoring_plan.md` — `qudt:QuantityValue` migration plan and rationale
