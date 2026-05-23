# Lattice / Monolithic Geometry GUI

PyQt6 widgets that drive the lattice-generation pipeline through the main window.

## Role in the Platform

<!-- TODO: 2-5 sentences on why this module exists, what consumes it, what it consumes. -->

This package houses every interactive surface for the lattice-generation flow:
designing reusable patterns (`LatticeDesign` / `MonolithicDesign`), running
manufacturing pipelines against a batch, attaching per-specimen FEA models, and
the shared `QThread` worker that keeps the GUI responsive during long
generation runs. Consumes the `dynamat.gui.parsers` writers + the
`dynamat.lattice_generation` pipeline; is consumed by `dynamat.gui.main_window`
(activity registration) and `dynamat.gui.widgets.forms.specimen_form` (FEA
dialog launch).

## Ontology Terms Used

Classes:
- `dyn:LatticeDesign` — reusable lattice pattern; rendered by `LatticeDesignFormWidget`
- `dyn:MonolithicDesign` — reusable monolithic pattern; sibling of `LatticeDesign`
- `dyn:PhaseDescription` — material pair attached to a lattice design (also used by composite specimens; merged from `dyn:PhasePair` 2026-05-22)
- `dyn:Material` — populates the design/manufacturing material pickers
- `dyn:SpecimenBatchID` — target of manufacturing runs; picked from the batch combo
- `dyn:LatticeManufacturingInstance` — runtime form class for lattice manufacturing
- `dyn:MonolithicManufacturingInstance` — runtime form class for monolithic manufacturing
- `dyn:LatticeFEAInstance` — written by `FEAModelDialog` for lattice FEA models
- `dyn:MonolithicFEAInstance` — written by `FEAModelDialog` for monolithic FEA models

Properties:
- `dyn:hasPhase1Material` / `dyn:hasPhase2Material` — read off the lattice design's phase pickers
- `dyn:hasOriginalLength` — read from the specimen TTL by the FEA writer (and `Width` / `Height` siblings)
- `dyn:hasModel` — appended onto the specimen TTL after a successful FEA generation
- `prov:wasInformedBy` — optional link from an FEA instance to the batch whose observed porosity informed it

Patterns:
- `qudt:QuantityValue` — every geometry measurement on the design / instance forms

## Public API

Classes:
- `LatticeDesignFormWidget` — top-level activity widget for managing `LatticeDesign` / `MonolithicDesign` TTLs; tabs sit in a horizontal splitter with a collapsible right-side TTL preview pane (Ctrl+P renders the active tab via the writer's `build_*_graph` methods without SHACL or save)
- `ManufacturingFormWidget` — top-level activity widget for running manufacturing generations against a batch
- `FEAModelDialog` — modal dialog launched from `SpecimenFormWidget` to attach an FEA model to a specimen
- `GenerationWorker` — shared `QThread` wrapper for the manufacturing + FEA writers; signals `progress(str)`, `succeeded(object)`, `failed(str)`

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.widgets.lattice import (
    LatticeDesignFormWidget,
    ManufacturingFormWidget,
    FEAModelDialog,
)

om = OntologyManager()

# Activity-bar widgets (registered in main_window.py).
design_widget = LatticeDesignFormWidget(om)
mfg_widget = ManufacturingFormWidget(om)

# FEA dialog — launched from the SpecimenFormWidget toolbar after the
# specimen TTL has been saved; appends dyn:hasModel onto the specimen
# on successful generation.
dialog = FEAModelDialog(
    specimen_uri="https://dynamat.utep.edu/ontology#DYNML_A356_0001",
    specimen_id="DYNML-A356-0001",
    specimen_folder=spec_folder,
    ontology_manager=om,
)
dialog.model_created.connect(on_model_created)
dialog.exec()
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config` — `USER_DATA_DIR` for design / batch folders
  - `dynamat.ontology` — loaded `OntologyManager` for namespaces + form metadata + queries
  - `dynamat.gui.builders.ontology_form_builder` — renders the design + instance forms from class metadata
  - `dynamat.gui.parsers.geometry_design_writer` — `GeometryDesignWriter`
  - `dynamat.gui.parsers.model_writer` — `ManufacturingModelWriter`, `FEAModelWriter`
  - `dynamat.gui.parsers.lattice_writer_helpers` — design loaders, model-number discovery
  - `dynamat.lattice_generation` — `LatticeConfig`, `ExportConfig`, `PorosityConfig`
  - `dynamat.lattice_generation.monolithic` — `MonolithicConfig`, `MonolithicPorosityConfig`
- **Downstream** (what imports this module):
  - `dynamat.gui.main_window` — registers `LatticeDesignFormWidget` + `ManufacturingFormWidget` as activities
  - `dynamat.gui.widgets.forms.specimen_form` — lazy-imports `FEAModelDialog` from its "Add FEA Model" toolbar action

## Notes / Gotchas

<!-- TODO: lab-specific gotchas — fill from session experience. -->

- **Synchronous-by-thread**: all three flows fire writer calls on a `GenerationWorker(QThread)`; the GUI shows an indeterminate progress bar + status label tracking the pipeline's stage-by-stage `progress_callback`. The widgets guard against double-clicks via an "Already Running" check.
- **Cross-file URI consistency**: `FEAModelDialog` minted model URIs must match the writer's `rdf_core.create_instance_uri` normalisation rule (hyphens → underscores). See `fea_model_dialog._model_uri_from_ttl_path`.
- **Specimen URI fallback in `add_fea_model`**: the specimen form synthesises a URI through `rdf_core.create_instance_uri` so it matches the actual TTL subject — direct string interpolation diverges from the writer's normalisation.
- **Manufacturing widget refresh**: design + batch combos rescan only on F5 (Refresh) or activity re-entry; creating a new design in the Designs activity does not automatically propagate.
- **No GUI path for new batches yet**: batches must be created via `IndividualManagerWidget` against `dyn:SpecimenBatchID`. Tracked as B7 in the lattice-ontology audit.

## See Also

- `src/dynamat/gui/parsers/geometry_design_writer.py` — backing design writer
- `src/dynamat/gui/parsers/model_writer.py` — `ManufacturingModelWriter` + `FEAModelWriter`
- `src/dynamat/gui/widgets/forms/specimen_form.py` — opens `FEAModelDialog`
- `src/dynamat/lattice_generation/README.md` — voxel pipeline this GUI drives
- `~/.claude/projects/D--DynaMat-Platform/memory/project_lattice_ontology_pass.md` — full architectural log
