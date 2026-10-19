# Lattice / Monolithic Geometry GUI

PyQt6 widgets that drive the lattice-generation pipeline through the main window.

## Role in the Platform

This package houses every interactive surface for the lattice-generation flow:
designing reusable patterns (`LatticeDesign` / `MonolithicDesign`), loading
saved designs back into the editor for inspection or revision, running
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
- `dyn:LatticeManufacturingInstance` — runtime Model class for lattice manufacturing
- `dyn:MonolithicManufacturingInstance` — runtime Model class for monolithic manufacturing
- `dyn:ModelInstance` — per-specimen runtime Model class (family-agnostic; written by `SpecimenFEAModelWidget` and the legacy `FEAModelDialog` for both lattice and monolithic flows — the design's class carries the family)
- `dyn:ModelGenerationActivity` — wraps each generation run (one Activity per batch save); carries timing + operator + provenance stamps
- `dyn:ModelGenArtifact` — subClass of `dyn:AnalysisFile`; one node per emitted .npz / .stl / .obj / .k file

Properties:
- `dyn:hasPhase1Material` / `dyn:hasPhase2Material` — read off the lattice design's phase pickers
- `dyn:hasOriginalLength` — read from the specimen TTL by the FEA writer (and `Width` / `Height` siblings)
- `dyn:hasModel` — appended onto the specimen TTL after a successful FEA generation
- `dyn:hasAnalysisFile` — attaches each `ModelGenArtifact` to its parent Activity (multi-valued)
- `prov:used` / `prov:generated` / `prov:wasInformedBy` / `prov:wasGeneratedBy` — Activity ↔ Design / Model / Batch / file edges
- `gui:hasSelectorRole` — `column` / `detail` / `filter` annotations on `dyn:hasLatticeType`, `dyn:hasPhaseDescription`, `dyn:hasDesignMaterial` drive the Load Existing dialog columns

Patterns:
- `qudt:QuantityValue` — every geometry measurement on the design / instance forms
- `dyn:AnalysisFile` shape — each `ModelGenArtifact` inherits the standard `dyn:hasFilePath` (folder-relative POSIX) + `dyn:hasFileFormat` + `dyn:hasFileName` + `dyn:hasFileSize` triple set

## Public API

Classes:
- `LatticeDesignFormWidget` — top-level activity widget for managing `LatticeDesign` / `MonolithicDesign` TTLs; toolbar offers New / Load Existing (Ctrl+O) / Preview TTL (Ctrl+P) / Save (Ctrl+S). Tabs sit in a horizontal splitter with a collapsible right-side TTL preview pane. Load Existing opens an `EntitySelectorDialog` scoped to the active tab's class and replays the saved ttl through `OntologyFormBuilder.set_form_data`. Save goes through `dynamat.services.designs.save_design` (name checks, rules, routing, stamps, gate, write); the form keeps its prompts and pushes to the hub only after a save that wrote.
- `ManufacturingFormWidget` — top-level activity widget for running manufacturing generations against a batch; saves write a Model bundle (`dyn:ModelGenerationActivity` + `dyn:LatticeManufacturingInstance` Model + per-file `dyn:ModelGenArtifact` AnalysisFile nodes) into `user_data/batches/{BatchID}/{BatchID}_ModelGen_{NNN}/`
- `ModelDesignerWidget` — top-level activity widget housing the two model-authoring flows in tabs: Batch Manufacturing (`ManufacturingFormWidget`) and Specimen FEA Model (`SpecimenFEAModelWidget`).
- `SpecimenFEAModelWidget` — Tab 2 of the Model Designer; two-step picker → config flow with chain-walk autofill (Specimen → Batch → Mfg Model → Design → Phases), staged Run + Save through `FEAModelWriter`. Replaces the legacy `FEAModelDialog` that used to fire from the Specimen form toolbar (removed 2026-05-26).
- `GenerationWorker` — shared `QThread` wrapper for the manufacturing + FEA writers; signals `progress(str)`, `succeeded(object)`, `failed(str)`

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.widgets.lattice import (
    LatticeDesignFormWidget,
    ModelDesignerWidget,
)

om = OntologyManager()

# Activity-bar widgets (registered in main_window.py).
design_widget = LatticeDesignFormWidget(om)
model_designer = ModelDesignerWidget(om)  # Batch Mfg + Specimen FEA tabs
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config` — `USER_DATA_DIR` for design / batch folders
  - `dynamat.ontology` — loaded `OntologyManager` for namespaces + form metadata + queries
  - `dynamat.gui.builders.ontology_form_builder` — renders the design + instance forms from class metadata
  - `dynamat.gui.parsers.geometry_design_writer` — `GeometryDesignWriter` (the TTL preview graphs)
  - `dynamat.services.designs` — `save_design`, the design form's save
  - `dynamat.gui.parsers.model_writer` — `ManufacturingModelWriter`, `FEAModelWriter`
  - `dynamat.gui.parsers.lattice_writer_helpers` — design loaders, model-number discovery
  - `dynamat.lattice_generation` — `LatticeConfig`, `ExportConfig`, `PorosityConfig`
  - `dynamat.lattice_generation.monolithic` — `MonolithicConfig`, `MonolithicPorosityConfig`
- **Downstream** (what imports this module):
  - `dynamat.gui.main_window` — registers `LatticeDesignFormWidget` + `ModelDesignerWidget` as activities

## Notes / Gotchas

- **Synchronous-by-thread**: all three flows fire writer calls on a `GenerationWorker(QThread)`; the GUI shows an indeterminate progress bar + status label tracking the pipeline's stage-by-stage `progress_callback`. The widgets guard against double-clicks via an "Already Running" check.
- **Activity-folder layout**: each save produces a `{BatchID}_ModelGen_{NNN}` (or `{SpecimenID}_ModelGen_{NNN}` for FEA) subfolder holding the bundle ttl plus artifact files. `next_model_number` regex-scans the parent for free slots so multi-save sequences never collide; one Activity per save by SHACL.
- **Cross-file URI consistency**: minted model URIs must match the writer's `rdf_core.create_instance_uri` normalisation rule (hyphens → underscores). `SpecimenFEAModelWidget._model_uri_from_ttl` reads back from the saved bundle to recover the exact subject the writer minted.
- **Manufacturing widget refresh**: design + batch combos rescan only on F5 (Refresh) or activity re-entry; creating a new design in the Designs activity does not automatically propagate.
- **Design re-loader index**: each `_DesignSubForm` in `LatticeDesignFormWidget` carries its own lazy `InstanceQueryBuilder` index over `user_data/lattice_designs/` filtered by class URI; the index builds on the first Load Existing click. A new design saved through this widget is not visible to the re-loader until the index is rebuilt — currently triggered only by re-entering the activity.
- **Save-after-load overwrite gate**: fires only when the design name in the input still matches the loaded design's local-name; that save is an update (`mode="update"`: the creation stamps kept, the modification stamps added). If the user renamed (Save As), the gate skips and the generic name-collision check applies ("Overwrite Design?": Yes writes the design fresh, `overwrite=True`) — so the prompt always matches what actually happens on disk. After a save that wrote, the tab tracks the saved design, so a second Save is an update too.  Until 2026-10-16 every save re-minted the creation stamps, a name that differed only by `-` / `_` wrote a second file of the same URI, a `/` in the name wrote into a subfolder, and the hub push ran even when a required field stopped the save.
- **No GUI path for new batches yet**: batches must be created via `IndividualManagerWidget` against `dyn:SpecimenBatchID`. Tracked as B7 in the lattice-ontology audit.

## See Also

- `src/dynamat/gui/parsers/geometry_design_writer.py` — backing design writer
- `src/dynamat/gui/parsers/model_writer.py` — `ManufacturingModelWriter` + `FEAModelWriter`
- `src/dynamat/gui/widgets/forms/specimen_form.py` — read-only `GeometryModels` display of linked models (authoring lives in the Model Designer)
- `src/dynamat/lattice_generation/README.md` — voxel pipeline this GUI drives
