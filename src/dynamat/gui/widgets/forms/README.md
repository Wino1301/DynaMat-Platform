# Forms

Ontology-driven instance forms — specimens and catalog individuals.

## Role in the Platform

The platform's two top-level form widgets:

- `SpecimenFormWidget` — full-screen "New / Edit Specimen" surface; the workhorse data-entry view for `dyn:Specimen` instances
- `IndividualManagerWidget` — generic catalog-individual editor for any class returned by `OntologyManager.get_classes_with_individuals()` (Materials, Users, Equipment, etc.)

Both compose the same `OntologyFormBuilder` from `gui/builders/`: every form is generated from the target class's ontology metadata (`gui:hasFormGroup` for grouping, `gui:hasDisplayOrder` for ordering, `rdfs:range` for widget type), not from hand-rolled UI code. Save flows route through the RDF writer pipeline (`gui/parsers/`); load flows route through `InstanceQueryBuilder`.

The Phase 5 SHPB migration will further refactor `SpecimenFormWidget` to wrap a shared `SpecimenSelectionPage` (under `analysis/shared/`) for the "Load Existing" flow rather than instantiating `EntitySelectorDialog` directly. Until then both forms expose their own toolbars and dialogs.

## Ontology Terms Used

Classes:
- `dyn:Specimen` — target class for `SpecimenFormWidget`
- `dyn:User` / `dyn:Material` / `dyn:IncidentBar` (and any other catalog class) — typical targets for `IndividualManagerWidget`

Properties:
- `dyn:hasSpecimenID` — primary identifier; drives the per-specimen output path
- `dyn:hasName` / `dyn:hasMaterialCode` / `dyn:hasFirstName` / `dyn:hasLastName` — drive URI generation in `IndividualManagerWidget`
- `dyn:hasCreatedBy` / `dyn:hasCreatedDate` / `dyn:hasModifiedBy` / `dyn:hasModifiedDate` / `dyn:hasAppVersion` — provenance metadata stamped on every specimen save
- `rdfs:label` — fallback URI-generation input + display label in selectors
- `gui:hasFormGroup` / `gui:hasDisplayOrder` / `gui:hasSelectorRole` — drive form layout and the "Load Existing" picker

## Public API

- `SpecimenFormWidget` — full-screen specimen editor with toolbar actions for New / Load Existing / Validate / Save
- `IndividualManagerWidget` — generic catalog-individual editor with class selector + New / Load Existing / Preview TTL / Save / Delete toolbar; the form sits in a horizontal `QSplitter` with a collapsible right-side TTL preview pane

Re-exported through `dynamat.gui.widgets` (top-level convenience).

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.widgets.forms import (
    SpecimenFormWidget, IndividualManagerWidget,
)

om = OntologyManager()

# Specimen creation / editing
specimen_form = SpecimenFormWidget(om, main_window=main_window)
specimen_form.specimen_saved.connect(on_specimen_saved)
specimen_form.specimen_loaded.connect(on_specimen_loaded)
layout.addWidget(specimen_form)

# Catalog-individual editor (Materials, Users, Equipment, …)
individual_manager = IndividualManagerWidget(om, main_window=main_window)
individual_manager.individual_saved.connect(on_individual_saved)
individual_manager.ontology_reloaded.connect(refresh_dropdowns)
layout.addWidget(individual_manager)
```

Saved files land at:

- Specimens: `{Config.SPECIMENS_DIR}/{SpecimenID}/{SpecimenID}_specimen.ttl` with sibling `raw/` and `processed/` subdirectories created only after validation passes
- Catalog individuals: `{Config.USER_INDIVIDUALS_DIR}/{class_name}_individuals.ttl` (one file per class; new individuals append)

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `dynamat.ontology` — `OntologyManager`, `domain_queries`, `qudt`
  - `dynamat.ontology.query.instance_query` — `InstanceQueryBuilder` for the specimen index
  - `dynamat.gui.builders` — `OntologyFormBuilder` consumed by both forms
  - `dynamat.services.specimens` — `save_specimen`, the specimen save path (the headless service the CLI uses too)
  - `dynamat.services.catalog` — `save_individual`, the catalog editor's save path (`dynamat catalog` uses it too)
  - `dynamat.ontology.catalog` — the editor's Qt-free save rules (URI generation, routing, guards) the preview and delete use directly
  - `dynamat.gui.parsers` — `IndividualWriter` (catalog individuals)
  - `dynamat.gui.widgets.base.entity_selector` — modal picker for "Load Existing" in `SpecimenFormWidget`.  `IndividualManagerWidget` uses its own internal `LoadIndividualDialog` instead, scoped to the currently selected catalog class
  - `dynamat.gui.widgets.validation_results_dialog` — surfaces SHACL outcomes
  - `dynamat.config` — `Config.SPECIMENS_DIR`, `Config.USER_INDIVIDUALS_DIR`, `Config.VERSION`
- **Downstream**:
  - `main.py` — wires both widgets into the main window
  - Notebook code paths that embed `SpecimenFormWidget`

## Notes / Gotchas

- **The specimen form saves through the headless save service (2026-10-13).** `SpecimenFormWidget.save_specimen` keeps its dialogs (missing ID, no active user, the overwrite prompt, validation results, success) and hands the form's values to `dynamat.services.specimens.save_specimen` (`dry_run=False`, `claim=False`), which re-derives every calculated / populated / generated field from the `gui:` rules (a disagreeing one is shown as a Save Error and nothing is written), routes, stamps, strips batch-owned predicates and writes through the gate.  A new form is a create (`overwrite=True` once the user confirms replacing an existing ID); an edit is an update that rewrites only the predicates the form governs, so the read-only `dyn:hasSHPBCompressionTest` / `dyn:hasModel` / `dyn:hasSimulation` links (`LINKED_RECORD_GROUPS`, the groups locked on load) and any non-form triple survive an edit without depending on the read-only widgets; an edit whose TTL is gone is saved as new, an unreadable one is refused.  The ID claim still runs on a worker thread after the save.  `tests/services/test_gui_equivalence.py` pins that the form and the service write isomorphic graphs for a create and an update.
- **Specimen subdirectories are created after validation passes.** `_compute_specimen_output_path` returns the path without creating folders (the overwrite prompt reads it); the service creates the bundle and its `raw/` / `processed/` siblings only on a successful save. Stops orphaned empty directories accumulating when validation fails.
- **Provenance metadata is stamped automatically**, by `dynamat.ontology.provenance.apply_provenance_stamps` (Qt-free, shared by `SpecimenFormWidget` and `IndividualManagerWidget`; the stamps land under full `dyn:` URIs).  An edit of a record that has no stored creation stamps credits the edit as its creation (the catalog editor's rule, which the specimen form shares since 2026-10-13; every specimen on the data tree carries them since the H8 backfill).  New specimen saves get `dyn:hasCreatedBy` / `dyn:hasCreatedDate` / `dyn:hasAppVersion`. Edit saves preserve original creation metadata (loaded from the existing TTL) and add `dyn:hasModifiedBy` / `dyn:hasModifiedDate`. An edit whose TTL cannot be read is refused (it used to fall back to new stamps and a full rewrite). New-vs-edit is the form mode (`current_specimen_uri is None` means new), not whether the TTL exists: a new form saved over an existing ID, once the overwrite is confirmed, is a fresh record with fresh creation stamps and no modification stamps; it used to copy the replaced record's `dyn:hasCreatedBy` / `dyn:hasCreatedDate`. A loaded specimen whose TTL is absent (its ID was changed) is stamped as new. With no active user the save is refused with a "No Active User" warning before anything is written (the `IndividualManagerWidget` precedent); it used to write the record without stamps, so SHACL reported `dyn:hasCreatedDate` / `dyn:hasAppVersion` missing as if the writer were broken.
- **Loading toggles a special form-builder mode.** `set_form_data` enables "loading mode" automatically so generation constraints don't overwrite the loaded specimen ID; visibility and calculation constraints still run normally so the form reflows correctly, and the load ends with one full rule pass in priority order (`DependencyManager.run_full_pass`), so the loaded form does not depend on the record's key order (a stored derived value ends equal to the recomputed one). After load, the original-data snapshot is replaced for modification tracking.  The loaded ID then stays fixed: `load_specimen_data` locks the `SpecimenIDWidget` (`_lock_specimen_id(True)`), and the dependency manager neither regenerates nor clears a locked ID, so clearing a loaded specimen's batch or changing its material leaves its ID alone, while on a new specimen the ID follows the material (regenerated on a change, cleared with the batch that supplied it).  `new_specimen` releases the lock.  Pinned end to end on the real page by `tests/gui/dependencies/scenarios/test_specimen_form_id_lock.py`.
- **`IndividualManagerWidget` triggers a full ontology reload after every save.** Necessary so the new individual appears in dropdowns elsewhere; expensive on large ontologies. Future opportunity to do an incremental graph patch instead.
- **Save runs SHACL against the candidate graph before any file write.** Form-level validation (required/type/range) is followed by `IndividualWriter.validate_individual_graph`; blocking violations surface in a dialog and the save aborts.  Today the User shape carries no `sh:minCount` constraints so empty saves succeed — when shapes are added the existing wiring picks them up automatically.
- **Preview TTL renders through the same graph-builder as save.** The toolbar action calls `IndividualWriter.build_individual_graph` (the shared seam) and serialises through `rdflib.Graph.serialize`, so what the user previews matches what gets written byte-for-byte.  No validation is run on preview — the form may be partially filled.
- **The catalog editor saves through the headless catalog service (2026-10-14).** `IndividualManagerWidget.save_individual` validates its widgets, refuses a save with no active user (except `dyn:User` / `dyn:Laboratory`), collects the form (the widget-state strip of untouched provenanced rows, the Class Type selection, the RDF Metadata band with its language tags, the loaded entry's URI) and calls `dynamat.services.catalog.save_individual` (`dry_run=False`), which runs the `gui:` rules, the source-required check and the measurement stamps (contributor = the saving user, created = today or the stored date), the URI and the duplicate / bounds guards, export-control routing (and the move on a flag flip), the record stamps, a bounds card's value checksum (`dyn:hasChecksum`, not a form field: restamped from the values on every save since 2026-12-28) and the gate, and writes.  The editor then reloads the ontology and pushes the touched file(s).  Behaviour the move fixed: a URI held by another file (a shipped fixture) is refused instead of duplicated; editing `dyn:SS316_JCBounds` is no longer blocked by `dyn:SS316_ZABounds` (the guard counts only cards of the same model); a vocabulary term with only a label saves (the "fill in at least one field" check ignored the label band); an entry filed outside its class file (`dyn:DynamatLab` in `user_individuals.ttl`) updates in place; a `"Consensus"` value survives an edit verbatim; non-form triples on an entry survive an edit.  `tests/services/test_catalog_gui_equivalence.py` pins editor == service for a Material, a Bar, a JC bounds card, a vocabulary term, a User and an update (of a strain gauge, and of a bounds card: a re-save keeps its checksum, an edit restamps it).
- **Catalog individuals aren't in the specimen file index.** `LoadIndividualDialog` queries `om.domain_queries.get_instances_of_class` for the listing, and the form is populated via `IndividualWriter.read_individual_data`, which walks the in-memory ontology graph directly.  `InstanceQueryBuilder.load_full_instance_data` is **not** used for catalog flows.
- **URI generation is best-effort.** `dynamat.ontology.catalog.generate_individual_uri` (the editor's `_generate_individual_uri` and the catalog service both call it) tries the class's identity fields first (material code, shaper / bar stock, phase fractions, bounds target, user name), then the label, `dyn:hasName`, the first string field and a timestamp. Callers wanting deterministic URIs fill the class's identity fields.
- **Logging:** enable debug visibility with `logging.getLogger("dynamat.gui.widgets.forms").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/base/entity_selector/README.md` — the modal picker used by `SpecimenFormWidget` for "Load Existing"
- `src/dynamat/gui/builders/README.md` — the form builder that drives both widgets
- `src/dynamat/gui/parsers/README.md` — the RDF writer pipeline
- `memory/project_widgets_refactor_plan.md` — refactor plan; Phase 4 covers this module's docs
