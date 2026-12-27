# GUI Parsers

Write GUI form data to TTL — shared RDF plumbing, overwrite-mode instances, append-mode catalog individuals.

## Role in the Platform

Persistence layer for every user-authored artefact the GUI produces.
`InstanceWriter` serialises per-test files (specimens, SHPB tests,
analysis overlays, science-trust cards) into `user_data/specimens/`
with SHACL-gated saves.  `IndividualWriter` appends reusable catalog
rows (materials, equipment, users) into shared TTL files under
`user_data/individuals/` and `src/dynamat/ontology/class_individuals/`.
Both workflow layers delegate every RDF primitive — URI resolution,
scalar coercion, BNode construction, typed serialisation, validation
graph assembly — to `rdf_core`, the single source of truth for the
dialect.  The package is the write counterpart of
`dynamat.ontology.query.instance_query_builder`; round-trip parity is
covered by `TestRoundTripWithQueryBuilder` in
`tests/gui/parsers/test_instance_writer.py`.

## Ontology Terms Used

Classes:
- `owl:NamedIndividual` — canonical type tag added by `IndividualWriter` alongside the caller-supplied class.
- Any `dyn:` class is accepted via *class_uri*; representative values written in practice include `dyn:Specimen`, `dyn:SHPBCompression`, `dyn:ScienceTrustCard`, `dyn:AnalysisFile`, `dyn:PulseWindow` (instance side) and `dyn:User`, `dyn:Material`, `dyn:Equipment` (catalog side).  Neither writer hard-codes a class URI.

Properties:
- `dyn:hasUnit` — property annotation consumed by `rdf_core` to normalise user-entered measurements to the canonical storage unit (a value it cannot convert is refused).
- `qudt:hasQuantityKind` — property annotation looked up to stamp the quantity kind on each measurement BNode.
- `dyn:BoundsQuantityValue` — class of the corridor BNode `rdf_core.create_bounds_quantity_value` emits (a sibling of `qudt:QuantityValue`, not a subclass).
- `qudt:numericValue`, `qudt:unit`, `qudt:standardUncertainty`, `qudt:lowerBound`, `qudt:upperBound` — predicates on `qudt:QuantityValue` / `dyn:BoundsQuantityValue` BNodes.
- `dqv:isMeasurementOf`, `dqv:value`, `dqv:computedOn` — predicates on `dqv:QualityMeasurement` BNodes.
- `oa:hasTarget`, `oa:hasBody`, `oa:motivatedBy` — predicates on `dqv:QualityCertificate` (DQV annotation) BNodes.
- `dce:source`, `prov:wasGeneratedBy` — optional provenance on QV BNodes.

- `dyn:hasSoftware` (`dyn:DynaMat_Platform`) / `dyn:hasAppCommit` / `dyn:hasUncommittedChanges` — the code the run ran with, on the activity only (`dynamat.ontology.provenance.add_code_stamps`, from `Config.CODE`) — on the `dyn:SHPBSimulationActivity` (`SimRunRecord.code`) and the `dyn:ModelGenerationActivity` (always the running code: an overwrite saves a new generation run)

Patterns:
- `qudt:QuantityValue` — measurement BNode emitted by `rdf_core.create_quantity_value` whenever form data contains a `{'pattern': 'quantity_value', ...}` dict.
- `dyn:SpecifiedValue` / `dyn:MeasuredValue` / `dyn:DeterminedValue` — the value role `rdf_core.create_quantity_value` and `create_bounds_quantity_value` also type the node with (2026-12-10): Determined for a `'source'` of `"Computed"` / `"Consensus"` (whatever `'role'` the dict carries: a widget's role from a loaded value does not describe the engine's refill), else the dict's `'role'`, else the property's `dyn:hasLiteratureValueRole` for a `"Literature"` value, else its `dyn:hasValueRole`; a corridor is Specified where the property allows it.  The rule is `dynamat.ontology.value_roles.write_role`.
- `dqv:QualityMeasurement` + `dqv:QualityCertificate` — DQV pair built by `rdf_core.create_quality_measurement` and `rdf_core.create_quality_certificate` for science-trust cards.
- `sh:Violation`, `sh:Warning`, `sh:Info` — SHACL severities split by the writers' shared save gate (`rdf_core.validate_graph`); only `sh:Violation` blocks the save.

## Public API

Classes:
- `InstanceWriter(ontology_manager)` — overwrite-mode writer for specimens, tests, and analysis overlays; runs SHACL validation before every save.
- `IndividualWriter(ontology_manager)` — append-mode writer for catalog `owl:NamedIndividual` rows; refuses to clobber an existing entry with the same URI.
- `GeometryDesignWriter(ontology_manager)` — writes reusable `dyn:LatticeDesign` / `dyn:MonolithicDesign` ttls under `user_data/lattice_designs/`.  Provides `build_lattice_design_graph_from_form_data` / `build_monolithic_design_graph` for the TTL Preview pane and `write_lattice_design_from_form_data` / `write_monolithic_design` for SHACL-gated saves (they raise `ValueError` on a blocked gate).  All of them end in `write_design_graph(graph, output_path, *, context, dry_run=False)`, which gates, then saves and bumps the disk-reload count, and returns `(path | None, ValidationResult)` without raising; the headless design save (`dynamat.services.designs`) calls it directly.
- `ManufacturingModelWriter(ontology_manager)` — runs the lattice / monolithic generator and writes a Model bundle (`dyn:ModelGenerationActivity` + `dyn:LatticeManufacturingInstance` Model + per-file `dyn:ModelGenArtifact` AnalysisFile nodes) into `user_data/batches/{BatchID}/{BatchID}_ModelGen_{NNN}/`.  Staged Run + Save API: `generate_lattice_artifacts` / `generate_monolithic_artifacts` produce a `GenerationResult` in a temp folder; `finalize_lattice_model` / `finalize_monolithic_model` SHACL-validate and promote into `user_data/batches/`.  `build_preview_graph` renders the staged bundle for the TTL Preview tab.
- `FEAModelWriter(ontology_manager)` — derives runtime geometry from a `dyn:Specimen` ttl + a chosen design, runs the pipeline, and writes the same bundle shape into `user_data/specimens/{SpecimenID}/{SpecimenID}_ModelGen_{NNN}/`.  Optional `wasinformedby_batch_uri` links the activity to a batch whose observed porosity informed the FEA targets.
- `GenerationResult` — dataclass returned by the staged-run methods carrying everything `_finalize` needs to promote a temp-folder run into a saved bundle.

Modules:
- `rdf_core` — re-exported as a module; consumers call `rdf_core.resolve_uri(...)`, `rdf_core.add_value_to_graph(...)`, `rdf_core.create_quantity_value(...)`, `rdf_core.remove_bnode_tree(...)`, `rdf_core.save_graph(...)`, `rdf_core.validate_graph(...)`, `rdf_core.setup_namespaces(...)`, `rdf_core.create_instance_uri(...)`, etc.  See the module docstring for the full helper inventory.
- `lattice_writer_helpers` — shared plumbing for the three lattice writers: enum-URI lookups (`code_name_to_uri` / `uri_to_code_name` over `dyn:hasCodeName`), `next_model_number` slot discovery, `activity_local_name` / `model_local_name` / `activity_ttl_filename` / `activity_folder_name` URI + filename minters, design ttl loaders (`scan_design_files`, `load_lattice_design_fields`, `load_monolithic_design_material`), the `ModelGenFile` dataclass + `build_model_gen_files` builder, and `get_phase_uris_for_design` for the per-phase `dyn:appliesToPhase` triples on STL / OBJ files.

## Usage

```python
from pathlib import Path
from dynamat.ontology import OntologyManager
from dynamat.gui.parsers import InstanceWriter, IndividualWriter

ontology = OntologyManager()

# Write a dyn:Specimen instance (overwrite + SHACL-gated)
writer = InstanceWriter(ontology)
form_data = {
    'dyn:hasOriginalLength': {
        'pattern': 'quantity_value',
        'value': 10.0,
        'unit': 'unit:MilliM',
        'quantity_kind': 'quantitykind:Length',
    },
    'dyn:hasMaterial': 'dyn:Al6061_T6',
}
saved_path, result = writer.write_instance(
    form_data=form_data,
    class_uri='dyn:Specimen',
    instance_id='DYNML_Al6061_00001',
    output_path=Path('user_data/specimens/DYNML-Al6061-00001/specimen.ttl'),
)
if saved_path is None:
    for v in result.violations:
        print('blocked:', v.get_display_message())

# Append a dyn:Material catalog row (append + refuses duplicates)
catalog = IndividualWriter(ontology)
catalog.write_individual(
    class_uri='dyn:Material',
    individual_uri='dyn:CustomAl_001',
    form_data={'rdfs:label': 'Custom Al alloy', 'dyn:hasDensity': {
        'pattern': 'quantity_value',
        'value': 2.70,
        'unit': 'unit:GM-PER-CentiM3',
        'quantity_kind': 'quantitykind:Density',
    }},
    output_path=Path('user_data/individuals/materials.ttl'),
)
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.ontology.manager.OntologyManager` — supplies the ontology graph, `NamespaceManager`, and SHACL shapes consumed on every call.
  - `dynamat.ontology.input_contract` (`get_cached_contract`, `augment_with_external_types`) — the SHACL engine behind `rdf_core.validate_graph`, the save gate every writer calls.
  - `dynamat.ontology.validation.ValidationResult` — the gate's severity-bucketed return type.  No writer holds a `SHACLValidator` (the `InstanceWriter.validator` attribute, which reparsed every shapes file per writer and was never used to save, was removed 2026-09-30).
  - `dynamat.ontology.qudt.qudt_converter` — backs the cached unit-normalisation singleton inside `rdf_core.create_quantity_value`.
  - `dynamat.ontology.types.QuantityValueDict` — input shape accepted by `rdf_core.create_quantity_value`.
- **Downstream** (what imports this module):
  - `dynamat.gui.widgets.forms.specimen_form` — specimen form save flow uses `InstanceWriter`.
  - `dynamat.services.catalog` — the catalog save (`dynamat catalog` and the catalog editor's Save) builds, gates and writes entries through `IndividualWriter`.
  - `dynamat.gui.widgets.forms.individual_manager` — the catalog editor; preview, Load Existing and Delete call `IndividualWriter` directly.
  - `dynamat.gui.widgets.base.base_wizard_page` — SHPB wizard base class; composes multi-instance graphs via `rdf_core` helpers.
  - `dynamat.gui.widgets.shpb.pages.*` (`raw_data_page`, `pulse_detection_page`, `results_page`, `equipment_page`, `export_page`) — per-page graph contributions land through direct `rdf_core.X(...)` calls.

## Notes / Gotchas

- **`dry_run=True` on `InstanceWriter.write_instance` / `update_instance`** builds the same graph and runs the same gate, then returns `(None, result)` without writing or creating a folder (added 2026-10-13 for the headless specimen save service, `dynamat.services.specimens`, whose default is a dry run).  `update_instance` replaces only the predicates in `updates` and keeps every other triple of the file, which is how the service's update keeps links other writers own.
- **`form_graph.graph_from_form_data`** builds one instance from form data plus an `rdf:type` on each object property's target (its `rdfs:range`, for `sh:class`).  `BaseWizardPage._build_graph_from_form_data` and the headless SHPB test-record writer (`dynamat.mechanical.shpb.io.record_writer`) both call it (2026-10-13; it was a private method of the base page).
- **Overwrite vs. append**: `InstanceWriter` rewrites its target file every save; `IndividualWriter` merges into the existing graph and raises `ValueError` if the target URI already appears as an `owl:NamedIndividual` in the file.  Route edits through `update_individual`.
- **One SHACL save gate, the same engine as the export gates**: `InstanceWriter`, `IndividualWriter`, `GeometryDesignWriter`, the model-bundle writers and the SimRun writer all call `rdf_core.validate_graph`, which runs `InputContract` (the engine of the SHPB / calibration export gates and `dynamat --validate`) on its fast path: `augment_with_external_types` adds `rdf:type` stubs for referenced catalog URIs, `validate_graph(merge_ontology=False, scope_subjects=...)` adds the transitive `rdfs:subClassOf` closure and runs pyshacl with `inference='none'`, and the report is scoped to the subjects the record owns (its blank nodes and the IRIs it types: `input_contract.record_subjects`, so a catalog bar the record states an echo speed on stays out of scope) and converted to a `ValidationResult` so warnings and infos still reach the dialog.  A shape on an ancestor class reaches every descendant: `dyn:ProvenanceStampShape` / `dyn:ProvenanceStampRequiredShape` (exactly one `dyn:hasCreatedBy` / `dyn:hasCreatedDate` / `dyn:hasAppVersion`, the creator a `dyn:User`) fire on a `dyn:Specimen` (depth 2) or `dyn:SHPBCompression` (depth 4) record, and `dyn:ActivityShape` (at least one `dyn:hasUser`) on every activity.  Before 2026-09-30 (review finding H8) the gate used `SHACLValidator` over a `build_validation_graph` helper (now deleted), whose one-hop inlining missed those shapes and flagged catalog `dyn:measuredBy` gauges as not `dyn:MeasurementEquipment`.  The contract comes from `get_cached_contract`, so a save does not rebuild it.  Since 2026-10-09 the same report also carries the gate's generated checks: the `gui:` form rules run over the saved record (a form-saved record conforms by construction; a hand-written one is held to what the form would have written) and the storage-unit shapes.  Tests that save a record with a creator request the `catalog_test_users` fixture (`tests/conftest.py`): no `dyn:User` ships in `class_individuals/`, so on CI the creator would fail `sh:class dyn:User`.
- **A saved SimRun keeps the test version it read (2026-12-19)**: `write_sim_run_bundle` calls `kept_analyses.keep_run_inputs` after its own files are in place.  A version that cannot be kept is a warning, in the log and in the batch runner's message, never a failed save; one that was replaced while the solver ran is taken out of the record, and the source test stays.
- **No file work before the gate in the model-bundle finalizers**: `ManufacturingModelWriter._finalize` and `_promote_fea_bundle` (both FEA flows) build the bundle against the slot paths, with `ModelGenFile.size_bytes` taken from the staged files, and pass `_write_model_bundle` a `before_save` step that clears the slot and moves the staged artifacts in. That step runs only after `rdf_core.validate_graph` passes, so a blocked save, including a blocked edit-overwrite (`force_model_number`), leaves the existing slot and the staged run as they were. Until 2026-10-16 both tails `rmtree`d the slot and moved the files first, so a blocked overwrite destroyed the saved bundle. A disk failure during the moves, after the gate, can still leave a half-filled slot.
- **Back-links are edited in place**: `rdf_core.add_triple` / `remove_triple` write a specimen's `dyn:hasModel`, `dyn:hasSimulation` and `dyn:hasSHPBCompressionTest` links into the file's text (`dynamat.ontology.turtle_text` finds the statement and each predicate's object spans): an object joins or leaves the predicate's object list, or a `predicate object` line is added in rdflib's predicate order or cut with its `;`. Comments, statement order, number spellings and CRLF line endings stay, so the data repository's diff shows the link alone. The edited text is written only when it re-parses to a graph isomorphic to the expected one; any other layout (no statement for the subject, the link as its statement's only predicate, a duplicate in the text) re-serializes the whole file through `save_graph`, with a warning, as every back-link writer did before 2026-10-16. `remove_triple` with `subject_uri=None` removes the link from every subject. Callers: `SpecimenFEAModelWidget` (save and delete), `simulation_writer.link_specimen_simulation` / `unlink_specimen_simulation`, the SHPB specimen-selection delete, and `record_writer.link_test_to_specimen` (formerly `InstanceWriter.update_instance`, which replaced the value; a specimen's one test URI is deterministic, so adding is the same).
- **Typed-decimal serialisation**: every write path routes through `rdf_core.save_graph`, which post-processes bare decimal / scientific-notation literals into `"X"^^xsd:double` form.  Using `Graph.serialize(..., format='turtle')` directly emits bare decimals that downstream SHACL shapes treat as `xsd:decimal` — the data-correctness fix landed in commit `529cd42`.
- **rdflib writes a double with 7 significant digits**, and `save_graph` keeps that.  `save_graph(graph, path, exact=[literal, ...])` writes the named literals in full; only the SHPB record's `dyn:hasPulseSpeed` uses it (2026-12-15).
- **Blank-field policy diverges between the two writers**: `IndividualWriter` silently skips blank form fields (`None` / `""`) on both write and update — catalog rows are hand-curated and partially-filled forms are the norm.  `InstanceWriter` forwards every field to `rdf_core.add_value_to_graph` and lets it decide; callers that want a property cleared must pass an explicit empty value.
- **`delete_individual` has a two-mode contract**: `FileNotFoundError` when the target TTL file is missing vs. `False` return when the file exists but contains no triples subject-anchored on *individual_uri*.  Callers relying on exceptions to signal "nothing to delete" will miss the second case.
- **Private-attribute contract**: `InstanceWriter.ns_manager` / `.ontology` and `IndividualWriter.ns_manager` / `.ontology_manager` are public shortcuts — external callers (the six SHPB pages and `base_wizard_page`) forward them to `rdf_core.X(..., writer.ns_manager)` directly when composing multi-instance graphs incrementally.
- **One reader for what these writers emit**: `IndividualWriter.read_individual_data` keeps no private BNode reader; it calls `dynamat.ontology.query.quantity_helpers.extract_measurement_dict`, the inverse of `rdf_core.create_quantity_value` / `create_bounds_quantity_value`.  A catalog value therefore loads into the same dict (tags `'quantity_value'` / `'bounds'`, provenance keys included) as a specimen value loaded through `InstanceQueryBuilder`.
- **Corridors are typed `dyn:BoundsQuantityValue`, never `qudt:QuantityValue`**: `create_bounds_quantity_value` adds `rdf:type dyn:BoundsQuantityValue` to every lower/upper BNode.  The class is a sibling of `qudt:QuantityValue`, so `dyn:QuantityValueShape` (exactly one `qudt:numericValue`) never fires on a corridor; `dyn:BoundsQuantityValueShape` validates it.  Like a point value, a corridor is stored in its property's `dyn:hasUnit` (both bounds converted, an unconvertible unit refused, no unit read as the storage unit; `_storage_unit_conversion` serves both writers), which the generated unit shapes check (2026-12-25).  Pinned by `tests/gui/parsers/test_rdf_core.py::TestCreateBoundsQuantityValue` and the SHACL cases in `tests/ontology/test_validation.py::TestBoundsCorridorValidation`.
- **QuantityValue measurement pattern**: consumers should pass `{'pattern': 'quantity_value', 'value': ..., 'unit': ..., 'quantity_kind': ...}` dicts rather than raw floats for any property annotated with `rdfs:range qudt:QuantityValue`.  The converter normalises the value to the property's `dyn:hasUnit` before writing: that annotation is the canonical storage unit, the form's display unit is presentation only, and the save gate rejects any other unit (shapes generated in `dynamat.ontology.generated_shapes`).  A value that cannot be converted (unknown unit, or a unit of another quantity kind: QUDT itself would multiply across kinds with only a warning) raises `ValueError` instead of being written in its display unit, as it was until 2026-10-09; the uncertainty is rescaled by the conversion's scale only, so an interval-scale offset (`DEG_F` -> `DEG_C`) no longer leaves it in the old unit.  The uncertainty is then stored rounded to 6 significant figures (`dynamat.ontology.core.precision.round_significant`, decided 2026-10-12; also in `create_quality_measurement`), so the form, the CLI tools and the analysis writers store the same `qudt:standardUncertainty`; the value itself is not rounded.  See `improvements/hybrid_storage_architecture.md` for the design rationale.

## See Also

- `src/dynamat/gui/parsers/rdf_core.py` — module docstring lists every helper and their ontology terms.
- `src/dynamat/gui/parsers/instance_writer.py` — class docstring explains the SHACL save-gate sequencing.
- `src/dynamat/gui/parsers/individual_writer.py` — class docstring explains the append-mode invariant and the three public methods.
- `src/dynamat/gui/core/README.md` — sibling package providing the form-side widget stack.
- `src/dynamat/ontology/README.md` — *Two SHACL engines*: `InputContract` (every save gate) vs `SHACLValidator`.
- `src/dynamat/ontology/query/quantity_helpers.py` — reader counterpart: `extract_measurement_dict` reads back the point-value and corridor BNodes these writers emit, in the `QuantityValueDict` shape they consume.  `IndividualWriter.read_individual_data`, `InstanceQueryBuilder` and the SHPB `TestTTLLoader` all delegate to it.
- `docs/DOCUMENTATION_STANDARDS.md` — NumPy-style docstring + README conventions applied here.
