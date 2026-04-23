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
covered by `tests/ontology/test_instance_writer_qv.py`.

## Ontology Terms Used

Classes:
- `owl:NamedIndividual` — canonical type tag added by `IndividualWriter` alongside the caller-supplied class.
- Any `dyn:` class is accepted via *class_uri*; representative values written in practice include `dyn:Specimen`, `dyn:SHPBCompression`, `dyn:ScienceTrustCard`, `dyn:AnalysisFile`, `dyn:PulseWindow` (instance side) and `dyn:User`, `dyn:Material`, `dyn:Equipment` (catalog side).  Neither writer hard-codes a class URI.

Properties:
- `dyn:hasUnit` — property annotation consumed by `rdf_core` to normalise user-entered measurements to the canonical storage unit.
- `qudt:hasQuantityKind` — property annotation looked up to stamp the quantity kind on each measurement BNode.
- `qudt:numericValue`, `qudt:unit`, `qudt:standardUncertainty`, `qudt:lowerBound`, `qudt:upperBound` — predicates on `qudt:QuantityValue` / Bounds BNodes.
- `dqv:isMeasurementOf`, `dqv:value`, `dqv:computedOn` — predicates on `dqv:QualityMeasurement` BNodes.
- `oa:hasTarget`, `oa:hasBody`, `oa:motivatedBy` — predicates on `dqv:QualityCertificate` (DQV annotation) BNodes.
- `dce:source`, `prov:wasGeneratedBy` — optional provenance on QV BNodes.

Patterns:
- `qudt:QuantityValue` — measurement BNode emitted by `rdf_core.create_quantity_value` whenever form data contains a `{'pattern': 'quantity_value', ...}` dict.
- `dqv:QualityMeasurement` + `dqv:QualityCertificate` — DQV pair built by `rdf_core.create_quality_measurement` and `rdf_core.create_quality_certificate` for science-trust cards.
- `sh:Violation`, `sh:Warning`, `sh:Info` — SHACL severities split by `InstanceWriter`'s save gate; only `sh:Violation` blocks the save.

## Public API

Classes:
- `InstanceWriter(ontology_manager)` — overwrite-mode writer for specimens, tests, and analysis overlays; runs SHACL validation before every save.
- `IndividualWriter(ontology_manager)` — append-mode writer for catalog `owl:NamedIndividual` rows; refuses to clobber an existing entry with the same URI.

Modules:
- `rdf_core` — re-exported as a module; consumers call `rdf_core.resolve_uri(...)`, `rdf_core.add_value_to_graph(...)`, `rdf_core.create_quantity_value(...)`, `rdf_core.remove_bnode_tree(...)`, `rdf_core.save_graph(...)`, `rdf_core.build_validation_graph(...)`, `rdf_core.setup_namespaces(...)`, `rdf_core.create_instance_uri(...)`, etc.  See the module docstring for the full helper inventory.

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
  - `dynamat.gui.core.form_validator.SHACLValidator` / `ValidationResult` — used by `InstanceWriter._validate_instance_graph` to gate saves.
  - `dynamat.ontology.qudt.qudt_converter` — backs the cached unit-normalisation singleton inside `rdf_core.create_quantity_value`.
  - `dynamat.ontology.types.QuantityValueDict` — input shape accepted by `rdf_core.create_quantity_value`.
- **Downstream** (what imports this module):
  - `dynamat.gui.widgets.forms.specimen_form` — specimen form save flow uses `InstanceWriter`.
  - `dynamat.gui.widgets.forms.individual_manager` — sole consumer of `IndividualWriter` (class-combo + form).
  - `dynamat.gui.widgets.base.base_wizard_page` — SHPB wizard base class; composes multi-instance graphs via `rdf_core` helpers.
  - `dynamat.gui.widgets.shpb.pages.*` (`raw_data_page`, `pulse_detection_page`, `tukey_window_page`, `results_page`, `equipment_page`, `export_page`) — per-page graph contributions land through direct `rdf_core.X(...)` calls.
  - `dynamat.mechanical.shpb.utils.reanalysis` — lazy local import of `InstanceWriter` inside `SHPBReanalyzer.__init__` (retained lazy to break the shpb ↔ gui ↔ ontology cycle).

## Notes / Gotchas

- **Overwrite vs. append**: `InstanceWriter` rewrites its target file every save; `IndividualWriter` merges into the existing graph and raises `ValueError` if the target URI already appears as an `owl:NamedIndividual` in the file.  Route edits through `update_individual`.
- **Typed-decimal serialisation**: every write path routes through `rdf_core.save_graph`, which post-processes bare decimal / scientific-notation literals into `"X"^^xsd:double` form.  Using `Graph.serialize(..., format='turtle')` directly emits bare decimals that downstream SHACL shapes treat as `xsd:decimal` — the data-correctness fix landed in commit `529cd42`.
- **Blank-field policy diverges between the two writers**: `IndividualWriter` silently skips blank form fields (`None` / `""`) on both write and update — catalog rows are hand-curated and partially-filled forms are the norm.  `InstanceWriter` forwards every field to `rdf_core.add_value_to_graph` and lets it decide; callers that want a property cleared must pass an explicit empty value.
- **`delete_individual` has a two-mode contract**: `FileNotFoundError` when the target TTL file is missing vs. `False` return when the file exists but contains no triples subject-anchored on *individual_uri*.  Callers relying on exceptions to signal "nothing to delete" will miss the second case.
- **Private-attribute contract**: `InstanceWriter.ns_manager` / `.ontology` and `IndividualWriter.ns_manager` / `.ontology_manager` are public shortcuts — external callers (the six SHPB pages and `base_wizard_page`) forward them to `rdf_core.X(..., writer.ns_manager)` directly when composing multi-instance graphs incrementally.
- **QuantityValue measurement pattern**: consumers should pass `{'pattern': 'quantity_value', 'value': ..., 'unit': ..., 'quantity_kind': ...}` dicts rather than raw floats for any property annotated with `rdfs:range qudt:QuantityValue`.  The converter normalises the value to the property's `dyn:hasUnit` before writing.  See `improvements/hybrid_storage_architecture.md` for the design rationale.

## See Also

- `src/dynamat/gui/parsers/rdf_core.py` — module docstring lists every helper and their ontology terms.
- `src/dynamat/gui/parsers/instance_writer.py` — class docstring explains the SHACL save-gate sequencing.
- `src/dynamat/gui/parsers/individual_writer.py` — class docstring explains the append-mode invariant and the three public methods.
- `src/dynamat/gui/core/README.md` — sibling package providing `SHACLValidator` and the form-side widget stack.
- `src/dynamat/ontology/query/instance_query_builder.py` — reader counterpart; produces the same `QuantityValueDict` shape these writers consume.
- `docs/DOCUMENTATION_STANDARDS.md` — NumPy-style docstring + README conventions applied here.
