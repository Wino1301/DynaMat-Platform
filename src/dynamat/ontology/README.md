# Ontology

Semantic foundation of the DynaMat Platform — ontology loading, SPARQL queries, form-metadata extraction, QUDT units, SHACL validation.

## Role in the Platform

The ontology package is where every piece of domain metadata lives. It loads the ``dyn:`` TTL tree at startup, registers namespaces, exposes SPARQL-backed domain queries, builds form schemas consumed by the GUI widget factory, maintains QUDT unit data for measurement widgets, and validates instance data against SHACL shapes. Everything above this layer — the GUI, the SHPB analysis, the PINN calibration pipeline — talks to ontology state only through `OntologyManager` (at package root) or through one of the sub-package short paths.

Submodule responsibilities are documented in their own READMEs; this file is the package-level manual (architecture, TTL organization, and authoring-new-properties tutorial). Jump to a submodule's README for API detail.

## Ontology Terms Used

This package is the **producer and validator** of every ``dyn:*`` class and property in the platform. High-level categories:

Classes:
- ``dyn:Specimen``, ``dyn:Material``, ``dyn:SpecimenBatchID`` — physical-sample domain
- ``dyn:MechanicalTesting`` and subclasses (``dyn:SHPBCompression``, ``dyn:QuasistaticTest``, …) — test domain
- ``dyn:SHPBSimulationActivity``, ``dyn:TestConfiguration``, ``dyn:InformationObject`` — supporting domain
- ``dyn:ShiftSearchActivity`` (an activity) with ``dyn:ShiftSearchPass`` / ``dyn:ShiftSearchRun`` (``prov:Entity`` evidence) — an SHPB test's pulse-alignment shift search (2026-10-16): the inputs and requested box stay on ``dyn:AlignmentParams``, the shifts on the test (``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift``, a corridor on the inputs and passes, a unitless value on the test and the chosen run); the flat result properties on ``dyn:AlignmentParams`` are ``owl:deprecated``
- ``owl:NamedIndividual`` — filter used across queries to distinguish catalog entities from class declarations

Properties:
- Measurement properties (``dyn:hasOriginalLength`` etc.) — range ``qudt:QuantityValue`` with ``qudt:hasQuantityKind`` and ``dyn:hasUnit``
- GUI annotations (``gui:hasDisplayName`` / ``gui:hasFormGroup`` / ``gui:hasDisplayOrder`` / ``gui:hasGroupOrder`` / ``gui:isReadOnly`` / ``gui:hasDefaultValue`` / ``gui:hasSelectorRole`` / ``gui:allowsUserCreation``) — drive the form builder
- Validation hints (``dyn:isRequired`` / ``dyn:hasMinValue`` / ``dyn:hasMaxValue`` / ``dyn:hasWidgetType``) — per-property widget constraints

Patterns:
- ``qudt:QuantityValue`` — canonical measurement BNode shape (see [`schema/README.md`](schema/README.md))
- ``dyn:BoundsQuantityValue`` — lower/upper corridor BNode (``qudt:lowerBound`` / ``qudt:upperBound``) for parameter bounds, applicability ranges and derivation ranges; declared in ``core/DynaMat_core.ttl`` as a sibling of ``qudt:QuantityValue``, not a subclass
- ``dqv:QualityMeasurement`` — DQV trust cards on test / specimen / parameter cards
- **Operator value pair** (2026-10-19) — an SHPB analysis choice the operator may set over the method's value keeps both as two values of the same property, told apart by ``dc:source``: the ``"Computed"`` one (stamped ``prov:wasGeneratedBy``) always, and the ``"User"`` one (``prov:wasDerivedFrom`` the computed value) only when it differs; the operator's is the value the analysis used. Applies to the shifts on the test, ``dyn:hasPulseWindow`` (a ``dyn:PulseWindow`` per source; the flat ``dyn:hasStartIndex`` / ``dyn:hasEndIndex`` / deprecated ``dyn:hasWindowSource`` of older records are still read), the unitless ``qudt:QuantityValue`` properties ``dyn:hasPulsePoints`` / ``dyn:hasFrontThreshold`` / ``dyn:hasSegmentPoints``, ``dyn:hasMinSeparation`` / ``dyn:hasDetectionLowerBound`` / ``dyn:hasDetectionUpperBound`` / ``dyn:hasSegmentThreshold`` / ``dyn:hasSegmentSignTolerance`` (since 2026-12-22), and ``dyn:hasKTrials`` (a ``dyn:KTrialsValue`` per source, ``rdf:value`` the list; form-edited as text through ``dyn:hasWidgetType "line_edit"``, which the schema builder types as a string field) (plain literals on older records). Those properties are not ``owl:FunctionalProperty``; ``shapes/shpb_compression_shapes.ttl`` allows one value per source (``dyn:OperatorValueShape``, a Warning-severity ``dyn:OperatorOverrideSiblingConstraint`` for an operator value without its computed sibling)
- ``prov:wasGeneratedBy`` / ``prov:wasInformedBy`` — provenance chain of a consensus value: the ``dyn:ConsensusActivity`` nested in it, and the tests that informed it
- **Value roles** (2026-12-10) — every stored value (point or corridor) is also typed with the role it plays, after the PMD Core Ontology's split of specification, measurement and calculation datum: ``dyn:SpecifiedValue`` (a set point, target, tolerance, nominal rating, convention, design setting or operator choice), ``dyn:MeasuredValue`` (an instrument or hand reading) or ``dyn:DeterminedValue`` (worked out from other data by a stated method). The three are siblings of ``qudt:QuantityValue`` (as ``dyn:BoundsQuantityValue`` is) and pairwise disjoint. The role lives on the value, so one property can hold values of several roles (the laser-gate striker velocity beside the one the incident pulse gives). A measurement property names the role of an entered value (``dyn:hasValueRole``) and, when it can hold several, its roles in the order readers take them (``dyn:hasValueRoleOrder``). Where a value copied from a document is something else than one the lab enters, ``dyn:hasLiteratureValueRole`` names its role (2026-12-15): a bar's or a shaper disc's diameter, length and thickness from a catalogue are nominal (Specified), while a handbook's density stays Measured. A record may hold a reading and its own result for the same quantity; a form, a form rule and a check of the reading leave the result out (``value_roles.is_own_determination``, 2026-12-15). The rules live in ``value_roles.py``; the ``skos`` mappings to PMDco / IAO / EMMO in ``alignment/value_roles_alignment.ttl``, a graph the platform does not load
- **Class alignment** (2026-12-22) — the activities, objects, information classes, agents and main properties are mapped to the PMD Core Ontology (3.1.2 and 2.0.8), the Tensile Test Ontology, the Mechanical Testing Ontology and BFO in ``alignment/class_alignment.ttl``, with ``skos`` relations only and, like the value roles, in a graph the platform does not load. ``alignment/class_alignment_table.md`` is the same content as a table, with a note per mapping, counts per target and the terms without a match; the two are edited together (``tests/ontology/test_class_alignment.py`` compares them). ``skos:broadMatch`` there means the target only has a more general term

For exhaustive per-module URI lists, see each submodule README.

## Public API

```python
from dynamat.ontology import (
    # Primary entry point
    OntologyManager,

    # Form-building dataclasses (defined in schema/metadata.py)
    PropertyMetadata,
    ClassMetadata,
    UnitInfo,
    GUISchemaBuilder,

    # Sub-package primaries
    OntologyLoader,
    NamespaceManager,
    SPARQLExecutor,
    DomainQueries,
    InstanceQueryBuilder,
    MetadataCache,

    # Cross-module types (canonical in dynamat.ontology.types)
    QuantityValueDict,
    InstanceResult,

    # SHACL validation, single graph (re-exported from ontology.validation)
    SHACLValidator,
    ValidationResult,
    ValidationIssue,
    ValidationSeverity,

    # SHACL validation, cross-file (re-exported from ontology.input_contract)
    InputContract,
    ValidationReport,
    ValidationViolation,
    get_cached_contract,
    augment_with_external_types,

    # Factory helpers (legacy entry points)
    create_validator,
    create_query_builder,
    create_instance_query_builder,
)
```

`QUDTManager`, `QUDTConverter`, `QUDTUnit`, `PropertyUnitResolver`, `QVHelper` live at `dynamat.ontology.qudt` (not re-exported at top level — keeps the public surface lean).

`ConsensusRunner` lives at `dynamat.ontology.consensus`.

`apply_provenance_stamps`, `read_creation_stamps` and `MissingUserError` live at `dynamat.ontology.provenance` (the shared H8 stamp writer: fresh creation stamps on a new record, kept creation + new modification stamps on an edit, refused with no user).  The `gui:` rule engines live at `dynamat.ontology.rules` (see `rules/README.md`).

`validate_data_tree`, `format_report`, `TreeValidationReport`, `FileValidationResult` and `GroupSummary` live at `dynamat.ontology.tree_validation` (the engine behind `dynamat --validate`).

Diagnostic TypedDicts (`SelectorRoleEntry`, `DisplayPropertyEntry`, `SchemaBuilderStatistics`, `SchemaBuilderSummary`, `LoaderStatistics`, `CacheStats`) stay at their defining sub-package.

## Architecture

### Directory Structure

```
dynamat/ontology/
├── __init__.py                      # Public API re-exports
├── manager.py                       # OntologyManager (orchestrator, package root)
├── types.py                         # Cross-module TypedDicts (QuantityValueDict: the one measurement shape; InstanceResult) + COMPUTED_SOURCE ("Computed", the dc:source of an engine-filled value)
├── validation.py                    # SHACLValidator (single graph, inference='rdfs')
├── input_contract.py                # InputContract (cross-file merge-and-scope SHACL engine)
├── rule_conformance.py              # Save-gate check: stored records vs the gui: form rules
├── generated_shapes.py              # Shapes generated from T-Box annotations: storage unit (dyn:hasUnit / qudt:hasQuantityKind), value roles (dyn:hasValueRole / dyn:hasValueRoleOrder)
├── value_roles.py                   # Value roles (Specified / Measured / Determined): vocabulary, entry role, read order, write rule; Qt-free
├── payload_checksum.py              # SHA-256 of the files records describe and runs read, and of the cards they read: write, compare, report; Qt-free
├── card_digest.py                   # The checksum of a parameter or bounds card's values (dyn:SHA256_ValueDigest), not of its file; Qt-free
├── kept_analyses.py                 # Copies of the test versions saved runs read (<specimen>/analyses/): keep, find, describe; record_files, the search walk that leaves them out; Qt-free
├── run_inputs.py                    # A run's links to its tests, analyses and files: write_run_inputs, run_tests (also reads runs written before 2026-12-19); Qt-free
├── provenance.py                    # apply_provenance_stamps / read_creation_stamps: the dyn:hasCreatedBy / hasModifiedBy / hasAppVersion stamps every writer sets
├── tree_validation.py               # validate_data_tree (behind `dynamat --validate`)
├── record_stages.py                 # Stage shapes (dyn:replacesShape): write a record complete only up to an earlier stage
├── turtle_text.py                   # Turtle as text: tokenizer, statement/block/object spans, prefix spelling, in-place edits (keeps every untouched byte)
│
├── rules/                           # Qt-free gui: rule engines + RuleEvaluator (see rules/README.md)
│
├── core/                            # TTL loader + namespace registry
│   ├── ontology_loader.py
│   ├── namespace_manager.py
│   ├── annotation_vocabulary.ttl   # Annotation properties (single source of truth)
│   └── DynaMat_core.ttl            # Class definitions
│
├── alignment/                       # Mappings to external ontologies; NOT loaded by OntologyLoader
│   ├── class_alignment.ttl         # Main classes and properties -> PMDco 3.x / 2.x, TTO, MTO, BFO (skos)
│   ├── class_alignment_table.md    # The same mappings as a table, with notes and the terms that have no match
│   └── value_roles_alignment.ttl   # dyn:*Value role classes -> PMDco / IAO / EMMO (skos:closeMatch)
│
├── query/                           # SPARQL + domain queries + instance index
│   ├── sparql_executor.py
│   ├── domain_queries.py
│   ├── instance_query_builder.py
│   ├── quantity_helpers.py          # The single measurement-BNode reader + scalar coercion
│   ├── comparison_fields.py         # Values that tell loaded tests apart ("Color by")
│   ├── reference_index.py           # mtime-refreshed reverse-reference index (delete guards)
│   └── calibration_experiment_loader.py
│
├── schema/                          # GUI form-metadata extraction
│   ├── metadata.py                  # PropertyMetadata / ClassMetadata / UnitInfo
│   └── gui_schema_builder.py        # Producer + local TypedDicts
│
├── cache/                           # URI-keyed in-memory metadata cache
│   └── metadata_cache.py
│
├── qudt/                            # Curated QUDT unit dictionary + converter
│   ├── qudt_units.ttl               # The unit set (curated QUDT 2.1 subset)
│   ├── qudt_manager.py
│   └── qudt_converter.py
│
├── consensus/                       # Inverse-variance aggregation of QV values
│   ├── aggregation.py
│   └── consensus_runner.py          # ConsensusRunner
│
├── class_properties/                # dyn: property definitions, one file per class
│   ├── specimen_class.ttl
│   ├── mechanical_testing_class.ttl
│   ├── material_class.ttl
│   ├── simulation_class.ttl
│   ├── information_object_class.ttl
│   └── …                            # 23 files total
│
├── class_individuals/               # Predefined catalog individuals
│   ├── mechanical_testing_individuals.ttl
│   ├── specimen_individuals.ttl
│   ├── simulation_individuals.ttl
│   ├── information_object_individuals.ttl
│   └── …                            # 11 files total
│
│   # Lab-owned catalogs (materials, bars, strain gauges, pulse shapers,
│   # users, parameter bounds) are NOT here — they live in the separate
│   # dynamat-data repository under individuals/. See tools/gitea/README.md.
│
├── shapes/                          # SHACL validation shapes
│   ├── core_shapes.ttl
│   ├── specimen_shapes.ttl
│   ├── mechanical_testing_shapes.ttl
│   ├── material_shapes.ttl
│   ├── simulation_shapes.ttl
│   ├── information_object_shapes.ttl
│   └── …                            # 18 files total
│
└── constraints/                     # GUI-behavior constraint vocabulary
    ├── gui_constraint_vocabulary.ttl
    └── gui_specimen_rules.ttl
```

### Component Relationships

```
                  ┌────────────────────────────────────┐
                  │          OntologyManager           │
                  │  (package-root orchestrator)       │
                  └──┬──┬──┬──┬──┬──┬─────────────────┘
                     │  │  │  │  │  │
         ┌───────────┘  │  │  │  │  └────────────────┐
         ▼              │  │  │  └──────┐            ▼
┌──────────────────┐    │  │  │    ┌───────────┐   ┌──────────────────┐
│  OntologyLoader  │    │  │  │    │ MetadataCache │   │   DomainQueries  │
│  (TTL loading)   │    │  │  │    └───────────┘   │   (high-level API) │
└──────────────────┘    │  │  │         ▲          └────────┬─────────┘
         │              │  │  │         │                   │
         ▼              ▼  ▼  ▼         │                   ▼
┌──────────────────┐  ┌────────────────┴──┐       ┌──────────────────┐
│ NamespaceManager │◄─│   SPARQLExecutor   │◄──────│   QUDTManager    │
│ (prefix registry)│  │  (prefix-injection)│       │ (unit dictionary)│
└──────────────────┘  └─────────┬──────────┘       └──────────────────┘
                                │                            ▲
                                ▼                            │
                       ┌──────────────────┐                  │
                       │ GUISchemaBuilder │──────────────────┘
                       │  (form metadata) │
                       └──────────────────┘

External consumers of the ontology layer:
- dynamat.gui.parsers (InstanceWriter / IndividualWriter)
- dynamat.gui.core (WidgetFactory / FormManager)
- dynamat.gui.builders (form construction)
- dynamat.mechanical.shpb (analysis + I/O)
- dynamat.models.calibration.pinn (calibration pipeline via CalibrationExperimentLoader)

Side-loaded utilities:
- SHACLValidator — defined in dynamat.ontology.validation, re-exported here
- InputContract — defined in dynamat.ontology.input_contract, re-exported here
  (and by dynamat.gui.widgets.analysis.shared for the wizards); built with
  from_ontology_manager it also runs the gui: form rules
  (dynamat.ontology.rule_conformance) and the generated storage-unit
  shapes (dynamat.ontology.generated_shapes)
- validate_data_tree — dynamat.ontology.tree_validation, runs InputContract
  over the data tree for `dynamat --validate`
- ConsensusRunner — ontology/consensus, aggregates measured QV values
```

## Subpackages

One short line per sub-package plus a link to its README — that's the source of truth for sub-package API.

| Sub-package | Purpose | README |
|---|---|---|
| `core/` | TTL loader + `NamespaceManager` prefix registry | [`core/README.md`](core/README.md) |
| `query/` | `SPARQLExecutor` + `DomainQueries` + `InstanceQueryBuilder` + `CalibrationExperimentLoader` | [`query/README.md`](query/README.md) |
| `schema/` | `PropertyMetadata` / `ClassMetadata` / `UnitInfo` dataclasses + `GUISchemaBuilder` producer | [`schema/README.md`](schema/README.md) |
| `cache/` | URI-keyed in-memory `MetadataCache` | [`cache/README.md`](cache/README.md) |
| `qudt/` | Curated unit dictionary (`qudt_units.ttl`, no download) + `QUDTManager` + `QUDTConverter` + `PropertyUnitResolver` + `QVHelper` | [`qudt/README.md`](qudt/README.md) |
| `consensus/` | Inverse-variance aggregation of measured QV values (`ConsensusRunner`) | [`consensus/README.md`](consensus/README.md) |
| `rules/` | Qt-free executors of the `gui:` form rules (`ConstraintManager`, `CalculationEngine`, `GenerationEngine`, `RuleEvaluator`); moved from `gui/dependencies` 2026-10-13. The ontology layer imports nothing from `dynamat.gui` | [`rules/README.md`](rules/README.md) |

## Quick Start

```python
from dynamat.ontology import OntologyManager, PropertyMetadata

# Loads all TTL files + QUDT units at construction.
manager = OntologyManager()

# Form metadata for a class — the main GUI entry point
meta = manager.get_class_metadata_for_form("dyn:Specimen")
print(f"{meta.name}: {len(meta.properties)} properties in {len(meta.form_groups)} groups")

# Iterate form groups in display order
for group_name in meta.get_ordered_groups():
    print(f"\n[{group_name}]")
    for prop in meta.form_groups[group_name]:
        prop: PropertyMetadata
        print(f"  {prop.display_name} -> {prop.suggested_widget_type}")

# Enumerate individuals of a class
materials = manager.get_all_individuals("dyn:Material")
print(f"\n{len(materials)} materials in the catalog")

# Maintenance
manager.reload_ontology()   # re-read TTL files and invalidate caches
manager.clear_caches()      # leave graph intact, drop memoised metadata
```

For querying, validating, and unit conversion use-cases see the sub-package READMEs.

## TTL File Organization

### Core Ontology (`core/DynaMat_core.ttl`)

Defines every base class referenced elsewhere:

```turtle
dyn:Specimen rdf:type owl:Class ;
    rdfs:subClassOf dyn:PhysicalObject ;
    rdfs:label "Specimen"@en ;
    rdfs:comment "Physical sample prepared for testing"@en .
```

### Annotation Vocabulary (`core/annotation_vocabulary.ttl`)

The **single source of truth for annotation properties** — all 24 of them: Dublin Core (`dc:creator`, `dc:license`), the GUI annotations (`gui:hasDisplayName`, `gui:hasFormGroup`, `gui:hasDisplayOrder`, `gui:hasGroupOrder`, `gui:isReadOnly`, `gui:hasDefaultValue`, `gui:hasSelectorRole`, `gui:allowsUserCreation`, …), the measurement annotations (`dyn:hasUnit`, `qudt:hasQuantityKind`, `dyn:hasValueRole`, `dyn:hasValueRoleOrder`, `dyn:hasLiteratureValueRole`), the validation hints (`dyn:isRequired`, `dyn:hasMinValue`, `dyn:hasMaxValue`, `dyn:hasWidgetType`), and `dyn:hasVersion`.

```turtle
gui:hasDisplayName rdf:type owl:AnnotationProperty ;
    rdfs:comment "Human-readable display name for GUI forms. Used as the label shown to users in form fields."@en ;
    rdfs:label "Display Name"@en ;
    rdfs:range xsd:string .
```

No other TTL file declares an annotation property — they only *use* them. `DynaMat_core.ttl` used to redeclare ten, with `rdfs:comment` text that disagreed, which left seven properties carrying two competing comments in the merged graph; those duplicates were removed 2026-09-22.

`OntologyLoader` loads `annotation_vocabulary.ttl` first, then `DynaMat_core.ttl`, ahead of everything else.

The GUI *constraint* vocabulary (`gui:triggers`, `gui:whenValue`, `gui:showFields`, …) is a separate namespace of `rdf:Property` terms declared in `constraints/gui_constraint_vocabulary.ttl`.

### Class Properties (`class_properties/*.ttl`)

One file per major class. Property definitions carry **range**, **GUI annotations**, and **QUDT binding** where applicable. Measurement properties use `qudt:QuantityValue` as their range (see [`schema/README.md`](schema/README.md) for how these drive widget selection):

```turtle
# specimen_class.ttl
dyn:hasOriginalLength rdf:type owl:ObjectProperty, owl:FunctionalProperty ;
    rdfs:domain dyn:Specimen ;
    rdfs:range  qudt:QuantityValue ;
    qudt:hasQuantityKind qkdv:Length ;
    dyn:hasUnit "unit:MilliM" ;            # canonical storage unit; display units are presentation only

    gui:hasDisplayName "Original Length" ;
    gui:hasFormGroup   "GeometryDimensions" ;
    gui:hasGroupOrder  2 ;
    gui:hasDisplayOrder 3 ;

    rdfs:label   "Original Length"@en ;
    rdfs:comment "Initial length of specimen before testing"@en .
```

### Class Individuals (`class_individuals/*.ttl`)

Predefined entities the user picks from combo boxes. Materials, strain gauges, standard equipment, etc.

```turtle
# material_individuals.ttl
dyn:Al6061_T6 rdf:type owl:NamedIndividual, dyn:AluminumAlloy ;
    rdfs:label "Al6061-T6"@en ;
    dyn:hasName "Aluminum 6061-T6"@en ;
    dyn:hasMaterialCode "AL6061"@en ;
    dyn:hasNominalDensity [
        a qudt:QuantityValue ;
        qudt:numericValue "2700.0"^^xsd:double ;
        qudt:unit unit:KiloGM-PER-M3 ;
        qudt:hasQuantityKind qkdv:Density
    ] .
```

**Batch individuals** (nested-population pattern) let a single catalog entry carry a bundle of values that auto-populates specimen forms:

```turtle
# specimen_individuals.ttl
dyn:Batch_AL001_CastMachined rdf:type owl:NamedIndividual, dyn:SpecimenBatchID ;
    rdfs:label "Batch AL001-2024-01 (Cast + Machined)"@en ;
    dyn:hasBatchID "BATCH-AL001-2024-01"@en ;
    dyn:hasMaterial dyn:A356 ;
    dyn:hasCreationDate "2024-01-15"^^xsd:date ;
    dyn:hasManufacturingMethod dyn:Casting, dyn:Machining .
```

When the user selects this batch in the form, all bound fields auto-populate and become read-only.

### SHACL Shapes (`shapes/*.ttl`)

Validation rules, one file per major class. They run in three places, all through the same `InputContract` engine: the GUI form save gate (`gui.parsers.rdf_core.validate_graph`), the wizards' export gates, and `dynamat --validate` over the whole data tree (see *Two SHACL engines* below). One engine means a shape on an ancestor class (e.g. `dyn:EntityShape` on `dyn:Entity`) reaches every descendant, at any depth, at every gate:

```turtle
dyn:SpecimenShape a sh:NodeShape ;
    sh:targetClass dyn:Specimen ;

    sh:property [
        sh:path dyn:hasSpecimenID ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:datatype xsd:string ;
        sh:pattern "^DYNML-[A-Z0-9]+-[0-9]+$" ;
    ] .
```

**Provenance stamps and operators (review finding H8, 2026-09-30).** Two rules in `core_shapes.ttl` hold for every record family, with no per-class copies:

- `dyn:ProvenanceStampShape` caps `dyn:hasCreatedBy` (a `dyn:User`), `dyn:hasCreatedDate` (`xsd:date` or `xsd:dateTime`) and `dyn:hasAppVersion` (`xsd:string`) at one value, and `dyn:ProvenanceStampRequiredShape` requires each. Both reach `dyn:Entity` plus the calibration records outside that tree (`dyn:JCParameterCard`, `dyn:ZAParameterCard` and their ensemble subclasses, `dyn:JCParameterBounds`, `dyn:ZAParameterBounds`). The required shape selects its records with one SPARQL target per validation (direct `rdf:type` matches on the ancestor types the input contract materialises) and checks presence with one `sh:minCount 1` property shape per stamp, each naming the missing one ("Created By is missing: ..."). An earlier draft used per-node SPARQL constraints, which re-parsed their query for every focus node and took an SHPB test save from 1.7 s to 19 s. Exempt from the presence rule (never selected by the target): `dyn:User` and `dyn:Laboratory` (they must exist before anyone can be credited), `dyn:DataSeries` and its subclasses and `dyn:SHPBSimulationResult` (their provenance is the stamped record in the same file), and every blank node. `dyn:GaugeCalibrationCertificate`, `dyn:AnalysisFile` and the artifact classes are out of scope. It replaced the specimen-only `dyn:CreationMetadataRequired` check.
- `dyn:ActivityShape` requires at least one `dyn:hasUser` on every `dyn:Activity`. `dyn:hasUser` is the one operator predicate; `dyn:hasOperator` keeps only its comparison-operator meaning on `dyn:hasMeasurementCriterion` nodes.

**Activities, entities and agents (2026-12-16).** PROV-O declares `prov:Activity` and `prov:Entity` disjoint, so no DynaMat class may be both:

- `dyn:Entity` is the general root (stamps, names) and takes no PROV side. Each direct subclass takes one: `dyn:Activity` is a `prov:Activity`, `dyn:User` a `prov:Agent`, every other one a `prov:Entity`. The calibration and bounds cards, `dyn:AnalysisFile`, the gauge certificate and the pulse parameter nodes sit outside that tree and are `prov:Entity` directly, which keeps them out of the stamp rules above.
- `dyn:Activity` is either a `dyn:LaboratoryActivity` (the mechanical and characterization tests) or a `dyn:ComputationalActivity` (shift search, calibration, bounds derivation, simulation, model generation, `dyn:SHPBAnalysisActivity`).
- A computational activity names its program with `dyn:hasSoftware` (a `prov:SoftwareAgent`, e.g. `dyn:DynaMat_Platform`) and the code it ran with through `dyn:hasAppCommit` (full git hash, plus `dyn:hasUncommittedChanges true` when it applies). The run writes them and no later save changes them, unlike the stamp `dyn:hasAppVersion`. `dyn:ComputationalActivityShape` checks their form and requires none.
- `dyn:` links that specialise a PROV one: `dyn:performedOn`, the SHPB bars / gauges / shaper / trap, `dyn:hasTestingMachine` and `dyn:usedJCBounds` / `dyn:usedZABounds` (`prov:used`), `dyn:derivedFrom` (`prov:wasDerivedFrom`), `dyn:hasUser` and `dyn:hasSoftware` (`prov:wasAssociatedWith`). `dyn:hasCreatedBy` specialises `dc:creator`, because PROV attributes entities only and activities carry that stamp too.

What the writers record (2026-12-19): a computational activity is `prov:wasInformedBy` the tests it rests on and the analyses that made its files, because those are activities, and `prov:used` its inputs: processed files, cards, meshes, designs and batches. An analysed SHPB test points at its current `dyn:SHPBAnalysisActivity` (`dyn:hasAnalysis`). Records written before have no analysis run, and their runs name a test with `prov:used` and a batch or a starting card with `prov:wasInformedBy`; readers take both (`run_inputs.run_tests`, `query.reference_check`), and the calibration shapes ask for at least one test by either link. `tests/ontology/test_prov_alignment.py` pins the rules above.

**Kept analyses (2026-12-19).** A test has one current analysis; analysing it again overwrites its record and processed files. Saving a calibration, a bounds card or a simulation therefore keeps the version it read: `kept_analyses.keep_run_inputs(run_folder)` copies the processed CSV and the whole test record to `<specimen>/analyses/<YYYYMMDD>_<sha8>/` (day of the analysis, start of the CSV's SHA-256), in the layout of the specimen folder, so the readers of a processed file work on the copy.  A calibration's validation set counts too: the files its card was scored on (`dyn:hasScoredFile`) are kept and, when replaced, unlinked like the files it read (H34, 2026-12-28).

- One copy per version, however many runs read it; a re-analysis no run read leaves none. A copy is checked against the recorded checksum each time a run finds it, and never rewritten.
- A version is kept only when the bytes on disk have the checksum the run recorded and the test's record describes that file and the analysis that made it. Otherwise the run is saved all the same and the log names the tests.
- A test can be analysed again between a run reading it and the run being saved. If no copy holds the version read, it exists nowhere: the file, its checksum and its analysis are taken out of the run's records (an ensemble's members too) and the test stays listed. `unkept_note` gives the sentence the export pages, the campaign report and the simulation log show, and `RunInputCheck.unlinked` repeats it when the run is opened. A run that was saved before and is written again in place keeps its links.
- Windows refuses to rename a folder while another program, such as a virus scanner, has a file in it open, so a new copy waits up to 5 s for its turn (2026-12-20; since 2026-12-28 the shared `dynamat.file_moves.rename_when_free`, which every writer that renames, replaces or moves a file uses). When a copy still fails, the run keeps its link to the current file, the log says why, and `unkept_note` tells the user: the next analysis of the test breaks that link. The copy is made if another run that read the same version is saved before.
- Records written before 2026-12-19 name no analysis run, so their versions cannot be kept until they get one.
- A copy is history. `record_files` is the walk behind the reference index, the instance index, `--validate` and the Inspect tab, and it does not enter `analyses/`; the consensus and the re-analysis read top-level records only. Use it, not `rglob`, for a new recursive search of the data tree.
- The next analysis of the test describes the kept versions in the new record (`add_kept_versions`): their file nodes, with the path inside `analyses/`, and the analysis runs that made them. A run's link to a replaced file so leads to its path and checksum. The test itself names only the current ones.
- Renumbering a specimen, merging two data trees and the export-boundary check read the copies on purpose. Deleting a test deletes its copies; deleting a run does not, because another run may have read the same version.

**Computed values (review finding H9, 2026-10-09).** `dyn:ComputedQuantityValueShape` (`qudt_shapes.ttl`) requires a `qudt:QuantityValue` the platform computes to carry `dc:source "Computed"^^xsd:string` and exactly one `prov:wasGeneratedBy` activity IRI. It has no target and applies only through `sh:node`, so it fires on a value that is present and never on a record that lacks it; today its consumers are the seven SHPB pulse values on `dyn:SHPBCompressionShape` (`hasPulseDuration`, `hasPulseLength`, `hasPulseSpeed`, `hasPulseStrainAmplitude`, `hasPulseStressAmplitude`, `hasPulseRiseTime`, `hasMeasuredWaveSpeed`) and, since 2026-12-10, the echo speed a test states on its transmission bar (`dyn:EchoSpeedValueShape`, which also accepts the bar's `"Consensus"` value), each in its own property shape so the result is a `Violation` naming the value, followed by the node shape's per-predicate results on the QV node (pyshacl `sh:detail`), and, since 2026-10-16, the two result shifts through `dyn:ShiftResultShape`: `dc:source "User"` (set by hand) or the computed stamp, `prov:wasGeneratedBy` the `dyn:ShiftSearchActivity` (or the test, for a legacy record's stored shift re-applied without a search). The literal must be typed: a plain `"Computed"` fails `sh:hasValue`.

The writers that produce these records require a creator and raise `ValueError` without one (`CalibrationTTLWriter`, `EnsembleRunner`, `write_bounds_derivation`, `fit.io.writer.write_outputs`, `run_specimen_simulation`); the GUI pages block with a "No User Selected" message first.

**Generated checks at the gate (2026-10-09).** Two more checks run inside `InputContract`, both generated from the ontology rather than written beside it, so the GUI and the gate agree on any ontology change:

- *Form rules.* `rule_conformance.check_rule_conformance` runs the `gui:` rules (`constraints/gui_*_rules.ttl`) over every in-scope record whose class has rules, through the Qt-free `ontology.rules.RuleEvaluator` (the same full pass and calculation settlement the form runs when it loads a record; a field the rules hid does not drive other rules), the same engines the form runs (`ConstraintManager`, `condition_evaluator`, `CalculationEngine` with uncertainty propagation, the QUDT façade, `GenerationEngine`). Each difference is a `Violation` whose source shape is the rule's URI: a field the rules hide is stored; a derived value or its `qudt:standardUncertainty` differs from the formula over the stored inputs, is missing although its inputs are stored, or is stored although an input is missing or no rule deriving it applies (the form clears it; decided 2026-10-09); a `gui:makeReadOnly` populated field differs from the selected individual; a generated ID does not match its template for the material (only when a generation rule applies: the form keeps a loaded record's ID, decided 2026-10-12); a value is one a filtered dropdown excludes. Tolerance: relative `1e-5`, absolute `1e-6` in the storage unit, and a stored uncertainty must equal the propagated one to 6 significant figures (the platform's precision rule, `ontology.core.precision`, decided 2026-10-12); a documented legacy branch still accepts the old 6-decimal rounding in any unit the widget offers, which 18 records on the 2026-10-12 tree need (the module docstring has the derivation). A new or changed rule is enforced with no code change.  *Recorded inputs (2026-12-28):* the bar wave speed is a consensus that moves as elastic tests are added, so a stored SHPB test's pulse duration and amplitudes are checked against the speed the test itself stores (`dyn:hasPulseSpeed`, declared by `gui:targetRecordsInput true` on `gui:shpb_calc_003`), and a stored speed the catalog no longer gives is an `Info`, not a `Violation`.  Values being entered (the form, the headless services) are still held to today's catalog.  `rule_conformance.check_record` is the per-record step on a values dict; the headless specimen save service (`dynamat.services.specimens`) runs it on the values a caller supplies, so a supplied derived value is judged by the gate's own comparison.
- *Storage units.* `dyn:hasUnit` is a measurement property's canonical **storage unit**, and `qudt:hasQuantityKind` its kind: every `qudt:QuantityValue` and every `dyn:BoundsQuantityValue` corridor stored on the property uses both, whatever unit the form displayed (display units are presentation only); a dimensionless one states `unit:UNITLESS`. `generated_shapes.build_unit_conformance_shapes` writes one SHACL node shape per annotated property (`sh:targetObjectsOf` the property, namespace `https://dynamat.utep.edu/ontology/generated#`); `InputContract` merges them into its shapes graph once per contract and never into the ontology graph. `gui.parsers.rdf_core.create_quantity_value` and `create_bounds_quantity_value` normalise to the storage unit on write and refuse a value they cannot convert (a corridor given no unit is in the storage unit). Until 2026-12-25 the shapes let any corridor through, and the bounds cards stored theirs with no unit or kind (`models/calibration/bounds/writer.py`, now from `model.param_map`).
- *Value roles (2026-12-10).* `generated_shapes.build_value_role_shapes` turns `dyn:hasValueRole` / `dyn:hasValueRoleOrder` into a `gen:role_<property>` shape (`sh:targetObjectsOf`; refuses a value typed with a role the property does not hold; none when it holds all three). `dyn:ValueRoleShape` (`shapes/qudt_shapes.ttl`) holds a value to one role class. How many values a property holds stays with its own definition (`owl:FunctionalProperty`, `dyn:OperatorValueShape`, the consensus runner's one Consensus rise time per bar system, `dyn:hasStrikerVelocity`'s one reading and one stamped determination): it is not one per role. A value with no role class (written before roles) passes both; requiring the role waits for the backfill of the stored tree (`tools/migrations/backfill_value_roles.py`, dry run by default).
- *File checksums (2026-12-15).* `payload_checksum` writes and compares `dyn:hasChecksum` + `dyn:hasChecksumAlgorithm` (`dyn:SHA256_Checksum`) on a `dyn:AnalysisFile`, and on the `prov:Usage` of a calibration run for each file it read. `dyn:ChecksumShape` refuses half of the pair or a malformed digest and `dyn:UsageShape` a usage without its input; neither asks for a checksum where there is none, so older records conform. A difference is logged and shown, never an error. A Parquet file whose bytes differ only because another pyarrow wrote it counts as the same when its CSV twin is the recorded one and holds the same numbers.
- *Card and mesh checksums (2026-12-22).* A card's checksum is of its values, not of its file (`card_digest`, algorithm `dyn:SHA256_ValueDigest`, whose description in `information_object_individuals.ttl` specifies the hashed text): the numbers under its model's parameter properties and its reference strain rate. Labels, stamps, uncertainties, applicability ranges and quality scores are left out, so a migration or a re-save that keeps the values keeps the checksum. `stamp_card_digest` sets it on a card; `payload_checksum.write_used_values` records it on the `prov:Usage` of a run that read the card (and, since 2026-12-28, of a bounds derivation on the card it started from), and `write_derivation` on the `prov:Derivation` of a card from its parent (`dyn:DerivationShape`). `read_used_files` returns the test files only, because kept copies and the run-input check are about them; `read_used_inputs` returns every file a run read, a mesh too. Every card writer stamps its card (single-seed, ensemble and fit through `CalibrationTTLWriter`, bounds through `write_bounds_derivation`); a bounds card is read with its checksum (`BoundsCardSummary.value_digest`, `ParameterBounds.value_digest`, computed on reading, stamped or not), and a calibration run records it beside `dyn:usedJCBounds` / `dyn:usedZABounds`; a Fork or Continue records its parent's (`CalibrationRunSummary.card_digest`). A bounds card saved through the catalog (the editor or `dynamat catalog`, `services.catalog.save_individual`) is stamped on every save since 2026-12-28; one saved before carries none until its next save, and a run that reads it still records the checksum it computed. `compare_run_inputs(..., cards=, cards_now=)` puts the cards in the reopen check (`RunInputCheck.cards`, `cards_changed`, `cards_missing`; `differences` is true when a file or a card is not what the run read).

**Stage shapes (2026-10-13).** Some records are entered in stages: an SHPB test's conditions and equipment are written from the lab log, and reviewed, before its signals are analysed.  The analysis requirements live in their own targeted shapes (`dyn:SHPBCompressionAnalysisShape`: the incident and transmitted detection parameters; `dyn:ReflectedDetectionRequiredConstraint`), and `dyn:SHPBCompressionSetupShape` is an untargeted *stage shape* that declares `dyn:replacesShape` on both.  A writer saving a setup record passes it to `InputContract.validate_graph(stage_shapes=[...])`: for that one validation the replaced shapes get `sh:deactivated true` and the stage shape takes their class targets (`record_stages.build_stage_shapes_graph`, cached per contract and stage set).  The setup shape requires `dyn:performedOn` and forbids every analysis output (`sh:maxCount 0` on the detection / segmentation / alignment links, the trust card, data series, analysis files), so a setup write cannot pass a partial analysis off as complete; `dyn:SHPBCompressionShape` (conditions, equipment, the computed pulse values) applies alongside.  `dynamat --validate` never activates a stage shape, so the full shapes still report a setup-only record; `record_stages.incomplete_records` finds it (a node of the stage's target classes holding none of the forbidden paths) and the report labels its file `[Incomplete] saved at the SHPB test setup stage`, with a count in the summary.

The hand-written field-applicability shapes these checks supersede were removed from `specimen_shapes.ttl` (heat treatment, surface finish, AM, casting, machining, build angle, and the forbidden-dimension branches of the cylindrical / cubic / dogbone shapes), so a finding is reported once. Shapes enforcing what no `gui:` rule declares stay: required dimensions, post-test dimension warnings, the composite phase recommendation, and `dyn:BatchInheritanceConstraint` (the batch-owned strip is policy in `query/batch_inheritance.py`, not a rule).

### Two SHACL engines

- **`SHACLValidator`** (`validation.py`) validates one graph with pyshacl's `inference='rdfs'` and no cross-file resolution. No save gate uses it any more, nor does `tools/validate_ttl.py` (which runs the GUI save gate on one file); its remaining caller is the `create_validator` factory, used only by `tests/ontology/test_validation.py` and `test_validation_shpb.py`. On a record that points into another file it reports false `sh:class` violations (a calibration card's `prov:wasGeneratedBy` activity lives in a sibling file, its `dyn:forMaterial` in the material catalog), and its RDFS inference sees only the subclass links present in the graph it is given.
- **`InputContract`** (`input_contract.py`) is the cross-file engine. It takes one graph, the loaded ontology (shapes + classes + catalog individuals), and validates a caller's data graph against it with a selective `rdfs:subClassOf` closure and `inference='none'` (full RDFS would also fire `rdfs:domain` and falsely multi-type instances whose properties declare several domains). `scope_to_data` keeps only violations whose focus node the caller wrote. `augment_with_external_types` adds `rdf:type` stubs for referenced catalog URIs so `sh:class` resolves without merging the ontology into the data (merging turns every catalog individual into a focus node: minutes instead of seconds). pyshacl runs the ontology's shapes plus the generated storage-unit shapes; a contract built with `from_ontology_manager` then runs the form-rule check over the same scope and adds its results to the same report. It deliberately does not pass pyshacl's `ont_graph` on top of a merged graph: pyshacl 0.30 then mis-validates `sh:node` on blank nodes. Consumers, all on the pre-augmented fast path (`augment_with_external_types` + `merge_ontology=False` + `scope_subjects`): the GUI form save gate `gui.parsers.rdf_core.validate_graph` (behind every `gui/parsers` writer; it takes its contract from `get_cached_contract`, one per ontology manager and reload, and converts the report with `ValidationReport.to_validation_result()` so the writers and the results dialog keep their severity-bucketed `ValidationResult`; `tools/validate_ttl.py` runs the same function on one file), the wizards' export gates, and `tree_validation.validate_data_tree`.
- **`validate_data_tree`** (`tree_validation.py`) parses every `*.ttl` under the given roots, groups the files into record chunks (one specimen folder with its tests and simulation runs, one material's calibration runs, one batch; a flat folder such as `individuals/` is one chunk), and runs `InputContract` once per chunk. References into other chunks resolve through `rdf:type` stubs from the ontology graph plus a tree-wide type index, so `sh:class` holds across files. Chunking rather than one merged graph matters for whole-graph SPARQL constraints: `dyn:EquipmentSamplingIntervalConstraint` compares every data series on the same equipment, and over the merged tree it flags series of different tests (452 false violations on the 2026-09-29 tree). Each result is attributed to the file(s) that hold its focus node (a blank-node focus, e.g. a `qudt:QuantityValue` or a `dyn:BoundsQuantityValue` corridor, maps to the file it was parsed from); identical results are kept once. A file that fails to parse is a file-level failure. During the pass rdflib's SPARQL parse is memoised (pyshacl re-sends the same query text per focus node; parsing was ~80 % of a 5-minute run; 95 s for 854 files with the cache). `dynamat --validate [PATH ...]` prints the report (per file, identical messages collapsed; then totals by top-level folder and by specimen material code) and exits 1 on any `sh:Violation` or unparseable file. Scanning a single file resolves only what the ontology and that file hold: validate the record folder to resolve its siblings.

The GUI form save gate moved from `SHACLValidator` onto `InputContract` in the H8 change (2026-09-30). Before it, the gate inlined ontology triples one hop from the record's object URIs, so `dyn:Specimen rdfs:subClassOf dyn:PhysicalObject` was visible but the next link to `dyn:Entity` was not, and `dyn:EntityShape` never fired on a specimen or an SHPB test. The same gap produced false `sh:class dyn:MeasurementEquipment` violations on SHPB data series whose `dyn:measuredBy` is a catalog `dyn:StrainGauge`: the gauge's `rdf:type dyn:StrainGauge` was inlined, but `dyn:StrainGauge` appears only in that inlined triple, not in the record, so its own `rdfs:subClassOf dyn:MeasurementEquipment` link never was. New code validates through `InputContract`, not `SHACLValidator`.

### GUI Constraints (`constraints/*.ttl`)

Behavior constraints that live outside SHACL — generation templates, dependency rules, read-only triggers. Parsed by `dynamat.ontology.rules.ConstraintManager`; executed against live widgets by `DependencyManager` and against stored records, at every save gate, by `RuleEvaluator` (see *Generated checks at the gate* above).

## Adding New Properties

The steps:

1. Decide the owning class and open `class_properties/<class>_class.ttl`.
2. For a measurement property: range `qudt:QuantityValue`, add `qudt:hasQuantityKind` + `dyn:hasUnit` (the canonical storage unit every stored value uses; the gate generates its unit shape from these two); the unit must be a dictionary member of that kind (`tests/ontology/qudt/test_qudt_dictionary.py` fails otherwise). Add `dyn:hasValueRole` (the role of an entered value: `dyn:SpecifiedValue`, `dyn:MeasuredValue` or `dyn:DeterminedValue`) and, if the property can hold values of several roles, `dyn:hasValueRoleOrder ( ... )` in the order readers take them (`tests/ontology/test_value_roles.py` fails on a measurement property without an entry role). A size of a lab part that can also be copied from a document takes `dyn:hasLiteratureValueRole dyn:SpecifiedValue`. For a plain scalar: range an XSD type. For an enumeration: range an ontology class with individuals declared in `class_individuals/`.
3. Add GUI annotations — at minimum `gui:hasDisplayName`, `gui:hasFormGroup`, `gui:hasDisplayOrder`, `gui:hasGroupOrder`. Optional extras: `gui:isReadOnly`, `gui:hasDefaultValue`, `gui:hasWidgetType`.
4. Add `rdfs:label` and `rdfs:comment` — both flow into the widget label / help text.
5. If validation is needed, add an `sh:property` block in the matching `shapes/<class>_shapes.ttl`.
6. Reload: `OntologyManager().reload_ontology()` picks up changes without restarting the app (in the GUI, the toolbar's Refresh Catalog).  All or nothing: a reload that raises, most often on a TTL file that does not parse, keeps the previous graph wired to every component and leaves `reload_count` unmoved.

Non-functional object properties (no `owl:FunctionalProperty`) automatically render as multi-select widgets.

A corridor-valued property (a lower/upper interval) ranges over `dyn:BoundsQuantityValue`.  A parameter property shared between a point-valued card and a corridor-valued bounds individual (the JC / ZA parameters, domain `owl:unionOf ( dyn:JCParameterCard dyn:JCParameterBounds )` and the ZA equivalent) ranges over the union `[ owl:unionOf ( qudt:QuantityValue dyn:BoundsQuantityValue ) ]`.  `dyn:BoundsQuantityValue` is deliberately not a subclass of `qudt:QuantityValue`: `dyn:QuantityValueShape` targets that class and requires one `qudt:numericValue`, and the input contract's manual subclass closure would sweep every corridor into it.  The form still picks the corridor widget from the class's SHACL shape (`sh:node dyn:BoundsQuantityValueShape`), not from the range; `tests/gui/core/test_bounds_form_widgets.py` guards that.

## Performance Considerations

Three cache layers.  The first two are invalidated by `manager.reload_ontology()` / `manager.clear_caches()`; the third never needs it:

- **Metadata cache** (in-memory) — `ClassMetadata` payloads keyed by class URI (see `cache/README.md`)
- **Query cache** (in-memory) — SPARQL query *results* keyed by query text + `initNs`; opt-in per call via `use_cache=True`
- **Compiled-query cache** (in-memory, always on) — the `prepareQuery` text→algebra translation, keyed on the prefixed query text.  Holds no results and is graph-independent, so it cannot go stale; `clear_caches()` deliberately leaves it intact.  This is the single largest startup win in the layer: compiling a short query costs ~20-50 ms against ~single-digit ms to evaluate it, so building the specimen form went from 124 compiles to 6 (~2.5 s saved).  See `query/README.md` for the thread-safety contract.

Inspect via `manager.get_statistics()` — `execution.cache_operations` carries hit ratios and per-cache sizes.

Downstream GUI components (`FormManager` form and metadata caches, and any future per-component cache) track staleness via `manager.reload_count` — an integer sentinel that bumps on every `reload_ontology()` call.  A consumer snapshots the value when it last populated its cache; on the next read, comparing the snapshot to the current `reload_count` tells it whether the ontology moved under it and a local invalidation is needed.  No observer pattern; no registration — the sentinel is the invalidation contract.

**Instance-index prefetch.**  `get_instance_index()` scans a directory of per-entity TTL folders and **blocks until that scan is complete**.  For the specimen tree that is ~850 ms warm and ~3.5 s cold — and the cold cost is per-file disk latency (184 files, 510 KB, ~19 ms each on first touch), not RDF parsing, so it does not shrink by making parsing faster.

`prefetch_instance_index()` starts the same scan on a background thread.  Call it as early as possible for indexes the GUI will need *later* but does not need in order to build itself; `MainWindow.__init__` does this for specimens.  A subsequent `get_instance_index()` for the same key waits for the in-flight scan and returns the finished builder, so:

- consumers need no refresh-on-ready wiring and can never render a partial list;
- a user who navigates faster than the scan waits, exactly as they did before;
- a prefetch failure is logged and swallowed — the first reader rebuilds synchronously.

Pair it with lazy acquisition at the consumer (see `SpecimenFormWidget.instance_query_builder`): prefetching still helps if the consumer grabs the index in its constructor, but only by the overlap window, whereas deferring the read to the point of *use* takes the scan off the startup path entirely.

**Instance-index refresh.**  Every later `get_instance_index()` refreshes the builder in place (`InstanceQueryBuilder.refresh`): it re-stats the indexed files, re-parses those that are new or whose `(st_mtime_ns, st_size)` changed, and drops the instances of files that vanished.  So a record written by a `dynamat` CLI in another process, or pulled from the hub, shows on the next read, and an edited record shows its new values only.  The stat pass costs about 0.1 s over the ~290 specimen records.  `disk_reload_count`, bumped by the GUI writers, is no longer needed to see a change; when it has moved the next read re-parses every file, which also catches a rewrite that kept size and mtime.

**Reverse-reference index.**  `get_reference_index(roots)` returns one shared `ReferenceIndex` per resolved root set: who points at a URI via `prov:used`, `prov:wasInformedBy`, `prov:hadMember`, `prov:wasDerivedFrom` or `dyn:usedDesign`.  Like the instance indices it re-stats its roots on every lookup and re-parses only files whose mtime or size changed; unlike them it ignores `disk_reload_count` altogether — headless calibration producers and a data-repo sync pull write TTLs without bumping it.  The first lookup parses the tree; an unchanged tree then costs a stat pass.  It survives `reload_ontology()` (records hold full URIs, not graph state).  See `query/README.md`.

**Best practices:**
1. Construct `OntologyManager` once per process; reuse.
2. Use `DomainQueries` / `InstanceQueryBuilder` over hand-rolled SPARQL.
3. Call `reload_ontology()` only when TTL files on disk actually changed.
4. Read an instance index where it is *used*, not in a constructor — and `prefetch_instance_index()` it at startup.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Form missing a field | Property lacks `gui:hasFormGroup` | Add the annotation — properties without `gui:hasFormGroup` are filtered out |
| Form not updating after TTL edit | Caches hold stale metadata | `manager.reload_ontology()` (or `clear_caches()` if graph unchanged) |
| Unit missing from a combo, or "unit not found" on conversion | Unit not in the curated QUDT dictionary | Add it to `qudt/qudt_units.ttl` or the lab extension file; `tools/check_qudt_dictionary.py --kind <Kind>` lists candidates (see `qudt/README.md`) |
| SHACL validation unexpected | `pyshacl` not installed, or shape misconfigured | `pip install pyshacl`; inspect the shape file in `shapes/` |
| SPARQL returns nothing | Prefixed URI not recognized | Use full URI, or verify `NamespaceManager` has the prefix registered |

## Dependencies

- **Upstream** (third-party):
  - `rdflib` — graph, SPARQL, TTL parsing
  - `pyshacl` (optional) — SHACL validation via `SHACLValidator` / `InputContract` (lazy import)
  - `numpy` — array conversion inside `QUDTConverter`
- **Internal**:
  - `dynamat.config` — supplies `Config.QUDT_UNITS_EXTENSION`, `Config.USE_SCHEMA_CACHE`, `USER_INDIVIDUALS_DIR` (the CLI resolves the default `--validate` roots; `tree_validation` reads only the record-collection folder names, e.g. `SPECIMENS_DIR.name`)
- **Downstream** (imports from this package):
  - `dynamat.gui.parsers` — `InstanceWriter`, `IndividualWriter` (uses `NamespaceManager`, `QUDTManager`)
  - `dynamat.gui.core` — `WidgetFactory`, `FormManager`, `DataHandler`
  - `dynamat.gui.builders` — form-building stack (consumes `PropertyMetadata`)
  - `dynamat.gui.widgets` — across the widget tree
  - `dynamat.mechanical.shpb` — SHPB core + I/O + metrics
  - `dynamat.models.calibration.pinn` — calibration pipeline (via `CalibrationExperimentLoader`)
  - `dynamat.gui.widgets.analysis` — wizard export gates (`InputContract`, re-exported by `analysis.shared`)
  - `dynamat.cli` — `--check-ontology` (loads the manager) and `--validate` (`validate_data_tree`)

## See Also

- [`docs/DOCUMENTATION_STANDARDS.md`](../../../docs/DOCUMENTATION_STANDARDS.md) — the standard this README conforms to
- Sub-package READMEs (see table above)
- Design docs in `improvements/` — phase-level plans for ontology refactors (PINN vocabulary, hybrid storage architecture, etc.)
- External vocabularies:
  - [QUDT](http://www.qudt.org/) — units + quantity kinds
  - [W3C SHACL](https://www.w3.org/TR/shacl/) — validation specification
  - [RDFLib](https://rdflib.readthedocs.io/) — Python RDF library
