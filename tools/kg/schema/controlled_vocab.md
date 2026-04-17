# Controlled Vocabulary for Docs Entity/Relation Extraction

Constrains the entity types and relation types used in docs_graph.json to prevent drift across extraction sessions.

## Entity Types

| Type | Description | Example |
|---|---|---|
| `module` | Python package or module | OntologyManager, SHPB Core |
| `class` | Python class | PulseDetector, WidgetFactory |
| `function` | Python function or method | create_quantity_value, align |
| `ontology_class` | OWL class from the ontology | dyn:Specimen, dyn:Material |
| `ontology_property` | OWL property | dyn:hasOriginalLength |
| `ontology_pattern` | A recurring design pattern | QuantityValue, MeasurementPattern |
| `rdf_construct` | RDF/SPARQL concept | BNode, SPARQL, Turtle |
| `data_format` | File format or data structure | TTL, CSV, JSON |
| `workflow` | Multi-step process | SHPB Analysis Pipeline |
| `component` | GUI or system component | FormBuilder, DependencyManager |
| `metric` | Quality or validity metric | FBC Plateau, GDI |
| `concept` | Domain concept | Equilibrium, Pulse Alignment |
| `external_tool` | External library or standard | QUDT, SHACL, PyQt6, RDFLib |
| `data_entity` | Domain data object | Specimen, Test, CalibrationActivity |

## Relation Types

| Relation | Description | Example |
|---|---|---|
| `uses` | A uses B | FormBuilder uses WidgetFactory |
| `produces` | A generates/outputs B | InstanceWriter produces TTL |
| `consumes` | A reads/inputs B | PulseDetector consumes RawSignal |
| `contains` | A structurally contains B | SHPB Module contains PulseAligner |
| `implements` | A implements pattern/interface B | rdf_core implements QuantityValue |
| `validates` | A validates B | SHACLValidator validates Specimen |
| `extends` | A extends/inherits B | SHPBCompression extends DynamicTest |
| `configures` | A configures/parameterizes B | CalibrationConfig configures JCCalibration |
| `transforms` | A transforms data into B | StressStrainCalculator transforms signals to curves |
| `depends_on` | A requires B | CalibrationExperimentLoader depends_on OntologyManager |
| `stored_as` | A is persisted/stored as B | QuantityValue stored_as BNode |
| `documented_in` | A is described in doc B | MeasurementPattern documented_in gui/parsers/README |
| `part_of` | A is part of workflow B | PulseAlignment part_of SHPBAnalysis |
| `equivalent_to` | A and B refer to the same thing | extract_numeric_value equivalent_to QV helper |

## Rules

1. Every entity must have exactly one type from the list above.
2. Every relation must use a relation type from the list above.
3. If an extracted relation does not fit any type, flag it with `"flagged": true` for manual review.
4. Entity IDs are canonicalized: lowercase, underscores for spaces, no special characters.
5. Duplicate entities across chunks are merged by canonical ID.
