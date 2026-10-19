# Ontology Core

TTL loader, namespace registry, and the canonical RDF prefix table.

## Role in the Platform

Foundation layer of `dynamat.ontology`.  Holds two responsibilities so every reader, writer, and query in the platform sees the same graph and the same prefix resolution:

1. **`OntologyLoader`** walks a fixed dependency order (`core/` vocabulary → `class_properties/` → `shapes/` SHACL → `class_individuals/` → optional `user_data/individuals/`) and builds the populated `rdflib.Graph` every other module queries against.  Per-file parse errors are captured and the run continues; a consolidated `ValueError` is raised at the end listing every bad file, with the partially-populated graph still accessible for inspection.
2. **`NamespaceManager`** owns the canonical prefix → `rdflib.Namespace` registry.  Binds prefixes onto graphs before serialisation, resolves prefixed-URI strings (`dyn:Specimen`, `unit:MilliM`) into `rdflib.URIRef` values for triple construction, and extracts the inverse — the local-name fragment of any URI — via a pure staticmethod that every display / label / combo path in the platform delegates to.

The two TTL sources the loader picks up first — `DynaMat_core.ttl` and `annotation_vocabulary.ttl` — are co-located here so a load-order change and a schema change move together in git.

## Ontology Terms Used

This module does not reference specific classes or properties from Python — it **registers the prefix families** that every URI in the platform resolves against, and co-locates the core TTL vocabulary the loader picks up first.

Prefixes registered by `NamespaceManager`:

- `dyn:` — `https://dynamat.utep.edu/ontology#` — primary DynaMat namespace
- `gui:` — `https://dynamat.utep.edu/ontology/gui#` — form-annotation vocabulary
- `qudt:` — `http://qudt.org/schema/qudt/` — QUDT unit / quantity ontology
- `unit:` — `http://qudt.org/vocab/unit/` — specific unit individuals
- `qkdv:` — `http://qudt.org/vocab/quantitykind/` — quantity-kind URIs
- `sh:` — `http://www.w3.org/ns/shacl#` — SHACL shapes
- `dc:` — `http://purl.org/dc/terms/` — Dublin Core terms
- `dce:` — `http://purl.org/dc/elements/1.1/` — Dublin Core elements
- `prov:` — `http://www.w3.org/ns/prov#` — W3C PROV
- `dqv:` — `http://www.w3.org/ns/dqv#` — Data Quality Vocabulary
- `oa:` — `http://www.w3.org/ns/oa#` — Web Annotation
- `skos:` — `http://www.w3.org/2004/02/skos/core#` — SKOS
- Plus stdlib `rdf:`, `rdfs:`, `owl:`, `xsd:` (from `rdflib.namespace`)

Terms declared in the co-located TTL files:

- `qudt:QuantityValue` — external class declaration; imported from QUDT, re-declared locally so SHACL shapes can target it
- `gui:hasDisplayName`, `gui:hasDisplayOrder`, `gui:hasFormGroup`, `gui:hasGroupOrder`, `gui:allowsUserCreation`, `gui:isReadOnly` — GUI form-annotation properties consumed by the schema builder. Enumerated values are *not* among them: a dropdown's options come from the individuals of the property's range, or from a SHACL `sh:in` list. `gui:hasValidValues` was removed 2026-09-22 — nothing read it.
- `dyn:hasUnit` — annotation property; the default-unit hint read by the form builder for measurement widgets
- `dyn:appliesTo`, `dyn:hasDataSeries`, `dyn:hasUser` — core object properties that link tests, series, and activities
- **PROV-O alignment** — `dyn:hasUser rdfs:subPropertyOf prov:wasAssociatedWith` and `dyn:hasCreatedBy rdfs:subPropertyOf prov:wasAttributedTo`, with `dyn:User rdfs:subClassOf prov:Agent` and `dyn:Entity rdfs:subClassOf prov:Entity` (mirroring the existing `dyn:Activity rdfs:subClassOf prov:Activity`). The DynaMat terms stay primary (they carry the GUI annotations + domain/range the form builder reads); a PROV-aware consumer running RDFS inference derives the standard `prov:` triples for free. `dyn:hasModifiedBy` has no PROV-O equivalent and is intentionally left unmapped.

## Public API

Classes:

- `OntologyLoader` — walks the TTL tree, builds the populated graph, tracks per-file statistics
- `NamespaceManager` — prefix registry with prefix binding (`setup_graph_namespaces`), prefixed-URI resolution (`resolve_prefixed_uri`), local-name extraction (`extract_local_name`, the `resolve_prefixed_uri` inverse; a `@staticmethod` shared across the GUI and ontology layers for display-name derivation), and full-URI shape detection (`looks_like_uri`, a `@staticmethod` that centralises the platform-wide `'#' in s or '/' in s` idiom for URI-vs-literal branches)

TypedDicts (returned by `OntologyLoader.get_statistics()`):

- `LoaderStatistics` — parent payload with `configuration` / `execution` / `health` / `performance` sub-sections

Precision (`precision` submodule, not re-exported; Qt-free):

- `SIGNIFICANT_FIGURES` (6), `MAX_DECIMALS` (15) — the platform's one precision rule (decided 2026-10-12): a measured or derived number and its `qudt:standardUncertainty` are meaningful to 6 significant figures, on screen and on disk
- `decimals_for(value, significant=6, max_decimals=15) -> int` — spinbox decimal count that shows a value to 6 significant figures (calculation targets in `DependencyManager`, `UncertaintySpinBox`)
- `round_significant(value, significant=6) -> float` — the rounding `rdf_core` applies to a stored uncertainty and the save gate compares with
- `round_calculated(value) -> float` — a calculated field's value held to `decimals_for` decimals: the form's `DependencyManager` and the headless `RuleEvaluator` both round with it, so a form and a headless service store the same derived number (GUI-parity audit D3, 2026-10-19: the SHPB pulse duration was 0.1846034 ms headless, 0.184603 ms from the equipment form)

The three classes above are re-exported from `dynamat.ontology.core`.  Sub-section TypedDicts (`LoaderConfiguration`, `LoaderExecution`, `LoaderHealth`, `LoaderPerformance`, `LoadedFileEntry`, `FailedFileEntry`) are available via the `ontology_loader` submodule when callers need them for type annotations.

## Usage

```python
from dynamat.config import config
from dynamat.ontology.core import NamespaceManager, OntologyLoader

# Load every TTL file in the ontology tree
# (core → class_properties → shapes → class_individuals → user_data/individuals)
loader = OntologyLoader(config.ONTOLOGY_DIR)
graph = loader.load_ontology_files()

# Bind prefixes onto the graph so serialisation emits `dyn:Specimen`
# instead of the full URI.
nm = NamespaceManager(graph)
nm.setup_graph_namespaces(graph)

# Forward resolution — prefix/short form → rdflib.URIRef.
specimen_class = nm.resolve_prefixed_uri("dyn:Specimen")

# Inverse — local name of any URI shape.
NamespaceManager.extract_local_name("https://dynamat.utep.edu/ontology#A356")
# → 'A356'
NamespaceManager.extract_local_name("dyn:A356")
# → 'A356'

# Full-URI shape detection — for branches that need to know whether
# a string is a URIRef-able full URI vs a bare literal / prefixed short.
NamespaceManager.looks_like_uri("https://dynamat.utep.edu/ontology#A356")
# → True (full URI fragment form)
NamespaceManager.looks_like_uri("dyn:A356")
# → False (prefixed short — needs resolve_prefixed_uri first)
NamespaceManager.looks_like_uri("A356")
# → False (bare literal)

# Inspect load health.
stats = loader.get_statistics()
print(
    f"{stats['execution']['files_loaded']} files, "
    f"{stats['health']['success_rate']:.0%} success, "
    f"{stats['performance']['total_load_time_ms']:.1f} ms total"
)
```

## Dependencies

- **Upstream** (what this module imports from):
  - `rdflib` — graph, namespaces, URIRef
  - `dynamat.config` — supplies `USER_INDIVIDUALS_DIR` for the optional user-individuals pass
  - Standard library (`logging`, `pathlib`, `time`, `typing`)
- **Downstream** (what imports this module):
  - `dynamat.ontology.manager` — constructs both classes at session start
  - `dynamat.ontology` (package `__init__`) — re-exports `NamespaceManager` / `OntologyLoader` at the top of the package
  - `dynamat.ontology.query.sparql_executor` — injects the prefix block into every SPARQL query
  - `dynamat.ontology.query.domain_queries` — resolves prefixed URIs when building queries and extracts local names for display
  - `dynamat.ontology.qudt.qudt_converter` — uses `NamespaceManager` for Layer-2 URI resolution
  - `dynamat.ontology.schema.gui_schema_builder` — resolves prefixed URIs during form-metadata construction

## Notes / Gotchas

- **Partial loads are tolerated.**  `OntologyLoader` catches per-file parse errors, continues through the remaining files, and raises a consolidated `ValueError` at the end listing every bad file.  The partial graph stays on `self.graph` if the caller catches the error — useful when the bad file is one of a hundred instance individuals and the rest should still render.
- **`OntologyManager.reload_ontology()` zeroes every statistics counter** before reloading — a snapshot always reflects the most recent load in isolation, not cumulative history.
- **`NamespaceManager` does not bind prefixes on construction.**  Even when a graph is passed, callers must call `setup_graph_namespaces(graph)` explicitly.  The constructor only records the graph for `get_all_namespaces()`'s merge path.
- **`setup_graph_namespaces` forces `override=True, replace=True`** on every `g.bind` call.  rdflib 7.x auto-binds ~29 default prefixes on `Graph()` construction, including `dc → http://purl.org/dc/elements/1.1/` — colliding with our canonical `dc → http://purl.org/dc/terms/`.  Without the override flags rdflib silently renames our binding to `dc1` and serialized TTLs emit `dc1:source` instead of `dc:source`, which would break the consensus module's provenance writes and the KG bridge's prefixed-URI extraction.  Verified via `tests/ontology/core/test_namespace_manager.py::TestSetupGraphNamespaces::test_dc_binds_to_dcterms_not_dcelements`.
- **`get_all_namespaces` checks `if self.graph is not None`**, not `if self.graph`.  `rdflib.Graph.__bool__` returns `True` only when the graph contains triples — a truthy check would silently skip the merge for any graph supplied before its first triple was added.  The explicit `is not None` guarantees the merge fires the moment a graph is bound, regardless of triple count.  Verified via `tests/ontology/core/test_namespace_manager.py::TestGetAllNamespaces::test_with_empty_graph_still_merges`.
- **`resolve_prefixed_uri` falls back to `dyn:`** for bare local names without a prefix.  Callers that want strict resolution should pre-check the input contains `:`.
- **`extract_local_name` is a pure `@staticmethod`.**  Callable as `NamespaceManager.extract_local_name(uri)` without an instance.  Handles `#`-fragment URIs (`…#Specimen` → `Specimen`), path-style URIs (`…/MilliM` → `MilliM`), prefixed short forms (`dyn:Specimen` → `Specimen`), and bare local names (pass-through).  Any code that needs the local name of a URI — form labels, validation messages, combo-box display text — should delegate here instead of re-implementing `split('#')[-1]`.
- **TTL files co-located here** (`DynaMat_core.ttl`, `annotation_vocabulary.ttl`) are data, not code.  The loader is the only Python consumer; every other query / write layer reaches the terms through the loaded graph, never by re-parsing these files.
- **No per-directory READMEs inside `class_properties/` / `shapes/` / `class_individuals/`** — the top-level `ontology/README.md` carries the "TTL File Organization" and "Adding New Properties" sections.  This module's README covers only the loader + namespace layer, not the ontology schema itself.

## See Also

- `src/dynamat/ontology/README.md` — package-level overview and public API
- `src/dynamat/ontology/cache/README.md` — sibling module, similar shape
- `src/dynamat/ontology/manager.py` — primary consumer that glues core, cache, query, and schema together
