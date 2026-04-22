# Ontology Core

TTL loader, namespace registry, and the core DynaMat RDF vocabulary.

## Role in the Platform

Foundation layer of the ontology package.  Owns two independent responsibilities:

1. **Loading** — `OntologyLoader` walks a fixed dependency order (core vocabulary → class properties → SHACL shapes → individuals) and builds a populated `rdflib.Graph`.  Per-file parse failures are tracked without aborting the run; the loader raises a consolidated `ValueError` at the end if any file was bad, leaving the partial graph accessible for inspection.
2. **Namespace registry** — `NamespaceManager` owns the canonical prefix → `rdflib.Namespace` table for the platform, binds those prefixes onto graphs before serialisation, and resolves prefixed URI strings (`'dyn:Specimen'`, `'unit:MilliM'`) into `rdflib.URIRef` values for the writer and query layers.

Co-located with the two authoritative TTL sources (`DynaMat_core.ttl`, `annotation_vocabulary.ttl`) — code and schema live side-by-side so a load order change and a schema change move together in git.

## Ontology Terms Used

This module does not reference specific classes or properties — it registers the **prefix families** under which every URI in the platform lives.

Prefixes registered by `NamespaceManager`:

- `dyn:` — `https://dynamat.utep.edu/ontology#`
- `gui:` — `https://dynamat.utep.edu/ontology/gui#`
- `qudt:` — `http://qudt.org/schema/qudt/`
- `unit:` — `http://qudt.org/vocab/unit/`
- `qkdv:` — `http://qudt.org/vocab/quantitykind/`
- `sh:` — `http://www.w3.org/ns/shacl#`
- `dc:` — `http://purl.org/dc/terms/`
- `prov:` — `http://www.w3.org/ns/prov#`
- `dce:` — `http://purl.org/dc/elements/1.1/`
- `dqv:` — `http://www.w3.org/ns/dqv#`
- `oa:` — `http://www.w3.org/ns/oa#`
- `skos:` — `http://www.w3.org/2004/02/skos/core#`
- Plus the stdlib `rdf:`, `rdfs:`, `owl:`, `xsd:` (from `rdflib.namespace`)

## Public API

Classes:
- `OntologyLoader` — walks the TTL tree, builds a populated graph, tracks per-file statistics
- `NamespaceManager` — prefix registry with prefix binding, prefixed-URI resolution (`resolve_prefixed_uri`), and local-name extraction (`extract_local_name`, the `resolve_prefixed_uri` inverse; staticmethod, shared across GUI and ontology layers for display-name derivation)

TypedDicts (return shape of `OntologyLoader.get_statistics()`):
- `LoaderStatistics` — parent payload with `configuration` / `execution` / `health` / `performance` sub-sections

All three are re-exported from `dynamat.ontology.core`.  Sub-section TypedDicts (`LoaderConfiguration`, `LoaderExecution`, `LoaderHealth`, `LoaderPerformance`, `LoadedFileEntry`, `FailedFileEntry`) are available via the `ontology_loader` submodule if a caller needs them.

## Usage

```python
from rdflib import Graph

from dynamat.config import config
from dynamat.ontology.core import NamespaceManager, OntologyLoader

# Load every TTL file in the ontology tree (core → class_properties → shapes → individuals)
loader = OntologyLoader(config.ONTOLOGY_DIR)
graph = loader.load_ontology_files()

# Bind prefixes onto the graph so serialisation emits `dyn:Specimen` instead of full URIs
nm = NamespaceManager(graph)
nm.setup_graph_namespaces(graph)

# Resolve a prefixed URI for writing triples
specimen_uri = nm.resolve_prefixed_uri("dyn:Specimen")

# Inspect load health
stats = loader.get_statistics()
print(f"{stats['execution']['files_loaded']} files, "
      f"{stats['health']['success_rate']:.0%} success, "
      f"{stats['performance']['total_load_time_ms']:.1f} ms total")
```

## Dependencies

- **Upstream** (what this module imports from):
  - `rdflib` — graph, namespaces, URIRef
  - `dynamat.config` — supplies `USER_INDIVIDUALS_DIR` for the optional user-individuals pass
  - Standard library (`logging`, `pathlib`, `time`, `typing`)
- **Downstream** (what imports this module):
  - `dynamat.ontology.manager` — primary consumer; constructs both classes
  - `dynamat.ontology` (package `__init__`) — re-export entry point
  - `dynamat.ontology.query.sparql_executor` — injects prefix block into SPARQL queries
  - `dynamat.ontology.query.domain_queries` — resolves prefixed URIs
  - `dynamat.ontology.schema.gui_schema_builder` — resolves prefixed URIs during form-metadata construction

## Notes / Gotchas

- **Partial loads are tolerated**: `OntologyLoader` continues on per-file parse errors and raises a consolidated `ValueError` at the end.  The partial graph remains on `self.graph` if the caller catches the error.
- **`reload_ontology()` zeroes every statistics counter** before reloading — a snapshot always reflects the most recent load in isolation, not cumulative history.
- **`NamespaceManager` does not bind prefixes on construction** — even when a graph is passed, you must call `setup_graph_namespaces(graph)` explicitly.  The constructor only records the graph for the `get_all_namespaces()` merge path.
- **`resolve_prefixed_uri` falls back to `dyn:`** for bare local names without a prefix — callers that want strict resolution should pre-check the input contains `:`.
- **`extract_local_name` is a pure staticmethod** — callable as `NamespaceManager.extract_local_name(uri)` without an instance.  Handles `#`-fragment URIs (`…#Specimen` → `Specimen`), path-style URIs (`…/MilliM` → `MilliM`), prefixed short forms (`dyn:Specimen` → `Specimen`), and bare local names (pass-through).  Any code that needs the local name of a URI — form labels, validation messages, combo-box display text — should delegate here instead of re-implementing `split('#')[-1]`.
- **TTL files co-located here** (`DynaMat_core.ttl`, `annotation_vocabulary.ttl`) are data, not code.  The loader is the only Python consumer; every other query/write layer goes through the loaded graph.

## See Also

- `src/dynamat/ontology/README.md`
- `src/dynamat/ontology/cache/README.md` — sibling module, similar shape
- `src/dynamat/ontology/manager.py` — primary consumer that glues core, cache, query, and schema together
