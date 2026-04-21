# Ontology Cache

In-memory cache for ontology class, property, and QUDT metadata.

## Role in the Platform

Hot-path cache sitting between `OntologyManager` and the RDF graph.  Class metadata and property metadata are expensive to traverse — every form-building call would otherwise re-query the graph.  This module holds URI → payload dictionaries keyed by class, property, QUDT quantity kind, and QUDT unit, plus hit/miss counters for diagnostics.  The cache is intentionally **ontology-agnostic**: values are stored as opaque `Any`, so the cache does not need to change when the ontology schema evolves.  Extracted from `manager.py` for separation of concerns and testability.

## Ontology Terms Used

None — this module is ontology-agnostic.  Keys are URI strings, values are opaque payloads.  Semantics live in the consumer (`dynamat.ontology.manager`).

## Public API

Classes:
- `MetadataCache` — URI → metadata cache with hit/miss counters and category-scoped clear methods
- `CacheStats` — frozen snapshot of cache occupancy and counters returned by `MetadataCache.get_cache_stats()`

Both are re-exported from `dynamat.ontology.cache`.

## Usage

```python
from dynamat.ontology.cache import MetadataCache

cache = MetadataCache()

# Populate
cache.cache_class_metadata("https://dynamat.utep.edu/ontology#Specimen", metadata_obj)

# Read (bumps hit/miss counters)
md = cache.get_cached_class_metadata("https://dynamat.utep.edu/ontology#Specimen")

# Diagnostics
stats = cache.get_cache_stats()
print(f"{stats.classes_cached} classes, {stats.cache_hits} hits, "
      f"{cache.get_cache_hit_ratio():.1f}% hit ratio")

# Targeted invalidation (e.g. after reloading property definitions)
cache.clear_property_cache()
```

## Dependencies

- **Upstream** (what this module imports from):
  - Standard library only (`logging`, `typing`, `dataclasses`, `time`) — no `dynamat.*` imports
- **Downstream** (what imports this module):
  - `dynamat.ontology.manager` — primary consumer; populates and reads during form metadata construction
  - `dynamat.ontology.__init__` — re-export entry point
  - `dynamat.ontology.schema.gui_schema_builder` — consumes and populates the cache (cached payloads are `ClassMetadata` instances from `dynamat.ontology.schema.metadata`)

## Notes / Gotchas

- Values are stored as `Any`.  The cache will happily accept the wrong type — validation is the caller's responsibility.
- Hit/miss counters are **global across categories**, not per-category.  `get_cache_hit_ratio()` aggregates all four dictionaries.
- `clear_all_caches()` resets counters; the category-scoped clears (`clear_class_cache`, `clear_property_cache`, `clear_qudt_cache`) do **not** reset counters.
- `last_updated` is bumped by every write and by `clear_all_caches()`, but not by the category-scoped clears.

## See Also

- `src/dynamat/ontology/README.md`
- `src/dynamat/ontology/manager.py` — primary consumer and cache owner
