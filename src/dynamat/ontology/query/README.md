# Ontology Query

SPARQL execution, domain helpers, instance indexing, and calibration data assembly.

## Role in the Platform

The query layer sits above `core/` (graph + namespace manager) and `cache/` (metadata cache) and gives the GUI, SHPB pipeline, and PINN trainer a domain-specific query API that avoids writing SPARQL at the call site.  Six concerns live here:

1. **Low-level execution** (`SPARQLExecutor`) — runs SPARQL against the main ontology graph with automatic `PREFIX` injection from `NamespaceManager`, always-on compiled-query memoisation, and opt-in result caching.  `OntologyManager.reload_ontology()` / `clear_caches()` invalidate the result cache automatically; the compiled-query cache is graph-independent and needs no invalidation.  See the two cache bullets under *Notes / Gotchas*.
2. **Domain queries** (`DomainQueries`) — wraps the executor with material / specimen / test / series-type lookups that callers use as ordinary Python method calls.  Delegates URI resolution to `NamespaceManager` and unit-symbol lookups to `QUDTManager`.  Also hosts a small unit-resolution façade (`get_property_unit`, `get_property_quantity_kind`, `convert_property_to_si`, `convert_property_from_si`, plus the kind-level `get_si_unit_for_quantity_kind` / `find_compositional_unit`) backed by a lazy `PropertyUnitResolver` — single instantiation site shared by every consumer that needs SI conversion against `dyn:hasUnit`.
3. **SHPB domain queries** (`SHPBDomainQueries`) — specialised batch queries for the SHPB testing setup: bar geometry + material elastic properties (one call), specimen geometry + standard uncertainties, gauge calibration properties, equipment-link resolution from a test instance.  Independent of `DomainQueries`; consumed by `mechanical.shpb.metrics.bridge` and `mechanical.shpb.io.calculator_builder` to drop their previously-duplicated `_lookup_material_properties` / `_lookup_bar_density` blocks.
4. **Instance indexing** (`InstanceQueryBuilder`) — scans per-specimen TTL folders, builds a lightweight in-memory index graph separate from the main ontology graph, and provides lazy TTL re-parsing via `load_full_instance_data()`.
5. **Value coercion** (`extract_numeric_value`, `extract_uncertainty_value`) — tolerant adapters for the dual "QV dict vs bare scalar vs rdflib value" shape the read path can produce.  Used by every downstream consumer that might receive either.  The same module holds the one bounds-BNode reader (`is_bounds_bnode`, `extract_bounds_dict`) shared by `OntologyManager.get_individual_property_values` and the GUI's `IndividualWriter.read_individual_data`.
6. **Calibration datasets** (`CalibrationExperimentLoader`) — bridges the ontology (specimen catalog + test instances + DQV trust cards + JC bounds) and the PINN trainer by assembling a self-contained `CalibrationDataset` per material.

The forward-looking storage architecture (TTL + SQLite + Parquet/HDF5) is documented in [`hybrid_storage_architecture.md`](hybrid_storage_architecture.md) co-located in this directory.  Phase 2 is realised today via the in-memory rdflib index; SQLite remains a planned migration.

## Ontology Terms Used

Classes:
- `dyn:Specimen`, `dyn:MechanicalTest`, `dyn:SHPBCompression` — instance-level targets of queries
- `dyn:Material` — returned by domain material queries
- `dyn:SeriesType`, `dyn:DataSeries`, `dyn:RawSignal`, `dyn:ProcessedData` — CSV-to-RDF metadata
- `dyn:SpecimenBatchID` — optional batch-level filter
- `dyn:AnalysisFile` — processed CSV path resolution in the calibration loader
- `dyn:ScienceTrustCard`, `dyn:JCParameterBounds` — DQV gating + PINN bounds resolution
- `qudt:QuantityValue` — read via `_extract_quantity_value` into a `QuantityValueDict`

Properties (selected, full list in each submodule docstring):
- `dyn:hasMaterial`, `dyn:hasMaterialName`, `dyn:hasSpecimenID`, `dyn:hasShape`, `dyn:hasSpecimenBatchID`, `dyn:hasManufacturedDate`
- `dyn:hasSHPBCompressionTest`, `dyn:hasTestID`, `dyn:hasIncidentBar`, `dyn:hasTransmissionBar`, `dyn:hasTestType`
- `dyn:hasOriginalLength`, `dyn:hasOriginalDiameter`, `dyn:hasOriginalHeight`
- `dyn:hasDensity`, `dyn:hasSpecificHeat`, `dyn:hasMeltingPoint`, `dyn:hasElasticModulus`
- `dyn:hasScienceTrustCard`, `dyn:hasScienceWindowStart`, `dyn:hasScienceWindowEnd`
- `dyn:hasRawSeries`, `dyn:hasProcessedSeries`, `dyn:hasDefaultColumnName`, `dyn:hasLegendTemplate`, `dyn:requiresStrainGauge`
- `dyn:hasFilePath`, `dyn:hasFileFormat`, `dyn:hasAnalysisFile`
- `dyn:hasTargetMaterial`, `dyn:hasMaterialClass`, `dyn:hasJCYieldStrength`, `dyn:hasHardeningConstant`, `dyn:hasJCHardeningExponent`, `dyn:hasStrainRateCoefficient`, `dyn:hasThermalSofteningCoefficient` (A/n are gray-zone JC subproperties of the shared material parents)
- `qudt:numericValue`, `qudt:unit`, `qudt:hasQuantityKind`, `qudt:standardUncertainty`, `qudt:symbol`, `qudt:lowerBound`, `qudt:upperBound`
- `dqv:hasQualityMeasurement`, `dqv:isMeasurementOf`, `dqv:value`, `dqv:hasQualityAnnotation`
- `oa:hasBody`, `dc:source`, `prov:wasGeneratedBy`
- `gui:hasDisplayName`, `rdfs:label`, `rdfs:comment`, `rdfs:subClassOf`, `rdf:type`, `owl:Class`

## Public API

Classes:
- `SPARQLExecutor` — low-level SPARQL runner with prefix injection + opt-in cache
- `DomainQueries` — high-level material / specimen / test / series queries
- `SHPBDomainQueries` — SHPB-specialised batch queries (bar / specimen / material / gauge property lookups)
- `InstanceQueryBuilder` — in-memory TTL index with lazy full-load
- `CalibrationExperimentLoader` — PINN dataset builder

Dataclasses (returned by `CalibrationExperimentLoader.load`):
- `CalibrationDataset` — top-level payload (material props, tests, manifest, JC bounds, `edot_ref` from the bounds card's `dyn:hasReferenceStrainRate` annotation when present, normalisation ranges)
- `TestData` — per-test array bundle
- `TestManifestEntry` — per-test audit record (included + excluded)
- `ParameterBounds` (re-exported from `dynamat.models.constitutive`) — the model-agnostic `(lower, upper)` corridor; dict-backed, keyed by the resolved model's `param_names`. Resolved via `load(model="johnson_cook" | "zerilli_armstrong")`; a selector-driven family (ZA) picks its FCC/BCC variant from the material's `dyn:hasCrystalStructure`.

Functions:
- `discover_elastic_tests(elastic_dir)` — standalone filesystem walker for elastic bar-to-bar tests, independent of the ontology graph
- `extract_numeric_value(value)` — coerce QV dict / rdflib value / scalar to `float`
- `extract_uncertainty_value(value)` — extract positive standard uncertainty from a QV dict
- `is_bounds_bnode(graph, node)` — `True` for a BNode carrying `qudt:lowerBound`
- `extract_bounds_dict(graph, bnode)` — read a `qudt:lowerBound` / `qudt:upperBound` BNode into the `'bounds'` dict (`lower_bound`, `upper_bound`, optional `unit` / `quantity_kind`)

All 14 names are re-exported from `dynamat.ontology.query`.

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.ontology.query import (
    CalibrationExperimentLoader,
    InstanceQueryBuilder,
    discover_elastic_tests,
    extract_numeric_value,
)

om = OntologyManager()

# Domain queries — high-level, no SPARQL at the call site
dq = om.domain_queries                       # DomainQueries instance
materials = dq.get_available_materials()
series = dq.get_series_metadata_for_shpb()   # widget-ready metadata

# Unit resolution façade — backed by a lazy PropertyUnitResolver
unit = dq.get_property_unit("dyn:hasOriginalLength")     # "unit:MilliM"
si   = dq.convert_property_to_si(10.0, "dyn:hasOriginalLength")  # 0.01 (m)
back = dq.convert_property_from_si(si, "dyn:hasOriginalLength")  # 10.0 (mm)
qk   = dq.get_property_quantity_kind("dyn:hasOriginalCrossSection")  # ".../quantitykind/Area"
si_u = dq.get_si_unit_for_quantity_kind(qk)                           # ".../unit/M2"
mm2  = dq.find_compositional_unit("unit:MilliM", qk, power=2)          # ".../unit/MilliM2"
# Properties without dyn:hasUnit log a one-shot warning and pass values through.

# SHPB-specialised batch queries — drops the duplicated lookups
# previously inlined in shpb/metrics/bridge.py and shpb/io/calculator_builder.py.
sq = om.shpb_queries                         # SHPBDomainQueries instance
bar  = sq.get_bar_properties("dyn:IncidentBar_SC350_8ft_0375in")
spec = sq.get_specimen_geometry("dyn:DYNML_A356_0001")    # geometry + _unc
mat  = sq.get_specimen_material_properties("dyn:A356")
gauge = sq.get_gauge_properties("dyn:StrainGauge_SHPB_Inc")
equip = sq.get_test_equipment_uris("dyn:DYNML_A356_0001_SHPBTest")

# Instance indexing — scan once, query many times
qb = InstanceQueryBuilder(om)
qb.scan_and_index(
    entity_dir=config.SPECIMENS_DIR,
    class_uri="https://dynamat.utep.edu/ontology#Specimen",
    file_pattern="*_specimen.ttl",
)
specimens = qb.find_all_instances("https://dynamat.utep.edu/ontology#Specimen")
# Lazy full graph load for one instance
full = qb.load_full_instance_data(specimens[0]["uri"])

# Calibration dataset (PINN) — Johnson-Cook by default
loader = CalibrationExperimentLoader(om)
dataset = loader.load("dyn:A356")
print(f"{len(dataset.tests)} tests, {dataset.jc_bounds.level=}")

# Zerilli-Armstrong: variant resolved from the material's crystal structure
za_dataset = loader.load("dyn:A356", model="zerilli_armstrong")
print(za_dataset.jc_bounds["C1"])     # (lower, upper) for the FCC C1 corridor

# Value coercion — accepts whatever shape the read path returned
from rdflib import Literal
extract_numeric_value(Literal("6.35"))                               # 6.35
extract_numeric_value({"value": 6.35, "unit": "unit:MilliM"})        # 6.35

# Standalone filesystem walker for elastic tests (no ontology needed)
from dynamat.config import config
elastic = discover_elastic_tests(config.ELASTIC_DIR)
```

## Dependencies

- **Upstream** (imports from):
  - `rdflib` — graph parsing, SPARQL, namespaces
  - `numpy` — arrays inside `CalibrationExperimentLoader`
  - `dynamat.config` — `SPECIMENS_DIR`, `ELASTIC_DIR`
  - `dynamat.ontology.core` — `NamespaceManager` for prefix resolution
  - `dynamat.ontology.cache` — `MetadataCache` (indirect, via `OntologyManager`)
  - `dynamat.ontology.qudt` — `QUDTManager` + `QUDTConverter` for unit handling
  - `dynamat.ontology.types` — `QuantityValueDict` canonical shape
- **Downstream** (imported by):
  - `dynamat.ontology.manager` — owns `DomainQueries`, `SHPBDomainQueries`, and `SPARQLExecutor` instances
  - `dynamat.ontology.__init__` — re-exports for convenience
  - `dynamat.ontology.schema.gui_schema_builder` — uses the SPARQL executor
  - `dynamat.gui.widgets.analysis.shpb.pages.*` — `extract_numeric_value`, `discover_elastic_tests`, `InstanceQueryBuilder`
  - `dynamat.gui.widgets.analysis.strength_model_calibration.*` — `CalibrationExperimentLoader`
  - `dynamat.gui.widgets.forms.specimen_form` — `InstanceQueryBuilder`
  - `dynamat.mechanical.shpb.metrics.bridge` — `extract_numeric_value`, `SHPBDomainQueries` (consumes via `om.shpb_queries`)
  - `dynamat.mechanical.shpb.io.calculator_builder` — `SHPBDomainQueries` (planned: replaces inline material lookup during the io pass)

## Notes / Gotchas

- **`SPARQLExecutor` holds two independent caches; only one needs invalidating.**
  - *Result* cache (`_query_cache`, opt-in via `use_cache=True`) — holds query answers, so it **does** go stale on graph edits.  It has no auto-invalidation of its own: invalidation is driven by `OntologyManager.reload_ontology()` / `clear_caches()`, which both call `sparql_executor.clear_cache()`.  Ad-hoc callers do not need to invalidate by hand.
  - *Compiled-query* cache (`_prepared_cache`, always on) — holds the `prepareQuery` text→algebra translation keyed on the **prefixed** query text, so the namespace table is part of the key.  Graph-independent and therefore never stale; `clear_cache()` deliberately leaves it alone.  Use `clear_prepared_cache()` only in tests or when measuring cold compile cost.  Bounded at `_MAX_PREPARED_QUERIES` (256) since structural f-string interpolation can mint unbounded distinct query strings.
- **`prepareQuery` is not thread-safe — route every compile through `SPARQLExecutor._prepare`.**  It is pyparsing underneath, and concurrent compiles raise either `RuntimeError: dictionary changed size during iteration` (packrat eviction) or `TypeError: <lambda>() missing 1 required positional argument` (parse-action reentrancy).  The module-level `_PREPARE_LOCK` serialises compilation; the cache-hit path stays lock-free, so a warm query never takes the lock.  Note the `ParserElement.enable_packrat(None, force=True)` call in `dynamat/__main__.py` addresses only the *first* failure mode, and only when the process started through `__main__` — it is not a substitute.  Pinned by `TestPreparedQueryCache::test_concurrent_use_is_safe`.  **Still exposed:** `InstanceQueryBuilder` calls `prepareQuery` directly against its own index graph and does not take this lock, so a compile there can still race one elsewhere.  Trigger to fix: any code path that queries the instance index off the GUI thread.
- **Compiling dominates evaluating for short queries against this graph** — roughly 20-50 ms to compile versus single-digit ms to evaluate, and the 36-prefix `PREFIX` block prepended to every query accounts for ~70% of that compile.  Building the specimen form once compiled 6 distinct query strings 124 times before `_prepared_cache` existed (~2.5 s of pure re-compilation).  Prefer reusing a query string over hand-rolling near-identical variants.
- **OPTIONAL-clause unbound variables are *absent* from result rows, not present-as-`None`.**  rdflib 7.x's `row.asdict()` drops unbound variables entirely, and `SPARQLExecutor._process_query_results` faithfully forwards this.  Read OPTIONAL variables with `result.get("key", default)` — direct subscript (`result["key"]`) raises `KeyError`.  This is load-bearing: ~20 sites in `domain_queries.py` / `shpb_domain_queries.py` / `gui_schema_builder.py` rely on the default fallback in `.get(key, default)` (e.g. `int(result.get('groupOrder', 999))` expects `999` when the OPTIONAL didn't match — not `None`, which `int()` rejects).  Wiring the executor to emit `None` for unbound vars was attempted in a draft of commit `<this-commit>` and reverted after it broke this default-fallback pattern across the layer.  Pinned by `tests/ontology/query/test_sparql_executor.py::TestResultValueConversion::test_optional_missing_var_is_omitted`.
- **`InstanceQueryBuilder` has its own graph.** The index lives in a separate `rdflib.Graph` instance, *not* the main ontology graph.  Queries against the index go directly to that graph — they do **not** flow through `SPARQLExecutor`.  This is deliberate: the index is session-scoped and rebuildable, not an ontology extension.
- **`CalibrationExperimentLoader._load_specimen_files` side-effects the main ontology graph.** It parses specimen TTL files directly into `om.loader.graph` so subsequent SPARQL queries see the data.  A guard set prevents re-parsing within a session.  See the `Notes` block on `load()`.
- **SPARQL f-string interpolation.** Most queries in this package build SPARQL via f-strings with URIs / literal values interpolated directly.  This is a latent injection vector when callers ever pass untrusted input.  Tracked in `memory/project_sparql_fstring_hardening.md`; the canonical fix is `rdflib.plugins.sparql.prepareQuery(...)` + `initBindings` (already the correct pattern in `SPARQLExecutor.execute_query`).  Deferred from the documentation passes.
- **DQV gating short-circuits when no criteria are supplied.** `CalibrationExperimentLoader._apply_quality_gate` returns `(True, None, {}, set())` when both criteria dicts are empty — the DQV SPARQL is only fired when the caller actually asks for gating.
- **`_to_float` was consolidated** into `extract_numeric_value` in `quantity_helpers`; the latter now handles `decimal.Decimal` and rdflib `toPython()` in addition to QV dicts and scalars.  One canonical coercion function platform-wide.
- **One bounds reader, in the ontology layer.** `extract_bounds_dict` is the inverse of `gui.parsers.rdf_core.create_bounds_quantity_value`; it lives here, not in `gui/parsers`, so `OntologyManager.get_individual_property_values` (population rules filling a `BoundsQuantityValueWidget` corridor) and `IndividualWriter.read_individual_data` share it without the ontology layer importing `dynamat.gui`.  A dimensionless corridor has no `qudt:unit` triple and its dict has no `unit` key (never `unit:UNITLESS`).  `InstanceQueryBuilder._extract_bounds_quantity_value` is still a separate copy tagged `'bounds_quantity_value'`; folding it in changes the index path's pattern tag and is left for the queued pattern-string consolidation.
- **`QuantityValueDict` canonical home is `dynamat.ontology.types`** (not this package).  The read path in `InstanceQueryBuilder._extract_quantity_value` populates every required + optional key of that TypedDict.
- **Unit-resolution façade emits a one-shot `logger.warning` per missing `dyn:hasUnit` annotation.**  SHACL does not enforce that annotation today (see `qudt_shapes.ttl` — only the `qudt:QuantityValue` BNode shape is enforced), so missing-unit cases must surface explicitly without spamming logs.  The warning is gated by `_warned_missing_units: set[str]`; the value is still passed through unchanged so callers do not crash mid-calculation.  Every in-tree consumer (`gui/dependencies/dependency_manager`, `mechanical/shpb/metrics/bridge`, `gui/widgets/shpb/pages/equipment_page`, `gui/widgets/shpb/pages/results_page`) now goes through this façade — escalating to a hard raise on missing-unit is a single-method change once any annotation gaps are closed.
- **Direct unit conversions (no property lookup) keep using `QUDTConverter` directly.**  When the call site already knows the unit (e.g. `unit:MicroSEC` for sample-time arrays), going through the façade adds no value — instantiate a `QUDTConverter` against `ontology_manager.qudt_manager` and call `to_si`/`array_to_si` with the unit URI.

## See Also

- [`hybrid_storage_architecture.md`](hybrid_storage_architecture.md) — forward-looking storage design (co-located)
- `src/dynamat/ontology/README.md` — top-level ontology module overview
- `src/dynamat/ontology/core/README.md` — sibling module (graph + namespace manager)
- `src/dynamat/ontology/cache/README.md` — sibling module (metadata cache)
- `src/dynamat/ontology/qudt/README.md` — sibling module (units + conversion)
- `src/dynamat/ontology/consensus/README.md` — sibling module (inverse-variance aggregation)
- `memory/project_sparql_fstring_hardening.md` — tracked hardening task
