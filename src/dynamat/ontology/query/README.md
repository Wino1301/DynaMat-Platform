# Ontology Query

SPARQL execution, domain helpers, instance indexing, and calibration data assembly.

## Role in the Platform

The query layer sits above `core/` (graph + namespace manager) and `cache/` (metadata cache) and gives the GUI, SHPB pipeline, and PINN trainer a domain-specific query API that avoids writing SPARQL at the call site.  Nine concerns live here:

1. **Low-level execution** (`SPARQLExecutor`) — runs SPARQL against the main ontology graph with automatic `PREFIX` injection from `NamespaceManager`, always-on compiled-query memoisation, and opt-in result caching.  `OntologyManager.reload_ontology()` / `clear_caches()` invalidate the result cache automatically; the compiled-query cache is graph-independent and needs no invalidation.  See the two cache bullets under *Notes / Gotchas*.
2. **Domain queries** (`DomainQueries`) — wraps the executor with material / specimen / test / series-type lookups that callers use as ordinary Python method calls.  Delegates URI resolution to `NamespaceManager` and unit-symbol lookups to `QUDTManager`.  Also hosts a small unit-resolution façade (`get_property_unit`, `get_property_quantity_kind`, `convert_property_to_si`, `convert_property_from_si`, plus the kind-level `get_si_unit_for_quantity_kind` / `find_compositional_unit`) backed by a lazy `PropertyUnitResolver` — single instantiation site shared by every consumer that needs SI conversion against `dyn:hasUnit`.
3. **SHPB domain queries** (`SHPBDomainQueries`) — specialised batch queries for the SHPB testing setup: bar geometry + material elastic properties (one call), specimen geometry + standard uncertainties, gauge calibration properties, equipment-link resolution from a test instance.  Independent of `DomainQueries`; consumed by `mechanical.shpb.metrics.bridge` and `mechanical.shpb.io.calculator_builder` to drop their previously-duplicated `_lookup_material_properties` / `_lookup_bar_density` blocks.
4. **Instance indexing** (`InstanceQueryBuilder`) — scans per-specimen TTL folders, builds a lightweight in-memory index graph separate from the main ontology graph, and provides lazy TTL re-parsing via `load_full_instance_data()`.
5. **Measurement reading and value coercion** (`quantity_helpers`) — the single reader for a measurement BNode: `extract_measurement_dict` dispatches a `dyn:BoundsQuantityValue` corridor to `extract_bounds_dict` and a `qudt:QuantityValue` point value to `extract_quantity_value_dict`, both returning a `QuantityValueDict`.  Every reader in the platform delegates to it (`InstanceQueryBuilder`, `merge_batch_inherited`, `OntologyManager.get_individual_property_values`, the GUI's `IndividualWriter.read_individual_data`, the SHPB `TestTTLLoader`).  Alongside it, `extract_numeric_value` / `extract_uncertainty_value` are tolerant adapters for the dual "QV dict vs bare scalar vs rdflib value" shape the read path can produce.
6. **Calibration datasets** (`CalibrationExperimentLoader`) — bridges the ontology (specimen catalog + test instances + DQV trust cards + JC bounds) and the PINN trainer by assembling a self-contained `CalibrationDataset` per material.
7. **Form-field defaults** (`form_defaults`) — `class_defaults(om, class_uri)` reads every form property's `gui:hasDefaultValue`, typed as its widget reads it back (a measurement becomes a `QuantityValueDict` in the property's `dyn:hasUnit`); `link_defaults(graph, link_property)` reads the per-link overrides an object property declares as a blank-node `gui:hasDefaultValue` (`dyn:hasReflectedDetectionParams` -> `dyn:TensilePolarity`); `sub_record_defaults` merges the two.  For code that builds no widget from the ontology: the SHPB raw-data page's hand-built DAQ fields, the detection page's per-pulse defaults, the headless SHPB service.  Import from the submodule (not re-exported).
8. **Reverse references** (`ReferenceIndex`) — answers *who points at this URI?* for `prov:used`, `prov:wasInformedBy`, `prov:hadMember`, `prov:wasDerivedFrom` and `dyn:usedDesign` over a set of TTL roots, refreshed by file mtime on every lookup.  One shared instance per root set via `OntologyManager.get_reference_index(roots)`; backs the delete guards.
9. **Telling tests apart** (`comparison_fields`) — `record_values` / `curve_values` read one test's values (its test and specimen records with the inherited batch values, and its curve in the loading window) and `differing_fields` lists those that differ between several tests as `ComparisonField` objects, named, ordered and converted by the ontology (`gui:hasDisplayName`, `gui:hasGroupOrder`, `dyn:hasUnit`).  Qt-free; the plots' "Color by" selector is its consumer.  A property added to the ontology with a form name shows up there without a code change.

The forward-looking storage architecture (TTL + SQLite + Parquet/HDF5) is documented in [`hybrid_storage_architecture.md`](hybrid_storage_architecture.md) co-located in this directory.  Phase 2 is realised today via the in-memory rdflib index; SQLite remains a planned migration.

## Ontology Terms Used

Classes:
- `dyn:Specimen`, `dyn:MechanicalTest`, `dyn:SHPBCompression` — instance-level targets of queries
- `dyn:Material` — returned by domain material queries
- `dyn:SeriesType`, `dyn:DataSeries`, `dyn:RawSignal`, `dyn:ProcessedData` — CSV-to-RDF metadata
- `dyn:SpecimenBatchID` — optional batch-level filter
- `dyn:AnalysisFile` — processed CSV path resolution in the calibration loader
- `dyn:ScienceTrustCard`, `dyn:JCParameterBounds` — DQV gating + PINN bounds resolution
- `qudt:QuantityValue` — read via `quantity_helpers.extract_quantity_value_dict` into a `QuantityValueDict`
- `dyn:BoundsQuantityValue` corridor BNode (`qudt:lowerBound` / `qudt:upperBound`) — read via `quantity_helpers.extract_bounds_dict` into the same `QuantityValueDict` shape (`pattern` `'bounds'`)

Properties (selected, full list in each submodule docstring):
- `dyn:hasMaterial`, `dyn:hasMaterialName`, `dyn:hasSpecimenID`, `dyn:hasShape`, `dyn:hasSpecimenBatchID`, `dyn:hasManufacturedDate`
- `dyn:hasSHPBCompressionTest`, `dyn:hasTestID`, `dyn:hasIncidentBar`, `dyn:hasTransmissionBar`, `dyn:hasTestType`
- `dyn:hasOriginalLength`, `dyn:hasOriginalDiameter`, `dyn:hasOriginalHeight`
- `dyn:hasDensity`, `dyn:hasSpecificHeat`, `dyn:hasMeltingPoint`, `dyn:hasElasticModulus`
- `dyn:hasScienceTrustCard`, `dyn:hasScienceWindowStart`, `dyn:hasScienceWindowEnd`
- `dyn:hasRawSeries`, `dyn:hasOptionalRawSeries`, `dyn:hasProcessedSeries`, `dyn:hasDefaultColumnName`, `dyn:hasLegendTemplate`, `dyn:requiresStrainGauge`
- `dyn:hasFilePath`, `dyn:hasFileFormat`, `dyn:hasAnalysisFile`
- `dyn:hasTargetMaterial`, `dyn:hasMaterialClass`, `dyn:hasJCYieldStrength`, `dyn:hasHardeningConstant`, `dyn:hasJCHardeningExponent`, `dyn:hasStrainRateCoefficient`, `dyn:hasThermalSofteningCoefficient` (A/n are gray-zone JC subproperties of the shared material parents)
- `qudt:numericValue`, `qudt:unit`, `qudt:hasQuantityKind`, `qudt:standardUncertainty`, `qudt:symbol`, `qudt:lowerBound`, `qudt:upperBound`
- `dqv:hasQualityMeasurement`, `dqv:isMeasurementOf`, `dqv:value`
- `dc:source`, `prov:wasGeneratedBy`
- `gui:hasDisplayName`, `rdfs:label`, `rdfs:comment`, `rdfs:subClassOf`, `rdf:type`, `owl:Class`

## Public API

Classes:
- `SPARQLExecutor` — low-level SPARQL runner with prefix injection + opt-in cache
- `DomainQueries` — high-level material / specimen / test / series queries
- `SHPBDomainQueries` — SHPB-specialised batch queries (bar / specimen / material / gauge property lookups)
- `InstanceQueryBuilder` — in-memory TTL index with lazy full-load
- `CalibrationExperimentLoader` — PINN dataset builder
- `ComparisonField` — one value for each of several tests (`label`, `values`, `names` of a category, `tag(name, i)`); built by `differing_fields(om, records, max_categories=..., always=...)`
- `ReferenceIndex` — mtime-refreshed reverse-reference index over TTL roots (`refresh()` → `RefreshSummary`, `referrers(predicate, targets)` → `list[Referrer]`); obtain the shared one with `OntologyManager.get_reference_index`

Dataclasses (returned by `CalibrationExperimentLoader.load`):
- `CalibrationDataset` — top-level payload (material props, tests, `validation_tests` (held out, H34), manifest, JC bounds, `edot_ref` from the bounds card's `dyn:hasReferenceStrainRate` annotation when present, `surface_tstar_ref` from its informational `dyn:hasSurfaceTstarRef`, normalisation ranges)
- `TestData` — per-test array bundle
- `TestManifestEntry` — per-test audit record (included + excluded)
- `ParameterBounds` (re-exported from `dynamat.models.constitutive`) — the model-agnostic `(lower, upper)` corridor; dict-backed, keyed by the resolved model's `param_names`. Resolved via `load(model="johnson_cook" | "zerilli_armstrong")`; a selector-driven family (ZA) picks its FCC/BCC variant from the material's `dyn:hasCrystalStructure`.

Functions:
- `resolve_surface_tstar_ref(calibration_config, dataset)` — the constant `T*` a calibration run's OOD surface CSVs are sliced at: the run's pinned `dyn:hasSurfaceTstarRef`, else the bounds card's, else `max(T*) / 2`, else 0.15
- `discover_elastic_tests(elastic_dir)` — standalone filesystem walker for elastic bar-to-bar tests, independent of the ontology graph
- `extract_numeric_value(value)` — coerce QV dict / rdflib value / scalar to `float`
- `extract_uncertainty_value(value)` — extract positive standard uncertainty from a QV dict
- `extract_measurement_dict(graph, node, *, include_provenance=True)` — the dispatcher: corridor dict, point-value dict, or `None` for any other node
- `is_quantity_value_bnode(graph, node)` — `True` for a BNode typed `qudt:QuantityValue`
- `extract_quantity_value_dict(graph, node, *, include_provenance=True)` — read a point value into the `'quantity_value'` dict (`value`, `unit`, `quantity_kind`, `uncertainty`, and with provenance `source`, `activity`, `citation`, `contributor`, `created`; each key only when its triple exists)
- `is_bounds_bnode(graph, node)` — `True` for a BNode typed `dyn:BoundsQuantityValue`, or an untyped legacy BNode carrying `qudt:lowerBound`; never for a `qudt:QuantityValue`
- `extract_bounds_dict(graph, bnode)` — read a `dyn:BoundsQuantityValue` (`qudt:lowerBound` / `qudt:upperBound`) BNode into the `'bounds'` dict (`lower_bound`, `upper_bound`, optional `unit` / `quantity_kind`)

Constants: `QUANTITY_VALUE_PATTERN` (`"quantity_value"`) and `BOUNDS_PATTERN` (`"bounds"`), the two `pattern` tags.

All 21 names are re-exported from `dynamat.ontology.query`.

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

# Read a measurement BNode (point value or bounds corridor) off any graph
from rdflib import Graph, URIRef
from dynamat.ontology.query import extract_measurement_dict

g = Graph().parse("DYNML-A356-0001_specimen.ttl")
specimen_ref = URIRef("https://dynamat.utep.edu/ontology#DYNML_A356_0001")
for pred, obj in g.predicate_objects(specimen_ref):
    measurement = extract_measurement_dict(g, obj)   # None for literals / URIs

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
  - `dynamat.gui.widgets.forms.specimen_form` — `InstanceQueryBuilder`, `calibrations_using_tests`
  - `dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page` — `calibrations_using_tests`
  - `dynamat.gui.widgets.analysis.strength_model_calibration` (launcher page, `state.run_renumber`) — `ensembles_referencing_any`; `state.run_renumber` also `runs_naming_cards`
  - `dynamat.gui.widgets.lattice.design_form_widget` — `models_using_design`
  - `dynamat.mechanical.shpb.metrics.bridge` — `extract_numeric_value`, `SHPBDomainQueries` (consumes via `om.shpb_queries`)
  - `dynamat.mechanical.shpb.io.calculator_builder` — `SHPBDomainQueries` (planned: replaces inline material lookup during the io pass)

## Notes / Gotchas

- **`SPARQLExecutor` holds two independent caches; only one needs invalidating.**
  - *Result* cache (`_query_cache`, opt-in via `use_cache=True`) — holds query answers, so it **does** go stale on graph edits.  It has no auto-invalidation of its own: invalidation is driven by `OntologyManager.reload_ontology()` / `clear_caches()`, which both call `sparql_executor.clear_cache()`.  Ad-hoc callers do not need to invalidate by hand.
  - *Compiled-query* cache (`_prepared_cache`, always on) — holds the `prepareQuery` text→algebra translation keyed on the **prefixed** query text, so the namespace table is part of the key.  Graph-independent and therefore never stale; `clear_cache()` deliberately leaves it alone.  Use `clear_prepared_cache()` only in tests or when measuring cold compile cost.  Bounded at `_MAX_PREPARED_QUERIES` (256) since structural f-string interpolation can mint unbounded distinct query strings.
- **`prepareQuery` is not thread-safe — route every compile through `SPARQLExecutor._prepare`.**  It is pyparsing underneath, and concurrent compiles raise either `RuntimeError: dictionary changed size during iteration` (packrat eviction) or `TypeError: <lambda>() missing 1 required positional argument` (parse-action reentrancy).  The module-level `_PREPARE_LOCK` serialises compilation; the cache-hit path stays lock-free, so a warm query never takes the lock.  Note the `ParserElement.enable_packrat(None, force=True)` call in `dynamat/cli.py` addresses only the *first* failure mode, and only when the process started through `__main__` — it is not a substitute.  Pinned by `TestPreparedQueryCache::test_concurrent_use_is_safe`.  **Still exposed:** `InstanceQueryBuilder` calls `prepareQuery` directly against its own index graph and does not take this lock, so a compile there can still race one elsewhere.  Trigger to fix: any code path that queries the instance index off the GUI thread.
- **Compiling dominates evaluating for short queries against this graph** — roughly 20-50 ms to compile versus single-digit ms to evaluate, and the 36-prefix `PREFIX` block prepended to every query accounts for ~70% of that compile.  Building the specimen form once compiled 6 distinct query strings 124 times before `_prepared_cache` existed (~2.5 s of pure re-compilation).  Prefer reusing a query string over hand-rolling near-identical variants.
- **OPTIONAL-clause unbound variables are *absent* from result rows, not present-as-`None`.**  rdflib 7.x's `row.asdict()` drops unbound variables entirely, and `SPARQLExecutor._process_query_results` faithfully forwards this.  Read OPTIONAL variables with `result.get("key", default)` — direct subscript (`result["key"]`) raises `KeyError`.  This is load-bearing: ~20 sites in `domain_queries.py` / `shpb_domain_queries.py` / `gui_schema_builder.py` rely on the default fallback in `.get(key, default)` (e.g. `int(result.get('groupOrder', 999))` expects `999` when the OPTIONAL didn't match — not `None`, which `int()` rejects).  Wiring the executor to emit `None` for unbound vars was attempted in a draft of commit `<this-commit>` and reverted after it broke this default-fallback pattern across the layer.  Pinned by `tests/ontology/query/test_sparql_executor.py::TestResultValueConversion::test_optional_missing_var_is_omitted`.
- **`ReferenceIndex` trusts the disk, not the writers.**  Each lookup re-stats every `*.ttl` under its roots (kept analyses left out: `kept_analyses.record_files`, also the walk of a recursive `scan_and_index`) and re-parses only files whose `(st_mtime_ns, st_size)` changed; vanished files lose their links.  It deliberately ignores `OntologyManager.disk_reload_count`, even as an early-out: the headless calibration producers (PINN ensemble runner, classical-fit writer) never bump it and a data-repo pull from the Gitea hub has no writer at all, so a writer-driven index goes stale after exactly the events a delete guard must see.  The first lookup per root set parses the whole tree; an unchanged tree then costs a stat pass (about 0.1 s over the 188 calibration files, 0.3 s over the ~650 specimen + batch files).  An unparseable file is logged once and retried only when its stamp changes.  The residual blind spot is a rewrite that keeps both size and mtime (coarse-timestamp filesystems, tools that restore mtime).  Not dropped by `reload_ontology()`: records hold full URIs and never touch the ontology graph.  Refresh runs under a `threading.Lock`.  Pinned by `tests/ontology/query/test_reference_index.py`.
- **`InstanceQueryBuilder` has its own graph.** The index lives in a separate `rdflib.Graph` instance, *not* the main ontology graph.  Queries against the index go directly to that graph — they do **not** flow through `SPARQLExecutor`.  This is deliberate: the index is session-scoped and rebuildable, not an ontology extension.
- **`InstanceQueryBuilder` follows the disk by file stamp (H22, 2026-12-28).**  It records each indexed file's `(st_mtime_ns, st_size)` and the instance it gave.  `refresh(directories, class_uri, ...)` re-parses new or changed files and drops the instances of vanished ones; `OntologyManager.get_instance_index` calls it on every read, with `force=True` when `disk_reload_count` moved (the cover for a rewrite that kept size and mtime).  Re-indexing a file first removes what it gave, so a repeated `scan_and_index` or a refresh never leaves an edited record holding its old and new values; before, a re-scan only added, so an edit left both and a deleted record stayed listed.  `scan_and_index` stays additive across directories (the export-control read-union); `indexed_classes[cls]['count']` counts every directory's instances, not the last one's.  A file with no instance of the class, or one that does not parse, is recorded with no instance and not parsed again until it changes.  Pinned by `TestRefresh` in `tests/ontology/query/test_instance_query_builder.py` and `TestInstanceIndexRegistry` in `tests/ontology/test_ontology_manager.py`.
- **`CalibrationExperimentLoader._load_specimen_files` side-effects the main ontology graph.** It parses specimen TTL files directly into `om.loader.graph` so subsequent SPARQL queries see the data.  A guard set prevents re-parsing within a session.  See the `Notes` block on `load()`.
- **Held out is not excluded (H34, 2026-12-28).**  `CalibrationDataset.with_validation_set(test_uris)` moves the named training tests to `validation_tests`: out of training (and of the normalisation ranges, recomputed over the tests kept, as `with_exclusions` does), still loaded, so the assessors score the card on them.  Their manifest rows read `included=False`, `in_validation_set=True`, reason `"validation set"`, and keep their `file_uri` / checksum.  Applied after `with_exclusions`; a URI that names no training test is ignored.  `as_loaded` keeps the pristine load, so the wizard re-derives both transforms from it on every toggle.  `used_files()` / `used_analyses()` cover the training tests only; `validation_files()` maps each held-out test's processed CSV to its checksum as read, what the run records as the files its card was scored on.
- **A dataset knows the files it was read from (2026-12-15).**  `CalibrationDataset.used_files()` maps the processed CSV of each *included* test to the SHA-256 of the bytes that were parsed; `TestData.file_status` compares it with the test's record.  Because the shared graph keeps the record parsed first in a session, a difference is confirmed against the record on disk before it is reported.  `used_analyses()` maps each included test to the analysis that made the file it was read from, when its record describes that version (2026-12-19).
- **SPARQL f-string interpolation.** Most queries in this package build SPARQL via f-strings with URIs / literal values interpolated directly.  This is a latent injection vector when callers ever pass untrusted input.  Tracked in `memory/project_sparql_fstring_hardening.md`; the canonical fix is `rdflib.plugins.sparql.prepareQuery(...)` + `initBindings` (already the correct pattern in `SPARQLExecutor.execute_query`).  Deferred from the documentation passes.
- **One rule for the surface `T*` slice.** Every calibration-wizard consumer (training-time surface CSVs, OOD Surfaces page spinner, Export and Residual Overlay snapshot rebuilds, ensemble merge, `EnsembleRunner`) goes through `resolve_surface_tstar_ref`, so the `dyn:hasSurfaceTstarRef` a run records and the slice its CSVs were generated at cannot diverge.  Until 2026-11-03 six copies of the rule existed and none read the bounds card's value, so the card's "recommended slice" was never used.  The card value is read by `_extract_surface_tstar_ref` (folder cards from the discovery cache, graph cards by SPARQL) and refreshed by `rebind_model`.  Pinned by `tests/ontology/query/test_calibration_experiment_loader.py::TestResolveSurfaceTstarRef` / `TestExtractSurfaceTstarRef`.
- **The loader's window and T* serve readers that are not calibrations (2026-12-27).** `CalibrationExperimentLoader.loading_window_mask(stress, time_s, stress_drop_fraction=None)` gives `detect_loading_window` as a mask, and `homologous_temperature_rise(atr_K, T_melt_K, T_room_K)` the T* the loader computes from the processed file's adiabatic temperature rise (`load` uses it too). The Shot Predictor and the FEA Batch Runner check a history against a card's ranges over that window and in that T*, so they measure what the card's ranges were measured in.
- **DQV gating short-circuits when no criteria are supplied.** `CalibrationExperimentLoader._apply_quality_gate` returns `(True, None, {}, set())` when both criteria dicts are empty — the DQV SPARQL is only fired when the caller actually asks for gating.
- **`_to_float` was consolidated** into `extract_numeric_value` in `quantity_helpers`; the latter now handles `decimal.Decimal` and rdflib `toPython()` in addition to QV dicts and scalars.  One canonical coercion function platform-wide.
- **One measurement reader, in the ontology layer.** `extract_quantity_value_dict` / `extract_bounds_dict` are the inverses of `gui.parsers.rdf_core.create_quantity_value` / `create_bounds_quantity_value`; they live here, not in `gui/parsers`, so the ontology-side readers and the GUI / SHPB readers share them without the ontology layer importing `dynamat.gui`.  A corridor states its property's storage unit (a dimensionless one `unit:UNITLESS`, since 2026-12-25); one written earlier with no `qudt:unit` triple reads with no `unit` key, never an invented `unit:UNITLESS`.  Point values are detected by `rdf:type qudt:QuantityValue`, corridors by `rdf:type dyn:BoundsQuantityValue` (a sibling class, not a subclass, so the point-value SHACL shape never targets a corridor); the dispatcher tests the corridor first.
- **Untyped legacy corridors still read.** Corridors written before `dyn:BoundsQuantityValue` existed carry `qudt:lowerBound` and no `rdf:type` (archived data trees, external files).  `is_bounds_bnode` falls back to the `qudt:lowerBound` test for a BNode with no `qudt:QuantityValue` type and logs it at DEBUG; the result dict is identical to the typed node's.  `dyn:BoundsQuantityValueShape` keeps `sh:targetSubjectsOf qudt:lowerBound` beside its `sh:targetClass` for the same reason.  Pinned by `tests/ontology/query/test_quantity_helpers.py::TestIsBoundsBnode` and `tests/integration/test_measurement_reader_equivalence.py`.
- **First-object semantics.** `qudt:numericValue` takes the first *literal* object; every other predicate takes the first object only, so a non-literal first `qudt:standardUncertainty` leaves `uncertainty` absent rather than falling through to a later literal.  The writer emits one object per predicate; the rule only matters for hand-edited TTL.
- **`get_instances_of_class` resolves its class argument before binding.**  Full, prefixed (`"dyn:Material"`) and bare local names all work, through `NamespaceManager.resolve_prefixed_uri`, and the cache keys on the resolved URI so both spellings share an entry.  Before 2026-10-07 the string went to `bind_uri` unresolved, so a prefixed class bound as the opaque IRI `<dyn:Material>` and returned `[]` with no error; every production caller passed a full URI, but the `OntologyManager.get_all_individuals("dyn:Material")` example in the ontology README and `CLAUDE.md` came back empty.  `bind_uri` itself still expects an absolute URI.  Pinned by `tests/ontology/query/test_domain_queries.py::TestGetInstancesOfClass::test_prefixed_class_uri_matches_full`.
- **A property with several values is read by value role, then `dc:source`.**  A catalog entry can hold a Literature value beside the Consensus one `ConsensusRunner` writes (`dyn:C350_Maraging dyn:hasWaveSpeed` since 2026-10-27).  `quantity_helpers.measurement_rank` is the one rule: the role in the property's read order (`dyn:hasValueRoleOrder`), then within one role `source_rank` (Consensus, User, Experimental, Literature, then unsourced), ties by value; a Consensus value goes last when `config.PREFER_CONSENSUS_VALUES` is off (on since 2026-10-28).  `SHPBDomainQueries.get_property_value` / `get_property_uncertainty` / `get_property_with_metadata` rank the rows in Python (no `LIMIT 1`), so the value, its uncertainty and its unit come from one node; before 2026-10-28 each was a separate `LIMIT 1` query that could pair a Literature value with a Consensus uncertainty.  `OntologyManager.get_individual_property_values` returns the chosen node's dict (`quantity_helpers.preferred_measurement`) where it used to return a list of numbers, which the SHPB pulse rules (`gui:shpb_calc_001`, `003`-`005`) could not read, so the setup stage's derived pulse values went missing on C350 bars once the consensus was written.
- **`include_provenance=False`** is for readers that copy a value into another subject's form: `OntologyManager.get_individual_property_values` (population rules) passes it so a catalog individual's `dc:source` / citation does not ride along into the specimen form.
- **`QuantityValueDict` canonical home is `dynamat.ontology.types`** (not this package).  One TypedDict covers the point value and the corridor, so every key is `NotRequired`; `pattern` says which keys to expect.
- **Unit-resolution façade emits a one-shot `logger.warning` per missing `dyn:hasUnit` annotation.**  SHACL does not enforce that annotation today (see `qudt_shapes.ttl` — only the `qudt:QuantityValue` BNode shape is enforced), so missing-unit cases must surface explicitly without spamming logs.  The warning is gated by `_warned_missing_units: set[str]`; the value is still passed through unchanged so callers do not crash mid-calculation.  Every in-tree consumer (`gui/dependencies/dependency_manager`, `mechanical/shpb/metrics/bridge`, `gui/widgets/shpb/pages/equipment_page`, `gui/widgets/shpb/pages/results_page`) now goes through this façade — escalating to a hard raise on missing-unit is a single-method change once any annotation gaps are closed.
- **Direct unit conversions (no property lookup) keep using `QUDTConverter` directly.**  When the call site already knows the unit (e.g. `unit:MicroSEC` for sample-time arrays), going through the façade adds no value — instantiate a `QUDTConverter` against `ontology_manager.qudt_manager` and call `to_si`/`array_to_si` with the unit URI.
- **The delete guards (`reference_check`) are lookups, not scans.**  `calibrations_using_tests` and `ensembles_referencing[_any]` share one `ReferenceIndex` over `config.calibration_roots()`; `models_using_design` uses one over `config.batches_roots()` + `config.specimen_roots()` (specimen FEA bundles carry `dyn:usedDesign` too).  Signatures and the `Referrer` shape are unchanged; results are now sorted by file, then referrer, then target.  Measured on the real data repo (2026-09-29): the calibration guards take ~1.4 s on the first call of a session and ~0.1 s after; the design guard parses ~650 files on its first call (~9 s warm, ~44 s cold disk cache, dominated by the SHPB test TTLs) and takes ~0.3 s after.  The old per-call scan paid the first-call cost every time.  Pinned by `tests/ontology/query/test_reference_check.py` and `tests/integration/test_delete_workflows.py`.
- **A card name a link still holds is not given to another run** (`runs_naming_cards`, 2026-12-22).  It lists what names a card as its parent (`prov:wasDerivedFrom`, a fork's or continued run's card) or as an input (`prov:used`: a calibration record in the calibration roots, a simulation in the specimen and batch roots, through the index `models_using_design` shares).  The renumber pre-flight asks it of the card name a run would take, whether or not a run holds that slot: a delete leaves the name behind, still meaning the deleted run.  On 2026-08-28 a fork was renumbered into its own parent's slot, deleting the parent as the occupant, and its parent link came to name itself (SS316 PINN runs 029 and 030).

## See Also

- [`hybrid_storage_architecture.md`](hybrid_storage_architecture.md) — forward-looking storage design (co-located)
- `src/dynamat/ontology/README.md` — top-level ontology module overview
- `src/dynamat/ontology/core/README.md` — sibling module (graph + namespace manager)
- `src/dynamat/ontology/cache/README.md` — sibling module (metadata cache)
- `src/dynamat/ontology/qudt/README.md` — sibling module (units + conversion)
- `src/dynamat/ontology/consensus/README.md` — sibling module (the tests' median)
- `memory/project_sparql_fstring_hardening.md` — tracked hardening task
