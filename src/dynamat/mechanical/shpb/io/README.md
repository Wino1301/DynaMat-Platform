# dynamat.mechanical.shpb.io

Bridges between raw CSV / RDF and the SHPB analysis pipeline. Five modules: validate raw signals on the way in, query specimens + equipment from the ontology, build the stress-strain calculator from wizard state, and write the calculator's outputs back as RDF.

## Role in the Platform

Five-module package wiring the SHPB pipeline to its inputs and outputs:

- `csv_data_handler.py` — raw-signal DataFrame validation + canonical CSV writes.
- `specimen_loader.py` — specimen file ingestion + filtered discovery; equipment-individual property reads delegate to `SHPBDomainQueries`.
- `series_config.py` — ontology-backed series metadata loaders (`get_series_metadata` / `get_windowed_series_metadata`) with per-manager cache that invalidates on `OntologyManager.reload_count`.
- `calculator_builder.py` — assembles a configured `StressStrainCalculator` from `SHPBAnalysisState`, doing the SI roundtrip on every numeric input.
- `results_graph_builder.py` — emits the windowed + processed `dyn:DataSeries` RDF graph from calculator outputs, with `dyn:derivedFrom` / `qudt:relativeStandardUncertainty` provenance from `SHPB_PROVENANCE_RULES`.

## Ontology Terms Used

Bound by the consumer modules:

- `dyn:Specimen` (root for `find_specimens` filtering)
- `dyn:hasMaterial` / `dyn:hasShape` / `dyn:hasStructure` / `dyn:hasSpecimenID` / `dyn:hasMaterialName` (specimen filtering + categorisation)
- `dyn:hasOriginal{CrossSection,Height,Diameter}` / `dyn:hasMaterial` (calculator inputs)
- `dyn:hasDensity` / `dyn:hasSpecificHeat` (material thermal lookups via `SHPBDomainQueries`)
- `dyn:DataSeries` (subclass `dyn:ProcessedData`) / `dyn:AnalysisFile` (output instances)
- `dyn:hasSeriesType` / `dyn:hasSeriesUnit` / `dyn:hasQuantityKind` / `dyn:hasAnalysisMethod` / `dyn:hasColumnIndex` / `dyn:hasColumnName` (per-series annotations)
- `dyn:derivedFrom` / `dyn:measuredBy` (provenance triples)
- `qudt:relativeStandardUncertainty` (uncertainty triple on processed series)
- `qudt:numericValue` / `qudt:standardUncertainty` (QV BNode unwrap)

## Public API

| Symbol | Purpose |
|---|---|
| `CSVDataHandler` | Validate + save raw-signal DataFrames (`time`/`incident`/`transmitted` columns). |
| `SpecimenLoader` | Specimen TTL ingestion; filtered specimen discovery (`find_specimens`); flat-bucket specimen reads (`get_specimen_data`); generic equipment-individual property reads (delegating to `SHPBDomainQueries`). |
| `build_calculator(*, equipment, specimen_data, aligned_pulses, time_vector, ontology_manager, is_elastic, time_unit='unit:MilliSEC')` | Build a configured `StressStrainCalculator` from wizard state with SI conversion of every numeric input. Returns the calculator, the SI-converted pulses + time, and the `QUDTConverter` for the outbound roundtrip. |
| `build_series_graph(*, results, test_id, is_elastic, gauge_mapping, raw_series_uris, instance_writer)` | Emit the windowed + processed `dyn:DataSeries` graph with provenance + uncertainty triples. |
| `TestTTLLoader` | Parse an exported `dyn:SHPBCompression` TTL back into per-stage `*_form_data` dicts. The single TTL→params parser for SHPB. On success also sets `_loaded_from_previous` and `loaded_test_ttl` (the file read). |
| `SHPBStateLike` | Structural `Protocol` naming the attribute surface `TestTTLLoader` writes to — lets this Qt-free layer populate the wizard state without importing `gui`. |
| `resolve_equipment(*, equipment_form_data, gauge_mapping, specimen_loader, dyn_ns=DYN_NS)` | Resolve bar / gauge / material properties into the `equipment_properties` mapping. Returns `None` (never partial) when a required bar is unreferenced. |

`series_config.get_series_metadata(om)` / `get_windowed_series_metadata(om)` are also importable for callers that need the raw ontology-backed metadata dicts directly, as is `sampling.measure_sampling_interval(time)` — the span-based `dt` estimator (deliberately not `median(diff(t))`; see that module's docstring).

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.mechanical.shpb.io import (
    CSVDataHandler, SpecimenLoader,
    build_calculator, build_series_graph,
)

# 1. Validate + save raw CSV
handler = CSVDataHandler(raw_df)
handler.validate_structure()
handler.save_to_csv(output_path)

# 2. Load specimens + find one
om = OntologyManager()
loader = SpecimenLoader(om)
loader.load_specimen_files()
specimens = loader.find_specimens(material_name='dyn:A356')

# 3. Build calculator from wizard state
calc, inc, trs, ref, time_si, conv = build_calculator(
    equipment=state.equipment_properties,
    specimen_data=state.specimen_data,
    aligned_pulses=state.aligned_pulses,
    time_vector=state.time_vector,
    ontology_manager=om,
    is_elastic=state.is_elastic,
)
results = calc.calculate(inc, trs, ref, time_si)

# 4. Emit RDF graph for the calculator outputs
graph, file_uri, windowed_uris, processed_uris = build_series_graph(
    results=results,
    test_id=state.test_id,
    is_elastic=state.is_elastic,
    gauge_mapping=state.gauge_mapping,
    raw_series_uris=state.raw_series_uris,
    instance_writer=instance_writer,
)
```

## Dependencies

- `mechanical.shpb.core` — `StressStrainCalculator`, `SHPB_PROVENANCE_RULES`, `walk_to_pulses`.
- `ontology.query.shpb_domain_queries` — `SHPBDomainQueries` is the single source of truth for SHPB-domain property reads (bar / specimen / material / gauge); `SpecimenLoader`'s equipment-property methods are delegators.
- `ontology.qudt` — `QUDTConverter` for unit conversion (lazy-imported in `build_calculator` / `build_series_graph` to keep the cold-start cycle-free).
- `gui.parsers.rdf_core` — `setup_namespaces` + the writer plumbing used by `build_series_graph` (lazy-imported for the same reason).

## Notes

- **Cycle-free cold imports.** `ontology/__init__.py` eagerly loads the gui chain (a longstanding convenience re-export), and the SHPB wizard pages import back from this package, so any synchronous `from ....ontology...` or `from ....gui.parsers...` at the top of the io modules closes a cycle. `calculator_builder.build_calculator` and `results_graph_builder.build_series_graph` defer those imports inside the function bodies.
- **SI in, display out.** `build_calculator` converts every numeric input to SI before constructing the calculator and returns the `QUDTConverter` so the caller can convert calculator outputs back to display units. The calculator itself operates strictly in SI.
- **Provenance via `SHPB_PROVENANCE_RULES`.** `build_series_graph` resolves `dyn:derivedFrom` triples by walking the canonical chain-of-derivation table to its raw-pulse ancestors via `walk_to_pulses`, and looks up `qudt:relativeStandardUncertainty` keys via the rule's `unc_channel` field. Output RDF is bit-identical to the previous flattened-map era.
- **`TestTTLLoader` reads measurements through the shared reader.** A `qudt:QuantityValue` BNode becomes the `QuantityValueDict` from `dynamat.ontology.query.quantity_helpers.extract_quantity_value_dict`, so the per-stage `*_form_data` dicts carry `'pattern': 'quantity_value'` and any provenance the BNode holds, exactly like `InstanceQueryBuilder` output; a re-export through `add_value_to_graph` writes back what was read.  The top-level import is cycle-safe: `quantity_helpers` depends only on rdflib and `dynamat.ontology.types` (same precedent as `specimen_loader`'s `binding_helpers` import).
- **`SpecimenLoader`'s batch merge reads blank nodes through the shared reader but keeps scalar buckets.** `get_specimen_data` fills the batch-owned predicates from the linked `dyn:SpecimenBatchID` (`_merge_batch_owned_into_buckets`). A `qudt:QuantityValue` on the batch is read by `quantity_helpers.extract_measurement_dict(graph, node, include_provenance=False)` and reduced to a float by `extract_numeric_value`, so an inherited value has the same scalar shape as a direct one (the main `SELECT` flattens those with `COALESCE`); a bounds corridor, a point value without `qudt:numericValue` and an untyped blank node are skipped. Literals and URIs decode as before. `dyn:hasMaterial` is not batch-owned and is never taken from the batch. This is a second merge-on-read implementation beside `dynamat.ontology.query.batch_inheritance.merge_batch_inherited` (full-URI keys, measurement dicts); both walk `BATCH_OWNED_PREDICATE_LOCALS`. Trigger for converging the two fully (the loader calling the shared merge and flattening its result): the next change to `BATCH_OWNED_PREDICATE_*`. The top-level `batch_inheritance` / `quantity_helpers` imports are cycle-safe for the same reason as `binding_helpers`.
- **`SpecimenLoader.find_specimens` binds its filter values.** The material / shape / structure filters go through `dynamat.ontology.query.binding_helpers` into `initBindings`; only the clause structure is interpolated into the query string.

## See Also

- `dynamat/mechanical/shpb/core/README.md` — calculator + provenance rules.
- `dynamat/ontology/query/README.md` — `SHPBDomainQueries` API.
- `dynamat/gui/widgets/analysis/shpb/pages/` — primary consumer pages.
