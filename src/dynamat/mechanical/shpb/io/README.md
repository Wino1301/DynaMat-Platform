# dynamat.mechanical.shpb.io

Bridges between raw CSV / RDF and the SHPB analysis pipeline: validate raw signals on the way in, query specimens + equipment from the ontology, build the stress-strain calculator from wizard state, write the calculator's outputs back as RDF, and write the whole test record (the wizard's export and the headless service share `record_writer`).

## Role in the Platform

Five-module package wiring the SHPB pipeline to its inputs and outputs:

- `csv_data_handler.py` — raw-signal DataFrame validation + canonical CSV writes.
- `specimen_loader.py` — specimen file ingestion + filtered discovery; equipment-individual property reads delegate to `SHPBDomainQueries`.
- `series_config.py` — ontology-backed series metadata loaders (`get_series_metadata` / `get_windowed_series_metadata`) with per-manager cache that invalidates on `OntologyManager.reload_count`.
- `calculator_builder.py` — assembles a configured `StressStrainCalculator` from `SHPBAnalysisState`, doing the SI roundtrip on every numeric input.
- `results_graph_builder.py` — emits the windowed + processed `dyn:DataSeries` RDF graph from calculator outputs, with `dyn:derivedFrom` / `qudt:relativeStandardUncertainty` provenance from `SHPB_PROVENANCE_RULES`.
- `record_writer.py` — **the single writer of an SHPB test bundle** (2026-10-13, lifted out of the wizard's export page): the per-page graph builders the pages call (`raw_data_graph`, `equipment_graph`, `detection_graph`, `segmentation_graph`, `alignment_graph`, `results_graph`, `export_graph`, `build_page_graphs`), `rename_instance_ids` / `assemble_test_graph` (placeholder `_val_*` IDs to production IDs), and `write_test_bundle`: raw CSV (canonical columns), processed CSV + parquet, file metadata, the rise time, the transmission bar's echo speed, the elastic calibration certificate, provenance stamps through `dynamat.ontology.provenance`, all staged under `<save_dir>/.staging`, the `InputContract` gate (the session-cached contract, `get_cached_contract`; the setup stage with `dyn:SHPBCompressionSetupShape`; type stubs from the ontology graph plus the `dyn:performedOn` specimen's own record, `_gate_type_source`), promote, specimen link, consensus trigger.  Returns a `RecordWriteResult`; never pushes to the hub (its callers do).
- `operator_values.py` — the operator value pairs of a record (2026-10-19: an operator-set value outweighs a computed one), both directions: the computed value always, the operator's beside it as a second value of the same property (`dc:source "User"`, `prov:wasDerivedFrom` the computed one) only when it differs (`operator_value`).  `add_setting` / `read_setting` for the settings (`SETTINGS`; unitless QVs: `dyn:hasPulsePoints`, `dyn:hasFrontThreshold`, `dyn:hasSegmentPoints` and, since 2026-12-22, `dyn:hasMinSeparation`, `dyn:hasDetectionLowerBound`, `dyn:hasDetectionUpperBound`, `dyn:hasSegmentThreshold`, `dyn:hasSegmentSignTolerance`; a `dyn:KTrialsValue` list: `dyn:hasKTrials`; `dyn:hasDetectionPolarity` and `dyn:hasSelectionMetric` stay plain individuals with no source: one that differs from the ontology default is the operator's), `add_window` / `read_window` for a pulse's `dyn:PulseWindow` nodes (`dyn:hasPulseWindow`); `StoredPair` (computed, user, `effective`).  `zeros_kept` puts back the 0 a measurement field leaves out of the form data where a 0 is a value (`ZERO_SETTINGS`: a lower bound of 0 would else be stored as the default).  Legacy single values (a plain literal; the flat `dyn:hasStartIndex` / `dyn:hasEndIndex` with the deprecated `dyn:hasWindowSource`) read as the operator's unless marked `"Computed"`.  The record writer's page graphs, the wizard's loader and the headless service's edit path all go through it.
- `shift_search.py` — the alignment's shift search on a record, both directions (2026-10-16): `ShiftSearch` / `SearchPassRecord` (the search's shifts with their per-shift source and, since 2026-10-19, the operator's over them, `user_t` / `user_r`, `applied`; `with_overrides` / `user_shifts`; the front index, the method, the passes without their per-run shifts, the chosen run's seed and fitness), `from_ensemble` (from a search's `EnsembleAlignment`), `replay_inputs` (the last pass's box and the chosen seed), `add_alignment_triples` (the requested box and region on `dyn:AlignmentParams`, the shifts and front index on the test, the `dyn:ShiftSearchActivity` with its passes and chosen run; `alignment_graph` calls it), `read_box` / `read_shift_search` (either schema: a record written before 2026-10-16 keeps its shifts, box, seed and one source on `dyn:AlignmentParams`), `box_dict` / `box_of` (the box in the alignment form data).
- `record_setup.py` — what the equipment page computed: `specimen_test_id`, `next_elastic_test_id`, `compute_pulse_characteristics` (the five pulse values' uncertainties and `pulse_points`; without a sampling interval, as at the headless setup stage, everything but `pulse_points`), `apply_pulse_uncertainties`, `stamp_computed_pulse_values`.
- `processed_files.py` — the bytes of the processed CSV and its Parquet twin (`csv_bytes`, `parquet_bytes`): one definition for the export and `--regenerate`, with CRLF line endings on every system, so the same numbers give the same file.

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
- `dyn:AlignmentParams` / `dyn:hasTransmittedShift` / `dyn:hasReflectedShift` / `dyn:hasShiftSearchRegion` / `dyn:hasFrontIndex` / `dyn:ShiftSearchActivity` / `dyn:ShiftSearchPass` / `dyn:ShiftSearchRun` (the alignment section, `shift_search.py`; the deprecated `dyn:hasTransmittedShiftValue` / `dyn:hasTransmittedSearchMin` / `dyn:hasAlignmentSeed` / `dyn:hasShiftSource` read only)
- `dyn:hasPulseWindow` / `dyn:PulseWindow` / the detection and segmentation settings / `dyn:hasFrontThreshold` (the operator value pairs, `operator_values.py`; the deprecated `dyn:hasWindowSource` read only)
- `dyn:hasEchoSpeed` (stated on the test's transmission bar), `dyn:isEchoUnusable` (that bar's catalog entry), `dyn:hasMeasuredWaveSpeed` (an elastic test on such a bar) — `record_writer.add_echo_speed` / `add_front_wave_speed`
- `dyn:hasStrikerVelocity` — the gate's reading (form data, a `dyn:MeasuredValue`) and the one the incident pulse gives (`record_writer.add_striker_velocity`, a `dyn:DeterminedValue`)
- `dyn:isExcludedFromEchoSpeedConsensus` / `dyn:isExcludedFromRiseTimeConsensus` / `dyn:hasConsensusExclusionReason` (the export page's consensus choices; `ttl_loader.CONSENSUS_EXCLUSION_FIELDS` reads them back)
- `dyn:hasResponseEndIndex` / `dyn:hasCenteredSegmentPoints` (the operator's end of the response and the segment length it was set in, `response_end.py`; written by `record_writer.alignment_graph`)
- `dyn:hasChecksum` / `dyn:hasChecksumAlgorithm` (each `dyn:AnalysisFile` node, `record_writer._describe_file`; read back by `TestTTLLoader`)
- `dyn:hasPulseSpeed` (the bar wave speed the analysis used, unrounded: `record_writer.set_pulse_speed`)

## Public API

| Symbol | Purpose |
|---|---|
| `CSVDataHandler` | Validate + save raw-signal DataFrames (`time`/`incident`/`transmitted` columns). |
| `SpecimenLoader` | Specimen TTL ingestion; filtered specimen discovery (`find_specimens`); flat-bucket specimen reads (`get_specimen_data`); generic equipment-individual property reads (delegating to `SHPBDomainQueries`). |
| `build_calculator(*, equipment, specimen_data, aligned_pulses, time_vector, ontology_manager, is_elastic, time_unit='unit:MilliSEC')` | Build a configured `StressStrainCalculator` from wizard state with SI conversion of every numeric input. Returns the calculator, the SI-converted pulses + time, and the `QUDTConverter` for the outbound roundtrip. |
| `build_series_graph(*, results, test_id, is_elastic, gauge_mapping, raw_series_uris, instance_writer)` | Emit the windowed + processed `dyn:DataSeries` graph with provenance + uncertainty triples. |
| `TestTTLLoader` | Parse an exported `dyn:SHPBCompression` TTL back into per-stage `*_form_data` dicts. The single TTL→params parser for SHPB. On success also sets `_loaded_from_previous` and `loaded_test_ttl` (the file read), and keeps the record's alignment as stored in `loaded_alignment_form_data` (what `pipeline.search_mode` compares a re-run with). |
| `SHPBStateLike` | Structural `Protocol` naming the attribute surface `TestTTLLoader` writes to — lets this Qt-free layer populate the wizard state without importing `gui`. |
| `resolve_equipment(*, equipment_form_data, gauge_mapping, specimen_loader, dyn_ns=DYN_NS)` | Resolve bar / gauge / material properties into the `equipment_properties` mapping. Returns `None` (never partial) when a required bar is unreferenced. |
| `write_test_bundle(state, *, ontology_manager, user, stage='analysis', is_new=True, dry_run=False, export_data=None, page_graphs=None, ...)` | Stage, gate and write one test bundle (see `record_writer.py` above); `dry_run` stages into a temporary folder outside the data tree and writes nothing. |
| `assemble_test_graph(state, *, ontology_manager, ...)` | The record's graph before files and stamps: page graphs merged and renamed (the wizard's TTL preview). |
| `RecordWriteResult` | Frozen outcome: `test_id`, `stage`, `dry_run`, `written`, `ttl_path`, `save_dir`, `is_new`, `report`, `graph`, `files`, `linked_specimen`, `consensus`, `errors`; `ok`. |

`response_end` (a module, imported as `from dynamat.mechanical.shpb.io import response_end`) is the one reader of the operator's end of the response: `response_end_of(form)`, `cut_results(results, end)`, `cut_frame(df, end)`, `read_response_end(graph, test=None)`, `response_end_for_ttl(path)`, `response_end_for_processed(path)` (the test TTL beside `processed/{test_id}_processed.*`).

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

# 2. Load specimens + find one (notebooks: a whole-tree parse into om.graph,
#    once per manager; the SHPB paths never call it, see Notes)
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
- **The export is one function, shared.**  `ExportPage._export_test` decides new vs edit (commit d49d8697: only a test loaded through "Load Previous Test" and written back to that file is an edit), refuses without a user, passes its recorded `state.page_graphs` to `write_test_bundle`, shows the gate's dialog and pushes; the headless service passes none and the writer builds the page graphs with the same builders.  `tests/services/test_shpb_gui_equivalence.py` pins that both write isomorphic records (timestamps aside) from the same state.  A state needs `dyn:hasTestID` and `dyn:performedOn` in `equipment_form_data` (the equipment page puts them there) and the five pulse values stamped (`stamp_computed_pulse_values`).
- **`TestTTLLoader` keeps computed values and stamps out of the equipment form.**  `_SUB_INSTANCE_PREDICATES` lists the per-pulse detection links, the analysis files, the calibration certificate, `dyn:hasPulseRiseTime`, `dyn:hasAnalysisTimestamp` and the provenance stamps, which leaked into `equipment_form_data` until 2026-10-13 (a re-export then carried them through the equipment page as if typed there).
- **`TestTTLLoader` reads measurements through the shared reader.** A `qudt:QuantityValue` BNode becomes the `QuantityValueDict` from `dynamat.ontology.query.quantity_helpers.extract_quantity_value_dict`, so the per-stage `*_form_data` dicts carry `'pattern': 'quantity_value'` and any provenance the BNode holds, exactly like `InstanceQueryBuilder` output; a re-export through `add_value_to_graph` writes back what was read.  The top-level import is cycle-safe: `quantity_helpers` depends only on rdflib and `dynamat.ontology.types` (same precedent as `specimen_loader`'s `binding_helpers` import).
- **`SpecimenLoader`'s batch merge reads blank nodes through the shared reader but keeps scalar buckets.** `get_specimen_data` fills the batch-owned predicates from the linked `dyn:SpecimenBatchID` (`_merge_batch_owned_into_buckets`). A `qudt:QuantityValue` on the batch is read by `quantity_helpers.extract_measurement_dict(graph, node, include_provenance=False)` and reduced to a float by `extract_numeric_value`, so an inherited value has the same scalar shape as a direct one (the main `SELECT` flattens those with `COALESCE`); a bounds corridor, a point value without `qudt:numericValue` and an untyped blank node are skipped. Literals and URIs decode as before. `dyn:hasMaterial` is not batch-owned and is never taken from the batch. This is a second merge-on-read implementation beside `dynamat.ontology.query.batch_inheritance.merge_batch_inherited` (full-URI keys, measurement dicts); both walk `BATCH_OWNED_PREDICATE_LOCALS`. Trigger for converging the two fully (the loader calling the shared merge and flattening its result): the next change to `BATCH_OWNED_PREDICATE_*`. The top-level `batch_inheritance` / `quantity_helpers` imports are cycle-safe for the same reason as `binding_helpers`.
- **No SHPB path parses the specimen tree into the ontology graph (2026-10-15).** The wizard's equipment page, the headless service (`services.shpb_tests`) and `--regenerate` used to call `SpecimenLoader.load_specimen_files()`, a whole-tree parse into `om.graph` that is not idempotent (re-parsed blank nodes are new nodes): +198k triples on the first headless save, +63k on each further one, and the gate's shapes graph copied it, so in one process each save was ~1.5 s slower than the last (12-worker batch: gate 11.5 s -> 57 s).  The loader is now only the catalog query façade `resolve_equipment` reads bars, materials and gauges through (the ontology graph holds them); the specimen's data comes from the instance index (`pipeline.load_specimen_data`); and the export gate types the `dyn:performedOn` specimen from that specimen's own record (`record_writer._gate_type_source`, a `ReadOnlyGraphAggregate` over `om.graph` and a side graph, the type source `tree_validation` uses), so `om.graph` stays the size it was.  The gate validates the same graph with the same shapes: identical conformance and violations, as saved and on known-bad mutations, on three records of the 2026-10 tree.  A headless analysis save went from ~26-40 s cold to ~12 s, ~9 s warm, flat across 10 saves in one process.
- **`SpecimenLoader.find_specimens` binds its filter values.** The material / shape / structure filters go through `dynamat.ontology.query.binding_helpers` into `initBindings`; only the clause structure is interpolated into the query string.
- **Every analysed test states the striker velocity its incident pulse gives (2026-12-15).**  `record_writer.add_striker_velocity` writes a second `dyn:hasStrikerVelocity`, `dc:source "Computed"`, `prov:wasGeneratedBy` the test, with the analysis's uncertainty for bar velocities; readers take it before the gate's (`dyn:hasValueRoleOrder`).  The gate's reading stays the test's condition: `TestTTLLoader` (its `ontology_graph` argument), `rule_evaluator.record_values` and so the equipment form, the pulse amplitudes and the velocity check VCI_vel hold the reading alone (`value_roles.is_own_determination`), or that check would compare the pulse with itself.  A re-export replaces the test's own value.  A striker of another material or diameter than the incident bar, or a pulse without a plateau, leaves the record without one, with the reason logged.  A wrong `dyn:hasMomentumTrap` makes it 1.5 times too high or a third too low.
- **Every analysed test states its transmission bar's echo speed (2026-12-10).**  `record_writer.add_echo_speed` writes `<bar> dyn:hasEchoSpeed [ ... ]` into the test's record, `dc:source "Computed"`, `prov:wasGeneratedBy` the test; the bar's catalog entry is not touched, and the consensus gathers the tests' values.  Its uncertainty is the bar length's and one sample of timing, stored only when the length has one.  A test whose echo cannot be measured is saved without it, with the reason logged.  A re-export replaces the test's own value, and drops a stored front speed.
- **The bar a record states a value on is not the record's.**  `drop_reference_types` removes the type hint the page graphs give it, and the gate's scope is `input_contract.record_subjects` (the blank nodes and the IRIs the record types), so the bar's own stamps and properties stay the catalog entry's, while the value node is validated.
- **On a bar whose echo is unusable (`dyn:isEchoUnusable`, 2026-12-15) an elastic test keeps its front speed**, `dyn:hasMeasuredWaveSpeed`, and no test states an echo.  It carries its gauges' distance uncertainties: `resolve_equipment` puts each gauge's `dyn:hasDistanceFromSpecimen` `qudt:standardUncertainty` (mm) under `uncertainties['distance_unc']`, and when either gauge has none the speed is stored without one (no fallback, ruled 2026-10-28).
- **The response end is stored once, the series stay whole (2026-12-10).**  `record_writer.alignment_graph` writes `dyn:hasResponseEndIndex` (a plain `xsd:integer`, the operator's alone: no computed sibling) only for a specimen test and a positive index; `build_series_graph` and the processed files keep the whole segment.  Readers cut at read time with `io.response_end` (see the package README); the calibration loader (`CalibrationExperimentLoader.load`) hands out each test's arrays already cut (2026-12-17).
- **Each save of an analysed test is one analysis run (2026-12-19).**  `record_writer.add_analysis_run` writes a `dyn:SHPBAnalysisActivity` named `<test>_Analysis_<YYYYMMDDTHHMMSS>` (the analysis timestamp, else the save time): `prov:used` the raw file, `prov:wasInformedBy` the test, `prov:endedAtTime`, the analyst (`dyn:hasUser`), the creation stamps and the code it ran with.  The test points at its current one only (`dyn:hasAnalysis`); a record is never a history.  The test itself is the laboratory's activity: a re-analysis keeps its stored operator, and the person who re-analysed is on the run.
- **A processed file's node is named after its bytes (2026-12-19).**  `<test>_processed_csv_<first 8 of its SHA-256>` (the Parquet likewise, on its own digest), `prov:wasGeneratedBy` the analysis run: two versions are two entities, and a run that read one keeps naming it after the test is analysed again.  The file names on disk do not change.  A version a saved run read is kept in the specimen's `analyses/` folder (`dynamat.ontology.kept_analyses`), and the next save of the test describes it in the new record: its file node, with the path of the copy, and the run that made it.  They are added after the gate: each passed it when it was saved.  `payload_checksum.processed_file_name` builds the name, for the writer and the readers; records written before have the name without the digest.
- **Every file a record describes carries its SHA-256 (2026-12-15).**  The raw CSV, processed CSV and Parquet nodes get `dyn:hasChecksum` from the staged file.  Readers compare and report, they never refuse: `TestTTLLoader.raw_file_status` is `same` / `differs` / `missing` / `not recorded` (`dynamat.ontology.payload_checksum`), and a record without a checksum loads as before.  For a raw file the digest is also its Git LFS object ID.
- **`dyn:hasPulseSpeed` is stored with every digit (2026-12-15).**  The form rule rounds it for display and rdflib writes a double with 7 significant digits; either is enough to change the last digit of some strain values.  `set_pulse_speed` sets the number the calculator used and `rdf_core.save_graph(..., exact=...)` writes it in full, so `--regenerate` gives the exported bytes back after the catalog's wave speed has moved.
- **A recording is rounded to 6 decimals when it is loaded (2026-12-15).**  That is what the stored raw CSV keeps (`csv_data_handler.RAW_DECIMALS`: 1 uV, 1 ns), so the first analysis uses the numbers every later one reads back.  `round_raw_signals` runs after the unit conversion, in `pipeline.load_raw_csv` and on the wizard's raw-data page.  Tests saved before this from a recording with more decimals regenerate with work-hardening rates off by up to 4e-3 of the peak until they are analysed again.
- **The bar wave speed is the material's Consensus value when it has one** (`config.PREFER_CONSENSUS_VALUES`, on since 2026-10-28), with that value's own uncertainty: `resolve_equipment` reads it through `SHPBDomainQueries.get_property_value` / `get_property_uncertainty`, which rank a property's values by `dc:source` (see the ontology query README).

## See Also

- `dynamat/mechanical/shpb/core/README.md` — calculator + provenance rules.
- `dynamat/ontology/query/README.md` — `SHPBDomainQueries` API.
- `dynamat/gui/widgets/analysis/shpb/pages/` — primary consumer pages.
