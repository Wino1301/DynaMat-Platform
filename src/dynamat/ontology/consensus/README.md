# Consensus

Aggregate measured test values into catalog consensus `qudt:QuantityValue` BNodes.

## Role in the Platform

Workflow layer that bridges test data and catalog individuals.  Scans elastic and specimen test TTL files for measured properties, delegates inverse-variance weighted aggregation to the pure-math helper in `aggregation.py`, and writes the result as a consensus `qudt:QuantityValue` BNode on the target catalog individual (material or pulse shaper).  The literature value (`dc:source "Literature"`) is never modified — only the consensus BNode (`dc:source "Consensus"`) is replaced on each update.  Inverse-variance weighting is used so tests with smaller reported uncertainty pull the mean proportionally harder.  The value is written into the user data tree, next to the catalog entry it belongs to (see Notes); never into the package's `class_individuals/`.  Triggered today by `mechanical.shpb.io.record_writer.trigger_consensus` after a test is written (the SHPB export page and `dynamat shpb analyze`).

## Ontology Terms Used

Classes:
- `dyn:SHPBCompression` — test class scanned as the source of measured values
- `qudt:QuantityValue` — BNode pattern for the consensus value written back
- `dyn:DeterminedValue` — value role of the consensus value written back (2026-12-10)

Properties:
- `dyn:hasWaveSpeed` — consensus target property on material individuals
- `dyn:hasRiseTime` — consensus target property on pulse-shaper individuals
- `dyn:hasMeasuredWaveSpeed` — measured wave-speed value read from each test
- `dyn:hasPulseRiseTime` — measured rise-time value read from each test
- `dyn:hasIncidentBar` — traversed to resolve a test's bar for material matching
- `dyn:hasMaterial` — links bar to material; may live in the ontology graph, not the test file
- `dyn:hasPulseShaper` — links test to pulse shaper for rise-time matching
- `dyn:forIncidentBar` — tags each per-bar-system rise-time Consensus value with the incident bar its tests used (`dyn:hasIncidentBar`)
- `dyn:hasIncidentStrainGauge` / `dyn:hasTransmissionStrainGauge`, `dyn:hasDistanceFromSpecimen` — an elastic test's gauges and their distances; a distance typed `dyn:DeterminedValue` (written before roles: `dc:source` `"Experimental"` or `"Computed"`, `DERIVED_DISTANCE_SOURCES`) keeps the test out of the wave-speed consensus
- `qudt:numericValue` — numeric payload of the consensus BNode
- `qudt:standardUncertainty` — the contributing tests' sample standard deviation (the standard error of the weighted mean is only logged)
- `qudt:unit` — `unit:M-PER-SEC` (wave speed) or `unit:MicroSEC` (rise time)
- `qudt:hasQuantityKind` — `qkdv:Velocity` or `qkdv:Time`
- `dc:source` — provenance marker, written `"Consensus"^^xsd:string` (the catalog writer's form; a plain `"Consensus"` is still recognised); only `"Consensus"` BNodes are replaced
- `dyn:Material` / `dyn:PulseShaper` — catalog classes of the two targets; name the canonical user file
- `prov:wasDerivedFrom` — link from consensus BNode to each contributing test URI

Patterns:
- `qudt:QuantityValue` BNode with `dc:source` provenance — see `gui/parsers/rdf_core.py`

## Public API

Classes:
- `ConsensusRunner` — queries tests, aggregates, and writes consensus BNodes to catalog TTL files

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.ontology.consensus import ConsensusRunner

om = OntologyManager()
runner = ConsensusRunner(om)

# Count contributing tests before running
material_uri = "https://dynamat.utep.edu/ontology#A356"
n = runner.count_tests(material_uri, "hasWaveSpeed")

# Aggregate and write the consensus BNode into the user-individuals file
# that holds A356 (else <user individuals>/material_individuals.ttl)
# (only runs if N >= config.MIN_CONSENSUS_TESTS; Literature BNode is preserved)
wrote = runner.run(material_uri, "hasWaveSpeed")
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config` — paths (`ELASTIC_DIR`, both specimen roots, `USER_INDIVIDUALS_DIR` / `RESTRICTED_INDIVIDUALS_DIR`) and `MIN_CONSENSUS_TESTS`
  - `dynamat.ontology.catalog` — `locate_individual_file` and `individual_output_path`, the catalog's placement rules (target file)
  - `dynamat.ontology.turtle_text` — locates the Consensus block in the file's text for the surgical write; a test file's prefixes
  - `dynamat.ontology.manager` — `OntologyManager` type (TYPE_CHECKING only)
  - `rdflib` — TTL parsing, BNode construction, serialization
- **Downstream** (what imports this module):
  - `dynamat.mechanical.shpb.io.record_writer` — `trigger_consensus` runs it after a test is written (the SHPB export page, `dynamat shpb analyze`)

## Notes / Gotchas

- **An elastic test measures the bar wave speed only on independently measured gauges.**  The speed is `(d_inc + d_trs) / lag`.  When either gauge's `dyn:hasDistanceFromSpecimen` was derived from test timing at an assumed speed (typed `dyn:DeterminedValue`; on a distance written before value roles, `dc:source` `"Experimental"` or `"Computed"`, `consensus_runner.DERIVED_DISTANCE_SOURCES`), the measured speed returns that assumption, so `hasWaveSpeed` skips the test (logged at info); its rise time still counts toward the pulse shaper's consensus.  Directly measured distances (tape, laser) are `dyn:MeasuredValue` (`"User"` before roles); of a gauge holding both, the measured one is read (`dyn:hasValueRoleOrder`).  Ruled 2026-10-26 for the June 2026 sessions, whose gauge distances were recovered from the ST1018 reflected lags and the elastic lags.
- Only BNodes with `dc:source "Consensus"` are replaced on update; `"Literature"` BNodes are never touched.
- **A pulse shaper's rise time is kept per bar system** (2026-11-20).  The rise time depends on the bars, so `hasRiseTime` groups the tests by `dyn:hasIncidentBar` and writes one Consensus value per bar, tagged `dyn:forIncidentBar <bar>` (`hasRiseTime` is therefore not functional).  `count_tests(..., bar_system=)` / `run(..., bar_system=)` scope to one bar (the post-write trigger passes the saved test's incident bar); `run` without it updates every bar system with enough tests.  A write replaces only the value with its own tag, so other bar systems' values stay.  Tests that name no incident bar pool into one untagged value (the old shape); when every contributing test names its bar, the first tagged write replaces a stored untagged (pooled) value.  First split: `PulseShaper_CU101_3mm_381um`, pooled 22.5 us -> 21.0 +- 8.4 us on `IncidentBar_SC350_8ft_0375in` (159 tests) and 43.9 +- 2.0 us on `IncidentBar_ST4140_3ft_0250in` (15).  No reader picks between the bar systems yet (nothing outside the catalog form reads `hasRiseTime`); the catalog form shows one value, and saves keep all of them.
- **An elastic counts only with quantified gauge positions.**  A test's measured speed carries an uncertainty only when both gauges' `dyn:hasDistanceFromSpecimen` has one (`record_writer`, no fallback since 2026-10-28), and a measurement without an uncertainty is dropped here, so the inverse-variance weights go to placements someone measured and reported.  Tests are weighted individually, not grouped by session: a session's conditions (grease, separation gaps) can move its value, and each shot shows it.
- **The uncertainty is the tests' spread, not the standard error.**  The value is the inverse-variance weighted mean; `qudt:standardUncertainty` is the sample standard deviation of the contributing values (ruled 2026-10-28).  `1 / sqrt(sum of weights)` assumes independent tests whose reported uncertainties are complete; on the 10 C350 elastics it gave 0.54 m/s against an observed spread of 15.5 m/s, and the analysis propagates the bar wave speed's uncertainty into every stress and strain.  `ConsensusResult.standard_error` keeps it; the run logs it.
- **Readers take the Consensus value.**  With `config.PREFER_CONSENSUS_VALUES` on (the default since 2026-10-28) every catalog reader takes a property's Consensus value over its Literature one (`quantity_helpers.measurement_rank`: a Consensus value is Determined, the role a wave speed and a rise time are read by first), with that node's own uncertainty: the SHPB analysis (`SHPBDomainQueries`) and the population rules (`OntologyManager.get_individual_property_values`).
- **Target file = the catalog's placement rules.**  The consensus is written into the user-individuals file that already holds the entry (`catalog.locate_individual_file`, any `*.ttl` of the open, then the restricted root: a shaper in `pulse_shaper_individuals.ttl`, the lab in `user_individuals.ttl`), else into the class's canonical file in the root `catalog.individual_output_path` picks for it (`material_individuals.ttl` / `pulse_shaper_individuals.ttl`, created on write; a packaged fixture gets its consensus there, beside the shipped entry).  A controlled entry (`dyn:isExportControlled true`, or a shaper made of a controlled material) is only written under the restricted root, even if a copy sits in the open one.  An individual neither stored nor loaded is skipped (`run` logs and returns `False`).  Nothing is written under `ONTOLOGY_DIR/class_individuals/`: until 2026-10-14 a fixed per-property file name (`mechanical_testing_individuals.ttl` for rise time) missed the shaper's real file and fell back there, putting lab-derived data into the public code repository (removed again in 992f01ac).
- **The write is surgical.**  Only the target's Consensus `[ ... ]` block changes: replaced in place at its own indent and line ending, or (none yet) inserted as a `prop [ ... ]` line in rdflib's predicate order, or appended as a new statement when the file lacks the individual; a prefix the block needs is added in alphabetical position.  Comments, statement and predicate order, number spellings, other individuals and CRLF/LF stay byte-identical, so the data repository's diff is the block.  The block is laid out as rdflib does (predicates in IRI order, objects sorted).  The edited text is re-parsed and must be isomorphic to the whole-graph change before it is written.  A layout the splice does not handle (the value written as a labelled `_:b` node, two Consensus blocks, a tokenizer failure, a failed check, a non-UTF-8 file) falls back to re-serializing the whole file through rdflib with a warning: the layout is lost, never the value.  A file that does not exist yet is written by rdflib.  The graph change itself is unchanged: every `dc:source "Consensus"` BNode on the property is replaced; any other value (`"Literature"`, `"User"`, `"Experimental"`, unsourced, a literal) stays.
- **A test file is read once, and again only when it changed** (2026-12-08).  The trigger runs after every saved test over every test ever saved, so its cost must not grow with the data.  `measured_tests.MeasuredTestIndex` (one per process, shared by every runner) keeps the few facts the consensus reads of each test; a scan stats the files and reads those whose `(st_mtime_ns, st_size)` changed, so a re-analysis, a sync pull or a hand edit is picked up without any writer announcing it.  `read_tests` parses the test's own statement alone, and the whole file whenever a fact may sit outside it (a `dyn:hasMaterial` / `dyn:hasDistanceFromSpecimen` in the file, a value node described elsewhere, a second statement about the test, a base IRI, a layout other than rdflib's).  On the data tree of that day (650 files, 387 tests) the first scan of a session takes ~4 s and a later one ~0.1 s; both were 16 s, and an export whose count was a multiple of `CONSENSUS_TRIGGER_INTERVAL` scanned twice (a re-export does not change the count, so at N = 160 every one did: 37 s each).  A new fact the matching or extraction needs must be added to `measured_tests.CONSENSUS_PREDICATES`, and to `_CATALOG_FACTS` when it is not stated on the test itself.
- Wave-speed test matching walks `test → dyn:hasIncidentBar → dyn:hasMaterial`, and the `dyn:hasMaterial` triple may live in the ontology graph rather than in the test file — the runner falls back to `ontology_manager.graph` when the test file doesn't have it.
- `aggregation.py` exports `ConsensusResult` and `inverse_variance_weighted_mean`, but these are **not** re-exported from `__init__.py` — importers should go through `ConsensusRunner`.
- Measurements with `uncertainty <= 0` are silently dropped at extraction time inside `_collect_measurements`, so both `count_tests` and `run` see the same aggregable measurement set.  `inverse_variance_weighted_mean` keeps its own `u > 0` filter as defense-in-depth, but in the consensus-runner pipeline the upstream filter has already removed those rows.  Important for `gui/widgets/shpb/pages/export_page.py`, whose trigger uses `n % CONSENSUS_TRIGGER_INTERVAL == 0` on the `count_tests` return — a count that includes non-aggregable rows would fire the trigger at the wrong threshold and `run()` would silently no-op.
- `_PROPERTY_CONFIG` in `consensus_runner.py` hard-codes the two supported properties (measured property, unit, quantity kind, catalog class); adding a new consensus property requires an entry there, a branch in `_test_matches`, and the measured property in `measured_tests.CONSENSUS_PREDICATES` and `_VALUE_ELSEWHERE_RE`.

## See Also

- `src/dynamat/ontology/README.md`
- `src/dynamat/gui/parsers/rdf_core.py` — shared QuantityValue BNode construction
