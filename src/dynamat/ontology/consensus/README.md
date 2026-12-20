# Consensus

Aggregate measured test values into catalog consensus `qudt:QuantityValue` BNodes.

## Role in the Platform

Workflow layer that bridges test data and catalog individuals.  Scans the elastic and specimen test records for measured values, takes their median (`aggregation.py`), and writes it as a consensus `qudt:QuantityValue` BNode on the target catalog individual: a bar's echo speed, a material's wave speed, a pulse shaper's rise time.  The entry's own values (`dc:source "Literature"`, `"User"`) are never modified; only the consensus BNode (`dc:source "Consensus"`) is replaced on each update.  The value is written into the user data tree, next to the catalog entry it belongs to (see Notes); never into the package's `class_individuals/`.  Triggered today by `mechanical.shpb.io.record_writer.trigger_consensus` after a test is written (the SHPB export page and `dynamat shpb analyze`).

## Ontology Terms Used

Classes:
- `dyn:SHPBCompression` — test class scanned as the source of measured values
- `qudt:QuantityValue` — BNode pattern for the consensus value written back
- `dyn:DeterminedValue` — value role of the consensus value written back (2026-12-10)
- `dyn:ConsensusActivity` — the run that computed the value, nested in it (2026-12-19)

Properties:
- `dyn:hasEchoSpeed` — a test's value, stated on its transmission bar (`prov:wasGeneratedBy` the test); also the consensus target property on bar individuals
- `dyn:hasWaveSpeed` — consensus target property on material individuals
- `dyn:hasRiseTime` — consensus target property on pulse-shaper individuals
- `dyn:isEchoUnusable` — on a bar: its tests' echoes are not counted; its elastic tests' front speeds inform the material
- `dyn:hasMeasuredWaveSpeed` — an elastic test's 10 % front speed, read only on a `dyn:isEchoUnusable` bar
- `dyn:hasLubricationCondition` — whether that front crossed a greased joint
- `dyn:isExcludedFromEchoSpeedConsensus` / `dyn:isExcludedFromRiseTimeConsensus` — the operator keeps a test out of one consensus
- `dyn:hasPulseRiseTime` — measured rise-time value read from each test
- `dyn:hasTransmissionBar` — the bar a test's speed is measured on
- `dyn:hasIncidentBar` — the bar system of a test's rise time
- `dyn:hasMaterial` — links bar to material; may live in the ontology graph, not the test file
- `dyn:hasPulseShaper` — links test to pulse shaper for rise-time matching
- `dyn:forIncidentBar` — tags each per-bar-system rise-time Consensus value with the incident bar its tests used (`dyn:hasIncidentBar`)
- `dyn:hasIncidentStrainGauge` / `dyn:hasTransmissionStrainGauge`, `dyn:hasDistanceFromSpecimen` — an elastic test's gauges and their catalog distances; a distance typed `dyn:DeterminedValue` (written before roles: `dc:source` `"Experimental"` or `"Computed"`, `DERIVED_DISTANCE_SOURCES`) keeps the test's front speed out
- `qudt:numericValue` — numeric payload of the consensus BNode
- `qudt:standardUncertainty` — the contributing tests' scaled median absolute deviation (the median's standard error when that is 0)
- `qudt:unit` — `unit:M-PER-SEC` (wave and echo speed) or `unit:MicroSEC` (rise time)
- `qudt:hasQuantityKind` — `qkdv:Velocity` or `qkdv:Time`
- `dc:source` — provenance marker, written `"Consensus"^^xsd:string` (the catalog writer's form; a plain `"Consensus"` is still recognised); only `"Consensus"` BNodes are replaced
- `dyn:Material` / `dyn:Bar` / `dyn:PulseShaper` — catalog classes of the three targets; name the canonical user file
- `prov:wasGeneratedBy` — from the consensus value to its run
- `prov:wasInformedBy` — from the run to each contributing test; with `dyn:hasUser`, `prov:endedAtTime`, `dyn:hasAppVersion` and the code stamps (`dyn:hasSoftware`, `dyn:hasAppCommit`, `dyn:hasUncommittedChanges`)

Patterns:
- `qudt:QuantityValue` BNode with `dc:source` provenance — see `gui/parsers/rdf_core.py`

## Public API

Classes:
- `ConsensusRunner` — queries tests, aggregates, and writes consensus BNodes to catalog TTL files

Functions:
- `is_echo_unusable(graph, bar)` — whether a bar's catalog entry says its echo is unusable (the runner, the record writer and the backfill share it)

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
wrote = runner.run(material_uri, "hasWaveSpeed", user="https://dynamat.utep.edu/ontology#User_<Name>")
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config` — paths (`ELASTIC_DIR`, both specimen roots, `USER_INDIVIDUALS_DIR` / `RESTRICTED_INDIVIDUALS_DIR`), `MIN_CONSENSUS_TESTS` and `CONSENSUS_INDEX_CACHE`
  - `dynamat.ontology.query.quantity_helpers` / `dynamat.ontology.value_roles` — which of a gauge's distances is read, and whether it was measured
  - `dynamat.ontology.catalog` — `locate_individual_file` and `individual_output_path`, the catalog's placement rules (target file)
  - `dynamat.ontology.provenance` — the code stamps of the run
  - `dynamat.ontology.turtle_text` — locates the Consensus block in the file's text for the surgical write; a test file's prefixes
  - `dynamat.ontology.manager` — `OntologyManager` type (TYPE_CHECKING only)
  - `rdflib` — TTL parsing, BNode construction, serialization
- **Downstream** (what imports this module):
  - `dynamat.mechanical.shpb.io.record_writer` — `trigger_consensus` runs it after a test is written (the SHPB export page, `dynamat shpb analyze`); `is_echo_unusable` decides which speed a test states
  - `dynamat.mechanical.shpb.planning.history` — reads the same records through `measured_tests.MeasuredTestIndex`, for other facts

## Notes / Gotchas

- **A bar's speed is its free-end echo, of every test** (2026-12-10).  Each analysed test, specimen or elastic, states `<its transmission bar> dyn:hasEchoSpeed [ ... prov:wasGeneratedBy <test> ]` in its own record (`mechanical/shpb/core/bar_echo.py`).  The bar's consensus takes the echoes measured on it, its material's `dyn:hasWaveSpeed` those of every bar made of the material.  Until then the material took the elastic tests' front speeds, `(d_inc + d_trs) / lag`, which need both gauge distances and a greased joint.  On the C350 bars: 4963.2 +- 15.5 m/s from 10 elastics before, 4919.7 +- 7.7 from 257 tests after.
- **A bar can opt out of the echo** (`dyn:isEchoUnusable`, 2026-12-15).  On the DCS bars (ST4140, 3 ft / 0.25 in) the pulse stretches as it travels, so the echo reads low, and lower the larger the amplitude.  No measure of one trace tells those tests from good C350 ones (correlation, echo height, pulse length and quiet time all overlap over 389 tests), so the bar's catalog entry says it.  Such a bar gets no echo consensus, whatever its older records state, and its material reads the 10 % front speed (`dyn:hasMeasuredWaveSpeed`) of the elastic tests that meet two conditions:
  - **A greased joint** (`dyn:Lubrication_Both` or `dyn:Lubrication_BetweenBars`): the front crosses the joint, and the 13 DCS tests greased on the striker side only read 128 m/s low.  A test that states no condition does not count.
  - **Measured gauge distances.**  A `dyn:hasDistanceFromSpecimen` worked out from test timing at an assumed speed (typed `dyn:DeterminedValue`; before value roles, `dc:source` `"Experimental"` or `"Computed"`, `consensus_runner.DERIVED_DISTANCE_SOURCES`) returns that assumption.  Of a gauge holding both, the measured one is read.  Ruled 2026-10-26 for the June 2026 sessions.  No distance enters an echo speed, so the rule does not touch it.
- **The operator can keep a test out of one consensus** (2026-12-10).  The export page has one box per consensus a test informs, and a shared reason (`dyn:hasConsensusExclusionReason`).  `dyn:isExcludedFromEchoSpeedConsensus` covers the bar's and the material's speed, front speeds included; `dyn:isExcludedFromRiseTimeConsensus` the shaper's rise time.  The value stays in the record, and a re-analysis keeps the choice.
- Only BNodes with `dc:source "Consensus"` are replaced on update; `"Literature"` BNodes are never touched.
- **The value names the run that computed it** (2026-12-19): `prov:wasGeneratedBy [ a dyn:ConsensusActivity ; prov:wasInformedBy <test>, ... ; dyn:hasUser ... ; prov:endedAtTime ... ]`.  Until then it was `prov:wasDerivedFrom` the tests, which PROV-O allows between entities only (a test is an activity).  Values stored before keep the old link until they are migrated or computed again; no shape requires a run yet.
  - The run is a **blank node on purpose**: it stays in the one block the surgical write replaces, a catalog save copies it along with its value, and a delete or a move to the restricted tree takes it.  It has no name, so `quantity_helpers.extract_quantity_value_dict` gives no `activity` for it.
  - `run` needs the `user` whose action started it (the analyst whose save triggered it) and raises `MissingUserError` without one: `dyn:ActivityShape` requires a user, and an entry holding a run without one could not be saved from the catalog again.
  - **The same value from the same tests writes nothing**: the stored run stands, so a re-analysis that changes no value makes no difference in the data repository.
- **A pulse shaper's rise time is kept per bar system** (2026-11-20).  The rise time depends on the bars, so `hasRiseTime` groups the tests by `dyn:hasIncidentBar` and writes one Consensus value per bar, tagged `dyn:forIncidentBar <bar>` (`hasRiseTime` is therefore not functional).  `count_tests(..., bar_system=)` / `run(..., bar_system=)` scope to one bar (the post-write trigger passes the saved test's incident bar); `run` without it updates every bar system with enough tests.  A write replaces only the value with its own tag, so other bar systems' values stay.  Tests that name no incident bar pool into one untagged value (the old shape); when every contributing test names its bar, the first tagged write replaces a stored untagged (pooled) value.  First split: `PulseShaper_CU101_3mm_381um`, pooled 22.5 us -> 21.0 +- 8.4 us on `IncidentBar_SC350_8ft_0375in` (159 tests) and 43.9 +- 2.0 us on `IncidentBar_ST4140_3ft_0250in` (15).  No reader picks between the bar systems yet (nothing outside the catalog form reads `hasRiseTime`); the catalog form shows one value, and saves keep all of them.
- **The value is the median, its uncertainty the scaled MAD** (ruled 2026-12-10).  One bad shot moves neither, so nothing has to be thrown out by hand, and a value without an uncertainty counts (there are no weights).  The scaled MAD, `1.4826 * median(|x - median|)`, equals the standard deviation on normal scatter: how far one test sits from the rest.  It is not the uncertainty of the median, which is far smaller and is logged (`ConsensusResult.standard_error`), and it holds no error common to every test: a bar length off by 1 mm moves every C350 echo by 2.7 m/s.  When more than half the tests hold the same value the MAD is 0, and the median's standard error is stored instead.  Until then: the inverse-variance weighted mean and the sample standard deviation.
- **Readers take the Consensus value.**  With `config.PREFER_CONSENSUS_VALUES` on (the default since 2026-10-28) every catalog reader takes a property's Consensus value over its Literature one (`quantity_helpers.measurement_rank`: a Consensus value is Determined, the role a wave speed and a rise time are read by first), with that node's own uncertainty: the SHPB analysis (`SHPBDomainQueries`) and the population rules (`OntologyManager.get_individual_property_values`).
- **Target file = the catalog's placement rules.**  The consensus is written into the user-individuals file that already holds the entry (`catalog.locate_individual_file`, any `*.ttl` of the open, then the restricted root: a shaper in `pulse_shaper_individuals.ttl`, the lab in `user_individuals.ttl`), else into the class's canonical file in the root `catalog.individual_output_path` picks for it (`material_individuals.ttl` / `pulse_shaper_individuals.ttl`, created on write; a packaged fixture gets its consensus there, beside the shipped entry).  A controlled entry (`dyn:isExportControlled true`, or a shaper made of a controlled material) is only written under the restricted root, even if a copy sits in the open one.  An individual neither stored nor loaded is skipped (`run` logs and returns `False`).  Nothing is written under `ONTOLOGY_DIR/class_individuals/`: until 2026-10-14 a fixed per-property file name (`mechanical_testing_individuals.ttl` for rise time) missed the shaper's real file and fell back there, putting lab-derived data into the public code repository (removed again in 992f01ac).
- **The write is surgical.**  Only the target's Consensus `[ ... ]` block changes: replaced in place at its own indent and line ending, or (none yet) inserted as a `prop [ ... ]` line in rdflib's predicate order, or appended as a new statement when the file lacks the individual; a prefix the block needs is added in alphabetical position.  Comments, statement and predicate order, number spellings, other individuals and CRLF/LF stay byte-identical, so the data repository's diff is the block.  The block is laid out as rdflib does (predicates in IRI order, objects sorted).  The edited text is re-parsed and must be isomorphic to the whole-graph change before it is written.  A layout the splice does not handle (the value written as a labelled `_:b` node, two Consensus blocks, a tokenizer failure, a failed check, a non-UTF-8 file) falls back to re-serializing the whole file through rdflib with a warning: the layout is lost, never the value.  A file that does not exist yet is written by rdflib.  The graph change itself is unchanged: every `dc:source "Consensus"` BNode on the property is replaced; any other value (`"Literature"`, `"User"`, `"Experimental"`, unsourced, a literal) stays.
- **A test file is read once, and again only when it changed** (2026-12-08; across sessions 2026-12-10).  The trigger runs after every saved test over every test ever saved, so its cost must not grow with the data.  `measured_tests.MeasuredTestIndex` (one per process, shared by every runner) keeps the few facts the consensus reads of each test; a scan stats the files and reads those whose `(st_mtime_ns, st_size)` changed, so a re-analysis, a sync pull or a hand edit is picked up without any writer announcing it.  With `config.CONSENSUS_INDEX_CACHE` (`<user data root>/cache/consensus_tests.json`, local, never in the synced tree: it holds restricted tests' facts too) a fresh process starts from the last one's facts; the cache is discarded when the predicates kept change, and the test suite turns it off (`DYNAMAT_NO_CONSENSUS_CACHE`).  `read_tests` parses the test's own statement and the one about its bar alone, and the whole file whenever a fact may sit outside them (a `dyn:hasMaterial` in the file, a value node described elsewhere, a second statement about the test or the bar, a base IRI, a layout other than rdflib's).  On 650 files with 387 tests a first full scan takes ~4 s and a later one ~0.1 s; both were 16 s.  A new fact the matching or extraction needs must be added to `measured_tests.CONSENSUS_PREDICATES`, and to `_CATALOG_FACTS` when it is not stated on the test or its bar.
- **An open target reads the open trees only.**  Its run names every contributing test, and a restricted test's ID must not reach a file that syncs.  A controlled target reads the restricted specimen root too.  Until 2026-12-10 the rise time read both roots for any shaper.
- Speed matching walks `test → dyn:hasTransmissionBar → dyn:hasMaterial`, and the `dyn:hasMaterial` triple normally lives in the ontology graph rather than in the test file: the runner falls back to `ontology_manager.graph`.  `dyn:isEchoUnusable` is read from that graph only.
- `aggregation.py` exports `ConsensusResult` and `median_consensus`, but these are **not** re-exported from `__init__.py` — importers should go through `ConsensusRunner`.
- `count_tests` and `run` go through the same extraction (`_scan`), so the trigger's `n % CONSENSUS_TRIGGER_INTERVAL == 0` counts what the aggregation would use.
- `_PROPERTY_CONFIG` in `consensus_runner.py` hard-codes the three supported properties (what each test contributes, the exclusion flag, unit, quantity kind, catalog class, per bar system or not); adding a new consensus property requires an entry there, a branch in `_extract`, and the measured property in `measured_tests.CONSENSUS_PREDICATES` and `_VALUE_ELSEWHERE_RE`.

## See Also

- `src/dynamat/ontology/README.md`
- `src/dynamat/gui/parsers/rdf_core.py` — shared QuantityValue BNode construction
