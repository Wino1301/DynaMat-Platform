# Consensus

Aggregate measured test values into catalog consensus `qudt:QuantityValue` BNodes.

## Role in the Platform

Workflow layer that bridges test data and catalog individuals.  Scans elastic and specimen test TTL files for measured properties, delegates inverse-variance weighted aggregation to the pure-math helper in `aggregation.py`, and writes the result as a consensus `qudt:QuantityValue` BNode on the target catalog individual (material or pulse shaper).  The literature value (`dc:source "Literature"`) is never modified — only the consensus BNode (`dc:source "Consensus"`) is replaced on each update.  Inverse-variance weighting is used so tests with smaller reported uncertainty pull the mean proportionally harder.  Triggered today by the SHPB export page after a test is saved.

## Ontology Terms Used

Classes:
- `dyn:SHPBCompression` — test class scanned as the source of measured values
- `qudt:QuantityValue` — BNode pattern for the consensus value written back

Properties:
- `dyn:hasWaveSpeed` — consensus target property on material individuals
- `dyn:hasRiseTime` — consensus target property on pulse-shaper individuals
- `dyn:hasMeasuredWaveSpeed` — measured wave-speed value read from each test
- `dyn:hasPulseRiseTime` — measured rise-time value read from each test
- `dyn:hasIncidentBar` — traversed to resolve a test's bar for material matching
- `dyn:hasMaterial` — links bar to material; may live in the ontology graph, not the test file
- `dyn:hasPulseShaper` — links test to pulse shaper for rise-time matching
- `qudt:numericValue` — numeric payload of the consensus BNode
- `qudt:standardUncertainty` — combined uncertainty from inverse-variance weighting
- `qudt:unit` — `unit:M-PER-SEC` (wave speed) or `unit:MicroSEC` (rise time)
- `qudt:hasQuantityKind` — `qkdv:Velocity` or `qkdv:Time`
- `dc:source` — provenance marker; only `"Consensus"` BNodes are replaced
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

# Aggregate and write consensus BNode to material_individuals.ttl
# (only runs if N >= config.MIN_CONSENSUS_TESTS; Literature BNode is preserved)
wrote = runner.run(material_uri, "hasWaveSpeed")
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config` — paths (`ELASTIC_DIR`, `SPECIMENS_DIR`, `ONTOLOGY_DIR`) and `MIN_CONSENSUS_TESTS`
  - `dynamat.ontology.manager` — `OntologyManager` type (TYPE_CHECKING only)
  - `rdflib` — TTL parsing, BNode construction, serialization
- **Downstream** (what imports this module):
  - `dynamat.gui.widgets.shpb.pages.export_page` — triggers consensus after a test export

## Notes / Gotchas

- Only BNodes with `dc:source "Consensus"` are replaced on update; `"Literature"` BNodes are never touched.
- Wave-speed test matching walks `test → dyn:hasIncidentBar → dyn:hasMaterial`, and the `dyn:hasMaterial` triple may live in the ontology graph rather than in the test file — the runner falls back to `ontology_manager.graph` when the test file doesn't have it.
- `aggregation.py` exports `ConsensusResult` and `inverse_variance_weighted_mean`, but these are **not** re-exported from `__init__.py` — importers should go through `ConsensusRunner`.
- Measurements with `uncertainty <= 0` are silently dropped at extraction time inside `_collect_measurements`, so both `count_tests` and `run` see the same aggregable measurement set.  `inverse_variance_weighted_mean` keeps its own `u > 0` filter as defense-in-depth, but in the consensus-runner pipeline the upstream filter has already removed those rows.  Important for `gui/widgets/shpb/pages/export_page.py`, whose trigger uses `n % CONSENSUS_TRIGGER_INTERVAL == 0` on the `count_tests` return — a count that includes non-aggregable rows would fire the trigger at the wrong threshold and `run()` would silently no-op.
- `_PROPERTY_CONFIG` in `consensus_runner.py` hard-codes the two supported properties; adding a new consensus property requires an entry there plus a branch in `_test_matches`.

## See Also

- `src/dynamat/ontology/README.md`
- `src/dynamat/gui/parsers/rdf_core.py` — shared QuantityValue BNode construction
- `CLAUDE.md` — "Consensus module" entry under QuantityValue Pattern
