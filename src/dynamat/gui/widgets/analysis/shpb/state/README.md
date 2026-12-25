# SHPB Wizard State

Shared state container and re-analysis loader for the SHPB analysis wizard.

## Role in the Platform

Every SHPB wizard page reads / writes a single `SHPBAnalysisState` instance owned by the wizard. The state is organised per analysis stage: ontology form-data dicts (`{property_uri: value}`) for the metadata each stage produces, plus runtime arrays (`pandas.DataFrame`, `numpy.ndarray`) for raw signals, segmented pulses, calculation results. Accessor helpers (`get_equipment_value`, `get_detection_param`, …) hide the URI prefix from callers. The companion `TestTTLLoader` re-hydrates a fresh `SHPBAnalysisState` from an existing test TTL so the wizard can re-analyse a prior run.

Phase 5d unified `SHPBAnalysisState` with the Phase 0 `AnalysisStateBase` so URI-keyed `_slots` accessors live alongside the federated per-stage fields. The federated layout is preserved during the transition; pages keep working without rewrites.

## Ontology Terms Used

Classes:
- `dyn:Specimen` — selected on stage 1; URI stored in `specimen_uri`
- `dyn:SHPBCompression` — equipment form data target class
- `dyn:PulseDetectionParams` — three instances per non-elastic test (incident / transmitted / reflected); two for elastic
- `dyn:SegmentationParams` / `dyn:AlignmentParams` — single instance each
- `dyn:ScienceTrustCard` — populated by the results page

Properties:
- `dyn:performedOn` — slot URI for the specimen reference
- `dyn:hasTestType` — slot URI distinguishing experimental vs `dyn:ElasticTest`
- `dqv:QualityMeasurement` — DQV metrics aggregated into the trust card

Patterns:
- `qudt:QuantityValue` — measurement values flow into and out of state as QV-shaped dicts
- `dyn:hasSamplingInterval` recorded in microseconds (`unit:MicroSEC`) — see commit `0f1c8e9`

## Public API

Classes:
- `SHPBAnalysisState` — dataclass; the wizard owns one instance, every page reads / writes via accessors
- `TestTTLLoader` — `load(ttl_path, state)` parses an existing test TTL and populates `state` for re-analysis

## Usage

```python
from dynamat.gui.widgets.analysis.shpb.state import SHPBAnalysisState
from dynamat.gui.widgets.analysis.shpb.state.test_ttl_loader import TestTTLLoader

# Fresh state owned by the wizard
state = SHPBAnalysisState()
state.is_elastic = False
state.specimen_uri = "https://dynamat.utep.edu/ontology#DYNML_A356_0001"

# Re-hydrate from a prior test TTL (used by the specimen-selection page's
# "Load Previous Test" flow)
loader = TestTTLLoader(qudt_manager=qudt_manager, ontology_graph=ontology_manager.graph)
loader.load(ttl_path, state)
```

## Dependencies

- **Upstream**:
  - `dataclasses`, `pandas`, `numpy` — runtime data containers
  - `rdflib` — used by `TestTTLLoader` to traverse the test TTL
  - `dynamat.gui.widgets.analysis.shared.analysis_state` — `AnalysisStateBase` (Phase 5d unified base)
  - `dynamat.ontology.qudt` — `QUDTManager` for unit-aware re-load
  - `dynamat.gui.parsers.rdf_helpers` — `extract_numeric_value` for QV-or-float reads
- **Downstream**:
  - `dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard` — owns the singleton state instance
  - `dynamat.gui.widgets.analysis.shpb.pages.*` — every page reads / writes the state

## Notes / Gotchas

- **Sampling interval is in microseconds.** `state.sampling_interval` is the user-selected value in μs (`unit:MicroSEC`). Callers that need seconds must multiply by `1e-6` explicitly. See commit `0f1c8e9` (2026-04-12).
- **Federated form-data fields predate the unified `_slots`.** Pages still read / write per-stage dicts (`equipment_form_data`, `detection_form_data`, …). Phase 5d added `_slots` alongside; full consolidation deferred so existing pages keep working.
- **`has` / `missing` look through the federated storage, which is what makes the pages' `REQUIRES` enforceable.** Pages never call `state.set`, so a check against `_slots` alone would fail every page. `has(uri)` tries `_slots`, then a short table of slots held as runtime objects or whole per-stage dicts (`dyn:performedOn` → `specimen_uri`, `dyn:hasDataSeries` → a non-empty `raw_df`, the detection / segmentation / alignment params and the trust card → their form dicts), then, for any other `dyn:` property, a non-empty entry under its full IRI in a per-stage form dict. That last step is generic: a new equipment property declared in the ontology is checkable with no change here. `missing` drops `dyn:performedOn` when `is_elastic` is set, since a bar-on-bar run has no specimen. `reset_from_stage(n)` therefore also revokes the slots stage `n` provided.
- **`reset_from_stage(n)` clears stages ≥ n.** Used by the specimen-selection page on entry and on specimen-change to wipe stale downstream state.
- **`loaded_test_ttl` is the "Load Previous Test" signal; `_loaded_from_previous` is not.** The specimen page also sets `_loaded_from_previous` for "Start New Analysis" and a new elastic test, to skip the prompt. `TestTTLLoader.load` sets `loaded_test_ttl` to the file it read; the export page stamps an edit only onto that file. It is cleared with `test_id` (any `reset_from_stage(n)` with `n <= 12`), so "Start New Analysis" (`reset_from_stage(2)`) drops it.
- **`loaded_alignment_form_data` is the loaded record's alignment, as stored (2026-10-15).** `TestTTLLoader` copies the record's `dyn:AlignmentParams` inputs and requested box there (`None` without one) beside `alignment_form_data`, which the alignment page edits; `pipeline.search_mode` compares the two, so an unchanged re-run replays the stored seeded search and a changed search input runs the ensemble. Cleared with `loaded_test_ttl`.
- **`shift_search` holds the alignment's results (2026-10-16).** The applied shifts with their per-shift source, the front index and the search that chose them (`mechanical.shpb.io.shift_search.ShiftSearch`: method, passes, the chosen run's seed and fitness); `alignment_form_data` holds only the inputs.  `loaded_shift_search` is the loaded record's, which a replay that reproduces it keeps (`pipeline.align_shifts`); `segment_raw_starts` keeps each segment's first raw sample, for the geometric search box.  `reset_from_stage` clears them with the stage that produced them.
- **Operator values (2026-10-19).** `computed_windows` (the detector's), `user_windows` (the operator's, kept over them) and `pulse_windows` (in use); `operator_settings` (the operator's detection settings per pulse, t = 0 threshold and segmentation settings, keyed by `io.operator_values.slot`; the others are recomputed).  `shift_search.user_t` / `user_r` hold the operator's shifts over the computed ones.  `reset_from_stage` drops each with its stage (detection: the windows and settings; segmentation: its settings; alignment: the threshold).
- **`page_graphs` is the cumulative TTL contribution.** Each page records its RDF fragment via `BaseWizardPage._record_page_graph`; the export page merges them at write time and runs the single SHACL gate.

## See Also

- `src/dynamat/gui/widgets/analysis/shared/README.md` — `AnalysisStateBase` + the slot-dependency model
- `src/dynamat/gui/widgets/analysis/shpb/README.md` — wizard architecture
- `src/dynamat/gui/widgets/analysis/shpb/pages/README.md` — per-page state contracts
- `memory/project_shpb_sampling_interval_us.md` — sampling-interval unit decision
