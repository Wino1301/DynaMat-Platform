# SHPB Wizard Pages

Per-page implementations of the SHPB analysis workflow.

## Role in the Platform

Houses the 9 wizard pages (plus the shared `BaseSHPBPage` extension of `BaseWizardPage`) that drive the SHPB analysis from specimen pick to TTL export. Pages share a single `SHPBAnalysisState` instance owned by the wizard and follow a uniform lifecycle: `initializePage` restores form data from state and refreshes plots; an in-page action button runs the actual processing step; `validatePage` saves form data back to state and runs cumulative SHACL validation before allowing navigation. Forms are generated from ontology metadata via `CustomizableFormBuilder` — page code never hand-rolls field widgets.

## Ontology Terms Used

Page → ontology class:

| Page | Target class | Form groups |
|---|---|---|
| `specimen_selection_page.py` | `dyn:Specimen` (selector) | n/a (uses `EntitySelectorWidget`) |
| `raw_data_page.py` | `dyn:DataSeries` + `dyn:DAQChannelConfig` | n/a (uses `RawDataLoaderWidget`) |
| `equipment_page.py` | `dyn:SHPBCompression` | Identification / BarConfiguration / StrainGaugeConfiguration / TestConditions |
| `pulse_detection_page.py` | `dyn:PulseDetectionParams` | DetectionConfig / SearchBounds |
| `segmentation_page.py` | `dyn:SegmentationParams` | SegmentationConfig |
| `alignment_page.py` | `dyn:AlignmentParams` | AlignmentConfig / FitnessWeights / ShiftSearchBounds / AlignmentResults |
| `results_page.py` | `dyn:ScienceTrustCard` + the 41 `dqv:Metric` individuals (40 emitted on a specimen test, 11 on an elastic test) | DQV contextual validity (Stages 0-7 score, Stage 8 annotates; counts in `metrics_individuals.ttl`) |
| `export_page.py` | `dyn:SHPBCompression` (final assembly) | Identification / Fitness Assessment / Consensus exclusions |

Common terms across pages:
- `qudt:QuantityValue` — every measurement is a QV BNode
- `dyn:DataSeries` (subclasses `dyn:RawSignal`, `dyn:ProcessedData`) — produced by data-emitting pages
- `gui:hasFormGroup` / `gui:hasDisplayOrder` — drive form layout

## Public API

- `BaseSHPBPage` — `BaseWizardPage` extension with `_voltage_ylabel` + `_create_pulse_labels`
- `SpecimenSelectionPage` — pathway pivot; subclasses `SpecimenSelectionPageBase` from `analysis/shared/pages/` and adds elastic-test injection, "Start Elastic Calibration Test" button, and previous-test loading via TTL
- `RawDataPage` — CSV load + column mapping
- `EquipmentPage` — test identification / bars / test conditions (momentum trap, pulse shaper, striker) / pulse characteristics / high-temperature conditions; strain gauges and DAQ configs come from `RawDataPage`
- `PulseDetectionPage` — auto-detect incident / transmitted / reflected windows
- `SegmentationPage` — extract + centre segments
- `AlignmentPage` — multi-criterion alignment
- `ResultsPage` — stress-strain calculation + science trust card (1434 LOC; Phase 5e splits)
- `ExportPage` — SHACL-validated TTL export (1023 LOC; Phase 5f splits + InputContract gate)

## Usage

The wizard composer instantiates every page in fixed order today:

```python
from dynamat.gui.widgets.analysis.shpb import SHPBAnalysisWizard

wizard = SHPBAnalysisWizard(ontology_manager, qudt_manager, main_window)
wizard.exec()
```

Phase 5c migrates this to a pathway-aware composer — elastic tests skip the reflected-pulse work, future pathways (quasi-static tensile, plate impact) compose different page sequences from the same primitives.

Lifecycle each page follows:

```
initializePage()
    └─ _setup_ui()             # first call only
    └─ _restore_params()       # populate widgets from state
    └─ _update_display()       # refresh plots / labels

[user clicks an action button or Next]
    └─ _action_method()         # e.g. _detect_pulses, _calculate_results
        └─ writes outputs to state.<field>

validatePage()
    └─ _save_params()           # state ← widget values
    └─ _validate_page_data()    # cumulative SHACL on merged page graphs
    └─ return True/False        # gate Next
```

The form bridge convention:

```python
def _restore_params(self):
    """state → form."""
    form_data = {f"{DYN_NS}hasX": self.state.x}
    self.form_builder.set_form_data(self._form_widget, form_data)

def _save_params(self):
    """form → state."""
    form_data = self.form_builder.get_form_data(self._form_widget)
    self.state.x = form_data.get(f"{DYN_NS}hasX", default)
```

## Dependencies

- **Upstream**:
  - `dynamat.gui.widgets.base.base_wizard_page` — `BaseWizardPage` provides layout + plot factory + form save/restore + cumulative SHACL validation
  - `dynamat.gui.widgets.base.entity_selector` — `EntitySelectorWidget` for specimen page
  - `dynamat.gui.widgets.base.raw_data_loader` — `RawDataLoaderWidget` for raw-data page
  - `dynamat.gui.widgets.base.property_display` — read-only displays (raw-data, equipment, results)
  - `dynamat.gui.widgets.base.quantity_value_widget` — measurement input
  - `dynamat.gui.widgets.plotting` — `create_plot_widget` for every page that shows charts
  - `dynamat.gui.builders.customizable_form_builder` — generates each page's main form
  - `dynamat.gui.dependencies.dependency_manager` — equipment page constraint wiring
  - `dynamat.mechanical.shpb.core` — `PulseDetector`, `PulseAligner`, `StressStrainCalculator`, `PulseCharacteristics`
  - `dynamat.mechanical.shpb.io` — `CSVDataHandler`, `SpecimenLoader`
  - `dynamat.ontology.query` — `extract_numeric_value`, `extract_uncertainty_value`, `InstanceQueryBuilder`, `discover_elastic_tests`
  - `dynamat.ontology.qudt` — `QUDTConverter` for direct unit conversions
  - `dynamat.ontology.consensus.consensus_runner` — refreshed after a successful export
- **Downstream**:
  - `dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard` — owns the page set

## Notes / Gotchas

- **Cumulative SHACL today is per-page.** Each page builds a partial RDF graph for its slice of the ontology, merges all stored graphs from prior pages (`state.page_graphs`), validates the merge, and stops navigation on violations. Phase 5f migrates this to a single write-time `InputContract` check at export.
- **`results_page.py` and `export_page.py` are slated for splitting.** Phase 5e / 5f extract reusable components (stress-strain plot panel, trust-card view, export format selector) into `analysis/shared/components/` so the calibration wizard can reuse them. Until then both files are large; the docstring documents the roles but the splits are intentional follow-up work.
- **Re-analysis path is wired through specimen selection.** Picking an existing elastic test (or material specimen with a prior export) loads via `TestTTLLoader` and sets `state._loaded_from_previous`; downstream pages skip auto-population and use the loaded values. The loader also records the file it read in `state.loaded_test_ttl`: `_loaded_from_previous` is set for "Start New Analysis" and a new elastic test too (to skip the prompt), so it cannot tell a load apart.
- **The pathway can change after Back (2026-12-08).**  `initializePage` does not run on Back, so the pick itself sets the mode: a specimen row resets the state from stage 1 (`state.is_elastic` included), "Start Elastic Calibration Test" drops an earlier pick's loaded test (a new elastic test already under way is resumed).  The later pages build their UI once, so they build it for all three pulses and follow `state.is_elastic` on entry (`_configure_for_test_mode` on the detection and results pages), and `EquipmentPage` clears `dyn:performedOn` for an elastic test.  Until 2026-12-08 `is_elastic` stayed set after a new elastic test or a click on an elastic row: every specimen was then offered as an elastic test and "Load Previous Test" failed with "No SHPBCompression instance found in TTL", and "Delete Selected Test" proposed the whole specimen folder (it now deletes a folder only for a row marked `_is_elastic`).  Other form values typed for the previous pick still stay in the widgets after Back; only an export or Cancel rebuilds the pages.
- **The test type is the pathway's, as headless (2026-10-16).**  `EquipmentPage._populate_from_specimen_selection` sets `dyn:hasTestType` read-only from `record_setup.shpb_test_type`: `dyn:SpecimenTest` for a specimen test, `dyn:ElasticTest` for an elastic one, the rule the headless service applies (`services.shpb_tests`).  Until 2026-10-16 only the elastic test got one: a new GUI specimen test wrote no `dyn:hasTestType` and the gate warned "Test type should be specified", where the CLI writes `dyn:SpecimenTest`.  A loaded record's stored type is restored over it.
- **A loaded elastic test keeps its ID (2026-10-16).**  `EquipmentPage` allocates `ELASTIC_SHPB_<YYYYMMDD>_<NNNN>` (`record_setup.next_elastic_test_id`, the next free sequence on the form's date) only for a new elastic test, and again when the operator changes that new test's date (`_on_elastic_date_changed`).  A test loaded through "Load Previous Test" (`state.loaded_test_ttl` set) keeps its stored ID, whatever its date, so the export writes it back to its own record as an edit; the page's restore of the stored date (`_restoring`) is not a change, and the date handler is connected once.  Until 2026-10-16 restoring the stored date fired the handler: re-opening ELASTIC_SHPB_20260410_0002 became ELASTIC_SHPB_20260410_0003, the export wrote a second record of the shot with fresh creation stamps, and the elastic wave-speed consensus counted it twice.  A specimen test's ID is derived from the specimen (`record_setup.specimen_test_id`), so it never moved.
- **The export page decides what informs the consensus (2026-12-10).** Its Consensus group has one box per consensus a test informs, the transmission bar's echo speed (and so its material's wave speed) and the pulse shaper's rise time, and a reason they share. A checked box is written as `dyn:isExcludedFromEchoSpeedConsensus` / `dyn:isExcludedFromRiseTimeConsensus` `true`, an unchecked one not at all; the value stays in the record either way. A loaded test opens with its stored choices, a new analysis with none.
- **Computed pulse values carry provenance.** The pulse QuantityValues the wizard computes rather than the operator types (`dyn:hasPulseDuration` / `hasPulseLength` / `hasPulseSpeed` / `hasPulseStrainAmplitude` / `hasPulseStressAmplitude` from `EquipmentPage._store_pulse_characteristics`; `dyn:hasPulseRiseTime`, the transmission bar's `dyn:hasEchoSpeed` and, on a bar whose echo is unusable, `dyn:hasMeasuredWaveSpeed` from `record_writer.add_measured_pulse_properties`) carry `dc:source "Computed"` (`constants.COMPUTED_SOURCE`) and `prov:wasGeneratedBy` the test. The equipment page stamps its `dyn:_val_equipment` placeholder, which `_rename_instance_ids` rewrites to the test URI. `dyn:SHPBCompressionShape` (and `dyn:EchoSpeedValueShape`) require the stamp on each one that is present (`dyn:ComputedQuantityValueShape`, `sh:node`), so a writer path that drops it fails the export gate.
- **The measured sampling interval carries provenance too.** `RawDataPage._build_page_graph` writes `dyn:hasSamplingInterval` on each `dyn:RawSignal` from the time column (`_compute_sampling_interval_us`), never from operator input, so each of those QuantityValue nodes carries `dc:source "Computed"` and `prov:wasGeneratedBy` the same `dyn:_val_equipment` placeholder, renamed to the test URI at export.
- **The export and the page graphs are Qt-free (2026-10-13).** `ExportPage._export_test` calls `dynamat.mechanical.shpb.io.record_writer.write_test_bundle` with the recorded `state.page_graphs`; the raw-data, equipment and detection pages build their graphs with that module's builders, the segmentation / alignment / results pages through `BaseWizardPage._build_graph_from_form_data` (now `gui.parsers.form_graph`) and `build_series_graph`, the same calls the writer makes for a headless caller. Test IDs, the pulse characteristics and the computed stamp come from `io.record_setup`. The page keeps the user refusal, new vs edit, the dialogs and the hub push.
- **Defaults come from the ontology, also where a page builds a field by hand.** The DAQ fields `RawDataPage._create_daq_group` builds (not form-generated) open on `gui:hasDefaultValue` of `dyn:DAQChannelConfig`'s properties (10 V, 16 bit, -300 mV), read with `dynamat.ontology.query.form_defaults.class_defaults`. The reflected pulse's detection form opens on `dyn:TensilePolarity`, a per-link override declared as the blank-node `gui:hasDefaultValue` of `dyn:hasReflectedDetectionParams` and applied by `PulseDetectionPage._apply_pulse_type_defaults` through `link_defaults`, to any field still at its class default and not stored for that pulse. Both were hard-coded in the pages until 2026-10-13; the headless SHPB service reads the same values.
- **The operator's criterion as weights.** The alignment form's FitnessWeights group carries the eight weights: `dyn:hasToeWeight` / `dyn:hasTimingWeight` decide (0.63 / 0.27), the four equilibrium weights break ties (0.035 / 0.025 / 0.025 / 0.015), `dyn:hasRampMatchWeight` and `dyn:hasInitialLinearityWeight` stay 0 (`mechanical/shpb/core/README.md`).  The page reads them with `pipeline.alignment_weights` (a weight absent from a reloaded record is its pre-2026-10-15 value), passes the gauges' volts-to-strain factors (`pipeline.strain_factors`) and `dyn:hasFrontThreshold` as the aligner's `front_threshold`.
- **One search, the headless one (2026-10-15; record 2026-10-16).** `AlignmentPage._run_alignment` calls `pipeline.align_shifts`, the execution the headless service runs: the two-pass seeded ensemble over the requested box, or the replay of a loaded record.  The box is two `BoundsQuantityValueWidget` corridors under the form (the catalog editor's widget, in signed whole samples; `dyn:hasTransmittedShift` / `dyn:hasReflectedShift` carry no `gui:` annotations because they are also the test's results).  A new analysis opens on `pipeline.automatic_search_box`, the box the CLI searches (the v2 rules' pair +/- 500, else the geometric box: `SegmentationPage` keeps each segment's raw start for it); run untouched it widens once and is recorded with its region (`dyn:ToeSearchRegion` / `dyn:GeometricSearchRegion`), edited or typed it is the operator's (`dyn:GivenSearchRegion`, not widened: a pass-1 median on a bound is logged as an ask and shown in the status, never raised).  The log lists each pass (box, seeds, median, spread).  The form keeps the requested box (an input); the shifts, front index and the search's passes and chosen run go to `state.shift_search` and the page graph is `record_writer.alignment_graph`, the headless writer's.  A box has lower < upper; the operator's shifts are a separate row (next bullets).  The detection page does not lend session parameters as the CLI does: an intended difference for a new analysis (`services/README.md`).  The page no longer builds a `PulseAligner` of its own.
- **Operator values: the computed value always, the operator's beside it (2026-10-19).**  An operator-set value outweighs a computed one: for each pulse's window and detection settings, the t = 0 threshold, the segmentation settings and the shifts, the pages keep the value in effect and the record stores the method's value with the operator's beside it when they differ (`mechanical/shpb/io/operator_values.py`; the page graphs are the headless writer's `detection_graph` / `segmentation_graph` / `alignment_graph`).  The numeric settings are unitless measurement fields (a value and a unit, the ontology default filled in by the widget factory; the bounds, separation, segment threshold and sign tolerance since 2026-12-22, whose 0 the pages keep with `operator_values.zeros_kept`: the form reads a measurement at 0 as not filled); the polarity and the metric stay plain individuals, with no pair; when a page saves, `pipeline.note_operator_setting` records whether the form's value is the operator's (it differs from `pipeline.computed_settings`: the striker's 2L/C, the ontology defaults, k-trials included: the detection forms' `dyn:hasKTrials` stays a text field) in `state.operator_settings`, so typing the computed value back makes it computed again.  The windows: `state.computed_windows` (the detector's), `state.user_windows` (a loaded record's operator windows), `state.pulse_windows` (in use, `pipeline.settle_windows`); the result label shows the computed window beside an operator's.  The shifts: the alignment page's "Operator Shifts" row (a checkbox and a spinbox per shift, the computed pair shown beside), applied over the search's (`shift_search.with_overrides`).
- **A loaded record re-detects with its stored detection (2026-10-16).**  `PulseDetectionPage._apply_pulse_type_defaults` fills `dyn:hasPulsePoints` with the striker's `2L/C` (`state.pulse_characteristics['pulse_points']`) for a pulse with no operator value (`state.operator_settings`; `pipeline.derived_pulse_points`, the rule the headless service applies to an edit), and a per-link default replaces no stored field; `_save_params` stores the form's pulse points, the ones the windows were detected with.  So a new analysis gets `2L/C`, a loaded record its operator value (a stored computed count is recomputed), a typed value stays typed.  A changed striker (or sampling interval) is the newer choice: `EquipmentPage._store_pulse_characteristics` drops the stored `dyn:hasPulsePoints` and the operator's when the derived value differs from the one it computed before, never on the first computation after a load.  Until 2026-10-16 the page wrote `2L/C` over every pulse on entry and again on save: re-opening DYNML-SS316-0030 (stored 14200) detected with 14768, moved its windows by ~-420..-480 samples, and the replayed shifts became T 1089 / R -2933 instead of 1118 / -2932 (same box, seed 9).
- **A loaded record recomputes its windows and keeps the operator's (2026-10-16; 2026-10-19).**  On entry, once per loaded record, `PulseDetectionPage._restore_windows` re-detects every pulse with the detection in effect (`pipeline.detect_windows`, the shared detector: the computed windows) and keeps a stored operator window (`state.user_windows` from `TestTTLLoader`: a `dc:source "User"` `dyn:PulseWindow`, the headless `--windows`, or a legacy record's unsourced or `dyn:hasWindowSource "User"` window) in effect once `pipeline.check_windows` finds it inside the raw signal.  "Detect Current" / "Detect All" accept the method's window for a pulse: its operator window is dropped.  The headless edit does the same: it recomputes the computed windows and keeps the stored operator windows (`services/README.md`), so the two routes agree on a re-opened override record.  Until 2026-10-16 every stored window was dropped (A356-0024 re-saved with `--windows` +200 re-opened detected: T 2589 -> 2584); until 2026-10-19 a stored computed window was re-detected only on a click, and the CLI dropped stored operator windows.
- **A loaded record re-runs as the replay (2026-10-15).**  `pipeline.search_mode`, the rule the headless service applies to an edit, decides replay or search: it compares the form and box with `state.loaded_alignment_form_data` (the record's `dyn:AlignmentParams` as `TestTTLLoader` read it, in either schema).  While the operator leaves the search inputs unchanged (the box, the eight weights, `dyn:hasKLinear`; `dyn:hasFrontThreshold` counts only under a weighted linearity term), "Run Alignment" is one seeded search on the stored choice's box and seed (`state.loaded_shift_search`: the last pass's box, the chosen run's seed; a legacy record's stored bounds and seed), which returns the stored shifts of a record the ensemble aligned exactly and keeps that record's search evidence; a loaded record's operator shifts open checked in the "Operator Shifts" row and are applied over the replay (a re-run, replay or ensemble, keeps them: unchecking the row, or typing the computed values, accepts the method's shifts).  Once a search input changes, or for a new analysis, it is the ensemble on the form's inputs.  `_restore_params` shows a weight the record lacks at its legacy value (`pipeline.absent_weights`: the toe / timing terms at 0 on a record aligned before they existed), not the widget default, so a legacy record replays with its own fitness, as headless.  There is no "fresh search" control: changing any search input reaches the ensemble; the current method on a legacy record is the headless `--realign`.
- **The response end (2026-12-10).**  `dyn:hasResponseEndIndex` sits in the alignment form's first group after Front Threshold: the operator's end of the specimen response, an exclusive sample on the incident segment (0, "full segment": none).  Set after a run, it is a line on the aligned and equilibrium plots with its time after t = 0 under the form; the results page's plots, characteristics and trust card read the response up to it (`pipeline.response_results`, `evaluate_metrics`), the processed series keep the whole segment.  A run in another segment length clears it (status and log say so), shifts that change after it was set are flagged, Next refuses an end before t = 0 or past the segment (`pipeline.response_end_problem`); hidden on an elastic test.  `dyn:hasCenteredSegmentPoints` left the form: the alignment sets it (`pipeline._finish_alignment`), so the page can no longer store the field's stale value over the length used (the Ti Grade 5 records of 2026-12).
- **Alignment is seeded and its provenance recorded.** `AlignmentPage._run_alignment` starts the search at the loaded search's first seed, else `DEFAULT_SEARCH_SEED` (1); the record stores each pass's first seed, the chosen run's seed and fitness, and `dc:source` per shift: `"Computed"` with `prov:wasGeneratedBy` the `dyn:ShiftSearchActivity`, and the operator's `"User"` shift beside it when set and different (the seed was a read-only `dyn:hasAlignmentSeed` form field until 2026-10-16). `PulseDetectionPage` leaves the windows to the writer: the detector's window as `dc:source "Computed"`, an operator window as `"User"` beside it (bullets above). The page's "Linear Region" label and log show `PulseAligner.scoring_region`, the range the fitness is scored over (until 2026-10-13 they showed `front_idx + k_linear * len`, a range the fitness never saw). `SegmentationPage` stores the detector's own centring shift (`Segment.centering_shift`) in `state.centering_shifts`; it recomputed it from the already-centred segment, which always gave ~0.
- **Logging:** every page logs to its own module logger and forwards user-facing messages to the main window's terminal via `wizard.log_message`.
- **Export needs an active user, and new-vs-edit is the wizard mode.** `ExportPage._export_test` refuses with a "No Active User" warning before anything is written when no user is selected (the `SpecimenFormWidget.save_specimen` precedent); it used to write `dyn:hasCreatedDate` / `dyn:hasAppVersion` without `dyn:hasUser` / `dyn:hasCreatedBy` and leave SHACL to reject the record. The test is an edit (stored `dyn:hasCreatedBy` / `dyn:hasCreatedDate` kept, `dyn:hasModifiedBy` / `dyn:hasModifiedDate` added) only when it was loaded through "Load Previous Test" and is written back to `state.loaded_test_ttl`. "Start New Analysis" on a specimen that already has a test reuses its test ID and overwrites the file; that record gets fresh creation stamps (it used to inherit the replaced test's). An unreadable stored TTL falls back to creation stamps. `EquipmentPage` still adds `dyn:hasUser` to its page graph only when a user is set: that graph is the page's contribution to the export merge (and the TTL preview), it writes no file, and the export drops its `dyn:hasUser` and stamps the operator selected at export time.

## Adding a New Page

1. Define the ontology class + properties in the relevant `*_class.ttl` file with `gui:hasFormGroup` / `gui:hasDisplayOrder` annotations
2. Subclass `BaseSHPBPage` (or `BaseWizardPage` if no SHPB-specific helpers needed)
3. In `__init__`, create a `CustomizableFormBuilder(ontology_manager)` and store as `self.form_builder`
4. In `_setup_ui()`, call `self.form_builder.build_form(CLASS_URI)` to generate the form
5. Implement `_restore_params()` / `_save_params()` per the bridge convention above
6. Add any non-form UI (action buttons, plots, results labels)
7. Register the page in `SHPBAnalysisWizard._create_pages` with a stable `PAGE_X` id constant

## See Also

- `src/dynamat/gui/widgets/analysis/shpb/README.md` — wizard-level overview
- `src/dynamat/gui/widgets/base/base_wizard_page.py` — shared base class
- `src/dynamat/mechanical/shpb/core/README.md` — signal-processing pipeline consumed by these pages
- `memory/project_widgets_refactor_plan.md` — Phase 5 sub-phase plan
