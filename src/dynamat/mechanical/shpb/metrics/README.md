# `metrics/` — SHPB Contextual-Validity Metrics

Pure-Python computation layer that scores an SHPB test against the 41 `dqv:Metric` individuals declared in `ontology/class_individuals/metrics_individuals.ttl` (`evaluate_all` emits 40, `evaluate_elastic` 11), organised across 8 stages (0-7), and emits the form-data dict consumed by `InstanceWriter` for DQV trust-card serialisation.

## Role in the Platform

Bridge `state.calculation_results_si` (calculator SI output) + `state.specimen_data` / `state.equipment_properties` / `state.alignment_form_data` (setup metadata) into a `MetricsResult` aggregate, then translate that into a flat `dqv:hasQualityMeasurement` BNode-list form-data dict.  The record keeps the metrics and the window they were computed in, and nothing that judges the test: whether a test is good enough belongs to its use, and a calibration selects its tests with numeric criteria.

The package operates entirely on pre-extracted SI scalars + numpy arrays — **no RDF, no Qt**.  All ontology coupling lives in `bridge.py` at the boundaries.

## Ontology Terms Used

None directly read or written by the orchestration layer.  At form-data assembly time `bridge.metrics_result_to_form_data` produces these:

| URI                                | Shape                                     |
|------------------------------------|-------------------------------------------|
| `dyn:hasStagesCompleted`           | scalar `int` (0–8)                        |
| `dyn:hasScienceWindowStart`        | scalar `int`                              |
| `dyn:hasScienceWindowEnd`          | scalar `int`                              |
| `dqv:hasQualityMeasurement`        | list of QualityMeasurement BNode patterns |

Each measurement BNode carries `dyn:Metric_<name>`, `dqv:value`, optional `qudt:unit`, optional `qudt:standardUncertainty`, `dqv:computedOn` pointing at the test individual and, for a metric computed from signal samples, `dyn:hasStartIndex` / `dyn:hasEndIndex`: the samples it read (`MetricValue.window`), on the index space its `dyn:Metric_<name>` declares (`dyn:hasIndexSpace`).  Until 2026-12-28 only the Stage 4 measurements carried a window, as the text `dyn:windowSpec` ("15%-85% pulse duration"), now deprecated.

## Public API

```python
from dynamat.mechanical.shpb.metrics import (
    evaluate_all,           # full pipeline, Stages 0-7 (specimen tests)
    evaluate_elastic,       # reduced pipeline (bar-to-bar elastic)
    MetricsResult,          # per-test aggregate
    MetricValue,            # per-metric record
    ScienceWindow,          # 15-85% pulse-duration slicer
)
from dynamat.mechanical.shpb.metrics.bridge import (
    extract_metrics_inputs,         # SHPBAnalysisState → evaluate_all kwargs
    extract_elastic_metrics_inputs, # SHPBAnalysisState → evaluate_elastic kwargs (bar-on-bar)
    metrics_result_to_form_data,    # MetricsResult → InstanceWriter form-data
)
from dynamat.mechanical.shpb.metrics.thresholds import (
    Assessment,             # NamedTuple(label, tier) — return type of every assess_*
    TAYLOR_QUINNEY_BETA,    # 0.9, also re-imported by core.stress_strain
)
```

## Usage

The canonical end-to-end path is `mechanical/shpb/pipeline.py::evaluate_metrics`, which the wizard's results page and the headless SHPB service both call (since 2026-10-14; the page used to inline both branches):

```python
from dynamat.mechanical.shpb.pipeline import evaluate_metrics

metrics_result = evaluate_metrics(state, ontology_manager)   # after pipeline.calculate
# specimen test: evaluate_all(**extract_metrics_inputs(state, om))
# elastic test:  evaluate_elastic(**extract_elastic_metrics_inputs(state, om))
# both: state.metrics_result, state.metrics_form_data (metrics_result_to_form_data)
```

`extract_metrics_inputs`, `extract_elastic_metrics_inputs` and `metrics_result_to_form_data` require an `OntologyManager` — the extractors for property-unit conversion (scalar inputs flow through `om.domain_queries.convert_property_to_si`) and SHPB-specific SPARQL lookups (`om.shpb_queries.get_bar_density` / `get_specimen_material_properties`); the latter for namespace resolution (`om.namespace_manager.{DYN, DQV}`).

## Stage Inventory

| Stage | Module                       | Metrics                                                                    |
|-------|------------------------------|----------------------------------------------------------------------------|
| 0     | `stage_0_critical.py`        | SCD, PSC                                                                   |
| 1     | `stage_1_signal.py`          | BQI_offset, BQI_drift, FSR_inc, FSR_ref, FSR_trs                           |
| 2     | `stage_2_preconditions.py`   | GDI, IMR, SRI, DSI, DSI_trs, TC                                            |
| 3     | `stage_3_equilibrium.py`     | T_eq, IOD, EYR, REI, VCI_vel                                               |
| 4     | `stage_4_science.py`         | FBC_Plateau, SRCV, RPFI_trend, RPFI_noise, CCC, NRMSE, ISC, ECC, PDC, WHR_CCC, VDC |
| 5     | `stage_5_conservation.py`    | E_bal, MCI, EAE, KEI                                                       |
| 6     | `stage_6_sanity.py`          | SNR_trs, TailTruncation, ATR, CPI, WHR_SNR                                 |
| 7     | `stage_7_posttest.py`        | VCI, BI, SVC                                                               |

Stages 0/3/4/5/6 skip on critical-failure (SCD > 0 or PSC < 1.0).  Stages 2/7 always run when their inputs are present.  `MetricsResult.critical_failure` drives the banner on screen and is not written.  Until 2026-12-28 a Stage 8 turned metric limits into 31 fitness / diagnostic labels saved with the test; they are gone, and older records' labels are ignored.

## Notes

- **SI invariant.**  Every array input to `evaluate_all` arrives in SI units: stress (Pa), strain (dimensionless), strain rate (1/s), time (s), force (N), velocity (m/s), temperature (K).  Scalar properties (lengths, densities, wave speeds, gauge distances, sampling intervals) are converted to SI at the bridge boundary via `OntologyManager.domain_queries.convert_property_to_si`, which logs a one-shot warning per property whose `dyn:hasUnit` annotation is missing.  See commit `05b0f70` for the architectural fix that made this invariant hold (previously a broken display→SI roundtrip in the bridge silently delivered display-unit arrays to the metrics, scaling ATR + ISC by a factor of 1e6).
- **`Assessment` NamedTuple.**  Every `T.assess_*(value)` returns an `Assessment(label, tier)` NamedTuple — tuple-compatible with the legacy `assessment, tier = ...` unpacking style at every stage call site, but type-annotates the two-string contract.  Construction sites use `Assessment("HighTrust", "Pass")` for explicit intent.
- **Science window.**  Stage 4 metrics + Stage 6's `WHR_SNR` all evaluate inside the 15 %–85 % pulse-duration window produced by `science_window.compute_science_window`.  The fractions are stored on the `ScienceWindow` instance so consumers can introspect without re-reading constants; `metrics_result_to_form_data` derives the per-measurement `window` label from those fractions rather than a hardcoded string.
- **Every measurement states its samples (2026-12-28, H49).**  `evaluator` sets `MetricValue.window` from the range it passes each call, so the slice and the stated range are the same numbers; the bridge writes it as `start_index` / `end_index`.  Two index spaces, each metric declaring its own in `metrics_individuals.ttl`: the raw record (SCD, FSR, BQI: the channels whole, the baseline `[0, max(pulse_start_idx, 100))`) and the aligned segment (the rest). On the segment: the science window (Stage 4, WHR_SNR); the pulse window `[front, front + N_p)` (E_bal, MCI, EAE, KEI, ATR, CPI); `[0, n)` up to the response end (DSI, DSI_trs, T_eq, IOD, EYR, REI, VCI_vel, TC); the whole uncut trace (TailTruncation); `[0, pulse end)` (SNR_trs: its noise, then the pulse); the last sample (SVC).  A metric that picks a sub-range of what it reads states what it reads.  PSC, GDI, IMR, SRI, VCI and BI read no signal and carry none.  `tools/migrations/backfill_measurement_windows.py` adds the indices to stored records whose values a replay reproduces.
- **Elastic SNR_trs reads the segment (2026-12-28).**  `evaluate_elastic` gave `calculate_transmitted_snr` the incident window on the raw record (near sample 32,000) to slice the aligned segment (25,000 long): the slice was empty and SNR_trs was skipped on every elastic card.  It now takes `segment_pulse_start_idx` / `segment_pulse_end_idx`, the pulse on the segment (`[front, front + N_p)`, from `extract_elastic_metrics_inputs`); Stage 1's baseline keeps the raw window.  Elastic records analysed before keep no SNR_trs until they are analysed again.
- **The response end (2026-12-10).**  `evaluate_all(response_end_idx=...)` (the bridge passes `pipeline.response_end(state)`, the operator's `dyn:hasResponseEndIndex`) cuts every aligned-frame array there before any stage reads it, and `pulse_end_idx` with it, so every metric judges the response the operator kept.  Two exceptions: `TailTruncation` reads the whole transmitted trace (it asks whether the segment cut the pulse), and the science window keeps its fractions of the whole pulse, its end capped at the response end (`compute_science_window(end_cap=...)`).  Raw signals (Stages 0-1) are never cut; `evaluate_elastic` has no response end.
- **`bar_density` missing path.**  Bridge logs a warning + coerces to `0.0` when the bar material URI is missing or its `dyn:hasDensity` triple is absent.  Stage 2 (`IMR`) + Stage 5 (`MCI`, `KEI`, residual-KE) skip on `bar_density <= 0`, so the metric set degrades gracefully instead of contaminating non-C350 tests with a hardcoded maraging-steel default (the prior behaviour).
- **IOD → EYR data dependency.**  The only intra-stage data dependency in the package: `calculate_inelastic_onset` writes `onset_time_s` (seconds, SI) into its returned `MetricValue.context` dict, and `calculate_equilibrium_yield_ratio` reads that same key.  The `_s` suffix replaced an earlier `_ms` misnomer (commit `05b0f70`); the value is now genuinely seconds.
- **The trust card's pulse ends at the front index plus the incident pulse points in effect (2026-10-19).**  `bridge.extract_metrics_inputs` reads them with `pipeline.effective_pulse_points`: the operator's count when the record keeps one (an operator value pair, `dyn:hasPulsePoints`), else the computed 2L/C; the wizard, the headless service and `--regenerate` share it.  Until then the pulse ended at front + 2L/C at today's sampling interval whatever count the detection ran with: re-analysing a record detected with 15383 / 14200 points moved its science window and ~10 stage-2/4 values (SS316-0031: 16 of 40 trust-card values equal to the stored ones with 2L/C, 26 with the operator's count).
- **`TailTruncation` reads where the analysed transmitted trace ends** (`evaluate_all(transmitted_end_idx=...)`; the bridge passes the last aligned-transmitted sample that is not the zero fill of a negative shift).  Until 2026-10-13 it read at `front_idx + pulse_points`, i.e. the incident's front plus the nominal `2L/C`; a shaped pulse is still loading there, so the metric failed every aligned test of the 2026-10-13 corpus (145 of 145).  At the trace end it fails 40: on 27 the transmitted pulse never drops below 5 % of its peak inside the 25 000-sample segment (the segment cuts it), on 13 a later wave reaches the segment end.  `ValidForFailureStrain` (Stage 8) reads the same value.
- **Skipped metrics.**  When dependencies are missing or invalid, evaluators return `MetricValue(skipped=True, skip_reason="...", value=NaN)`.  `metrics_result_to_form_data` filters these out — skipped metrics produce zero triples on the trust card, keeping the RDF graph free of NaN-valued artefacts.
- **The elastic card's time axis is in seconds (fixed 2026-10-14).**  `extract_elastic_metrics_inputs` passes the aligned axis from `state.calculation_results_si['time_windowed']`.  The results page used to pass `state.time_vector`, which is in ms, so on every elastic test `DSI` / `DSI_trs` came out 1000x low (always `Pass`) and the DSI rise time the writer stores as `dyn:hasPulseRiseTime` 1000x high.  On `ELASTIC_SHPB_20260410_0001` (raw time base): rise time 8.56 us, `DSI` 0.225 / `DSI_trs` 0.279 (`Failed`: dispersion correction required), previously 2.2e-4 / 2.8e-4.  `TC` does not depend on time and is unchanged.
- **`TC` is a plateau ratio (2026-11-23).**  `calculate_transmission_coefficient` divides the aligned pulses' means over the central half of the incident's span above 50 % of its peak (`_TC_SPAN_LEVEL`, `_TC_SPAN_TRIM`), no longer their peaks.  An unshaped incident pulse on the 0.25 in DCS bars rings late on its plateau (peak up to 1.15x the plateau at 12-14 m/s) while the transmitted pulse arrives smooth: the peak ratio read 0.85-0.94 on `ELASTIC_SHPB_20261120_*` shots whose plateaus transmit 0.96-0.97.  `context` keeps the peaks beside the plateau means.  The certificate stores the value, so elastic records analysed before the change keep the peak ratio until they are re-analysed.

## See Also

- `mechanical/shpb/core/README.md` — produces the SI arrays consumed here.
- `mechanical/shpb/io/README.md` — the calculator-builder + results-graph layer one tier above.
- `mechanical/shpb/pipeline.py` (`evaluate_metrics`) — the one caller of both evaluators; the wizard's `results_page.py` and the headless service (`dynamat shpb analyze`, `dynamat.services.shpb_tests`) run it.
- `tools/STATISTICS_SPEC.md` — DQV trust-card statistics specification.
