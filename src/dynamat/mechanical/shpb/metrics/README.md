# `metrics/` — SHPB Contextual-Validity Metrics

Pure-Python computation layer that scores an SHPB test against the 41 `dqv:Metric` individuals declared in `ontology/class_individuals/metrics_individuals.ttl` (`evaluate_all` emits 40, `evaluate_elastic` 11), organised across 9 stages (0-7 score, 8 annotates), and emits the form-data dict consumed by `InstanceWriter` for DQV trust-card serialisation.

## Role in the Platform

Bridge `state.calculation_results_si` (calculator SI output) + `state.specimen_data` / `state.equipment_properties` / `state.alignment_form_data` (setup metadata) into a `MetricsResult` aggregate, then translate that into a flat `dyn:hasQualityMeasurement` / `dyn:hasQualityAnnotation` BNode-list form-data dict.

The package operates entirely on pre-extracted SI scalars + numpy arrays — **no RDF, no Qt**.  All ontology coupling lives in `bridge.py` at the boundaries.

## Ontology Terms Used

None directly read or written by the orchestration layer.  At form-data assembly time `bridge.metrics_result_to_form_data` produces these:

| URI                                | Shape                                     |
|------------------------------------|-------------------------------------------|
| `dyn:hasCriticalFailure`           | scalar `bool`                             |
| `dyn:hasStagesCompleted`           | scalar `int` (0–8)                        |
| `dyn:hasScienceWindowStart`        | scalar `int`                              |
| `dyn:hasScienceWindowEnd`          | scalar `int`                              |
| `dqv:hasQualityMeasurement`        | list of QualityMeasurement BNode patterns |
| `dqv:hasQualityAnnotation`         | list of QualityAnnotation BNode patterns  |

Each measurement BNode carries `dyn:Metric_<name>`, `qudt:numericValue`, optional `qudt:unit`, optional `qudt:standardUncertainty`, and `dqv:computedOn` pointing at the test individual.  Stage-4 measurements additionally carry a dynamic `window` annotation derived from `ScienceWindow.low_fraction` / `.high_fraction`.

## Public API

```python
from dynamat.mechanical.shpb.metrics import (
    evaluate_all,           # full pipeline, Stages 0-8 (specimen tests)
    evaluate_elastic,       # reduced pipeline (bar-to-bar elastic)
    MetricsResult,          # per-test aggregate
    MetricValue,            # per-metric record
    ScienceWindow,          # 15-85% pulse-duration slicer
)
from dynamat.mechanical.shpb.metrics.bridge import (
    extract_metrics_inputs,         # SHPBAnalysisState → evaluate_all kwargs
    metrics_result_to_form_data,    # MetricsResult → InstanceWriter form-data
)
from dynamat.mechanical.shpb.metrics.thresholds import (
    Assessment,             # NamedTuple(label, tier) — return type of every assess_*
    TAYLOR_QUINNEY_BETA,    # 0.9, also re-imported by core.stress_strain
)
```

## Usage

The canonical end-to-end path lives in `gui/widgets/analysis/shpb/pages/results_page.py`:

```python
inputs = extract_metrics_inputs(self.state, self.ontology_manager)
metrics_result = evaluate_all(**inputs)
self.state.metrics_result = metrics_result
form_data = metrics_result_to_form_data(
    metrics_result, test_uri, self.ontology_manager
)
self.state.metrics_form_data = form_data
```

Both `extract_metrics_inputs` and `metrics_result_to_form_data` require an `OntologyManager` — the former for property-unit conversion (scalar inputs flow through `om.domain_queries.convert_property_to_si`) and SHPB-specific SPARQL lookups (`om.shpb_queries.get_bar_density` / `get_specimen_material_properties`); the latter for namespace resolution (`om.namespace_manager.{DYN, DQV}`).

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
| 8     | `stage_8_annotations.py`     | (no MetricValues — emits fitness + diagnostic string lists)                |

Stages 0/3/4/5/6 skip on critical-failure (SCD > 0 or PSC < 1.0).  Stages 2/7 always run when their inputs are present.  Stage 8 always runs.

## Notes

- **SI invariant.**  Every array input to `evaluate_all` arrives in SI units: stress (Pa), strain (dimensionless), strain rate (1/s), time (s), force (N), velocity (m/s), temperature (K).  Scalar properties (lengths, densities, wave speeds, gauge distances, sampling intervals) are converted to SI at the bridge boundary via `OntologyManager.domain_queries.convert_property_to_si`, which logs a one-shot warning per property whose `dyn:hasUnit` annotation is missing.  See commit `05b0f70` for the architectural fix that made this invariant hold (previously a broken display→SI roundtrip in the bridge silently delivered display-unit arrays to the metrics, scaling ATR + ISC by a factor of 1e6).
- **`Assessment` NamedTuple.**  Every `T.assess_*(value)` returns an `Assessment(label, tier)` NamedTuple — tuple-compatible with the legacy `assessment, tier = ...` unpacking style at all 9 stage call sites, but type-annotates the two-string contract.  Construction sites use `Assessment("HighTrust", "Pass")` for explicit intent.
- **Science window.**  Stage 4 metrics + Stage 6's `WHR_SNR` all evaluate inside the 15 %–85 % pulse-duration window produced by `science_window.compute_science_window`.  The fractions are stored on the `ScienceWindow` instance so consumers can introspect without re-reading constants; `metrics_result_to_form_data` derives the per-measurement `window` label from those fractions rather than a hardcoded string.
- **`bar_density` missing path.**  Bridge logs a warning + coerces to `0.0` when the bar material URI is missing or its `dyn:hasDensity` triple is absent.  Stage 2 (`IMR`) + Stage 5 (`MCI`, `KEI`, residual-KE) skip on `bar_density <= 0`, so the metric set degrades gracefully instead of contaminating non-C350 tests with a hardcoded maraging-steel default (the prior behaviour).
- **IOD → EYR data dependency.**  The only intra-stage data dependency in the package: `calculate_inelastic_onset` writes `onset_time_s` (seconds, SI) into its returned `MetricValue.context` dict, and `calculate_equilibrium_yield_ratio` reads that same key.  The `_s` suffix replaced an earlier `_ms` misnomer (commit `05b0f70`); the value is now genuinely seconds.
- **`TailTruncation` reads where the analysed transmitted trace ends** (`evaluate_all(transmitted_end_idx=...)`; the bridge passes the last aligned-transmitted sample that is not the zero fill of a negative shift).  Until 2026-10-13 it read at `front_idx + pulse_points`, i.e. the incident's front plus the nominal `2L/C`; a shaped pulse is still loading there, so the metric failed every aligned test of the 2026-10-13 corpus (145 of 145).  At the trace end it fails 40: on 27 the transmitted pulse never drops below 5 % of its peak inside the 25 000-sample segment (the segment cuts it), on 13 a later wave reaches the segment end.  `ValidForFailureStrain` (Stage 8) reads the same value.
- **Skipped metrics.**  When dependencies are missing or invalid, evaluators return `MetricValue(skipped=True, skip_reason="...", value=NaN)`.  `metrics_result_to_form_data` filters these out — skipped metrics produce zero triples on the trust card, keeping the RDF graph free of NaN-valued artefacts.

## See Also

- `mechanical/shpb/core/README.md` — produces the SI arrays consumed here.
- `mechanical/shpb/io/README.md` — the calculator-builder + results-graph layer one tier above.
- `gui/widgets/analysis/shpb/pages/results_page.py` — the wizard's caller; `mechanical/shpb/pipeline.py` (`evaluate_metrics`) the headless one (`dynamat shpb analyze`, `dynamat.services.shpb_tests`).
- `tools/STATISTICS_SPEC.md` — DQV trust-card statistics specification.
