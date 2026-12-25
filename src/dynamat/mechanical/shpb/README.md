# SHPB Toolkit

Split Hopkinson Pressure Bar analysis — pulse detection, stress-strain computation, ontology bridge, and DQV trust-card scoring.

## Role in the Platform

`dynamat.mechanical.shpb` packages the platform's high-strain-rate compression analysis pipeline.  Three subpackages divide responsibility along the I/O ↔ analysis ↔ assessment seams, and a fourth plans the next shot:

| Subpackage | README | Purpose |
|---|---|---|
| `core/` | [`core/README.md`](core/README.md) | Pure-Python signal processing — pulse detection (`PulseDetector`), multi-criteria alignment (`PulseAligner`), 1-wave + 3-wave stress-strain computation with uncertainty propagation (`StressStrainCalculator`), Tukey tapering (`TukeyWindow`), pulse-characteristic theory (`PulseCharacteristics`).  No RDF or Qt coupling. |
| `io/` | [`io/README.md`](io/README.md) | Bridges between raw CSV / RDF and the `core` pipeline.  `SpecimenLoader` queries specimens + equipment; `build_calculator` assembles a configured `StressStrainCalculator` with unit-aware SI conversion; `build_series_graph` writes the windowed + processed `dyn:DataSeries` graph; `CSVDataHandler` validates raw signal CSVs. |
| `metrics/` | [`metrics/README.md`](metrics/README.md) | Multi-stage DQV trust-card scoring built on `core` calculator output.  `evaluate_all` produces a `MetricsResult` carrying 40 of the 41 `dqv:Metric` individuals across nine stages (critical pre-check → signal quality → preconditions → equilibrium → science window → conservation → sanity → posttest → annotations; counts in `ontology/class_individuals/metrics_individuals.ttl`).  `evaluate_elastic` covers the bar-on-bar calibration path. |
| `planning/` | [`planning/README.md`](planning/README.md) | Before the test: from a pressure, a velocity, a stress or a strain to the whole shot and its predicted response.  Learns pressure to velocity from the recorded shots (`fit_launch`) and solves with any flow-stress source (`plan_shot`). |

The package is **dual-mode**: notebooks consume `core` directly with plain numpy inputs (no ontology required), and the SHPB wizard drives the full `io → core → metrics` round-trip via the ontology-backed assembly helpers.

Top-level modules beside the subpackages: `pipeline.py` (the Qt-free analysis state, `AnalysisState`, the inputs `load_raw_csv` (the required `RAW_CHANNELS` and the optional `OPTIONAL_RAW_CHANNELS`, the laser gate, from the ontology's `dyn:hasRawSeries` / `dyn:hasOptionalRawSeries`) / `load_specimen_data`, the stages `detect_windows` (the computed windows; its pulse points: `derived_pulse_points`, the striker's `2L/C`, the computed value, where the operator set none, the rule the wizard's detection page and the headless service share; the operator's windows: `check_windows`, the hand-set rule, `settle_windows` / `effective_windows`, the operator's window over the computed one on `state.pulse_windows`) / `computed_settings` (the method's numeric detection and segmentation settings, k-trials and t = 0 threshold, today's rule on both routes) / `note_operator_setting` (whether a form's value is the operator's) / `effective_pulse_points` (the pulse points in effect, operator's else computed: the trust card's pulse end) / `segment_pulses` / `apply_stored_shifts` / `search_shifts` (the platform's one shift search: the two-pass seeded ensemble, `PulseAligner.align_ensemble`, or with `ensemble=False` one seeded search replaying a stored one; it records the shifts, the front index and the search's evidence on `state.shift_search`, an `io.shift_search.ShiftSearch`: the passes, the chosen run's seed and fitness, whose last pass's box and seed replay it; the alignment form data keeps only the inputs; weights from `alignment_weights` (an absent one at its legacy value; `absent_weights` writes those out), gauge factors from `strain_factors`) / `align_shifts` (the execution the wizard's alignment page and the headless service share: `search_mode`'s verdict, the one replay-or-search rule both apply to a stored record, one seeded search while the stored search inputs, `search_inputs` and the first seed, are unchanged, else the ensemble; a replay that reproduces the stored search keeps its evidence) / `automatic_search_box` (a new analysis's box on both routes: around the v2 rules' pair, else the geometric one, widened once) / `calculate` / `evaluate_metrics` (the full trust card of a specimen test, the reduced card of an elastic bar-on-bar test; the wizard's results page calls it too), and the geometry `expected_shifts` (the transmitted shift alone on an elastic test) / `shift_source` (one word for a pair; the record carries `dc:source` per shift), reading the parameters from the form-data dicts as the wizard stores them; the headless SHPB service, `dynamat.services.shpb_tests`, runs on it), `regenerate.py` (rebuild `processed/` from `raw/` + the stored parameters on the pipeline; re-detected windows are checked against the stored indices, the stored ones used), `reprocess.py` (rewrite per-series uncertainties), and `checks.py`, the **acceptance checks** that replace the operator's visual checks (2026-10-13):

| # | Check | Pass when |
|---|---|---|
| 1 | Replay | re-detection with the stored parameters gives the stored windows (`n/a` while the operator's windows are in effect); one seeded search on the stored box and seed gives the computed shifts (`n/a` when the record has none, the operator's shifts alone; an operator shift applied over them is named; with the search checks) |
| 2 | Bar wave speed | `2 d_inc / (t_ref - t_inc)` from the arrivals within -4.0 % / +3.1 % of the incident bar material's `dyn:hasWaveSpeed` (its consensus when it has one; 4750-5100 m/s on C350, 4876-5236 on ST4140; the fixed 4750-5100 without a bar wave speed; per bar material since 2026-11-23, before which every bar got the C350 band and the DCS ST4140 elastics read 5075-5124 m/s against it); an arrival is the pulse's segment peak walked back to 10 % (`core.pulse_characteristics.segment_arrival`); elastic: `(d_inc + d_trs) / (t_trs - t_inc)`, the stored `dyn:hasMeasuredWaveSpeed` (`calculate_measured_wave_speed`) |
| 3 | Transmitted lag | transmitted arrival (as in check 2) within 1500 samples of the catalog geometry |
| 4 | Pulse duration | incident 50 % width / `2L/C` in 0.85-1.05 |
| 5 | Segment containment | main lobe >= 500 samples from both segment edges; centring drops < 0.5 % of the energy |
| 6 | Scoring region | >= 200 samples |
| 7 | Shift evidence (`U` / `S`) | hand-set shifts within 300 samples of the v2 estimate (warn <= 600; U); searched shifts: the v2 T estimators within 250, R timing vs amplitude within 300 (S) |
| 8 | Equilibrium timing (`E`) | RMS of the T + R vs I crossing-time gaps at 10/25/50/75 % <= 320 samples (warn <= 450) |
| 9 | Equilibrium bands | Stage-4 FBC plateau / CCC / NRMSE / SRCV against their trust-card bands: a test descriptor, `warn` at worst (the operators' analyses pass all four on 5 of 95) |
| 10 | Pulse-anchored windows | each window's centre within half a pulse of the matched-filter window (`decision_rules.anchored_windows`); `warn` otherwise |
| 11 | t = 0 threshold (descriptor) | the toe strain, the 1-wave strain when the 1-wave stress first reaches 30 % of its peak (`checks.toe_strain`), at the chosen threshold <= 1.5 % (`warn` above, never a failure); the toe strain of each candidate 0.02 .. 0.20 in `facts["front_threshold"]` and plot panels 5-6 |
| 12 | Loading slope vs E | the 1-wave loading slope (10-40 % of the peak stress, `report.curve_results`) at most 1.30 x the specimen material's `dyn:hasElasticModulus` (`E_REFERENCE_TOLERANCE` 0.30; `warn` above: stiffer than the material; below 0.70 x noted, never flagged); `n/a` without a slope, a reference or a specimen; the 0.2 % offset yield in the detail |

Check 11 (2026-10-15) shows the operator the trade of the t = 0 threshold without choosing it: the threshold stays the operator's per-test choice (default 0.08 from the ontology), nothing applies a candidate, and the alignment does not depend on it (the fitness's toe term uses its own crossings).  Calibrated on the 95 operator-revised analyses at their own thresholds: the 30 % level gives medians 0.12 % (SS316), 0.24 % (A356), the "yield near 0.2 %" start; 1.5 % (the user's example of an "exponential" start, 500 MPa near 1.5 %) is exceeded by 7 of 95 (0.2 % would flag 51).  Moving the threshold from 0.02 to 0.12 changes the toe strain by a median 0.07 % (max 0.41 %): on those records the start of the curve is set more by the alignment (a late transmitted pulse leaves strain before stress) than by t = 0.  A stress already above zero at t = 0 is the pulse start, never flagged.

Check 12 (2026-11-30) is the elastic part's reference point: a loading slope above the material's modulus is not physical, and on Al7075-T6 it was the stored median (2.94 x, 4 of 28 within +/- 30 %), which left the JC calibration's A and n unidentifiable; re-timing T and R brought the 13 applied tests to 0.93-1.10 x.  A slope far below is usual on an SHPB loading branch (SS316 median 0.68 x), so it is noted only.  The yield is reported beside the ratio because the shifts that move the slope move the 0.2 % offset yield too (Al7075-T6: up to 230 MPa lower).  `checks.elastic_slope(state, om)` is the one computation: check 12 (through `check_inputs_from_state`), the wizard's results page ("Calculated Characteristics": Loading Modulus, E / Reference, Yield) and the dashboard's `e_over_ref` flag all read it or its constant.

Checks 7-10 were reworked on 2026-10-15 for the two-pass seeded ensemble: the old bounds and seed-agreement checks judged the old search; the ensemble reports its pass spreads (`facts["alignment_search"]`, from `CheckInputs.search`) and the shift replay moved into check 1.  U, S and E are `decision_rules`' verdicts on the v2 estimate (`facts["rules_v2"]`), which needs both gauges' volts-to-strain factors (`CheckInputs.strain_factors`), else `n/a`.

An **elastic bar-on-bar test** (`CheckInputs.is_elastic`, set from the state) runs the same checks with these substitutions (2026-10-14, reworked 2026-10-15): check 2 measures the bar wave speed incident -> transmitted, `(d_inc + d_trs) / (t_trs - t_inc)` (what the record stores as `dyn:hasMeasuredWaveSpeed` when its transmission bar's echo is unusable; other records store the echo speed), in the same band around the incident bar material's wave speed; checks 7 and 8 are `n/a` (the v2 estimators are three-pulse rules); check 9 judges the transmission coefficient `TC` (the calibration certificate's value) with the trust card's own band (`assess_tc`: 0.95-1.05 pass, 0.90-1.10 warn, else fail: a calibration quantity).  Checks 1 (the one-shift replay), 3, 4, 5, 6 and 10 apply unchanged (same operations on the two pulses).  The PNG's panel 3 shows the aligned incident and transmitted pulses, panel 4 the elastic fitness over T.  The thresholds are the specimen corpus's: there is no elastic corpus yet (2 records).

`run_checks(CheckInputs) -> CheckReport` (each `CheckResult` carries status, value, unit, limits, detail); `check_inputs_from_state(state, om)` builds the inputs from a wizard or headless analysis state (catalog wave speeds and gauge distances, converted to SI); `write_diagnostics(report, dir)` writes `<test>_checks.json` and a 6-panel `<test>_checks.png` (raw traces with windows and expected arrivals; segments with edge margins; the equilibrium figure with the scoring region and science window; the score map over (T, R) with the bounds, the chosen point and the geometric prediction; the start of the 1-wave stress-strain curve at the chosen and the extreme candidate t = 0 thresholds; the candidates' toe strains); `write_batch_report(reports, path)` writes one HTML page, failures first.  Thresholds are module constants citing the 2026-10-13 corpus.  Geometry checks use catalog wave speeds, never measured ones.

`report.py` is the **headless run dashboard** (2026-10-15; page and data contract 2026-10-16).  Every analysis with a report directory (`dynamat shpb analyze --report-dir DIR`, dry run or `--apply`; the service calls `report.update_dashboard`) writes `DIR/<test>_row.json` (`build_row`, `ROW_VERSION` 2: identity, run status, detection, alignment, the pass-2 ensemble spread and member agreement, the checks with unit and limits, the summary of `analysis_summary`, which carries the incident and transmission strain gauges from the state's gauge mapping), then rebuilds from every row file there (`rebuild_dashboard(dir, title=None, subtitle=None)`): `DIR/runs.csv` (`table_records`, `CSV_COLUMNS`, for spreadsheets and scripts), `DIR/run_data.json` (`dashboard_data`, the page's data, schema `dynamat.shpb.run-dashboard/2`, the `RunDashboard` TypedDicts) and `DIR/index.html` (`render_page`: the packaged template `templates/run_dashboard.html`, read with `importlib.resources` and shipped as package data, with the same JSON injected into its `<script type="application/json" id="run-data">`, `</` written `<\/`).  `DIR/report.json` (`write_report_info`) keeps the title (default: the directory's name; `--report-title`), the subtitle and the creation time across rebuilds.  An agent's report directories go under `agent_runs/<YYYY-MM-DD>_<slug>/` at the repository root (git-ignored, one folder per session).  One row file per test, so parallel runs into one directory never share a file; the CSV, data and page are replaced atomically.  Version 1 rows (2026-10-15) still read; they carry no gauges.  The **session** is the tests of the directory sharing the test date, incident and transmission bars and striker bar (`S1`, `S2`, ... in date order); it is the reference (no reference run).

The data: `run` (title, subtitle, kind, created, run dates, code SHA read from the git files, `decision_rules.RULES_VERSION`, status counts, total time, the method: fitness weights, ensemble settings with `DE_POPSIZE` and `MEMBER_AGREEMENT_SAMPLES`, k-linear; the thresholds; the known issues that matched), `sessions` (date, bars, striker, shapers, materials, striker velocity range, whether judged: `SESSION_MIN_TESTS`, the tests) and `tests` (identity, gauges, detection, alignment, equilibrium, results, the checks, the tiered flags, the 1-wave and 3-wave curves thinned to every second stored point, the diagnostic PNG's file name, errors).  The page draws, from that data alone: a masthead with the run stamp; a summary line and tiles (tests, needing attention, known issue only, did not finish); *Needs attention* (a card per test with an action or review flag, its reasons; known issues and information folded below); a card per session (setup, the 1-wave curves overlaid as SVG, the T and R shifts against the session median in scaled MADs with the +/- 3 band); the test ledger grouped by session (striker, T / R shift with its position in the search box, source, FBC, 1w-3w RMS, yield, peak and flow stress, plateau rate, max strain, toe, the 11 checks as dots, the flag chips, a verdict); a drawer per test (1-wave vs 3-wave curve, flags, note, the 6-panel diagnostic linked beside `index.html`, detection / alignment / results detail, the checks with their limits); the method and flag rules.  Verdicts (approve / reject / revisit) and notes stay in `localStorage` (every access in try/catch), keyed by title and creation time; *Copy verdicts CSV* gives `test, verdict, T, R, source, flags, note`.  Inline CSS / JS; the fonts come from Google Fonts when online (system fallbacks otherwise).

Each flag has a **tier** (`FLAG_TIERS`, `FLAG_LABELS`):

| Tier | Flags |
|---|---|
| action | the run failed or asked for bounds (`status`); a window at the record edge or a segment cutting a lobe (check 5) |
| review | a searched (computed) shift within 10 % of the half-width from a bound (`BOUND_NEAR_FRACTION`; an operator shift beside it is not judged against the box); pass-2 std > 50 samples (`ENSEMBLE_STD_MAX`); fewer than 4 of 5 members agreeing (`MIN_AGREEING_MEMBERS`); a shift, FBC, timing RMS (check 8) or 1w-3w RMS more than 3 scaled MADs from the session median (`SESSION_MAD_LIMIT`, sessions of 3+, MAD floors); toe > 1.5 % (`checks.TOE_STRAIN_FLAG`); a failed acceptance check (`CHECK_FLAG_TIER`) |
| info | E outside +/- 30 % of the material's `dyn:hasElasticModulus` (`checks.E_REFERENCE_TOLERANCE`, check 12's; a slope stiffer than that is also check 12's warning); default detection parameters; striker velocity > 10 % off the session median (`STRIKER_VELOCITY_TOLERANCE`; the velocity readings are not that precise, 2026-10-23) |
| known | a failed check a `KNOWN_ISSUES` rule explains: `KnownIssue(check, gauge_role, gauge, text)`; today check 3 on a test whose transmission gauge is `StrainGauge_SHPB_002` (legacy gauge position) |

Hand-set shifts show `n/a (User)` for the ensemble, a replay `n/a (replay)`, an ask `n/a (asked)`.  The results are review numbers computed from the 1-wave curve (E: the loading-branch slope between 10 and 40 % of the peak stress; plateau values over the trust card's science window); the ensemble spread and agreement are not stored on the record.

## Ontology Terms Used

None at the package facade level.  Each subpackage declares its own URI inventory — see the per-subpackage README for the full list.  Summary:

- **`core/`** — none directly; all calculator inputs/outputs are plain numpy arrays + Python floats.  Detection / alignment / segmentation parameter URIs and `dyn:SeriesType` mappings are owned by the wizard pages and `io.series_config` respectively.
- **`io/`** — reads specimen / equipment / material / gauge individuals via `SHPBDomainQueries`; writes `dyn:DataSeries` + `dyn:AnalysisFile` instances with full provenance triples (`dyn:derivedFrom`, `qudt:relativeStandardUncertainty`).
- **`metrics/`** — materialises `dyn:Metric_*` measurement BNodes, `dyn:hasScienceWindow*` scalars, and `dqv:hasQualityMeasurement` / `dqv:hasQualityAnnotation` BNode lists through `metrics.bridge` at form-data assembly time.
- **`planning/`** — reads the launch conditions of every `dyn:SHPBCompression` and the bars', strikers' and materials' catalog values; writes nothing.

## Public API

The package facade re-exports the six user-facing classes from `core` for notebook convenience:

```python
from dynamat.mechanical.shpb import (
    PulseDetector, PulseAligner, PulseCharacteristics,
    PulseCharacteristicsResult, StressStrainCalculator, TukeyWindow,
)
```

For everything else — provenance trio, io entry points, metrics evaluators — consume the subpackage import path directly:

```python
# Provenance (chain-of-derivation table for io.results_graph_builder)
from dynamat.mechanical.shpb.core import (
    SHPB_PROVENANCE_RULES, ProvenanceRule, walk_to_pulses,
)

# IO (ontology bridge)
from dynamat.mechanical.shpb.io import (
    SpecimenLoader, CSVDataHandler, build_calculator, build_series_graph,
)

# Metrics (DQV trust-card scoring)
from dynamat.mechanical.shpb.metrics import (
    evaluate_all, evaluate_elastic,
    MetricsResult, MetricValue, ScienceWindow,
)
```

## Usage

**Notebook-style standalone** (no ontology, plain numpy in / numpy out):

```python
from dynamat.mechanical.shpb import PulseDetector, PulseAligner, StressStrainCalculator

det = PulseDetector(pulse_points=15000, polarity="compressive")
window = det.find_window(incident_raw, lower_bound=10000)
inc_seg = det.segment_and_center(incident_raw, window, n_points=25000)
# ... repeat for transmitted + reflected, then align ...

calc = StressStrainCalculator(
    bar_area=283.53e-6, bar_wave_speed=4953.3, bar_elastic_modulus=199.99e9,
    specimen_area=126.68e-6, specimen_height=6.5e-3,
)
results = calc.calculate(inc_a, trs_a, ref_a, time_a)  # SI in / SI out
```

**Wizard-driven full round-trip** (ontology-backed, from analysis state):

```python
from dynamat.mechanical.shpb.io import build_calculator, build_series_graph
from dynamat.mechanical.shpb.metrics import evaluate_all
from dynamat.mechanical.shpb.metrics.bridge import (
    extract_metrics_inputs, metrics_result_to_form_data,
)

calc = build_calculator(state, ontology_manager=om)            # SI conversion at boundary
results = calc.calculate(inc_a, trs_a, ref_a, time_a)
state.calculation_results = results                            # display units (set by results_page)
state.calculation_results_si = results_si                      # SI mirror (for bridge)
graph = build_series_graph(state, ontology_manager=om)         # dyn:DataSeries + provenance

inputs = extract_metrics_inputs(state, ontology_manager=om)    # SI from state
metrics_result = evaluate_all(**inputs)
form_data = metrics_result_to_form_data(metrics_result, ontology_manager=om)
```

See the subpackage READMEs for the full per-symbol API reference.

## Dependencies

**Upstream** (imports from):
- `numpy`, `scipy.signal`, `scipy.optimize`, `scipy.integrate` — `core` numerical primitives.
- `pandas` — `io.csv_data_handler` raw-signal validation + DataFrame I/O.
- `rdflib` — `io` graph assembly and read paths.
- `dynamat.ontology` — `OntologyManager`, `DomainQueries`, `SHPBDomainQueries`, `QUDTConverter` (consumed by `io` and `metrics.bridge`).
- `dynamat.gui.parsers.rdf_core` — used by `io.results_graph_builder` to write `qudt:QuantityValue` BNodes through the canonical helper.

**Downstream** (imported by):
- `dynamat.gui.widgets.analysis.shpb.pages.*` — production wizard pages drive every public class in this package.
- `dynamat.ontology.rules.calculation_engine` — wraps `PulseCharacteristics` for the dependency-driven pulse-calc methods exposed to the wizard.
- Notebooks under `notebooks/shpb/` — direct `core` + `metrics` usage for ad-hoc analysis.
- `tests/unc/` — uncertainty-propagation regression tests across the `core` calculator and the `metrics` stage modules.

## Notes / Gotchas

- **SI-in / SI-out invariant on `core`.**  Every `StressStrainCalculator` numeric input must be in SI base units (m, m/s, Pa, kg/m³, J/(kg·K)).  Display-unit conversion happens at the `io.calculator_builder` boundary via `DomainQueries.convert_property_to_si` — never inside `core`.  This invariant is what made the latent ATR×1e6 + ISC×1e6 unit bugs (caught during the metrics doc pass, commit `05b0f70`) reproducible and fixable in one place.
- **State-level dual storage for calculator output.**  The wizard's `SHPBAnalysisState` carries calculator output in two parallel dicts: `calculation_results` (display units, for plots / CSV / characteristic labels) and `calculation_results_si` (SI, for the metrics bridge).  Both are populated at calculation time on the results page; consumers should pick the right dict for their context — the bridge previously did a broken display→SI roundtrip that silently delivered display arrays to evaluators expecting SI.
- **Cycle-free cold imports.**  `io.calculator_builder` and `io.results_graph_builder` defer their `dynamat.ontology` / `dynamat.gui.parsers` imports inside the public function bodies — top-level package imports run during the wizard's boot sequence before `OntologyManager` is fully initialised, and a module-level import would close a cycle through `ontology/__init__.py`'s eager gui-chain load.  Keep the deferred-import pattern in any new io helpers that need the ontology façade.
- **Provenance is canonical at `core.stress_strain.SHPB_PROVENANCE_RULES`.**  The 42-entry `dict[str, ProvenanceRule]` table (with `kind` / `sources` / `unc_channel` fields per entry) is the single source of truth for the chain-of-derivation graph and the relative-uncertainty channel selection.  `io.results_graph_builder` consumes it directly when assembling `dyn:derivedFrom` and `qudt:relativeStandardUncertainty` triples on processed `dyn:DataSeries` instances.  The previous partial maps (`SHPB_DERIVATION_MAP` + `UNCERTAINTY_KEY_MAP` in `series_config.py`) were deleted in commit `f319d54`; do not reintroduce per-purpose lookup tables.
- **Single source for the Taylor-Quinney coefficient.**  `TAYLOR_QUINNEY_BETA = 0.9` lives in `metrics/thresholds.py` and is consumed by `core.StressStrainCalculator` (Tier-2 thermal default) and by `metrics.stage_6_sanity.calculate_adiabatic_temperature_rise`.  Change the threshold once and both layers pick it up.  This is the only `core → metrics` import — `thresholds.py` is pure-constants with zero imports of its own, so no cycle risk.
- **The response end (`dyn:hasResponseEndIndex`, 2026-12-10).**  The operator's end of the specimen response: an exclusive sample index on the incident segment, set in the alignment page's first group (after the t = 0 threshold) or with `dynamat shpb analyze --response-end N`.  The aligner never shifts the incident, so one index ends all three aligned pulses, and the end moves with the windows and shifts.  The processed files keep the whole segment (25 000 points); every consumer reads the response up to the end through one helper module, `io.response_end` (the state's view: `pipeline.response_end` / `response_results`): the results page's plots and numbers, the trust card (every metric but `TailTruncation`; the science window keeps its 15/85 % of the whole pulse and ends at the response end when that comes first), checks 11 and 12, the run summary and dashboard, the Visualize tab, the PINN loader's loading and assessment windows, the shot predictor's recorded tests (their response, bar pulses and measured-pulse solve; the velocity and bar-end travel read the whole incident pulse), the LS-DYNA boundary curve and run end, and the sim-vs-experiment overlay.  `dyn:hasCenteredSegmentPoints` (set by every alignment, no longer a form field) is the segment length the end was set in: an alignment in another length clears it (`pipeline._finish_alignment`), shifts that change under it are flagged.  Absent or 0: the whole segment.  Never on an elastic test.
- **`utils/` does not exist.**  A previous `mechanical/shpb/utils/` subpackage (containing `SHPBReanalyzer`) was deleted as commit 0 of the SHPB doc pass (`a6f28df`); the notebook that demonstrated it (`notebooks/shpb/SHPB_Reanalysis_Example.ipynb`) was removed in the pre-publication sweep.  Headless recomputation now lives in `reprocess.reprocess_specimen`.

## See Also

- [`core/README.md`](core/README.md) — signal-processing API reference + per-formula notes.
- [`io/README.md`](io/README.md) — ontology bridge + SI round-trip pattern.
- [`metrics/README.md`](metrics/README.md) — DQV trust-card scoring + per-stage metric inventory.
- [`planning/README.md`](planning/README.md) — shot planning: launch curve, pulse shape, response.
- `src/dynamat/gui/widgets/analysis/shpb/` — SHPB wizard pages (production driver).
- `src/dynamat/ontology/query/shpb_domain_queries.py` — SHPB-specific batch ontology queries.
- `notebooks/shpb/SHPB_Analysis.ipynb` — interactive walk-through of the standalone pipeline.
- `notebooks/shpb/SHPB_Analysis_RDF.ipynb` — interactive walk-through of the RDF round-trip.
- `tools/STATISTICS_SPEC.md` — unified statistics structure consumed by the metrics layer.
- `memory/project_shpb_doc_pass_plan.md` — plan + commit log for the SHPB doc pass this README closes the package-root leg of.
