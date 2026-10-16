# SHPB Toolkit

Split Hopkinson Pressure Bar analysis — pulse detection, stress-strain computation, ontology bridge, and DQV trust-card scoring.

## Role in the Platform

`dynamat.mechanical.shpb` packages the platform's high-strain-rate compression analysis pipeline.  Three subpackages divide responsibility along the I/O ↔ analysis ↔ assessment seams:

| Subpackage | README | Purpose |
|---|---|---|
| `core/` | [`core/README.md`](core/README.md) | Pure-Python signal processing — pulse detection (`PulseDetector`), multi-criteria alignment (`PulseAligner`), 1-wave + 3-wave stress-strain computation with uncertainty propagation (`StressStrainCalculator`), Tukey tapering (`TukeyWindow`), pulse-characteristic theory (`PulseCharacteristics`).  No RDF or Qt coupling. |
| `io/` | [`io/README.md`](io/README.md) | Bridges between raw CSV / RDF and the `core` pipeline.  `SpecimenLoader` queries specimens + equipment; `build_calculator` assembles a configured `StressStrainCalculator` with unit-aware SI conversion; `build_series_graph` writes the windowed + processed `dyn:DataSeries` graph; `CSVDataHandler` validates raw signal CSVs. |
| `metrics/` | [`metrics/README.md`](metrics/README.md) | Multi-stage DQV trust-card scoring built on `core` calculator output.  `evaluate_all` produces a `MetricsResult` carrying 40 of the 41 `dqv:Metric` individuals across nine stages (critical pre-check → signal quality → preconditions → equilibrium → science window → conservation → sanity → posttest → annotations; counts in `ontology/class_individuals/metrics_individuals.ttl`).  `evaluate_elastic` covers the bar-on-bar calibration path. |

The package is **dual-mode**: notebooks consume `core` directly with plain numpy inputs (no ontology required), and the SHPB wizard drives the full `io → core → metrics` round-trip via the ontology-backed assembly helpers.

Top-level modules beside the subpackages: `pipeline.py` (the Qt-free analysis state, `AnalysisState`, the inputs `load_raw_csv` / `load_specimen_data`, the stages `detect_windows` / `segment_pulses` / `apply_stored_shifts` / `search_shifts` (the platform's one shift search: the two-pass seeded ensemble, `PulseAligner.align_ensemble`, or with `ensemble=False` one seeded search replaying a stored one; it writes the chosen member's box and seed, which replay it, and returns the `EnsembleAlignment`; the wizard's alignment page and the headless service both call it; weights from `alignment_weights` (an absent one at its legacy value; `absent_weights` writes those out), gauge factors from `strain_factors`; `search_mode` is the one replay-or-search rule both apply to a stored record: one seeded search while the stored search inputs, `search_inputs`, are unchanged, else the ensemble) / `calculate` / `evaluate_metrics` (the full trust card of a specimen test, the reduced card of an elastic bar-on-bar test; the wizard's results page calls it too), and the geometry `expected_shifts` (the transmitted shift alone on an elastic test) / `shift_source`, reading the parameters from the form-data dicts as the wizard stores them; the headless SHPB service, `dynamat.services.shpb_tests`, runs on it), `regenerate.py` (rebuild `processed/` from `raw/` + the stored parameters on the pipeline; re-detected windows are checked against the stored indices, the stored ones used), `reprocess.py` (rewrite per-series uncertainties), and `checks.py`, the **acceptance checks** that replace the operator's visual checks (2026-10-13):

| # | Check | Pass when |
|---|---|---|
| 1 | Replay | re-detection with the stored parameters gives the stored windows (`n/a` for hand-set windows); one seeded search on the stored box and seed gives the stored shifts (`n/a` for hand-set shifts; with the search checks) |
| 2 | Bar wave speed | `2 d_inc / (t_ref - t_inc)` from the raw arrivals in 4750-5100 m/s |
| 3 | Transmitted lag | raw transmitted arrival within 1500 samples of the catalog geometry |
| 4 | Pulse duration | incident 50 % width / `2L/C` in 0.85-1.05 |
| 5 | Segment containment | main lobe >= 500 samples from both segment edges; centring drops < 0.5 % of the energy |
| 6 | Scoring region | >= 200 samples |
| 7 | Shift evidence (`U` / `S`) | hand-set shifts within 300 samples of the v2 estimate (warn <= 600; U); searched shifts: the v2 T estimators within 250, R timing vs amplitude within 300 (S) |
| 8 | Equilibrium timing (`E`) | RMS of the T + R vs I crossing-time gaps at 10/25/50/75 % <= 320 samples (warn <= 450) |
| 9 | Equilibrium bands | Stage-4 FBC plateau / CCC / NRMSE / SRCV against their trust-card bands: a test descriptor, `warn` at worst (the operators' analyses pass all four on 5 of 95) |
| 10 | Pulse-anchored windows | each window's centre within half a pulse of the matched-filter window (`decision_rules.anchored_windows`); `warn` otherwise |
| 11 | t = 0 threshold (descriptor) | the toe strain, the 1-wave strain when the 1-wave stress first reaches 30 % of its peak (`checks.toe_strain`), at the chosen threshold <= 1.5 % (`warn` above, never a failure); the toe strain of each candidate 0.02 .. 0.20 in `facts["front_threshold"]` and plot panels 5-6 |

Check 11 (2026-10-15) shows the operator the trade of the t = 0 threshold without choosing it: the threshold stays the operator's per-test choice (default 0.08 from the ontology), nothing applies a candidate, and the alignment does not depend on it (the fitness's toe term uses its own crossings).  Calibrated on the 95 operator-revised analyses at their own thresholds: the 30 % level gives medians 0.12 % (SS316), 0.24 % (A356), the "yield near 0.2 %" start; 1.5 % (the user's example of an "exponential" start, 500 MPa near 1.5 %) is exceeded by 7 of 95 (0.2 % would flag 51).  Moving the threshold from 0.02 to 0.12 changes the toe strain by a median 0.07 % (max 0.41 %): on those records the start of the curve is set more by the alignment (a late transmitted pulse leaves strain before stress) than by t = 0.  A stress already above zero at t = 0 is the pulse start, never flagged.

Checks 7-10 were reworked on 2026-10-15 for the two-pass seeded ensemble: the old bounds and seed-agreement checks judged the old search; the ensemble reports its pass spreads (`facts["alignment_search"]`, from `CheckInputs.search`) and the shift replay moved into check 1.  U, S and E are `decision_rules`' verdicts on the v2 estimate (`facts["rules_v2"]`), which needs both gauges' volts-to-strain factors (`CheckInputs.strain_factors`), else `n/a`.

An **elastic bar-on-bar test** (`CheckInputs.is_elastic`, set from the state) runs the same checks with these substitutions (2026-10-14, reworked 2026-10-15): check 2 measures the bar wave speed incident -> transmitted, `(d_inc + d_trs) / (t_trs - t_inc)` (what the record stores as `dyn:hasMeasuredWaveSpeed`), in the same 4750-5100 m/s band; checks 7 and 8 are `n/a` (the v2 estimators are three-pulse rules); check 9 judges the transmission coefficient `TC` (the calibration certificate's value) with the trust card's own band (`assess_tc`: 0.95-1.05 pass, 0.90-1.10 warn, else fail: a calibration quantity).  Checks 1 (the one-shift replay), 3, 4, 5, 6 and 10 apply unchanged (same operations on the two pulses).  The PNG's panel 3 shows the aligned incident and transmitted pulses, panel 4 the elastic fitness over T.  The thresholds are the specimen corpus's: there is no elastic corpus yet (2 records).

`run_checks(CheckInputs) -> CheckReport` (each `CheckResult` carries status, value, unit, limits, detail); `check_inputs_from_state(state, om)` builds the inputs from a wizard or headless analysis state (catalog wave speeds and gauge distances, converted to SI); `write_diagnostics(report, dir)` writes `<test>_checks.json` and a 6-panel `<test>_checks.png` (raw traces with windows and expected arrivals; segments with edge margins; the equilibrium figure with the scoring region and science window; the score map over (T, R) with the bounds, the chosen point and the geometric prediction; the start of the 1-wave stress-strain curve at the chosen and the extreme candidate t = 0 thresholds; the candidates' toe strains); `write_batch_report(reports, path)` writes one HTML page, failures first.  Thresholds are module constants citing the 2026-10-13 corpus.  Geometry checks use catalog wave speeds, never measured ones.

`report.py` is the **headless run dashboard** (2026-10-15).  Every analysis with a report directory (`dynamat shpb analyze --report-dir DIR`, dry run or `--apply`; the service calls `report.update_dashboard`) writes `DIR/<test>_row.json` (`build_row`: identity, run status, detection, alignment, the pass-2 ensemble spread and member agreement, the checks, the summary of `analysis_summary`) and a 3-panel `DIR/<test>_thumb.png` (I vs T + R, the 1-wave / 3-wave curves, the strain rate), then rebuilds from every row file there (`rebuild_dashboard`): `DIR/runs.csv` (`table_records`, the data source, `CSV_COLUMNS`), one `DIR/session_<hash>.png` per session, and `DIR/index.html` (`render_html`).  One row file per test, so parallel runs into one directory never share a file; the CSV and page are replaced atomically.  The **session** is the tests of the directory sharing the test date, incident and transmission bars and striker bar; it is the reference (no reference run).  The page: a header (run dates, code SHA read from the git files, `decision_rules.RULES_VERSION`, the fitness weights, the ensemble settings and `DE_POPSIZE`, status counts saved / dry-run / asked / failed, total time, the CSV link); a *needs attention* strip (every flagged test with its reasons); a panel per session (the 1-wave curves with session outliers red, T and R shifts against shot order with the median +/- 3 MAD band, E and the flow stress against the plateau strain rate); the table, one row per test, in column groups with their flag rules:

| Group | Columns | Flag |
|---|---|---|
| Identity | test, specimen, material, session, striker length / velocity, pulse shaper | striker velocity > 10 % off the session median (`STRIKER_VELOCITY_TOLERANCE`) |
| Run | status (saved / dry-run / asked / failed), time | asked or failed |
| Detection | I / T / R window starts, parameter source (session / stored / given / default / user), T/I and R/I peak ratios | default parameters; a window at the record edge or a segment cutting a lobe (check 5) |
| Alignment | T / R shifts, box, distance to the nearest bound in % of the half-width, pass-2 std T / R, members agreeing (+/- `MEMBER_AGREEMENT_SAMPLES`), seed, t = 0 threshold, shift source | within 10 % of a bound (`BOUND_NEAR_FRACTION`); std > 50 samples (`ENSEMBLE_STD_MAX`); fewer than 4 of 5 agreeing (`MIN_AGREEING_MEMBERS`).  Hand-set shifts show `n/a (User)`, a replay `n/a (replay)`, an ask `n/a (asked)` |
| Session | T / R deviation from the session median, in samples and scaled MADs (floor 10 samples) | > 3 MAD (`SESSION_MAD_LIMIT`; sessions of 3+, `SESSION_MIN_TESTS`) |
| Equilibrium | FBC (plateau), timing RMS (check 8), 1w-3w stress RMS in % of the peak | > 3 MAD from the session median |
| Results | E, E / the material's `dyn:hasElasticModulus`, 0.2 % offset yield, peak stress, max strain, plateau strain rate, toe strain (check 11) | toe > 1.5 % (`checks.TOE_STRAIN_FLAG`); E outside +/- 30 % of the reference (`E_REFERENCE_TOLERANCE`) |
| Checks | the 11-character P / W / F / - string, a tooltip per check | any F |

then the thumbnail linking to the 6-panel diagnostic, and a verdict (approve / reject / revisit) and note per row kept in `localStorage` (every access in try/catch; the page works without it) with an *Export verdicts CSV* button: `t, verdict, N_dT, N_dR, N_rms1w, N_rms3w, op_bound_T, op_bound_R, N_toe, A_toe, N_E, A_E, op_thr`, the header of the 2026-10-15 validation verdicts, plus `note` (the operator-comparison columns stay blank).  The results are review numbers computed from the 1-wave curve (E: the loading-branch slope between 10 and 40 % of the peak stress; plateau values over the trust card's science window); the ensemble spread and agreement are not stored on the record.  Self-contained: inline CSS / JS, relative image links, no network.

## Ontology Terms Used

None at the package facade level.  Each subpackage declares its own URI inventory — see the per-subpackage README for the full list.  Summary:

- **`core/`** — none directly; all calculator inputs/outputs are plain numpy arrays + Python floats.  Detection / alignment / segmentation parameter URIs and `dyn:SeriesType` mappings are owned by the wizard pages and `io.series_config` respectively.
- **`io/`** — reads specimen / equipment / material / gauge individuals via `SHPBDomainQueries`; writes `dyn:DataSeries` + `dyn:AnalysisFile` instances with full provenance triples (`dyn:derivedFrom`, `qudt:relativeStandardUncertainty`).
- **`metrics/`** — materialises `dyn:Metric_*` measurement BNodes, `dyn:hasScienceWindow*` scalars, and `dqv:hasQualityMeasurement` / `dqv:hasQualityAnnotation` BNode lists through `metrics.bridge` at form-data assembly time.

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

See the three subpackage READMEs for the full per-symbol API reference.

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
- **`utils/` does not exist.**  A previous `mechanical/shpb/utils/` subpackage (containing `SHPBReanalyzer`) was deleted as commit 0 of the SHPB doc pass (`a6f28df`); the notebook that demonstrated it (`notebooks/shpb/SHPB_Reanalysis_Example.ipynb`) was removed in the pre-publication sweep.  Headless recomputation now lives in `reprocess.reprocess_specimen`.

## See Also

- [`core/README.md`](core/README.md) — signal-processing API reference + per-formula notes.
- [`io/README.md`](io/README.md) — ontology bridge + SI round-trip pattern.
- [`metrics/README.md`](metrics/README.md) — DQV trust-card scoring + per-stage metric inventory.
- `src/dynamat/gui/widgets/analysis/shpb/` — SHPB wizard pages (production driver).
- `src/dynamat/ontology/query/shpb_domain_queries.py` — SHPB-specific batch ontology queries.
- `notebooks/shpb/SHPB_Analysis.ipynb` — interactive walk-through of the standalone pipeline.
- `notebooks/shpb/SHPB_Analysis_RDF.ipynb` — interactive walk-through of the RDF round-trip.
- `tools/STATISTICS_SPEC.md` — unified statistics structure consumed by the metrics layer.
- `memory/project_shpb_doc_pass_plan.md` — plan + commit log for the SHPB doc pass this README closes the package-root leg of.
