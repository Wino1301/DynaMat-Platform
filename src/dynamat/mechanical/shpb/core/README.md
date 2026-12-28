# SHPB Core

Numerical core of the SHPB analysis pipeline — pulse detection, alignment, stress-strain computation, and tapering.

## Role in the Platform

`mechanical.shpb.core` owns every formula and signal-processing primitive that turns raw oscilloscope gauge traces into stress-strain curves with propagated uncertainties.  Pure analytical code — no RDF, Qt, or I/O coupling — so notebooks, the SHPB wizard, and the metrics layer can all consume the same formulas.  Five files cover four pipeline stages:

1. **`pulse_windows.py`** — `PulseDetector` runs a matched-filter search (FFT cross-correlation against a unit-energy half-sine template) over the configured `k_trials` noise-threshold multipliers, picks the best window inside caller-supplied bounds, then `segment` widens / energy-centroid-centres / sign-masks the segment and returns a `Segment` (the array plus its raw-trace offset `raw_start` and the `centering_shift` applied); `segment_and_center` returns just the array.  The sign mask defaults to a hard floor (every polarity-opposite sample zeroed); `sign_tolerance` relaxes it into a one-sided bound so opposite-sign samples below `sign_tolerance * peak` survive, which preserves the pulse toe instead of clipping it to exactly zero.  Also computes pulse rise time between low/high percentage thresholds.
2. **`tukey_window.py`** — `TukeyWindow` generates tapered-cosine weights (`alpha ∈ [0, 1]`) for FFT-domain prep or ML feature extraction.  Special-cases `α=0` (rectangular) and `α=1` (Hann) for efficiency.
3. **`pulse_characteristics.py`** — `PulseCharacteristics` computes theoretical pulse properties (duration `2L/C`, length `2L`, strain amplitude `V/2C`, stress amplitude `ρCV/2`, sample count) from striker geometry + bar material, with internalised RSS uncertainty propagation.  The standalone `segment_arrival` reads a pulse's front (the segment's peak walked back to 10 %), peak and 50 % width on its segment, mapped to the raw trace by the segment's `raw_start`; `calculate_measured_wave_speed` takes the incident and transmitted segments and recovers the bar wave speed from their fronts (acceptance check 2 on every elastic test, and the record's `dyn:hasMeasuredWaveSpeed` on a bar whose echo is unusable).  Arrivals are read on the segment, never on the window alone (it can sit mid-pulse) nor on the whole trace (a later wave can carry its peak); ruled 2026-10-23.
4. **`pulse_alignment.py`** — `PulseAligner` runs SciPy `differential_evolution` over caller-supplied integer-shift bounds (seeded: `seed=`; integer trial vectors, no polish).  The 3-pulse `align()` is decided by two timing terms in absolute strain (`'toe'`: T's toe on the incident's, `decision_rules.t_estimate`; `'timing'`: the crossing times of T + R against the incident at 10-75 % of its peak, `decision_rules.EquilibriumTiming`), with FBC + CCC + SRCV + NRMSE as tie-breaks evaluated over the incident pulse's *linear region* (its loading ramp: the leading-edge slice between the steepest smoothed slope's `k_linear`-fraction crossings; `PulseAligner.scoring_region` returns it); `strain_factors=` (the gauges' volts-to-strain) puts the pulses in strain.  The elastic 2-pulse `align_elastic()` uses the same two terms (T alone timed against the incident) plus NCC + amplitude-normalised NRMSE for bar-on-bar calibration.  `compute_aligned_time` re-centres the time vector on the aligned incident-pulse rise.
5. **`stress_strain.py`** — `StressStrainCalculator` produces 1-wave + 3-wave engineering and true stress / strain / strain-rate plus every derived quantity (bar displacement, bar force, particle / face velocities, strain energy density, power density, work-hardening rate, instantaneous geometry, plus optional Tier-2 thermal: specific energy absorption + adiabatic temperature rise).  Single entry point `calculate()` orchestrates per-method analytical helpers (`particle_velocity_1w`, `stress_3w`, `power_density`, …) so the formulas live in one place.

Beside the pipeline, **`bar_echo.py`** measures the transmission bar's wave speed from one gauge trace (2026-12-10): `measure_echo_speed` cross-correlates the transmitted pulse with the trace that follows and reads `c = 2 L / lag` from its second pass, off the bar's free end.  No gauge distance, joint or pulse front enters it, only the bar length, so every specimen test measures it too.  It raises `EchoNotFound` with the reason when the record ends too early or nothing like the pulse comes back.  It needs a pulse that keeps its shape between the passes: the DCS bars' does not, and their catalog entry says so (`dyn:isEchoUnusable`).

**`incident_pulse.py`** reads a recorded incident pulse (2026-12-15): `measure_incident_pulse` gives its plateau strain and ramps, and `striker_velocity` the velocity that plateau means, `V = 2 c strain / share`, where the bar's `share` is two thirds when the momentum trap is closed at impact (`trap_share`).  It holds for a striker of the bar's material and diameter.  The record writer and the shot planner both take the velocity from here, so a test's record and the launch curves agree.  The laser gate is not used: it reads the striker before the bar, where it may still accelerate.

The module-scope `SHPB_PROVENANCE_RULES` table (in `stress_strain.py`, re-exported through the package as a `dict[str, ProvenanceRule]`) is the single source of truth for the chain-of-derivation graph and the relative-uncertainty channel selection.  Each entry carries `kind` / `sources` / `unc_channel` fields; the `walk_to_pulses` helper resolves transitive raw-pulse ancestors.  Consumed directly by `mechanical/shpb/io/results_graph_builder.build_series_graph` to attach `dyn:derivedFrom` and `qudt:relativeStandardUncertainty` triples on processed `dyn:DataSeries` instances.

## Ontology Terms Used

**None directly read or written by this package.**  Every numeric input/output is a plain Python float or numpy array; ontology coupling lives one layer up in `mechanical/shpb/io/`.  Downstream consumers map calculator outputs onto the following ontology individuals/properties:

- **Detection / alignment / segmentation parameters** stored on `dyn:PulseDetectionParams` / `dyn:AlignmentParams` / `dyn:SegmentationParams` instances by the wizard pages (`hasPulsePoints`, `hasKTrials`, `hasDetectionPolarity`, `hasMinSeparation`, `hasDetectionLowerBound`, `hasDetectionUpperBound`, `hasSelectionMetric`, `hasKLinear`, `hasFBCWeight`, `hasCCCWeight`, `hasSRCVWeight`, `hasNRMSEWeight`, `hasRampMatchWeight`, `hasInitialLinearityWeight`, `hasToeWeight`, `hasTimingWeight`, the requested search box `hasTransmittedShift` / `hasReflectedShift` as `dyn:BoundsQuantityValue` corridors, `hasSegmentThreshold`, `hasCenteredSegmentPoints`); the search itself and the shifts it chose are a `dyn:ShiftSearchActivity` and the test's `hasTransmittedShift` / `hasReflectedShift` values (`mechanical/shpb/io/shift_search.py`, since 2026-10-16).
- **Theoretical pulse characteristics** written as `qudt:QuantityValue` triples on the `dyn:SHPBCompression` test instance: `dyn:hasPulseDuration`, `dyn:hasPulseLength`, `dyn:hasPulseSpeed`, `dyn:hasPulseStrainAmplitude`, `dyn:hasPulseStressAmplitude`, `dyn:hasPulsePoints`; on an elastic test whose transmission bar is `dyn:isEchoUnusable`, `dyn:hasMeasuredWaveSpeed`.
- **The transmission bar's echo speed**, `dyn:hasEchoSpeed`, stated by the test's record on the bar itself (`record_writer.add_echo_speed`).
- **The striker velocity the incident pulse gives**, a second `dyn:hasStrikerVelocity` of the test beside the gate's reading (`record_writer.add_striker_velocity`).
- **Calculator output series** map onto `dyn:SeriesType` individuals via the `get_series_metadata` loader in `mechanical/shpb/io/series_config.py`: `dyn:Stress` / `dyn:TrueStress` / `dyn:Strain` / `dyn:TrueStrain` / `dyn:StrainRate` / `dyn:TrueStrainRate` / `dyn:BarForce` / `dyn:BarDisplacement` / `dyn:ParticleVelocity` / `dyn:StrainEnergyDensity` / `dyn:PowerDensity` / `dyn:WorkHardeningRate` / `dyn:InstantaneousLength` / `dyn:InstantaneousArea` / `dyn:TotalAbsorbedEnergy` / `dyn:SpecificEnergyAbsorption` / `dyn:AdiabaticTempRise` / `dyn:OutputFaceVelocity` / `dyn:DeformationVelocity` / `dyn:InputFaceVelocity` / `dyn:TransmissionCoefficient`.
- **Propagated uncertainty scalars** (`relative_uncertainty_*` keys on the result dict) become `qudt:relativeStandardUncertainty` literals on each `dyn:DataSeries`, with the channel-suffix lookup driven by `ProvenanceRule.unc_channel` on each `SHPB_PROVENANCE_RULES` entry.

## Public API

Nine symbols re-exported from `dynamat.mechanical.shpb.core`:

| Symbol | Kind | Purpose |
|---|---|---|
| `PulseDetector` | class | Matched-filter pulse detection + segmentation |
| `PulseAligner` | class | Multi-criteria shift optimisation (3-pulse + elastic 2-pulse) |
| `PulseCharacteristics` | class | Theoretical pulse properties from striker + bar parameters |
| `PulseCharacteristicsResult` | dataclass | Frozen result of `PulseCharacteristics.calculate()` |
| `StressStrainCalculator` | class | Full SHPB stress-strain pipeline (single entry: `calculate()`) |
| `TukeyWindow` | class | Tukey (tapered cosine) window generator |
| `ProvenanceRule` | dataclass | Frozen `(kind, sources, unc_channel)` triple — the row shape of `SHPB_PROVENANCE_RULES` |
| `SHPB_PROVENANCE_RULES` | dict | Canonical chain-of-derivation table for every calculator output |
| `walk_to_pulses` | function | Transitive walk over the rules dict to a column's raw-pulse ancestors |

The ~29 per-method helpers exposed on `StressStrainCalculator` (`particle_velocity_1w`, `bar_force_3w`, `power_density`, `work_hardening_rate`, etc. — covering both 1-wave + 3-wave engineering / true quantities, face velocities, energy, hardening, and geometry) are public methods.  Callers that need a single derived quantity in isolation can invoke them directly rather than walking the `calculate()` result dict.

The standalone module-level `segment_arrival` and `calculate_measured_wave_speed` functions in `pulse_characteristics.py` are also public but not in `__all__`; access via `from dynamat.mechanical.shpb.core.pulse_characteristics import calculate_measured_wave_speed, segment_arrival`.  So are `measure_echo_speed`, `EchoSpeed` and `EchoNotFound` in `bar_echo.py`: `from dynamat.mechanical.shpb.core.bar_echo import measure_echo_speed`; and those of `incident_pulse.py`: `from dynamat.mechanical.shpb.core.incident_pulse import measure_incident_pulse, striker_velocity, trap_share`.  Likewise `gauge_conversion_factor` in `stress_strain.py`, the volts-to-strain factor `Rg / (Vcal * GF * (Rg + Rcal))` that `StressStrainCalculator.voltage_to_strain` multiplies by: `from dynamat.mechanical.shpb.core.stress_strain import gauge_conversion_factor`.

### Decision rules (`decision_rules.py`)

The headless SHPB decision rules (v2), validated read-only on 95 operator-revised analyses (2026-10-14), as Qt-free functions that each return a frozen result carrying the decision, its evidence and its *asks* (conditions under which an operator must answer).  Imported as a module, not re-exported: `from dynamat.mechanical.shpb.core import decision_rules`.  Every constant is a weak recommendation with its validated range in its comment; sample counts assume 12.5 ns sampling.

| Function | Decides / judges |
|---|---|
| `choose_windows` / `anchored_windows` | Pulse windows: anchored matched-filter maxima (with geometry, then without), then `PulseDetector` with permissive k-trials, then an ask; the deciding rung is recorded as evidence |
| `choose_segment_points`, `containment`, `lobe_bounds`, `dropped_energy` | Segment length along 25000 -> 35000 -> 40000 while a lobe crowds an edge with no energy dropped |
| `t_by_crossing`, `t_by_toe`, `t_estimate`, `r_by_l2`, `r_by_timing`, `onset_guess`, `equilibrium_timing`, `EquilibriumTiming` | The T / R estimators in absolute strain (positive convention, `to_positive_strain`); `t_estimate` (the median of the three T estimators) and `EquilibriumTiming` (I's crossings computed once) are the targets of `PulseAligner`'s `'toe'` and `'timing'` terms |
| `spread_verdict`, `user_shift_verdict`, `equilibrium_timing_verdict` | Checks S (estimator spread, R timing vs amplitude), U (a shift pair vs the estimate), E (equilibrium timing RMS) |
| `raw_lags`, `shifts_from_raw_lags`, `striker_pulse_points` | Window-independent raw lags; `2L/c` of the logged striker |
| `align_v2`, `pick_front_threshold`, `session_deviation(s)`, `session_*_flag` | **Not wired; pending the method decision**: a deterministic shift pair, the session-mode front threshold, session consistency and data flags |

Wired: `t_estimate` and `EquilibriumTiming` (`PulseAligner`'s fitness), `align_v2`'s pair (the centre of the headless search box, `pipeline.toe_search_bounds`), the S / U / E verdicts and `anchored_windows` (acceptance checks 7, 8, 10).  Not wired: `choose_windows` as the detector (detection stays `PulseDetector`; anchored bounds measured worse), `choose_segment_points`, `pick_front_threshold`, the session rules.

## Usage

```python
import numpy as np
from dynamat.mechanical.shpb.core import (
    PulseDetector, TukeyWindow, PulseAligner, StressStrainCalculator,
    PulseCharacteristics,
)

# 1. Pre-test: theoretical pulse expectations
pulse_chars = PulseCharacteristics(
    striker_length=0.4572, bar_wave_speed=4953.3, bar_density=8050.0,
    striker_length_unc=0.001, bar_wave_speed_unc=10.0,
).calculate(striker_velocity=20.0, sampling_interval=1e-7,
            striker_velocity_unc=0.1)
print(f"expect {pulse_chars.pulse_points} samples, "
      f"{pulse_chars.pulse_duration*1e6:.0f} us duration")

# 2. Detect + segment from raw gauge trace
det = PulseDetector(pulse_points=pulse_chars.pulse_points,
                    k_trials=(5000, 2000, 1000), polarity="compressive")
inc_window = det.find_window(incident_raw, lower_bound=10000)
inc_seg = det.segment_and_center(incident_raw, inc_window, n_points=25000)

# 3. Optional taper for FFT prep
tukey = TukeyWindow(alpha=0.5)
inc_seg = tukey.apply(inc_seg)

# 4. Align to incident pulse (3-pulse specimen test)
aligner = PulseAligner(bar_wave_speed=4953.3, specimen_height=6.5e-3,
                       k_linear=0.35)
inc_a, trs_a, ref_a, shift_t, shift_r = aligner.align(
    inc_seg, trs_seg, ref_seg, time_seg,
    search_bounds_t=(1200, 1800), search_bounds_r=(-2800, -2400),
)
time_aligned, front_idx = PulseAligner.compute_aligned_time(inc_a, dt=1e-7)

# 5. Stress-strain with uncertainty propagation (SI in / SI out)
calc = StressStrainCalculator(
    bar_area=283.53e-6, bar_wave_speed=4953.3, bar_elastic_modulus=199.99e9,
    specimen_area=126.68e-6, specimen_height=6.5e-3,
    bar_area_uncertainty=1e-7, bar_elastic_modulus_uncertainty=1e9,
    specimen_density=2700.0, specimen_specific_heat=900.0,
)
results = calc.calculate(inc_a, trs_a, ref_a, time_aligned)
print(f"peak true stress: {np.max(results['true_stress_1w'])/1e6:.1f} MPa "
      f"+/- {results['relative_uncertainty_true_stress']*100:.1f}%")
```

For the production round-trip (display unit → SI → calculator → SI → display unit) consume `mechanical.shpb.io.calculator_builder.build_calculator` instead of constructing the calculator directly.

## Dependencies

**Upstream** (imports from):
- `numpy`, `scipy.signal.fftconvolve`, `scipy.optimize.differential_evolution`, `scipy.integrate.cumulative_trapezoid`
- `dynamat.mechanical.shpb.metrics.thresholds` — `TAYLOR_QUINNEY_BETA` consumed by `StressStrainCalculator` as the Taylor-Quinney coefficient default (single source for the 0.9 value).  `thresholds.py` is pure-constants with zero imports of its own, so the `core → metrics` direction here is not a cycle risk.

**Downstream** (imported by):
- `dynamat.mechanical.shpb.io.calculator_builder` — bridges the wizard's analysis state to a configured `StressStrainCalculator` (handles the SI / display-unit round-trip).
- `dynamat.mechanical.shpb.io.results_graph_builder` — consumes `calculate()` output (via the wizard's results page) to build the `dyn:DataSeries` RDF graph.
- `dynamat.mechanical.shpb.metrics.bridge` — consumes calculator output (including the propagated `relative_uncertainty_*` scalars) to seed `evaluate_all` for DQV trust-card scoring.
- `dynamat.mechanical.shpb.pipeline` — the same stages on a Qt-free state, for `regenerate` and the headless SHPB service (`dynamat.services.shpb_tests`, `dynamat shpb analyze`); `checks.py` replays `PulseDetector` / `segment` / `PulseAligner` for the acceptance checks.
- `dynamat.gui.widgets.analysis.shpb.pages.{pulse_detection,alignment,results,export}_page` — wizard pages drive every class in this package except `TukeyWindow`, which is now used only by the notebooks under `notebooks/shpb/` (the wizard's Tukey page was retired as inert — its taper was written to state and never read).
- `dynamat.ontology.rules.calculation_engine` — wraps `PulseCharacteristics` for the dependency-driven pulse-calc methods exposed to the wizard.
- Notebooks under `notebooks/shpb/` — direct calculator usage for ad-hoc analysis.

## Notes / Gotchas

- **SI-in / SI-out contract on `StressStrainCalculator`.**  Every numeric input must be in SI base units (m, m/s, Pa, kg/m³, J/(kg·K)).  Outputs are likewise SI.  Callers operating in display units (mm, MPa, MicroSEC, …) convert at the boundary via `DomainQueries.convert_property_to_si` — see `mechanical/shpb/io/calculator_builder.py` for the canonical round-trip pattern.
- **`np.abs`-everywhere magnitude semantics.**  Every calculator output array is wrapped in `np.abs` — callers see positive magnitudes regardless of input compressive vs. tensile sign convention.  True quantities use the compressive forms `-ln(1 - ε)` / `σ * (1 - ε)` on the magnitude.  Verified bit-identical (1e-12 tolerance) against the previous inline `(1 + ε)` formulation under realistic SHPB sign convention (incident + transmitted compressive, reflected tensile from interface) in commit `493ac13`'s Option C refactor.  The new helper-based path is also robust to sign-convention errors (e.g. notebook user feeding sign-flipped reflected pulses now gets correct magnitudes instead of silently-wrong tensile-formula outputs).
- **The 3-wave particle velocity and bar displacement are the input face's (H41, 2026-12-28).**  `particle_velocity_3w` is c_b(ε_i − ε_r), the same quantity as `input_face_velocity` (it returns it), and `bar_displacement_3w` integrates c_b(ε_i − ε_r) from the first sample, as `bar_displacement_1w` integrates c_b ε_t.  Both used to take the sum ε_i + ε_r, which is the combination for force (`bar_force_3w`, `stress_3w`).  With the signs the pulses carry (incident and transmitted negative, reflected positive) the sum equals ε_t at equilibrium, so the wrong curves lay on the 1-wave ones (the output face) and read as agreement.  Only the wizard's results page plots them; no metric, calibration or simulation reads them (simulations take `deformation_velocity`).  Processed files written before the fix hold the sum in these two columns until they are rewritten.
- **Single source of truth for stress-strain formulas.**  Per the Option C refactor (commit `493ac13`), `calculate()` orchestrates calls to the per-method analytical helpers (`particle_velocity_1w`, `bar_force_3w`, `power_density`, `work_hardening_rate`, etc.) — the same helpers callers can invoke standalone.  The previous dual-implementation block (inline formulas in `calculate()` plus parallel helper definitions for the now-deleted `calculate_enriched`) is gone.  Any sign / unit fix to a helper propagates everywhere.
- **`SHPB_PROVENANCE_RULES` is the canonical provenance table.**  The 42-entry table lifted to module scope by commit `d8f7a89` and promoted to a `ProvenanceRule` dataclass with `unc_channel` field by commit `f319d54` is now consumed directly by `mechanical/shpb/io/results_graph_builder.build_series_graph` — `walk_to_pulses` resolves transitive raw-pulse ancestors for `dyn:derivedFrom`, and `rule.unc_channel` selects the relative-uncertainty result key.  Replaces the previous partial maps `SHPB_DERIVATION_MAP` + `UNCERTAINTY_KEY_MAP` (deleted from `series_config.py` in `f319d54`).  RDF output bit-identical (verified across all 37+20 entries).
- **Taylor-Quinney coefficient comes from `metrics/thresholds.py`.**  `StressStrainCalculator.taylor_quinney_coefficient` defaults to `TAYLOR_QUINNEY_BETA = 0.9` imported from `mechanical/shpb/metrics/thresholds.py` (consolidated in commit `411d900`).  Same constant backs `Stage 6 sanity.calculate_adiabatic_temperature_rise` — change the threshold once and both layers pick it up.
- **Linear-region detection is shared between the 3-pulse and elastic 2-pulse aligners** via `PulseAligner._find_linear_region(incident, k_linear)` (commit `e19ba54`); `PulseAligner.scoring_region(incident, k_linear)` is its public `(start, end)` face (the wizard's alignment page displays it, the acceptance checks test its length).  Restricting fitness evaluation to the loading ramp between the steepest slope's `k_linear`-fraction crossings focuses optimisation on the ramp where 1-wave/3-wave agreement is physically meaningful.  **Since 2026-10-13 the steepest slope is searched on the leading edge only (10-90 % of peak) and on a smoothed slope (moving average 5 % of that edge).**  The global steepest raw gradient was the segmentation's amplitude-mask step (samples under `hasSegmentThreshold * peak` zeroed, 1 %): on 121 of the 145 aligned tests of the 2026-10-13 corpus the scoring region was 3 samples.  After the fix it is 582-3363 samples (median 1223), covering a median 75 % of the 10-90 % edge.  Future alignments (GUI and headless) score a different region, so their optimum moves; stored shifts are re-applied unchanged.
- **The timing terms decide (2026-10-15).**  FBC, CCC and NRMSE see only T - R and SRCV only R, so in a wide box T and R slide together at near-equal fitness, and they score shape and amplitude where the operator aligns by timing.  On the 95 operator-revised analyses of the rules study the four-term optimum on the wide box (+/- N/2) was within 200 samples (both shifts) of the operator on 2 %.  `'toe'` (T alone: `1 / (1 + (gap / 176)^2)` against `decision_rules.t_estimate`) breaks the ridge and `'timing'` (`1 / (1 + (RMS / 83)^2)`, `decision_rules.EquilibriumTiming`) places R; the scales are the operator's own session scatter (T 176, R 83 samples at 12.5 ns).  `DEFAULT_WEIGHTS` (the ontology's `gui:hasDefaultValue`): toe 0.63, timing 0.27, FBC / CCC / SRCV / NRMSE 0.035 / 0.025 / 0.025 / 0.015 (the old proportions at a tenth), ramp and linearity 0 (linearity would tie the shifts to the t = 0 threshold).  Chosen on the even half of the 95, one seeded wide run each: 71 % within 200 (toe:timing 30:70 60 %, 50:50 69 %, 85:15 73 %; tie-break total 0-0.35 all 69-71 %); held-out odd half 81 %, all 95 76 % (v2 rules without a search: 77 %).  `LEGACY_WEIGHTS` is the old fitness, what a record without `dyn:hasToeWeight` replays with (`pipeline.alignment_weights`).  The fitness shifts only the scored samples (`PulseAligner._shifted_at`): 0.15 ms per evaluation for the four terms (1.1 ms before), 0.4 ms with the timing terms; one wide run 0.63 s median, 1.09 s max (popsize 15, 10 records, serial).
- **The operator's criterion as shape, two optional fitness terms (S2, 2026-10-13).**  `weights` may carry `'ramp'` (correlation of the smoothed slopes of the incident and of T-R over the incident's leading edge: the rising portions match on the equilibrium figure) and `'linearity'` (R^2 of 1-wave stress against 1-wave strain from t = 0, set by `front_threshold`, to half the peak stress: a straight initial stress-strain portion).  Both default to 0 (`dyn:hasRampMatchWeight` / `dyn:hasInitialLinearityWeight`).  `PulseAligner.score_terms` returns all eight terms at a shift pair.  `PulseAligner.propose_front_threshold(rise_time_s)` proposes a t = 0 threshold from the incident's rise time (0.08 x rise / 16.2 us, floor 0.08, cap 0.2), reported, never applied on its own.  On the 2026-10-13 corpus (seeded search around the geometry) neither objective reproduces the operators' transmitted shifts (median 910 vs 1054 samples away on the 58 geometry-consistent tests); the timing terms above replaced them as the deciders.
- **Geometric search region.**  `geometric_shifts(raw_start, ...)` is the shift pair the bar geometry predicts from each `Segment.raw_start`, the gauge distances and the bar wave speeds (without a `reflected` start, an elastic bar-on-bar test, the reflected shift is `0.0`); `geometric_search_bounds` centres a search on it, plus or minus `GEOMETRIC_HALF_WIDTH_T_S` / `_R_S` (27.5 / 35 us: the 95th percentile of |stored - geometric| over the corpus tests whose geometry is consistent).  Used by the headless service when the caller gives no bounds, and by the acceptance checks.
- **The alignment search is seeded.**  `align(..., seed=)` / `align_elastic(..., seed=)` pass the seed to `differential_evolution(rng=...)`; the callers pass a first seed (`DEFAULT_SEARCH_SEED`, 1, unless the stored search's or the caller's) and the record stores each pass's `dyn:hasFirstSeed` and the chosen run's `dyn:hasSeed`, so a stored seed repeats a search exactly (records aligned 2026-10-13 .. 10-15 stored the deprecated `dyn:hasAlignmentSeed`).  `PulseAligner.fitness(shift_t, shift_r, ...)` gives the value the search maximised at a pair (the chosen run's `dyn:hasFitnessValue`).  `seed=None` keeps the old unrepeatable behaviour.
- **The two-pass seeded ensemble (R7, 2026-10-15).**  `PulseAligner.align_ensemble(incident, transmitted, reflected | None, time, bounds_t, bounds_r, seed=, n_pass1=5, n_pass2=5, widen=)` returns an `EnsembleAlignment`.  Pass 1 runs `ENSEMBLE_PASS1_RUNS` seeded searches (seeds `seed` ...) on the given box; when their median sits within `_BOUND_EDGE` (10) samples of a searched bound and `widen` is set, the box is widened once (x2 about its centre, never past +/- N/2) and pass 1 re-runs; a median still on a bound, or the first hit without `widen`, returns the pass-1 member nearest the median with a `"bounds"` ask (`decision_rules.ANSWERS`).  Pass 2 runs `ENSEMBLE_PASS2_RUNS` searches (the next seeds) on a box centred on pass 1's median, half-width `clip(3 x pass-1 std, 100, 1000)` per axis, inside pass 1's box.  The choice is the pass-2 member nearest the pass-2 median (the PIML ensemble's median-seed rule), a real seeded search: `EnsembleAlignment.bounds_t / bounds_r / seed` replay it with one `align` exactly.  `passes` carry each pass's members, median and spread (`SearchPass.spread`: the shift uncertainty the seeds show; `SearchPass.agreement(pair)`: the members within `MEMBER_AGREEMENT_SAMPLES` (20) of the chosen pair on every searched axis, which the run dashboard reports for pass 2); pinned bounds run one search; `n_pass1=1, n_pass2=0` is one search, nothing judged (a replay).  Measured on the 95 (default weights, wide box +/- N/2): 76 % within 200 samples (both shifts, as one run), replay equality 100 %, pass-1 std at most 0.5 (T) / 4.7 (R) samples, pass 2 moving the median by at most 7; pass-2 floors 50 / 100 / 200 gave the same shifts.  From the geometric box: widened on 82 %, asks on 27 of 95 (the catalog geometry, StrainGauge_SHPB_002 above all).  Serial cost per test 4.5 s median, 7.1 s max (wide box), 2.8 / 5.8 s (+/- 250 box).
- **The window locates the pulse; segmentation recovers it.**  `find_window` places its candidates on threshold crossings of the correlation spaced `min_separation` apart, each `pulse_points` long, not on correlation maxima, and keeps the one with the highest median (or peak) amplitude.  The chosen window therefore overlaps its pulse without having to hold all of it: a window is about 2L/c long and a real pulse is longer (over 267 stored tests, 2026-12-22, the median incident window is 0.89 of the pulse's length at 10 % of its peak, and no incident window holds the whole pulse).  `segment` widens the window to `n_points` and centres it on the energy centroid, which brings the rest of the pulse in.  Read a pulse's extent from its segment, never from its window.  Kept on purpose (H43): candidates on the correlation maxima, or `choose_windows` as the detector, still leave the incident windows short of the pulse and would change the segmented pulse on 54 and 27 of those tests.
- **Centring shifts with zero fill (no wrap).**  `segment` moves the widened window to centre the energy centroid, drops what moves past one end and zero-fills the other (`Segment.raw_start` maps the rest back to the trace).  It used `np.roll`, which carried the dropped samples round to the other end: on the 2026-10-13 corpus 191 of 435 pulses change somewhere, 17 by more than 0.1 % of their energy and 5 by more than 1 % (16.3 % on AL6061T6-0016's reflected pulse).  The fill is zeros rather than the trace beyond the window, which would bring the next wave on the bar into the segment.  A dry `--regenerate` of a test analysed with the roll reports drift on the columns that integrate over the changed samples (see `mechanical/shpb/regenerate.py`).
- **DE config constants centralised** at module scope in `pulse_alignment.py`: `_DE_STRATEGY = "best2bin"`, `DE_POPSIZE = 15` (public: the run dashboard prints it), `_DE_MAXITER = 250`, `_DE_TOL = 5e-5`, integrality on every axis, no polish (L-BFGS-B never moved on an objective constant between integers).  Both `align()` and `align_elastic()` forward to these — future tuning changes one place.  Popsize 15 (was 50) gives the same shifts on the 95 at a third of the evaluations, seeds agreeing within 13 samples; 10 lost the basin once.
- **PulseDetector defaults expressed via fractions** of the configured `pulse_points`: `_DEFAULT_MIN_SEPARATION_FRAC = 0.8` (peak-coalescence distance), `_NOISE_ESTIMATION_FRAC = 0.1` (noise-floor estimation window in `_matched_filter`).  Half-sine template shape at `_TEMPLATE_PRE_FRAC = 0.2` / `_TEMPLATE_POST_FRAC = 0.8` — the template's energy peak sits at sample `n_points/2 + n_points*0.1`, matching the typical leading-edge offset of an SHPB pulse (commit `d811443`).
- **TukeyWindow `α=0` and `α=1` are short-circuited** in `generate()` for efficiency — `α=0` returns `np.ones(length)` (rectangular), `α=1` returns `np.hanning(length)` (Hann window) without the cosine arithmetic.
- **`calculate_rise_time` auto-detects pulse polarity** from the larger of `|min(pulse)|` vs `max(pulse)` — works symmetrically on incident / transmitted / reflected pulses without consulting `self.polarity`.  A degenerate pulse where the high threshold is crossed before the low threshold (extremely steep front near sampling resolution) yields a non-positive value; callers that need to flag this should compare against `sampling_interval`.
- **`PulseCharacteristics` outputs are pure SI** (seconds, metres, m/s, Pa, dimensionless).  Display-unit conversion happens at the wizard layer.  `pulse_points` is computed as `int(pulse_duration / sampling_interval)` — pass `sampling_interval` in seconds, not microseconds.

## See Also

- `src/dynamat/mechanical/shpb/io/` — RDF / unit-conversion / series-graph layer that wraps this package.
- `src/dynamat/mechanical/shpb/metrics/` — DQV trust-card scoring built on top of calculator output.
- `src/dynamat/mechanical/shpb/__init__.py` — package facade re-exporting the 6 user-facing classes (`PulseDetector` / `PulseAligner` / `PulseCharacteristics{,Result}` / `StressStrainCalculator` / `TukeyWindow`); the three provenance symbols (`ProvenanceRule` / `SHPB_PROVENANCE_RULES` / `walk_to_pulses`) live on the deeper `mechanical.shpb.core` import path and are consumed only by `mechanical.shpb.io.results_graph_builder`.
- `src/dynamat/mechanical/shpb/io/calculator_builder.py` — canonical `StressStrainCalculator` constructor with SI round-trip.
- `src/dynamat/mechanical/shpb/pipeline.py` — the stages without the GUI (detect, segment, align, calculate, trust card).
- `src/dynamat/gui/widgets/analysis/shpb/pages/results_page.py` — production driver of the SHPB pipeline (calls `build_calculator` then `calculator.calculate(...)`).
- `notebooks/shpb/SHPB_Analysis.ipynb` — interactive walk-through of the pipeline.
- `memory/project_shpb_doc_pass_plan.md` — plan + commit log for the SHPB doc pass this README closes the core leg of.
