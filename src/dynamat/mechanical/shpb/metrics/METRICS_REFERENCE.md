# SHPB Contextual-Validity Metrics — Gating Reference

What each `dqv:Metric` measures, the variable it is computed from, its units and
range, and the threshold bands the module itself uses — written for someone
choosing a **DQV gate**: the `(operator, threshold)` pair handed to
`CalibrationExperimentLoader.load(quality_measurement_criteria=...)` or the
required/excluded flag handed to `quality_assessment_criteria=`.

The ontology (`ontology/class_individuals/metrics_individuals.ttl`) is the
authority for URIs, labels and dimensions. The **code** is the authority for
values and bands, and where the two disagree this file follows the code and
records the discrepancy in [Known drift](#known-drift).

| | |
|---|---|
| Metrics | 41 `dqv:Metric` individuals, stages 0-7 |
| Labels | 31 `skos:Concept` annotations (11 fitness, 20 diagnostic), stage 8 |
| Computed by | `mechanical/shpb/metrics/stage_*.py` |
| Bands from | `mechanical/shpb/metrics/thresholds.py` |
| Serialised by | `metrics/bridge.py` → `dqv:hasQualityMeasurement` / `dqv:hasQualityAnnotation` |
| Consumed by | `ontology/query/calibration_experiment_loader.py::_apply_quality_gate` |

---

## How gating works

Criteria are dicts keyed by metric or concept URI. Both prefixed (`dyn:Metric_X`)
and full (`https://dynamat.utep.edu/ontology#Metric_X`) forms work — the loader
normalises to the prefixed form before comparing.

```python
quality_measurement_criteria = {
    "dyn:Metric_FBC_Plateau": (">=", 0.85),   # operators: >= <= > < ==
    "dyn:Metric_SRCV":        ("<=", 0.20),
}
quality_assessment_criteria = {
    "dyn:ValidForPlasticFlow": True,          # must be present
    "dyn:BarrelingDetected":   False,         # must be absent
}
```

A test passes only if **every** criterion holds. Five behaviours are worth
knowing before you pick a threshold.

**1. Any gate at all makes a trust card mandatory.** With no criteria the gate
short-circuits and every test passes. Set one criterion and a test with no
`dyn:ScienceTrustCard` is excluded as `"no ScienceTrustCard found"` — an
exclusion that has nothing to do with the metric you gated on.

**2. A skipped metric is absent from the card, and absence fails.** When an
evaluator cannot run (missing bar density, empty science window, no ADC
metadata) it returns `skipped=True` and `bridge.py` emits **no triple** for it.
Gating a metric that skipped on a test excludes that test as
`"<uri> not found on trust card"` — again regardless of the threshold. Check the
[coverage table](#card-coverage) before gating anything not present everywhere.

**3. The gate runs before the CSV is read.** In `load()`, `_apply_quality_gate`
precedes `_resolve_csv_path` and `_parse_csv`, so a test failing both a gate and
a data check reports only the gate. Turning gates on will make
data-availability exclusions appear to vanish; they have only been masked.

**4. Boundary convention.** `thresholds.py` puts the Pass/Acceptable boundary on
`>=` / `<=` (a boundary value lands in the better band) and the
Acceptable/Failed boundary on strict `<` / `>`. Reusing a band edge as a gate
threshold with `>=` reproduces the module's own reading.

**5. Bands are not gates.** Nothing in the pipeline excludes a test for landing
in `Failed`; the tier is display metadata on the trust card. Gating is the only
mechanism that removes a test from a calibration.

### Card coverage

Measured over the 141 SHPB trust cards in the data tree on 2026-07-31. A
snapshot of one corpus, not a property of the metric — re-measure for your own.

Coverage splits by **material**, not by metric. Five metrics —
`ATR`, `IMR`, `ISC`, `KEI`, `REI` — are absent from every `SS316A356` card and
present on 100% of every other material's cards:

| Material | Cards | Those five |
|---|---|---|
| `A356` | 26 | 26 |
| `AL6061T6` | 24 | 24 |
| `SS316` | 25 | 25 |
| `ST1018` | 1 | 1 |
| `SS316A356` | 65 | **0** |

They share one cause. Each needs a specimen material property (density,
specific heat, wave speed) or `bar_density`; on the `SS316A356` composite those
do not resolve, so the evaluators skip and `bridge.py` emits no triple. Every
other metric is present on all 141.

So gating one of those five is free on `SS316` and empties two-thirds of the
tree on `SS316A356`. Which way it goes is a property of the material you are
calibrating, and the reason to check coverage on **your** material before
gating rather than trusting a tree-wide figure.

`TC` is a separate case: it appears on no specimen card at all, because it is
only computed for elastic bar-to-bar tests.

Not every discovered test has a card. On `SS316`, 25 of the 44 specimen folders
carry one — so **any** criterion whatsoever excludes the other 19 as
`"no ScienceTrustCard found"` before a threshold is even compared.

### What a gate actually costs

Measured 2026-07-31 by running `CalibrationExperimentLoader.load` on `dyn:SS316`
one gate at a time (39 tests discovered, 25 included ungated):

| Gate | Included | Exclusions added |
|---|---|---|
| *(none)* | 25 | — |
| `Metric_FBC_Plateau >= 0.85` | 25 | 14 cardless; 0 on value |
| `Metric_ATR >= 20` | 23 | 14 cardless; 2 on value (15.50, 15.62 K) |
| `ValidForPlasticFlow` required | 15 | 14 cardless; 10 lacking the label |
| `BarrelingDetected` absent | 23 | 14 cardless; 2 carrying the label |

Two things this makes concrete. The 14 cardless exclusions are the **same 14
tests** that ungated report `"ATR column not found in CSV"` — behaviour 3 above,
observed: the gate masks the data-availability reason rather than adding to it.
And `FBC_Plateau >= 0.85` costs nothing on this material beyond that floor,
which is what a well-chosen gate looks like: it confirms the corpus rather than
thinning it.

---

## Stage 0 — Critical pre-check

Runs first; `SCD > 0` or `PSC < 1.0` sets `critical_failure` and skips every
signal-derived stage (0, 3, 4, 5, 6). Stages 2, 7 and 8 still run.

### `dyn:Metric_SCD` — Signal Clipping Detector

**Variable** `clipped_channels`, integer count (0-3), dimensionless.
**Dimension** Signal Quality.

Number of channels showing ADC saturation. With ADC metadata, a channel counts
as clipped when 4+ consecutive samples sit within one quantisation step of
either rail; without it, when 4+ consecutive samples sit within 0.1% of the
channel's range from its peak.

| Band | Range |
|---|---|
| Pass (`NoClipping`) | `== 0` |
| Critical (`CriticalFail`) | `> 0` |

**Gating** `("==", 0)` is the natural form. Redundant on any corpus where
clipping never occurs — check coverage before spending a criterion on it.

### `dyn:Metric_PSC` — Pulse Separation Check

**Variable** `psc`, dimensionless ratio. **Dimension** Setup Validation.

Whether the incident pulse ends at the gauge before the reflected pulse
arrives. Both round-trip times share `c_bar`, so it reduces to a length ratio:
`PSC = d_gauge / L_striker`.

| Band | Range |
|---|---|
| Pass (`PulsesSeparated`) | `>= 1.0` |
| Critical (`CriticalFail`) | `< 1.0` |

**Gating** `(">=", 1.0)`. A fixed property of the bar setup, so on a
single-apparatus campaign it is constant across every test and gates nothing.

---

## Stage 1 — Signal quality

Baseline and range-utilisation checks on the raw voltage traces. Aggregated
across channels worst-case (largest value wins) for the BQI pair.

### `dyn:Metric_BQI_offset` — Baseline Quality Index, offset

**Variable** `max_offset`, dimensionless fraction. **Dimension** Signal Quality.

Pre-trigger DC offset: `|mean(V_pre)| / V_norm`, over samples
`[0 : max(pulse_start, 100)]`. Normalised by ADC full scale, or by peak
amplitude when ADC metadata is absent.

| Band | Range |
|---|---|
| Pass (`Good`) | `< 0.001` |
| Acceptable | `< 0.005` |
| Failed (`BaselineProblem`) | `>= 0.005` |

**Gating** `("<=", 0.005)` rejects tests with a DC-offset baseline problem,
which propagates into every integrated quantity.

### `dyn:Metric_BQI_drift` — Baseline Quality Index, drift

**Variable** `max_drift`, dimensionless fraction. **Dimension** Signal Quality.

Pre-trigger linear drift extrapolated over the pulse:
`|slope · N_pulse| / V_norm`, where `N_pulse = max(10000, pulse_start)`. Same
bands as `BQI_offset`.

**Gating** `("<=", 0.005)`. Drift matters more than offset for strain
integration, since it accumulates.

### `dyn:Metric_FSR_inc` / `_ref` / `_trs` — Full-Scale Range utilisation

**Variable** `fsr`, dimensionless fraction. **Dimension** Signal Quality.
One metric per channel: incident, reflected, transmitted.

How much of the ADC range the channel used: `max(|V|) / V_full_scale`.

| Band | Range |
|---|---|
| Failed (`NearClipping`) | `> 0.95` |
| Pass (`GoodUtilization`) | `0.50 - 0.95` |
| Acceptable (`LowUtilization`) | `0.20 - 0.50` |
| Failed (`VeryLowUtilization`) | `<= 0.20` |

**Gating** Two-sided and so awkward as a single criterion — a lone `(">=", 0.2)`
admits near-clipping. Prefer gating `SNR_trs`, which is what low utilisation
actually costs you. All three skip entirely without ADC metadata.

---

## Stage 2 — Pre-conditions

Geometry and impedance checks from setup metadata. Runs even after a critical
failure, since it does not depend on signal quality.

### `dyn:Metric_GDI` — Geometry Deviation Index

**Variable** actual specimen `L/D`, dimensionless. **Dimension** Setup Validation.

Reported value is the specimen aspect ratio. Assessed against the
Davies-Hunter (1963) minimum `L/D >= sqrt(3·nu/4)` for the specimen's Poisson
ratio — a Pass/Failed decision with no Acceptable band.

| Band | Range |
|---|---|
| Pass | `L/D >= sqrt(3·nu/4)` |
| Failed | below that |

Separate annotation cutoffs: `> 2.0` raises `InertiaRisk`, `< 0.5` raises
`FrictionRisk`.

**Gating** `(">=", 0.5)` and `("<=", 2.0)` cannot both be expressed (one key per
metric), so gate the side that matters and let the annotation gate handle the
other: `{"dyn:InertiaRisk": False, "dyn:FrictionRisk": False}` covers both.

### `dyn:Metric_IMR` — Impedance Mismatch Ratio

**Variable** `beta`, dimensionless. **Dimension** Setup Validation.
**Coverage** absent on `SS316A356`, complete elsewhere (see [Card coverage](#card-coverage)).

Acoustic impedance of specimen against bar:
`beta = (rho_s·c_s·A_s) / (rho_b·c_b·A_b)`. Falls back to `c_s = sqrt(E_s/rho_s)`
when the specimen wave speed is unknown; skips when neither path gives a
positive `c_s` or any bar property is non-positive.

| Band | Range |
|---|---|
| Failed (`HighlyMismatched`) | `< 0.1` |
| Acceptable (`ModeratelyMismatched`) | `< 0.5` |
| Pass (`WellMatched`) | `< 2.0` |
| Failed (`SpecimenDominant`) | `>= 2.0` |

**Gating** Context rather than quality — it explains a low `SNR_trs` instead of
condemning it. Gate `SNR_trs` directly. Note the partial coverage.

### `dyn:Metric_DSI` / `dyn:Metric_DSI_trs` — Dispersion Severity Index

**Variable** `dsi`, dimensionless. **Dimension** Setup Validation.

Pochhammer-Chree dispersion proxy from measured rise time:
`DSI = d_bar / lambda_dominant`, `lambda_dominant = c_bar · t_rise`, with
`t_rise` the 10%-85% rise time (the `PulseDetector` convention). `DSI` is
computed on the incident pulse, `DSI_trs` on the transmitted.

| Band | Range |
|---|---|
| Pass (`DispersionNegligible`) | `< 0.10` |
| Acceptable (`DispersionCorrectionRecommended`) | `< 0.15` |
| Failed (`DispersionCorrectionRequired`) | `>= 0.15` |

**Gating** `("<=", 0.15)` excludes tests needing Pochhammer-Chree correction the
pipeline does not apply. Reasonable when oscillations near yield matter to the
fit.

### `dyn:Metric_SRI` — Secondary Reflection Index

**Variable** `sri`, dimensionless. **Dimension** Setup Validation.

Whether a free-end reflection overlaps the primary pulse. Same length-ratio
simplification as `PSC`: `SRI = d_free_end / L_striker`.

| Band | Range |
|---|---|
| Pass (`NoSecondaryReflectionRisk`) | `> 1.5` |
| Acceptable (`LatePulseContaminationRisk`) | `> 1.0` |
| Failed (`SecondaryReflectionOverlap`) | `<= 1.0` |

**Gating** `(">", 1.0)` excludes tests whose tail is contaminated. Like `PSC`,
constant across a single-apparatus campaign.

### `dyn:Metric_TC` — Transmission Coefficient

**Variable** `tc`, dimensionless. **Dimension** Signal Quality.
**Coverage** elastic bar-to-bar tests only — never present on specimen tests.

`TC = mean(|eps_transmitted|) / mean(|eps_incident|)` over the plateau: the
central half of the incident's span above 50 % of its peak, the same samples
on both aligned pulses. Near 1.0 for identical bars in perfect contact. A
plateau ratio since 2026-11-23: the peak ratio read the ringing of an unshaped
incident pulse as transmission loss (0.85-0.94 on DCS shots whose plateaus
transmit 0.96-0.97).

| Band | Range |
|---|---|
| Pass (`ExcellentTransmission`) | `0.95 - 1.05` |
| Acceptable (`MinorTransmissionLoss`) | `0.90 - 1.10` |
| Failed (`SignificantTransmissionLoss`) | outside |

**Gating** Never gate a specimen calibration on this — it is absent from every
specimen trust card, so any criterion excludes every test.

---

## Stage 3 — Equilibrium and timing

Skipped on critical failure.

### `dyn:Metric_T_eq` — Time to Equilibrium

**Variable** `t_eq_s`, **seconds** (`unit:SEC`; typical values around `5e-05`).
**Dimension** Structural Equilibrium.

Time from pulse start until the instantaneous force balance
`FBC(t) = 1 - |sigma_1w - sigma_3w| / max(|sigma_1w|, |sigma_3w|)` has held above
its threshold for a run of consecutive samples. Samples where
`max_stress <= 0.01·peak` are excluded from the run count so ramp noise does not
trigger it. No Pass/Fail banding.

**Gating** The unit is **seconds**, not milliseconds — the ontology comment
claiming "Time (ms)" is wrong (see [Known drift](#known-drift)). A gate written
as `("<=", 0.05)` in the belief it means 50 us is 50 ms and always true. Use
`("<=", 5e-05)` for 50 us. Prefer `REI`, which normalises the same information
by what the specimen needs.

### `dyn:Metric_IOD` — Inelastic Onset Detection

**Variable** onset **strain**, dimensionless. **Dimension** Structural Equilibrium.

Tracks the cumulative energy partition ratio
`r_abs(t) = (E_inc - E_ref - E_trs) / E_inc` (wave energies via
`eps^2 · A_b · c_b · E_b · dt`) and locates where `d(r_abs)/d(eps)` first
deviates by more than 2 sigma from its running mean. Informational — no
Pass/Fail tier. Onset time and index ride in `context` for `EYR`.

**Gating** No band to reuse; any threshold is yours to justify. Its presence
alone (yield detected) already surfaces as the `InelasticOnsetDetected` label,
which is the cheaper gate.

### `dyn:Metric_EYR` — Equilibrium-Yield Ratio

**Variable** `eyr = T_yield / T_eq`, dimensionless. **Dimension** Global Sanity.

Uses `IOD`'s onset time as `T_yield`. Above 1.0 means yield happened *after*
equilibrium was reached, so the elastic portion of the curve is trustworthy.

| Band | Range |
|---|---|
| Pass (`AdequateReverberations`)* | `> 1.0` |
| Acceptable (`Borderline`) | `>= 0.8` |
| Failed (`InsufficientReverberations`)* | `< 0.8` |

*`EYR` shares `assess_rei` with `REI`, so it inherits that function's
reverberation-flavoured label strings. The numbers are right; the words belong
to the other metric.

**Gating** `(">=", 0.8)` for yield-stress work, `(">", 1.0)` for modulus
extraction. Irrelevant to a pure plastic-flow fit, which discards the elastic
toe anyway.

### `dyn:Metric_REI` — Reverberation Equilibrium Index

**Variable** `rei = n_actual / n_required`, dimensionless. **Dimension**
Structural Equilibrium. **Coverage** absent on `SS316A356`, complete elsewhere (see [Card coverage](#card-coverage)).

Round trips the wave made in the specimen before equilibrium:
`n_actual = c_s · T_eq / (2 · L_s)`, against a conservative required minimum of
3.

| Band | Range |
|---|---|
| Pass (`AdequateReverberations`) | `> 1.0` |
| Acceptable (`Borderline`) | `>= 0.8` |
| Failed (`InsufficientReverberations`) | `< 0.8` |

**Gating** `(">=", 0.8)` is the physically meaningful equilibrium gate — it asks
whether the specimen equilibrated, where `T_eq` only asks how long it took. Mind
the partial coverage.

### `dyn:Metric_VCI_vel` — Velocity Consistency Index

**Variable** `vci_vel`, dimensionless. **Dimension** Derived Series Quality.

Cross-checks the incident pulse against the gate-measured striker velocity:
`VCI_vel = (c_b · 0.9 · max(eps_i)) / (v_striker / 2)`. The 0.9 compensates for
leading-edge overshoot; the `v/2` denominator is 1-D wave theory for symmetric
impact.

| Band | Range |
|---|---|
| Pass (`Good`) | `0.90 - 1.10` |
| Acceptable | `0.85 - 1.20` |
| Failed (`VelocityMismatch`) | outside |

**Gating** Two-sided, so use the `dyn:VelocityMismatch` label with `False`
instead of a numeric criterion. Catches gauge-calibration and alignment errors.

---

## Stage 4 — Science-window metrics

Every metric here evaluates **inside the science window** — 15% to 85% of pulse
duration, from `science_window.compute_science_window` — which excludes the
loading ramp and the unloading tail so the numbers describe steady plastic flow.
Skipped on critical failure or when the window could not be built. Each carries
its window as a `window` annotation on the measurement BNode.

Note this window is not the calibration loader's learning window; the two are
computed independently and serve different purposes.

When the test records a response end (`dyn:hasResponseEndIndex`, 2026-12-10),
the window keeps its fractions of the whole pulse and ends at the response end
if that comes first; every metric on this card reads the aligned arrays cut
there, except `TailTruncation`, which reads the whole transmitted trace.

### `dyn:Metric_FBC_Plateau` — Plateau Force Balance Coefficient

**Variable** `fbc`, dimensionless, clamped to [0, 1]. **Dimension** Structural
Equilibrium.

Mean fractional disagreement between the specimen faces, subtracted from 1:

```
R(t) = |sigma_front(t) - sigma_back(t)| / max(sigma_front(t), sigma_back(t))
FBC  = 1 - mean(R(t))
```

with `sigma_back = stress_1w` (transmitted) and `sigma_front = stress_3w`
(incident + reflected). 1.0 is perfect equilibrium.
Ravichandran & Subhash (1994); Chen & Song (2011).

| Band | Range |
|---|---|
| Pass (`HighTrust`) | `>= 0.90` |
| Acceptable | `>= 0.85` |
| Failed (`Poor`) | `< 0.85` |

**Gating** The standard equilibrium gate and the one to reach for first.
`(">=", 0.85)` keeps the module's Acceptable band, `(">=", 0.90)` keeps only
Pass. Present on every card. Skips on an empty window or all-zero stress.

### `dyn:Metric_SRCV` — Strain Rate Coefficient of Variation

**Variable** `srcv = std(eps_dot) / mean(|eps_dot|)`, dimensionless.
**Dimension** Process Stability.

How constant the strain rate held across the window. Skips when the window has
fewer than 10 samples or a non-positive mean rate.

| Band | Range |
|---|---|
| Pass (`Excellent`) | `<= 0.20` |
| Acceptable | `<= 0.35` |
| Failed (`Poor`) | `> 0.35` |

**Gating** The gate that matters most for rate-sensitivity calibration: fitting
`C` assumes each test has *a* strain rate, and a high `SRCV` means it does not.
`("<=", 0.20)` is strict, `("<=", 0.35)` permissive.

### `dyn:Metric_RPFI_trend` / `dyn:Metric_RPFI_noise` — Reflected Pulse Flatness

**Variable** dimensionless fractions. **Dimension** Process Stability.

Linear regression of the reflected pulse over the window, split into slope and
residual, both normalised by window-mean amplitude:

```
RPFI_trend = |slope| · N / mean(|eps_r|)
RPFI_noise = std(eps_r - fit) / mean(|eps_r|)
```

The `N` factor converts a per-sample slope into fractional change over the whole
window, making the metric sample-rate independent.

| Band | Range (both) |
|---|---|
| Pass (`Good`) | `< 0.20` |
| Acceptable | `< 0.35` |
| Failed (`SignificantTrend` / `SignificantNoise`) | `>= 0.35` |

**Gating** A flat reflected pulse is what constant strain rate looks like in the
raw signal, so these corroborate `SRCV` from the signal side rather than the
derived side. `("<=", 0.20)` on `RPFI_trend` catches a drifting rate that a
window-averaged `SRCV` can hide.

### `dyn:Metric_CCC` — Lin's Concordance Correlation Coefficient

**Variable** `ccc`, dimensionless, upper bound 1. **Dimension** Process Stability.

Agreement between 1-wave and 3-wave stress in the window, capturing correlation
and bias together:

```
CCC = 2·r·s1·s3 / (s1^2 + s3^2 + (mu1 - mu3)^2)
```

| Band | Range |
|---|---|
| Pass (`HighTrust`) | `>= 0.95` |
| Acceptable | `>= 0.90` |
| Failed (`Poor`) | `< 0.90` |

**Gating** `(">=", 0.90)`. The two stress derivations use different pulse
combinations, so agreement is a genuine independent check — pair it with
`FBC_Plateau` for an equilibrium gate that is hard to fool.

### `dyn:Metric_NRMSE` — Normalized Root Mean Square Error

**Variable** `nrmse`, dimensionless fraction. **Dimension** Process Stability.

Magnitude of the same 1w/3w disagreement `CCC` measures in shape:
`sqrt(mean((s1 - s3)^2)) / mean(s3)`.

| Band | Range |
|---|---|
| Pass (`Good`) | `< 0.15` |
| Acceptable | `< 0.25` |
| Failed (`SignificantDisagreement`) | `>= 0.25` |

**Gating** `("<=", 0.15)`. Redundant alongside `CCC` in most cases; pick one
unless a scale error matters independently of a shape error.

### `dyn:Metric_ISC` — Inertia Stress Contribution

**Variable** `isc`, dimensionless fraction. **Dimension** Conservation.
**Coverage** absent on `SS316A356`, complete elsewhere (see [Card coverage](#card-coverage)).

Davies-Hunter inertia correction as a fraction of measured stress:

```
sigma_inertia(t) = rho_s·a^2·eps_ddot/8 + rho_s·L^2·eps_ddot/6
```

with `a = D/2` and `eps_ddot = d(eps_dot)/dt`. Reports the maximum ratio
`sigma_inertia / sigma_measured` over samples where measured stress is at least
10% of peak.

| Band | Range |
|---|---|
| Pass (`NegligibleInertia`) | `<= 0.03` |
| Acceptable (`ModerateInertia`) | `<= 0.05` |
| Failed (`SignificantInertia`) | `> 0.05` |

**Gating** `("<=", 0.05)` excludes tests where measured stress is materially
inertia rather than material response — directly relevant to a flow-stress fit.
Weigh against the partial coverage; `{"dyn:InertiaContaminated": False}` is the
cheaper equivalent since an absent metric emits no label.

### Derived-series concordance: `ECC`, `PDC`, `WHR_CCC`, `VDC`

Four cross-checks of the calculator's derived series, all inside the science
window. Bands are progressively relaxed by how much each transform amplifies
noise. **Dimension** Derived Series Quality.

| Metric | Variable | Compares | Pass | Acceptable |
|---|---|---|---|---|
| `dyn:Metric_ECC` | Lin's CCC | `SED_1w` vs `SED_3w` | `>= 0.95` | `>= 0.90` |
| `dyn:Metric_PDC` | Lin's CCC | `P_1w` vs `P_3w` | `>= 0.90` | `>= 0.80` |
| `dyn:Metric_WHR_CCC` | Lin's CCC | `theta_1w` vs `theta_3w` | `>= 0.85` | `>= 0.70` |
| `dyn:Metric_VDC` | NRMSE | `v_def` vs `eps_dot_1w · L0` | `< 0.15` | `< 0.25` |

- **`ECC`** validates `strain_energy_density`, `total_absorbed_energy`,
  `specific_energy_absorption`. Integration smooths noise, so bounds match
  stress `CCC`. Song & Chen (2005).
- **`PDC`** validates `power_density`. `P = sigma · eps_dot` amplifies stress and
  rate disagreement multiplicatively. Wright (2002); Zerilli & Armstrong (1987).
- **`WHR_CCC`** validates `work_hardening_rate`. `theta = d(sigma)/d(eps)` is a
  derivative and exposes 1w/3w differences invisible in stress — the most
  relaxed bounds of the family. Kocks & Mecking (2003); Follansbee & Kocks (1988).
- **`VDC`** cross-checks `deformation_velocity` (all three pulses) against
  `strain_rate_1w · L0` (reflected only). Independent pulse combinations, so
  agreement is a real cross-check. Gray (2000); Chen & Song (2011).

**Gating** `WHR_CCC` is the one to care about for constitutive work: hardening
parameters are identified from curvature, and `theta` is where curvature lives.
Across the tree `HardeningRateDisagreement` (`WHR_CCC < 0.70`) fires on 140
of 141 tests, so gating it strictly empties the dataset — inspect the
distribution before choosing a threshold rather than adopting the band.

---

## Stage 5 — Conservation

Skipped on critical failure. `MCI` and `KEI` additionally skip when bar density
is unavailable.

### `dyn:Metric_E_bal` — Energy Conservation Index

**Variable** `e_bal`, dimensionless ratio. **Dimension** Conservation.

`(E_ref + E_trs + W_spec) / E_inc`. Should sit at 1.0.

| Band | Range |
|---|---|
| Pass (`EnergyConserved`) | `0.90 - 1.10` |
| Acceptable | `0.85 - 1.15` |
| Failed (`EnergyImbalance`) | outside |

**Gating** Two-sided; a single criterion catches only one side. Use
`{"dyn:ConsistentConservation": True}`, which requires `E_bal` in [0.9, 1.1]
*and* `MCI` in [0.95, 1.05] in one gate.

### `dyn:Metric_MCI` — Momentum Conservation Index

**Variable** `mci`, dimensionless ratio. **Dimension** Conservation.

Impulse balance `J_out / (J_in - p_s)` with
`J_in = E_b·A_b·integral(eps_inc + eps_ref) dt` and
`J_out = E_b·A_b·integral(eps_trs) dt`. More sensitive to DC offset than
`E_bal`, which makes it a useful companion to `BQI_offset`.

| Band | Range |
|---|---|
| Pass (`MomentumConserved`) | `0.95 - 1.05` |
| Acceptable | `0.85 - 1.15` |
| Failed (`MomentumImbalance`) | outside |

**Gating** Two-sided — see `E_bal`.

### `dyn:Metric_EAE` — Energy Absorption Efficiency

**Variable** `eae`, dimensionless fraction. **Dimension** Conservation.

`W_specimen / E_incident`. Informational, with no pass/fail branch at all: the
ratio depends on striker velocity and material regime, so there is no
corpus-independent "good" value.

**Gating** No band exists to borrow. Any threshold is a claim about your
material and test conditions, and should be justified from the corpus
distribution.

### `dyn:Metric_KEI` — Kinetic Energy Index

**Variable** `kei`, dimensionless fraction. **Dimension** Conservation.
**Coverage** absent on `SS316A356`, complete elsewhere (see [Card coverage](#card-coverage)).

Residual kinetic energy as a fraction of absorbed work, with
`KE = 0.5·m_s·v2(t_end)^2` and `v2 = c_b·eps_trs` the output face velocity.
High values mean the specimen was still moving when the record ended, so strain
integration is incomplete.

| Band | Range |
|---|---|
| Pass (`TestComplete`) | `<= 0.01` |
| Acceptable (`MinorResidualMotion`) | `<= 0.05` |
| Failed (`IncompleteDeformation`) | `<= 0.10` |
| Failed (`SignificantResidualMotion`) | `> 0.10` |

**Gating** `("<=", 0.05)` for work needing the full strain history. Largely moot
for a flow-stress calibration, whose learning window closes at peak stress well
before the tail. Mind the partial coverage.

---

## Stage 6 — Global sanity

Skipped on critical failure. `WHR_SNR` evaluates inside the science window;
the others over the pulse window.

### `dyn:Metric_SNR_trs` — Transmitted Signal-to-Noise Ratio

**Variable** `snr_db`, **decibels** (`unit:DeciB`). **Dimension** Global Sanity.

`10·log10(signal_power / noise_power)` on the calculator-output transmitted
strain array (not raw voltages, so the pulse indices line up), with noise taken
from the pre-pulse baseline.

| Band | Range |
|---|---|
| Pass (`GoodSNR`) | `>= 30 dB` |
| Acceptable (`AcceptableSNR`) | `>= 20 dB` |
| Failed (`LowSNR`) | `< 20 dB` |

**Gating** `(">=", 20)` is the workhorse signal-quality gate, and the transmitted
channel is the right one to gate — it carries the stress. Read alongside `IMR`:
a soft specimen in a stiff bar has low SNR for physical reasons, which is what
`LowSNR_ExpectedFromImpedance` records.

### `dyn:Metric_TailTruncation` — Tail Truncation Check

**Variable** dimensionless fraction of peak. **Dimension** Global Sanity.

Residual amplitude at the end of the detected pulse window, relative to peak.
Near zero means the pulse was fully captured.

| Band | Range |
|---|---|
| Pass | `< 0.02` |
| Failed | `>= 0.02` |

**Gating** `("<=", 0.02)`. Matters for failure-strain work; largely moot for a
flow-stress fit that discards the tail.

### `dyn:Metric_ATR` — Adiabatic Temperature Rise

**Variable** `delta_t`, **kelvin** (`unit:K`). **Dimension** Deformation Mode.
**Coverage** absent on `SS316A356`, complete elsewhere (see [Card coverage](#card-coverage)) — the single most important coverage caveat here.

Temperature rise from adiabatic plastic work:
`dT = beta/(rho·Cp) · integral(sigma d(eps))`, with the Taylor-Quinney
coefficient `beta = 0.9`. Informational — no pass/fail branch. Reference cutoffs
exist for annotation only: 20 K negligible, 50 K moderate (triggers
`SignificantThermalSoftening`), 80 K significant.

**Gating** Check coverage on your material first. `ATR` skips whenever specimen
density or specific heat is missing, which on this tree means every
`SS316A356` card lacks it while `A356`, `AL6061T6`, `SS316` and `ST1018` carry
it on 100% of cards. Gating it is therefore free on the latter and excludes
every test on the former, as `"not found on trust card"` regardless of
threshold. If the intent is to exclude thermally softened tests,
`{"dyn:SignificantThermalSoftening": False}` does it without penalising tests
where ATR could not be computed at all.

### `dyn:Metric_CPI` — Contact Persistence Index

**Variable** `cpi`, dimensionless fraction. **Dimension** Derived Series Quality.

Fraction of the pulse window where output face velocity is non-negative.
Negative velocity means the specimen separated from the transmission bar, which
invalidates the transmitted pulse and every stress derived from it. Uncertainty
is reported as the fraction of ambiguous (within-noise-of-zero) points.
Lifshitz & Leber (1994); Song & Chen (2004); Frew, Forrestal & Chen (2002).

| Band | Range |
|---|---|
| Pass (`ContactMaintained`) | `>= 1.0` |
| Acceptable (`BriefSeparation`) | `>= 0.95` |
| Failed (`LossOfContact`) | `< 0.95` |

**Gating** `(">=", 0.95)` is cheap and meaningful — loss of contact makes the
stress fictional, not merely noisy.

### `dyn:Metric_WHR_SNR` — Work Hardening Rate SNR

**Variable** `snr_db`, **decibels** (`unit:DeciB`). **Dimension** Derived Series
Quality.

Signal-to-noise of `theta = d(sigma)/d(eps)` inside the science window. `theta`
is low-pass filtered at 1/10 of the window length, then
`SNR = 20·log10(RMS_filtered / RMS_residual)`. Estimator variance is about
`4.34/sqrt(N)` dB. Follansbee & Kocks (1988); Rusinek & Klepaczko (2001).

| Band | Range |
|---|---|
| Pass (`Good`) | `>= 10 dB` |
| Acceptable | `>= 5 dB` |
| Failed (`Noisy`) | `< 5 dB` |

**Gating** Directly relevant to hardening-parameter identification: noise
invisible in stress is loud in its derivative. `(">=", 5)` is the module's own
floor. Across the tree `NoisyHardeningRate` (`< 5 dB`) fires on 92 of 141
tests, so this gate is expensive — check the distribution first.

---

## Stage 7 — Post-test validation

End-to-end checks against caliper measurements of the recovered specimen. Runs
even after critical failure, since it depends on physical measurement rather
than signal. Skips when post-test dimensions were not recorded.

### `dyn:Metric_VCI` — Volume Conservation Index

**Variable** `vci`, dimensionless ratio. **Dimension** Pipeline Validation.

`(A_final·L_final) / (A_initial·L_initial)`. Near 1.0 for incompressible metals.
Informational — no pass/fail branch; the reference tolerance is
`|VCI - 1.0| < 0.05`.

**Gating** Two-sided and unbanded. A one-sided criterion catches only swelling
or only shrinkage, which is rarely the intent.

### `dyn:Metric_BI` — Barreling Index

**Variable** `bi`, dimensionless ratio. **Dimension** Deformation Mode.

Measured against volume-conservation-predicted final diameter:
`BI = D_final_measured / D_final_predicted`, where
`D_predicted = D_initial·sqrt(L_initial/L_final)`. Informational — no pass/fail
branch; `> 1.05` triggers `BarrelingDetected`.

**Gating** `("<=", 1.05)` works, but `{"dyn:BarrelingDetected": False}` says the
same thing and does not exclude tests whose post-test dimensions were never
recorded. Barreling means the reported stress is a cross-section average rather
than a uniaxial stress, so this matters for a flow-stress fit. On the SS316
tree the label fires on 52 of 141 cards.

### `dyn:Metric_SVC` — Strain Verification Coefficient

**Variable** `svc`, dimensionless ratio. **Dimension** Pipeline Validation.

The end-to-end check: signal-integrated final strain against caliper-measured
strain, `eps_signal / eps_measured` with
`eps_measured = (L_final - L_initial)/L_initial`.

| Band | Range |
|---|---|
| Pass (`AcceptableStrainAgreement`) | `0.90 - 1.10` |
| Failed (`SignalOverestimates`) | `> 1.10` |
| Failed (`SignalUnderestimates`) | `< 0.90` |

**Gating** The strongest single evidence that the whole pipeline worked for a
given test — it is the only metric compared against an instrument outside the
bar system. Two-sided, so `(">=", 0.90)` catches underestimation only; combine
with a separate reading of the distribution if overestimation matters.

---

## Stage 8 — Assessment labels

Not metrics. Stage 8 evaluates predicates over the metrics above and emits two
lists of `skos:Concept` URIs, serialised as `dqv:hasQualityAnnotation` BNodes
with `oa:hasBody` pointing at the concept. Gate them with
`quality_assessment_criteria = {uri: True | False}` — `True` requires presence,
`False` requires absence.

Every rule guards on `not isnan(...)`, so **a label is not emitted when its
input metrics skipped**. This asymmetry matters:

- `False` (excluded) gates are **safe**: a missing input means no label, which
  satisfies the gate. Prefer these.
- `True` (required) gates are **strict**: a missing input means no label, which
  fails the gate — the same "absent input excludes the test" trap as metrics.

Counts below are over all 141 trust cards in the tree, not one material.

### Fitness labels

| Label | Rule (as coded) | On corpus |
|---|---|---|
| `dyn:ValidForPlasticFlow` | `FBC_Plateau > 0.90` and `CCC > 0.90` | 33 |
| `dyn:ValidForRateSensitivity` | `SRCV < 0.35` and `RPFI_trend < 0.35` and `RPFI_noise < 0.35` | 48 |
| `dyn:ValidForElasticModulus` | `EYR > 1.0` and `FBC_Plateau > 0.85` and `ISC < 0.05` | 1 |
| `dyn:ValidForYieldStress` | `EYR >= 0.8` and `FBC_Plateau > 0.85` | 17 |
| `dyn:ValidForFailureStrain` | `TailTruncation < 0.02` and `SVC` in [0.90, 1.10] and `KEI < 0.05` | 0 |
| `dyn:ConsistentConservation` | `E_bal` in [0.9, 1.1] and `MCI` in [0.95, 1.05] | 29 |
| `dyn:ValidForEnergyAnalysis` | `ECC >= 0.90` and (`CPI >= 1.0` or `CPI` absent) | 51 |
| `dyn:ValidForHardeningAnalysis` | `WHR_CCC >= 0.70` and `WHR_SNR >= 5` | 1 |
| `dyn:HighConfidenceForJC` | `ValidForPlasticFlow` and `ValidForRateSensitivity` and `GDI` in [0.5, 2.0] and `SVC` in [0.90, 1.10] and `E_bal` in [0.9, 1.1] | 2 |
| `dyn:HighConfidenceForJC_Enhanced` | `HighConfidenceForJC` and `ValidForHardeningAnalysis` and `ValidForEnergyAnalysis` | 0 |
| `dyn:InternallyConsistent` | **never emitted** — declared in the ontology, no rule in `stage_8_annotations.py` | 0 |

**Gating** `{"dyn:ValidForPlasticFlow": True}` is the single most useful gate for
a flow-stress calibration and keeps 33 of 141 here.
`{"dyn:HighConfidenceForJC": True}` keeps 2 — too few to calibrate on. Requiring
`dyn:InternallyConsistent`, `dyn:ValidForFailureStrain` or
`dyn:HighConfidenceForJC_Enhanced` empties the dataset outright.

### Diagnostic labels

| Label | Rule (as coded) | On corpus |
|---|---|---|
| `dyn:InelasticOnsetDetected` | `IOD` is finite | 141 |
| `dyn:HardeningRateDisagreement` | `WHR_CCC < 0.70` | 140 |
| `dyn:PowerDensityDisagreement` | `PDC < 0.80` | 127 |
| `dyn:NoisyHardeningRate` | `WHR_SNR < 5 dB` | 92 |
| `dyn:EnergyMethodDisagreement` | `ECC < 0.90` | 90 |
| `dyn:VelocityMismatch` | `VCI_vel` outside [0.85, 1.20] | 53 |
| `dyn:BarrelingDetected` | `BI > 1.05` | 52 |
| `dyn:EnergyDriftDetected` | `E_bal` in [0.9, 1.1] but `MCI` outside [0.95, 1.05] | 44 |
| `dyn:SignificantThermalSoftening` | `ATR > 50 K` | 35 |
| `dyn:DispersionUncorrected` | `DSI > 0.15` | 21 |
| `dyn:VelocityStrainRateInconsistency` | `VDC >= 0.25` | 7 |
| `dyn:InertiaContaminated` | `ISC > 0.05` | 2 |
| `dyn:SignalClipped` | `SCD > 0` | 0 |
| `dyn:PulseOverlap` | `PSC < 1.0` | 0 |
| `dyn:LowSNR_ExpectedFromImpedance` | `IMR < 0.1` and `SNR_trs < 20 dB` | 0 |
| `dyn:SecondaryReflectionRisk` | `SRI < 1.5` | 0 |
| `dyn:InertiaRisk` | `GDI > 2.0` | 0 |
| `dyn:FrictionRisk` | `GDI < 0.5` | 0 |
| `dyn:IncompleteDeformation` | `KEI > 0.10` | 0 |
| `dyn:ContactLoss` | `CPI < 0.95` | 0 |

**Gating** `InelasticOnsetDetected` is not a fault — it fires whenever yield was
detected, which is every test. Excluding it empties the dataset.
`{"dyn:BarrelingDetected": False}` and `{"dyn:InertiaContaminated": False}` are
the two cheap, physically meaningful exclusions for flow-stress work. The
zero-count labels cost nothing to exclude on this corpus but are still worth
setting if the dataset may grow.

---

## Known drift

Places where the ontology comment or a label string disagrees with the code.
The code is authoritative; these are documentation bugs, not behaviour bugs.

| Where | Says | Actually |
|---|---|---|
| `Metric_T_eq` comment | "Time (ms) from pulse start" | Seconds (`unit:SEC`), e.g. `5.5e-05` |
| `Metric_SRCV` comment | "< 0.05 excellent, < 0.10 acceptable" | `<= 0.20` / `<= 0.35` in `thresholds.py` |
| `Metric_GDI` comment | ">1.5 = inertia risk" | Annotation fires at `> 2.0` (`GDI_OPTIMAL_HIGH`) |
| `ValidForPlasticFlow` comment | "FBC_30-85 > 0.95, CCC > 0.93" | `FBC > 0.90`, `CCC > 0.90` |
| `ValidForRateSensitivity` comment | "SRCV < 0.10, RPFI < 0.08" | All three `< 0.35` |
| `ValidForElasticModulus` / `ValidForYieldStress` comments | "FBC > 0.90" | `FBC > 0.85` |
| `DispersionUncorrected` comment | "DSI > 0.10" | `DSI > 0.15` |
| `HighConfidenceForJC` comment | mentions `SPC` and `BI < 1.05` | No `SPC` metric exists; rule uses `E_bal`, does not check `BI` |
| `InternallyConsistent` | declared with an `SPC` rule | No `SPC` metric, no rule — never emitted |
| `EYR` labels | `AdequateReverberations` / `InsufficientReverberations` | Shares `assess_rei` with `REI`; numbers correct, wording belongs to `REI` |

---

## See also

- `metrics/README.md` — module architecture, stage inventory, SI invariant
- `metrics/thresholds.py` — the constants tabulated here
- `ontology/class_individuals/metrics_individuals.ttl` — URIs, labels, dimensions
- `ontology/query/calibration_experiment_loader.py` — `_apply_quality_gate`
- `notebooks/JC-PINN/dataset_preparation.ipynb` — applies these gates to a campaign
