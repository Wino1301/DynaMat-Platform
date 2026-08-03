# AM SS316 PINN Calibration Campaign

Record of the Johnson-Cook / Zerilli-Armstrong calibration campaign on additively
manufactured SS316, runs 001-013 (2026-06-10 to 2026-08-01). Companion to
`docs/JC_PINN_WORKFLOW.md`, which describes the method; this file records what
the method produced on this material, what broke, and what was decided.

Run artefacts live in the data repository under
`calibration/SS316/single_seed/JCPINN_SS316_<NNN>/`.

---

## 1. Problem statement

Calibrate a Johnson-Cook flow-stress model for AM SS316 from SHPB compression
data, to a standard that supports publication and an LS-DYNA deliverable.

```
sigma(eps, edot, T*) = (A + B*eps^n) * (1 + C*ln(edot/edot_ref)) * (1 - T*^m)
```

The PINN carries two models simultaneously — a separable network
`sigma_NN(eps, edot, T*)` fitted to the data, and the closed-form JC head — and
drives them to agree on and off the experimental trajectories. That yields **two
deliverables with different acceptance criteria**, and the campaign has largely
been about the tension between them:

| deliverable | artefact | acceptance |
|---|---|---|
| **MAT_015** | the five JC parameters | pooled JC error against the NLLS floor (65.40 MPa) |
| **MAT_224** | the NN surface, exported as tabulated load curves | monotone in rate at every strain level; physically-signed response on every axis |

A run can score well on one and fail the other. Run 007 has the best data fit of
any run and a **rate-flat** network — useless for MAT_224. Recognising that the
two must be tracked separately is the single most consequential process change of
the campaign.

### Dataset

24 SHPB compression tests, `dyn:BATCH_SS316_2025_02`, all AM. Non-AM SS316
specimens exist in the graph and are deliberately excluded — the campaign is
AM-only by design, so 24 is the ceiling, not a sampling choice.

- rate coverage in-window: **220 - 4736 /s**, median 1664
- strain coverage: to **eps 0.44** on the longest test, 0.074 on the shortest
- `edot_ref` = **2000 /s** (dynamic convention, authored on `dyn:SS316_JCBounds`)
- T* is reconstructed adiabatically, `T* = ATR / (T_melt - T_room)`, beta = 0.90
- **T\* never exceeds 0.078** — the whole campaign lives in the first 8% of the
  homologous temperature axis

---

## 2. Run log

`gate` = `min_strain_threshold`. `p_on` / `p_off` = `lambda_phys` /
`lambda_phys_off`. `earlyE` = `collocation_early_strain`. `n` = tests included.

| run | date | n | gate | p_on | p_off | n_off | earlyE | A | B | n | C | m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 001 | 06-10 | 23 | 1e-3 | 0.15 | 0.30 | 20k | 0.20 | 528.7 | 1437.7 | 0.582 | 0.0824 | 1.041 |
| 002 | 07-27 | 23 | 2e-3 | 0.40 | 0.60 | 20k | 0.10 | 509.8 | 1457.9 | 0.566 | 0.1000 | 1.032 |
| 003 | 07-28 | 23 | 1.5e-3 | 0.45 | 0.65 | 25k | 0.12 | 519.2 | 1508.2 | 0.606 | 0.0865 | 1.040 |
| 004 | 07-29 | 23 | 2e-3 | 0.40 | 0.60 | 25k | 0.10 | 510.4 | 1461.4 | 0.567 | 0.0993 | 1.032 |
| 005 | 07-29 | 23 | 2e-3 | 0.40 | 0.75 | 25k | 0.10 | 485.4 | 1657.2 | 0.665 | 0.1063 | 1.040 |
| 006 | 07-29 | 23 | 2e-3 | 0.40 | 0.30 | 25k | 0.10 | 510.1 | 1456.0 | 0.564 | 0.0997 | 1.031 |
| 007 | 07-30 | **25** | 5e-4 | 0.40 | 0.30 | 25k | 0.10 | 528.8 | 1381.4 | 0.555 | 0.0887 | 1.031 |
| 008 | 07-31 | 24 | 5e-4 | 0.30 | 0.35 | 25k | 0.15 | 539.4 | 1384.8 | 0.569 | 0.0511 | 0.952 |
| 009 | 07-31 | 24 | 5e-4 | 0.30 | 0.60 | 25k | 0.15 | 540.2 | 1389.3 | 0.572 | 0.0509 | 0.952 |
| 010 | 07-31 | 24 | 2e-3 | 0.30 | 0.35 | 25k | 0.15 | 553.6 | 1380.2 | 0.585 | 0.0464 | 0.953 |
| 011 | 07-31 | 24 | 2e-3 | 0.30 | 0.60 | 25k | 0.15 | 554.7 | 1383.9 | 0.588 | 0.0467 | 0.953 |
| 012 | 08-01 | 24 | 2e-3 | 0.30 | 0.60 | **100k** | 0.15 | 554.7 | 1383.7 | 0.589 | 0.0467 | 0.953 |
| 013 | 08-01 | 24 | **5e-3** | 0.30 | 0.60 | 25k | 0.15 | 545.2 | 1398.5 | 0.584 | 0.0467 | 0.953 |
| 014 | 08-02 | 24 | eq-gate | 0.30 | 0.60 | 25k | 0.15 | 697.8 | 1403 | 0.846 | 0.0152 | 1.020 |
| 015 | 08-02 | 24 | eq-gate | 0.30 | **0.25** | 25k | 0.15 | 692.8 | 1552 | 0.879 | 0.0469 | 1.031 |
| 016 | 08-02 | 24 | eq-gate | 0.30 | 0.25 | 25k | 0.15 | (final ≈ JC clone; head near 015's) | | | 0.0469 | |
| 017 | 08-03 | 24 | 2e-3 | 0.30 | 0.25 | 25k | 0.15 | 553.2 | 1387 | 0.588 | 0.0459 | 0.953 |

Runs 014-016 trained under the **equilibrium-gated start** (4.4's fix; the flat
thresholds stay as cardless fallback) and **without the coupling network**
(`coupling_dims = none`, sentinel landed `07f0bb6f`/`96c97d13`). 016 added the
**flat-temperature prior** at `lambda_temp_flat = 0.3` (015) then **3.0** (016;
`65a23091`). 017 reverted the gate (flat 2e-3 window) and restored coupling
(16, 16), keeping the prior at 3.0 — a deliberate A/B closing the factorial
(see "The window factorial" below).

**The head is window-determined.** 014-016 (kneeless, gated window): A ≈ 693-698,
n ≈ 0.85-0.88 — A/n re-parameterize the post-knee curve and read "identified"
with tight uncertainties *for that window*. 017 (knee window): A 553.2 / B 1387 /
n 0.588 / m 0.953 — the 010-013 head to four significant figures. Two candidate
MAT_015 heads now exist and the paper must name its window. `C` is the invariant:
**0.0459-0.0469 under every configuration since run 010** (the 014 outlier 0.0152
was the JC-clone endpoint, see 4.7).

Run 007's 25 tests are 24 plus one **duplicate** — `_discover_tests` iterates
SPARQL rows without deduping on `test_uri`, and a stale in-process graph produced
two rows for test 0038. Run 007 therefore double-weighted that test. The dedupe
is still open (see 6).

**NLLS reference optimum** (unbounded, same windowed data): A 635.3, B 1367,
n 0.732, C 0.0364, m 1.200; pooled error **65.40 MPa** — the floor the JC head
is measured against.

### Metric-convention break at run 009

Commit `786937d2` (2026-07-31 11:44) changed `TestData.assessment_mask` from the
DQV science window to the **training window** (`w_point > 0`). Runs 001-008 have
cards written under the retired rule; **009 onward are on the current rule.**
Card figures either side of that line are not comparable and every run's headline
error rose when the yield knee stopped being trimmed away (run 007: 13.66 ->
22.48). Recomputing an old run means re-reading its checkpoint, not reading its
card.

Current-rule metrics for the runs that have them:

| run | RMSE_med | IQR | CCC_med | adequacy | max_abs_err | rho_e |
|---|---|---|---|---|---|---|
| 010 | 25.22 | 7.90 | 0.9761 | 2.01 | — | — |
| 011 | 25.98 | 11.02 | 0.9706 | 1.44 | 189.3 | 0.9957 |
| 012 | 25.80 | 9.82 | 0.9708 | 1.41 | 189.3 | 0.9954 |
| **013** | **20.31** | 11.53 | **0.9776** | 2.10 | **58.3** | **0.9994** |
| 014 | 57.36 | 50.27 | 0.8376 | 0.011 | 88.8 | 0.9997 |
| 015 | 27.26 | — | 0.9438 | 1.20 | — | — |
| 016 | 45.05 | — | 0.8389 | 0.015 | — | — |
| 017 | 25.29 | — | 0.9776 | 1.67 | — | — |

013 has the best data fit and the **worst JC agreement** (RMSE_r 32.3 -> 38.7,
adequacy 1.41 -> 2.10): the network pulled further from the head. The 014/016
adequacy figures near zero are not "good agreement" — they are the JC-clone
endpoint of the curriculum migration (4.7): the metrics were computed on
`checkpoint_final` after the NN had collapsed onto the head. 014-017 RMSE
figures are additionally on **different windows** than 010-013 (the gate
changes which points score), so cross-window comparison is invalid — the
comparability rule from the run-009 break applies again.

### The JC head is converged

`A`, `B`, `n`, `C`, `m` have been stable to within a few percent since run 008
across changes to physics weight (0.30 - 0.75), gate (5e-4 - 5e-3), collocation
density (25k - 100k) and architecture. `C` and `m` have not moved at all since
009. **The MAT_015 deliverable is frozen; every remaining question is on the NN /
MAT_224 side.**

Identifiability flags are also stable: `A` and `C` identified; `B`, `n`, `m`
unidentifiable. Conditional analysis (invert the covariance, drop the row/col,
invert back) shows **fixing `m` alone clears every flag** — B<->n falls from
0.970 to 0.697, so the apparent hardening ridge is mediated through `m` rather
than intrinsic. Narrowing `m`'s ontology bounds does *not* clear the flag:
correlation is scale-invariant per parameter, so only removing `m` from the free
set would. `ParameterLayer` has no fixed-parameter mechanism today.

---

## 3. Diagnostics established

Reusable checks built during the campaign. Several exist because a headline
number turned out to be measuring something other than what it was presented as.

### Run descriptor: the three branch ratios

`SeparableNetwork` is `sigma = out_act(f_eps * f_rate * f_temp + delta)`, each
branch ending in softplus — positive, unbounded, and **unanchored** (nothing
forces `f_temp(T*_ref) = 1`). Sweeping each branch over its own range and
reporting `max/min` is the cheapest summary of a run's surface.

**Measure the sweep over the DATA range, not the normalization box.**
`_set_normalization` (`training.py:970-972`) builds the box from the *full* trace
for all three axes, so the rate axis reaches down to 1 /s where no test lives:

| run | box [1, 4736] | [220, 4736] | [500, 4000] |
|---|---|---|---|
| 011 | 5169 | 1.158 | 1.077 |
| 012 | 1971 | 1.159 | 1.080 |
| 013 | **21838** | **1.134** | **1.059** |

The four-digit figure is pure extrapolation. Reported over the data range,
`f_rate` is **~1.06** — and 013 is the weakest of the three. Earlier campaign
entries describing `f_rate` as "identified" were reading the box number and are
superseded.

`f_temp` sits at ×1.34 - ×1.40 across every run, in the **hardening** direction
(through 013; the flat prior changes this from 015 on — see 4.5 addendum).

**The three ratios describe only the separable part.** The architecture is
`softplus(f_eps * f_rate * f_temp + delta)` and the coupling δ carries real
structure whenever enabled (±130 MPa in 013 — 15-20% of stress level).
Always report δ's swing across rates at fixed strain alongside the ratios;
a run summary without it is incomplete (this is how 013's inversions hid).

### Component decomposition and counterfactual monotonicity

For any exported (or synthetic) MAT_224 grid, evaluate all four components
per point and, at each strain level, test rate-monotonicity three
counterfactual ways: freeze δ at the 2000/s value, freeze T* to the 2000/s
curve's, freeze `f_rate`. Whichever freeze *restores* monotonicity names the
carrier. On 013 this attributed the deep low-strain inversions (70-140 MPa)
to **δ** and the shallow high-strain ones (≤5 MPa) to **T\*-mediated
`f_temp`** — neither to the rate branch, which was monotone all along.
Report inversions **per strain band with max depth in MPa** — counts alone
conflate 100 MPa defects with rounding-level ones.

### One run is many networks — name the checkpoint

`best_data` latches wherever the data loss bottoms, which under the gated
window + curriculum is **mid-Phase-2, before the physics weights are
ramped** (014: epoch 7092 of 20k; 015: 9999; 016: 9499). Those snapshots can
be qualitatively different networks from `final` (014's best_data had a dead
`f_eps` with `f_temp` carrying all hardening; its final was fully monotone).
Every reported number must name its checkpoint; the activity card records
which one the MAT_224 export evaluated (`dyn:hasForwardCheckpoint`, landed
`0d4c795c` after the 014 export shipped the degenerate snapshot unlabeled).

### On-manifold rate response

Never read rate sensitivity off `surfaces/sigma_vs_edot.csv`:
`training_worker.py:282` calls `generate_all()` with no arguments, so
`SurfaceGenerator` defaults to `Tstar_range=(0.0, 0.3)` and evaluates at
`T* = 0.15` — roughly **twice the highest T\* ever seen in training**.
`ensemble/runner.py:730` does it correctly; only the GUI single-seed path is
affected. Evaluate the checkpoint at the **data-median T\* for each strain band**
instead. *(One-line fix, not yet applied.)*

### MAT_224 export fidelity and rate monotonicity

Re-evaluating the network on the exported table's own `(eps, edot, T*)` triples
reproduces the exported stresses to **max |diff| 0.000 MPa** — the export is
faithful, so inversions are the network, not the export path. For each strain
level, read stress across the `load_curve_*.csv` files and assert monotone
increasing in rate. Runs 008-013 invert at 3-7 of 6-7 strain levels, **always at
low strain**.

### Read gates off the activity card

Recomputing a run's metrics with a different `min_strain_threshold` than it
trained under produces silently wrong numbers (a 50.18-vs-24.84 discrepancy was
traced to exactly this). Every recomputation reads its gates from the run's own
`_calibration_activity.ttl`.

### "Converged at epoch K" is a latch, not a state

`training.py:638` guards `_check_convergence()` with `not converged`, so the
first pass sets it and it is never re-evaluated. Run 007 latched at epoch 7601 —
10,400 epochs before the end — and `C` moved afterwards. The message is not
evidence of convergence.

---

## 4. Defects found and their status

### 4.1 Pulse-front toe — FIXED, and it confounded run 006

Commits `ba8be9b9` (pulse front by walking back from the peak) and `7fb276b8`
(strain accumulates from t=0) removed a fictitious low-stress toe running to
eps ~ 0.02 on ~40% of the campaign. Every bounds decision before 2026-07-30 was
fit on data carrying it.

**This invalidated the run-006 attribution.** 006's improvement was credited to
`lambda_phys_off`; nine tests were reprocessed between 004 and 006, so most of
the gain was cleaner data. Corrected in the record.

Bounds refit on the clean 24-test set: `C` was inflated by the toe; the corridor
stands, and the reference rate did not move.

### 4.2 Metric window — FIXED (`786937d2`)

Science window and training window are independently authored and neither
contains the other: 10,103 points science-only, 44,426 training-only. **Every
science-only point is post-peak**, the region `stress_drop_fraction` exists to
cut. Test 0041 read RMSE 63.3 / CCC 0.609 on the science window against 9.5 /
0.989 on the trained points — a pure window artifact, twice misread as a weak
specimen.

Decision: score over the training window. Rejected alternatives — intersecting
the science window with the drop fraction, and with the training window, select
the identical 233,998 points and improve the headline by *dropping* points, the
weaker claim to defend.

A monotonicity rule cannot substitute for the drop-fraction cut: `strain_rate` is
never negative in any SS316 trace (the 1-wave rate is single-signed over the
window by construction), so strain rises straight through softening.

### 4.3 Collocation near-miss — FIXED (`4afbab1d`, first active in run 013)

The early/later collocation split was guarded by a binary `t_early >= t_end`
test, catching only windows peaking entirely below `collocation_early_strain`. A
window clearing that strain *just* before it ends still took the split branch,
and the later draw — a normal of std `later_span/3` — piled
`1 - collocation_early_frac` of the budget onto a sliver. Test 0031's later
region is **2.3%** of its window duration while receiving 60% of its points, a
~64x density spike.

Replaced by a duration criterion (`_MIN_LATER_WINDOW_FRAC = 0.25`). The uniform
branch went from 2 of 24 tests to 6 of 24. Window bounds are unchanged, so no
test draws into the unloading tail.

### 4.4 Rate-correlated equilibrium bias — FIXED (`49926bd7`), then A/B-tested both ways

**The finding.** The DQV science-window start is the stress-equilibrium
criterion; the detected loading start is not. How much strain elapses before
equilibrium **scales with rate**:

```
0028   559/s   science window opens at eps 0.0057
0033  1176/s                            0.0308
0026  2365/s                            0.0733
0024  2650/s                            0.0751     corr(rate, start) = +0.730
```

A flat training start therefore admits pre-equilibrium points *preferentially
from the fast tests*, where 1-wave stress under-reads. That is a rate-correlated
bias in the exact quantity the rate branch has to learn. Regressing sigma on
ln(edot) across tests:

| eps | C_equiv | r | x4000/500 |
|---|---|---|---|
| 0.02 | **-0.049** | -0.25 | 0.905 |
| 0.06 | **-0.019** | -0.14 | 0.962 |
| 0.08 | +0.032 | +0.22 | 1.069 |
| **0.12** | **+0.100** | **+0.82** | 1.241 |
| **0.15** | **+0.075** | **+0.83** | 1.175 |
| 0.30 | -0.014 | -0.14 | 0.971 |

The sign flips at **eps ~ 0.08**. A separable product cannot represent a rate
factor whose sign depends on strain, so `f_rate` compromises between the two
regimes and lands near flat — which is the ×1.06 measured above. The network is
not failing; it is faithfully reproducing a dataset that contradicts itself.

**The fix.** `equilibrium_gated_start: bool = False` on
`CalibrationExperimentLoader.load()` — each test's training window opens at its
own science-window start. Only the start moves; the end stays on
`stress_drop_fraction`, because the science window's *end* is the thing rejected
in 4.2. Tests without a trust card are unaffected; a test whose gated window
would fall under `_MIN_EQUILIBRIUM_GATED_POINTS = 500` keeps its detected start
and logs a warning — degrades, never drops.

Retains **247,610 points (90.9%), 24 of 24 tests**. A flat `min_strain` gate at
0.08 reaching the same region keeps only 75.3% and loses test 0028 entirely.

Threaded through every layer in one pass: loader, T-Box
(`dyn:hasEquilibriumGatedStart`), SHACL shape, activity-card writer, Fork/Continue
restore maps, data-loader worker, Page-1 config read. Six unit tests pin the
policy.

**Gate values under it:** the existing thresholds become inert — per-test first
strain ranges 0.0057 - 0.0751 and first stress 628 - 885 MPa, so
`min_strain_threshold = 0.005` and `min_stress_threshold = 100` cut nothing.
Keep them as the fallback for cardless tests.

**Outcome (the window factorial, closed by run 017).** With the gate on and
coupling off (014-016), the rate signal cleans up — `f_edot` monotone,
×1.16 by 016, and the exported MAT_224 fully monotone — but the gate opens a
**data hole below eps ~ 0.05** where the free NN overshoots by +300 to
+1400 MPa at every data-favoring checkpoint (the export's elastic cap
`sigma <= E*eps` at 193 GPa clips exactly that region, so the shipped
tables stay sane). With the gate off and coupling on (017), the knee data
level-anchors the hole — overshoot gone — but δ re-absorbs the
pre-equilibrium rate contradiction exactly as in 013: 87-133 MPa δ swings
across rates at low strain, 130/199 exported levels inverted, reaching
eps 0.2. **The two defects trade against each other through the window;
no window setting gets both.** The low-strain region of this dataset
cannot simultaneously provide level information and rate information,
because the level data is rate-biased by equilibration physics. The
mildest fix consistent with a free NN — strain-localized off-trajectory
weighting, letting the head supply the ~700 MPa level anchor with zero
rate bias — is open, not yet implemented.

**Residual, not fixed.** The gate removes the equilibrium component but a second
low-strain artifact survives: among points that *are* equilibrated, higher rate
still reads lower stress below eps ~ 0.08 (C_equiv -0.103 at eps 0.02 on the 5
surviving tests, ln-rate span still 1.66). Magnitude decaying as ~1/eps and
crossing zero near 0.08 is the signature of a **strain-axis registration offset**
— a fixed timing error at the pulse front converts to a strain offset that scales
with rate. Consequence of the `7fb276b8` accumulate-from-t=0 convention, not of
equilibrium. Unresolved.

### 4.5 T\* leakage — STRUCTURAL, NOT FIXABLE BY WINDOWING

**The symptom.** `f_temp` runs at ×1.34 - ×1.40 in the **hardening** direction,
unmoved by physics weight (0.35 -> 0.60), collocation density (25k -> 100k), or
gate (2e-3 -> 5e-3, under which it went *up*). Sweeping T* at fixed strain
produces non-monotone ±50% swings that rise with temperature.

**The measurement that settles it.** Over the training window, T\* spans only
[6e-5, 0.078]. Regressing T* on a cubic in strain alone:

| policy | n pts | T* range | corr(eps, T*) | **R² of T\* ~ cubic(eps)** |
|---|---|---|---|---|
| raw (gate 5e-3) | 272,477 | [0.00031, 0.078] | 0.9919 | **0.9932** |
| equilibrium gate | 247,610 | [0.00102, 0.078] | 0.9923 | 0.9922 |
| eq-gate + eps>=0.06 | 222,945 | [0.00626, 0.078] | 0.9931 | 0.9909 |
| eq-gate + eps>=0.08 | 205,114 | [0.00870, 0.078] | 0.9935 | **0.9898** |

**Over 99% of T\*'s variance is explained by strain alone under every window
policy**, and collinearity gets marginally *worse* as the gate tightens. This is
structural: T* is the integral of sigma d(eps), so within a test it is a
deterministic function of strain and across tests it is nearly the same function.

The only quantity that can identify `f_temp` is T\* varying across tests at the
same strain:

| eps | n tests | T* median | spread across tests | spread / T* range |
|---|---|---|---|---|
| 0.10 | 23 | 0.01401 | 0.00529 | **0.068** |
| 0.15 | 22 | 0.02235 | 0.00590 | **0.076** |
| 0.20 | 17 | 0.03193 | 0.00423 | 0.054 |
| 0.25 | 15 | 0.04169 | 0.00566 | 0.073 |

**~7% of the T\* range is independent of strain**, and no window policy moves it.
Against a span where JC's thermal term can produce at most ×1.085, the
identifiable part corresponds to a stress effect well under 1% — against `f_temp`
doing ×1.34.

**`f_temp` is structurally unidentifiable from this dataset.** Windowing cannot
reach it, and the gate work in 4.4 should not be described as addressing it.

**Addendum (runs 015-017): the flat-temperature prior.** `lambda_temp_flat`
(`65a23091`) penalizes `mean((f_temp(T*)/f_temp(0) - 1)^2)` on a fixed grid,
constant from epoch 0, outside the EMA normalization. Weight calibration is
empirical and configuration-dependent: **0.3 fails** (015: the penalty *rose*
to 0.36 during Phase 1; `f_temp` ended ×2.6-3.6 with branch-role trading);
**3.0 works pure-separable** (016: penalty held ≤0.018 through Phase 1,
0.0005 at end; `f_temp` ×1.07 — first flat temperature branch of the
campaign, and `f_edot` simultaneously reached ×1.16 monotone, its best,
plausibly *because* variance could no longer hide in the T* channel);
**3.0 does not hold with coupling present** (017: plateau 0.017, `f_temp`
×1.43 — δ changes the pressure balance; recalibrate before any coupled run
leans on the prior).

**Supporting checks.** The ATR reconstruction itself is sound: beta = 0.90 gives
a median rise of ~60 K, consistent with specimens being hand-warm on recovery.
The defect is leakage, not beta. And the thermal term cannot explain the
high-strain rollover either — at eps ~ 0.3, T* ~ 0.065 shaves at most ~6%, and
`m` sits mid-corridor rather than being driven to its floor, which it would be if
the rollover were thermally capturable. **The rollover is real but not thermal;
base JC cannot follow it, so the NN carries it (MAT_224) and JC smooths it
(MAT_015).**

### 4.6 `best_data` latches mid-curriculum — OPEN (three runs bitten)

`best_data` updates whenever the raw data loss improves, and under the gated
window the data loss bottoms **mid-Phase-2, while the physics weights are at
a fraction of full strength** (014: epoch 7092, λ_phys at 0.066/0.13 of
target; 015: 9999; 016: 9499). The snapshot the export path prefers is
therefore a weakly-anchored network — 014's was the degenerate
T\*-carries-hardening state; 015/016's carry the +1400 MPa hole overshoot.
Guard: only accept `best_data` updates at phase >= 3. Not yet implemented.
(017 was immune only because its data loss fell monotonically to the end —
`best_data` = `final` — a property of the knee-window + coupling
configuration, not of the trainer.)

### 4.7 The curriculum has no data/physics equilibrium — STRUCTURAL

The EMA normalizer makes every loss scale-free, so `L_phys_off`'s pull on
the NN is **constant regardless of how close the NN already is to the
head**. Pure-separable runs therefore migrate monotonically from
data-dominated (good fit, hole overshoot) to physics-dominated (JC clone):
014-final and 016-final agree with JC off-manifold to ~1-2 MPa (adequacy
0.011 / 0.015), with the data fit degrading through Phase 3 as the
migration completes (016: `L_phys_off_raw` 581k -> 1 over 12k epochs).
"Which surface did the run train" has no single answer — every checkpoint
is a point on the migration, which is what makes 4.6 consequential rather
than cosmetic. With coupling present the NN has capacity to satisfy both
losses and the migration stalls (013/017 hold adequacy 1.7-2.1).

### Run 001 re-measured (2026-08-03) — the golden run does not survive its own legend

Recurring question: 001's NN surface is remembered as having both rate
sensitivity and a healthy low-strain region, and no later run "reproduced"
it. Re-measured with the current battery (silu, (12,12)+(12,12) coupling,
edot_ref already 2000, toe-era dataset):

- **rate sensitivity**: ×5.75 over the normalization box, **×1.138 over the
  data range** — identical to 016/017 (×1.14-1.16). The remembered strength
  was the box-extrapolation artifact of §3.
- **low-strain health**: on-manifold levels are sane (637 MPa at eps 0.004)
  because the **pulse-front toe** (4.1) supplied low-strain data — data
  later removed as fictitious. 017 reproduced the same anchoring honestly
  with real knee data, along with the same side effect:
- **monotonicity**: **140/198 levels inverted across all bands** (δ swings
  55-89 MPa at low strain); `f_temp` ×4.44 — the worst leakage of any run.
  Nobody was checking in June.

Conclusion: 001 was never the target; it was the same free-NN behavior
under weaker instruments and contaminated data. The dataset fixes and the
reporting work did not break a working method — they made its defects
measurable. 016/017 dominate 001 on every axis the battery measures.

---

## 5. Directions taken and rejected

| direction | status | reasoning |
|---|---|---|
| `edot_ref` 1 -> 2000 /s | **taken** (`e393854`, `8848a4a`) | at ref=1 all SHPB data sits at ln(edot) 6.5-8.5, making the rate term a curve-level multiplier collinear with A/B; C was pinned to its wall and both surfaces went rate-flat |
| `edot_ref` as an identifiability lever | **rejected** | exact reparameterisation — A'=A(1+Ck), B'=B(1+Ck), C'=C/(1+Ck), n and m unchanged. Cannot touch B<->n or B<->m |
| Narrow `m` to [0.95, 1.05] | **rejected** | narrowing bounds constrains the value, not the flag; correlation is scale-invariant per parameter |
| Let JC carry the high-strain rollover | **rejected** | JC form limit, not a tunable — see 4.5 |
| Two-stage: freeze JC at NLLS, train NN as residual | **held in reserve** | trigger: RMSE past ~30 while buying the rate ratio |
| Drop T* as an NN input (`sigma_NN(eps, edot)`) | **rejected by user** | "understanding and interpretation becomes difficult... a workaround instead of solving the problem head on. We want to prove that the flow stress in dynamic conditions is dependent on the input space" |
| Coupled correction on the rate branch | **rejected by user** | same objection |
| Hard monotonicity penalty `d(sigma)/d(T*) <= 0` | **deferred** | would hard-code a sign that dynamic strain aging (PLC) in austenitic stainless can genuinely violate, and would block future runs against real thermal data |
| Change activation / shrink the network | **argued against** | the surface is already smooth and monotone along its axes; the defect is identifiability, not roughness. Uniform shrinking would cut `f_eps`, the branch that works |
| Raise the flat `min_strain` gate | **partially taken** | 5e-4 -> 2e-3 (run 010) was a real gain: 2.7% of points carried ~78% of reported error. 2e-3 -> 5e-3 (run 013) did not move `f_temp` |
| Per-test equilibrium-gated start | **taken** (`49926bd7`; runs 014-016), **reverted in 017** | see 4.4 outcome — the window factorial |
| Regularise `f_temp` toward flat | **taken** (`65a23091`; 0.3 in 015, 3.0 from 016) | works pure-separable at 3.0; does not hold with coupling — see 4.5 addendum |
| Pure separable (`coupling_dims = none`) | **taken** (014-016), coupling restored in 017 | δ is the artifact carrier (013's and 017's inversions); removing it is what made MAT_224 monotone. Cost: mid/high-strain flexibility, the curriculum migration of 4.7 |
| `lambda_phys_off` 0.60 -> 0.25 | **taken** (015 on) | 0.60 + pure separable = JC clone (014); 0.25 leaves the hole unanchored (015/016). No global value fixes both — the lever is *where*, not *how much* |
| Roll the gate back to re-anchor low strain | **tested and rejected** (017) | fixed the overshoot, re-imported the rate bias via δ; head snapped back to the knee-window values |
| JC-anchored multiplicative residual (`sigma_JC * (1 + a*tanh(h))`) | **rejected by user** | "the role of the NN is to become a universal approximator... the surface should land closely, but on its own"; also ties the architecture to one constitutive model |
| Strain-localized off-trajectory weighting (anchor only below the data floor) | **open** | same ~700 MPa level anchor the knee data provides, zero rate bias, head untouched; the mildest intervention consistent with a free NN |
| `best_data` latch guard (phase >= 3) | **open** | three runs bitten — see 4.6 |
| Fix `m` when the dataset carries no independent temperature | **open** | the ~7% figure is the measurable trigger condition; applies identically to ZA |

---

## 6. Current state (post-017, 2026-08-03)

**The deliverable pair, as it stands.**

- **MAT_015**: two window-conditional heads. Gated/kneeless: A ≈ 693-698,
  n ≈ 0.85-0.88, m ≈ 1.02-1.03 (A is the post-knee flow level, *not* yield
  — at eps < 0.03 the head extrapolates and will overpredict early
  plasticity in FEA). Knee window: A 553 / B 1387 / n 0.588 / m 0.953
  (fit on data carrying the pre-equilibrium bias). `C` = **0.046-0.047
  either way** — the campaign's one window-invariant number. The paper
  ships the head whose window story it defends.
- **MAT_224**: run 016's shipped table (`best_data` + the export's elastic
  cap) is the campaign's first deliverable-grade artifact — **0/199 levels
  inverted, ordered +6.5% rate spread at eps 0.15**, low strain on the
  elastic line below the equilibrium floor. Validity domain statement:
  the NN surface is defensible for eps >= ~0.05; below it the response is
  E*eps by construction, because no equilibrated data exists there.

**Resolved since 013.** Rate branch (`f_edot` ×1.16, monotone — gate +
pure-separable + prior, run 016); `f_temp` flat (×1.07 at 3.0,
pure-separable); the 013-style inversions (removed with δ); the export
provenance gap (`dyn:hasForwardCheckpoint`).

**Open, with owners named.**
1. **The hole** (4.4 outcome): free-NN overshoot below eps 0.05 at
   data-favoring checkpoints. Contained by the elastic cap in the export;
   the surface-level fix (strain-localized off-trajectory weighting) is
   designed, not built.
2. **`best_data` latch** (4.6): guard not implemented; until then every
   pure-separable run's best_data is a mid-curriculum snapshot.
3. **Curriculum migration** (4.7): structural; checkpoint choice is
   currently doing equilibrium's job.
4. **Identifiability flags**: B/m still flagged; head-side; needs the
   `ParameterLayer` fixed-parameter mechanism (fix `m`, clears all — the
   conditional-analysis result stands).
5. **Registration-offset residual** (4.4): among equilibrated points,
   higher rate still reads lower stress below eps ~0.08. Untouched by
   everything tried; would contaminate any future attempt to learn
   low-strain rate response from data.

**Next direction (decided 2026-08-03): ZA on the current dataset.** The
whole factorial is JC-side evidence; whether the pathologies are
model-specific or data-driven is untested. `ZAPINN_SS316_001` predates
every dataset fix and had no defined goal — user deleting it. A fresh ZA
run on the current pipeline (Level-2 `dyn:SS316_ZABounds` at 2000 /s,
authored 2026-08-03) is the discriminator: if ZA's surface shows the same
hole/inversion trades, the constraints are the data's, and the JC story
generalizes.

**Parked, not blocking.**

- `training_worker.py:282` should pass `Tstar_range=self.dataset.T_star_range`,
  as `ensemble/runner.py:730` already does — until then every single-seed
  `surfaces/*.csv` is generated off-manifold.
- `_discover_tests` should dedupe on `test_uri` (run 007's duplicate).
- `ParameterLayer` has no fixed-parameter mechanism; needed before `m` can be
  frozen out of the free set rather than merely bounded.
- ZA thermal-sign guard (the Level-1 fallback card at `edot_ref = 1` inverts it).
- `stress_strain.py` cites Rittel (2017) next to `beta` default 0.9 in a way that
  misreads the source — citation placement, not a numerical error.
- Sigmoid corridor not restored on Fork/Continue (two-triple tuple
  reassembly); inert while every run uses the default corridor.
- The flat prior's weight is configuration-dependent (4.5 addendum) —
  recalibrate before any coupled run leans on it.

---

## 7. Related records

- `docs/JC_PINN_WORKFLOW.md` — method, architecture, loss formulation, curriculum
- `src/dynamat/models/calibration/pinn/README.md` — API reference
- `src/dynamat/models/calibration/pinn/assessment/README.md` — window precedence
  and the reproducibility caveat for cards written before `786937d2`
- ZA runs: `ZAPINN_SS316_001` trained end-to-end through the FEA deck (MAT_065)
  as a pipeline test only — dataset predates every fix in section 4, no
  defined goal, never fitness-evaluated; deleted 2026-08-03 (user). The next
  ZA run is the data-vs-model discriminator of section 6. The `m`-term
  question applies to ZA identically, with the sign reversed — JC softens
  with T\*, ZA hardens.
