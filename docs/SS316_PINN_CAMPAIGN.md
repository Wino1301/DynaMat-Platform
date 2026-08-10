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
| 018 | 08-03 | 25 | eq-gate | 0.30 | 0.25 | 25k | 0.15 | 535 | 1420 | 0.582 | 0.0466 | 0.953 |
| 019 | 08-03 | 25 | eq-gate | 0.30 | **0.40** | 25k | 0.15 | 548 | 1397 | 0.600 | **0.0352** | 1.001 |
| 020 | 08-03 | 25 | 2e-3 | 0.30 | 0.40 | 25k | 0.15 | 577 | 1372 | 0.623 | 0.0358 | 1.002 |
| 021 | 08-03 | 25 | 2e-3 | 0.30 | 0.40 | 25k | 0.15 | 574 | 1368 | 0.619 | 0.0347 | 1.001 |
| 022 | 08-03 | 24 | 2e-3 | 0.30 | 0.40 | 25k | 0.15 | 576.6 | 1372.5 | 0.623 | 0.0358 | 1.002 |
| 023 | 08-04 | 24 | 2e-3 | 0.30 | 0.40 | 25k | 0.15 | 574.1 | 1367.5 | 0.619 | 0.0347 | 1.001 |
| 024 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 627.5 | 1507.2 | 0.738 | 0.0418 | 0.934 |
| 025 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 666.1 | 1622.5 | 0.852 | 0.0824 | 1.033 |
| 026 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 641.8 | 1596.1 | 0.805 | 0.0249 | 0.931 |
| 027 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 575.6 | 1298.6 | 0.611 | 0.0386 | 1.168 |
| 028 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 652.6 | 1518.7 | 0.818 | 0.0225 | 1.055 |
| 029 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 643.4 | 1560.5 | 0.801 | 0.0460 | 1.000 |
| 030 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 672.3 | 1792.1 | 0.921 | 0.0511 | 0.937 |
| 031 | 08-04 | 24 | 1.5e-3 | 0.30 | 0.40 | 25k | 0.15 | 578.0 | 1383.2 | 0.633 | 0.0481 | 1.032 |

Runs 024-031 are the **architecture sweep** (all knee window, gate
1.5e-3, prior **off**, resample 200/100), varying `branch_dims` x
`coupling_dims`: 024 (16,16)x(8,4), 025 (12,12)x(8,4), 026 (8,8)x(8,4),
027 (16,8)x(6,6), 028 (4,4)x(4,4), 029 (12,6)x(6,6), 030 (12,4)x(8,4),
031 (8,4)x(8,4). Exported checkpoints vary by run (best_phys /
phase3_start / best_data) — see the sweep section in §4.

Runs 019-021 are the **coupling-starvation arm**: coupling back at `(4, 4)`
(019-021), `lambda_phys_off` 0.40. 019 gated + prior 3.0; 020 knee window +
prior 1.0; 021 knee window + prior **off** (the ablation).

Runs 022-024 are the **resampling arm** — a collocation-resampling
*interval* A/B against the 500/500 the whole 018-021 block already ran at
(the never-threaded GUI fields were fixed 2026-07-29; every run since
records 500/500): on/off 200/200 (022) and 200/100 (023, 024). 022 = 020
with only the intervals changed (knee window, coupling (4, 4), prior
1.0); 023 = 022 with the prior **off**; 024 = coupling **(8, 4)**, gate
1.5e-3, prior off. Cards report **n = 24** (600k points) against 25 for
018-021.

Run 018 = the missing factorial cell (gate ON + coupling 16,16 back), with
`lambda_temp_flat` escalated to 10.0. Also `ZAPINN_SS316_001` (2026-08-03,
Zerilli-Armstrong FCC on the current dataset under 016's exact config, Level-2
`dyn:SS316_ZABounds` at 2000 /s) — see "The ZA discriminator" below. From run
018 / the ZA run onward the dataset discovers **25 tests** (a new test synced;
0035/0037 additionally skip on a missing ATR column pending reprocessing) —
n is no longer comparable to the 24-test rows above.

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
set would. The `ParameterLayer` fixed-parameter mechanism
(`TrainingConfig.fixed_params`, implemented 2026-08-04) makes that possible;
no run has exercised it yet.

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

### Saturation / dead-capacity probe (is capacity binding?)

Added 2026-08-03 for the run-022 activation question
(`run_battery.saturation_profile`). Over the **data range** (same caller
convention as the ratios), report per hidden layer: the fraction of tanh
activation samples in the flat `|out| > 0.95` regime, and the count of
**constant units** (output range < 0.05 over the sweep — dead capacity,
whether saturated-flat or zero-weight). Baselines on the starved-δ runs:

| checkpoint | eps dead/32 | rate dead/32 | temp dead/32 | coupling dead/8 |
|---|---|---|---|---|
| 019 final | 8 | 13 | 4 | 0 |
| 021 final | 2 | 18 | 11 | 0 |
| 021 best_data | **16** | 18 | 7 | 0 |

Two readings. (1) **Capacity is not binding**: healthy finals fit to
RMSE ~31 MPa while carrying spare (dead) units in every branch, and the
rate branch's ~half-dead population is consistent with its job being
nearly flat (×~1.13 over the data range). The campaign's failures are
loss-landscape/data failures, not expressiveness limits — measured, no
longer inferred. (2) The probe **doubles as a degeneracy detector**:
021's degenerate `best_data` (dead `f_eps` ×1.01) shows up as 16/32
dead strain-branch units against 2/32 at `final` — the collapsed branch
IS dead capacity. Saturation fractions run 40-55% (branches) and ~75%
(coupling L1 ~97%) everywhere: trained-tanh step features, informative
only in deltas against these baselines.

**Per-unit identity across checkpoints (2026-08-04, runs 019-024).**
Tracking *which* units are dead at each stage snapshot (phase1_end /
phase2_mid / phase3_start / best_data / best_phys / final), not just
counts, adds four facts:

- **The coupling network never has a dead unit** — 0 in every run at
  every checkpoint. δ's capacity is always fully employed, which is
  exactly why starving it is the only lever that contained it.
- **Rate-branch deaths are permanent.** The rate branch runs half-dead
  (12-23/32) at every stage of every run, and its final-dead units were
  almost all dead by phase1_end (022: 9/9 of the L1 final-dead were dead
  early). Consistent with a ~×1.1 job: capacity that dies during the
  data-only phase is never recruited back.
- **Strain-branch deaths are the degeneracy, and they recover.** In the
  prior-off runs the eps branch dies en masse during phases 1-2 (021/023:
  17-18/32; 024: 17/32; all 16 L1 units dead) while `f_temp` carries
  hardening, then the Phase-3 physics pull revives it — **all 16 L1 units
  recover by `final`** (2/32 dead, `f_eps` ×2.65). With the prior at 1.0
  (020/022) the eps branch never drops below ~26 live units. The prior's
  snapshot-protection role (4.5 addendum) is therefore visible at
  unit granularity: it prevents the mass death, not the endpoint.
- **The temp branch runs the mirror image**: fewest dead units (3-6)
  exactly while `f_temp` is degenerately carrying hardening, more (10-11)
  once physics flattens it — dead temp units at `final` are a *health*
  signature, not a defect.

`best_phys` latches at epoch 4000 = `phase1_end` in every run (raw
physics loss is smallest before the ramp) — the checkpoint is a
duplicate, carrying no selection information.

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

### "Converged at epoch K" is a latch, not a state — FIXED

`training.py` guarded `_check_convergence()` with `not converged`, so the
first pass set it and it was never re-evaluated. Run 007 latched at epoch 7601 —
10,400 epochs before the end — and `C` moved afterwards. The message was not
evidence of convergence.

`converged` is now re-evaluated on every check epoch and reports the state at
the *end* of the run; `convergence_epoch` marks where the current uninterrupted
stretch began, so the pair reads as "still converged, since epoch K", and a run
that drifts back out reports `False` / `None`.

A second, larger defect was found underneath it: **the verdict passed on absent
signal.** Both loss comparisons were wrapped in `if prev > 0`, so a term with
nothing to read was silently *skipped* rather than vetoing. Across phase 1 the
physics term is never computed (the ramp weight is 0, so `L_phys` logs a
structural `0.0`) and the constitutive parameters receive no gradient at all —
so the physics test was skipped and the parameter test compared frozen values
against themselves. The only live test was the data loss, which by the end of a
long data-only warm-up has plateaued by construction.

Every run therefore latched at its first check epoch. Three of the four runs
still on disk report convergence at epoch 4001 against `phase2_start=4000`; the
fourth at 4901. Same trivial-zero trap as the `best_phys` latch fixed in
`213d42d`, at a second site.

The check now vetoes unless the physics ramp weight was non-zero across the
whole comparison span, reading the weight rather than the loss (a `0.0` loss is
ambiguous between "inactive" and "perfectly satisfied"; the weight is not).
Recorded convergence epochs from runs before this fix should be treated as
meaningless, not merely early.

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

**Run 018 closed the last cell (gate + coupling): δ does not need the
pre-equilibrium data.** With the gate removing it entirely, δ rebuilt
essentially the same wrong-signed low-strain structure from what
survives — 77-135 MPa swings across rates at eps 0.005-0.04 (017 with
the knee data: 87-133), 147/198 exported levels inverted, ~100 MPa deep
in the low bands. The surviving food is the registration-offset
residual (below) plus per-test window-start idiosyncrasies.
**Conclusion: coupling is unsafe for MAT_224 in either window regime
until the strain-registration offset is fixed at the SHPB-processing
level** — that fix, not further training knobs, is the prerequisite for
ever using δ in a deliverable run. The same run delivered the
campaign's best data fit (RMSE_med 12.66, CCC 0.987, adequacy 3.08, no
clone, no mid-curriculum latch) — 018 is the flagship
fit/NN-independence run, not a MAT_224 source; none of its checkpoints
pass monotonicity.

**Capacity starvation (runs 019-021) contains but does not eliminate
δ's corruption — and doses the two channels separately.** The δ-swing
capacity curve at low strain: (16, 16) → 77-135 MPa, (12, 12; run 001)
→ 55-89, **(4, 4) → 8-61 gated / 17-101 knee**. Under identical
starved δ, the registration residual alone (019, gated) leaves one
61 MPa bump at eps ~ 0.02; adding the pre-equilibrium data (020, knee)
grows it to 101 MPa and pushes inversions into the [0.05, 0.10) band —
the direct measurement that the pre-equilibrium points are the larger
food source (~40 MPa of bump), with the registration offset second.
Consequences: **019-final passes every criterion above eps 0.05**
(1 inversion, 1 MPa deep; f_temp ×1.24; hole reduced to +31..+70 MPa
by p_off 0.40 + the small δ) and is the best available MAT_224
configuration with an independent NN (adequacy 1.59), *conditional on
the deferred eps >= 0.05 table floor*; 020/021's knee anchoring
(±10 MPa at low strain) is spent below that floor and does not reach
the deliverable.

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
×1.43 — δ changes the pressure balance), **and weight escalation is a dead
mechanism under δ** (018: λ = 10.0 gave ×1.42, indistinguishable from ×1.43
at 3.0; `L_temp_flat` was flat through Phase 1 and *grew* through the
physics ramp — with δ present the non-flat branch buys real data fit, so
the prior's zero-cost tie-breaking premise does not hold). The prior is a
pure-separable tool at full δ capacity.

**Under a starved δ the prior recovers a different, narrower job
(runs 020 vs 021, the clean ablation):** endpoint `f_temp` is identical
with the prior at 1.0 and with it off (×1.221 vs ×1.226 — the Phase-3
physics pull alone achieves the endpoint), but **without the prior the
mid-curriculum degeneracy returns**: 021's `best_data` (epoch 13164)
has a dead `f_eps` (×1.01) with `f_temp` ×3.29 — the 014 failure mode.
The prior's function in starved-δ configurations is protecting the
mid-curriculum snapshots that the export path prefers, not shaping the
final surface. Keep it on at any modest weight (1.0 suffices).

**Supporting checks.** The ATR reconstruction itself is sound: beta = 0.90 gives
a median rise of ~60 K, consistent with specimens being hand-warm on recovery.
The defect is leakage, not beta. And the thermal term cannot explain the
high-strain rollover either — at eps ~ 0.3, T* ~ 0.065 shaves at most ~6%, and
`m` sits mid-corridor rather than being driven to its floor, which it would be if
the rollover were thermally capturable. **The rollover is real but not thermal;
base JC cannot follow it, so the NN carries it (MAT_224) and JC smooths it
(MAT_015).**

### 4.6 `best_data` latches mid-curriculum — OPEN (six runs bitten)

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

### The ZA discriminator (2026-08-03) — the pathologies are the data's, not the model's

`ZAPINN_SS316_001` (Zerilli-Armstrong FCC, current dataset, 016's exact
config, Level-2 `dyn:SS316_ZABounds` at 2000 /s) reproduces the JC
fingerprint point-for-point under a model with the opposite thermal sign:
same `L_temp_flat` trajectory (0.015 Phase 1 → ramp bump → 0.0004), same
mid-Phase-2 `best_data` latch (epoch 9441; `f_temp` rise-and-fall ×3.55,
+1349 MPa hole overshoot, `f_eps` role-inverted), same cure at full weight
(`f_temp` ×1.07 flat, `f_edot` ×1.21 monotone — campaign-best rate branch,
0/198 exported levels inverted). **Every documented pathology is
data-driven; the JC findings generalize across constitutive families.**

Two ZA-specific results:

- **`phase3_start` (epoch 18000) is the campaign's first checkpoint
  passing every surface criterion while remaining non-clone** — fully
  monotone, low-strain NN-vs-head within +21..+51 MPa (no overshoot),
  off-manifold RMS 143 MPa (vs 19 at `final`, nearly cloned). The
  curriculum-migration sweet spot is real and sits at the Phase-3
  boundary.
- **C1/C5 sum-degeneracy confirmed in the wild**: C1 = 553 ± 4221,
  C5 = 129 ± 4221 — identical uncertainties (the two-parameter-ridge
  signature), 7-14× the corridor widths, while C2/C3/C4/m are tight. The
  identified quantity is C1 + C5 = 681.6 (the same window-conditional
  "post-knee athermal level" as JC's kneeless A ≈ 700). Predicted in the
  bounds card's comment; remedies are report-C1+C5 or pin C5 = 0 via the
  future fixed-parameter mechanism. Cosmetic for MAT_065 — every ridge
  point yields identical stress. The fixed-parameter mechanism landed
  2026-08-04 (`fixed_params={"C5": 0.0}` in the config / `C5=0` in the
  GUI field), so the pin-C5 remedy is now available. The C2↔C3 ridge
  (+1.00) is the ZA face of 4.5.

### The gated-window NLLS floor (2026-08-03) — and the C discrepancy

Unbounded JC NLLS on the equilibrium-gated window (25 tests, 281k
points): **RMSE 75.94 MPa; A = 711 ± 2, B = 1123, n = 0.782,
C = 0.0339 ± 0.0003, m = 1.91 ± 0.16** (m ran high — unidentifiable, as
always). Both PINN gated heads sit within 3-6 MPa of the floor (016-head
78.7, 018-head 81.5): the A↔B↔n ridge on kneeless data is nearly flat,
which is why the same window produced A ≈ 695 (014-016) and A = 535
(018, pulled along the ridge by δ's NN through the physics coupling).
The floor mildly favors the high-A head.

**The C discrepancy — resolved by the starvation arm.** NLLS says
0.034-0.036 on both windows; the PINN said 0.046-0.048 across eleven
configurations — but every one of those carried a full-capacity δ.
Runs 019-021 (starved δ, p_off 0.40) landed the head at **C = 0.0352 /
0.0358 / 0.0347, across both windows** — the NLLS value. The
0.046-0.048 plateau was mediated by the full-size δ/NN shape through
the physics coupling, not a property of the data. **C ≈ 0.035 is the
defensible number for MAT_015**, with the δ-mediation explanation for
the earlier plateau.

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

### The resampling arm (runs 022-024, 2026-08-04) — resampling is a null lever; δ dose-response confirmed

Question asked: does the collocation-resampling cadence change the
coupled-NN pathologies, and can a coupled run be pushed to a flat
`f_temp`? (Runs 018-021 already resampled at 500/500 — the threading fix
predates them — so this arm varies the *interval*, not on-vs-off.)

**Resampling frequency is a null lever.** 022 (= 020 with intervals
500/500 → 200/200, the only knob changed) lands on 020 to measurement
precision: head 576.6/1372.5/0.623/0.0358/1.002 vs
577/1372/0.623/0.0358/1.002, identical dead-unit sets at all six
checkpoints, δ bump 110 vs 101 MPa at eps ~0.02, `f_temp` ×1.27 vs ×1.22.
023 (prior off + resampling) reproduces 021 down to the latch epoch
(`best_data` 13172 vs 13164). The corruption is data-driven (the ZA
discriminator's conclusion), so re-drawing collocation points cannot
reach it.

**The prior-off `best_data` degeneracy reproduced — and this time it
shipped.** 023/024 latch `best_data` mid-Phase-2 (13172/13226) with the
014-signature network (`f_eps` ×1.01, `f_temp` ×2.75-2.81), and both
runs' MAT_224 exports read `hasForwardCheckpoint "best_data"` — the
shipped tables are the degenerate snapshots. 023's table inverts 23/25 +
17/25 levels below eps 0.10 (80+ MPa deep); **024's inverts at every
band** (21/25, 25/25, 50/50, 100/100; rate spread at eps 0.15
non-ordered, first inversion at 1500 /s) — the campaign's first export
that is unusable at *all* strains. The 4.6 latch guard is no longer
cosmetic: two of three runs in this arm shipped their worst network.

**Coupling capacity dose-response, second point.** 024's (8, 4) δ leaks
corruption into mid/high strain (δ swing 35 MPa at eps 0.15 at `final`
vs ~1 MPa for (4, 4)) and re-mediates the head: C 0.0418, A 627, n 0.738
— halfway back to the full-δ 0.047 plateau from the starved-δ 0.035.
With 019-021 this gives the C-vs-δ-capacity curve: (16,16) → 0.047,
(8,4) → 0.042, (4,4) → 0.035 (= NLLS). Confirms the C-resolution
mechanism and fixes (4, 4) as the ceiling for any head-bearing run.

### The architecture sweep (runs 025-031, 2026-08-04) — capacity floor found; the corruption is conserved under reallocation

Eight architectures (with 024) from (16,16)x(8,4) down to (4,4)x(4,4),
all knee window / prior off / p_off 0.40. No run passes MAT_224 criteria
at any checkpoint; what the sweep buys is structural knowledge:

**1. The capacity floor is (4,4) branches.** 028 is the first run where
width binds: `f_eps` saturates at ×1.9 (vs ×2.3-2.7 elsewhere) and goes
*non-monotone*, RMSE_med 36.4 (sweep worst). At (8,8) and above the fit
holds (29.8-33.6) — the saturation-probe verdict ("capacity not
binding") is now bracketed from below.

**2. The rate branch dies first.** At `L0 = 8` (026, 031) `f_rate`
collapses to ×1.01-1.03 and is non-monotone at several checkpoints —
the campaign's one structurally reliable branch breaks before anything
else when width shrinks. 031's low-band inversions are the sweep's only
ones *carried by `f_rate`* — a new failure mode.

**3. Endpoint `f_temp` ≈ ×1.3 is capacity-invariant.** Every final in
the sweep lands ×1.25-1.34 (mid-curriculum ×2-4.3), from 4-wide to
16-wide branches, prior off. With the window result (4.5), the
model-family result (ZA), and now capacity: nothing reachable by
configuration moves the temperature branch's endpoint.

**4. Starving branches feeds δ — the corruption is conserved.** Final
δ swings *grow* as branches shrink: 81 MPa at (16,16), 116-145 MPa at
the small/asymmetric shapes, and **130 MPa at (4,4)x(4,4)** — a (4,4)
coupling that stayed at 8-61 MPa when the branches were full-width
(019-021). δ absorbs whatever the backbone can no longer express;
capacity *ratio* governs, not coupling size alone. The starved-δ recipe
only works with full-width branches.

**5. The head decouples from the data under a degenerate backbone.**
Knee-window runs should reproduce the 017/020-023 head (A ≈ 553-577,
n ≈ 0.59-0.62, C ≈ 0.035). Only 027 (575.6/0.611) and 031 (578/0.633)
do. The rest drift to the *kneeless*-looking A 628-672 / n 0.74-0.92
with C scattered 0.0225-0.0824 (025's 0.082 is the campaign's worst) —
mediated through the coupling by mid-curriculum degenerate NN states.
**C ≈ 0.035 is not sweep-stable; the MAT_015 head must come from the
full-branch starved-δ runs, not from any branch-starved config.**

**6. Contracting branch shapes resist the mid-curriculum degeneracy.**
The three runs with `L0 >= 12` and `L1 < L0` (027: 16,8; 029: 12,6;
030: 12,4) recover `f_eps` *during Phase 2* (027 is at ×2.16 with 2/24
dead units by phase2_mid) and their data loss falls to the end —
`best_data` latches at 19820/19826/19900, effectively `final`, no latch
trap. Square or small-`L0` shapes (16,16 / 12,12 / 8,8 / 8,4 / 4,4)
die 40-70% of the eps branch through Phases 1-2 and latch degenerate
snapshots at 11.5-13.8k. First evidence that an architecture choice
(funnel shape) substitutes for the still-unimplemented latch guard —
protection the flat prior provided in the starved-δ arm.

**7. `best_phys` is a phase-1 dud, and it shipped twice.** `L_phys` is
identically 0.0 while `lambda_phys = 0`, so the latch fires trivially
and every run's `best_phys` is epoch 4000 = `phase1_end`. 025 and 027
exported their MAT_224 tables from it. 025's table is the sweep's
eye-catcher — **0/200 levels inverted, ordered +4.3% spread** — but the
decomposition shows why: the phase-1 network is the *trivial monotone
solution* (`f_eps` ×1.00 dead, `f_temp` ×2.10 carrying all hardening
along the T\*(eps) trajectory, `f_rate` ×1.05, δ 17 MPa). Monotone
because there is almost no rate structure to invert; off-trajectory it
has zero strain hardening at fixed T\* — it fails the
physically-signed-axes criterion the way run 007 did (rate-flat).
Guard: the trainer should not latch `best_phys` before the ramp, and
the export selector should not offer it.

**The coupled + flat-`f_temp` combination remains unattained — across
both the resampling arm and the architecture sweep.** Endpoint `f_temp`
is ×1.25-1.34 in all eleven runs (022-031) regardless of the prior
(1.0 / off), never monotone, and every prior-off run flags hardening
leakage at every checkpoint. 022 (prior 1.0) is the best coupled citizen — no leakage
flag at any checkpoint, healthy `f_eps` ×2.69, δ confined below eps 0.05,
clean monotonicity above eps 0.10, ordered +3.5% rate spread at 0.15 —
but 14/25 inverted levels at 30 MPa depth in [0.05, 0.10) mean it fails
even the eps >= 0.05 floor that 019 passes. **Role assignment unchanged:
019-final + floor stays the MAT_224 candidate.** Data-fit metrics
(current rule): 022 RMSE_med 28.5 / CCC 0.970 / adequacy 1.28; 023
31.0 / 0.969 / 1.11; 024 32.6 / 0.968 / 1.18.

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
| Collocation resampling cadence as a corruption lever | **tested and rejected** (022/023) | 500/500 -> 200/200 and 200/100 reproduce their twins to measurement precision; the corruption is data-driven (on-vs-off never isolated — every run since the 07-29 fix resamples) |
| Coupling (8, 4) | **tested and rejected** (024) | δ corruption spreads to all strain bands; head re-mediated (C 0.042); (4, 4) is the ceiling |
| Branch starvation / architecture sweep | **tested, closed** (025-031) | capacity floor at (4, 4) branches; starving branches *feeds* δ (corruption conserved under reallocation); endpoint `f_temp` ×1.3 capacity-invariant; head + C destabilised under degenerate backbones. One keeper: contracting shapes (`L0 >= 12 > L1`) prevent the mid-curriculum eps-branch die-off |
| `best_phys` as an export checkpoint | **rejected** (025/027 shipped it) | latches trivially at phase1_end (`L_phys` = 0 while `lambda_phys` = 0); 025's monotone table is the rate-flat trivial solution, not a deliverable. **Latch fixed 2026-08-04** (requires `lambda_phys > 0`) — future runs' best_phys is real |
| Branch anchoring (`anchor_branches`) | **implemented 2026-08-04, awaiting first run** | gauge-fixes `f_rate(edot_ref) = f_temp(0) = 1`; stress scale lives in `f_eps`; kills the ~10-per-branch cube-root gauge artifact. Opt-in, checkpoint-back-compatible |
| Temperature-branch freeze (`temp_freeze_epochs`) | **implemented 2026-08-04, awaiting first run** | `f_temp` held constant (≡ 1 anchored) for the first N epochs — hardening forced into `f_eps` structurally, no penalty; replaces the prior's snapshot-protection job and works with coupling present |
| `best_data` latch guard (phase >= 3) | **open** | **six** runs bitten (014-016, 021, 023, 024 — the last two shipped degenerate MAT_224 tables) — see 4.6 |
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
4. **Identifiability flags**: B/m still flagged; head-side. The
   `ParameterLayer` fixed-parameter mechanism landed 2026-08-04
   (`TrainingConfig.fixed_params` / GUI *Fixed Parameters* field,
   model-agnostic, full round-trip); what remains is the run that uses
   it (fix `m`, clears all — the conditional-analysis result stands).
5. **Registration-offset residual** (4.4): among equilibrated points,
   higher rate still reads lower stress below eps ~0.08. Untouched by
   everything tried; would contaminate any future attempt to learn
   low-strain rate response from data.

**Role assignment (post-024, 2026-08-04 — unchanged by the resampling
arm; see §4 "The resampling arm").** **019-final + the
eps >= 0.05 table floor = the MAT_224 candidate** (monotone above the
floor at 1 MPa tolerance, independent NN at adequacy 1.59, hole
+31..+70 contained below the floor) — conditional on the floor
decision, still deferred to the user. 016 = the pure-separable
reference (unconditionally monotone, near-clone). 018 = the flagship
fit/NN-independence run (RMSE 12.66, adequacy 3.08), never a MAT_224
source. ZA `phase3_start` = the existence proof of a monotone,
anchored, non-clone surface. MAT_015: head from the starved-δ runs
(A ~ 550-577, n ~ 0.60-0.62, **C ~ 0.035**, m ~ 1.00 — both windows
agree within the ridge width), with the C resolution above.

**Next direction (updated 2026-08-03, post-018).** The ZA discriminator
is answered — data-driven. The prerequisite for ever using coupling in
a deliverable run is the **strain-registration fix** at the
SHPB-processing level (4.4 residual; a fixed pulse-front timing error
converting to a rate-scaled strain offset — consequence of the
accumulate-from-t=0 convention). Remaining program: ensemble pass on
the final configuration for seed robustness; a run with `fixed_params`
pinning `m` for JC (C5 for ZA) to clear the flags — the mechanism
itself landed 2026-08-04.

**Parked, not blocking.**

- `training_worker.py:282` should pass `Tstar_range=self.dataset.T_star_range`,
  as `ensemble/runner.py:730` already does — until then every single-seed
  `surfaces/*.csv` is generated off-manifold.
- `_discover_tests` should dedupe on `test_uri` (run 007's duplicate).
- ~~`ParameterLayer` has no fixed-parameter mechanism~~ — implemented
  2026-08-04 (`TrainingConfig.fixed_params`, exact `torch.where`
  substitution + δ-gradient hook, excluded from bound penalty /
  convergence corridor / Hessian SE, full config→TTL→GUI round-trip);
  `m` can now be frozen out of the free set.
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

---

## 8. Clean-restart campaign, runs 001-007 (2026-08-06)

> **Run numbers restart here.** Every SS316 calibration was removed from the
> data repository in `73b04af` ("chore(calibration): remove all SS316
> calibration runs for the clean restart") and numbering began again at 001.
> Sections 1-7 above describe the **previous** numbering; "run 007" means two
> different runs depending on which section you are reading. This section is
> the clean restart, all of it single-seed, seed 42, exported at `best_clean`,
> Johnson-Cook, `m` fixed at 1.0, bounds card `dyn:SS316_JCBounds` (level 2,
> `edot_ref = 2000 /s`).

### 8.1 What changed between runs

Every run differs from its predecessor in one or two knobs, so each is a clean
A/B.

| run | n | epochs | coupling | rate box (/s) | A / B / n / C |
|---|---|---|---|---|---|
| 001 | 24 | 20000 | 4,4 | derived | 584.0 / 1459 / 0.7006 / 0.0251 |
| 002 | 22 | 20000 | 4,4 | derived | 578.2 / 1843 / 0.8290 / 0.0538 |
| 003 | 22 | 20000 | 4,4 | derived (masked) | 526.8 / 1690 / 0.6801 / 0.0658 |
| 004 | 22 | 20000 | 4,4 | 200-5000 | 565.5 / 1800 / 0.7775 / 0.0541 |
| 005 | 22 | 20000 | 4,4 | 500-5000 | 587.4 / 1580 / 0.7396 / 0.0557 |
| 006 | 22 | 20000 | **none** | 500-5000 | 644.3 / 1946 / 0.9235 / 0.0807 |
| 007 | 22 | **30000** | 4,4 | 500-5000 | 595.4 / 1624 / 0.7635 / 0.0663 |

- 001 → 002: excluded tests 0028 and 0036 (§8.2).
- 002 → 003: the input box became `w_point`-masked (`0edd3c70`), §8.3.
- 003 → 004: rate box widened to cover the 500 /s MAT_224 export.
- 004 → 005: floor raised 200 → 500; convergence check interval 100 → 1000.
- 005 → 006: coupling network removed (pure separable).
- 005 → 007: coupling kept, epochs 20000 → 30000.

Reference point throughout: an **unbounded least-squares fit** on the same
22 tests, `m` fixed, `edot_ref = 2000` — A=595.64, B=1662.34, n=0.77168,
C=0.06952, pooled RMS 43.39 MPa. This is the same construction the
`SS316_JCBounds` card cites as its own provenance.

### 8.2 Tests 0028 and 0036 are reflected-pulse outliers

Excluded from 002 onward. They are **not** a different material — same
`dyn:SS316`, same `BATCH_SS316_2025_02`, same 6.33 mm nominal diameter as
their neighbours.

Mean flow stress over eps in [0.10, 0.25], by sustained rate:

| rate /s | sigma MPa | test |
|---|---|---|
| 964.7 | 813.1 | 0030 |
| 1012.3 | 833.3 | 0032 |
| **1036.2** | **983.6** | **0036 — excluded** |
| 1053.0 | 844.5 | 0031 |
| 1077.5 | 877.3 | 0038 |
| 1159.2 | 882.1 | 0033 |

0036 carries ~120 MPa more than its own rate cohort — the signature of an
under-scaled reflected pulse, which sets strain and strain-rate while stress
comes from the transmitted bar, so a bad reflection pairs a correct stress
with a too-low rate. 0028 corroborates: it is the shallowest test in the
campaign at `eps_max = 0.077` (next shallowest 0.107, then 0.154). In run 001
the two carry `RMSE_r` 13.6 and 10.2 against a campaign norm of 4.3-5.6.

**The bounds did not need re-authoring.** Re-running the card's own unbounded
reference fit on 24 vs 22 tests, measured against the card's authored sigma:
A 0.90σ, B 0.42σ, n 0.21σ, **C 2.6σ** (0.0387 → 0.0695). Only C relocates;
every parameter stays interior. The card's authored centre C=0.062 is closer
to the 22-test value than the 24-test one.

They move B and n for a **second, independent** reason: being the two
shallowest tests, and `build_window_weights` giving every test equal loss mass
regardless of strain span, they were injecting 8.3% of the data loss into
eps < 0.11 only. That band's share of the loss drops 37.1% → 31.4% when they
leave, and the hardening law rotates about eps ≈ 0.155 — the strain where
their data ended.

### 8.3 The input box was scaled over a span nothing supervised

`PINNTrainer._set_normalization` took its bounding box from the **raw traces**
while `_prepare_data`, twelve lines above, masked by `w_point`. Every SHPB
test ramps through near-zero rate entering the loading window, so the raw
minimum is that ramp, which `_compute_norm_buffers` clamps to 1 /s.

| run | box (/s) | data share of the `f_rate` axis |
|---|---|---|
| 001 | [1.0, 4743.5] | **18.8%** |
| 002 | [1.0, 4743.5] | **18.8%** |
| 003 | [964.7, 4743.5] | 100.0% |

The branch resolved the supervised decade at a fifth of its capacity and ran
free over the rest. Run 002 is where that became visible:

- `f_rate` **non-monotonic across 383-795 /s** — 12 descending steps on a
  60-point sweep, inside the gap between the plotted floor (218 /s) and the
  data-support floor (964.7 /s). A rate-hardening factor that decreases with
  rate.
- The **anchor divisor collapsed 220x**, `a_rate` 0.5156 (001) → **0.0023**,
  deep into the softplus exponential tail. Branch anchoring pins the
  *ratios* `f_rate(edot)/f_rate(edot_ref)` and `f_temp(T*)/f_temp(0)` but not
  their raw magnitudes, so the three-way scale gauge is still free and drifted
  onto the rate branch; `f_temp` and `f_eps` absorbed the rescale.
- The coupling term degenerated into a **rate step** — −50 to −56 MPa at
  218 /s at every strain, +19 to +45 above 965 — compensating for the dip.

None of it shows in the aggregate metrics: 002 beats 001 on CCC, NRMSE, bias
and adequacy, because the defect is confined to rates the campaign never held.
It does reach the deliverable — `mat224/load_curve_500s.csv` is exported from
inside it.

Fixed in `0edd3c70`: the box is taken over in-window points, the rate edge
from the **sustained-rate envelope** (smallest per-test median in-window
`|strain rate|`, robust to the ramp), and `_prepare_data` and
`_set_normalization` now share one helper so the two boxes cannot drift apart.
Run 003 confirms: zero non-monotonic steps, `a_rate` back to 0.5764, and the
branch learned a **log-linear** law — constant +0.0052 per log step, NN/JC
ratio 0.999-1.007 even at 218 /s, which is nearly a full axis-width below its
training domain. It extrapolates cleanly because it learned the right
functional form rather than a wiggly interpolant.

The box became configurable in `c320cd11` (Input Domain form group: six
editable edges, `None` = derive; the reference rate deliberately stays on the
bounds card, since a C corridor is authored *for* a reference rate).

### 8.4 Fit quality and decomposition quality are not the same axis

| run | CCC | RMSE | NRMSE | bias | RMSE_r | adequacy |
|---|---|---|---|---|---|---|
| 001 | 0.9291 | 51.33 | 0.1057 | −14.63 | 5.083 | 0.1063 |
| 002 | 0.9443 | 51.73 | 0.0912 | −2.31 | 2.202 | 0.0510 |
| 003 | 0.9486 | 45.58 | 0.0911 | +12.09 | 2.099 | 0.0491 |
| 004 | 0.9484 | 44.51 | 0.0918 | +8.57 | 1.351 | 0.0316 |
| 005 | 0.9468 | 42.05 | 0.0877 | +4.17 | 2.519 | 0.0604 |
| 006 | 0.9367 | **36.75** | 0.0963 | +15.27 | **0.889** | **0.0250** |
| 007 | 0.9442 | 40.77 | **0.0875** | +4.75 | 1.733 | 0.0399 |

The decomposition diagnostic that matters is the **realised NN rate slope**
`d(f_rate)/d(ln edot)` measured over the data range, against the JC head's C.
They should agree; the ratio says how much rate response the coupling term is
absorbing instead of the anchored branch.

| run | box | data share | `a_rate` | NN slope | JC C | **NN/JC** |
|---|---|---|---|---|---|---|
| 001 | [1.0, 4743.5] | 18.8% | 0.5156 | 0.03706 | 0.02512 | 1.475 |
| 002 | [1.0, 4743.5] | 18.8% | 0.0023 | 0.04156 | 0.05379 | 0.773 |
| 003 | [964.7, 4743.5] | 100.0% | 0.5764 | 0.06416 | 0.06580 | **0.975** |
| 004 | [200, 5000] | 49.5% | 0.5721 | 0.03995 | 0.05412 | 0.738 |
| 005 | [500, 5000] | 69.2% | 0.4648 | 0.02924 | 0.05571 | 0.525 |
| 006 | [500, 5000] | 69.2% | 0.8324 | 0.08068 | 0.08068 | **1.000** |
| 007 | [500, 5000] | 69.2% | 0.5181 | 0.04789 | 0.06629 | 0.722 |

Run 006 is exactly 1.000 and that is **structural, not luck**: with the
coupling removed the network *is* a separable product, the same form as JC, so
`f_rate` and the C-term describe the same object. It confirms directly that in
every coupled run the coupling term is absorbing rate response that belongs in
the anchored branch. Its cost is elsewhere — worst CCC, worst bias (+15.3
MPa), and **n = 0.9235 sits at 0.898 of its corridor**, a hair under the 0.90
soft-wall threshold (`L_bound_raw` still ~0, max 7e-13, so the penalty is not
yet doing work — but there is no headroom left).

### 8.5 Widening the box buys deliverable coverage and costs convergence

| run | box | converged | drift over last 5000 epochs (A / B / n / C) | moved after the `best_clean` latch |
|---|---|---|---|---|
| 001 | derived | True | +5.5% / +8.6% / +20.1% / **−36.4%** | +1.1% / +1.7% / +3.0% / −10.4% |
| 002 | derived | True | −0.4% / +18.5% / +17.5% / −19.6% | −2.2% / +5.9% / +4.6% / −11.6% |
| 003 | derived (masked) | True | **−4.4% / +0.0% / −4.4% / +1.5%** | −2.7% / +0.9% / −2.0% / +1.9% |
| 004 | 200-5000 | True | +2.2% / **+13.4%** / +11.0% / **−17.3%** | +1.4% / +6.4% / +4.2% / −10.0% |
| 005 | 500-5000 | False | +3.9% / +0.7% / +8.2% / −9.1% | −0.0% / +0.3% / +1.2% / +3.1% |
| 006 | 500-5000 | False | −1.1% / +3.1% / +1.2% / **+42.1%** | −1.2% / +0.7% / +0.2% / +16.8% |
| 007 | 500-5000, 30k | False | +11.1% / **−21.8%** / +9.7% / +17.8% | **+19.6% / −25.2% / +14.8% / +36.5%** |

**Run 003 is the only run whose parameters settled** — all four under 4.5%
with mixed signs. It is also the only run whose box equals its data range.

Two things follow:

1. **More epochs made it worse, not better.** 007 is 005 with 30000 epochs
   instead of 20000 and it is the least stable run in the campaign: B moved
   −21.8% over its tail and **−25.2% after the export snapshot latched**. Its
   card (A=595.4, B=1624, n=0.7635, C=0.0663) is the closest of any run to the
   LS reference — A within 0.04% — but that card is a lucky snapshot of a
   moving target; the run ended at A=711.8, B=1213.8, n=0.877, C=0.0905. This
   settles the question of whether the drift is "needs more training": it is
   not. It is a slow mode with no data to pin it, and the off-trajectory
   physics loss over a data-free region is what feeds it.

2. **`converged=True` was not measuring settledness.** `_check_convergence`
   compares the mean of the last `convergence_check_interval` epochs against
   the interval before it, at `param_rel_tol = 0.005`. A parameter drifting
   steadily at ~0.3% per 100 epochs passes every check while moving 13% over
   the run. Runs 001, 002 and 004 all reported `True` while drifting 17-36% on
   C. Raising the interval to 1000 (from run 005) makes the check judge a
   2000-epoch window and it correctly declines to certify 005, 006 and 007.
   **The export has no gate against shipping an unsettled run** — a net-drift
   -over-N-epochs check at export time would have flagged 004, 006 and 007.

Inside the measured range all seven agree closely: at eps=0.21 they span
1085-1105 MPa. They diverge only where they extrapolate — 1670-1858 MPa at
eps=0.60.

### 8.6 Defects found and fixed during this campaign

| defect | status | commit |
|---|---|---|
| Input box scaled over the raw traces, not the supervised span (§8.3) | FIXED | `0edd3c70` |
| Input domain not configurable; deliverable range could not be covered | FIXED | `c320cd11` |
| Forked run showed derived defaults instead of the parent's input domain | FIXED | `71d43953` |
| A continued run truncated its **parent's** logs to bare headers | FIXED | `17cc9ad8` |
| `_check_convergence` measures local flatness, not settledness (§8.5) | OPEN | — |
| No export gate against an unsettled run (§8.5) | OPEN | — |
| `n` reaches the corridor edge under pure-separable (§8.4) | OPEN | — |

The log-truncation defect is worth stating in full because it destroys data
silently. `TrainingLogger` opens its four CSVs with mode `"w"`;
`PINNTrainer.__init__` builds one immediately; and `from_checkpoint` used to
set `output_dir = checkpoint_path.parent` — the *parent run's* folder. The GUI
worker redirected the logger afterwards, one construction too late. Continuing
from run 005 emptied all four of its logs; the data repo's "Save data changes"
(`1bf2f42`) then committed the empty versions. Recovered from LFS at the
export commit:

```
git show 68feb9e:<path> | git lfs smudge > <path>
```

Nothing else in the run folder was affected — checkpoints, cards, surfaces and
TTL were intact, which is what made it easy to miss. A sweep of the whole
calibration tree found no other truncated logs.

### 8.7 The C corridor and quasi-static data

Not a bounds problem — a model-form problem, and it will arrive with the first
quasi-static test. The largest C keeping the rate factor positive is
`1 / |ln(edot_min / edot_ref)|`:

| slowest rate | ln lever | max safe C | factor at C=0.12 | factor at C=0.066 |
|---|---|---|---|---|
| 965 /s (now) | −0.73 | 1.372 | 0.913 | 0.952 |
| 1 /s | −7.60 | 0.132 | 0.088 | 0.500 |
| 10⁻² /s | −12.21 | **0.082** | **−0.465** | 0.197 |
| 10⁻³ /s | −14.51 | **0.069** | **−0.741** | **0.045** |

- The corridor's upper bound of 0.12 admits a **negative** flow stress below
  ~10⁻² /s. It does not raise: `_RATE_FACTOR_FLOOR = 0.05`
  (`johnson_cook.py`) clamps and the run completes with a silently wrong rate
  law.
- The **currently fitted C already fails**: at 10⁻³ /s, C=0.0658 gives a rate
  factor of 0.045 — below the floor. That predicts SS316 at ~4.5% of its
  2000 /s strength.

The cause is structural: JC's rate term is linear in `ln(edot)` with a single
slope, and adding quasi-static data stretches the lever 9.7x (ln-span 1.59 →
15.37). One slope cannot serve both regimes.

Recommended handling: keep `edot_ref` dynamic, fit to dynamic data, use
quasi-static as **validation** and state the validity range explicitly. If the
gap must be spanned, re-author the corridor with `C_max < 1/ln(edot_ref/edot_min)`
and expect A and B to move, because at quasi-static rates the rate factor is
doing real work instead of hovering near 1.

**Ontology gap this exposes:** the bounds card records
`dyn:hasReferenceStrainRate` but not the rate *span* it was authored over. The
corridor's validity is a function of both and only one is recorded. A
calibrated-rate-range annotation on `dyn:JCParameterBounds`, with a loader-side
warning when a dataset extends past it, would catch this automatically — and
the Input Domain group is the natural source for those numbers.

### 8.8 Where this leaves the campaign

The trade-off is real and not resolvable by tuning:

- **Box = data range (003)** — converges, honest NN/JC agreement (0.975), but
  nothing supervises the 500 /s MAT_224 export.
- **Box widened (004/005/007)** — the export region is supervised, the run
  does not settle in 30000 epochs, and the card becomes a snapshot of a moving
  target.
- **Coupling off (006)** — perfect decomposition (NN/JC = 1.000), best
  adequacy, but `n` runs to the corridor edge and C is the worst-drifting of
  all seven.

The untried cell is **006's pure-separable architecture with 003's box** —
coupling off, rate box left at the derived envelope. It is the only
combination that could give both a settled run and NN/JC ≈ 1. If export
coverage below the data still matters after that, extrapolating the
closed-form JC head down to 500 /s is better defined than training the network
over a region it has no data for.
