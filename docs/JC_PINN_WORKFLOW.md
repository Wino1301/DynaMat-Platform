# PINN Calibration Workflow — Concepts and Architecture

A conceptual guide to the Physics-Informed Neural Network (PINN) that calibrates constitutive flow-stress models from SHPB compression data in DynaMat Platform. The method is model-agnostic — it trains whichever model the activity selects from the constitutive registry (Johnson-Cook or Zerilli-Armstrong); this guide uses Johnson-Cook, the default, as the worked example throughout. The focus here is on *how it works* — what the network represents, what each loss term enforces, how the weights are balanced, and why the training runs as a three-phase curriculum. For step-by-step click-throughs see the wizard tooltips; for full API reference see `src/dynamat/models/calibration/pinn/README.md`; for original design rationale see `improvements/JC-PINN.md` (local design doc, not tracked in the repository).

---

## 1. The problem we're solving

The **Johnson-Cook (JC) flow-stress model** is a five-parameter constitutive law used across crash, ballistics, and high-rate forming simulations (LS-DYNA `MAT_15` / `MAT_224`, Abaqus, Autodyn):

```
σ(ε, ε̇, T*) = (A + B·ε^n) · (1 + C·ln(ε̇/ε̇₀)) · (1 − T*^m)
              └──── strain hardening ─┘   └── rate term ──┘   └ thermal softening ┘

with  T* = (T − T_ref) / (T_melt − T_ref)
```

| Parameter | Meaning | Typical units |
|---|---|---|
| `A` | Yield strength at reference conditions | MPa |
| `B` | Strain-hardening modulus | MPa |
| `n` | Strain-hardening exponent | — |
| `C` | Strain-rate sensitivity | — |
| `m` | Thermal-softening exponent | — |

**Calibrating** JC means picking the five `(A, B, n, C, m)` that best reproduce a stack of SHPB stress-strain curves spanning multiple strain rates. The classical approach is a non-linear least-squares fit (`models.calibration.fit` implements that). It works, but it has well-known limitations:

- The five parameters are **partially identifiable** — `B` and `n` trade off along a ridge in parameter space; rate-coupling between `C` and `A` is similar.
- The fit only sees points the experiment actually recorded; it can't tell you what the flow stress looks like *between* the tested strain rates without committing to the JC form everywhere.
- Quantifying uncertainty requires Hessian / bootstrap machinery bolted on after the fact.

A **Physics-Informed Neural Network** sidesteps these limitations by carrying *two* models simultaneously:

1. A flexible neural network `σ̂(ε, ε̇, T*)` that fits the data.
2. The closed-form JC equation `σ_JC(ε, ε̇, T*; A, B, n, C, m)`.

Training drives the two predictions to agree *on and off the experimental trajectories*, so the JC parameters end up explaining not just the recorded points but the whole strain-rate / temperature plane the NN has learned to extrapolate to. The NN acts as a regulariser that smooths the JC fit; the JC equation acts as a regulariser that constrains the NN to physically reasonable extrapolations.

---

## 2. Architecture overview

```
                ┌─────────────────────────┐
                │   CalibrationDataset    │
                │  (SHPB tests + bounds   │
                │   + material props)     │
                └────────────┬────────────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
              ▼                             ▼
  ┌─────────────────────┐     ┌─────────────────────────┐
  │  SeparableNetwork   │     │   ParameterLayer        │
  │  σ̂(ε, ε̇, T*)        │     │   σ_JC(ε, ε̇, T*; θ)     │
  │  weights φ          │     │   raw params δ ∈ ℝ⁵     │
  │                     │     │   θ = sigmoid-bounded   │
  └──────────┬──────────┘     └────────────┬────────────┘
             │                             │
             └──────────────┬──────────────┘
                            ▼
                  ┌──────────────────┐
                  │   Five losses    │
                  │ data / phys /    │
                  │ jc_direct /      │
                  │ phys_off / bound │
                  └─────────┬────────┘
                            ▼
                  ┌──────────────────┐
                  │ EMA normalizer + │
                  │ lambda schedule  │
                  │ (3-phase curric.)│
                  └─────────┬────────┘
                            ▼
            ┌───────────────┴───────────────┐
            ▼                               ▼
   ┌───────────────┐               ┌───────────────┐
   │  Adam on φ    │               │  SGD on δ     │
   │  (NN weights) │               │  (JC params)  │
   └───────────────┘               └───────────────┘
```

There are **two distinct learnable parameter sets**, optimised by **two distinct optimisers**:

- **`φ`** — the weights and biases of the neural network. Many parameters (~hundreds). Adam optimiser with cosine LR annealing.
- **`δ`** — exactly five real numbers, one per JC parameter. SGD by default (Adam would blow up its momentum buffers on these noisy gradients). The `δ`s never see the JC bounds directly; they're sigmoid-mapped onto the physical corridor.

### 2.1 The Separable Network

The data-driven half of the PINN is a small MLP with a deliberately constrained shape:

```
σ̂(ε, ε̇, T*) = output_act(  f_ε(ε)  ·  f_rate(ε̇)  ·  f_temp(T*)  +  δ_couple(ε, ε̇, T*)  )
                  │           │           │             │              │
                  │      three 1-D branches            │       optional coupling head
                  │      each sees its variable's      │       captures non-separable
                  │      full range across all tests   │       deviations
                  │
              softplus (default) keeps σ̂ ≥ 0
```

Why separable? Because a fully-coupled MLP fitted on SHPB data — which only covers a handful of strain rates and (effectively) a single starting temperature per test — would overfit the few sampled `(ε̇, T*)` combinations and extrapolate nonsense in between. The separable backbone forces each branch to see its variable across *all* tests, so the strain-rate dependence is learned coherently across rates, not memorised per-test.

#### Branch anchoring (`anchor_branches`, opt-in)

The multiplicative backbone has a three-way **scale gauge**: `(a·f_ε)(b·f_rate)(f_temp/ab)` is the identical network for any `a, b > 0`, so nothing pins any branch's absolute level and symmetric initialisation parks all three near the cube root of the stress scale (~10 for ~1000 MPa) — a number that invites misreading as physics. With `anchor_branches = true` the forward pass divides `f_rate` by its own value at the dataset's `edot_ref` and `f_temp` by its value at `T* = 0`:

```
σ̂ = output_act( f_ε(ε) · [f_rate(ε̇)/f_rate(ε̇_ref)] · [f_temp(T*)/f_temp(0)] + δ_couple )
```

Both factors are exactly 1.0 at their reference points — directly comparable to JC's `(1 + C·ln(ε̇/ε̇_ref))` and `(1 − T*^m)` — and the stress scale lives entirely in `f_ε`. The division is inside the autograd graph, so the gauge direction carries zero gradient by construction. Anchor metadata rides in the checkpoint payload (like `edot_ref` on the `ParameterLayer`); pre-anchoring checkpoints reload unanchored.

#### Temperature-branch freeze (`temp_freeze_epochs`, opt-in)

On adiabatic SHPB data T* is >99% explained by strain, so during the data-only phase the temperature branch is an equally cheap home for strain hardening — the T*-impersonates-strain degeneracy (SS316 campaign §4.5), which the flat-temperature prior below counteracts as a penalty. `temp_freeze_epochs = N` attacks it structurally instead: the temperature branch's final layer is zero-initialised (constant output — exactly 1.0 under anchoring) and **all its parameters are excluded from gradient updates until epoch N**, so hardening has nowhere to go but `f_ε`. After release, `f_temp` can only learn what the strain branch does not already explain. Typical values are `phase2_start` (freeze through the data-only phase) or `phase3_start` (through the physics ramp); `0` disables.

The coupling head `δ_couple` is an additive correction that lets the network learn *small* non-separable deviations (for example, rate-temperature coupling that pure JC misses). Default architecture: branch dims `(16, 16)`, coupling dims `(16, 16)`, activation `SiLU`, output activation `softplus`.

### 2.2 The JC Parameter Layer — sigmoid bounding

The five physical parameters `θ = (A, B, n, C, m)` each have a known physical range — material-specific where available (`dyn:JCBoundsIndividual` Level 2), family-defaults otherwise (Level 1). For example, for A356 aluminium: `A ∈ [80, 200] MPa`, `B ∈ [100, 400] MPa`, etc.

We do *not* train on `θ` directly. Instead, the JC layer carries five **unconstrained** parameters `δ ∈ ℝ⁵` and computes:

```
θ_k = θ_min,k  +  (θ_max,k − θ_min,k) · σ(δ_k)        for k ∈ {A, B, n, C, m}

         where σ(x) = 1 / (1 + exp(−x))  is the standard sigmoid
```

This has three useful properties:

- **The optimiser sees an unconstrained problem.** SGD on `δ` never has to bounce off a wall; gradients are always defined.
- **Physical bounds are enforced exactly.** No matter how far `δ` drifts, `θ` stays inside `[θ_min, θ_max]`.
- **`δ = 0` is a natural neutral point.** At `δ = 0`, every parameter sits at the midpoint of its corridor (`σ(0) = 0.5`). This is the default initialisation — you can also opt into random-within-bounds init (`random_jc_init=True`) for ensemble runs, or warm-start from a known fit (`init_params={"A": 130.0, ...}`).

This sigmoid mapping is also what makes **the "sigmoid corridor" `(0.10, 0.90)`** meaningful — it's the band of `σ(δ)` values inside which we trust the fit (parameters not pinned to a wall). Outside that band the bound penalty engages; the convergence check refuses to declare success.

#### Fixed parameters (`fixed_params`, opt-in)

Any subset of the constitutive parameters can be **held fixed** at a user-chosen value for the whole run — model-agnostic (names are validated against the active model's parameter set, JC's `A/B/n/C/m` or ZA's `C1..C6/m`; values against the bounds card's corridor). In the GUI it's the semicolon-separated *Fixed Parameters* field on the Constitutive Optimizer group (`A=575; m=1.0`); programmatically it's `TrainingConfig.fixed_params = {"A": 575.0}`.

The mechanism is exact, not a stiff prior: the layer's forward substitutes the stored value via `torch.where` (zero gradient to the fixed `δ` by construction) and a gradient hook on `δ` zeroes the fixed components against every other consumer, so neither the stress losses nor the bound penalty can move them. Fixed entries are also excluded from the bound penalty (a value fixed near a bound contributes no constant offset), exempt from the convergence corridor check, and excluded from the Hessian SE computation — reported with `SE = 0` and identifiability flag `"fixed"`, with the covariance/correlation computed on the free subspace. The fixed set rides in the checkpoint payload (like `edot_ref`), so `load_constitutive_model` and Fork/Continue restore it; pre-feature checkpoints reload fully trainable.

Typical uses: pinning `m` when the adiabatic data cannot identify it, or transplanting a trusted `A` from a quasi-static fit while the dynamic run calibrates the rest.

---

## 3. The five losses — what each one enforces

The training objective is a weighted sum of five terms. Each one has a **distinct gradient-flow signature** — the trainer carefully chooses which tensors to `.detach()` so that each loss only updates the parameters it should:

| Loss term | Symbol | Active in | Gradient flows to | What it enforces |
|---|---|---|---|---|
| **Data loss** | `L_data` | Phase 1+ | NN weights φ only | NN must reproduce observed stress on the experimental trajectories. The only weighted term: points outside the loading window are masked to zero, and each test is normalized by its own in-window count so tests of unequal length carry equal say. |
| **Physics loss (on-trajectory)** | `L_phys` | Phase 2+ | JC δ only (NN detached) | `σ_JC(ε, ε̇, T*; θ) ≈ σ̂(ε, ε̇, T*)` along the experimental curves. |
| **JC-direct loss** | `L_jc_direct` | Phase 2+ | JC δ only | `σ_JC` directly fits observed stress on the experimental curves — the classical NLS objective. |
| **Physics loss (off-trajectory)** | `L_phys_off` | Phase 2+ | NN φ only (JC detached) | NN must agree with `σ_JC` at random `(ε, ε̇, T*)` collocation points *outside* the experimental trajectories. |
| **Bound penalty** | `L_bound` | Phase 2+ | JC δ only | Soft wall keeping `σ(δ)` inside the sigmoid corridor — discourages parameter pinning. |

A sixth, **opt-in** term exists for datasets whose T* is reconstructed adiabatically and therefore rides along with strain:

| Loss term | Symbol | Active in | Gradient flows to | What it enforces |
|---|---|---|---|---|
| **Flat-temperature prior** | `L_temp_flat` | epoch 0+, unramped (opt-in: `lambda_temp_flat > 0`) | NN φ (temperature branch) only | `mean((f_temp(T*)/f_temp(0) − 1)²)` over a fixed T* grid — the temperature branch stays flat unless the data provides evidence. On adiabatic SHPB data T* is >99% explained by strain, so the data loss cannot decide whether shared variance belongs to `f_eps` or `f_temp`; the prior breaks that tie toward the strain branch at zero data-fit cost, preventing the T*-impersonates-strain degeneracy (run JCPINN_SS316_014's mid-curriculum `best_data` had a dead `f_eps` with `f_temp` carrying all hardening). Deliberately **outside** the EMA normalization: a satisfiable penalty renormalized to O(1) would keep full flattening pressure no matter how flat the branch already is, turning the prior into a constraint. Ratio form makes it invariant to the arbitrary scale split between branches. It never ramps because the degeneracy forms early, while the physics losses are still weak — exactly when `best_data` latches. |

### 3.1 Why both `L_phys` and `L_jc_direct`?

They look redundant — both ask JC to fit the data — but the gradient routing makes them complementary:

- **`L_jc_direct`** is a fast, direct teacher for the JC parameters. It treats the NN as if it didn't exist and minimises `||σ_JC − σ_obs||²` over the experimental points. This is *the* signal that pulls `δ` toward the right neighbourhood.
- **`L_phys`** is the indirect teacher. The NN is detached, so only `δ` gets the gradient: the JC parameters are pulled toward the surface the NN learned from the data, which has already smoothed the noise of the individual curves. The NN stays data-driven along the trajectories.
- **`L_phys_off`** is what gives the PINN its extrapolation power. Random `(ε, ε̇, T*)` collocation points inside the run's input box (§6.2) force the NN to stay JC-shaped *even where it has no data*. Because JC is detached here, only the NN gets the gradient — the JC parameters aren't blamed for the NN's extrapolation choices.

### 3.2 The bound penalty

`L_bound` is a soft-wall corridor on `σ(δ)`:

```
                  ▲  L_bound
                  │
     wall ↘       │       ↙ wall
                  │
                  │
   ──┬───────┬────┴────┬───────┬──▶  σ(δ)
     0     0.10       0.90     1.0
            └── trust band ────┘
```

Inside `[0.10, 0.90]` the penalty is zero. Outside, it grows quadratically. This:

- Discourages the optimiser from parking a parameter against a bound (e.g. `σ(δ_C) → 1`, meaning `C` is at its maximum allowed rate sensitivity).
- Defines the **healthy band** for convergence: `PINNTrainer._check_convergence` will not declare a run converged if any `σ(δ_k)` is outside this corridor.
- Is read by the **Hessian-based identifiability flag** post-training: a parameter pinned to a wall is flagged `prior_dominated` because its uncertainty is dominated by the bound rather than by the data.

Widen `sigmoid_corridor=(0.05, 0.95)` to let parameters settle nearer their bounds; narrow to `(0.20, 0.80)` for stronger midpoint bias.

---

## 4. Weight balancing — EMA normalizer + lambda schedule

The five losses live on wildly different magnitude scales. `L_data` is squared MPa, `L_bound` is dimensionless, `L_phys_off` depends on how aggressively you sample collocation points. If you just summed them with hand-tuned weights, the largest-magnitude loss would dominate every gradient step regardless of what you wanted to prioritise.

Two mechanisms work together:

### 4.1 EMA normalizer — equal magnitude

The `EMANormalizer` tracks an exponential moving average of each raw loss and divides by it:

```
L_k,norm = L_k,raw / max(EMA(L_k,raw), ε)         k ∈ {data, phys, jc_direct, phys_off, bound}
```

The EMAs update under `torch.no_grad` so they're not part of the gradient graph. After a warm-up of a few epochs, every normalised loss sits around `≈1.0` regardless of its raw magnitude. Now the *lambda schedule* can express what we actually want — which loss should matter how much, when — without fighting raw-magnitude noise.

Default smoothing: `ema_alpha = 0.05` (heavy smoothing — EMAs respond slowly so the balancer doesn't chase short-term spikes).

### 4.2 Lambda schedule — three-phase curriculum

The five normalised losses are then weighted by a lambda schedule that varies with the epoch:

```
L_total(epoch) =      1.0      · L_data,norm
                + λ_phys(ep)    · L_phys,norm
                + λ_jc(ep)      · L_jc_direct,norm
                + λ_phys_off(ep)· L_phys_off,norm
                + λ_bound(ep)   · L_bound,norm
```

`L_data` is anchored at weight 1.0 by convention — every other lambda is relative to it. The three configured lambdas (`lambda_phys`, `lambda_jc_direct`, `lambda_phys_off`, `lambda_bound`) are *target full-strength* values; the schedule ramps them up over Phase 2.

---

## 5. The three-phase curriculum

A naive "just turn on all five losses from epoch 0" recipe doesn't work: the NN starts random, so the physics losses are pulling the JC parameters toward whatever garbage `σ̂` happens to predict. The trainer instead runs a curriculum:

```
   epoch  ─────────────────────────────────────────────────────────────►
          0       phase1_epochs    phase3_start                  max_epochs
          │              │              │                              │
          │   Phase 1    │   Phase 2    │           Phase 3             │
          │  data-only   │  physics     │   full-weight + cosine LR     │
          │  warm-up     │  ramp        │   anneal on both optimisers   │
          │              │              │                              │
   L_data ████████████████████████████████████████████████████████████  always 1.0
   L_phys                ░░░ramp░░░██████████████████████████████████  → λ_phys
   L_jc                  ░░░ramp░░░██████████████████████████████████  → λ_jc
   L_phys_off            ░░░ramp░░░██████████████████████████████████  → λ_phys_off
   L_bound                          ██████████████████████████████████  switches on at full λ_bound
                                                                       
   NN LR  ●────constant────●────constant────●─cosine anneal to lr_final
   JC LR  ●────constant────●────constant────●─cosine anneal to jc_lr_final
```

### Phase 1 — Data warm-up (`epoch ∈ [0, phase1_epochs)`)

Only `L_data` is active. The NN learns to fit the observed stress, ignoring JC entirely. `δ` only drifts under the bound penalty (which is also off in Phase 1 — so `δ` essentially sits at its init values). This phase gives `σ̂` a reasonable shape *before* we let it influence the JC parameters.

**Typical setting**: `phase1_epochs = 500`. Long enough for `L_data,norm` to drop below ~0.1 of its initial value.

### Phase 2 — Physics ramp (`epoch ∈ [phase1_epochs, phase3_start)`)

`L_phys`, `L_jc_direct`, `L_phys_off`, `L_bound` ramp linearly from 0 to their full configured weights. The ramp matters: if you cliff-edge the physics losses on, the JC parameters take a huge gradient step on their first physics-active epoch and the run becomes unstable. A linear ramp over ~1500 epochs is conservative and stable.

By the end of Phase 2, all five losses are running at full weight and the EMAs have stabilised.

### Phase 3 — Cosine anneal (`epoch ∈ [phase3_start, max_epochs)`)

All lambdas constant at full strength. Both learning rates cosine-anneal toward their `_final` values (typically a factor of 10 lower than initial). This is where the run polishes the fit — the NN converges to a smooth surface, the JC parameters settle, and (if all goes well) `σ(δ_k) ∈ [0.10, 0.90]` for every `k`, the convergence check passes, and training exits early.

Default scheduling: `phase1_epochs=500`, `phase3_start=2000`, `max_epochs=5000`. For a faster demo cycle drop these to `(200, 1000, 2500)`.

#### The `best_clean` latch (automatic)

On the SS316 campaign, phase 3 is a *monotonization-by-collapse* trajectory: the full-weight physics losses clean the NN surface (rate inversions vanish) while pulling it onto the constitutive model, so `final` overshoots — clean but with the NN's own structure gone — and `best_data` predates the cleanliness (run 051). The trainer therefore probes the surface on phase-3 metrics epochs: a fixed 48-point `(ε, ε̇, T*)` mesh over the loading-window envelope must be rate-monotone at every probe strain **and** show a live rate response (≥ 2% spread at ε ≈ 0.10, rejecting the rate-flat degenerate that is trivially monotone). Among clean epochs, the lowest data loss latches into `checkpoint_best_clean.pt` — the exportable sweet spot where monotonicity has arrived but the collapse hasn't finished. The probe is one `no_grad` forward on 48 points, gated to epochs that would improve the latch; a run whose phase 3 never probes clean simply has no `best_clean` file. The probe's rules (mesh size, strain floor, monotone tolerance, spread floor and its strain) are `TrainingConfig` fields the form does not show; each run records them on its hyperparameter config (`dyn:hasCleanProbe*`, `dyn:hasCleanMonotoneTolerance`, `dyn:hasCleanMinimumRateSpread`, `dyn:hasCleanSpreadStrain`), beside the Phase-1 limit (`dyn:hasPhase1ThermalRatioLimit`).

---

## 6. Collocation — on-trajectory vs off-trajectory

"Collocation" in PINN parlance means *evaluating the physics loss at points beyond the data*. Two collocation sets matter here:

### 6.1 On-trajectory collocation

Drawn along the experimental SHPB curves, inside each test's loading window. `on_trajectory_n_points` (default `550000`) is the total for the whole calibration, split evenly across its tests: adding tests gives each one fewer points and leaves the cost of the physics loss unchanged, and a test with a longer record gets no more points than the others. These feed `L_phys` (gradient to the JC δ only — the NN is detached).

The loss is the *mean* over the points, so the count sets the cost and the coverage, not the weight of the term; `lambda_phys` sets the weight. Until 2026-12-08 the count was a ratio of each test's record length (`collocation_ratio`); saved runs were brought forward by `tools/migrations/migrate_collocation_ratio_to_count.py`.

There's a bias toward early strains: the defaults `collocation_early_strain=0.20`, `collocation_early_frac=0.50` mean 50% of a test's points are drawn from strains below 0.20, where the elastic-plastic transition is sharpest and the fit is hardest. Without this bias the optimiser tends to over-fit the post-yield plateau and under-fit the knee.

### 6.2 Off-trajectory collocation

Drawn independently per axis (uniform in ε and T*, log-uniform in ε̇) inside the run's input box. Each edge of the box comes from the in-window data unless the Input Domain settings override it, so by default the points fill the gaps between the tests and do not reach past them. `off_trajectory_n_points` (default `5000`) is the total. These feed `L_phys_off` (NN-only gradient flow — JC is detached).

This is the term that keeps the NN surface JC-shaped **between the tests**. Without it, the NN is unconstrained wherever no curve passes. To cover a range the tests did not reach, say 5000 s⁻¹ when they span 800–3000 s⁻¹, raise the box edge: that extends the JC shape there, not the evidence.

---

## 7. The elastic cap

Below yield, JC isn't valid — the material is elastic and `σ = E·ε`. Above yield, JC takes over. The platform uses a single rule everywhere it predicts stress, in both training assessment and forward solving:

```
σ_pred(ε, ε̇, T*) = min(E · max(ε, 0),  σ_model(ε, ε̇, T*))
                   └────elastic────┘   └─── JC or NN ──┘
```

The `min` rule means: stress follows the elastic line up to the point where it would intersect the JC/NN curve, then follows the constitutive prediction. There is **no fixed transition strain** (and no 0.2%-offset construction): the crossover is wherever `E·ε` first meets the head's surface — rate-dependent, since a faster curve predicts higher stress and so intersects later. This is implemented in `models.calibration.pinn._elastic.elastic_cap` and called from every consumer (`forward.solver`, `assessment.model_assessor`, `assessment.surfaces`, `ensemble.predictor`). No inline copies anywhere — one source of truth.

For the demo: this is why the predicted curves don't go to zero at `ε=0`. The first ~0.5% of strain is purely elastic and the network is allowed to be slightly off there without penalty.

#### Elastic cap in training (`elastic_cap_training`, opt-in)

By default the cap is prediction-side only: training optimizes the *uncapped* heads while assessment scores the *capped* ones. `elastic_cap_training=True` closes that gap by applying the same `min` rule inside the two data-facing losses — the NN prediction entering `L_data` and the constitutive prediction entering `L_model_direct`. Because `min` routes gradients through the selected branch only, data points below the elastic crossover stop reaching the heads: sub-yield data can no longer drag the constitutive parameters (JC is invalid below yield — its toe over-prediction biases `A`/`n`, and SS316 run 049 showed toe data collapsing `C`), while under-predicting below the elastic line is still penalized. The physics losses stay uncapped — capping both sides of an NN↔JC consistency term only blinds it below the crossover. Requires `dyn:hasElasticModulus` on the material card (training refuses to start otherwise). Note the bookkeeping consequence: loss/RMSE values and the `best_*` latches are not comparable across the flag.

---

## 8. Seed campaigns + ensembles — uncertainty without bootstraps

A single seed gives you a *point estimate* of `(A, B, n, C, m)`. Two sources of uncertainty matter:

1. **Hessian-based standard errors** — local curvature of `L_jc_direct` at the optimum gives a covariance estimate for `θ`. Computed by `assessment.uncertainty.HessianUncertainty` after the seed finishes. This catches identifiability: a flat direction in the Hessian (small eigenvalue) shows up as a huge SE, which the writer flags as `prior_dominated`.
2. **Across-seed variability** — train `N` seeds, aggregate their heads and surfaces, and inspect the interquartile range. This catches multi-modal optima the Hessian can't see.

Since 2026-08-10 the multi-seed flow is a **two-step pipeline**, replacing the earlier inline `EnsembleRunner` mode (which trained N seeds inside one run):

**Step 1 — the seed campaign** (training page: "Run Seed Campaign" + "Campaign Size"). The same configuration runs across sequential seeds — the form's seed, then +1 per member (`config.sequential_seeds`; two numbers reproduce the whole campaign) — one independent single-seed run after another. Each member is trained, assessed, and **auto-exported** into the next free `single_seed/` slot through the same validate-first gate the Export page applies. Not every seed converges to a physical surface: the SS316 campaign measured roughly 1-in-5 seeds reaching the clean basin, and the rest land in documented degenerate modes (T*-leakage, dead rate branch, sub-surface rate inversions). That verdict is computed per member by the **Surface Physicality gate** (`assessment.surface_gate` — a dense-grid generalisation of the `best_clean` probe: rate monotonicity with depth, live rate spread, `f_ε` monotone, `f_temp` softening) and recorded on each card as seven DQV measurements, headlined by `dyn:SurfaceGateMetric` (1 = pass). The campaign report (Export page's Campaign Report tab, and the Gate column in the model browser) tells you which seeds to keep; the acceptance rate itself is a reportable property of the training landscape, not something to hide.

**Step 2 — the merge** (model browser: select the passers → Build Ensemble). `ensemble_merge` reconstructs the selected exported runs and drives the aggregation unchanged; `check_mergeable` refuses degenerate members (`SurfaceGateMetric` = 0) because a median over a failed surface corrupts both the consensus and the IQR. Three DQV adequacy metrics land on the ensemble card:

| Metric | Definition | Interpretation |
|---|---|---|
| `Metric_ParamSpread` | max CV across the 5 JC parameters across seeds | identifiability of the parameter set |
| `Metric_SurfaceUncertainty` | median IQR of `σ̂` across seeds on a `(ε, ε̇)` grid | extrapolation confidence |
| `Metric_AdequacyConcordance` | fraction of seeds with `\|ρ_r\| < 0.3` | how many seeds passed the residual-correlation gate |

The ensemble's "consensus parameters" are the **median across seeds**, not the mean — median is robust to a single seed landing on a bad mode. The seed nearest to the median is the **median seed**; its Hessian SE feeds the `qudt:standardUncertainty` on the ensemble parameter card. The across-seed IQR feeds `dyn:hasEnsembleIQR`. So the consumer reading the parameter card sees *both* local-curvature uncertainty and multi-modal spread on every parameter — computed over accepted members only, which is the honest scope: the IQR quantifies within-basin spread given convergence to the physical solution, and the campaign report documents the acceptance rate separately.

---

## 9. What the run produces

Every seed writes a self-contained run directory:

```
runs/A356_seed42/
├── checkpoint_final.pt              # 11 keys: network + JC layer states, arch metadata, edot_ref
├── logs/
│   ├── epoch_metrics.csv             # per-epoch losses, lambdas, EMAs, gradient summaries
│   ├── gradient_norms.csv            # aggregate ‖∇φ L‖ + ‖∇δ L‖ per loss
│   ├── per_layer_gradient_norms.csv  # long format — one row per (epoch, sub_network, layer)
│   └── network_health.csv            # activation stats, dead-neuron rate per branch
├── assessment/
│   ├── residuals/                    # per-test fit + residual-correlation
│   ├── parameter_uncertainty.csv     # Hessian SE + identifiability flag per parameter
│   └── surfaces/                     # σ̂(ε, ε̇), σ_JC(ε, ε̇), residual surface CSVs
├── parameter_card.ttl                # dyn:JCParameterCard with the 5 QuantityValue BNodes
├── activity.ttl                      # dyn:JCCalibrationActivity (PROV-O + hyperparameter config)
└── training_card.json                # full reproducibility snapshot
```

The `parameter_card.ttl` is the artefact LS-DYNA users care about — feed it through `forward.shpb_predict` to validate against held-out tests, or export to `MAT_224` via `EnsemblePredictor` (mode-1 trajectory or mode-2 rate-indexed) and drop into a keyword deck.

### 9.1 The export snapshot — which network do the artefacts describe?

A run is many networks: `checkpoint_final.pt` is the LR-annealed endpoint, but the deliverable is often another stage (`best_clean` since the phase-3 monotone latch).  Historically the *derived* artefacts — parameter-card head values, Hessian standard errors, identifiability flags, `assessment/` CSVs, and the OOD surface CSVs — always described the **final epoch**, while the tabulated `MAT_224` surrogate followed the Page-10 checkpoint pin (`dyn:hasForwardCheckpoint`).  Runs JCPINN_SS316_058/059 shipped exactly that split: a `best_clean` surrogate beside a final-epoch card (C 0.0202 on the card, 0.0252 in the exported network).

The Export page's **Export Snapshot** selector closes the split.  Picking a stage and pressing *Rebuild Artefacts from Snapshot* re-runs the three assessors (`ModelAssessor`, `HessianUncertainty`, `SurfaceGenerator`) against that checkpoint via `assessment.snapshot.rederive_snapshot`, so every derived number in the export describes one network.  The stage is recorded as `dyn:hasExportSnapshot` on the CalibrationConfig BNode (absent = as-trained final epoch), the pre-flight blocks a card whose head disagrees with the pinned stage's checkpoint, and a confirm dialog flags a `hasForwardCheckpoint` ≠ `hasExportSnapshot` split before it ships.

Already-exported runs are retrofittable: **Load** the run in the launcher (the loader restores its dataset window), pick the stage on the Export page, Rebuild, then **Re-export (update run in place)** — the run keeps its folder, URIs, and hub slot.  The OOD Surfaces page (Page 9) has a matching snapshot combo that regenerates its four surface plots from any stage checkpoint into a session cache, and shades the plot regions outside the training-data envelope so extrapolation disagreement reads as extrapolation.

### 9.2 Ensembles build on the phase-3 clean snapshot

An ensemble's consensus is a median over its seeds' heads, so the "which network?" question applies N times over.  `EnsembleConfig.snapshot_stage` answers it once for the whole run and **defaults to `best_clean`**, not `final`: across the SS316 campaign the final-epoch head drifts off the starved-delta / NLLS consensus while the phase-3 clean latch stays on it, so a median over `best_clean` heads is the more consistent aggregate.

Each seed is trained, then re-derived from that stage before anything is written — assessment CSVs, Hessian standard errors, surface CSVs, the per-seed parameter card, and therefore the consensus median, the IQR, and all three ensemble DQV metrics.  Nothing in the export describes the final epoch unless the final epoch is what you asked for.

`best_clean` is a **latch**, though, and a seed whose phase-3 trajectory never produced a rate-monotone probe simply has no such checkpoint.  Rather than dropping that seed — which can push an ensemble under its 3-seed minimum after N full trainings — it falls back to `final` on its own.  The fallback is recorded honestly, per seed:

- `dyn:hasExportSnapshot` on each seed's own calibration activity carries its *effective* stage, while the ensemble activity carries the *requested* one;
- `ensemble_summary/adequacy_concordance.csv` gains a `snapshot` column;
- the ensemble `training_card.json` records `export_snapshot`, `snapshot_stages` and `mixed_snapshot`;
- the Export page confirms before shipping a mixed-stage ensemble, naming the seeds that fell back.

The Export page's snapshot selector works on ensembles too: Rebuild fans `rederive_snapshot` across every member folder and re-aggregates the consensus through the same `_aggregation` primitives a fresh run uses, then the export rewrites the whole card family — per-seed cards, ensemble cards, and the three `ensemble_summary/` CSVs.  For a loaded ensemble the members are found through the ensemble card's `prov:hadMember` links, which resolve into the sibling `single_seed/` slots that `_finalize_ensemble_export` allocated.

**Pre-flight note.** An ensemble root holds no `.pt` of its own, so the card-vs-checkpoint guard checks each seed folder as a complete single-seed run, compares the ensemble activity's architecture block against the first seed's checkpoint, and verifies that the ensemble card's `consensus_params` really are the median of the seed heads.  That last check is the ensemble-scale form of the 058/059 split: a consensus computed over one derivation sitting beside member cards describing another.

---

## 10. Putting it together — a reading order

If you want to actually open the code and follow what a single training step does:

1. **`models/calibration/pinn/core/training.py::PINNTrainer.train`** — the epoch loop. Pay attention to the `.detach()` calls; they're how gradients are routed.
2. **`models/calibration/pinn/core/_schedules.py`** — `get_phase`, `get_lambdas`, `get_lr`. Four short pure functions; the whole curriculum lives here.
3. **`models/calibration/pinn/core/losses.py`** — `compute_data_loss`, `compute_physics_loss`, `compute_model_direct_loss`, `compute_bound_penalty`, `compute_temp_flat_penalty`, each ~30 lines, plus `build_window_weights` — the per-test normalization that makes a long pulse and a short one carry equal say in `L_data`.
4. **`models/calibration/pinn/core/parameter_layer.py::ParameterLayer.forward`** — the constitutive equation in a few lines of torch, plus the sigmoid bounding.
5. **`models/calibration/pinn/core/network.py::SeparableNetwork.forward`** — three branches multiplied + optional coupling + output activation.

Everything else (assessment, forward solver, ensemble, TTL writers) is "what happens *after* training" — orthogonal to understanding the calibration itself.

---

## 11. Knobs worth knowing for the demo

| Knob | Default | What changing it does |
|---|---|---|
| `max_epochs` | 5000 | Total length. Smallest sensible value for a real fit is ~2500. |
| `phase1_epochs` | 500 | Data warm-up length. Shorter → JC starts learning sooner but may not have a sensible `σ̂` to chase. |
| `phase3_start` | 2000 | When the cosine LR anneal kicks in. Distance from `phase1_epochs` is the physics-ramp length. |
| `lambda_phys` | 0.3 | Strength of NN↔JC consistency. Higher → JC matters more; the NN becomes more constrained. |
| `lambda_jc_direct` | 1.0 | Strength of "JC fits the data directly". Higher → JC fit is more like a classical NLS. |
| `lambda_phys_off` | 0.3 | Off-trajectory physics. Higher → stronger extrapolation safety; lower → NN free to deviate from JC off-data. |
| `lambda_bound` | 0.1 | Soft-wall strength. Increase if parameters keep pinning to bounds. |
| `sigmoid_corridor` | `(0.10, 0.90)` | Trust band on `σ(δ)`. Widen to `(0.05, 0.95)` to let parameters approach physical bounds. |
| `on_trajectory_n_points` | 550000 | On-trajectory collocation points, total over all tests. Halving it halves the cost of `L_phys`. |
| `off_trajectory_n_points` | 5000 | Off-trajectory collocation points, total. |
| `random_jc_init` | `False` | Per-seed random init within bounds. Turn on for ensembles; leave off for single-seed reproducibility checks. |
| `seed` | `42` | Torch RNG seed. Controls both NN init and (when `random_jc_init=True`) JC init. |

For the demo: a **5-seed ensemble at `max_epochs=2500, phase1_epochs=200, phase3_start=1000`** on A356 finishes in roughly 5–10 minutes on a single RTX-class GPU and produces a parameter card with full Hessian + ensemble uncertainty.

---

## See also

- `src/dynamat/models/calibration/pinn/README.md` — full API reference for the package.
- `src/dynamat/models/calibration/pinn/core/README.md` — deeper module-by-module notes (`config`, `network`, `parameter_layer`, `losses`, `ema_normalizer`, `training`).
- `improvements/JC-PINN.md` — original design doc (local, not tracked in the repository); every decision encoded in the code is derived from there.
- `notebooks/JC-PINN/JC_PINN_Calibration.ipynb` — single-seed end-to-end walk-through.
- `notebooks/JC-PINN/JC_PINN_Ensemble.ipynb` — multi-seed wrapper.
- `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` — post-training evaluation + LS-DYNA MAT_224 export.
- `src/dynamat/models/calibration/io/README.md` — TTL + JSON output schemas (`dyn:JCParameterCard`, `dyn:JCCalibrationActivity`, ensemble variants).
