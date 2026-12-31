# PINN Core

Numerical + orchestration core of the Johnson-Cook PINN calibration pipeline — separable network, differentiable JC layer, loss primitives, EMA balancer, CSV logger, curriculum schedules, and the 3-phase trainer.

## Role in the Platform

`models.calibration.pinn.core` is where every formula and every gradient-flow decision behind the PINN calibration lives.  The package owns eight modules whose interaction defines a single training run:

1. **`config.py`** — `TrainingConfig` is the dataclass single-source-of-truth for every hyperparameter the trainer reads.  Every field is also shadowed by an ontology property under `dyn:PINNHyperparameterConfig`; each property carries `gui:hasFieldName "<TrainingConfig field>"` and the writer's `CalibrationTTLWriter._load_hyperparameter_schema` resolves the mapping at write time, so a `TrainingConfig` round-trips losslessly into the calibration activity TTL.
2. **`network.py`** — `SeparableNetwork` is the data-driven half of the PINN.  Architecture: `σ̂ = output_act(f_ε(ε) · f_rate(ε̇) · f_temp(T*) + δ(ε, ε̇, T*))`.  Three 1D branches each see their variable's full range across all tests, so the separable backbone generalises well to unseen `(ε, ε̇, T*)` combinations when training data is on-trajectory only.  Optional coupling head captures non-separable deviations.  Opt-in **branch anchoring** (`anchor_branches` + `anchor_edot_ref`) gauge-fixes the backbone — `f_rate` is divided by its value at the reference rate and `f_temp` by its value at `T* = 0`, so both factors read as JC-like multipliers anchored at 1.0 and the stress scale lives in `f_ε`; anchor metadata persists through the trainer's checkpoint payload (plain attributes, like `ParameterLayer.edot_ref`), and pre-anchoring checkpoints reload unanchored.
3. **`parameter_layer.py`** — `ParameterLayer` wraps the standard JC flow-stress equation `σ_JC = (A + B·ε^n) · (1 + C·ln(ε̇/ε̇₀)) · (1 − T*^m)` in a torch module.  The 5 raw parameters δ ∈ ℝ⁵ are sigmoid-mapped onto the bounded θ corridor `θ = θ_min + (θ_max − θ_min) · σ(δ)`, so the optimizer sees an unconstrained problem while the physical parameters stay inside their loader-resolved bounds.  `ε̇₀` is `CalibrationDataset.edot_ref` — bounds-card-declared via `dyn:hasReferenceStrainRate`, default 1.0 /s.  It is deliberately **not** a per-run config field: a C corridor is authored *for* a reference rate, so the two are inseparable and must travel together on the card; the run records which card it used via `dyn:usedJCBounds` / `dyn:usedZABounds`.  `PINNTrainer` reads it once into `self.edot_ref` before building either module, so the constitutive reference rate and the `anchor_branches` gauge point cannot disagree.  Rates below `ε̇₀` are NOT clamped up — `|ε̇|` is floored at `_EDOT_FLOOR = 1e-3` for the log and the rate factor is floored at `_RATE_FACTOR_FLOOR = 0.05`, so sub-reference rates keep their lever arm on C under dynamic-convention cards (e.g. SS316 at 2000 /s).  Three init modes: **midpoint** (default — `δ=0` → `σ=0.5`); **random within bounds** (`random_init=True` → `sigmoid(δ) ~ U(0, 1)` clamped, deterministic per seed via the current torch RNG state — enables genuine per-seed init variability in ensemble runs); **warm-start** (`init_params={"A": ..., ...}` → invert the sigmoid mapping to recover δ from each physical θ value; partial dicts allowed, missing keys default to midpoint).  The trainer chooses between random and warm-start via `TrainingConfig.random_jc_init` vs the `init_params` kwarg on `PINNTrainer.__init__` (mutually exclusive).  Opt-in **fixed parameters** (`fixed_params={"A": 575.0}`, model-agnostic — `TrainingConfig.fixed_params` / GUI *Fixed Parameters* field `"A=575;m=1.0"`): the forward pass substitutes the stored value via `torch.where` and a gradient hook zeroes the fixed δ components, so no loss can move them; fixed entries are excluded from the bound penalty (`free_delta`), exempt from the convergence corridor, and reported by `assessment.uncertainty` with `SE = 0` + identifiability flag `"fixed"` (free-subspace Hessian).  The fixed set rides in the checkpoint payload (like `edot_ref`) and is reapplied on load via `set_fixed_params`; pre-feature checkpoints reload fully trainable.
4. **`losses.py`** — four pure-function loss primitives plus the weight builder that feeds the first one.  Each loss has a different gradient-flow signature that the trainer relies on to keep the NN weights φ and the JC parameters δ learning from the right signals at the right phase:

   | Loss | Gradient flows to | Active in |
   |---|---|---|
   | `compute_data_loss` | NN weights φ only | Phase 1+ |
   | `compute_physics_loss` | NN φ **and** JC params δ | Phase 2+ (lambda ramps) |
   | `compute_model_direct_loss` | JC params δ only | Phase 2+ (lambda ramps) |
   | `compute_bound_penalty` | JC params δ only | Phase 2+ (constant lambda) |

   (A fifth primitive, `compute_temp_flat_penalty` — the flat-T* prior on the `f_temp` branch — existed for the SS316 campaign's leakage experiments, runs 016–066, and was removed 2026-08-05 together with the `temp_freeze_epochs` knob: the campaign closed on branch anchoring + the clean-surface latch instead, and neither knob is part of the shipping recipe.)

   The off-trajectory variant of the physics loss is applied by the trainer with the JC tensor detached, giving NN-only gradient flow.  Loss primitives themselves are gradient-flow-agnostic; the trainer chooses what to detach.

   `build_window_weights` owns the one place the data-loss weighting is defined: `w_norm_i = w_i · w_test_k / (max(Σ_{i∈k} w_i, 1) · N_tests)`, where `w_i ∈ {0, 1}` is the loader's binary **loading-window** mask (start = first sample with `time ≥ 0`, end = last sample at or above `stress_drop_fraction · peak`, so a dip inside the pulse stays in, then the `min_stress_threshold` / `min_strain_threshold` amplitude gates) — not a taper, ramp, or Tukey window.  Dividing by each test's own in-window count is what reconciles tests of unequal length: every test's in-window points sum to `1/N_tests`, so a longer pulse buys resolution along a curve rather than influence over the fit.  The `max(·, 1)` floor stops a nearly-empty window from dividing by ~0 and dominating the campaign.  `w_test` is a **declared placeholder pinned at 1.0** — the hook is in place for a calibration-trust-card scalar, but nothing supplies one, and duration balancing is done by the normalization, not by `w_test`.  `PINNTrainer._prepare_data` calls this once and hands the result to `compute_data_loss` every epoch as a single dot product.

5. **`ema_normalizer.py`** — `EMANormalizer` divides each loss by its running EMA so the five objectives (data, phys, jc_direct, phys_off, bound) carry roughly the same magnitude regardless of their raw scale.  Without it, naturally-larger losses dominate the gradient signal even when the lambda schedule weights them down.  EMAs update under `torch.no_grad` so the running average is not part of the gradient graph.
6. **`logger.py`** — `TrainingLogger` opens four CSVs on construction (`logs/epoch_metrics.csv`, `logs/gradient_norms.csv`, `logs/per_layer_gradient_norms.csv`, `logs/network_health.csv`), creates the standard subdirectory layout (`logs/`, `assessment/residuals/`, `surfaces/`), and holds the files open until `close()` is called.  The aggregate `gradient_norms.csv` keeps wide format (one row per log-epoch); per-layer norms go to a separate long-format file (`(epoch, sub_network, layer, grad_norm)`) that scales to any `branch_dims` / `coupling_dims` shape without column-schema drift — mirrors the per-layer rows already produced for `network_health.csv`.  Pure-stdlib (`csv` + `pathlib`) — no torch dependency.
7. **`training.py`** — `PINNTrainer` wires everything together.  Two parallel optimizers (Adam on the network, SGD-default-or-Adam on the JC δ parameters) keep momentum buffers from coupling across the order-of-magnitude difference between NN and JC gradient magnitudes.  The 3-phase curriculum (`Phase 1` data warm-up → `Phase 2` physics ramp → `Phase 3` full-weight + cosine LR annealing) is driven by the schedule functions in `_schedules.py`.  The `best_phys` checkpoint latches only while `lambda_phys > 0` — a bare phase guard latched it on the trivial `L_phys = 0.0` at the Phase-2 boundary epoch, where the ramp weight is still zero.  The **`best_clean` checkpoint** captures the phase-3 sweet spot (SS316 run 051): on phase-3 metrics epochs whose data loss would improve the latch, a fixed 48-point `(ε, ε̇, T*)` probe over the loading-window envelope checks rate monotonicity plus a ≥ 2% rate spread at ε ≈ 0.10 (rejecting the trivially-monotone rate-flat degenerate, runs 025/035); the lowest data loss among clean epochs latches.  One `no_grad` forward per probe — negligible against an epoch.  Cooperative cancellation via a `threading.Event` lets the GUI worker stop a training run cleanly between epochs.  `train()` returns a `TrainingResult` dataclass that downstream consumers (`assessment`, `forward`, `io`) read.
8. **`_schedules.py`, `_grad_utils.py`** — pure-function helpers extracted from `training.py` (Tier-C F2 of the doc pass).  `_schedules` owns the per-epoch curriculum logic (`get_phase`, `get_lambdas`, `get_lr`, `get_model_lr`); `_grad_utils` owns the parameter-iterator gradient-norm helpers (`grad_norm`, `grad_max`, `per_layer_grad_norms`).  Living in their own modules makes the curriculum formula the first thing a reader looks at instead of grep'ing through the ~800-line trainer.

The `__init__.py` is a lazy-import facade matching the root PINN pattern: `TrainingConfig`, `TrainingLogger`, and the four `_schedules` functions are eagerly available (no torch needed); everything else materialises on first attribute access so callers that only need config / logger / writer plumbing can import this package without a PyTorch installation.

## Ontology Terms Used

**None directly read or written by this package.**  All ontology coupling lives in the sibling package [`models.calibration.io`](../../io/README.md), shared with `models.calibration.fit`.

Downstream serialization writes:

- `dyn:PINNHyperparameterConfig` — every field of `TrainingConfig` is mapped to a property on a `dyn:PINNHyperparameterConfig` BNode by `calibration.io.ttl_writer`; the mapping is the ontology's `gui:hasFieldName` annotations, picked up at write time.
- `dyn:JCParameter` family — final bounded θ values are emitted as `qudt:QuantityValue` BNodes (`dyn:hasParamA`, `dyn:hasParamB`, `dyn:hasParamN`, `dyn:hasParamC`, `dyn:hasParamM`).
- `dyn:AnalysisFile` — the four CSV log files produced by `TrainingLogger` (`epoch_metrics.csv`, `gradient_norms.csv`, `per_layer_gradient_norms.csv`, `network_health.csv`) plus checkpoints from `training._save_checkpoint` are referenced via `dyn:hasFilePath` triples on `dyn:AnalysisFile` individuals.
- `qudt:QuantityValue` — pattern used by every measurement output (parameter values, parameter uncertainties from `assessment.uncertainty`).

Upstream the loader resolves the JC bounds:

- `dyn:JCBoundsIndividual` (Level 1 family-defaults or Level 2 per-material override) — consumed by `ParameterLayer` as the `(min, max)` corridor; the URI itself is opaque to this package.

## Public API

Eagerly available (no torch import):

| Symbol | Kind | Purpose |
|---|---|---|
| `TrainingConfig` | dataclass | Single source of truth for every PINN hyperparameter |
| `TrainingLogger` | class | Opens + manages the four training CSV files (epoch / aggregate-grad / per-layer-grad / network-health) |
| `get_phase(epoch, config)` | function | Current curriculum phase (1, 2, or 3) for an epoch |
| `get_lambdas(epoch, phase, config)` | function | Per-epoch loss weights for the 5 objectives |
| `get_lr(epoch, phase, config)` | function | NN learning rate (cosine anneal in Phase 3) |
| `get_model_lr(epoch, phase, config)` | function | JC-parameter learning rate (independent schedule) |

Lazy-loaded on first attribute access (requires `torch`):

| Symbol | Kind | Purpose |
|---|---|---|
| `SeparableNetwork` | class | `(ε, ε̇, T*) → σ̂` separable backbone + optional coupling head |
| `ParameterLayer` | class | Differentiable JC flow stress with sigmoid-bounded δ |
| `EMANormalizer` | class | Loss-magnitude balancer across the 5 objectives |
| `PINNTrainer` | class | 3-phase curriculum orchestrator |
| `TrainingResult` | dataclass | Return value of `PINNTrainer.train()` |
| `build_window_weights` | function | Per-test normalized point weights for `compute_data_loss` |
| `compute_data_loss` | function | Window-weighted squared error (NN φ only) |
| `compute_physics_loss` | function | NN ↔ JC consistency (NN φ + JC δ) |
| `compute_model_direct_loss` | function | JC fit to data (JC δ only) |
| `compute_bound_penalty` | function | Soft-wall corridor on a sigmoid-bounded parameter tensor (takes `delta` directly) |
| `grad_norm` / `grad_max` / `per_layer_grad_norms` | functions | Parameter-iterator gradient diagnostics |

## Usage

```python
from pathlib import Path
from dynamat.ontology import OntologyManager
from dynamat.ontology.query import CalibrationExperimentLoader
from dynamat.models.calibration.pinn.core import TrainingConfig, PINNTrainer

# 1. Load the calibration dataset (resolves dyn:JCBoundsIndividual + materials)
om = OntologyManager()
dataset = CalibrationExperimentLoader(om).load("dyn:A356")

# 2. Configure + train (default: midpoint JC init)
cfg = TrainingConfig(
    max_epochs=5000, phase1_epochs=500, phase3_start=2000,
    lambda_phys=0.3, lambda_jc_direct=1.0, seed=42,
)
trainer = PINNTrainer(dataset, cfg, output_dir=Path("runs/A356_seed42"))
result = trainer.train()

# 3. Hand off to downstream consumers
print(f"Final JC: {result.jc_params}, converged={result.converged}")
# result feeds assessment.model_assessor, forward.checkpoint loading,
# io.ttl_writer.CalibrationTTLWriter(...).write(result, ...)
```

**Variants:**

```python
# Random JC init within bounds — per-seed deterministic, useful in ensembles
cfg = TrainingConfig(..., random_jc_init=True, seed=42)
trainer = PINNTrainer(dataset, cfg, output_dir=...)

# Warm-start from a literature/prior JC fit (partial dict OK)
trainer = PINNTrainer(
    dataset, cfg, output_dir=...,
    init_params={"A": 130.0, "B": 175.0, "n": 0.28, "C": 0.026, "m": 1.05},
)

# GUI-driven training with cooperative cancellation
trainer = PINNTrainer(dataset, cfg, output_dir=..., stop_event=event)
```

For multi-seed ensemble runs see `dynamat.models.calibration.pinn.ensemble.runner.EnsembleRunner` — combine with `random_jc_init=True` for genuinely independent initial conditions per seed.

**The operator authors one seed.**  `TrainingConfig.root_seed` (`dyn:hasRootSeed`, Architecture group) is the run's entropy source: a single-seed run trains on it directly, and an ensemble *spawns* its members from it via `spawn_seeds` (`numpy.random.SeedSequence`), so **one integer reproduces the whole ensemble**.  Before 2026-08-06 the members came from `secrets.randbelow` — unreproducible from any input, so a published ensemble's seeds were recorded on each member's card but could never be regenerated.  `SeedSequence` rather than `root + i` because nearby seeds can produce correlated streams in some generators, which would quietly shrink the across-seed spread the ensemble's IQR is measuring.  The slate is prefix-stable in `n`: re-running a 3-seed ensemble as 5 adds members instead of replacing them.

`TrainingConfig.seed` is what *this* trainer seeds torch and numpy with — one trainer, one seed.  For a single-seed run it mirrors `root_seed`; in an ensemble the runner stamps each member's spawned seed onto its own config copy, so a member's TTL records the seed it really ran on while every member's config records the shared root.  (`dyn:hasSeed` stays read-only and domain-free — it is the *record*, and because it never rendered on the form the old `_get("hasSeed", 42)` silently pinned every single-seed run to 42.)

`ensemble_enabled` / `ensemble_size` also live here rather than on the wizard page.  A single trainer ignores both — they describe the run that owns it — but this dataclass is what the hyperparameter TTL is written from and read back into, so keeping them on widgets meant the ensemble shape never round-tripped and the run-folder loader had to re-derive the member count by counting seed directories.  Putting `dyn:hasEnsembleEnabled` in the ontology is also what lets `gui:calibration_c001` hide the member count in single-seed mode: a `gui:constraint` trigger has to be a field the form builder created.

## Dependencies

**Upstream** (imports from):
- `torch`, `torch.nn`, `torch.optim` — model definitions, optimizers, autograd.
- `numpy` — collocation sampling, data prep tensors.
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — passed in by the caller; the trainer reads `.tests`, `.jc_bounds`, `.edot_ref`.

**Downstream** (imported by):
- `dynamat.models.calibration.pinn.__init__` — re-exports `TrainingConfig` + `TrainingLogger` (eager) and the torch-dependent symbols (lazy).
- `dynamat.models.calibration.pinn.assessment.model_assessor` — consumes `TrainingResult.network` + `TrainingResult.parameter_layer` to compute residuals.
- `dynamat.models.calibration.pinn.assessment.uncertainty` — differentiates `ParameterLayer` w.r.t. δ for Hessian-based SE.
- `dynamat.models.calibration.pinn.assessment.surfaces` — uses `SeparableNetwork` activation-stat hooks for diagnostic surface CSVs.
- `dynamat.models.calibration.pinn.forward.checkpoint` — reconstructs `SeparableNetwork` + `ParameterLayer` from a `.pt` file; uses `TrainingConfig` architecture defaults when the checkpoint omits arch fields.
- `dynamat.models.calibration.pinn.forward.solver` — uses the loaded network inside the scipy ODE RHS.
- `dynamat.models.calibration.pinn.ensemble.runner` — instantiates `PINNTrainer` per seed; uses `TrainingConfig` + the `on_seed_start` callback for cancellation.
- `dynamat.models.calibration.pinn.ensemble.predictor` — uses `TrainingConfig` to materialise per-seed networks for pointwise-median forward prediction.
- `dynamat.models.calibration.io.ttl_writer` — serializes `TrainingConfig` + `TrainingResult.jc_params` to TTL.
- `dynamat.models.calibration.io.json_writer` — serializes the same data into the training-card JSON.
- `dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker` — GUI worker driving the trainer with a `threading.Event` + `on_seed_start` callback.

## Notes / Gotchas

- **Lazy imports mirror the PINN root facade.**  Only `TrainingConfig`, `TrainingLogger`, and the four `_schedules` functions are eagerly importable from `dynamat.models.calibration.pinn.core`.  Everything else materialises on first attribute access via `__getattr__` so callers that only need config / logger plumbing (the TTL / JSON writers, the ensemble bootstrap before torch is initialised) can import this package on a torch-free Python install.  Matches the lazy pattern in `calibration/pinn/__init__.py`.
- **`lambda_data` is hardcoded to 1.0 in the trainer**, not on `TrainingConfig`.  Every other lambda is scaled relative to it via `_schedules.get_lambdas`.  Treat this as the convention rather than a constraint to relax — most of the lambda-ramp logic assumes the data loss anchors the scale.
- **Two separate optimizers by design.**  `opt_nn = Adam(network.parameters())` + `opt_jc = SGD(parameter_layer.parameters())` (default `jc_optimizer="sgd"`).  NN and JC gradients differ by orders of magnitude and the noisy collocation gradients on JC δ would explode Adam's moment buffers — SGD with no momentum (default) is the safe choice.  Switch to Adam via `cfg.jc_optimizer="adam"` only when investigating; SGD is the production default.
- **Both collocation sets are totals (2026-12-08).**  `on_trajectory_n_points` is split evenly across the tests with a usable window and `off_trajectory_n_points` fills the input box, so neither grows with the campaign or with a test's record length.  `L_phys` and `L_phys_off` are means over their points: the counts set cost and coverage, the lambdas set the weight.  The on-trajectory budget used to be `collocation_ratio`, a multiple of each test's record length (550,000 points on 22 tests, 650,000 on 26).  Nothing converts it on load; runs saved before the change were rewritten by `tools/migrations/migrate_collocation_ratio_to_count.py`, and with equal record lengths a migrated run draws the same points from the same seed.
- **Two off-trajectory forms (2026-12-10).**  `off_trajectory_form="value"` (GUI *Model Shape Matching*; the default and every earlier run) makes the NN equal the model's stress at each off-trajectory point.  `"scaling"` (*Model Rate Matching (w Temperature Scaling)*) draws `off_trajectory_n_points // 2` pairs that share a strain and asks the NN's log-stress difference across each pair to equal the model's (`losses.compute_scaling_loss`); a pair whose strain lies outside the data's pooled in-window strain range has its second member at that range's nearest edge, with the same rate and T* (`PINNTrainer._draw_scaling_pairs`).  Only ratios enter, so the data keep the NN's stress level and strain shape while the model sets its rate and temperature scaling; for JC at a shared strain only C and m remain.  Why: the running-average normaliser divides each loss by its own EMA, so the value form's pull per MPa² grows without limit as the NN nears the model, and the NN ends on its head wherever the data disagree (Al7075-T6 campaign 5 and pilot Arm 1, 2026-12-10).  `RMSE_PHYS_OFF` is the NN-to-model stress gap in MPa under both forms; under the scaling form `L_phys_off_raw` holds the dimensionless scaling loss (`100·sqrt` = RMS scaling error in %).  The value-form draw is unchanged, so existing configurations reproduce draw for draw.
- **Cooperative cancellation only.**  The trainer polls `self.stop_event.is_set()` at the top of each epoch.  If a single epoch is long (large `on_trajectory_n_points`, large batch), cancellation latency is that one epoch.  Backed by `threading.Event` (Tier-C C of the doc pass) — no more GUI-side monkey-patches.
- **`on_seed_start` callback (ensemble path).**  The ensemble runner injects an `on_seed_start(seed_idx)` hook before each per-seed trainer is constructed.  Replaces the previous `instrumented_run_seed` monkey-patch.  Internal to `EnsembleRunner.run`; trainer users never see it.
- **`epoch_metrics.csv` carries every metric the trainer emits, including the Phase-2-onward off-trajectory and soft-wall columns.**  `lambda_phys_off`, `lambda_bound`, `EMA_phys_off`, `EMA_bound`, `L_phys_off_{raw,norm}`, `L_bound_{raw,norm}`, `RMSE_PHYS_OFF` are all present in `EPOCH_COLS` and reach disk every log epoch.  Phase 1 rows carry `0.0` for those columns (the trainer initialises the underlying loss tensors to zero before the lambda ramps activate); consumers should filter on `phase >= 2` rather than treating zero values as missing.
- **Per-layer gradient norms use long format (`per_layer_gradient_norms.csv`).**  One row per `(epoch, sub_network, layer)` triple — schema scales to any `branch_dims` / `coupling_dims` shape without column drift.  `gradient_norms.csv` keeps the wide-format aggregate columns only (`grad_phi_total`, `grad_delta_total`, per-loss diagnostics).
- **Adding a new `TrainingConfig` field requires two updates.**  The dataclass + the ontology TTL (declare the `dyn:has*` property under `dyn:PINNHyperparameterConfig` with `gui:hasFieldName "<TrainingConfig field>"` and an `rdfs:range` of the appropriate XSD type, plus the matching SHACL shape entry).  The writer reads both from the ontology at write time — no code edit unless the new field needs non-default value coercion, in which case add a `_CONVERTER_OVERRIDES` entry in `calibration.io.ttl_writer.py` keyed by ontology property local name.
- **`sigmoid_corridor` is the single source of truth for "where δ should live."**  Same `(low, high)` tuple feeds both `compute_bound_penalty` (penalty activates outside the corridor) and `PINNTrainer._check_convergence` (convergence refused outside the corridor).  Default `(0.10, 0.90)`; widen toward `(0.05, 0.95)` if you want the optimiser to settle nearer physical bounds, narrow toward `(0.20, 0.80)` for a more aggressive midpoint bias.
- **Three JC init modes** (selected at `ParameterLayer.__init__` / `PINNTrainer.__init__`): midpoint (default — `δ=0`), random within bounds (`cfg.random_jc_init=True`, per-seed deterministic via the trainer's `torch.manual_seed`), or warm-start (`init_params={"A": ..., ...}` kwarg on `PINNTrainer`; partial dicts allowed, missing keys fall back to midpoint).  Random init + warm-start are mutually exclusive — passing both raises `ValueError`.  All three modes preserve the legacy default behaviour when neither opt-in is requested.
- **`compute_bound_penalty(delta, ...)` takes a tensor, not the JC layer.**  Generic sigmoid-bounded parameter penalty — the trainer threads `self.parameter_layer.delta` in, but the loss primitive doesn't depend on the layer class.  Symmetric with the other three loss primitives (all take plain tensors).
- **Checkpoints store epoch + arch metadata but no optimizer state.**  `_save_checkpoint(tag, epoch)` writes `network_state`, `jc_layer_state`, `jc_params`, `sigmoid_values`, `tag`, `epoch`, `activation`, `output_activation`, `branch_dims`, `coupling_dims`, `edot_ref` — eleven keys total.  No resume-from-checkpoint path exists; the Evaluation notebook reads `jc_params`, `sigmoid_values`, and `epoch` to build a `TrainingResult` stub.
- **The normalization box is public in both directions.**  `SeparableNetwork.set_normalization(eps_range, edot_range, Tstar_range)` stores the box; `get_normalization()` returns it in the same units.  `PINNTrainer._input_box()` is the single source: **in-window points only** (`w_point > 0`), rate axis from the sustained-rate envelope (`_sustained_rate_box`), every edge overridable.  `_prepare_data` gives the off-trajectory collocation sampler the *same* box, so each branch spends its whole `[0, 1]` axis on a region some loss term supervises — a branch scaled over a span the physics loss does not cover is the run-002 defect.  Six `TrainingConfig` fields pin edges: `eps_box_min` / `eps_box_max`, `rate_box_min` / `rate_box_max`, `tstar_box_min` / `tstar_box_max` (`None` = derive that edge).  An override may sit **outside** the campaign envelope deliberately: widening an edge extends off-trajectory physics supervision past the data, which is what a run needs when its deliverable is read outside its own support (run 002 exports a MAT_224 curve at 500 /s from a campaign whose slowest sustained rate is 964.7 /s).  Widening `tstar_box_max` conditions `f_temp` beyond the adiabatic sliver a room-temperature campaign reaches, but creates no thermal information — `m` is still identified only over the data.  Before 2026-08-06 the box came from the raw traces, whose rate minimum is the ramp-through-zero and clamps to 1 /s; that parked the SS316 campaign in the top 19-25% of the `f_rate` axis and is what let run 002's rate factor go non-monotonic across 383-795 /s while its anchor divisor collapsed 220× against run 001.  Read it back through the getter rather than the `_input_min` / `_input_range` buffers — the rate axis is held in `ln` space, so the raw buffer values are not the box that went in.  The getter reports the *effective* box after `_compute_norm_buffers` clamps: a rate floor below `1.0` reads back as `1.0`, and a zero-width axis reads back with its `1e-8` range floor.  For a network restored by `load_constitutive_model` this is the training domain recovered from the checkpoint, which is what `notebooks/JC-PINN/surface_explorer.ipynb` sweeps so its figures never extrapolate past the range the branches were scaled against.  Both the getter and `forward` raise `RuntimeError` when normalization was never set.
- **Default architecture matches the canonical calibration notebook.**  `branch_dims=(16, 16)`, `coupling_dims=(16, 16)`, `activation="silu"`, `output_activation="softplus"`.  Direct construction of `SeparableNetwork()` (e.g., in a unit test) produces an arch identical to `TrainingConfig()`-driven trainer construction; `EMANormalizer()` defaults to `n_losses=5` matching the trainer's 5-loss schedule.
- **Loss primitives are gradient-flow-agnostic.**  Every loss function in `losses.py` take plain tensors and return scalars.  The trainer is the layer responsible for `tensor.detach()` calls that route gradient signals to the right parameter set — read `PINNTrainer.train` for the on-trajectory vs. off-trajectory detach pattern.
- **Pure-function schedule extraction (Tier-C F2).**  `training._get_phase` / `_get_lambdas` / `_get_lr` / `_get_model_lr` are now 2-line delegators to `_schedules.get_*`.  Sweep / ensemble research that wants alternative schedules can swap `_schedules` for an experimental variant without subclassing the trainer.
- **Deeper trainer refactor is deferred.**  `PINNTrainer._prepare_data` produces 12+ instance attributes consumed by the train loop and collocation samplers — mixed concerns by design (training is fundamentally stateful pipeline code).  F3 / F4 in the doc pass plan propose extracting data prep + collocation + diagnostics into separate modules; flagged only — changes the data-layout contract and warrants its own validation pass.

## See Also

- `src/dynamat/models/calibration/pinn/__init__.py` — package facade re-exporting the user-facing classes from this subpackage (eager: config + logger; lazy: everything torch-dependent).
- `src/dynamat/models/calibration/pinn/assessment/` — consumes `TrainingResult` for residuals, Hessian SE, surface CSVs.
- `src/dynamat/models/calibration/pinn/forward/` — reconstructs trained models from checkpoints; runs the constitutive + SHPB ODEs.
- `src/dynamat/models/calibration/pinn/ensemble/` — multi-seed wrapper + pointwise-median predictor.
- `src/dynamat/models/calibration/io/` — TTL + JSON + ensemble TTL writers (the ontology-coupled layer above `core`).
- `improvements/JC-PINN.md` — design doc; the curriculum, loss formulation, and architectural choices encoded here are derived from there.
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-file commit log for the PINN doc pass this README is part of.
