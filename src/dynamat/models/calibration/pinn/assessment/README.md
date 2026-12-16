# PINN Assessment

Post-training diagnostics for a trained PINN model: per-test fit quality + JC adequacy, Hessian-based parameter SE + identifiability, and constitutive surface CSVs.

## Role in the Platform

`models.calibration.pinn.assessment` is the diagnostic layer that turns a trained `SeparableNetwork` + `ParameterLayer` into the numerical artefacts a downstream consumer needs — TTL writers attaching `dqv:QualityMeasurement` and `qudt:standardUncertainty` triples, GUI summary tables, plotting notebooks, and ensemble aggregators.  Three independent classes with no inter-dependency:

1. **`model_assessor.py`** — `ModelAssessor.assess()` iterates every test in the dataset, computes 9 numeric metrics (RMSE, NRMSE, Lin's CCC, mean bias, max absolute error, lag-1 residual autocorrelation ρ_e, JC-adequacy residual RMSE_r, adequacy_ratio = RMSE_r/RMSE, lag-1 adequacy autocorrelation ρ_r), and writes them as `assessment/per_test_metrics.csv` (one row per test) plus an aggregate median ± IQR table at `assessment/material_summary.csv`.  Per-test residual time series go to `assessment/residuals/{test_id}_residual.csv` for diagnostic plotting.  The dataset's validation tests (held out of training) are scored by the same per-test code (`_assess_test`) and aggregated apart: `validation_per_test` / `validation_summary` / `validation_per_test_arrays` on the result, `assessment/validation_per_test_metrics.csv` + `validation_summary.csv` on disk (H34).  Reduces over `TestData.assessment_mask`: the **training window** (`w_point > 0`), falling back to all points only when that is empty.  The models are evaluated on that window and nowhere else — the four model-derived columns (`sigma_nn`, `sigma_model`, `residual_data`, `residual_adequacy`) are **NaN outside it**, in both the CSV and the in-memory `per_test_arrays` bundle, while the measured columns and `in_window` stay finite on every row.

2. **`uncertainty.py`** — `HessianUncertainty.compute()` builds the Gauss-Newton Hessian `H_GN = (2/N) · Jᵀ J` of the profile loss w.r.t. the unbounded δ parameters, ridge-regularises with `RIDGE_RCOND · λ_max`, inverts to a covariance matrix, maps δ-space SE to θ-space via the sigmoid chain rule, and reports the 5×5 correlation matrix.  When the caller supplies `cluster_ids` (via `build_cluster_inputs`), the **reported** SE + covariance are instead the cluster-robust sandwich over tests — see *Cluster-robust standard errors* under Notes; the curvature pair stays available as `standard_errors_curvature` / `covariance_matrix_curvature`.  An `identifiability_flag_m` (`"identified"`/`"prior_dominated"`/`"unidentifiable"`) summarises whether the thermal exponent `m` is data-constrained.  Always runs on CPU in float64 — CUDA float32 autograd through `torch.pow(x, n)` with small `x` produces NaN in the second backward pass because `d²(x^n)/dn² = x^n · ln(x)²` diverges at `x = 0`.

3. **`surfaces.py`** — `SurfaceGenerator.generate_all()` writes four grid-based surface CSVs (σ vs ε at fixed rates, σ vs ε̇ at fixed strains, NN-vs-JC residual surface at T*=0, ∂σ/∂{ε, ε̇, T*} sensitivity along the strain axis) plus a `surface_domain.json` sidecar. The σ-vs-ε rate slices sit on a 500 /s lattice (`binned_rates`), the same one the MAT_224 export sweeps, binned over the campaign's sustained span with the low edge rounded down and the high edge up — so the first and last slice are extrapolations by construction. The sidecar records which checkpoint stage the CSVs describe plus three spans per axis: the network's input `box`, the campaign's `support`, and their `supported` intersection, which is what consumers mark against. Without it a reader holding only the CSVs cannot say which slices were extrapolated, and a run reopened without its dataset loses the distinction silently.  Every grid method is vectorised: single forward pass for σ surfaces; O(2) backward passes total for the sensitivity surface via batched `grad(σ.sum(), [eps, edot, Tstar])` — pointwise correct because both `SeparableNetwork` and `ParameterLayer` are elementwise-in-batch.

Two further modules are function-level rather than class-level and back the wizard's **per-run diagnostic battery** — the checks that answer "what did this run actually learn", as opposed to "how well does it fit".  Both are pure: they take a loaded network (or a CSV path) and return plain dicts, with no file writing and no Qt.  The rationale for every number is recorded in `docs/SS316_PINN_CAMPAIGN.md` §3-4, which is where the failure modes they detect were first diagnosed.

4. **`run_battery.py`** — decomposes `sigma = out_act(f_eps · f_rate · f_temp + delta)` and reports on the pieces.  Torch-dependent.

5. **`latch.py`** — reads `logs/epoch_metrics.csv` and answers where in the curriculum each checkpoint stage was taken.  Torch-free; the only stdlib-plus-nothing module in the package.

All three assessor classes accept an optional `elastic_modulus: float | None` (MPa); when provided, σ values are capped at `E · max(ε, 0)` so post-yield diagnostics don't get contaminated by sub-elastic NN over-predictions.  `SurfaceGenerator.generate_sensitivity` deliberately skips the cap — the cap is a `min()` operator on σ, not on its derivative.

The Hessian SE diagnostic threads `TrainingConfig.sigmoid_corridor` through `compute(..., sigmoid_corridor=cfg.sigmoid_corridor)` so the `prior_dominated` flag uses the same `(low, high)` band as the trainer's convergence-healthy check.  Default `(0.10, 0.90)` matches the trainer default; widening / narrowing both is a single-knob operation.

## Ontology Terms Used

**None directly read or written by this package.**  Outputs feed three downstream consumers:

- **`calibration.io.ttl_writer.CalibrationTTLWriter`** consumes `ModelAssessor.assess()` and `HessianUncertainty.compute()` results to populate the calibration activity + parameter card.  Per-parameter SE values become `qudt:standardUncertainty` literals on each JC `qudt:QuantityValue` BNode (5 parameters: A, B, n, C, m).  `identifiability_flag_m` becomes a `dyn:hasIdentifiabilityFlag_M` literal on the `dyn:JCParameterCard`.  Per-test fit metrics may become `dqv:QualityMeasurement` BNodes on the card (under future DQV expansion — `improvements/project_jcpinn_ontology_audit.md`).
- **`calibration.io.json_writer.TrainingCardWriter`** serialises the same dicts to JSON for non-RDF tools.
- **`calibration.io.ttl_writer` + `calibration.io.ensemble_writer`** register CSV outputs (`per_test_metrics.csv`, `material_summary.csv`, `surfaces/*.csv`, `assessment/residuals/*.csv`) as `dyn:AnalysisFile` individuals via `dyn:hasFilePath`.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `ModelAssessor` | class | Per-test fit-quality + JC-adequacy metrics + aggregates |
| `TestMetrics` | TypedDict | Shape of one row in `per_test_metrics.csv` (4 identifiers + 9 numeric metrics); `validation_per_test_metrics.csv` has the same rows |
| `AssessmentResult` | TypedDict | Shape of `ModelAssessor.assess()` return: `{per_test: list[TestMetrics], summary: dict, per_test_arrays: dict}` |
| `EnsembleAssessor` | class | Cross-seed aggregator — takes N per-seed `AssessmentResult` dicts and produces median + IQR per metric per test plus a test-balanced summary median.  No torch; pure data aggregation. |
| `EnsembleTestMetrics` | TypedDict | Per-test row in the ensemble result — same identifier fields as `TestMetrics` plus `{field}_median` / `{field}_iqr` companions for each numeric metric. |
| `EnsembleAssessmentResult` | TypedDict | Shape of `EnsembleAssessor.assess()` return: `{per_test, summary, per_test_arrays}` where `per_test_arrays` is two-deep keyed by `(test_id, seed_idx)` so the GUI's Residual Overlay page (Page 6) can overlay all N seeds for a picked test; plus `validation_per_test` / `validation_summary` / `validation_per_test_arrays`, the seeds' held-out rows aggregated by the same rule over the tests *every* seed held out (a test one member trained on does not validate the ensemble; `None` summary when no test is held out by all). |
| `HessianUncertainty` | class | Cluster-robust (or Gauss-Newton curvature) SE + covariance + correlation + `m` identifiability flag |
| `build_cluster_inputs` | function | Concatenated loading-window `(eps, edot, Tstar, sigma, cluster_ids)` for a dataset — the one place the per-test cluster ids are built, so they cannot drift out of alignment with the data |
| `UncertaintyResult` | TypedDict | Shape of `HessianUncertainty.compute()` return; same keys present in both success and failure paths |
| `SurfaceGenerator` | class | Four grid-based constitutive-surface CSV writers + the `surface_domain.json` sidecar |
| `EnsembleSurfaceGenerator` | class | Same files, ensemble semantics: `sigma_nn_*` = pointwise median across member networks, analytic columns = the consensus parameter vector (`model.stress_np`, no NN), residual = their difference; sidecar `box` is the member intersection and carries an `ensemble_size` marker. Consumed by the ensemble merge (writes `surfaces/` at the ensemble root) and the OOD Surfaces page's Ensemble-row recompute |
| `binned_rates` | function | Rate slices on a 500 /s lattice covering a span, low edge floored and high edge ceiled — the MAT_224 sweep's rule, shared so the σ-vs-ε tab and the tabulated deliverable name the same rates |
| `SNAPSHOT_STAGES` | tuple | Stage tags a run may checkpoint, mirroring the SHACL `sh:in` list of `dyn:hasExportSnapshot` and `run_battery.CHECKPOINT_FILENAMES` — the three registries move together (pinned by a parity test) |
| `available_snapshot_stages` | function | Stage tags whose `checkpoint_<stage>.pt` exists in a run folder (bare or run-prefixed names) |
| `SnapshotBundle` | dataclass | Everything `rederive_snapshot` re-derives from one stage: network + head + `jc_params` + assessment + uncertainty, shaped to substitute one-for-one into the wizard state |
| `rederive_snapshot` | function | Re-runs `ModelAssessor` + `HessianUncertainty` + `SurfaceGenerator` against a stage checkpoint, rewriting `assessment/` + `surfaces/` CSVs in place — the engine behind the Export page's snapshot selector and the retrofit path for runs (058/059) that shipped a `best_clean` surrogate beside final-epoch cards |
| `evaluate_surface_gate` | function | Physics acceptance gate on a trained network: dense-grid generalisation of the trainer's `best_clean` probe.  Fifteen gated criteria in four families — **magnitude**: inversion count, rate spread, δ dominance; **branch shape**: `f_eps` monotone, `f_rate` fall, `f_temp` endpoint direction, `f_temp` rebound; **coupling shape and attribution**: δ nonlinearity, δ rate-ordering, δ strain reversal, δ band crossings, δ knee share (δ's travel below ε = 0.01, swept from the window's own start), and the backbone's share of the rate response and of the hardening; **head fit**: the analytic head may sit more than 10% of the median observed stress off the data in at most half the tests, the one criterion that reads the card (the head the assessor passes in) rather than the NN surface — plus inversion depth, δ swing, the signed head bias and four forward-solver readings report-only (`solver_*`: each test re-solved from rest at its own mean rate, as the Forward Predictions page does — median RMSE, fast-quartile RMSE over the rest's, and the rate trend of the signed miss in an early and a late strain band; added 2026-12-14).  δ's rate ordering, strain reversal and band crossings are not judged on a coupling peaking at or below 1% of median stress (knee share drops the columns travelling less than that): each is normalised by δ's own size, so a numerically flat coupling would have its noise judged as shape.  Called by `ModelAssessor.assess()`, which folds the result into the summary under `surface_`-prefixed keys; the DQV writers emit them as the twenty-three `dyn:Surface*Metric` measurements the ensemble merge screens members by.  The assessor adds a twenty-fourth, report-only, from outside the gate: `surface_phase1_thermal_ratio` (`dyn:SurfacePhase1ThermalRatioMetric`), the temperature branch's rise over the T* box on the run's own `phase1_end` checkpoint.  Above the trainer's `PHASE1_THERMAL_RATIO_LIMIT` (3.0) a run almost always ends with δ carrying the stress; a campaign with "Discard Gate Failures" on stops such members at the end of Phase 1 (added 2026-12-15).  Thresholds import from the trainer's `_CLEAN_*` constants so latch and gate cannot disagree on what "clean" means.  Deliberately uncapped (no elastic cap) — it certifies the same surface the latch probed; the head-fit span starts at ε = 0.02, where the cap would not bind anyway.  The rate mesh spans the run's own trained rate box (from the checkpoint). |
| `profile_individual_uri(name, version)` / `profile_from_individual_uri(uri)` | function | The surface profile's individual (`dyn:JCSurfaceProfile_2026_08_14`) from its name and version, and back; the writers link it as `dyn:usedSurfaceProfile`, the run-folder loader reads it off a card |
| `SurfaceGateResult` | TypedDict | The twenty-three gate values, all `float` (booleans as 1.0/0.0 for the float-typed DQV pipeline) |
| `run_battery` | module | Per-run diagnostic battery over a loaded network (see below) |
| `latch` | module | `epoch_metrics.csv` reader: phase-boundary trajectory + checkpoint latch report (see below) |

### `run_battery` functions

| Symbol | Purpose |
|---|---|
| `evaluate_components` | Broadcasts `(eps, rate, T*)` through the network and returns all four components plus the backbone product and the activated `sigma`.  Every other function here is built on it.  `delta` is all-zero on the pure-separable path, so callers never branch on `coupling is None`. |
| `branch_profiles` | Sweeps each 1D branch over a **caller-supplied** grid and reports `max/min`, min, max, and monotonicity.  The grid is the caller's responsibility on purpose.  On runs trained before 2026-08-06 the trainer's normalization box reached down to 1 /s where no test lives, so a box sweep reported pure extrapolation — the same run-013 checkpoint reads ×21838 over the box and ×1.134 over the data range `[220, 4736]`.  `PINNTrainer._set_normalization` now scales the box over in-window points with the sustained-rate lower edge (`_sustained_rate_box`), so for runs trained after that the box and the data range nearly coincide; old checkpoints keep their stored box, and the caller-supplied grid is what makes the sweep comparable across both.  The GUI passes the dataset's own ranges and labels the box fallback "box (no dataset loaded)". |
| `delta_swings` | Coupling output across rates at each fixed strain, plus the `max - min` swing in MPa.  The three branch ratios describe only the separable part, and δ carried ±130 MPa on run 013 — 15-20% of the stress level, and where that run's rate inversions hid.  A pure-separable network returns an all-zero table with `coupling_enabled=False` rather than raising. |
| `band_monotonicity` | Per-strain-band count of levels where stress fails to rise with rate, **with the max drop below the running maximum in MPa**.  Depth is not optional: counts alone conflate a 100 MPa defect with a rounding-level one.  Curves are interpolated onto the lowest rate's strain grid, so per-rate ODE grids need not align. |
| `rate_spread` | The one-line version: stress at the lowest and highest rate for a given strain, the percentage change, and the first rate at which stress drops. |
| `counterfactual_attribution` | Names the component carrying each band's inversions.  At fixed strain `f_eps` is common to every rate curve, so an inversion can only come from `f_rate`, from `f_temp` via the per-curve T\*, or from δ.  Each is frozen at its reference-rate value in turn; whichever freeze restores monotonicity is the carrier.  Reports `"unattributed"` when no single freeze restores anything rather than picking a false carrier. |
| `hardening_attribution` | Cumulative `ln` gains of `f_eps` and `f_temp` along a fixed-rate trajectory, and a `leakage` flag when the temperature branch out-gains the strain branch below ε 0.05.  T\* is over 99% explained by strain alone on an SHPB dataset, so the temperature branch can absorb strain hardening with no penalty from the data loss — run 014's `best_data` snapshot was exactly that state. |
| `model_comparison` | Network vs the analytic parameter layer along a trajectory, with `abs_diff` in MPa. |
| `corner_probes` | The same comparison at three deliberate off-manifold corners — `(eps_max, T*_min)`, `(eps_min, T*_max)`, and the mid-mid control.  Because T\* tracks strain, every training point lies on a thin ribbon in the `(ε, T*)` plane; the corners step off it, where nothing constrains the network. |
| `checkpoint_epochs` | Stored `epoch` of each stage checkpoint in a run folder.  Degrades to `None` per stage for absent or unreadable files. |
| `resolve_run_file` | Resolves `<run_name>_<basename>` or the bare `<basename>` — finalized runs are prefix-renamed, staged temp trees are not.  Mirrors the GUI's `resolve_run_artefact` without importing the GUI package. |

### `latch` functions

| Symbol | Purpose |
|---|---|
| `read_epoch_metrics` | Parses `epoch_metrics.csv` into numeric row dicts.  Non-numeric cells are dropped rather than raising, so a key's presence means a usable number; a missing file yields `[]`. |
| `phase_start_epochs` | First logged epoch of each curriculum phase, inferred from `phase`-column transitions rather than from the training config — a loaded run reports what it ran, not what the current form says. |
| `loss_trajectory` | Without `stride`: one row per phase boundary plus the final epoch.  With `stride=N`: the whole log at `epoch % N == 0` — the trainer's own console cadence (`cfg.log_interval`) — plus every phase start and the final epoch, labelled only on those.  `log_epoch` is not gated by `log_interval` (only the flush and the console line are), so a 20k-epoch run is a 20k-row CSV and the stride is what makes it renderable.  Either way each row carries the five **raw** loss terms of `TRAJECTORY_LOSS_COLUMNS` under `losses` and the caller's `param_names` columns under `params`.  Raw because the EMA normalizer makes the `*_norm` columns scale-free and therefore incomparable across runs — and untransformed, because these are the exact columns the wizard's loss figure plots, so a rescale (the old `sqrt(L_phys_off)` in MPa) reads as an unrelated quantity beside the curves.  The direct-loss column is model-keyed on disk (`L_jc_direct_raw` / `L_za_direct_raw`) and resolved by alias.  Columns a run never logged come back `None`. |
| `latch_report` | For each of `best_data` / `best_phys` / `final`: the epoch, the phase and lambda values at that epoch, `lambda_phys` as a fraction of the run's maximum, and a `mid_curriculum` flag when the latch fell before the Phase-3 start.  That flag is the live defect signal — `best_data` bottoms mid-Phase-2 under the gated window (014 at epoch 7092, 015 at 9999, 016 at 9499), so the snapshot the export path prefers is weakly anchored. |
| `format_latch_line` | Renders one `LatchEntry` as the status line the GUI shows under the loss-trajectory table. |

## Usage

```python
from pathlib import Path
from dynamat.models.calibration.pinn.assessment import (
    ModelAssessor, HessianUncertainty, SurfaceGenerator, build_cluster_inputs,
)

# After training: result.network and result.parameter_layer are eval-mode tensors.

# 1. Fit-quality + JC-adequacy
assessor = ModelAssessor(
    network=result.network,
    parameter_layer=result.parameter_layer,
    dataset=dataset,
    output_dir=Path("runs/A356_seed42"),
    device="cpu",
    elastic_modulus=getattr(dataset, "elastic_modulus", None),  # MPa
)
assessment = assessor.assess()
print(f"median RMSE: {assessment['summary']['RMSE_median']:.1f} MPa")

# 2. Parameter SE — cluster-robust over tests.  Thread the trainer's
# corridor so the prior_dominated flag agrees with the convergence check,
# and pass cluster_ids or the bar is the i.i.d. one (see Notes).
eps, edot, Ts, stress, clusters = build_cluster_inputs(dataset, device="cpu")
hessian = HessianUncertainty(result.parameter_layer, device="cpu")
uncertainty = hessian.compute(
    eps, edot, Ts, stress,
    sigmoid_corridor=cfg.sigmoid_corridor,
    cluster_ids=clusters,
)
print(f"SE(A) = {uncertainty['standard_errors']['A']:.3f} MPa "
      f"({uncertainty['uncertainty_basis']}, G={uncertainty['n_clusters']})")
print(f"i.i.d. would say {uncertainty['standard_errors_curvature']['A']:.3f} "
      f"MPa ({uncertainty['cluster_se_inflation']['A']:.0f}x narrower)")
print(f"m flag = {uncertainty['identifiability_flag_m']}")

# 3. Constitutive surfaces — four CSVs + the domain sidecar
surfaces = SurfaceGenerator(
    network=result.network,
    parameter_layer=result.parameter_layer,
    output_dir=Path("runs/A356_seed42"),
    elastic_modulus=getattr(dataset, "elastic_modulus", None),
    # Conditions the campaign held.  The grid below deliberately
    # overshoots this so the tabs can show the extrapolated shoulders;
    # the sidecar is what tells them apart.
    support=dataset.data_support(),
    stage="best_clean", epoch=result.epoch,
)
surfaces.generate_all(
    eps_range=dataset.strain_range,
    edot_range=dataset.strain_rate_range,
    Tstar_range=dataset.T_star_range,
)
```

For multi-seed runs the ensemble runner (`ensemble.runner.EnsembleRunner`) invokes all three per seed in the order above, then aggregates `uncertainty.standard_errors` from the median seed for the `dyn:EnsembleParameterCard`.

The diagnostic battery is not part of that sequence — it runs on demand, against one *chosen* checkpoint, because a run is many networks and the interesting question is usually "how do two snapshots of the same run differ":

```python
import numpy as np
from pathlib import Path
from dynamat.models.calibration.pinn.assessment import latch, run_battery as rb
from dynamat.models.calibration.pinn.forward.checkpoint import load_constitutive_model

run_dir = Path("runs/SS316_014")
network, layer = load_constitutive_model(
    rb.resolve_run_file(run_dir, "checkpoint_best_data.pt"),
)

# Ratios over the DATA range — never the normalization box.
profiles = rb.branch_profiles(
    network,
    np.linspace(*dataset.strain_range, 240),
    np.geomspace(*dataset.strain_rate_range, 240),
    np.linspace(*dataset.T_star_range, 240),
)
print(profiles["eps"]["ratio"], profiles["rate"]["ratio"], profiles["temp"]["ratio"])

# Where did this snapshot come from in the curriculum?
rows = latch.read_epoch_metrics(run_dir / "logs" / "epoch_metrics.csv")
report = latch.latch_report(rows, rb.checkpoint_epochs(run_dir))
print(latch.format_latch_line(report["best_data"]))
```

On run 014 that prints an `f_eps` ratio of 1.000 against an `f_temp` of 1.67 — a dead strain branch with the temperature branch carrying the hardening — and a latch at epoch 7092 of 20 000, which is the whole diagnosis in two lines.

## Dependencies

**Upstream** (imports from):
- `torch`, `torch.autograd.functional.jvp`, `numpy`, `numpy.linalg` — Hessian computation + surface forward/backward passes.  The Jacobian is built **forward-mode**, one `jvp` per free parameter, so its cost scales with `p` (4–7) rather than with `N`.
- `csv`, `pathlib` — stdlib I/O.
- `dynamat.models.calibration.pinn.core.network.SeparableNetwork`,
  `dynamat.models.calibration.pinn.core.parameter_layer.ParameterLayer` — type-only via `TYPE_CHECKING`.
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — type-only via `TYPE_CHECKING`.

**Downstream** (imported by):
- `dynamat.models.calibration.pinn.__init__` — re-exports all three classes lazily.
- `dynamat.models.calibration.pinn.ensemble.runner` — per-seed orchestrator; passes `cfg.sigmoid_corridor` into `HessianUncertainty.compute` and `getattr(dataset, "elastic_modulus", None)` into both `ModelAssessor` and `SurfaceGenerator`.
- `dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter` — consumes `ModelAssessor.assess()` summary + `HessianUncertainty.compute()` SE for the parameter card.
- `dynamat.models.calibration.io.json_writer.TrainingCardWriter` — consumes the same dicts for JSON output.
- `dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker` — GUI worker driving a single-seed calibration via the wizard.
- `dynamat.gui.widgets.analysis.strength_model_calibration.pages.branch_decomposition_page` / `.manifold_probes_page` / `.forward_predictions_page` / `.evaluation_page` — the four wizard pages presenting `run_battery` / `latch` results.  All four import lazily inside methods so the page modules stay importable without torch.
- Notebooks under `notebooks/JC-PINN/` — `JC_PINN_Calibration.ipynb`, `JC_PINN_Evaluation.ipynb`, `JC_PINN_Ensemble.ipynb` all read the CSV outputs for plotting + post-hoc analysis.

## Notes / Gotchas

- **CPU + float64 enforcement in `HessianUncertainty`.**  CUDA float32 autograd through `torch.pow(x, n)` with small `x` produces NaN in the second backward pass because the second derivative `d²(x^n) / dn² = x^n · ln(x)²` diverges at `x = 0`.  All `eps_safe` / `edot_safe` / `Tstar_safe` clamps inside `compute()` are strictly positive; the Hessian + ridge inversion runs on CPU regardless of the `device` argument (`device` only affects the full-data profile-loss evaluation).
- **The variance scale carries a factor 2.**  `s² = 2·L*/(N − p)`.  The textbook nonlinear-least-squares covariance is `SSR/(N − p) · (JᵀJ)⁻¹`; because `H_GN = (2/N)·JᵀJ` is the Hessian of the *mean* loss and `SSR = N·L*`, routing that estimator through `H_GN` picks up the 2.  Omitting it understates every SE by exactly `√2` — pinned by `TestCovarianceScaling` in `tests/models/calibration/pinn/assessment/test_uncertainty.py` against an independently re-derived textbook oracle.
- **Ridge regularisation, not pinv.**  `Cov = s² · (H_GN + RIDGE_RCOND·λ_max · I)⁻¹` keeps unidentifiable directions visible as *large* SE rather than crushing them to zero (which is what a naive pinv would do).  Truly unidentifiable directions surface as either very large diagonal SE or correlation > `M_UNIDENTIFIABLE_CORR` (`= 0.95`).
- **Gauss-Newton over the true Hessian by design.**  Training minimises a *joint* loss (data + phys + jc_direct + phys_off + bound), so δ* is **not** a stationary point of the profile loss alone.  The true `∂²L/∂δ²` at a non-stationary point can be indefinite, yielding negative covariance diagonals.  `Jᵀ J` is PSD by construction; the documented trade-off is that GN underestimates curvature near sharp curvature features.  See `uncertainty.py` module docstring for the full rationale.
- **`compute(..., sigmoid_corridor=...)` is opt-in.**  When omitted, falls back to `HessianUncertainty.DEFAULT_SIGMOID_CORRIDOR = (0.10, 0.90)`.  The ensemble runner threads `cfg.sigmoid_corridor` through so the `prior_dominated` flag agrees with the trainer's convergence-healthy check exactly — they're the same band.
- **`UncertaintyResult` shape is stable across success and failure paths.**  `_empty_result()` carries the same 7 success keys plus `failed: True` + `failure_reason`.  Consumers can index the dict without `KeyError` guards.  Three failure modes are routed through `_empty_result` with distinct `failure_reason` values: `"empty_input"` (caller passed length-0 tensors), `"jacobian_nan_inf"` (autograd produced non-finite values despite the float64 + clamp safeguards), and `"jacobian_failed: <exc>"` (autograd raised `RuntimeError`/`ValueError`).  `compute()` itself never raises — the fail-soft contract is documented in its `Raises` block.
- **`ModelAssessor.assess()` emits one INFO log line on completion** (test count + output paths) so a console-watching user can confirm the assessor ran without polling the filesystem.  The other two assessors stay quiet by default.
- **Elastic cap is applied in 3 of 4 surface methods.**  `sigma_vs_eps`, `sigma_vs_edot`, and `residual_surface` cap σ at `E·max(ε, 0)`.  `generate_sensitivity` deliberately skips — the cap is a `min()` operator on σ, not a transformation of its derivative.  Without the cap on `residual_surface`, the diagnostic would track `E·ε − σ_JC` at low ε (a purely elastic over-prediction artefact); capping gives a genuine post-yield NN-vs-JC disagreement signal.
- **`generate_trajectory_predictions` removed 2026-05-18.**  Was a near-replica of `ModelAssessor._write_residual_csv` (same observed/NN/JC arrays per test, different window-mask column).  Consolidated into the assessor's `residuals/<test_id>_residual.csv` output; the calibration wizard's former Page 8 was dropped at the same time.
- **`_EPS_LOWER_FLOOR = 1e-4` clamp** on the strain axis prevents `pow(0, n)` in the JC strain-hardening term `B·ε^n` for non-integer `n`.  Applied uniformly by `generate_sigma_vs_eps`, `generate_sigma_vs_edot`, `generate_residual_surface`, and `generate_sensitivity` — previously the constant was repeated inline (and `sigma_vs_edot` used `0.01` instead, an inconsistency).
- **Assessment window = the training window.**  `TestData.assessment_mask` is `w_point > 0`, falling back to all points only when that is empty.  A model is scored over exactly the points it was fitted on.  The rule lives on `TestData`, not inside `assess()`, so every consumer that reduces a per-point array to a per-test scalar agrees: `ModelAssessor`, the fit's `assess_fit`, and the training-card writers on both methods.  The per-test residual CSV always captures the *full* time series with the active window flagged in the `in_window` column — but only the *measured* columns carry numbers throughout.  Out of window a prediction is outside the model's domain of **definition**, not merely outside its trained box: an SHPB trace ends at constant strain with the rate decayed to zero, `_normalize_inputs` clamps that to 1 /s, and on the SS316 campaign (rate box `[964.7, 4743.5]` /s) that is `x = -4.31` — 4.3 axis widths below the box, where the `f_rate` branch folds.  Until 2026-08-07 the assessor evaluated the full trace and stored the result, so `DYNML_SS316_0009` on run 001 carried a flat 4594.8 MPa tail against a 1070.9 MPa observed peak, and the Residual Overlay page autoscaled to it; masking to the window drops `nanmax` to 1158.5 MPa.  Metrics already reduced over the mask, so this changed *which* points are evaluated, not how they are reduced — but the numbers are not bit-identical: a float32 GEMM accumulates differently for a 12 965-row batch than for the 25 000-row one it used to see.  Measured shift on that test: 3.7e-4 MPa on ~1000 MPa predictions (3.7e-7 relative) and 2.8e-8 MPa on RMSE (3.7e-10 relative).  Compare against pre-2026-08-07 CSVs with a tolerance, not exact equality.

  Until 2026-07-31 the loader's DQV science window (`assessment_start` / `assessment_end`) took priority, and the model was fitted wide but evaluated on that tighter window.  It was retired as the scoring rule because the science window is authored per *experiment* (15–85% of pulse, see `mechanical/shpb/metrics/METRICS_REFERENCE.md`) and is independent of the calibration's `stress_drop_fraction` — neither window contains the other.  On the 24-test SS316 set it admitted 10 103 **post-peak** points that training deliberately cuts, inflating per-test error unevenly: test 0041 read RMSE 63.3 / CCC 0.609 on the science window against 9.5 / 0.989 on the trained points.  The fields remain on `TestData` as experiment metadata.  Consequence: per-test `strain_rate_mean` shifts by a median +3.1% (range −7.5% to +17.9%) versus cards written before the change, so those cards do not reproduce.
- **`run_battery` imports `core.network._normalize_inputs` by name.**  Reaching a 1D branch in isolation means reproducing exactly the normalization the forward pass applies — the rate axis is log-transformed *before* scaling — and a second implementation of that transform would be a second source of truth for the one thing that must agree with training.  The import is intra-package and deliberate; it is the only private cross-module import in the assessment layer.
- **Branch ratios are only meaningful with their grid.**  `branch_profiles` has no opinion about what it is handed, so a ratio quoted without naming its sweep range is unfalsifiable.  The convention (data range, not box) lives with the caller; the GUI labels its box fallback `"box (no dataset loaded)"` verbatim for that reason.  Campaign entries written before 2026-08 that describe `f_rate` as "identified" were reading the box number and are superseded.
- **`counterfactual_attribution` takes T\* curves, not stress curves**, unlike `band_monotonicity` next to it.  The counterfactuals need the temperature each rate curve actually walked in order to freeze it; stress is recomputed from the network.  Passing stress where T\* is expected produces plausible-looking nonsense, so the parameter is documented on both functions.
- **`latch_report`'s `lambda_phys_fraction` is against the run's own maximum**, i.e. the ramp's observed plateau, not against a configured target.  A run stopped mid-ramp therefore reports a fraction near 1.0 at its last epoch; read it together with `mid_curriculum`, which is the phase-based signal and does not depend on the ramp ever completing.
- **`MAX_HESSIAN_PTS` is a memory guard, not a speed knob** (`2_000_000`; it was `20000` while the Jacobian was reverse-mode).  A full 256 830-point SS316 campaign now costs 0.8 s and an 8 MB float64 `J`, against ~14 s for the old reverse-mode pass over a 20 000-point subsample — 18× faster on 12.8× more data.  Removing the subsample also removed its noise: the reported SE used to depend on `SUBSAMPLE_SEED` at the 1–3 % level, so two `compute()` calls on one checkpoint could disagree.  The profile-loss evaluation (variance scale `s² = 2·L*/dof`) uses the full input either way.  Should the guard ever trip, both estimators survive it: `H_GN` is a *mean* Hessian (`TestSubsampling`), and the sandwich is scale-invariant because the bread picks up `1/f` twice against the meat's `f²` (measured <1 % bias, 1–3 % draw-to-draw CV on SS316_001).

## See Also

- `src/dynamat/models/calibration/pinn/core/` — supplies the trained models consumed by every class here.
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — per-seed orchestrator; consult for the canonical call sequence.
- `src/dynamat/models/calibration/io/ttl_writer.py` — consumes assessor + uncertainty dicts for the calibration / parameter-card TTL.
- **Cluster-robust standard errors: the test is the independent unit, not the sample.**  `Cov = s²(JᵀJ)⁻¹` assumes each residual is an independent draw of noise, so information accumulates per *sample* and SE shrinks like `1/√N`.  SHPB data breaks that twice: a loading curve sampled at MHz rates has a residual integrated autocorrelation time of ≈2000 samples (~7 independent stretches per ~11 700-point test), and the misfit is largely a whole-test offset — on SS316_001 the per-test mean residual runs −58…+17 MPa against per-test RMSE 25–61, a median `|mean|/RMSE` of 0.63 where white noise would give 0.009.  The decisive symptom is that the i.i.d. SE tracks the **DAQ setting**: decimating the campaign 64× (no physical information lost) shrinks it by exactly 8.00× = √64 while the cluster-robust SE moves 0.8 %.  So `compute(..., cluster_ids=...)` reports the sandwich `(JᵀJ)⁻¹(Σ_k g_k g_kᵀ)(JᵀJ)⁻¹ · c_fs`, `g_k = Jₖᵀrₖ`, `c_fs = [G/(G−1)]·[(N−1)/(N−p)]`.  On SS316_001 that inflates SE by 50–80× (A: 0.54 → 26.8 MPa) and lands on the 9-seed ensemble IQR (20.4 / 39.7 MPa across the two SS316 ensembles) — an independent between-minima estimate of the same quantity.  This also puts the PINN on the same footing as the Fit method, whose `ensemble.resample` cluster bootstrap already resampled whole tests; before this the baseline resampled tests while the PINN counted points, so the two error bars in a cross-method table were not comparable.  Heteroskedasticity is *not* the driver: HC0 (robust but unclustered) inflates only 0.87–1.57×.  Which basis a card was written on is recorded in RDF as `dyn:hasUncertaintySource` (`"cluster_robust"` / `"hessian"`), mapped from `uncertainty_basis` by `calibration_writer._uncertainty_source`; an *absent* stamp on a PINN card means `"hessian"` by the ontology's documented convention, so a cluster-robust SE that shipped unstamped would read as the estimator it supersedes.  Runs trained before 2026-08-25 were rebased in place by `tools/migrations/backfill_cluster_robust_se.py`.
- **What clustering does and does not change.**  `correlation_matrix` stays the **curvature** correlation: it is the identifiability diagnostic, it is scale-free, and every `identifiability_flags` verdict keys off it, so switching bases moves no flag (verified on SS316_001 — all four free parameters stay `identified`, `m` stays `fixed`).  The sandwich's own correlation is reported separately as `robust_correlation_matrix`, and it is genuinely different rather than a rescale: on SS316_001 `C↔B` reads 0.19 in curvature and 0.73 robust, `C↔n` 0.05 against 0.67.  That is physically sensible — moving between tests moves the strain rate, which is `C`'s lever arm.  The `B↔n` ridge survives and strengthens (0.76 → 0.83).
- **Small `G` caveat.**  The sandwich is downward-biased when clusters are few; the literature wants `G ≥ 30–50` and SS316 has 22, so `CLUSTER_WARN_THRESHOLD = 30` logs the count.  Checked two ways on SS316_001: the delete-one-cluster jackknife (CR3) agrees with CR1 within 20 % (0.80–1.11×), and leave-one-test-out moves the SE by 16–21 %, so no single test drives it.  Report intervals with `t(G−1)` critical values, not 1.96.  Below `MIN_CLUSTERS = 4`, or when the id vector's length disagrees with the data, `compute` falls back to the curvature estimate rather than emitting a plausible-looking wrong number.
- **The estimating equation is not exactly zero.**  Training minimises a *joint* loss, so δ* does not solve `Σ rᵢJᵢ = 0` (1.4–9.7 % of scale on SS316_001) while the M-estimator sandwich formally assumes it does.  Sensitivity: centering the cluster scores moves `A` by 26 % and every other parameter by <1 %, so the uncentered (standard) form is reported.  Worth stating in a write-up rather than leaving for a referee to find.
- `improvements/project_jcpinn_ontology_audit.md` — proposed DQV expansion for Hessian-rank / -condition-number / -min-eigenvalue metrics on `dyn:JCParameterCard`.
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-file commit log for the doc pass this README closes the assessment leg of.
