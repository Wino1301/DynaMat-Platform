# PINN Assessment

Post-training diagnostics for a trained PINN model: per-test fit quality + JC adequacy, Hessian-based parameter SE + identifiability, and constitutive surface CSVs.

## Role in the Platform

`models.calibration.pinn.assessment` is the diagnostic layer that turns a trained `SeparableNetwork` + `ParameterLayer` into the numerical artefacts a downstream consumer needs — TTL writers attaching `dqv:QualityMeasurement` and `qudt:standardUncertainty` triples, GUI summary tables, plotting notebooks, and ensemble aggregators.  Three independent classes with no inter-dependency:

1. **`model_assessor.py`** — `ModelAssessor.assess()` iterates every test in the dataset, computes 9 numeric metrics (RMSE, NRMSE, Lin's CCC, mean bias, max absolute error, lag-1 residual autocorrelation ρ_e, JC-adequacy residual RMSE_r, adequacy_ratio = RMSE_r/RMSE, lag-1 adequacy autocorrelation ρ_r), and writes them as `assessment/per_test_metrics.csv` (one row per test) plus an aggregate median ± IQR table at `assessment/material_summary.csv`.  Per-test residual time series go to `assessment/residuals/{test_id}_residual.csv` for diagnostic plotting.  Reduces over `TestData.assessment_mask`: the **training window** (`w_point > 0`), falling back to all points only when that is empty.

2. **`uncertainty.py`** — `HessianUncertainty.compute()` builds the Gauss-Newton Hessian `H_GN = (2/N) · Jᵀ J` of the profile loss w.r.t. the unbounded δ parameters, ridge-regularises with `RIDGE_RCOND · λ_max`, inverts to a covariance matrix, maps δ-space SE to θ-space via the sigmoid chain rule, and reports the 5×5 correlation matrix.  An `identifiability_flag_m` (`"identified"`/`"prior_dominated"`/`"unidentifiable"`) summarises whether the thermal exponent `m` is data-constrained.  Always runs on CPU in float64 — CUDA float32 autograd through `torch.pow(x, n)` with small `x` produces NaN in the second backward pass because `d²(x^n)/dn² = x^n · ln(x)²` diverges at `x = 0`.

3. **`surfaces.py`** — `SurfaceGenerator.generate_all()` writes four grid-based surface CSVs (σ vs ε at fixed rates, σ vs ε̇ at fixed strains, NN-vs-JC residual surface at T*=0, ∂σ/∂{ε, ε̇, T*} sensitivity along the strain axis) plus one trajectory-based CSV (per-test NN+JC predictions along the actual time series).  Every grid method is vectorised: single forward pass for σ surfaces; O(2) backward passes total for the sensitivity surface via batched `grad(σ.sum(), [eps, edot, Tstar])` — pointwise correct because both `SeparableNetwork` and `ParameterLayer` are elementwise-in-batch.

All three classes accept an optional `elastic_modulus: float | None` (MPa); when provided, σ values are capped at `E · max(ε, 0)` so post-yield diagnostics don't get contaminated by sub-elastic NN over-predictions.  `SurfaceGenerator.generate_sensitivity` deliberately skips the cap — the cap is a `min()` operator on σ, not on its derivative.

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
| `TestMetrics` | TypedDict | Shape of one row in `per_test_metrics.csv` (4 identifiers + 9 numeric metrics) |
| `AssessmentResult` | TypedDict | Shape of `ModelAssessor.assess()` return: `{per_test: list[TestMetrics], summary: dict, per_test_arrays: dict}` |
| `EnsembleAssessor` | class | Cross-seed aggregator — takes N per-seed `AssessmentResult` dicts and produces median + IQR per metric per test plus a test-balanced summary median.  No torch; pure data aggregation. |
| `EnsembleTestMetrics` | TypedDict | Per-test row in the ensemble result — same identifier fields as `TestMetrics` plus `{field}_median` / `{field}_iqr` companions for each numeric metric. |
| `EnsembleAssessmentResult` | TypedDict | Shape of `EnsembleAssessor.assess()` return: `{per_test, summary, per_test_arrays}` where `per_test_arrays` is two-deep keyed by `(test_id, seed_idx)` so the GUI's Residual Overlay page (Page 6) can overlay all N seeds for a picked test. |
| `HessianUncertainty` | class | Gauss-Newton SE + covariance + correlation + `m` identifiability flag |
| `UncertaintyResult` | TypedDict | Shape of `HessianUncertainty.compute()` return; same keys present in both success and failure paths |
| `SurfaceGenerator` | class | Five constitutive-surface CSV writers (four grid-based + one trajectory-based) |

## Usage

```python
from pathlib import Path
from dynamat.models.calibration.pinn.assessment import (
    ModelAssessor, HessianUncertainty, SurfaceGenerator,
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

# 2. Hessian-based SE — thread the trainer's corridor so the
# prior_dominated flag agrees with the convergence check.
hessian = HessianUncertainty(result.parameter_layer, device="cpu")
uncertainty = hessian.compute(
    eps=vw_eps, edot=vw_edot, Tstar=vw_Ts,
    sigma_obs=vw_stress,
    sigmoid_corridor=cfg.sigmoid_corridor,
)
print(f"SE(A) = {uncertainty['standard_errors']['A']:.3f} MPa")
print(f"m flag = {uncertainty['identifiability_flag_m']}")

# 3. Constitutive surfaces — all five CSVs at once
surfaces = SurfaceGenerator(
    network=result.network,
    parameter_layer=result.parameter_layer,
    output_dir=Path("runs/A356_seed42"),
    elastic_modulus=getattr(dataset, "elastic_modulus", None),
)
surfaces.generate_all(
    eps_range=dataset.strain_range,
    edot_range=dataset.strain_rate_range,
    Tstar_range=dataset.T_star_range,
)
```

For multi-seed runs the ensemble runner (`ensemble.runner.EnsembleRunner`) invokes all three per seed in the order above, then aggregates `uncertainty.standard_errors` from the median seed for the `dyn:EnsembleParameterCard`.

## Dependencies

**Upstream** (imports from):
- `torch`, `torch.autograd.functional.jacobian`, `numpy`, `numpy.linalg` — Hessian computation + surface forward/backward passes.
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
- **Assessment window = the training window.**  `TestData.assessment_mask` is `w_point > 0`, falling back to all points only when that is empty.  A model is scored over exactly the points it was fitted on.  The rule lives on `TestData`, not inside `assess()`, so every consumer that reduces a per-point array to a per-test scalar agrees: `ModelAssessor`, the fit's `assess_fit`, and the training-card writers on both methods.  The per-test residual CSV always captures the *full* time series with the active window flagged in the `in_window` column.

  Until 2026-07-31 the loader's DQV science window (`assessment_start` / `assessment_end`) took priority, and the model was fitted wide but evaluated on that tighter window.  It was retired as the scoring rule because the science window is authored per *experiment* (15–85% of pulse, see `mechanical/shpb/metrics/METRICS_REFERENCE.md`) and is independent of the calibration's `stress_drop_fraction` — neither window contains the other.  On the 24-test SS316 set it admitted 10 103 **post-peak** points that training deliberately cuts, inflating per-test error unevenly: test 0041 read RMSE 63.3 / CCC 0.609 on the science window against 9.5 / 0.989 on the trained points.  The fields remain on `TestData` as experiment metadata.  Consequence: per-test `strain_rate_mean` shifts by a median +3.1% (range −7.5% to +17.9%) versus cards written before the change, so those cards do not reproduce.
- **The Hessian computation subsamples to `MAX_HESSIAN_PTS = 20000`.**  Curvature estimation converges well below the cap; additional samples cost memory + time without changing the result.  The profile-loss evaluation (used for the variance scale `s² = 2·L*/dof`) uses the **full** input.  Subsampling needs no compensating factor: `H_GN` is a *mean* Hessian, so a subsample estimates full-data curvature directly — verified to within sampling noise by `TestSubsampling`.

## See Also

- `src/dynamat/models/calibration/pinn/core/` — supplies the trained models consumed by every class here.
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — per-seed orchestrator; consult for the canonical call sequence.
- `src/dynamat/models/calibration/io/ttl_writer.py` — consumes assessor + uncertainty dicts for the calibration / parameter-card TTL.
- `improvements/project_jcpinn_ontology_audit.md` — proposed DQV expansion for Hessian-rank / -condition-number / -min-eigenvalue metrics on `dyn:JCParameterCard`.
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-file commit log for the doc pass this README closes the assessment leg of.
