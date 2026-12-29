# Fit Assessment

Post-fit Jacobian uncertainty + per-test fit-quality metrics for the simplified JC fit.

## Role in the Platform

`models.calibration.fit.assessment` turns a `FitResult` into the assessment fields the writer serialises onto `dyn:JCParameterCard`.  Two modules with different concerns:

1. **`uncertainty.py`** — `compute_uncertainty(fit_result) → UncertaintyResult`.  Standard nonlinear-regression covariance estimate from the scipy least-squares Jacobian: `s² = Σr²/(N−p)`, `Cov = s²·(JᵀJ)⁻¹`, `SE = √diag(Cov)`.  Pseudo-inverse fallback when `JᵀJ` is singular.  Also produces the **`identifiability_flag_m`** classifier (`"identified"` / `"poorly_identified"` / `"unidentifiable"`) using the same thresholds as `calibration.pinn.assessment.uncertainty.HessianUncertainty` so the cross-method comparison is apples-to-apples.

2. **`diagnostics.py`** — `assess_fit(params, dataset) → DiagnosticsResult`.  Per-test fit quality under the test's `TestData.assessment_mask` training window (`w_point > 0` — as of 2026-07-31; the DQV science window no longer scores calibrations) (RMSE / NRMSE / Lin's CCC / mean bias / max abs error / lag-1 residual autocorrelation `ρ_e`), median ± IQR aggregate across tests, and the DQV metric list ready for the writer.  Scalar primitives come from `dynamat.models.calibration.io._metrics` (shared with the PINN's `ModelAssessor`).  Tier-C C of the doc pass split the orchestrator into **compute** (`assess_fit`, pure) vs **IO** (`write_assessment_csvs`, explicit).

## Ontology Terms Used

**None directly read or written.**  Outputs feed `models.calibration.fit.io.writer` which serialises them via the shared `calibration.io` writers:

- `qudt:standardUncertainty` literals on each JC parameter `qudt:QuantityValue` BNode — from `UncertaintyResult.standard_errors`.
- `dyn:hasIdentifiabilityFlag_M` literal on the parameter card — from `UncertaintyResult.identifiability_flag_m`.
- `dqv:QualityMeasurement` BNodes attached to the card via `dqv:hasQualityMeasurement` — from `DiagnosticsResult.dqv_metrics`.  The six DQV metric URIs:
  - `dyn:RMSEMetric`
  - `dyn:NRMSEMetric`
  - `dyn:CCCMetric`
  - `dyn:MeanBiasMetric`
  - `dyn:MaxAbsErrorMetric`
  - `dyn:ResidualAutocorrDataMetric`

CSV outputs from `write_assessment_csvs` land as `dyn:AnalysisFile` references via `dyn:hasFilePath` triples on the calibration activity (the writer assembles the references, not this module).

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `UncertaintyResult` | dataclass | `standard_errors` / `covariance_matrix` / `correlation_matrix` / `residual_variance` / `identifiability_flag_m` |
| `compute_uncertainty(fit_result)` | function | Jacobian-based covariance estimate |
| `DiagnosticsResult` | dataclass | `per_test` rows / `summary` aggregate / `dqv_metrics` list / `validation_per_test` + `validation_summary` (the held-out tests; empty / `None` when none) |
| `assess_fit(params, dataset)` | function | Pure-compute per-test fit-quality assessment |
| `write_assessment_csvs(result, params, dataset, output_dir)` | function | Emit per-test + summary + per-test residual CSVs |

## Usage

```python
from dynamat.models.calibration.fit.assessment import (
    compute_uncertainty, assess_fit, write_assessment_csvs,
)

# Uncertainty (consumes the Jacobian from the fit result)
unc = compute_uncertainty(fit_result)
print(f"SE(A)={unc.standard_errors['A']:.3f}")
print(f"identifiability(m)={unc.identifiability_flag_m}")

# Fit-quality assessment — pure compute
diag = assess_fit(fit_result.params, dataset)
print(f"median RMSE: {diag.summary['RMSE_median']:.2f} MPa")
print(f"median CCC:  {diag.summary['CCC_median']:.4f}")

# Optional CSV emission (separate call so the compute path stays pure)
write_assessment_csvs(diag, fit_result.params, dataset, output_dir="./output")
```

## Dependencies

**Upstream**:
- `numpy` — array math, percentile aggregation.
- `dynamat.models.calibration.io._metrics` — shared scalar metric primitives.
- `dynamat.models.calibration.fit.core.jc_model.jc_stress` — re-evaluated at fitted parameters to compute per-test predictions for the residual + DQV pipeline.
- `dynamat.models.calibration.fit.core.fit.FitResult` — input to `compute_uncertainty` (TYPE_CHECKING only).
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — input type for `assess_fit` / `write_assessment_csvs` (TYPE_CHECKING only).

**Downstream consumers**:
- `calibration.fit.io.writer.write_outputs` — consumes `UncertaintyResult.standard_errors` + `identifiability_flag_m` + `DiagnosticsResult.dqv_metrics` + `summary`.

## Notes

- **Compute / IO split (Tier-C C, closed 2026-05-13).**  `assess_fit` is pure (returns a result with no side effects); `write_assessment_csvs` is the explicit IO entry.  Previously `assess_fit` had an `output_dir` kwarg that mixed return-value semantics with file emission.
- **Identifiability thresholds match the PINN.**  The flag is `"unidentifiable"` when `max |R_mi|` ≥ 0.95 across the other four parameters; `"poorly_identified"` when `SE(m) / |m|` > 0.5; otherwise `"identified"`.  Same thresholds as `calibration.pinn.assessment.uncertainty.HessianUncertainty` so the cross-method comparison agrees on what counts as a problem.
- **Pseudo-inverse fallback.**  When `JᵀJ` is rank-deficient (typically a parameter sitting at a bound after the fit), `compute_uncertainty` logs a warning and falls back to `np.linalg.pinv`.  Treat the warning as a calibration smell — the SE estimate is still produced but its statistical meaning is degraded.
- **The validation set is scored apart (H34, 2026-12-28).**  `assess_fit` scores the dataset's `validation_tests` (held out of training by `CalibrationDataset.with_validation_set`) exactly as the training tests, into `validation_per_test` / `validation_summary`; `write_assessment_csvs` writes them to `validation_per_test_metrics.csv` / `validation_summary.csv` and their residual CSVs beside the others.  They never reach `summary` or `dqv_metrics`: the card writer states them `dqv:computedOn` the run's set.  The row and the aggregate are `calibration.io._metrics.fit_quality_row` / `fit_quality_summary`, shared with the PINN consensus (until 2026-12-28 each kept a copy).
- **DQV metric URIs come from the shared table.**  `dqv_metrics` is `calibration.io.quality_measurements(summary)`: the six fit metrics are the first six rows of `calibration.io.quality_metrics.QUALITY_METRICS`, which every card writer and the run-folder loader read.  A seventh metric is a row there plus a `dqv:Metric` individual in the ontology.  Until 2026-12-22 the fit kept its own copy of the six rows (`_DQV_METRIC_MAP`).
- **Empty-dataset safety.**  Both `assess_fit` and `compute_uncertainty` handle small / degenerate datasets without raising — the metric primitives return safe scalars (`0.0` / `1.0`) for the degenerate cases (see `calibration.io._metrics`), and the aggregator returns `None` for empty per-test lists.

## See Also

- `src/dynamat/models/calibration/io/_metrics.py` — shared scalar metric primitives (Tier-C A).
- `src/dynamat/models/calibration/pinn/assessment/` — torch / autograd sibling assessment package; same fields, different computation.
- `src/dynamat/models/calibration/fit/io/writer.py` — primary consumer.
