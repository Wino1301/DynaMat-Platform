# Fit

Baseline Johnson-Cook calibration via scipy nonlinear least squares — the simpler sibling of the PINN.  Shares the calibration RDF schema and metric primitives with the PINN through `models.calibration.io` (Decision 6 of the doc pass).

## Role in the Platform

`models.calibration.fit` exists primarily as a **cross-check** for `models.calibration.pinn`.  Both take the same `CalibrationDataset` as input, both write the same `dyn:JCCalibrationActivity` + `dyn:JCParameterCard` artefacts, both compute fit quality through the same `dynamat.models.calibration.io._metrics` primitives.  When the two methods converge to materially different JC parameter vectors for the same material, that's a signal to investigate loss-landscape multimodality, weighting-schedule influence on the PINN, or a JC-form-adequacy issue.

Three subpackages plus a lazy-import facade:

| Subpackage | Purpose | Detailed README |
|---|---|---|
| **`core/`** | Pure-NumPy JC stress equation + `scipy.optimize.least_squares` driver.  No torch dependency | [`core/README.md`](core/README.md) |
| **`assessment/`** | Jacobian-based covariance / SE / identifiability + per-test fit-quality metrics + DQV reshape.  Scalar primitives shared with the PINN via `calibration.io._metrics` | [`assessment/README.md`](assessment/README.md) |
| **`io/`** | `write_outputs` driver — assembles activity / card / JSON dicts, delegates emission to `calibration.io` writers | [`io/README.md`](io/README.md) |

The package facade is a torch-free lazy table mirroring the PINN's pattern: `PARAM_NAMES`, `jc_stress`, `jc_stress_callable` are eagerly available; everything scipy / rdflib-dependent materialises on first attribute access.

## Ontology Terms Used

**None directly read or written by this package.**  All ontology coupling lives in `models.calibration.io`.  Downstream serialisation writes:

- **`dyn:JCCalibrationActivity`** — PROV-O activity with `dyn:hasMethod "SimplifiedFit"`, `prov:wasInformedBy` test and analysis links, `prov:used` file links, `prov:generated` card link.
- **`dyn:JCParameterCard`** — five JC parameter `qudt:QuantityValue` BNodes (each with `qudt:standardUncertainty` from `compute_uncertainty`), the applicability ranges (`dyn:hasApplicableStrainRange` and its siblings), six `dqv:QualityMeasurement` BNodes, `dyn:hasIdentifiabilityFlag_M`.
- **`dyn:SimplifiedFitHyperparameterConfig`** — BNode shadowing `JCFitConfig` via `gui:hasFieldName` annotations on the 5 SimplifiedFit ontology properties (`hasOptimizerMethod`, `hasFTol`, `hasXTol`, `hasGTol`, `hasMaxFunctionEvaluations`).  Emitted when `write_outputs` is called with `fit_config=<JCFitConfig instance>`.

Upstream the loader resolves the JC bounds:

- **`dyn:JCBoundsIndividual`** — Level 1 family-defaults or Level 2 per-material override; consumed by `fit_parameters` as the `(min, max)` corridor for the scipy `bounds=` argument.

## Public API

Eager (no scipy / rdflib dependency):

| Symbol | Kind | Purpose |
|---|---|---|
| `PARAM_NAMES` | tuple | Canonical JC parameter ordering `("A", "B", "n", "C", "m")` |
| `jc_stress` | function | Vectorised JC equation: `(params, ε, ε̇, T*) → σ` (MPa) |
| `jc_stress_callable` | function | Closure adapter that bakes a params dict into a `(ε, ε̇, T*)`-only callable |

Lazy (scipy required, imported on first attribute access):

| Symbol | Kind | Purpose |
|---|---|---|
| `JCFitConfig` | dataclass | scipy `least_squares` configuration (method / tolerances / max_nfev / verbose) |
| `FitResult` | dataclass | Fit output — params + Jacobian + scipy diagnostics |
| `fit_parameters(dataset, config=None)` | function | Run the least-squares fit |
| `UncertaintyResult` | dataclass | Covariance + SE + correlation + `identifiability_flag_m` |
| `compute_uncertainty(fit_result)` | function | Jacobian-based covariance estimate |
| `DiagnosticsResult` | dataclass | Per-test + aggregate fit quality + DQV metric list |
| `assess_fit(params, dataset)` | function | Pure-compute fit-quality assessment |
| `write_assessment_csvs(result, params, dataset, output_dir)` | function | Emit per-test + summary + per-test residual CSVs |
| `write_outputs(fit_result, uncertainty_result, diagnostics_result, dataset, output_dir, ontology_manager, config=None, fit_config=None, *, created_by)` | function | Write activity TTL + parameter-card TTL + training-card JSON.  Pass `fit_config` to emit the `dyn:SimplifiedFitHyperparameterConfig` BNode.  `created_by` (the `dyn:User` URI) is required. |

## Usage

```python
from pathlib import Path
from dynamat.ontology import OntologyManager
from dynamat.ontology.query.calibration_experiment_loader import CalibrationExperimentLoader
from dynamat.models.calibration.fit import (
    fit_parameters, JCFitConfig,
    compute_uncertainty,
    assess_fit, write_assessment_csvs,
    write_outputs,
)

# 1. Load
om = OntologyManager()
loader = CalibrationExperimentLoader(om)
dataset = loader.load("dyn:A356", ...)

# 2. Fit
fit_config = JCFitConfig(method="trf", verbose=1)
fit_result = fit_parameters(dataset, fit_config)

# 3. Uncertainty
unc = compute_uncertainty(fit_result)

# 4. Assess (pure compute) + emit CSVs explicitly
diag = assess_fit(fit_result.params, dataset)
write_assessment_csvs(diag, fit_result.params, dataset, output_dir=Path("./output"))

# 5. Write RDF + JSON artefacts (pass fit_config to emit the
#    dyn:SimplifiedFitHyperparameterConfig BNode shadowing the
#    optimiser configuration into the activity TTL)
paths = write_outputs(fit_result, unc, diag, dataset,
                     output_dir="./output",
                     ontology_manager=om,
                     fit_config=fit_config,
                     created_by="dyn:User_ErwinCazares")
```

## Dependencies

**Upstream**:
- `numpy` — array operations + JC equation.
- `scipy.optimize.least_squares` — the only scipy dependency, gated behind the lazy facade.
- `rdflib` (via `calibration.io.ttl_writer`) — TTL emission.
- `dynamat.ontology.OntologyManager` — required by `CalibrationTTLWriter`.
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — input type for `fit_parameters` + `assess_fit` + `write_outputs`.
- `dynamat.models.calibration.io._metrics` — shared scalar metric primitives.

**Downstream consumers**:
- `notebooks/JC-PINN/JC_Simplified_Fit.ipynb` — the only runtime consumer today.

## Notes

- **Compute / IO separation in assessment.**  `assess_fit` is pure (returns a `DiagnosticsResult`); `write_assessment_csvs` is the explicit IO entry — Tier-C C of the doc pass.  Notebooks that just want the numbers skip the CSV path; the writer pipeline invokes it explicitly when CSV artefacts are needed as `dyn:AnalysisFile` references.
- **Shared metric primitives with the PINN** (Tier-C A, closed 2026-05-13).  `RMSE` / `NRMSE` / `CCC` / `mean_bias` / `max_abs_error` / `autocorrelation_lag1` come from `dynamat.models.calibration.io._metrics`.  Both calibration methods compute fit quality identically.
- **Midpoint init matches the PINN.**  The least-squares initial guess is `0.5 · (lower + upper)` for every JC parameter — same as the PINN's default sigmoid(0) → midpoint init.  Side-by-side runs on the same dataset start from the same parameter values.
- **Reference strain rate.**  `fit_parameters` reads `dataset.edot_ref` (defaulting to 1.0 /s when absent) and threads it through every `jc_stress` evaluation.  This is the same `ε̇_ref` the PINN's `ParameterLayer` uses, so the two methods produce the same stress for the same JC vector.  The loader populates `dataset.edot_ref` from the bounds card's `dyn:hasReferenceStrainRate` annotation when present (e.g. SS316's dynamic-convention card at 2000 /s); cards without the annotation stay in the quasi-static 1.0 /s convention.
- **Identifiability thresholds** (in `assessment.uncertainty`).  ``"unidentifiable"`` when `max |R_mi|` ≥ 0.95 across the other four parameters; ``"poorly_identified"`` when `SE(m) / |m|` > 0.5; otherwise ``"identified"``.  Same thresholds as `calibration.pinn.assessment.uncertainty.HessianUncertainty` so the cross-method comparison agrees on what counts as a problem.

## See Also

- `src/dynamat/models/calibration/io/README.md` — the shared writer + metric module (Decision 6).
- `src/dynamat/models/calibration/pinn/README.md` — sibling PINN-based calibration method.
- `notebooks/JC-PINN/JC_Simplified_Fit.ipynb` — interactive walk-through.
- `memory/project_jcpinn_doc_pass_plan.md` — doc-pass plan with the Fit pass entries.
