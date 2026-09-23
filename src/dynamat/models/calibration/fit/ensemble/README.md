# `fit.ensemble` — ensemble runs for the SimplifiedFit method

Two modes. They are **not interchangeable**, and a card that does not
record which one produced its numbers cannot be interpreted.

| Mode | Varies | Spread is evidence of | Publishes an SE? |
|---|---|---|---|
| `bootstrap` | which **tests** are drawn (with replacement) | sampling variability | **yes — the SE of record** |
| `multistart` | the optimiser's **starting point** | shape of the objective surface | no |

## Role in the Platform

The uncertainty layer for the `dyn:SimplifiedFit` calibration method.
Where the PINN method gets its spread from a seed sweep, a deterministic
least-squares fit has no such knob — so this package supplies the two
perturbations that *do* mean something, and records which one produced a
given card. Its `bootstrap` standard error is what lands on the
parameter card as the SE of record, superseding the analytic
`s²(JᵀJ)⁻¹` estimate. Consumes `fit`'s single-fit core and the corridors
from `calibration.bounds`; feeds the run's writers (`fit.io.writer` and
the calibration wizard's `calibration_writer`, both through
`calibration.io`), which record it on an ordinary single-seed activity
and parameter card — see "Wizard wiring" below.

## Ontology Terms Used

Classes:
- `dyn:SimplifiedFit` — the calibration method these runs belong to
- `dyn:JCCalibrationActivity` / `dyn:ZACalibrationActivity` — the single-seed activity a fit-ensemble run is recorded as; never a `dyn:EnsembleCalibrationActivity`
- `dyn:JCParameterCard` / `dyn:ZAParameterCard` — the one parameter card it writes; never a `dyn:EnsembleParameterCard`
- `dyn:SimplifiedFitHyperparameterConfig` — carries the three ensemble settings below
- `dyn:EnsembleMode` — `dyn:EnsembleMode_None` / `dyn:EnsembleMode_Bootstrap` / `dyn:EnsembleMode_Multistart`

Properties:
- `dyn:usedJCBounds` — activity → the bounds card each member was constrained by
- `dyn:hasEnsembleMode`, `dyn:hasResampleCount` (members requested), `dyn:hasResampleSeed` — on the hyperparameter config
- `dyn:hasUncertaintySource` — on the card, `"bootstrap"` or `"jacobian"`

Not written: `dyn:hasEnsembleSize`, which counts the member *runs* of a merged ensemble (`dyn:EnsembleAggregationActivity` / `dyn:EnsembleAggregationCard`); a fit ensemble is one run whose members are statistical draws.  The converged member count goes to the training-card JSON as `ensemble.n_converged`.

Patterns:
- `qudt:QuantityValue` — each aggregated parameter, with `qudt:standardUncertainty` carrying the bootstrap SE

## Public API

Classes:
- `FitEnsembleConfig` — mode, member count, and seed for one ensemble run
- `FitEnsembleResult` — per-member parameters plus the chosen summary
- `BootstrapSummary` — `point_params`, `standard_errors`, `ci_lower` / `ci_upper`, `bias`, `n_failed`, `degenerate`
- `MultistartSummary` — `point_params`, `best_cost`, `param_range`, `unique_fraction`, `distinct_optima`; carries **no** standard error

Functions:
- `run_fit_ensemble(dataset, config=None, model=JOHNSON_COOK, progress_cb=None) -> FitEnsembleResult` — drive one ensemble run
- `bootstrap_indices(n_tests, n_members, rng)` / `multistart_points(bounds, param_names, n_members, rng, fixed_params=None)` / `resample_dataset(dataset, indices)` — the perturbation primitives
- `summarise_bootstrap(...) -> BootstrapSummary` / `summarise_multistart(...) -> MultistartSummary` — aggregation

Constants:
- `MODE_BOOTSTRAP` / `MODE_MULTISTART` / `ENSEMBLE_MODES` — the two modes and their tuple
- `SOURCE_BOOTSTRAP` / `SOURCE_JACOBIAN` — which estimator produced a card's SE
- `DEFAULT_N_MEMBERS` — default replicate count

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.models.calibration.fit` — the single-fit core each member calls
  - `dynamat.models.constitutive` — the `ConstitutiveModel` being fitted
  - `numpy` / `scipy.optimize` — resampling and the least-squares driver
- **Downstream** (what imports this module, or consumes its result):
  - `dynamat.models.calibration.fit.io.writer` — `write_outputs(ensemble_result=...)` puts the published SEs and `dyn:hasUncertaintySource` on the card and the `ensemble` block in the JSON
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — the training worker runs it; `calibration_writer` serialises `state.fit_ensemble` the same way

## Why an ensemble at all

A scipy least-squares fit is deterministic. `x0` is the midpoint of the
bounds corridor and nothing in the objective is stochastic, so running
it N times returns the same answer N times. The PINN's seed sweep has
no analogue here — an "ensemble" must perturb something specific, and
*what* it perturbs determines what the spread means.

## Why bootstrap supersedes the analytic SE

`assessment/uncertainty.py` computes `Cov = s²(JᵀJ)⁻¹`. That estimator
assumes residuals that are independent, identically distributed and
homoscedastic, at an interior optimum. SHPB calibration data violates
all three:

- points within one loading curve are strongly autocorrelated;
- residual scale varies systematically with strain rate;
- parameters can rest **on** a corridor edge, where the asymptotic
  normal theory does not apply at all and a symmetric interval extends
  into infeasible parameter space.

Measured on the 25-test SS316 campaign (80 replicates, seed 7):

| | value | bootstrap SE | Jacobian SE | ratio |
|---|---|---|---|---|
| A | 450.0000 | 21.27 | 1.45 | **14.7×** |
| B | 1200.9223 | 104.00 | 5.31 | **19.6×** |
| n | 0.4114 | 0.0634 | 0.0026 | **24.7×** |
| C | 0.0616 | 0.0158 | 0.0003 | **59.2×** |
| m | 1.2000 | 0.0049 | 0.0198 | 0.25× |

The analytic error bar is one to nearly two orders of magnitude too
small on four of five parameters. On synthetic data with iid Gaussian
noise the two agree to within a few percent — which is the control that
shows the divergence comes from the data's structure, not from a bug.

`A` sits at its lower bound (450) and `m` at its upper (1.2). Their
bootstrap intervals are one-sided and degenerate respectively, which is
the honest description; the analytic SE reports a symmetric interval
through the bound for both.

## Reading a degenerate interval

`BootstrapSummary.degenerate` names parameters whose percentile
interval collapsed to a point. On SS316 that is `m`, with
CI `[1.2, 1.2]`: over 97.5 % of replicates pin it at the bound.

**A collapsed interval means the bound is determining the parameter,
not the data.** It is not a precise estimate. If the edge is not
physically intended, the fix is to widen the bounds card.

Note the detector keys on the *collapsed interval*, not on a small
standard deviation — `m`'s SE is 0.0049, comfortably non-zero, because
the handful of replicates that escape the bound still contribute
spread. An SE-only test misses exactly this case.

## Bootstrap conventions

- **Cluster, not point, resampling.** Members resample whole tests. The
  test is the independent experimental unit; resampling points would
  treat one test's ~10,000 correlated samples as independent draws and
  shrink the interval by roughly `√10000`.
- **Point estimate is the original-data fit**, never the replicate
  median. Using the median would discard the original fit and fold the
  bootstrap's own bias into the published parameters.
- **Bias is reported, not subtracted.** A large
  `mean(replicates) − original` means the estimator is skewed on this
  data — something the reader needs to know, not something to silently
  correct.
- **Failed replicates are dropped and counted**, not fatal. A draw can
  legitimately omit every high-rate test, leaving `C` unidentifiable;
  aborting the run would bias the ensemble toward easy resamples.

## Reading a multi-start result

`unique_fraction == 1.0` and `distinct_optima == 1` is a **uniqueness
certificate**: every start converged to the same optimum, so the single
fit's answer does not depend on where the search began.

`distinct_optima > 1` means the reported parameters *do* depend on the
starting point, and the run logs a warning. `MultistartSummary`
deliberately carries no `standard_errors` field — every member fits
identical data, so its spread is not a sampling distribution and
publishing it as an uncertainty would be a category error.

## Usage

```python
from dynamat.models.calibration.fit.ensemble import (
    FitEnsembleConfig, run_fit_ensemble,
)

result = run_fit_ensemble(
    dataset,
    FitEnsembleConfig(mode="bootstrap", n_members=200, seed=7),
)

result.params                        # original-data fit
result.published_standard_errors()   # bootstrap SDs
result.uncertainty_source            # "bootstrap"
result.bootstrap.ci_lower/ci_upper   # 95 % percentile interval
result.bootstrap.degenerate          # parameters pinned at a bound
result.analytic_uncertainty          # Jacobian estimate, for comparison
```

Fixed parameters (`JCFitConfig.fixed_params`) apply to every member and
to the original-data fit, so a pin holds uniformly. A pinned parameter
gets SE 0 and an interval collapsed to its pinned value — a pin is a
choice, not an estimate, and carries no sampling variability.

## Wizard wiring

Driven entirely from the ontology form — the SimplifiedFit
hyperparameter page gains three fields with no page-level GUI code,
because the schema builder walks `rdfs:subClassOf*` and the form is
generated from the class:

| Property | Field | Notes |
|---|---|---|
| `dyn:hasEnsembleMode` | `ensemble_mode` | dropdown from `dyn:EnsembleMode` individuals |
| `dyn:hasResampleCount` | `n_members` | default 200 |
| `dyn:hasResampleSeed` | `seed` | default 0 |

They land on `JCFitConfig` rather than only on `FitEnsembleConfig`
because that dataclass is what `dyn:SimplifiedFitHyperparameterConfig`
shadows 1:1, and the TTL writer resolves every property through
`gui:hasFieldName` against **one** config object.
`FitEnsembleConfig.from_fit_config` lifts them back out.

**A bootstrap run stays a single-seed run on disk.** One folder, one
parameter card, no `seed_NN/`, no `prov:hadMember` — a replicate is a
statistical draw, not a calibration anyone browses. It is deliberately
excluded from `CalibrationState.is_ensemble()`, which gates per-seed
browsing and median±IQR rendering that have no meaning here. Export,
the browse queries and the FEA deck resolver therefore all work
unchanged.

```
single_seed/JCFIT_SS316_002/
  ..._calibration_activity.ttl    dyn:hasEnsembleMode dyn:EnsembleMode_Bootstrap
                                  dyn:hasResampleCount 200
                                  dyn:hasResampleSeed 7
  ..._parameter_card.ttl          qudt:standardUncertainty  <- bootstrap SDs
                                  dyn:hasUncertaintySource "bootstrap"
  ..._training_card.json          standard_errors           <- published
                                  analytic_standard_errors  <- kept for comparison
                                  ensemble: {member_params, ci_lower/upper,
                                             bias, degenerate, ...}
  assessment/
```

`dyn:hasUncertaintySource` rides on the card because a bare standard
error is uninterpretable without it — the estimators differ by 15–59× on
SS316, so a reader assuming the wrong one misreads the error bar by an
order of magnitude.  Five values, of which only the middle three are ever
written by this package:

| value | estimator | assumes i.i.d. residuals |
|---|---|---|
| `jacobian` | analytic least-squares `s²(JᵀJ)⁻¹` | yes |
| `bootstrap` | cluster-bootstrap replicate SD — this module | no |
| `hessian` | PINN Gauss-Newton curvature | yes |
| `cluster_robust` | PINN sandwich over whole tests (from 2026-08-25) | no |
| `ensemble_iqr` | across-seed IQR on an ensemble card | n/a — between-minima |

The two `no` rows are the ones that treat a test, rather than a sample,
as the independent experimental unit.  This module's cluster bootstrap
got there first; the PINN followed on 2026-08-25, which is what made the
two methods' error bars comparable in a cross-method table.

Absent on cards written before the selector existed; read those as
`jacobian` for a fit card and `hessian` for a PINN card.

Cancellation runs through the existing Stop button: the worker's
progress callback raises when `stop_requested` is set. `run_fit_ensemble`
has no `stop_event` parameter because per-member fits are seconds-scale
scipy calls with no interruptible inner loop, so the callback boundary
is the only place a stop can land.

### Still not wired

The results pages don't yet *display* the interval — `fit_summary_page`
shows the published SE (it reads `state.uncertainty`) but not
`ci_lower`/`ci_upper`, the bias, or the degeneracy flags. The data is
all on `state.fit_ensemble` and in the training-card JSON; only the
presentation is missing.

## Modules

| Module | Contents |
|---|---|
| `resample.py` | `bootstrap_indices`, `multistart_points`, `resample_dataset`, mode constants |
| `_aggregation.py` | `BootstrapSummary`, `MultistartSummary`, `summarise_bootstrap`, `summarise_multistart` |
| `runner.py` | `FitEnsembleConfig`, `FitEnsembleResult`, `run_fit_ensemble` |
