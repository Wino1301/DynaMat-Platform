# `fit.ensemble` — ensemble runs for the SimplifiedFit method

Two modes. They are **not interchangeable**, and a card that does not
record which one produced its numbers cannot be interpreted.

| Mode | Varies | Spread is evidence of | Publishes an SE? |
|---|---|---|---|
| `bootstrap` | which **tests** are drawn (with replacement) | sampling variability | **yes — the SE of record** |
| `multistart` | the optimiser's **starting point** | shape of the objective surface | no |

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

## Not yet wired

The GUI, the TTL writer and the run-folder loader do **not** know about
fit ensembles yet. `dyn:hasEnsembleMode` and
`dyn:hasUncertaintySource` are named in the module docstrings but are
not defined in the ontology or emitted by any writer. This package is
usable from Python and notebooks today; the wizard path is the next
piece of work.

## Modules

| Module | Contents |
|---|---|
| `resample.py` | `bootstrap_indices`, `multistart_points`, `resample_dataset`, mode constants |
| `_aggregation.py` | `BootstrapSummary`, `MultistartSummary`, `summarise_bootstrap`, `summarise_multistart` |
| `runner.py` | `FitEnsembleConfig`, `FitEnsembleResult`, `run_fit_ensemble` |
