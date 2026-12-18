# Fit Core

Pure-NumPy Johnson-Cook flow-stress equation + scipy nonlinear least-squares driver.

## Role in the Platform

`models.calibration.fit.core` is the numerical heart of the simplified-fit calibration path.  Two modules:

1. **`jc_model.py`** — the closed-form Johnson-Cook equation `σ = (A + B·ε^n) · (1 + C·ln(ε̇/ε̇₀)) · (1 − T*^m)` as a vectorised NumPy function plus a thin closure adapter (`jc_stress_callable`) that bakes a params dict into a `(ε, ε̇, T*)`-only signature for forward-solver interop.  Numerical guards (small-strain clamp, minimum strain-rate, homologous-temperature ceiling) mirror those in `calibration.pinn.core.parameter_layer` so parameter vectors transfer cleanly between calibration methods.

2. **`fit.py`** — `fit_parameters(dataset, config=None)` drives `scipy.optimize.least_squares` over the concatenation of every test's loading window.  Per-point residuals are weighted by `√(w_point · w_test)` so the dataset's science-window mask and per-test trust-weighting flow into the optimisation naturally.  Parameter vector is constrained to `dataset.jc_bounds` via scipy's box-constrained `trf` (default) or `dogbox` method (`JCFitConfig.method` selects).  scipy's `lm` is unsupported here — it doesn't accept `bounds=` and the JC parameter corridor is physically meaningful.

No torch dependency anywhere in this subpackage.

## Ontology Terms Used

**None directly used at runtime.**  The five parameter names (`A` / `B` / `n` / `C` / `m`) are ontology-bound via `dynamat.models.calibration.io.ttl_writer.JC_PARAM_MAP` when the writer serialises a fit result.  Bounds resolution happens upstream in `CalibrationExperimentLoader`.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `PARAM_NAMES` | tuple | Canonical ordering `("A", "B", "n", "C", "m")` |
| `jc_stress(params, eps, eps_dot, T_star, eps_dot_0=1.0)` | function | Vectorised JC equation, returns stress in MPa |
| `jc_stress_callable(params_dict, eps_dot_0=1.0)` | function | Closure adapter for forward-solver consumers |
| `JCFitConfig` | dataclass | Optimiser config: `method` / `ftol` / `xtol` / `gtol` / `max_nfev` / `verbose` |
| `FitResult` | dataclass | Fit output: `params` / `params_array` / `jacobian` / `residuals` / scipy diagnostics |
| `fit_parameters(dataset, config=None)` | function | Run the least-squares fit |

## Usage

```python
from dynamat.models.calibration.fit.core import fit_parameters, JCFitConfig

# Default config (trf, tol 1e-8, silent)
result = fit_parameters(dataset)

# Custom tolerances + verbose termination report
result = fit_parameters(dataset, JCFitConfig(ftol=1e-10, verbose=1))

print(f"A={result.params['A']:.2f} B={result.params['B']:.2f}")
print(f"cost={result.cost:.4f} nfev={result.nfev}")
```

## Dependencies

**Upstream**:
- `numpy` — vectorised math.
- `scipy.optimize.least_squares` — the optimiser.
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — input type (`TYPE_CHECKING` only).

**Downstream consumers**:
- `calibration.fit.assessment.uncertainty.compute_uncertainty` — consumes `FitResult.jacobian` + `.residuals` for the covariance estimate.
- `calibration.fit.assessment.diagnostics.assess_fit` — consumes `FitResult.params` to re-evaluate `jc_stress` per test.
- `calibration.fit.io.writer.write_outputs` — consumes the full `FitResult` for the TTL + JSON serialisation.
- Forward-solver code wanting a JC-shaped callable consumes `jc_stress_callable`.

## Notes

- **Numerical guards match `calibration.pinn.core.parameter_layer`.**  The guards (`eps_safe = max(eps, 1e-10)`, `edot_safe = max(|eps_dot|, _EDOT_FLOOR = 1e-3)`, `rate = max(1 + C·ln(edot/edot_ref), _RATE_FACTOR_FLOOR = 0.05)`, `Tstar_safe = clip(T_star, 0, 1 - 1e-7)`) are intentionally identical to the torch implementation so a parameter vector calibrated by either method evaluates to the same numerical stress here.  Don't change them in one place without changing them in the other.  Sub-reference strain rates are deliberately NOT clamped up to `eps_dot_0` — with a dynamic-convention bounds card (e.g. SS316 at 2000 /s) that clamp would flatten every point below the reference rate and erase the low-rate group's lever arm on C; the rate-factor floor alone keeps the JC product positive.
- **Sign convention: compression-positive.**  Strain is `|true_strain|`, stress comes back positive.  The platform's SHPB data pipeline normalises raw signals to this convention upstream; engineering-sign callers should `np.abs` their strain inputs.
- **Midpoint initial guess.**  `fit_parameters` starts at `0.5 · (lower + upper)` for every parameter — matches the PINN's default `sigmoid(0) = 0.5` midpoint init.  Side-by-side runs on the same dataset start from the same parameter values, making the cross-method comparison meaningful.
- **Combined per-point weighting.**  Residual is `√(w_point) · √(w_test) · (σ_JC - σ_obs)`.  Both levels are the same quantities the PINN's data loss consumes: `w_point` is the loader's binary **loading-window** mask (0/1 — start at the first sample with `time ≥ 0`, end at the last sample at or above `stress_drop_fraction · peak`, so a dip inside the pulse stays in, then the amplitude gates; not a science-window taper or Tukey weight), and `w_test` is a **declared placeholder pinned at 1.0** — the reserved hook for a per-test trust scalar that no calibration trust card supplies yet.  One deliberate difference from the PINN: the baseline does **not** divide by each test's in-window count (`calibration.pinn.core.losses.build_window_weights` does that for `L_data`), so a test with more in-window samples carries proportionally more of this objective.  That is on purpose — per-point least squares is the standard practice the PINN is being compared against, and normalising it per test would make it a non-standard baseline.  Measured on the 24-test SS316 campaign the imbalance is mild and, more importantly, uncorrelated with strain rate (in-window counts span 8,333–14,367, so each test's share of the objective runs 0.66×–1.13× of the flat 1/24 the PINN gives it; Pearson r against log rate = 0.093, and splitting at the median rate gives 50.6 % / 49.4 % against the PINN's exact 50/50).  So it does not bias `C`.  Both methods still see the same points, the same mask, and the same bounds.
- **Degrees of freedom count in-window points.**  `FitResult.n_effective` is the number of points with non-zero combined weight; `assessment.uncertainty` divides `Σ r²` by `n_effective − p`, not by `len(residuals) − p`.  Masked points contribute exactly zero to the numerator, so counting them in the denominator deflates `s²` and shrinks every standard error by the square root of the in-window fraction.  On the SS316 campaign, where 50.8 % of samples are in-window, every SE was reported a factor 0.713 too small (verified end-to-end: fixing it inflates all five by 1.4032×).  No identifiability flag flips on that campaign — the four flagged parameters trip the 0.95 correlation route, not the relative-SE tier — but the error bars themselves were wrong, and a deflation of this size can flip the `SE/|θ| > 0.5` tier in general.
- **`bounds=(lower, upper)` is unconditional.**  scipy's `trf` (default) and `dogbox` both accept and respect the JC parameter bounds.  scipy's `lm` does **not** accept `bounds=` and raises `ValueError: Method 'lm' doesn't support bounds` if attempted — so `lm` is intentionally excluded from `JCFitConfig.method` and has no `dyn:OptimizerMethod` individual (the enumerated dropdown range of `dyn:hasOptimizerMethod`; only `dyn:OptimizerMethod_TRF` / `_Dogbox` exist).  The corridor is loader-resolved from `dataset.jc_bounds.<param>` and is physically meaningful (negative `A`, `n > 1`, `m < 0` are mechanically nonsense even though JC is still numerically defined there), so dropping bounds is not a safe diagnostic option for this calibration path.

## See Also

- `src/dynamat/models/calibration/pinn/core/parameter_layer.py` — torch sibling of `jc_model`; keep numerical guards aligned.
- `src/dynamat/models/calibration/fit/assessment/uncertainty.py` — primary consumer of `FitResult.jacobian`.
- `src/dynamat/ontology/query/calibration_experiment_loader.py` — `CalibrationDataset` source.
