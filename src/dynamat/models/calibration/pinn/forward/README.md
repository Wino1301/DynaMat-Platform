# PINN Forward

Forward prediction from a trained PINN surface or a closed-form card — checkpoint loading, ODE-based constitutive + SHPB simulations.

## Role in the Platform

`models.calibration.pinn.forward` predicts the response of a material at untested conditions.  The material enters as a stress source, anything that returns the flow stress at `(ε, ε̇, T*)`: a trained network, or a `FlowLaw` (a Johnson-Cook / Zerilli-Armstrong card, a later registry model) from `models.constitutive`.  Three modules with a clean separation of concerns:

1. **`inputs.py`** — five SI-unit dataclasses that describe the experimental setup: `MaterialProperties` (specimen thermal + physical properties, optional `elastic_modulus` in MPa), `BarConfig` (SHPB bar wave speed / elastic modulus in Pa / area / density), `SpecimenGeometry` (height + cross-section), `StrikerPulse` (trapezoidal-with-cosine-rise/fall incident pulse for planning mode), `MeasuredPulse` (interpolated experimental incident strain for post-test mode).  Pure-dataclass module — no torch, no scipy, no RDF coupling.  Importable on a torch-free Python install for inspection.

2. **`checkpoint.py`** — `load_constitutive_model()` reconstructs both the `SeparableNetwork` and the `ParameterLayer` from a `.pt` checkpoint produced by `PINNTrainer._save_checkpoint`.  Architecture fields are resolved with a three-source precedence (checkpoint → caller-supplied config → notebook-canonical defaults `(16, 16)` / `(16, 16)` / `"silu"` / `"softplus"`) via the `_resolve_field` helper.  The dummy normalization + dummy bounds passed to the constructors are immediately overwritten by `load_state_dict`.  `material_from_dataset()` adapts a `CalibrationDataset` into a `MaterialProperties` for the solver — reads `density`, `specific_heat`, `melting_point`, `T_room` directly, defaults `elastic_modulus` to `None` if the dataset doesn't carry one.  Torch imported lazily so this module stays usable without a PyTorch install.

3. **`solver.py`** — two ODE-based predictors:
   - **Level 1: `constitutive_predict()`** — integrates `dε/dt = edot(t)` and `dT*/dt = β·σ̂·|edot| / (ρ·C_p·ΔT_melt)` with σ̂ from the stress source at a prescribed strain-rate profile (constant scalar or `t → edot(t)` callable).  Use cases: planning sweeps over rate / temperature, MAT_224 export tables, surface visualisation.  No wave mechanics.
   - **Level 2: `shpb_predict()`** — simulates an SHPB compression experiment under the stress-equilibrium assumption (front-face force ≈ back-face force; valid for short specimens with many wave transits).  Decomposes specimen stress into transmitted strain (`ε_t = σ·A / (E_bar·A_bar)`) and reflected strain (`ε_r = ε_t − ε_i`); strain rate via `edot = 2c/L · (ε_i − ε_t)`.  `L = L_s·exp(−ε)` and `A = A_s·exp(ε)` are the **current** length and area, so `ε` and `edot` are true strain and true strain rate.  Two pulse-source modes (mutually exclusive): planning (`StrikerPulse`) and post-test (`MeasuredPulse`).

Two helpers keep the ODE and the dense output on the same math:
- `elastic_cap(sigma_model, eps, E_mpa)` — scalar `σ = min(E·ε, σ_model)`, used by both levels.
- `_solve_equilibrium(source, eps, Tstar, eps_i, guess, ...)` — Level 2 only.  The stress sets the strain rate and depends on it, so the two are solved together at every instant (one root, found in two or three stress queries).

All MPa↔Pa conversion is resolved through `QUDTConverter` via the platform's QUDT registry — `_resolve_mpa_to_pa()` accepts a caller-supplied converter or lazy-initialises a module-cached singleton.  No hardcoded conversion constants.

## Ontology Terms Used

**None directly read or written by this package.**  Outputs feed three downstream consumers:

- **`dyn:AnalysisFile`** — MAT_224 export tables + prediction CSVs land as `dyn:hasFilePath` references by `EnsemblePredictor` / notebook code.
- **`qudt:QuantityValue`** — the result dataclasses' `stress` field is reported in **MPa**, aligning with the `dyn:hasFlowStress` QV BNode unit convention.  Internal solver compute mixes MPa (network output, result reporting) and Pa (temperature ODE energy balance, force-balance equilibrium) with `QUDTConverter` as the conversion source.

Upstream, `material_from_dataset` reads from a `CalibrationDataset` that itself sources:
- **`dyn:hasDensity`**, **`dyn:hasSpecificHeat`**, **`dyn:hasMeltingPoint`**, **`dyn:hasElasticModulus`** — material property QV BNodes resolved by the loader; values land in `MaterialProperties` in their natural ontology units (kg/m³, J/(kg·K), K, MPa).

## Public API

Dataclasses (eager — no torch dependency):

| Symbol | Purpose |
|---|---|
| `MaterialProperties` | Specimen thermal + physical properties in SI; optional `elastic_modulus` (MPa) |
| `BarConfig` | SHPB bar configuration; `elastic_modulus` in Pa (the natural unit for the force-balance equilibrium math) |
| `SpecimenGeometry` | Specimen height + cross-section area, m + m² |
| `StrikerPulse` | Trapezoidal-with-cosine-transitions incident pulse for planning mode, `2 L / c` wide at half height (callable: `pulse(t) → ε_i(t)`) |
| `MeasuredPulse` | Sample `(time, strain)` arrays for post-test mode |
| `ConstitutivePredictionResult` | Level 1 output: trajectory + scipy diagnostics |
| `SHPBPredictionResult` | Level 2 output: true-strain trajectory + reconstructed bar pulses + scipy diagnostics; `engineering_strain` / `engineering_stress` derive the engineering measures |

Classes and functions (lazy — scipy required; torch only to load or query a network):

| Symbol | Purpose |
|---|---|
| `load_constitutive_model(path, config=None, device="cpu")` | Reconstructs `(SeparableNetwork, ParameterLayer)` from `.pt` |
| `material_from_dataset(dataset)` | Adapts `CalibrationDataset` → `MaterialProperties` |
| `NetworkStress(network, device="cpu")` | A trained network as a `StressSource`, read inside its box (`get_normalization`); the solvers wrap a bare network in it themselves |
| `constitutive_predict(network, edot_profile, material, t_span, ...)` | Level 1 ODE predict (no wave mechanics); `network` is a trained network or any `StressSource` |
| `shpb_predict(network, bar, specimen, material, striker_pulse=..., measured_pulse=..., ...)` | Level 2 equilibrium-based SHPB ODE; same choice of source |

## Usage

```python
from pathlib import Path
from dynamat.models.calibration.pinn.forward import (
    load_constitutive_model, material_from_dataset,
    constitutive_predict, shpb_predict,
    BarConfig, SpecimenGeometry, StrikerPulse, MeasuredPulse,
)

# 1. Load a trained model from a checkpoint
ckpt_path = Path("runs/A356_seed42/checkpoint_final.pt")
network, parameter_layer = load_constitutive_model(ckpt_path, device="cpu")

# 2. Build a MaterialProperties from the calibration dataset
material = material_from_dataset(dataset)

# 3a. Level 1: constitutive prediction at a constant strain rate
result = constitutive_predict(
    network=network,
    strain_rate_profile=2000.0,      # /s
    material=material,
    t_span=(0.0, 1e-4),              # seconds
    n_eval=200,
)
print(f"Stress at peak strain: {result.stress[-1]:.1f} MPa")

# 3b. Level 2: SHPB planning prediction
bar = BarConfig(wave_speed=4953.3, elastic_modulus=2e11, area=2.84e-4, density=8050.0)
specimen = SpecimenGeometry(height=6.5e-3, area=1.27e-4)
pulse = StrikerPulse(v_striker=20.0, L_striker=0.4572, bar_wave_speed=4953.3)
result = shpb_predict(
    network=network, bar=bar, specimen=specimen, material=material,
    striker_pulse=pulse,
    n_eval=1000,
)
print(f"SHPB simulation: {result.n_evaluations} ODE RHS calls, "
      f"status={result.solve_status}")

# 3c. The same solve from a calibrated card, no network and no torch
from dynamat.models.constitutive import JOHNSON_COOK, FlowLaw, ModelContext

card = FlowLaw(
    JOHNSON_COOK,
    {"A": 574.4, "B": 1578.7, "n": 0.710, "C": 0.0685, "m": 1.0},
    ModelContext(edot_ref=1700.0),   # the card's dyn:hasReferenceStrainRate
)
result = shpb_predict(card, bar, specimen, material, striker_pulse=pulse)
```

For multi-seed forward predictions see `ensemble.predictor.EnsemblePredictor`.

## Dependencies

**Upstream** (imports from):
- `torch` (lazy inside `checkpoint.py` + `solver.py`) — network reconstruction + forward queries.
- `scipy.integrate.solve_ivp`, `scipy.interpolate.interp1d` — ODE integration + measured-pulse interpolation.
- `numpy` — array operations + grid construction.
- `dynamat.models.constitutive` — the `StressSource` interface the solvers query.
- `dynamat.models.calibration.pinn.core.network.SeparableNetwork`,
  `dynamat.models.calibration.pinn.core.parameter_layer.ParameterLayer` — reconstructed by `load_constitutive_model`.
- `dynamat.models.calibration.pinn.core.config.TrainingConfig` — type-only via `TYPE_CHECKING` (optional architecture-default source for `load_constitutive_model`).
- `dynamat.ontology.qudt.QUDTConverter` / `.QUDTManager` — MPa↔Pa conversion source (lazy-imported by `_resolve_mpa_to_pa` when no converter threaded in).
- `dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset` — type-only via `TYPE_CHECKING` (`material_from_dataset` reads from it).

**Downstream** (imported by):
- `dynamat.models.calibration.pinn.__init__` — re-exports every public symbol lazily.
- `dynamat.models.calibration.pinn.ensemble.predictor` — primary in-tree consumer; loads N checkpoints + runs `constitutive_predict` per rate per seed for the Mode 2 ensemble pipeline.
- Notebooks under `notebooks/JC-PINN/` — `JC_PINN_Evaluation.ipynb` is the primary direct consumer (multi-stage checkpoint diff, MAT_224 export, planning vs measured-pulse comparison).

## Notes / Gotchas

- **Level 2 strain is true strain (changed after v0.1.0).**  Up to v0.1.0 `shpb_predict` integrated the engineering rate over the original length and read the surface with the result, although the surface is trained on true strain.  On 24 SS316 tests solved from their measured incident pulse, the median peak true strain error was −14.7 % then and is −6.8 % now.  Results made with the earlier solver, the PIML manuscript's forward RMSE table among them, reproduce from the `v0.1.0` tag and not from this version.  Level 1 was not affected: it prescribes the rate.
- **A network is read inside its box (changed after v0.1.0).**  `NetworkStress` reads a query outside the network's input box at the nearest point of the box, so the flow stress is held at the box's edge.  Every shot crosses low rates at its rise and unloading, and outside the box the branches extrapolate freely: the median member of the SS316 JC Ensemble 004 gives 139 000 MPa at 1 /s, and solved from the measured pulses of tests 39-41 peaked at 12 000-43 000 MPa.  Inside the box it agrees with its card within a few percent.  A card is still about 30 times faster (0.2 s against about 7 s per Level 2 solve).

- **Field-name unit collision: `MaterialProperties.elastic_modulus` is MPa, `BarConfig.elastic_modulus` is Pa.**  Documented in each class's Attributes block + here for visibility.  The collision exists because both classes carry their natural ontology unit — material elastic modulus is stored as `dyn:hasElasticModulus` with `unit:MegaPA`; bar elastic modulus is read from the SHPB bar configuration in Pa for direct use in the force-balance equilibrium math.  Renaming would break the Evaluation notebook + `EnsemblePredictor` + the GUI worker.  Deferred; flag-only.
- **MPa↔Pa conversion goes through `QUDTConverter`.**  `_resolve_mpa_to_pa()` accepts a caller-supplied converter or lazy-initialises a module-cached singleton — no hardcoded conversion constants.  The fallback path imports `QUDTConverter` + `QUDTManager` at first call and caches the resolved factor for the lifetime of the process.
- **Reported stress is always MPa.**  Both result dataclasses' `stress` field is in MPa.  Internal arithmetic mixes MPa (network output, elastic cap) and Pa (temperature ODE energy balance, force balance) with the QUDT-resolved factor applied at the boundary.
- **`_solve_equilibrium` is the one place for the SHPB balance.**  A change to it (e.g. dropping the constant-volume `exp(ε)` area correction) reaches the ODE and the dense output together.
- **Pulse-source mutual exclusion at `shpb_predict`.**  Pass exactly one of `striker_pulse` or `measured_pulse`.  Distinct `ValueError` messages distinguish the two failure modes (both missing vs both set) so the user sees which mistake they made.
- **`StrikerPulse` conserves the striker's momentum (changed after v0.1.0).**  The rise and fall are centred on the edges of the `2 L / c` rectangle, so a pulse shaper stretches the pulse without changing its area.  Earlier both were cut out of `2 L / c`.
- **Stress and strain rate are solved together (changed after v0.1.0).**  The earlier solver read the stress at the rate of the step before, which is unstable at low rates, and ended loading the first time the rate reached zero.  A slow rise or a noisy foot could end a solve at yield (one recorded pulse gave 0.3 % strain instead of 8 %).  A dip now pauses the specimen, and the result does not depend on where in the foot the solve starts.
- **A specimen that stops flowing unloads with the bars.**  `strain` stays, `strain_rate` is 0 and `transmitted` equals `incident`, so `stress` falls with the pulse.  Take peaks with `max()`, not the last sample.
- **`StrikerPulse` rise + fall clamp.**  When the mean of the caller-supplied `rise_time` and `fall_time` exceeds `2 L / c`, both transitions are scaled down proportionally and no plateau is left — a `logger.warning` fires so the degenerate configuration surfaces in test runs rather than masquerading as a tuning issue.
- **`load_constitutive_model` last-resort defaults** match the canonical calibration-notebook architecture: `branch_dims=(16, 16)`, `coupling_dims=(16, 16)`, `activation="silu"`, `output_activation="softplus"`.  The three-source precedence (checkpoint → config → defaults) ensures checkpoints carrying their own arch metadata (which all post-2026-05-11 checkpoints do) are reconstructed correctly without a config arg.
- **Tier-C E perf hotspot (deferred).**  `_query_nn_no_grad` inside scipy's adaptive-step ODE RHS issues ~10k+ NN queries per `shpb_predict` integration.  Acceptable for current SHPB workloads (<10s on CPU).  Optimisation paths if it ever becomes a bottleneck: batched-`t_eval` (loses adaptive-stepping precision) or pre-tabulation on an `(ε, ε̇, T*)` grid (trades NN-query cost for grid-resolution error).

## See Also

- `src/dynamat/models/calibration/pinn/core/` — supplies the trained network + JC layer reconstructed here.
- `src/dynamat/models/calibration/pinn/ensemble/predictor.py` — primary consumer; orchestrates multi-checkpoint forward prediction.
- `src/dynamat/ontology/qudt/` — `QUDTConverter` source; threaded into the solver via the `converter` kwarg or lazy-initialised when omitted.
- `notebooks/JC-PINN/JC_PINN_Evaluation.ipynb` — interactive walk-through of all four public functions (checkpoint diff, MAT_224 export, planning vs measured-pulse SHPB).
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-file commit log for the doc pass this README closes the forward leg of.
