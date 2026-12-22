# constitutive — model-agnostic flow-stress registry

Single-source home for constitutive (flow-stress) equations and the
registry that lets the calibration pipeline treat a model as **data**
(a `ConstitutiveModel` descriptor) rather than hard-coded equation
calls. Johnson-Cook and Zerilli-Armstrong (FCC/BCC) both ship numpy +
torch stress backends, bounds/selector metadata, and registry entries.
This is the seam through which any future model plugs in.

## Role in the Platform

The seam between the calibration *methods* (`pinn`, `fit`) and the
equations they fit. Methods stay model-agnostic by receiving a
`ConstitutiveModel` descriptor and calling `stress_np` / `stress_torch`
through it, so adding a model means registering a descriptor rather than
branching every optimizer. Consumed by `models.calibration.*` for
training and by `mechanical.shpb.sim.material_cards` for FEA card
emission; consumes nothing from the platform beyond numpy (torch stays
optional and lazily imported).

Before this package the Johnson-Cook equation lived twice — a numpy
copy in `calibration/fit/core/jc_model.py` and a torch copy in
`calibration/pinn/core/parameter_layer.py` — kept in sync by hand. Both now **delegate**
to the one implementation here, so a single edit changes both backends
and a parameter vector evaluates identically whichever method produced
it.

## Ontology Terms Used

Classes:
- `dyn:JCParameterBounds` / `dyn:ZAParameterBounds` — the corridor cards each descriptor's `bounds_class` names
- `dyn:JCParameterCard` / `dyn:ZAParameterCard` — the calibrated-parameter cards (`card_class`)
- `dyn:JCCalibrationActivity` / `dyn:ZACalibrationActivity` — the per-model activity classes
- `dyn:EnsembleParameterCard` / `dyn:EnsembleCalibrationActivity` (JC) and `dyn:ZAEnsembleParameterCard` / `dyn:ZAEnsembleCalibrationActivity` (ZA) — the ensemble counterparts (`ensemble_card_class` / `ensemble_activity_class`)
- `dyn:EnsembleAggregationActivity` / `dyn:EnsembleAggregationCard` — model-agnostic parents of every ensemble activity class and every ensemble card class; `dyn:hasEnsembleSize` is domained on their `owl:unionOf`.  A new model's `ensemble_activity_class` declares `dyn:EnsembleAggregationActivity` as a second `rdfs:subClassOf` next to the model's single-seed activity, and its `ensemble_card_class` declares `dyn:EnsembleAggregationCard` next to the model's `card_class`; both then inherit the ensemble properties with no edit to them

Properties:
- `dyn:hasJCYieldStrength`, `dyn:hasHardeningConstant`, `dyn:hasJCHardeningExponent`, `dyn:hasStrainRateCoefficient`, `dyn:hasThermalSofteningCoefficient` — the JC parameter paths in `bounds_props` / `param_map`
- `dyn:hasZAYieldStrength` and the ZA `C1..C6` / exponent paths — the ZA equivalents
- `dyn:usedJCBounds` — activity → bounds card (`bounds_link_prop`)
- `dyn:hasCrystalStructure` — resolves the FCC vs BCC variant (`selector="crystal_structure"`)
- `dyn:hasYieldStrength`, `dyn:hasHardeningConstant`, `dyn:hasHardeningExponent` on a `dyn:Material` — `sigma_y`, `K` and `n` of the power law (`dyn:PowerLawHardening`)

Patterns:
- `qudt:QuantityValue` — every parameter is written as a QV BNode with the unit named in `param_map` (`unit:MegaPA` for stress-like terms, `unit:UNITLESS` otherwise)

## Public API

Classes:
- `ConstitutiveModel` — the frozen registry descriptor a method treats as data
- `ParameterBounds` — dict-backed `(lower, upper)` corridor the optimizers consume
- `ModelContext` — the fifth stress argument (`edot_ref`, `T_room`, `T_melt`, `mu_coeffs`)
- `StressSource` — the interface a forward solver queries: flow stress (MPa) at true strain, true strain rate and `T*`, one state (`at_point`) or many (`at_points`)
- `FlowLaw` — a `ConstitutiveModel` bound to one parameter set and context; the closed-form `StressSource`
- `PowerLaw` — `sigma = sigma_y + K * eps**n` from three catalog values: the `StressSource` for a material without a card. Not a registry model, since it has no card, bounds or activity class; no rate or temperature effect

Functions:
- `context_from_dataset(dataset) -> ModelContext` — the one builder for a ZA-critical context
- `get_model(key) -> ConstitutiveModel` / `register_model(model)` / `available_models() -> tuple[str, ...]` / `models_for_family(family)` — registry access
- `jc_stress_np` / `jc_stress_torch` — Johnson-Cook backends
- `za_stress_fcc_np` / `za_stress_fcc_torch` / `za_stress_bcc_np` / `za_stress_bcc_torch` — MAT_065 backends

Constants:
- `JOHNSON_COOK`, `ZERILLI_ARMSTRONG_FCC`, `ZERILLI_ARMSTRONG_BCC` — the shipped descriptors
- `JC_PARAM_NAMES` — `("A", "B", "n", "C", "m")`
- `DEFAULT_CONTEXT` — `ModelContext` with `edot_ref=1.0` and a temperature-independent `mu`

## Dependencies

- **Upstream** (what this module imports from):
  - `numpy` — the always-available backend
  - `torch` — optional, imported lazily inside the `*_torch` functions only
- **Downstream** (what imports this module):
  - `dynamat.models.calibration.pinn` — trains through `stress_torch`
  - `dynamat.models.calibration.fit` — fits through `stress_np`
  - `dynamat.models.calibration.bounds` — reads `param_names` / `bounds_props` to derive corridors
  - `dynamat.mechanical.shpb.sim.material_cards` — maps model keys onto `*MAT_*` builders
  - `dynamat.models.calibration.pinn.forward` — solves from any `StressSource`

## Layout

| Module | Holds |
|--------|-------|
| `base.py` | `ConstitutiveModel` — the frozen registry descriptor (`key`, `family`, `param_names`, `display_name`, `bounds_props`, `bounds_class`, `stress_np`, `stress_torch`, `selector`); and `ParameterBounds` — the dict-backed `(lower, upper)` corridor the loader resolves and the optimizers consume. |
| `johnson_cook.py` | `jc_stress_np` + `jc_stress_torch` (the single-source equation, four numerical guards), `JC_PARAM_NAMES`, `JC_BOUNDS_PROPS`, and the `JOHNSON_COOK` instance. |
| `zerilli_armstrong.py` | `ZERILLI_ARMSTRONG_FCC` / `_BCC` descriptors — param sets (`{C1..C5,m}` / `{C1..C6,n}`), bounds predicates, `selector="crystal_structure"`, and the MAT_065 flow-stress backends `za_stress_{fcc,bcc}_{np,torch}`. |
| `registry.py` | `register_model` / `get_model` / `available_models` / `models_for_family`. |
| `stress_source.py` | `StressSource` interface + `FlowLaw` (a model bound to one parameter set) |
| `power_law.py` | `PowerLaw`, the `StressSource` read from a material's catalog values |

## Bounds + variant resolution (loader side)

`ConstitutiveModel` carries the ontology bindings the calibration loader
needs, so the loader never hard-codes a model's predicates:

- `bounds_props` — `param_name -> dyn:` predicate on the bounds card.
- `bounds_class` — the `dyn:` RDF class of the bounds-card individuals
  (`dyn:JCParameterBounds` / `dyn:ZAParameterBounds`).
- `selector` — the material descriptor that resolves a multi-variant
  family. `None` for Johnson-Cook (single variant); `"crystal_structure"`
  for Zerilli-Armstrong, which resolves the FCC vs BCC entry from the
  material's `dyn:hasCrystalStructure`. A `dyn:HCP` material has no
  Zerilli-Armstrong entry: the loader raises a `ValueError` naming the
  available variants.

`ParameterBounds` is keyed by `param_names` (item access — `bounds["A"]`;
the attribute bridge `bounds.A` is gone).  It also carries the card it was
read from (`source_uri`, `level`) and the checksum of that card's values
as read (`value_digest`, 2026-12-22); `used()` gives `{source_uri:
value_digest}`, what a calibration run records with its link to the card.

## Stress-backend contract

Every backend — Johnson-Cook and both Zerilli-Armstrong branches —
shares **one uniform signature**, so a single caller can drive any family:

```python
stress(theta, eps, edot, Tstar, ctx=DEFAULT_CONTEXT)
```

- `theta` is a `Mapping[str, value]` keyed by `param_names` — the **only**
  place that unpacks a model's parameters by name, so a model with a
  different parameter count needs no change at the call sites.
- `eps`, `edot`, `Tstar` are the per-point arrays (the pipeline currency;
  `Tstar` is homologous temperature).
- `ctx` is a `ModelContext` carrying the scalar context that *differs*
  between families:

  ```python
  ModelContext(edot_ref=1.0, T_room=293.0, T_melt=None, mu_coeffs=(1.0, 0.0, 0.0))
  ```

  Johnson-Cook reads only `ctx.edot_ref`. Zerilli-Armstrong (MAT_065) needs
  **absolute temperature** + the shear-modulus ratio, so it also uses
  `T_room`/`T_melt` (reconstructing `T = T_room + clip(Tstar,0,1)*(T_melt-T_room)`
  internally — the pipeline never leaves `Tstar`) and
  `mu_coeffs = (B1, B2, B3)` of `mu(T)/mu(293) = B1 + B2*T + B3*T**2`.
  `ctx.T_melt` **must** be set for ZA (raises otherwise); `mu_coeffs`
  defaults to `(1,0,0)` = temperature-independent shear modulus.

- `stress_np` takes/returns numpy arrays; `stress_torch` takes/returns
  torch tensors and carries gradients back to any `theta` value that
  `requires_grad`.

FCC and BCC are separate functions (their equations differ structurally —
see the module docstring). The two JC-delegating consumers (`jc_model.jc_stress`,
`parameter_layer.ParameterLayer`) keep their own public signatures and build a
`ModelContext` internally, so their ~40 downstream callers are unaffected.
The `mu(T)` `B1..B3` ontology/loader plumbing is still pending (P4b ships the
contract; the values default to T-independent until then).

## Torch stays optional

`jc_stress_torch` imports `torch` lazily (inside the function), so
importing this package — and the registry — never requires PyTorch.
The Fit numpy-only path stays torch-free.

## Usage

```python
from dynamat.models.constitutive import get_model, jc_stress_np

model = get_model("johnson_cook")          # ConstitutiveModel
theta = {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}
sigma = jc_stress_np(theta, eps, edot, Tstar, edot_ref=2000.0)
```

## Tests

- `tests/models/constitutive/test_johnson_cook.py` — JC reference-state
  sanity, numpy↔torch parity, torch differentiability, registry
  resolution, the JC/ZA bounds-metadata contracts, `models_for_family`,
  and the `ParameterBounds` container (item access only, `used()`).
- `tests/models/constitutive/test_zerilli_armstrong.py` — MAT_065 FCC/BCC
  hand-computed reference point, numpy↔torch parity, differentiability,
  and the documented branch asymmetry (mu scales the FCC thermal+strain
  block but only the BCC athermal hardening block).

The crystal-aware ZA bounds resolution (loader side) is exercised in
`tests/ontology/query/test_calibration_experiment_loader.py`. The two
JC-delegating consumers keep their own existing test modules
(`test_jc_model.py`, `test_jc_layer.py`) as the byte-identical oracle.
