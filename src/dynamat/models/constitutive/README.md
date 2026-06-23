# constitutive — model-agnostic flow-stress registry

Single-source home for constitutive (flow-stress) equations and the
registry that lets the calibration pipeline treat a model as **data**
(a `ConstitutiveModel` descriptor) rather than hard-coded equation
calls. Johnson-Cook ships with both stress backends; Zerilli-Armstrong
(FCC/BCC) is registered with its bounds/selector metadata (the MAT_065
stress equation lands in P4). This is the seam through which any future
model plugs in.

## Why it exists

Before this package the Johnson-Cook equation lived twice — a numpy
copy in `JC_fit/core/jc_model.py` and a torch copy in
`JC_PINN/core/jc_layer.py` — kept in sync by hand. Both now **delegate**
to the one implementation here, so a single edit changes both backends
and a parameter vector evaluates identically whichever method produced
it.

## Layout

| Module | Holds |
|--------|-------|
| `base.py` | `ConstitutiveModel` — the frozen registry descriptor (`key`, `family`, `param_names`, `display_name`, `bounds_props`, `bounds_class`, `stress_np`, `stress_torch`, `selector`); and `ParameterBounds` — the dict-backed `(lower, upper)` corridor the loader resolves and the optimizers consume. |
| `johnson_cook.py` | `jc_stress_np` + `jc_stress_torch` (the single-source equation, four numerical guards), `JC_PARAM_NAMES`, `JC_BOUNDS_PROPS`, and the `JOHNSON_COOK` instance. |
| `zerilli_armstrong.py` | `ZERILLI_ARMSTRONG_FCC` / `_BCC` descriptors — param sets (`{C1..C5,m}` / `{C1..C6,n}`), bounds predicates, `selector="crystal_structure"`. Stress backends are `None` until P4. |
| `registry.py` | `register_model` / `get_model` / `available_models` / `models_for_family`. |

## Bounds + variant resolution (loader side)

`ConstitutiveModel` carries the ontology bindings the calibration loader
needs, so the loader never hard-codes a model's predicates:

- `bounds_props` — `param_name -> dyn:` predicate on the bounds card.
- `bounds_class` — the `dyn:` RDF class of the bounds-card individuals
  (`dyn:JCParameterBounds` / `dyn:ZAParameterBounds`).
- `selector` — the material descriptor that resolves a multi-variant
  family. `None` for Johnson-Cook (single variant); `"crystal_structure"`
  for Zerilli-Armstrong, which resolves the FCC vs BCC entry from the
  material's `dyn:hasCrystalStructure`.

`ParameterBounds` is keyed by `param_names` (item access — `bounds["A"]`).
A transition shim (`__getattr__`) bridges legacy attribute access
(`bounds.A`) for the writer/GUI consumers until they migrate (P5/P6).

## Stress-backend contract

Both backends share the signature:

```python
stress(theta, eps, edot, Tstar, edot_ref=1.0)
```

- `theta` is a `Mapping[str, value]` keyed by `param_names` — the **only**
  place that unpacks a model's parameters by name, so a model with a
  different parameter count needs no change at the call sites.
- `stress_np` takes/returns numpy arrays; `stress_torch` takes/returns
  torch tensors and carries gradients back to any `theta` value that
  `requires_grad`.

## Torch stays optional

`jc_stress_torch` imports `torch` lazily (inside the function), so
importing this package — and the registry — never requires PyTorch.
The JC_fit numpy-only path stays torch-free.

## Usage

```python
from dynamat.models.constitutive import get_model, jc_stress_np

model = get_model("johnson_cook")          # ConstitutiveModel
theta = {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}
sigma = jc_stress_np(theta, eps, edot, Tstar, edot_ref=2000.0)
```

## Tests

`tests/models/constitutive/test_johnson_cook.py` — reference-state
sanity, numpy↔torch parity on a strain/rate/temperature grid, torch
differentiability, registry resolution, the JC/ZA bounds-metadata
contracts, `models_for_family`, and the `ParameterBounds` container +
attribute-bridge. The crystal-aware ZA bounds resolution (loader side)
is exercised in
`tests/ontology/query/test_calibration_experiment_loader.py`. The two
delegating consumers keep their own existing test modules
(`test_jc_model.py`, `test_jc_layer.py`) as the byte-identical oracle.
