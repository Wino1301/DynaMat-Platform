# constitutive — model-agnostic flow-stress registry

Single-source home for constitutive (flow-stress) equations and the
registry that lets the calibration pipeline treat a model as **data**
(a `ConstitutiveModel` descriptor) rather than hard-coded equation
calls. Today it holds Johnson-Cook; it is the seam through which
Zerilli-Armstrong (FCC/BCC) and any future model plug in.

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
| `base.py` | `ConstitutiveModel` — the frozen registry descriptor (`key`, `family`, `param_names`, `display_name`, `stress_np`, `stress_torch`). |
| `johnson_cook.py` | `jc_stress_np` + `jc_stress_torch` (the single-source equation, four numerical guards), `JC_PARAM_NAMES`, and the `JOHNSON_COOK` instance. |
| `registry.py` | `register_model` / `get_model` / `available_models`. |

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
differentiability, and registry resolution. The two delegating
consumers keep their own existing test modules
(`test_jc_model.py`, `test_jc_layer.py`) as the byte-identical oracle.
