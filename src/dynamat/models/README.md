# DynaMat Constitutive-Model Calibration

Sibling packages that share a single calibration RDF schema and the matching `TrainingConfig` ontology coupling.

## Role in the Platform

`dynamat.models` is where constitutive-model calibration lives.  The **method** (PINN / simplified nonlinear-LS fit) is orthogonal to the **model** (Johnson-Cook / Zerilli-Armstrong): every method fits whichever model the activity selected.  The constitutive equations sit in `constitutive/`; the calibration methods + their shared persistence sit under the `calibration/` umbrella:

| Subpackage / module | Purpose | Detailed README |
|---|---|---|
| **`constitutive/`** | Flow-stress equations + parameter registry (Johnson-Cook, Zerilli-Armstrong FCC/BCC); `stress_np`/`stress_torch` backends keyed by `param_names` | [`constitutive/README.md`](constitutive/README.md) |
| **`calibration/pinn/`** | Physics-Informed Neural Network calibration (the `dyn:PINN` method) — 3-phase curriculum, separable network + differentiable constitutive layer, cluster-robust parameter SE + identifiability, multi-seed ensembles, forward solver | [`calibration/pinn/README.md`](calibration/pinn/README.md) |
| **`calibration/fit/`** | Baseline simplified-fit calibration via `scipy.optimize.least_squares` (the `dyn:SimplifiedFit` method).  No PyTorch dependency; produces the same RDF + JSON artefacts as the PINN path | [`calibration/fit/README.md`](calibration/fit/README.md) |
| **`calibration/io/`** | Shared RDF (TTL) + JSON writers (`CalibrationTTLWriter`, `EnsembleTTLWriter`, `TrainingCardWriter`).  Cross-method source of truth for the activity / parameter-card schema | [`calibration/io/README.md`](calibration/io/README.md) |
| **`calibration_defaults.py`** | Flat module of DQV gating defaults: `MEASUREMENT_CRITERIA_DEFAULTS` (numeric metric gates) + `ASSESSMENT_CRITERIA_DEFAULTS` (annotation-presence gates).  Re-exported from `dynamat.models` for notebook + GUI discoverability | n/a |

**Both calibration methods are peer consumers of `calibration/io`, not parent / child packages.**  Adding a third method (e.g. a Bayesian fit) means another consumer of these same writers, not a new RDF schema.  When the schema evolves (new parameter, new applicability condition, new DQV metric), update once in `calibration/io/` and both methods inherit it.

## Ontology Terms Used

None directly at the package root — every URI is consumed inside the subpackages.  See `calibration/io/README.md` for the full inventory of writes (`dyn:JCCalibrationActivity`, `dyn:JCParameterCard`, `dyn:PINNHyperparameterConfig`, `dyn:CalibrationConfig`, the three ensemble DQV metric URIs, the QV BNode shape used everywhere).

## Public API

Eager (no torch / scipy dependency):

| Symbol | Kind | Purpose |
|---|---|---|
| `MEASUREMENT_CRITERIA_DEFAULTS` | dict | `{metric_uri: (operator, threshold)}` DQV numeric gates used by the loader |
| `ASSESSMENT_CRITERIA_DEFAULTS` | dict | `{annotation_uri: True/False}` DQV annotation-presence gates |

Subpackages are explicit imports — there's no lazy magic at the `dynamat.models` level.  Each subpackage owns its own lazy-import facade where torch dependencies live; consumers reach into them with full paths:

```python
from dynamat.models import MEASUREMENT_CRITERIA_DEFAULTS, ASSESSMENT_CRITERIA_DEFAULTS

# Calibration writers (shared schema; torch-free)
from dynamat.models.calibration.io import (
    CalibrationTTLWriter, EnsembleTTLWriter, TrainingCardWriter, JC_PARAM_MAP,
)

# PINN training (requires torch on first attribute access)
from dynamat.models.calibration.pinn import TrainingConfig, PINNTrainer, EnsembleRunner

# Simplified fit baseline (requires scipy)
from dynamat.models.calibration.fit import fit_jc_parameters, write_outputs
```

## Dependencies

**Upstream**:
- `dynamat.ontology` — every writer requires an `OntologyManager` at construction (Decision 8); `calibration_defaults` URIs match what the ontology declares.

**Downstream consumers**:
- `dynamat.gui.widgets.analysis.strength_model_calibration` — GUI wizard driving the PINN trainer in a background thread.
- Notebooks under `notebooks/JC-PINN/` — interactive calibration + ensemble + evaluation walk-throughs.

## Notes

- **Shared schema, peer consumers.**  Closed Decision 6 (2026-05-13): `calibration.pinn.io` was deleted; the three writer modules now live in `calibration/io/`.  `calibration/pinn/__init__` re-exports the four eager symbols (`CalibrationTTLWriter`, `EnsembleTTLWriter`, `TrainingCardWriter`, `JC_PARAM_MAP`) so existing import sites don't break, but new code should import from `dynamat.models.calibration.io` directly.
- **Ontology-driven hyperparameter map.**  Closed Tier-C I (2026-05-13): `_PINN_HYPERPARAMETER_MAP` was deleted from the writer.  Each `dyn:PINNHyperparameterConfig` property now carries `gui:hasFieldName "<TrainingConfig field>"`; the writer SPARQL-queries them at write time + uses each property's `rdfs:range` as the literal datatype.  Adding a hyperparameter requires the `TrainingConfig` field + the ontology property — no writer edit unless non-default value coercion is needed.
- **DQV defaults are notebook-shaped.**  The current defaults match what the calibration notebook reaches for first; they're not enforced gates.  Both notebooks override them with material-specific criteria (e.g. `FBC_Plateau >= 0.70` for SS316).  Treat the defaults as a starting point, not a contract.

## See Also

- `src/dynamat/ontology/class_properties/hyperparameter_config_class.ttl` — ontology source of truth for the hyperparameter schema.
- `src/dynamat/ontology/query/calibration_experiment_loader.py` — `CalibrationExperimentLoader` consumes the DQV defaults via its `quality_measurement_criteria` / `quality_assessment_criteria` kwargs.
- `memory/project_jcpinn_doc_pass_plan.md` — doc-pass plan + per-file commit log covering Decisions 6 + 10 and Tier-C I.
