# Fit IO

Single-function driver that assembles the calibration artefact trio and delegates RDF + JSON emission to the shared `calibration.io` writers.

## Role in the Platform

`models.calibration.fit.io.writer.write_outputs` is the package's only output-facing function.  Given the three result dataclasses (`FitResult`, `UncertaintyResult`, `DiagnosticsResult`) plus the source `CalibrationDataset`, it builds the activity / card / JSON input dicts in the shape `calibration.io`'s writers expect and invokes them in sequence.  A dataset with validation tests: the activity's config names them (`_config_with_validation_set`, the dataset winning over the caller's `config`) and the card states `DiagnosticsResult.validation_summary` over that set (H34).

Three files land in `output_dir/`:

- **`calibration_activity.ttl`** — `dyn:JCCalibrationActivity` with `dyn:hasMethod "SimplifiedFit"`, PROV-O timestamps + `used` test links + `generated` card link, `dyn:hasCalibrationConfig` BNode (DQV gates + loader data-window knobs), three `dyn:AnalysisFile` references for the trio.
- **`parameter_card.ttl`** — `dyn:JCParameterCard` with five JC parameter `qudt:QuantityValue` BNodes (each carrying `qudt:standardUncertainty`), the applicability ranges (`dyn:hasApplicableStrainRange` and its siblings, from `calibration.io.applicability_conditions`), six `dqv:QualityMeasurement` BNodes, `dyn:hasIdentifiabilityFlag_M`.
- **`training_card.json`** — pure-JSON reproducibility record carrying everything the TTL captures plus the full covariance + correlation matrices and the scipy optimiser diagnostics.

This package owns no RDF emission itself — every triple goes through `calibration.io.ttl_writer.CalibrationTTLWriter` or `calibration.io.json_writer.TrainingCardWriter`.  Adding a new applicability condition or DQV metric means updating the writer in `calibration.io` once; both the PINN and Fit methods pick it up automatically.

## Ontology Terms Used

None directly added at the writer-driver level — every URI emission goes through `calibration.io`.  This module provides:

- `dyn:hasMethod "SimplifiedFit"` on the activity.

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `write_outputs(fit_result, uncertainty_result, diagnostics_result, dataset, output_dir, ontology_manager, config=None, fit_config=None, *, created_by)` | function | Write activity TTL + parameter-card TTL + training-card JSON.  When `fit_config` is provided, the activity TTL also emits a `dyn:SimplifiedFitHyperparameterConfig` BNode.  `created_by` (the `dyn:User` URI) is required: it becomes `dyn:hasCreatedBy` on both records and the activity's `dyn:hasUser`; `ValueError` without it. |

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.models.calibration.fit.io import write_outputs

om = OntologyManager()
paths = write_outputs(
    fit_result=fit_result,
    uncertainty_result=uncertainty,
    diagnostics_result=diagnostics,
    dataset=dataset,
    output_dir="./output/A356_simplified",
    ontology_manager=om,
    created_by="dyn:User_ErwinCazares",
    config={
        "stress_drop_fraction": 0.80,
        "min_stress_threshold": 10.0,
        "min_strain_threshold": 0.005,
        "quality_measurement_criteria": {"dyn:Metric_FBC_Plateau": (">=", 0.8)},
    },
)
print(paths["activity_ttl"])    # → output/A356_simplified/calibration_activity.ttl
print(paths["parameter_card_ttl"])
print(paths["training_card_json"])
```

## Dependencies

**Upstream**:
- `numpy` — only used to compute per-test mean strain rate for the JSON.
- `dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter` — emits both TTL files.
- `dynamat.models.calibration.io.json_writer.TrainingCardWriter` — emits the JSON.
- `dynamat.models.calibration.fit.core.jc_model.PARAM_NAMES` — used to assemble the bounds dict in canonical order.
- `dynamat.ontology.OntologyManager` — required by `CalibrationTTLWriter`.

**Downstream consumers**:
- `notebooks/JC-PINN/JC_Simplified_Fit.ipynb` — the only runtime consumer today.

## Notes

- **Decision 8 contract.**  `ontology_manager` is **required** (positional argument).  The shared writers raise `ValueError` if it's `None`.  No legacy fallback — pre-Decision-8 notebook patterns will fail at construction.
- **Prefixed URIs in applicability conditions** (Tier-C B, closed 2026-05-13).  The earlier era used full HTTP URIs (`http://qudt.org/vocab/quantitykind/DimensionlessRatio`) with a comment that `CalibrationTTLWriter._uri()` only resolved `dyn:` and `http://`.  The writer's `_uri()` now delegates to `NamespaceManager.resolve_prefixed_uri` which handles any prefix the manager knows about — including `qkdv:` and `unit:` — so the workaround is gone and the file uses prefixed forms consistent with the rest of the calibration vocab.
- **JSON sanitisation handled upstream.**  `numpy.ndarray` values (covariance + correlation matrices) pass straight through to `TrainingCardWriter`; that writer's `_sanitize` + `_json_default` handle the conversion.  Don't try to `.tolist()` here.
- **Method label is hard-coded** as `"SimplifiedFit"` in two places (activity `dyn:hasMethod` value + JSON `method` field).  Both shadow the ontology individual `dyn:SimplifiedFit` defined in `class_individuals/jc_calibration_individuals.ttl`.  Renaming the ontology individual requires updating both call sites.
- **SimplifiedFit hyperparameter schema** (closed 2026-05-13).  The writer's `_write_hyperparameter_config` dispatches by `data["method"]` against `_SCHEMA_SPECS` — `"PINN"` writes a `dyn:PINNHyperparameterConfig` BNode, `"SimplifiedFit"` writes a `dyn:SimplifiedFitHyperparameterConfig` BNode shadowing every `JCFitConfig` field via the ontology's `gui:hasFieldName` annotations.  Callers wanting the SimplifiedFit hyperparameter BNode emitted pass the `JCFitConfig` instance through `write_outputs(..., fit_config=config)`; omit the arg to skip emission (legacy behaviour preserved).

## See Also

- `src/dynamat/models/calibration/io/README.md` — the shared writers.
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — the PINN equivalent caller (same dict shape).
- `src/dynamat/ontology/class_individuals/jc_calibration_individuals.ttl` — `dyn:SimplifiedFit` method individual.
