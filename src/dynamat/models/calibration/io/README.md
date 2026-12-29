# PINN IO

RDF (Turtle) + JSON persistence bridge — turns a calibration run's in-memory dicts into on-disk artefacts.

## Role in the Platform

`models.calibration.io` is where in-memory dicts from `ensemble.runner._run_single_seed` and `_aggregate` become persistent artefacts on disk.  Three writers, two output formats, one shared QV-BNode convention:

1. **`ttl_writer.py`** — `CalibrationTTLWriter` produces the per-seed TTL pair:
   - `<seed_dir>/calibration_activity.ttl` (one `dyn:JCCalibrationActivity` with `dyn:CalibrationConfig` + `dyn:PINNHyperparameterConfig` BNodes + `dyn:AnalysisFile` references)
   - `<seed_dir>/parameter_card.ttl` (one `dyn:JCParameterCard` carrying the 5 JC parameter `qudt:QuantityValue` BNodes with `qudt:standardUncertainty`, applicability conditions, DQV measurements, `dyn:hasIdentifiabilityFlag_M`)
   
   Owns one canonical lookup table:
   - **`JC_PARAM_MAP`** — `{A, B, n, C, m}` → `(ontology_property, quantity_kind_uri, unit_uri)`.  The single source of truth for the JC-parameter → ontology mapping; consumed by both TTL writers.

   Both method-specific schemas (`dyn:PINNHyperparameterConfig`, 35 properties; `dyn:SimplifiedFitHyperparameterConfig`, 5 properties) are driven by the ontology directly — `CalibrationTTLWriter._load_hyperparameter_schema` SPARQL-queries every property carrying a `gui:hasFieldName "<dataclass field>"` annotation at write time and uses each property's `rdfs:range` URI as the literal datatype.  Dispatch is by `data["method"]` against the module-level `_SCHEMA_SPECS` registry — each spec names the ontology class and the optional domain-free addenda (e.g. `dyn:hasSeed` for PINN, which is reused across two classes).  Two code-side adjuncts remain: `_CONVERTER_OVERRIDES` for the four PINN fields that need non-trivial value coercion (`branch_dims`/`coupling_dims` tuple-to-comma-string + `sigmoid_corridor` low/high extraction), and `_XSD_DEFAULT_PY` for the natural Python coercion implied by each XSD range URI.
   
   QV BNode creation routes through `dynamat.gui.parsers.rdf_core.create_quantity_value` (Decision 7 of the doc pass) — the canonical platform helper used by every other RDF-emitting module.  The `_jc_param_qv` wrapper filters NaN uncertainties and lets `rdf_core` handle everything else (numericValue / unit / quantity-kind / standardUncertainty triples).

2. **`ensemble_writer.py`** — `EnsembleTTLWriter` **inherits from** `CalibrationTTLWriter` (Decision 7 + Tier-C B of the doc pass).  Inheritance gives the ensemble writer free access to the parent's URI resolution (`_uri`), QV builder (`_jc_param_qv`), calibration-config writer, applicability-condition writer, DQV-measurement writer, and analysis-files writer.  The only ensemble-specific code is the two `write_ensemble_*` driver methods that:
   - Emit `dyn:EnsembleCalibrationActivity` with `dyn:hasEnsembleSize` + `prov:wasInformedBy` links to each per-seed activity, test and analysis + `prov:generated` link to the ensemble card.
   - Emit `dyn:EnsembleParameterCard` whose JC parameter QV BNodes carry **both** `qudt:standardUncertainty` **and** `dyn:hasEnsembleIQR`, both set to the across-seed inter-quartile range (policy 2026-08-05; the README previously said the standard uncertainty was the median seed's Hessian SE, which it stopped being on that date).  The card names the estimator via `dyn:hasUncertaintySource "ensemble_iqr"` (`SOURCE_ENSEMBLE_IQR`), emitted unconditionally because this writer has exactly one uncertainty policy — the caller cannot override it.  Plus `prov:hadMember` links to each per-seed card and three DQV metrics (`ParamSpreadMetric` / `SurfaceUncertaintyMetric` / `AdequacyConcordanceMetric`).

3. **`json_writer.py`** — `TrainingCardWriter` produces `training_card.json`, a pure-JSON reproducibility record.  Same data the TTL writers capture, but serialised for tools that don't speak RDF (notebooks, plotting, MAT_224 pipelines).  Numpy types in the input dict are deep-converted to native Python types via `_sanitize` (recursive walk over dicts + lists) and `_json_default` (fallback for the few types the recursive walk doesn't reach, e.g. `np.ndarray` nested inside another `np.ndarray`).  No ontology coupling.

4. **`quality_metrics.py`** — `QUALITY_METRICS`, the one table from assessment-summary keys to the `dyn:*Metric` individuals a card states as `dqv:QualityMeasurement`s (the six fit-quality metrics, `FIT_QUALITY_METRICS`, then the nineteen Surface Physicality gate values).  `quality_measurements(summary)` gives every card writer its payload (fit diagnostics, PINN runner and consensus, the wizard, the seed-card rewrite); `quality_summary(values)` gives the run-folder loader the summary keys back from a card; `validation_measurements(summary, set_uri)` gives the fit-quality values over the run's validation set.

5. **`run_names.py`** — parses and presents the run-name identity token (`{MODEL}{METHOD}_{material}_{NNN}`, e.g. `JCPINN_SS316_003`) that the writers above embed verbatim in every folder name, filename prefix, and card / activity URI.  Pure string work, no ontology or filesystem access.  It owns `RUN_NAME_RE`, which the calibration writer imports rather than re-spelling, so the minting side and the parsing side cannot drift.  Added 2026-08-07 when the FEA comparison plot became a second consumer: a plot legend has no other way to tell a JC-PINN curve from a ZA-Fit one, because the run name is the only place the model and method survive.

Both TTL writers **require** an `OntologyManager` at construction (Decision 8 of the doc pass).  The writer reads namespaces + prefix bindings from `ontology_manager.namespace_manager`; passing `None` raises `ValueError` loudly so callers can't silently fall back to a hardcoded namespace map.

## Ontology Terms Used

**Classes**:
- `dyn:JCCalibrationActivity` — per-seed PROV-O activity.
- `dyn:EnsembleCalibrationActivity` — ensemble-level PROV-O activity for Johnson-Cook (`dyn:ZAEnsembleCalibrationActivity` for Zerilli-Armstrong); the writer takes the class from the model's `ensemble_activity_class`.  Both subclass their model's single-seed activity and the model-agnostic `dyn:EnsembleAggregationActivity`, the domain of `dyn:hasEnsembleSize`.
- `dyn:JCParameterCard` — per-seed fitted-parameters output.
- `dyn:EnsembleParameterCard` — consensus output across N seeds for Johnson-Cook (`dyn:ZAEnsembleParameterCard` for Zerilli-Armstrong); the writer takes the class from the model's `ensemble_card_class`.  Both subclass their model's single-seed card and the model-agnostic `dyn:EnsembleAggregationCard` (a `prov:Collection`), which with `dyn:EnsembleAggregationActivity` forms the `owl:unionOf` domain of `dyn:hasEnsembleSize`, so the size stamped on both the activity and the card is in-domain for every model.
- `dyn:CalibrationConfig` — BNode carrying DQV gating + weighting parameters.
- `dyn:PINNHyperparameterConfig` — BNode carrying the 33-field training config.
- `dyn:AnalysisFile` — referenced CSV outputs with `dyn:hasFilePath`.
- `qudt:QuantityValue` — every point measurement (parameter values, reference strain rate).
- `dyn:BoundsQuantityValue` — the applicability-range corridor BNode (`qudt:lowerBound` / `qudt:upperBound`); a sibling of `qudt:QuantityValue`, not a subclass.
- `dyn:DeterminedValue` / `dyn:SpecifiedValue` — value roles: the fitted parameters and the applicability corridors are determined, the reference strain rate is specified.  The writer passes no property to `rdf_core`, so `_jc_param_qv` takes the role as a required argument.

**Properties** (per-seed activity):
- `dyn:hasMethod`, `dyn:hasSeed`, `dyn:usedJCBounds` / `dyn:usedZABounds` (single runs, ensembles and their seeds), `dyn:hasCalibrationConfig`, `dyn:hasHyperparameterConfig`, `dyn:hasMeasurementCriterion`, `dyn:hasMetric`, `dyn:hasOperator` (the criterion node's comparison-operator string), `dyn:hasThreshold`, `dyn:hasMinStressThreshold`, `dyn:hasMinStrainThreshold`, `dyn:hasStressDropFraction`, `dyn:hasSpecimenBatchFilter`.

**Properties** (activity and card, every writer entry-point):
- `dyn:hasCreatedBy`, `dyn:hasCreatedDate`, `dyn:hasAppVersion`, `dyn:hasModifiedBy`, `dyn:hasModifiedDate` on both, and `dyn:hasUser` (the operator, set to the creator) on the activity.  `created_by` is required in every payload: `_write_entity_metadata` raises `ValueError` without it (review finding H8); `created_date` defaults to `timestamp` or the write moment, `app_version` to `Config.VERSION`.
- On the activity only: `dyn:hasSoftware` (`dyn:DynaMat_Platform`), `dyn:hasAppCommit` and, for uncommitted edits, `dyn:hasUncommittedChanges true` — the running code (`Config.CODE`), which is the code a calibration computed now ran with.  The writers describe a new run; a stored run written again without training gets its own provenance put back by the caller (`calibration_writer._run_facts_kept`).

**Properties** (parameter card):
- `dyn:forMaterial`, `dyn:isActive`, `dyn:hasIdentifiabilityFlag_M`, `dyn:hasApplicableStrainRange` / `dyn:hasApplicableStrainRateRange` / `dyn:hasApplicableTstarRange` (sub-properties of `dyn:hasApplicabilityCondition`), `dyn:hasJCYieldStrength`, `dyn:hasHardeningConstant`, `dyn:hasJCHardeningExponent`, `dyn:hasStrainRateCoefficient`, `dyn:hasThermalSofteningCoefficient` (A/n are gray-zone JC subproperties of the shared material parents).

**Properties** (ensemble-only):
- `dyn:hasEnsembleSize`, `dyn:hasEnsembleIQR` (on each JC parameter QV BNode), `dyn:ParamSpreadMetric`, `dyn:SurfaceUncertaintyMetric`, `dyn:AdequacyConcordanceMetric`.

**PROV-O**:
- `prov:startedAtTime`, `prov:endedAtTime`, `prov:used`, `prov:generated`, `prov:wasGeneratedBy`, `prov:wasInformedBy`, `prov:hadMember`, `prov:qualifiedUsage` / `prov:Usage` / `prov:entity` (one per input file, with `dyn:hasChecksum` / `dyn:hasChecksumAlgorithm`).

**QUDT** (point values via `rdf_core.create_quantity_value`; corridors via `rdf_core.create_bounds_quantity_value` from `_write_applicability_condition`):
- `qudt:numericValue`, `qudt:unit`, `qudt:hasQuantityKind`, `qudt:standardUncertainty`, `qudt:lowerBound`, `qudt:upperBound`.

**DQV**:
- `dqv:hasQualityMeasurement`, `dqv:isMeasurementOf`, `dqv:value`.

**GUI**:
- `gui:hasVisualizationType` (on `dyn:AnalysisFile` instances).

## Public API

| Symbol | Kind | Purpose |
|---|---|---|
| `CalibrationTTLWriter` | class | Per-seed `dyn:JCCalibrationActivity` + `dyn:JCParameterCard` writer; carries `JC_PARAM_MAP` + ontology-driven hyperparameter schema loader + shared private helpers |
| `EnsembleTTLWriter` | class | Inherits `CalibrationTTLWriter`; adds `write_ensemble_activity` + `write_ensemble_parameter_card` for the ensemble pair |
| `TrainingCardWriter` | class | Pure-JSON reproducibility-card writer (no ontology coupling) |
| `JC_PARAM_MAP` | dict | `{A,B,n,C,m}` → `(ontology_prop, quantity_kind_uri, unit_uri)`; shared between both TTL writers |
| `quality_measurements(summary)` | function | A card's `dqv_metrics` payload from an assessment summary, in `QUALITY_METRICS` order; an absent or `None` value is not stated |
| `quality_summary(values)` | function | Metric local name → value (as read off a card) back to summary keys; a metric outside the table is left out |
| `validation_measurements(summary, set_uri)` | function | The six fit-quality values over the run's validation set (`validation_summary`), each `computed_on` the set; none when nothing was held out |
| `validation_set_uri(activity_uri)` | function | `<run>_CalibActivity` → `<run>_ValidationSet`: the `dyn:ValidationSet` node the activity's config names and the card's validation values are `dqv:computedOn` |
| `RUN_NAME_RE` | regex | Canonical run-name pattern; imported by the calibration writer so minting and parsing share one spelling |
| `RunName` | NamedTuple | Decomposed run name — `model` / `method` / `material` / `sequence` / `is_ensemble` |
| `parse_run_name(name)` | function | `RunName` or `None`; never raises on a name that predates the scheme |
| `run_display_label(name)` | function | `"JCPINN_SS316_003"` → `"JC-PINN 003"` (ensembles get `E001`); material dropped as context-fixed |
| `renumbered_run_name(name, sequence)` | function | `"JCPINN_SS316_287"`, `3` → `"JCPINN_SS316_003"`; substitutes the `NNN` field and nothing else, so a renumber cannot move a run between materials, models or counters. `None` for an unparseable name or a sequence outside 1-999 |
| `card_local_name(run_name)` | function | `<run>` → `<run>_CalibCard`; the inverse of `run_name_from_card_uri`, for a caller holding only a folder name that needs to ask referential-integrity questions about its card |
| `run_name_from_card_uri(uri)` | function | `dyn:<run>_CalibCard` → `<run>`; how a downstream `prov:used` link recovers the run identity |
| `applicability.applicability_conditions(dataset)` | function | A card's `applicability` payload: the strain, strain-rate and T* ranges of its dataset |
| `applicability.read_ranges(graph, card)` | function | The ranges a card states, as `ApplicabilityRanges` (falsy for a card that states none) |
| `applicability.check_history(ranges, strain=, strain_rate=, tstar=, window=)` | function | `RangeWarning`s for a history out of a card's ranges (Shot Predictor, FEA Batch Runner) |
| `applicability.check_value(ranges, quantity, value)` | function | A `RangeWarning` for one value out of a range, else `None` (Forward Predictions grid) |
| `applicability.check_span(card, dataset)` | function | `RangeWarning`s for a dataset wider than the span a bounds card was derived over |

## Usage

```python
from pathlib import Path
from dynamat.ontology import OntologyManager
from dynamat.models.calibration.io import (
    CalibrationTTLWriter, EnsembleTTLWriter, TrainingCardWriter,
)

om = OntologyManager()

# Per-seed TTL pair
writer = CalibrationTTLWriter(om)
writer.write_activity({
    "activity_id": "CALIB_A356_s1",
    "method": "PINN",
    "seed": 42,
    "material_uri": "dyn:A356",
    "test_uris": ["dyn:T1", "dyn:T2"],
    "card_uri": "dyn:PARAM_A356_s1",
    "training_config": cfg,           # TrainingConfig instance
    "config": {                       # calibration config dict
        "quality_measurement_criteria": {"dyn:Metric_FBC_Plateau": (">=", 0.8)},
        "stress_drop_fraction": 0.80,
        "min_stress_threshold": 10.0,
        "min_strain_threshold": 0.005,
    },
    "analysis_files": [
        {"uri": "CALIB_A356_s1_epoch_metrics",
         "label": "Per-epoch CSV", "path": "logs/epoch_metrics.csv"},
    ],
    "timestamp": "2026-05-11T10:00:00",
    "created_by": "dyn:User_ErwinCazares",   # required
}, Path("runs/A356_seed42/calibration_activity.ttl"))

writer.write_parameter_card({
    "card_id": "PARAM_A356_s1",
    "material_uri": "dyn:A356",
    "activity_uri": "dyn:CALIB_A356_s1",
    "seed": 42,
    "is_active": False,
    "jc_params": {"A": 130.0, "B": 175.0, "n": 0.28, "C": 0.026, "m": 1.05},
    "standard_errors": {"A": 5.2, "B": 8.1, "n": 0.005, "C": 0.001, "m": 0.02},
    "applicability": [...],
    "dqv_metrics": [...],
    "identifiability_flag_m": "identified",
    "created_by": "dyn:User_ErwinCazares",   # required
}, Path("runs/A356_seed42/parameter_card.ttl"))

# Ensemble pair (subclass — same constructor, two extra methods)
ens_writer = EnsembleTTLWriter(om)
ens_writer.write_ensemble_activity(...)
ens_writer.write_ensemble_parameter_card(...)

# JSON sibling
json_writer = TrainingCardWriter()
json_writer.write({...}, Path("runs/A356_seed42/training_card.json"))
```

The typical call sequence inside `EnsembleRunner._run_single_seed` is: `write_activity` → `write_parameter_card` → `TrainingCardWriter.write` per seed.  After all seeds complete, `_write_ensemble_outputs` invokes the ensemble writers exactly once.

## Dependencies

**Upstream** (imports from):
- `rdflib` — `Graph`, `Literal`, `URIRef`, `BNode`, `RDF`, `RDFS`, `XSD`, `OWL` namespaces.
- `dynamat.gui.parsers.rdf_core.create_quantity_value` — canonical platform QV BNode builder (Decision 7).
- `dynamat.ontology.OntologyManager` — TYPE_CHECKING only; required at runtime.
- `dynamat.models.calibration.pinn.core.config.TrainingConfig` — TYPE_CHECKING only (the hyperparameter map dispatches on field names, not types).
- `numpy` — type sanitisation in `TrainingCardWriter._sanitize` / `_json_default`.
- `json`, `csv`, `pathlib`, `datetime`, `math`, `logging` — stdlib.

**Downstream** (imported by):
- `dynamat.models.calibration.pinn.__init__` — re-exports `CalibrationTTLWriter` + `EnsembleTTLWriter` + `TrainingCardWriter` lazily.
- `dynamat.models.calibration.pinn.ensemble.runner` — primary in-tree consumer.  Calls both TTL writers + the JSON writer per seed and once per ensemble.
- `dynamat.gui.widgets.analysis.strength_model_calibration.pages.results_page` — "Save Card" GUI flow uses `CalibrationTTLWriter` directly.
- `dynamat.models.calibration.fit.io.writer` — sibling-package consumer (Decision 6, closed — Fit's writer assembles the input dicts and delegates every RDF emission to the writers here as the shared calibration schema).

## Notes / Gotchas

- **`OntologyManager` is mandatory at construction (Decision 8).**  Both TTL writers raise `ValueError` on `None` so callers can't silently fall back to a hardcoded namespace map.  The error message points the caller at `ontology_manager.namespace_manager` as the resolution source.
- **`EnsembleTTLWriter` inherits from `CalibrationTTLWriter` (Tier-C B).**  Constructor signature + behaviour identical.  The parent's `_uri` / `_jc_param_qv` / `_write_calibration_config` / `_write_applicability_condition` / `_write_dqv_measurement` / `_write_analysis_files` helpers are reused as-is; the only ensemble-specific code is the two ``write_ensemble_*`` methods.
- **Shared `_write_analysis_files` helper** (introduced in C5 close-out) consolidates the 12-line `dyn:AnalysisFile` BNode block that was duplicated between `write_activity` and `write_ensemble_activity`.  Same triples now flow from one helper — any future change to the analysis-file shape lands in one place.
- **A run uses files and is informed by tests (2026-12-19).**  A test and its analysis are activities, so a run names them with `prov:wasInformedBy` (payload `test_uris` and `analyses`, from `CalibrationDataset.used_analyses()`); an input of a run is an entity, so `prov:used` names the processed CSVs.  `dynamat.ontology.run_inputs` writes the links (`write_run_inputs`) and is the one reader of a run's tests (`run_tests`): it also finds them in a run written before, which names them with `prov:used`, and never takes a member of an ensemble or a parent run for one.  Each test may come without its file or its analysis.
- **A run records the files it read (2026-12-15).**  The payload's `used_files` (`CalibrationDataset.used_files()`: the processed CSV of each included test, named after its version, and its SHA-256, taken from the bytes that were parsed) becomes one `prov:used` and one `prov:qualifiedUsage` per file.  The checksum sits on the usage, not on the file node: it says what this run read, while the test's own record says what the file is now.  Excluded tests are not recorded.  Saving the run (the wizard's `finalize_calibration_export`, not the staging) keeps a copy of each version it read (`dynamat.ontology.kept_analyses`); a test analysed again before that stays listed, without its file.  Reopening a run compares the two (`dynamat.ontology.payload_checksum.compare_run_inputs`); a run written before this has none and loads as before.
- **QV BNode creation routes through `rdf_core.create_quantity_value` (Decision 7).**  `_jc_param_qv` is a thin wrapper that filters NaN uncertainties and forwards the rest to the shared helper.  Direct `rdflib`-level QV construction is **not** used here — keeps the QV shape consistent with the platform-wide convention.
- **Applicability conditions are typed `dyn:BoundsQuantityValue` and written by the shared corridor writer.**  `_write_applicability_condition` maps the payload's `lower` / `upper` keys onto `rdf_core.create_bounds_quantity_value` (the writer behind `BoundsQuantityValueWidget` and the bounds-derivation cards) and links the node with the property the condition names.  Both endpoints are required and `lower < upper` is enforced at write time, which is what `dyn:BoundsQuantityValueShape` demands on export anyway.  The node is never `qudt:QuantityValue`: that class's shape requires a `qudt:numericValue`.
- **`JC_PARAM_MAP` is the single source of truth for the JC-parameter → ontology mapping.**  Module-scope dict at `ttl_writer.py`; consumed by both `CalibrationTTLWriter.write_parameter_card` and `EnsembleTTLWriter.write_ensemble_parameter_card`.  Adding a new bounded calibration parameter to the PINN requires updating this table + the ontology property definitions + the SHACL shape; today the mapping is hand-maintained.
- **Hyperparameter schemas are driven by the ontology (Tier-C I + E, closed 2026-05-13).**  Both `dyn:PINNHyperparameterConfig` (35 properties) and `dyn:SimplifiedFitHyperparameterConfig` (5 properties) carry `gui:hasFieldName "<dataclass field>"` on each property.  `CalibrationTTLWriter._load_hyperparameter_schema(spec)` SPARQL-queries them at write time using each property's `rdfs:range` as the literal datatype; `_write_hyperparameter_config` dispatches by `data["method"]` against the module-level `_SCHEMA_SPECS` registry.  Code-side adjuncts: `_CONVERTER_OVERRIDES` for the four PINN fields needing non-trivial value coercion (`branch_dims`/`coupling_dims` tuple-to-comma-string + `sigmoid_corridor` low/high extraction); per-spec `domain_free_fields` tuple for properties reused across classes (`dyn:hasSeed` only today).  Adding a new hyperparameter to either method requires the dataclass field + the ontology property — no writer edit unless non-default coercion is needed.  Adding a third calibration method is a new ontology subclass + a new `_SCHEMA_SPECS` entry; writer code stays put.
- **Enumerated-choice hyperparameters emit URI refs, not literals.**  `dyn:hasActivation` / `dyn:hasOutputActivation` / `dyn:hasJCOptimizer` are `owl:ObjectProperty` with class ranges (`dyn:ActivationFunction` / `dyn:OutputActivation` / `dyn:Optimizer`); each class has named individuals that carry a `dyn:hasTorchName` literal (e.g. `dyn:Activation_SiLU dyn:hasTorchName "silu"`).  When `_write_hyperparameter_config` sees a property whose range is outside `_XSD_DEFAULT_PY` it calls `_resolve_choice_individual(range_class, torch_name)` to look up the matching individual and emits a URI triple — so the activity graph carries `prov:used dyn:Activation_SiLU` rather than the opaque string `"silu"`.  Adding a new enum choice = add an individual with `dyn:hasTorchName` (and a matching dispatch entry on the trainer side, e.g. `_ACT_MAP`); no writer edit needed.
- **`TrainingCardWriter` is stateless.**  Constructor takes no args; the class only exists to namespace `_sanitize` + `_json_default` + the `write` driver.  Two callers can share one instance or each construct their own — either works.
- **JSON sanitisation handles common nesting only.**  `_sanitize` recurses through dicts + walks lists element-wise (with the same numpy → native coercions per element).  Deeper nesting (e.g. lists of lists of dicts) is caught at serialize time by `_json_default`.  Truly opaque types raise `TypeError` rather than silently producing garbage — fail-loud contract.
- **Each applicability range names its quantity, and one function builds the three.**  `applicability.applicability_conditions(dataset)` is the only producer of the `applicability` payload (fit writer, PINN runner, wizard).  Until 2026-12-20 the three ranges shared `dyn:hasApplicabilityCondition`, where strain and T* (both `qkdv:DimensionlessRatio`) could not be told apart, and the function existed in three copies.  `dyn:ApplicabilityRangesShape` checks the ranges on both card families.
- **The ranges are read back by every consumer of a card, and a check only warns (2026-12-27).**  `read_ranges` fills `CalibrationRunSummary.applicability` in the run listing, so the Shot Predictor (plans and recorded tests, `planning.shot.history_warnings`) and the FEA Batch Runner (the deck's boundary signal, `mechanical/shpb/sim/applicability.py`) check what they ask of a card on the run they already use.  The calibration wizard checks before the card exists: its Forward Predictions grid against the dataset's ranges, which the card will state, and before training the tests against the bounds card's derivation span (`strength_model_calibration/state/bounds_span.py`, with a prompt recommending a re-derivation).  One rule, two module constants: a value is out only beyond the range by more than `_EDGE_MARGIN` (10 %) of its width, the strain rate measured in log10 (SS316's 218-4743 /s warns below about 160 /s and above about 6450 /s); a history warns only when more than `_SHARE_THRESHOLD` (5 %) of its samples in the loading window are out, so the ramp into a pulse does not.  `check_span` holds a bounds card's derivation span against the tests now selected, measured as the Bounds Derivation Tool measures it (`CalibrationDataset.suggested_input_domain`): a narrower dataset never warns.
- **One table for the quality values, both directions.**  `quality_metrics.QUALITY_METRICS` replaced four copies on 2026-12-22 (the wizard's `_derive_dqv_metrics`, the runner's `_PER_SEED_DQV_METRIC_MAP`, the fit's `_DQV_METRIC_MAP`, the consensus `CONSENSUS_DQV_METRIC_URIS`).  The run-folder loader reads it backwards, so a reopened run re-saves the values its card states: a metric added to the table is written, read back and kept at once.  A card metric outside the table is logged on load and lost on a re-save.
- **An ensemble names its bounds card.**  `_write_bounds_links` writes the model-typed link for single runs (`bounds_uri`) and ensembles (`bounds_uris`).  An ensemble merged over members with different cards (`allow_mismatch`) names each of them.  The bounds card's delete guard (`runs_referencing_card`) reads this link.
- **Cards carry the checksum of their values; links to a card carry it as read (2026-12-22).**  `write_parameter_card` and `write_ensemble_parameter_card` stamp each card last with `card_digest.stamp_card_digest` (`dyn:SHA256_ValueDigest`: its parameters and reference strain rate, not its scores or stamps; a card with neither gets none).  `bounds_digests` (`{card URI: checksum}`, from `ParameterBounds.used()`) puts a `prov:qualifiedUsage` with that checksum beside each `dyn:usedJCBounds` / `dyn:usedZABounds` link; a card missing from it is linked without one (an ensemble merged over members that read a card at two different versions, or before checksums were recorded).  `parent_card_digest` does the same for a Fork's or a Continue's `prov:wasDerivedFrom` (`prov:qualifiedDerivation`, `payload_checksum.write_derivation`).  So a reopened run can tell whether the card it searched in, or started from, still holds those values.
- **Held out is not excluded: a run's validation set (H34, 2026-12-28).**  A test the run held out to score the card is not in `dyn:hasExcludedTest`: the config's `dyn:hasValidationSet` names `<run>_ValidationSet` (`validation_set_uri`), a `dyn:ValidationSet` (`prov:Collection`) whose `prov:hadMember`s are the held-out tests, from the payload's `config["validation_test_uris"]`.  They stay out of `prov:used` / `prov:wasInformedBy`, which name the training tests; the set names the file each was scored on with its checksum then (`dyn:hasScoredFile`, from the payload's `validation_files`; `payload_checksum.write_scored_files`), and `kept_analyses` keeps those versions like the files the run read.  The card states the six fit-quality metrics again over them, each measurement `dqv:computedOn` that set (`_write_validation_measurements`, from the payload's `validation_summary`, for single and ensemble cards); a measurement without `dqv:computedOn` is over the training tests, so a reader keeps the two apart (the run-folder loader and the browse table do).  The card digest leaves scores out, so adding them changes no recorded digest.  `_metrics.fit_quality_row` / `fit_quality_summary` are the one per-test reduction of the constitutive-model assessors (fit, consensus), for training and validation tests alike.
- **Shared calibration RDF schema (Decision 6, closed 2026-05-13).**  This package is the cross-method source of truth — both `models.calibration.pinn.ensemble.runner` and `models.calibration.fit.io.writer` import the writers directly from here.  Adding a third calibration method (e.g. a Bayesian fit) means another consumer of these same writers, not a new RDF schema.  When the schema evolves (new parameter, new applicability condition, new DQV metric), update once here and both methods inherit it.

## See Also

- `src/dynamat/models/calibration/pinn/core/config.py` — `TrainingConfig` shadow source of the hyperparameter fields; coupling now mediated by `gui:hasFieldName` ontology annotations.
- `src/dynamat/models/calibration/pinn/ensemble/runner.py` — primary consumer; consult `_run_single_seed` and `_write_ensemble_outputs` for the canonical call sequence.
- `src/dynamat/gui/parsers/rdf_core.py` — canonical platform `create_quantity_value` helper consumed by `_jc_param_qv`.
- `src/dynamat/ontology/class_properties/hyperparameter_config_class.ttl` — ontology source of truth for the hyperparameter schema; carries `gui:hasFieldName` on each property.
- `src/dynamat/ontology/shapes/jc_calibration_shapes.ttl` — SHACL shapes validating the per-seed + ensemble TTL output.
- `src/dynamat/models/calibration/fit/io/writer.py` — sibling-package consumer (Decision 6 boundary).
- `memory/project_jcpinn_doc_pass_plan.md` — plan + per-file commit log for the doc pass this README closes the io leg of.
