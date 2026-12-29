# Ontology Rules

Qt-free executors of the `gui:` form rules: parse the `gui:Constraint` TTL, decide conditions, run formulas and ID templates, and replay the form's rule pass over one record.

## Role in the Platform

The rules in `src/dynamat/ontology/constraints/gui_*_rules.ttl` are the single source of truth for what a form derives, shows, hides, copies and filters.  This package is their one implementation outside the widgets:

- `ConstraintManager` loads the rule files into `Constraint` records;
- `condition_evaluator` decides a rule's trigger condition (four trigger patterns, the `gui:anyValue` / `gui:noValue` sentinels, the placeholder, class membership);
- `CalculationEngine` runs the named formulas and their uncertainty propagation;
- `GenerationEngine` renders ID templates (`DYNML-{materialCode}-{sequence}`) and the regex a stored ID must match;
- `RuleEvaluator` replays the form's full rule pass over one record's values and returns a `RuleOutcome`.

Two consumers share them: the Qt form (`dynamat.gui.dependencies.DependencyManager`, against live widgets) and the save gate (`InputContract`, through `dynamat.ontology.rule_conformance`), which compares every saved, exported or `dynamat --validate`d record with `RuleEvaluator`'s outcome.

## Ontology Terms Used

- `gui:Constraint` / `gui:forClass` / `gui:priority` — the rules, collected along a class's `rdfs:subClassOf` chain, run in descending priority
- `gui:triggers` / `gui:triggerLogic` / `gui:whenValue` — the condition; `gui:anyValue` / `gui:noValue` sentinels
- `gui:showFields` / `gui:hideFields` — visibility ops
- `gui:calculationFunction` / `gui:calculationInputs` / `gui:calculationTarget` — derived values
- `gui:targetRecordsInput` — the target is the record's own copy of its catalog input (`dyn:hasPulseSpeed`), read in the catalog's place when a stored record is checked
- `gui:generationTemplate` / `gui:generationInputs` / `gui:generationTarget` — generated IDs (`dyn:hasSpecimenID`, via `dyn:hasMaterialCode`)
- `gui:populateFields` / `gui:makeReadOnly` / `gui:targetWidget` — values copied from a selected individual
- `gui:applyToFields` / `gui:filterByClass` / `gui:excludeClass` — dropdown filters
- `dyn:hasUnit` — the storage unit a derived value is expressed in
- `qudt:QuantityValue` / `qudt:standardUncertainty` — measurement values and their propagated uncertainty

## Public API

From `dynamat.ontology.rules`:
- `ConstraintManager`, `Constraint`, `TriggerLogic` — rule loading and the parsed rule record
- `CalculationEngine` — registry of named calc functions (10 today: 3 area + 5 pulse + 2 k-file mesh estimates) plus the parallel uncertainty-propagation registry (every calc except the two exact mesh counts)
- `GenerationEngine` — `generate_with_material_code(template, material_uri)` for specimen-ID flows and its checking counterpart `template_pattern(template, material_uri)`
- `RuleEvaluator` — `evaluate(class_uri, values, *, recorded_inputs=False) -> RuleOutcome`; the save gate passes `recorded_inputs=True` for a stored record, a caller deriving values being entered does not
- `RuleOutcome`, `CalculationOutcome`, `PopulationOutcome`, `GenerationOutcome` — what the pass leaves in each field
- `record_values(graph, subject, ontology_graph=None)` — read one stored record the way the form loads it; with the ontology graph, without what the record's own analysis determined beside a reading (the striker velocity from the incident pulse)

Module-level helpers shared with the Qt executor: `condition_evaluator.evaluate_condition` / `is_placeholder` / `masked_trigger_values`, `rule_evaluator.rule_trigger_values` / `calculation_rules_by_target` / `generation_rules_by_target` / `MAX_RETRIGGER_DEPTH`.

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.ontology.rules import RuleEvaluator

om = OntologyManager()
evaluator = RuleEvaluator(om)
DYN = "https://dynamat.utep.edu/ontology#"
outcome = evaluator.evaluate("dyn:Specimen", {
    DYN + "hasShape": DYN + "CylindricalShape",
    DYN + "hasOriginalDiameter": {"value": 6.35, "unit": "unit:MilliM"},
})
area = outcome.calculations[DYN + "hasOriginalCrossSection"]
print(area.value, area.unit)
```

## Dependencies

- **Upstream**: `dynamat.config` (`Config.ONTOLOGY_DIR` for the default rule directory), `dynamat.sync.specimen_ids` (the specimen-ID sequence allocator), `dynamat.ontology` (`NamespaceManager`; `OntologyManager` injected, its `domain_queries` unit façade), `dynamat.ontology.query.quantity_helpers` (measurement BNode reader), `dynamat.mechanical.shpb.core.pulse_characteristics` (`PulseCharacteristics` backs the 5 pulse calc methods), `rdflib`
- **Downstream**: `dynamat.ontology.rule_conformance` / `dynamat.ontology.input_contract` (the save gate), `dynamat.services.specimens` (the headless save service), `dynamat.gui.dependencies.dependency_manager` (the Qt executor), `tools/validate_constraints.py`, `tools/validate_widget.py`

## Notes / Gotchas

- **Constraint and annotation terms share one `gui:` namespace.**  Both vocabularies live under `https://dynamat.utep.edu/ontology/gui#` — `ConstraintManager.GUI` matches `NamespaceManager.GUI`.  Constraint terms (`gui:Constraint`, `gui:triggers`, `gui:showFields`, …) and form-annotation terms (`gui:hasFormGroup`, `gui:hasDisplayName`, …) coexist with no name overlap (11 annotation + 26 constraint terms, all distinct local names).  Merged 2026-05-05 — pre-merge the constraint vocab lived at `https://dynamat.utep.edu/gui/constraints#` and the dual binding only worked because parsing happened in isolation.
- **The placeholder is not a value (decided 2026-10-09).**  `condition_evaluator.is_placeholder` is the one placeholder predicate of the rule layer: the `gui:anyValue` shortcut (`has_any_value`), population triggers, nested calculation inputs and generation inputs all treat `"(Select...)"` as nothing selected, so a fresh Specimen form no longer generates `DYNML-(Select...)-0001` and the SHPB pulse rules do not fire on unselected bars.  A literal `gui:whenValue "(Select...)"` (`gui:specimen_c011`) still matches the text.
- **Calculation kwarg-naming convention.** Both shape calcs (URI local-name keys like `hasOriginalDiameter`) and pulse calcs (snake_case param names like `striker_length`) hit the same `_extract_kwarg` helper — case- and underscore-insensitive substring matching.  A single semantic pattern (e.g. `'StrikerLength'`) matches both shapes the upstream `DependencyManager` produces from flat URI inputs vs nested-tuple inputs.
- **Generation orchestration is encapsulated** in `GenerationEngine.generate_with_material_code(template, material_uri)`.  `DependencyManager._action_generate` finds the material URI in the inputs dict via `_extract_kwarg` and delegates the code-extraction → sequence-number-discovery → template-render flow.  The code is looked up once: the resolved code is rendered directly, not passed back through `generate()`, which would look the code itself up as a material URI and warn "No dyn:hasMaterialCode" on every ID (it did until the save-service follow-up).  Failure sentinel is `None` (was `"UNKNOWN"` / `""` literals through commit `7586474`).
- **`_get_next_specimen_sequence` delegates to the shared allocator.**  `dynamat.sync.specimen_ids.next_specimen_sequence` (2026-10-13) is the platform's one next-ID computation, also used by the specimen form's contested-ID renumber.  A missing specimen root counts as empty (sequence 1 for a first specimen); permission-denied / network-share-unreachable errors raise (was silent fallback to 1 — corrupted sequence numbering invisibly through commit `3a8992d`).
- **Pattern 4 (mismatched trigger / when_value counts) raises `ValueError`** in `evaluate_condition` instead of best-effort matching — bad TTL surfaces loudly via `_evaluate_constraint`'s `_record_error` so the constraint can be fixed at source.  Authors must use one of: 1 trigger with N when_values, N triggers with 1 when_value, or equal counts (parallel).
- **A checkbox at `False` is a value, not an empty trigger.**  `value_matches` / `value_matches_single` drop unset values (`None`, `""`, `[]`, numeric zero) before comparing, but exempt `bool`, so `False` matches `gui:whenValue ("false")` case-insensitively just as `True` matches `"true"`.  The sentinels are unchanged: an unchecked box is neither `gui:anyValue` nor `gui:noValue`, and a 0.0 measurement scalar is still not `gui:anyValue`.  Before, `False` was dropped as falsy, so `gui:calibration_c002` (hide the campaign fields when `dyn:hasEnsembleEnabled` is false) never fired and the form only looked right because `gui:calibration_c001`'s inverse hid the same fields; each rule now holds on its own (`TestCalibrationCampaignToggle` in `tests/gui/dependencies/test_dependency_manager.py`).
- **The engines are Qt-free and live in the ontology layer (moved 2026-10-13).**  They were in `dynamat/gui/dependencies/`, where the save gate reached them through that package's lazy facade (the one ontology -> GUI import edge).  Now `dynamat.ontology.rule_conformance` and `InputContract` import them from here, and `tests/ontology/rules/test_rules_package.py` asserts in a subprocess that `import dynamat.ontology.rules` (plus `rule_conformance`) loads no `PyQt6` and no `dynamat.gui` module.  The old paths `dynamat.gui.dependencies.<module>` replace themselves in `sys.modules` with the module here, so both names are one module object (old imports and `monkeypatch` targets keep working); new code imports from `dynamat.ontology.rules`.
- **`RuleEvaluator` replays the full pass over a stored record.**  Rules of the class chain in descending priority; visibility / generation / filter on a met condition, the inverse on a failed single-direction (or filter) rule, population always (re-running the rules of every field it fills); a visibility change on a trigger and a filter dropping a selected value re-run that field's rules; last writer wins; calculated fields settled after the pass; only fields on the class's form take part.  A stored value reads as the widget would show it (`as_widget_value`: a measurement's number, `0.0` when unset; the `"(Select...)"` placeholder; a multi-select's URI list; a checkbox bool).  Results are in the target's `dyn:hasUnit` storage unit, so the display-unit helper (`_derive_compositional_target_unit`) is not needed at the gate.  Deliberate differences, documented in the module: an empty population trigger leaves the record alone (the form's reset is a transition; its full passes skip it too); a nested input converts from its own `qudt:unit`; nested inputs' uncertainties propagate; a dangling individual reference populates nothing and makes a calculation through it unverifiable; a placeholder material sets no ID expectation.  Parity with the form is checked by running every scenario of `tests/gui/dependencies/scenarios/` on both executors.
- **Convergence items: `DependencyManager` should delegate to `RuleEvaluator`** so the two executors share one implementation (the scenario baseline in `tests/gui/dependencies/scenarios/` is the parity net): `_collect_class_chain` + the chain/priority collection in `setup_dependencies` (`class_chain`, `constraints_for_class`), `_should_apply_inverse` (`should_apply_inverse`), `_resolve_calculation_inputs` / `_resolve_flat_input` / `_resolve_nested_input` / `_resolve_input_uncertainties` (`resolve_flat_input`, `resolve_nested_input`; this one also forwards nested-input uncertainties, which the form drops today and the SHPB equipment page re-injects), `_query_nested_properties` (`query_nested_properties`), the material lookup in `_action_generate`, and the widget factory's Qt-bound `resolve_widget_type` (`widget_kind`).  Already shared (2026-10-09): the trigger read with hidden-field masking (`rule_trigger_values`), the calculation-target grouping the settlement walks (`calculation_rules_by_target`) and the cascade bound (`MAX_RETRIGGER_DEPTH`).
- **Uncertainty propagation is complete for every registered formula.**  The five pulse propagators delegate to `PulseCharacteristics` (one formula source with the values and with the SHPB equipment page), folding in striker length, bar wave speed, bar density and striker velocity uncertainties wherever each arrives; an input with none contributes nothing.  Before 2026-10-09 only the strain / stress amplitudes had a propagator and it took the velocity alone, so a record's stored pulse uncertainties (written by the equipment page) could not be reproduced from the rule.  The live form still passes flat inputs only, so its widget shows the velocity-only part until the equipment page injects the rest.

## See Also

- `src/dynamat/gui/dependencies/README.md` — the Qt executor (`DependencyManager`), widget dispatch, and the Populate-then-Strip pattern
- `src/dynamat/ontology/README.md` — the save gate (`InputContract`, rule conformance)
- `src/dynamat/ontology/constraints/` — the rule TTL files
