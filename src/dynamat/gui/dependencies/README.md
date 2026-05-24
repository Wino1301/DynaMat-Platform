# GUI Dependencies

Constraint-driven form-widget orchestration: TTL `gui:Constraint` declarations to Qt widget I/O.

## Role in the Platform

Owns the runtime constraint pipeline that turns ontology-declared form behaviour into widget actions: visibility toggling, derived-value calculation, ID / code generation, individual-driven population, and dropdown filtering.  Sits between the form-builder layer (which constructs widgets from class metadata) and the ontology layer (which supplies the constraint TTL plus the unit-resolution façade for SI-aware calculations).

`OntologyFormBuilder` instantiates a `DependencyManager` after each form build and hands it the form's widget tree plus the active class URI.  The manager loads every `gui:Constraint` declared for that class, wires Qt change-signals on trigger widgets, and dispatches matched operations to the calculation / generation engines.  Errors do not crash the form — they surface through three channels documented below.

## Ontology Terms Used

Classes:
- `gui:Constraint` — root class; one TTL instance per dependency rule
- `dyn:Specimen`, `dyn:MechanicalTest`, `dyn:SHPBCompression` — typical form classes whose constraints land here
- `dyn:Material` — followed via `dyn:hasMaterial` for nested property population on bar individuals
- `qudt:QuantityValue` — the measurement BNode pattern read/written by `QuantityValueWidget` for uncertainty propagation

Properties:
- `gui:forClass` — domain class the constraint applies to
- `gui:triggers` / `gui:triggerLogic` / `gui:whenValue` — trigger-pattern shape (4 shapes documented in `condition_evaluator`)
- `gui:showFields` / `gui:hideFields` — visibility ops
- `gui:calculationFunction` / `gui:calculationInputs` / `gui:calculationTarget` — calculation ops
- `gui:generationTemplate` / `gui:generationInputs` / `gui:generationTarget` — generation ops
- `gui:populateFields` / `gui:makeReadOnly` / `gui:targetWidget` — population ops
- `gui:applyToFields` / `gui:filterByClass` / `gui:excludeClass` — filtering ops on dropdowns
- `gui:priority` — execution order (descending)
- `dyn:hasMaterial`, `dyn:hasMaterialCode` — used by `GenerationEngine` for specimen-ID assembly
- `dyn:hasUnit` — read indirectly via `DomainQueries.convert_property_to_si` for SI conversion in calculations
- `qudt:standardUncertainty` — read from `QuantityValueWidget` inputs and forwarded to uncertainty propagators

Patterns / sentinels:
- `gui:anyValue` — `whenValue` sentinel matching any non-empty trigger value
- `gui:noValue` — `whenValue` sentinel matching empty / cleared trigger values
- `qudt:QuantityValue` — measurement BNode pattern carried through calculation I/O

## Public API

Classes:
- `DependencyManager` — main orchestrator; sole entry point for the form-builder layer
- `ConstraintManager` — TTL loader + parser; produces `Constraint` dataclasses
- `Constraint` — dataclass holding every operation (visibility / calculation / generation / population / filtering) declared on a single rule
- `TriggerLogic` — Enum (`ANY` / `ALL` / `XOR`) for multi-trigger gates
- `CalculationEngine` — registry of named calc functions (8 today: 3 area + 5 pulse) plus the parallel uncertainty-propagation registry
- `GenerationEngine` — template renderer with the public `generate_with_material_code(template, material_uri)` orchestration method for specimen-ID flows

All six are re-exported from `dynamat.gui.dependencies`.

## Usage

```python
from dynamat.ontology import OntologyManager
from dynamat.gui.dependencies import DependencyManager

om = OntologyManager()
dep_manager = DependencyManager(om)

# Wire constraints to a form built for dyn:Specimen.  Constraints fire
# automatically when widget values change; errors land in the bounded
# recent-errors buffer accessible via get_statistics().
dep_manager.setup_dependencies(form_widget, "https://dynamat.utep.edu/ontology#Specimen")

# Inspect activity / health.
stats = dep_manager.get_statistics()
print(f"{stats['execution']['total_evaluations']} evaluations")
print(f"{stats['health']['active_state']['trigger_bindings']} constraint↔trigger edges")
print(f"recent errors: {stats['errors']['recent_errors']}")
```

## Dependencies

- **Upstream** (what this module imports from):
  - `dynamat.config` — `Config.ONTOLOGY_DIR` and `Config.SPECIMENS_DIR` for default constraint directory and sequence-number scanning
  - `dynamat.ontology` — `OntologyManager`, `NamespaceManager`; the unit-resolution façade is reached via `ontology_manager.domain_queries.convert_property_to_si` / `convert_property_from_si` (see `dynamat.ontology.query.domain_queries`)
  - `dynamat.mechanical.shpb.core.pulse_characteristics` — `PulseCharacteristics` backs the 5 pulse calc methods so the engine and the analysis pipeline share one formula source
  - `dynamat.gui.widgets.base.quantity_value_widget` — `QuantityValueWidget` for measurement-pattern reads/writes
  - `dynamat.gui.widgets.base.property_display` — `PropertyDisplayWidget` for `gui:targetWidget` population constraints
  - `dynamat.gui.core.form_field` — `FormField` (visible to `widget_values.set_field_visibility` via `TYPE_CHECKING`)
  - `rdflib` — `Graph`, `URIRef`, `Literal`, `Namespace`, `Collection` for TTL parsing and the class-membership ASK query
- **Downstream** (what imports this module):
  - `dynamat.gui` — top-level `__init__` re-exports `DependencyManager` and `CalculationEngine`
  - `dynamat.gui.builders.ontology_form_builder` — constructs a `DependencyManager` per form during `build_form`
  - `dynamat.gui.widgets.shpb.pages.equipment_page` — constructs `DependencyManager` directly for the SHPB equipment form

## Notes / Gotchas

- **No Qt-signal broadcast channel.** `DependencyManager` was a `QObject` with `constraint_triggered` / `calculation_performed` / `generation_performed` / `error_occurred` signals through commit `da52d68`; all four were dropped (zero subscribers anywhere in `src/`, `tests/`, `tools/`, `notebooks/`) and the class is now plain Python.  Failures still surface through three live channels:
  1. `self.logger.error(..., exc_info=True)` with full traceback.
  2. The bounded `_recent_errors` buffer (last 10 entries — accessible via `get_statistics()['errors']`).
  3. The per-constraint / per-operation `Counter` tallies in `get_statistics()['execution']`.
- **Constraint and annotation terms share one `gui:` namespace.**  Both vocabularies live under `https://dynamat.utep.edu/ontology/gui#` — `ConstraintManager.GUI` matches `NamespaceManager.GUI`.  Constraint terms (`gui:Constraint`, `gui:triggers`, `gui:showFields`, …) and form-annotation terms (`gui:hasFormGroup`, `gui:hasDisplayName`, …) coexist with no name overlap (11 annotation + 26 constraint terms, all distinct local names).  Merged 2026-05-05 — pre-merge the constraint vocab lived at `https://dynamat.utep.edu/gui/constraints#` and the dual binding only worked because parsing happened in isolation.
- **Property-bound unit conversion goes through `ontology_manager.domain_queries`.**  `_convert_to_si` / `_convert_result_to_target_unit` delegate to the `DomainQueries` façade, which holds a single lazy `PropertyUnitResolver` instance shared with the SHPB analysis layer.  Properties missing `dyn:hasUnit` get one warning per URI (cached) and pass through unchanged — SHACL does not enforce the annotation today (`qudt_shapes.ttl` only validates the QV BNode shape).
- **Calculation kwarg-naming convention.** Both shape calcs (URI local-name keys like `hasOriginalDiameter`) and pulse calcs (snake_case param names like `striker_length`) hit the same `_extract_kwarg` helper — case- and underscore-insensitive substring matching.  A single semantic pattern (e.g. `'StrikerLength'`) matches both shapes the upstream `DependencyManager` produces from flat URI inputs vs nested-tuple inputs.
- **Generation orchestration is encapsulated** in `GenerationEngine.generate_with_material_code(template, material_uri)`.  `DependencyManager._action_generate` finds the material URI in the inputs dict via `_extract_kwarg` and delegates the code-extraction → sequence-number-discovery → template-render flow.  Failure sentinel is `None` (was `"UNKNOWN"` / `""` literals through commit `7586474`).
- **`_get_next_specimen_sequence` propagates unexpected I/O errors.**  A missing `Config.SPECIMENS_DIR` returns sequence 1 (legitimate first specimen).  Permission-denied / network-share-unreachable errors raise (was silent fallback to 1 — corrupted sequence numbering invisibly through commit `3a8992d`).
- **Pattern 4 (mismatched trigger / when_value counts) raises `ValueError`** in `evaluate_condition` instead of best-effort matching — bad TTL surfaces loudly via `_evaluate_constraint`'s `_record_error` so the constraint can be fixed at source.  Authors must use one of: 1 trigger with N when_values, N triggers with 1 when_value, or equal counts (parallel).
- **Filter ops have an inverse.**  Constraints with `gui:applyToFields` + `gui:excludeClass` / `gui:filterByClass` rewire the combo when the condition fires; the inverse (`_action_clear_filter`) repopulates the combo from `range_class` with no filter when the condition becomes false.  Without it, a filter applied once would persist forever — e.g. dropping Monolithic from the Structure dropdown when material = Composite, then never restoring it when the user switches back to a non-composite material (`gui:specimen_c021` is the canonical example).  `_should_apply_inverse` returns True for `has_filter_op()` *and* for single-direction visibility ops; new constraint-op types added later must consider whether they need an inverse too (silent persistent state corruption is the failure mode this closed — commit `91d75e0`).
- **`gui:makeReadOnly true` locks ALL populate-target fields, not just the ones the source had values for.**  When the trigger source has a value for property X, `_action_populate` sets X via `_set_widget_value` then disables the widget.  When the source has no value for X, X is reset to default then **still disabled** (was: left enabled — let the user type freely into a "missing" field whose value would either be silently stripped on save by the strip-on-export logic, or silently diverge from the source).  Reconciling missing values means editing the source individual (the batch, the catalog material, …), not the dependent form.  Tightened 2026-05-24 alongside the SpecimenBatchID inheritance work — see `dynamat.ontology.query.batch_inheritance`.
- **Statistics structure follows `tools/STATISTICS_SPEC.md`** with `configuration` / `execution` / `health` / `errors` / `components` top-level keys.  The health key for active constraint↔trigger edges is `trigger_bindings` (was `connected_signals` through commit `6fac179` — renamed because the count is bindings, not Qt signals).

## See Also

- `src/dynamat/gui/builders/README.md` — sibling module that constructs `DependencyManager` instances per form
- `src/dynamat/ontology/query/README.md` — `DomainQueries` unit-resolution façade backing `_convert_to_si`
- `src/dynamat/mechanical/shpb/core/README.md` — `PulseCharacteristics` formula source for pulse calculations
- `tools/STATISTICS_SPEC.md` — unified statistics structure spec
- `src/dynamat/ontology/constraints/` — TTL constraint files (`gui_constraint_vocabulary.ttl` + per-class `gui_*_rules.ttl`)
