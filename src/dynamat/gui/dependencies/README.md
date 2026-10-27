# GUI Dependencies

Constraint-driven form-widget orchestration: TTL `gui:Constraint` declarations to Qt widget I/O.

The Qt-free engines this package drives (`ConstraintManager`, the condition matcher, `CalculationEngine`, `GenerationEngine`, `RuleEvaluator`) live in `dynamat.ontology.rules` since 2026-10-13; see `src/dynamat/ontology/rules/README.md` for their API and notes.  The old module paths (`dynamat.gui.dependencies.rule_evaluator` and siblings) are `sys.modules` aliases of the canonical modules, and this package's facade still re-exports their public names.

## Role in the Platform

Owns the runtime constraint pipeline that turns ontology-declared form behaviour into widget actions: visibility toggling, derived-value calculation, ID / code generation, individual-driven population, and dropdown filtering.  Sits between the form-builder layer (which constructs widgets from class metadata) and the ontology layer (which supplies the constraint TTL plus the unit-resolution façade for SI-aware calculations).

`OntologyFormBuilder` instantiates a `DependencyManager` after each form build and hands it the form's widget tree plus the active class URI.  The manager loads every `gui:Constraint` declared for that class, wires Qt change-signals on trigger widgets, and dispatches matched operations to the calculation / generation engines.  Errors do not crash the form — they surface through three channels documented below.

`RuleEvaluator` runs the same rules over one stored record's values instead of widgets, without Qt, and reports the outcome the rules produce.  The ontology layer's save gate (`InputContract`, through `dynamat.ontology.rule_conformance`) compares every saved, exported or `dynamat --validate`d record against it, so the form and the gate enforce one set of rules.

## Ontology Terms Used

Classes:
- `gui:Constraint` — root class; one TTL instance per dependency rule
- `dyn:Specimen`, `dyn:MechanicalTest`, `dyn:SHPBCompression` — typical form classes whose constraints land here
- `dyn:Material` — followed via `dyn:hasMaterial` for nested property population on bar individuals
- `qudt:QuantityValue` — the measurement BNode pattern read/written by `QuantityValueWidget` for uncertainty propagation
- `dyn:BoundsQuantityValue` (`qudt:lowerBound` / `qudt:upperBound`) — the corridor BNode read/written by `BoundsQuantityValueWidget` as a population target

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
- `qudt:standardUncertainty` — read from `QuantityValueWidget` inputs (form) or from a record's flat and nested measurement inputs (`RuleEvaluator`) and forwarded to uncertainty propagators

Patterns / sentinels:
- `gui:anyValue` — `whenValue` sentinel matching any non-empty trigger value (never the `"(Select...)"` placeholder)
- `gui:noValue` — `whenValue` sentinel matching empty / cleared trigger values (the placeholder included)
- `qudt:QuantityValue` — measurement BNode pattern carried through calculation I/O

## Public API

Classes:
- `DependencyManager` — main orchestrator; sole entry point for the form-builder layer.  `reapply_filters()` re-runs only the active form's filter rules (filter where the condition holds, clear where it fails), after a catalog refill; no-op once the form is deleted

Functions (module-level in `dependency_manager`, not re-exported):
- `reapply_filters_on_open_forms() -> None` — `reapply_filters()` on every live manager.  Every `DependencyManager` joins a weak module-level registry at construction (pages hold their managers in several shapes, so no page walk).  Caller: `MainWindow._on_ontology_reloaded`, after `gui.core.widget_factory.refresh_catalog_fields`
- Re-exported from `dynamat.ontology.rules` (defined there): `ConstraintManager`, `Constraint`, `TriggerLogic`, `CalculationEngine`, `GenerationEngine`, `RuleEvaluator`, `RuleOutcome`

All eight are re-exported from `dynamat.gui.dependencies`, lazily (PEP 562): only `DependencyManager` imports PyQt6, so `from dynamat.gui.dependencies import ConstraintManager` loads no Qt.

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
  - `dynamat.ontology.rules` — the engines (`ConstraintManager`, `condition_evaluator`, `CalculationEngine`, `GenerationEngine`) and the helpers shared with `RuleEvaluator` (`rule_trigger_values`, `calculation_rules_by_target`, `generation_rules_by_target`, `MAX_RETRIGGER_DEPTH`)
  - `dynamat.ontology` — `OntologyManager`, `NamespaceManager`; the unit-resolution façade is reached via `ontology_manager.domain_queries.convert_property_to_si` / `convert_property_from_si` (see `dynamat.ontology.query.domain_queries`)
  - `dynamat.gui.widgets.base.measurement_widget` — `MeasurementWidget`, the family base `widget_values` dispatches on for unit / dict / reset / trigger handling of any measurement widget
  - `dynamat.gui.widgets.base.quantity_value_widget` — `QuantityValueWidget` for the point-only paths (scalar read/write, uncertainty)
  - `dynamat.gui.widgets.base.property_display` — `PropertyDisplayWidget` for `gui:targetWidget` population constraints
  - `dynamat.gui.core.form_field` — `FormField` (visible to `widget_values.set_field_visibility` via `TYPE_CHECKING`)
  - `rdflib` — `URIRef`, `RDFS`
- **Downstream** (what imports this module):
  - `dynamat.gui` — top-level `__init__` re-exports `DependencyManager` and `CalculationEngine`
  - `dynamat.gui.builders.ontology_form_builder` — constructs a `DependencyManager` per form during `build_form`
  - `dynamat.gui.widgets.shpb.pages.equipment_page` — constructs `DependencyManager` directly for the SHPB equipment form

## Notes / Gotchas

- **No Qt-signal broadcast channel.** `DependencyManager` was a `QObject` with `constraint_triggered` / `calculation_performed` / `generation_performed` / `error_occurred` signals through commit `da52d68`; all four were dropped (zero subscribers anywhere in `src/`, `tests/`, `tools/`, `notebooks/`) and the class is now plain Python.  Failures still surface through three live channels:
  1. `self.logger.error(..., exc_info=True)` with full traceback.
  2. The bounded `_recent_errors` buffer (last 10 entries — accessible via `get_statistics()['errors']`).
  3. The per-constraint / per-operation `Counter` tallies in `get_statistics()['execution']`.
- **Property-bound unit conversion goes through `ontology_manager.domain_queries`.**  `_convert_to_si` / `_convert_result_to_target_unit` delegate to the `DomainQueries` façade, which holds a single lazy `PropertyUnitResolver` instance shared with the SHPB analysis layer.  Properties missing `dyn:hasUnit` get one warning per URI (cached) and pass through unchanged — SHACL does not enforce the annotation today (`qudt_shapes.ttl` only validates the QV BNode shape).
- **Calculated areas and volumes follow their inputs' units (kind-gated).**  `_action_calculate` writes a result in the target's static `dyn:hasUnit` unless `_derive_compositional_target_unit` returns a unit.  It does so only when the target's `qudt:hasQuantityKind` is a power of the kind every flat input shares, per the module-level `_POWER_COMPOSITIONS` table (Length -> Area, power 2, and Length -> Volume, power 3; the calculation *name* plays no part).  All flat inputs in one unit -> that unit raised to the power via `DomainQueries.find_compositional_unit` (`unit:IN` -> `unit:IN2`, `unit:MilliM` -> `unit:MilliM3`); inputs in different units (width in inches, thickness in millimetres) -> the kind's SI unit via `get_si_unit_for_quantity_kind` (`unit:M2`, `unit:M3`); an input widget with no unit, a kind mismatch, or no QUDT match -> the static unit.  Volume relies on the curated QUDT unit dictionary (`ontology/qudt/qudt_units.ttl`), whose tests pin that units of one kind share a factor only in documented alias groups (the old downloaded vocabulary defaulted six Volume units to 1.0 and resolved a metre cube to `unit:BBL`); no shipped rule targets Volume yet.  Deferred: full dimensional analysis waits for a rule that composes different kinds and for QUDT dimension vectors in the cache.  An ontology guard in `tests/gui/dependencies/test_dependency_manager.py` pins that every shipped Area-target rule has only Length-kind flat inputs.  Whichever branch resolves the unit, `_action_calculate` also widens the target widget's decimal count to the display value's magnitude (`dynamat.ontology.core.precision.decimals_for`, the platform's one 6-significant-figure rule, capped at `MAX_DECIMALS`) so a mixed-unit SI display (e.g. `2.54e-5` m² for a specimen-sized cross-section) keeps at least 6 significant figures instead of the widget's fixed-6-decimal default, and a later same-unit calculation restores the default.  The value set is rounded to those decimals with `precision.round_calculated`, the rounding `ontology.rules.RuleEvaluator` applies to the same calculation headless.
- **A calculation target is marked `dc:source "Computed"`.**  After writing the result, `_action_calculate` sets the target point value's source slot to `COMPUTED_SOURCE` (`dynamat.ontology.types`) through the point-only `widget_values.set_widget_source`, so the saved QuantityValue node records that code produced it: the Specimen cross-sections (`gui:specimen_c005`-`c010`), the Bar cross-section (`gui:bar_c001`) and the SHPB pulse values (`gui:shpb_calc_001`-`005`).  No `prov:wasGeneratedBy`: a form record is not an activity and none exists at save time (the SHPB equipment page still stamps its pulse dicts with the test as activity).  The widget drops the mark when the user edits the value by hand; a primitive-spinbox target is left alone (no node to carry it).  Pinned by `TestCalculationMarksComputed` / `TestBarCrossSectionMarksComputed` in `tests/gui/dependencies/test_dependency_manager.py`.
- **A calculation rule triggers on every field it reads.**  A rule's target is settled only when one of the rule's `gui:triggers` changes (or a full pass runs), so each flat `gui:calculationInputs` entry and the first element of each nested path (the selected individual's field, e.g. `dyn:hasIncidentBar` in `(dyn:hasIncidentBar dyn:hasMaterial dyn:hasWaveSpeed "bar_wave_speed")`) must be a trigger; otherwise changing it leaves the result stale.  Rules with several triggers use `gui:triggerLogic gui:ANY` + `gui:whenValue gui:anyValue`, and while an input is unresolved the calculation clears its target (next bullet).  The SHPB pulse rules (`gui:shpb_calc_001`-`005`) triggered on `dyn:hasStrikerVelocity` alone until the striker and incident bars were added; `TestCalculationInputsAreTriggers` in `tests/ontology/rules/test_constraint_manager.py` pins the rule for every shipped calculation.
- **A calculated field is tied to its inputs, settled after the change (decided 2026-10-09).**  Rules do not calculate inline any more: evaluating a calculation rule marks its target, and once the outermost change is done (`_on_trigger_changed` back at depth 0, or a full pass) `_settle_calculations` settles every marked target.  Per target: a target the rules hid is cleared (and recomputed when it is shown again, since showing it marks it); otherwise the last rule in pass order whose condition holds and whose inputs all resolve writes it (`_action_calculate`); with none, `_clear_calculation_target` empties it: value back to the widget default (0.0, at the spinbox minimum, which `FormDataHandler` treats as unfilled, so it is not saved), uncertainty 0, the `"Computed"` `dc:source` mark dropped, unit kept.  An input that is missing, zero, empty, unselected or hidden does not resolve.  Two consequences: a rule whose inputs are missing never clears a value another rule for the same target wrote (`gui:specimen_c005` / `c007` / `c009` share `dyn:hasOriginalCrossSection`), and a rule whose `gui:anyValue` shortcut does not fire on an empty input still leaves its target cleared (clearing a bar's diameter clears `gui:bar_c001`'s area; the condition semantics are unchanged).  `RuleEvaluator` settles a record the same way (`calculation_rules_by_target`), reporting `"not_applicable"` when no rule applies.  In loading mode the settlement is deferred to the full pass `set_form_data` ends with (next bullet).  Pinned by `TestCalculatedTargetClearsWithItsInputs` / `TestCalculationSettlement` in `tests/gui/dependencies/test_dependency_manager.py` and `test_rule_evaluator.py`, with a guard that no shipped calculation target feeds another rule (settlement does not cascade).
- **Loading a record ends with one full pass (decided 2026-10-09).**  `OntologyFormBuilder.set_form_data` sets the values in loading mode (generation suppressed), then calls `DependencyManager.run_full_pass()`: every rule in descending `gui:priority`, then every calculated field settled.  The loaded form no longer depends on the record's key order: a stored calculated value ends equal to the recomputed one (or cleared when an input is missing), and a read-only populated field ends on its source's value (a batch's material wins over a different stored material).  During a full pass a population whose trigger is empty leaves its fields alone (a full pass is not a user clearing the trigger), as `RuleEvaluator` always has.  The pass only runs when the form passed is the one the manager is wired to (a builder that built several forms is wired to the last).
- **A field the rules hid is ignored while hidden (decided 2026-10-09).**  `_get_trigger_values` reads a trigger whose widget the rules hid (`data_handler.is_rule_hidden`: the explicit hidden state, not on-screen visibility) as `None`, except for the rule governing that field's own visibility (self-triggered show rules such as `gui:specimen_batch_c001`); the shared helper is `rule_evaluator.rule_trigger_values` over `condition_evaluator.masked_trigger_values`.  A hidden field does not resolve as a calculation input either.  When a field's hidden state changes, `_set_field_visibility` re-runs the rules it triggers (bounded by `rule_evaluator.MAX_RETRIGGER_DEPTH`), so a machined specimen's hidden Custom orientation no longer keeps Build Angle shown, and a non-composite's hidden phase description releases its populated phase fields.  The widget keeps what the user typed, which drives the rules again once the field is shown.  `FormDataHandler` skips rule-hidden fields both when extracting (also with `ignore_visibility=True`) and in the required-field check.
- **A generated field follows its input (decided 2026-10-12).**  `_settle_generations` runs after `_settle_calculations`: once a user change is done, a generation target none of whose rules applies (the material back to the placeholder, e.g. after the batch that populated it is cleared) is cleared, and `_action_generate` clears it when a rule applies but renders nothing.  Two exemptions: loading mode, the load's full pass included (a loaded record's stored `dyn:hasSpecimenID` is never cleared or regenerated, even with no material), and a locked target (`widget_values.is_widget_read_only`; the specimen form locks a loaded or saved specimen's ID through `SpecimenIDWidget.setReadOnly`, so it is neither cleared nor regenerated).  `RuleEvaluator` settles generations the same way (`generation_rules_by_target`, `GenerationOutcome.status`: `"generated"` / `"inputs_missing"` / `"not_applicable"`); the gate checks only a `"generated"` pattern, since the form keeps a loaded ID.  Pinned by `TestGeneratedIdFollowsItsInput` / `TestGenerationSettlement`, the `specimen_*_id` scenarios, and end to end on the real `SpecimenFormWidget` (which applies the lock; the scenario Qt driver's bare form never does) by `scenarios/test_specimen_form_id_lock.py` in `tests/gui/dependencies/`.
- **Filter ops have an inverse.**  Constraints with `gui:applyToFields` + `gui:excludeClass` / `gui:filterByClass` rewire the combo when the condition fires; the inverse (`_action_clear_filter`) repopulates the combo from `range_class` with no filter when the condition becomes false.  Without it, a filter applied once would persist forever — e.g. dropping Monolithic from the Structure dropdown when material = Composite, then never restoring it when the user switches back to a non-composite material (`gui:specimen_c021` is the canonical example).  `_should_apply_inverse` returns True for `has_filter_op()` *and* for single-direction visibility ops; new constraint-op types added later must consider whether they need an inverse too (silent persistent state corruption is the failure mode this closed — commit `91d75e0`).
- **Measurement widgets dispatch in two tiers (`widget_values`).**  A `QuantityValueWidget` branch comes first only where the point value is handled differently: `extract_widget_value` (returns the scalar), `set_widget_value` (accepts a bare scalar), `reset_widget_to_default` (zeroes the value, keeps unit + uncertainty), `set_widget_uncertainty`, `set_widget_source`, `connect_trigger_signal` (value / uncertainty / unit signals, so provenance keystrokes on `ProvenancedQuantityValueWidget` do not re-fire calculations), and `DependencyManager._resolve_input_uncertainties`.  A `MeasurementWidget` branch covers every other member, today the `BoundsQuantityValueWidget` corridor: `getData` / `setData` / `clear` / `dataChanged`.  `extract_widget_unit` / `set_widget_unit` dispatch on `MeasurementWidget` alone, so a rule's unit handling honours a corridor's unit too.  A scalar written to a corridor (a calculation rule targeting a bounds property) is refused with a warning.  Symmetrically, `DependencyManager._resolve_flat_input` refuses a corridor named as a calculation *input* (its `getData` dict has no `'value'` key to flatten) with a warning naming the property, instead of the calculation silently skipping at DEBUG level.  The point-only sites are pinned by the allow-list in `tests/gui/widgets/base/test_measurement_widget.py`; a new `isinstance(..., QuantityValueWidget)` site fails that test until classified.
- **A population rule may target a bounds property.**  `OntologyManager.get_individual_property_values` unwraps a `dyn:BoundsQuantityValue` corridor BNode (`qudt:lowerBound` / `qudt:upperBound`) on the trigger individual into the `'bounds'` dict (via the shared `dynamat.ontology.query.quantity_helpers.extract_bounds_dict`), which `set_widget_value` hands to the corridor's `setData`.  Before, a dimensioned corridor raised `ValueError` inside the query (aborting the whole population) and a dimensionless one came back as the BNode id string.  Pinned against the shipped `dyn:MetalJCBounds` card by `TestBoundsCorridorTarget` in `tests/gui/dependencies/test_dependency_manager.py`.
- **`_query_nested_properties` follows `dyn:hasMaterial` with the resolved predicate URI.**  The query binds URIs verbatim, and the follow used to pass `'dyn:hasMaterial'` unresolved, so it matched nothing and material-side fields (e.g. `dyn:hasWaveSpeed` for a bar) were never read.  No shipped rule depended on it (the one bar rule, `gui:shpb_c002`, renders through a `PropertyDisplayWidget` that re-reads the individual itself); pinned by `TestQueryNestedPropertiesMaterialFollow`.
- **`gui:makeReadOnly true` locks ALL populate-target fields, not just the ones the source had values for.**  See the **Populate-then-Strip pattern** section below for the full contract.
- **Statistics structure follows `tools/STATISTICS_SPEC.md`** with `configuration` / `execution` / `health` / `errors` / `components` top-level keys.  The health key for active constraint↔trigger edges is `trigger_bindings` (was `connected_signals` through commit `6fac179` — renamed because the count is bindings, not Qt signals).
- **A populated date lands, and a reset date goes back to today.**  `widget_values.set_widget_value` has a `QDateEdit` branch (through `data_handler.coerce_qdate`, the coercion `FormDataHandler` loads dates with), so selecting a batch fills the specimen's `dyn:hasManufacturedDate`; before, the locked field kept its construction default (today) although the stored record was right.  `reset_widget_to_default` sets a `QDateEdit` back to today, so clearing the batch does not leave its date behind.

## Populate-then-Strip pattern

When a form needs to display values that **belong to a referenced individual** (the canonical case today: a `dyn:Specimen` linked to a `dyn:SpecimenBatchID` via `dyn:hasSpecimenBatchID`), the same predicates must not be persisted on both sides — otherwise the two records can silently diverge on later edits.  Three coordinated seams enforce a single-source-of-truth invariant:

**1. Populate (read into the form, lock the widgets)** — a `gui:Constraint` with `gui:populateFields` + `gui:makeReadOnly true` is wired against the link predicate's value change.  When the link is set, `DependencyManager._action_populate` walks the populate list and, for each target field:
- If the source individual has a value for the property, push it via `_set_widget_value` and disable the widget.
- If the source has **no** value for the property, reset the widget to default and **still disable it**.  Letting the user type into a "missing" source field was the silent-data-loss failure mode that motivated the lock-all behaviour — the typed value would either be stripped on save by seam (2) below or silently diverge from the source.

Reconciling missing values means editing the source (the batch, the catalog material), not the dependent form.

**2. Strip-on-write (don't persist the populated values)** — the form widget calls a strip helper before `InstanceWriter.write_instance`.  Today this is `dynamat.ontology.query.batch_inheritance.strip_batch_owned_for_export(form_data)`, which drops the 8 batch-owned keys when `dyn:hasSpecimenBatchID` is set.  The strip set is a hard-coded `frozenset` so non-GUI consumers (e.g. `SpecimenLoader`) can use it without depending on `ConstraintManager`.

**3. Merge-on-read (rehydrate at load time)** — `InstanceQueryBuilder.load_full_instance_data` calls `merge_batch_inherited(data, graph)`, which fills missing batch-owned keys from the linked source's triples; `SpecimenLoader` carries its own local-name merge over the same `BATCH_OWNED_PREDICATE_LOCALS` set, which reads blank nodes on the batch through the shared `quantity_helpers.extract_measurement_dict` reader and reduces them to scalars to match its bucketed payload.  Direct values on the entity itself always win — back-compat for pre-strip records.

**Asymmetry rule**: the populate list and the strip set are not required to be identical.  `gui:specimen_c002` populates 9 fields (including `hasMaterial`) for UX; the strip set is 8 (excludes `hasMaterial`) because `dyn:SpecimenShape` has `sh:minCount 1` on the predicate directly on the specimen — moving it under the batch would require an `sh:or` shape rewrite that isn't worth the inheritance UX.  When updating one list, **update the other in the same commit** and pin the relationship in tests (see `TestBatchOwnedPredicates::test_c002_populate_list_is_superset_of_strip_set`).

**Adding a new populate-then-strip flow**:
1. Author the `gui:Constraint` with `gui:populateFields` + `gui:makeReadOnly true` against the link predicate.
2. Add a strip helper module under `dynamat.ontology.query` exposing `XXX_OWNED_PREDICATE_LOCALS` + `strip_xxx_owned_for_export(form_data)` + `merge_xxx_inherited(data, graph, ns_manager)`.
3. Wire the strip into the form widget's save flow before `write_instance`.
4. Wire the merge into both `InstanceQueryBuilder.load_full_instance_data` and any non-GUI consumer that bypasses the wizard.
5. Add a test that asserts the populate list is a superset of the strip set (or document the asymmetry explicitly, as `hasMaterial` does).

Codified 2026-05-24 (commits `04e47bc` strip+merge, `b605989` lock-all populate).

## See Also

- `src/dynamat/gui/builders/README.md` — sibling module that constructs `DependencyManager` instances per form
- `src/dynamat/ontology/rules/README.md` — the Qt-free engines and `RuleEvaluator`
- `src/dynamat/ontology/query/README.md` — `DomainQueries` unit-resolution façade backing `_convert_to_si`
- `src/dynamat/ontology/query/batch_inheritance.py` — canonical example of the Populate-then-Strip pattern (specimen ↔ batch)
- `src/dynamat/mechanical/shpb/core/README.md` — `PulseCharacteristics` formula source for pulse calculations
- `tools/STATISTICS_SPEC.md` — unified statistics structure spec
- `src/dynamat/ontology/constraints/` — TTL constraint files (`gui_constraint_vocabulary.ttl` + per-class `gui_*_rules.ttl`)
