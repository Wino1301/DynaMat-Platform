"""
Headless (Qt-free) implementation of the form-rule scenario driver.

Role
----
Replays scenario actions as edits to one stored record and runs the
record through :class:`~dynamat.gui.dependencies.rule_evaluator.RuleEvaluator`
(the executor behind the save gate) after every action, then reads the
outcome back into the same driver-agnostic :class:`Outcome` the Qt
driver reports.  This is the headless side of the Qt / headless parity
baseline: every scenario runs on both drivers with the same expectation.

Ontology Terms
--------------
- ``gui:Constraint`` -- the shipped rules, loaded by the evaluator.
- ``gui:generationTarget`` -- the one value the driver itself renders
  (see Notes).
- ``gui:applyToFields`` / ``gui:excludeClass`` / ``gui:filterByClass``
  -- the dropdown options are derived from the evaluator's active
  filter rules.
- ``qudt:QuantityValue`` -- measurement values are reported as
  ``{'value', 'unit', 'uncertainty', 'source'}`` dicts in the field's
  storage unit (``dyn:hasUnit``).

Related Modules
---------------
- ``rule_scenario_spec`` -- the protocol and data shapes implemented
  here.
- ``rule_scenario_qt_driver`` -- the reference (Qt) driver.
- :mod:`dynamat.gui.dependencies.rule_evaluator` -- the code under test.

Notes
-----
What the driver adds on top of the evaluator, and why:

- **A record, not widgets.**  ``set`` writes the value into the record
  in its stored shape, ``clear`` removes it, ``load`` merges the loaded
  values.  Values a population copies are never written back into the
  record, so clearing the population's trigger empties them, as the
  form's reset does.  A ``set`` on a field the rules hid or a
  population locked raises ``AssertionError``, as in the Qt driver.
- **Generation timing.**  The evaluator reports the pattern a generated
  ID must match, not a value, and the generation status.  The form
  acts when a generation rule's trigger changes through a user action
  (directly or through a population cascade), never while a record
  loads: it renders the ID when the status is ``"generated"`` and clears
  it otherwise (a generated value follows its inputs).  The driver does
  the same with the evaluator's own :class:`GenerationEngine` and keeps
  the result in the record, where the form keeps it in the widget.
- **Display units.**  The evaluator works in storage units; the form
  displays a power-composed result in the inputs' unit (``unit:IN2``) or
  SI, and its uncertainty spinbox keeps
  :data:`UNCERTAINTY_DECIMALS` decimals in that unit (a zero is no
  uncertainty).  :meth:`express` re-expresses a reported quantity that
  way before a quantity expectation is compared, the same allowance the
  save gate makes (``rule_conformance._shown_as``); value and
  uncertainty are still compared.
- **Not modelled** (:data:`UNSUPPORTED_KEYS`): the read-only
  property-display panel (``gui:targetWidget``), a widget with no record
  counterpart.  :data:`SKIPS` (whole scenarios skipped on this driver)
  is empty.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from dynamat.gui.dependencies.condition_evaluator import is_instance_of_class, is_placeholder
from dynamat.gui.dependencies.rule_evaluator import (
    RuleEvaluator,
    RuleOutcome,
    as_widget_value,
    widget_kind,
)
from dynamat.ontology.query.quantity_helpers import QUANTITY_VALUE_PATTERN

from rule_scenario_spec import Action, Outcome, expand, governed_fields

#: Expected-outcome keys this driver cannot produce (compared on Qt only).
UNSUPPORTED_KEYS: frozenset[str] = frozenset({
    # gui:targetWidget populations fill a read-only PropertyDisplayWidget
    # panel, never a form field; the record has nothing to evaluate.
    "display",
})

#: Scenario id -> reason the headless driver skips it (none today).
SKIPS: dict[str, str] = {}

#: Decimals of the form's uncertainty spinbox (QuantityValueWidget).
UNCERTAINTY_DECIMALS = 6


class HeadlessRuleDriver:
    """
    Drive :class:`RuleEvaluator` over a record for scenario replay.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology (the scenario conftest's isolated manager).

    Attributes
    ----------
    name : str
        Registry key, ``"headless"``.
    evaluator : RuleEvaluator
        The executor under test (shipped rules).
    unsupported : frozenset of str
        :data:`UNSUPPORTED_KEYS`.
    skips : dict of str to str
        :data:`SKIPS`.
    """

    name = "headless"
    unsupported = UNSUPPORTED_KEYS
    skips = SKIPS

    def __init__(self, ontology_manager: Any) -> None:
        self._om = ontology_manager
        self.evaluator = RuleEvaluator(ontology_manager)

    # ------------------------------------------------------------------
    # Protocol
    # ------------------------------------------------------------------

    def apply(self, form_class: str, actions: list[Action]) -> Outcome:
        """Evaluate a fresh record, replay *actions* on it, return the outcome.

        Parameters
        ----------
        form_class : str
            Prefixed or full class URI.
        actions : list of Action
            User actions in order.

        Returns
        -------
        Outcome
            State of every governed field after the last action.
        """
        cls = expand(form_class)
        record: dict[str, Any] = {}
        outcome = self.evaluator.evaluate(cls, record)
        for action in actions:
            before = outcome
            self._replay(cls, record, outcome, action)
            outcome = self.evaluator.evaluate(cls, record)
            if action["op"] != "load":
                self._generate(cls, record, before, outcome)
                outcome = self.evaluator.evaluate(cls, record)
        return self._observe(cls, outcome)

    def express(self, quantity: dict[str, Any], unit: str | None) -> dict[str, Any]:
        """A reported quantity as the form displays it in *unit* (see Notes).

        Parameters
        ----------
        quantity : dict
            ``{'value', 'unit', 'uncertainty', 'source'}`` as observed.
        unit : str or None
            Full unit URI to display in; ``None`` keeps the quantity's own.

        Returns
        -------
        dict
            A new dict: value and uncertainty converted, the uncertainty
            rounded to :data:`UNCERTAINTY_DECIMALS` decimals and ``None``
            when that leaves zero.
        """
        have = quantity.get("unit")
        unit = unit or have
        shown = dict(quantity, unit=unit)
        if have and unit != have and isinstance(quantity.get("value"), (int, float)):
            shown["value"] = self._convert(quantity["value"], have, unit)
        uncertainty = quantity.get("uncertainty")
        if isinstance(uncertainty, (int, float)):
            if have and unit != have:
                uncertainty *= self._convert(1.0, have, unit) - self._convert(0.0, have, unit)
            uncertainty = round(uncertainty, UNCERTAINTY_DECIMALS)
            shown["uncertainty"] = uncertainty or None
        return shown

    def _convert(self, value: float, from_unit: str, to_unit: str) -> float:
        dq = self._om.domain_queries
        return dq.convert_si_to_unit(dq.convert_value_to_si(value, from_unit), to_unit)

    # ------------------------------------------------------------------
    # Action replay
    # ------------------------------------------------------------------

    def _replay(
        self, cls: str, record: dict[str, Any], outcome: RuleOutcome, action: Action,
    ) -> None:
        fields = self.evaluator.form_fields(cls)
        if action["op"] == "load":
            for key, value in action["value"].items():
                uri = expand(key)
                record[uri] = self._stored(uri, value, fields.get(uri))
            return
        uri = expand(action["field"])
        assert uri in fields, f"{action['field']} is not on the form"
        population = outcome.populations.get(uri)
        assert not (population and population.read_only), (
            f"{action['field']} is read-only; a user cannot edit it"
        )
        assert not outcome.is_hidden(uri), f"{action['field']} is hidden; a user cannot edit it"
        if action["op"] == "clear":
            record.pop(uri, None)
        else:
            record[uri] = self._stored(uri, action["value"], fields[uri])

    def _stored(self, uri: str, value: Any, meta: Any) -> Any:
        """A scenario value in the shape :func:`record_values` reads from RDF."""
        if widget_kind(meta) == "measurement":
            if isinstance(value, dict):
                stored = {"pattern": QUANTITY_VALUE_PATTERN, "value": float(value["value"]),
                          "unit": expand(value.get("unit")) or self.evaluator.storage_unit(uri)}
                if value.get("uncertainty"):
                    stored["uncertainty"] = float(value["uncertainty"])
                return stored
            return {"pattern": QUANTITY_VALUE_PATTERN, "value": float(value),
                    "unit": self.evaluator.storage_unit(uri)}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return expand(value)

    def _generate(
        self, cls: str, record: dict[str, Any], before: RuleOutcome, after: RuleOutcome,
    ) -> None:
        """Render or clear the IDs whose generation trigger the action changed (see Notes)."""
        fields = self.evaluator.form_fields(cls)
        for target, generation in after.generations.items():
            rule = generation.constraint
            changed = any(
                as_widget_value(before.form_values.get(t), fields.get(t))
                != as_widget_value(after.form_values.get(t), fields.get(t))
                for t in rule.triggers
            )
            if not changed:
                continue
            value = None
            if generation.status == "generated":
                value = self.evaluator.generation_engine.generate_with_material_code(
                    rule.generation_template, generation.material,
                )
            if value is None:
                record.pop(target, None)
            else:
                record[target] = value

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _observe(self, cls: str, outcome: RuleOutcome) -> Outcome:
        fields = self.evaluator.form_fields(cls)
        groups = governed_fields(self.evaluator.constraints_for_class(cls))
        computed = {t for t, c in outcome.calculations.items() if c.status == "computed"}
        return {
            "visible": frozenset(
                f for f in groups["visibility"] if f in fields and not outcome.is_hidden(f)
            ),
            "hidden": frozenset(
                f for f in groups["visibility"] if f in fields and outcome.is_hidden(f)
            ),
            "absent": frozenset(
                f for f in groups["visibility"] | groups["value"] if f not in fields
            ),
            "values": {
                f: self._read(f, outcome.form_values.get(f), fields[f], f in computed)
                for f in groups["value"] if f in fields
            },
            "disabled": frozenset(
                f for f, p in outcome.populations.items() if p.read_only
            ),
            "options": {
                f: self._options(f, fields[f], outcome)
                for f in groups["options"]
                if f in fields and widget_kind(fields[f]) == "object_combo"
            },
            "display": {},
            "errors": list(outcome.errors),
        }

    def _read(self, uri: str, value: Any, meta: Any, computed: bool) -> Any:
        """A form value as the Qt driver reads the widget back."""
        kind = widget_kind(meta)
        if kind == "measurement":
            if not isinstance(value, dict) or "value" not in value:
                return {"value": 0.0, "unit": self.evaluator.storage_unit(uri),
                        "uncertainty": None, "source": None}
            return {
                "value": float(value["value"]),
                "unit": expand(value.get("unit")) or self.evaluator.storage_unit(uri),
                "uncertainty": float(value["uncertainty"]) if value.get("uncertainty") else None,
                "source": "Computed" if computed else value.get("source"),
            }
        if kind == "object_multi":
            items = value if isinstance(value, list) else [value] if value else []
            return sorted(str(v) for v in items)
        if isinstance(value, list):
            value = value[0] if value else None
        if kind in ("object_combo", "combo"):
            return None if value is None or is_placeholder(str(value)) else str(value)
        if kind == "checkbox":
            return bool(value) if value is not None else as_widget_value(None, meta)
        if kind == "spinbox":
            return int(float(value)) if value is not None else as_widget_value(None, meta)
        if kind == "double_spinbox":
            return float(value) if value is not None else as_widget_value(None, meta)
        if kind == "date":
            if isinstance(value, (date, datetime)):
                return value.isoformat()[:10]
            return str(value) if value else date.today().isoformat()
        if kind == "text":
            return "" if value is None else str(value)
        return value

    def _options(self, uri: str, meta: Any, outcome: RuleOutcome) -> frozenset[str | None]:
        """The filtered dropdown's entries (``None`` = the placeholder)."""
        graph = self._om.graph
        active = [r for r in outcome.filters.values() if uri in (r.apply_to_fields or ())]
        entries: set[str | None] = set() if meta.is_required else {None}
        for instance in self._om.domain_queries.get_instances_of_class(
            meta.range_class, include_subclasses=True,
        ):
            candidate = instance["uri"]
            if any(
                any(is_instance_of_class(graph, candidate, c) for c in r.exclude_classes or ())
                or (r.filter_by_classes and not any(
                    is_instance_of_class(graph, candidate, c) for c in r.filter_by_classes))
                for r in active
            ):
                continue
            entries.add(candidate)
        return frozenset(entries)
