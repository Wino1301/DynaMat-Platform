"""
Execute the ``gui:`` form rules over one stored record, without Qt.

Role
----
The record-level twin of :class:`DependencyManager`.  Where the
dependency manager runs the ``gui:Constraint`` rules against live
widgets, :class:`RuleEvaluator` runs the same rules against one
record's values (a property-URI dict read from RDF) and reports the
outcome the rules produce: each governed field's final visibility, each
derived value with its propagated uncertainty (in the target's
``dyn:hasUnit`` storage unit), each value a read-only population copies
from a selected individual, the pattern a generated ID must match, and
the classes a filtered dropdown admits.  The save gate
(:class:`dynamat.ontology.input_contract.InputContract`, through
:mod:`dynamat.ontology.rule_conformance`) compares a record against
that outcome, so a record written by any writer is held to what the
form would have produced.

There is no second copy of the rule semantics here.  Rules are parsed
by :class:`ConstraintManager`, conditions decided by
:func:`condition_evaluator.evaluate_condition`, formulas and their
uncertainty run by :meth:`CalculationEngine.calculate_with_uncertainty`,
units converted by the ontology manager's QUDT façade
(``ontology_manager.domain_queries``) and ID templates rendered by
:meth:`GenerationEngine.template_pattern`.  What this module adds is
the orchestration :class:`DependencyManager` does against widgets:
which rules apply to a class, the order they run in, how a stored
value reads as a widget value, and how calculation inputs resolve.

The module imports no Qt, which is what lets the ontology layer's save
gate use it.

Ontology Terms
--------------
- ``gui:Constraint`` / ``gui:forClass`` / ``gui:priority`` — the rules,
  collected along the record class's ``rdfs:subClassOf`` chain and run
  in descending priority.
- ``gui:targetRecordsInput`` — the target is the record's own copy of
  a catalog value (``dyn:hasPulseSpeed``), read in the catalog's place
  when a stored record is checked.
- ``gui:showFields`` / ``gui:hideFields`` — visibility ops; a rule
  managing one direction is inverted when its condition fails.
- ``gui:calculationFunction`` / ``gui:calculationInputs`` /
  ``gui:calculationTarget`` — derived values; nested inputs follow
  object links through individuals (``dyn:hasIncidentBar`` ->
  ``dyn:hasMaterial`` -> ``dyn:hasWaveSpeed``).  Several rules may
  share a target (``gui:specimen_c005`` / ``c007`` / ``c009``).
- ``gui:populateFields`` / ``gui:makeReadOnly`` / ``gui:targetWidget``
  — values copied from a selected individual (following
  ``dyn:hasMaterial`` for fields the individual lacks).
- ``gui:generationTemplate`` / ``gui:generationTarget`` — the
  ``dyn:hasSpecimenID`` pattern, with ``dyn:hasMaterialCode``.
- ``gui:applyToFields`` / ``gui:excludeClass`` / ``gui:filterByClass``
  — dropdown filters.
- ``dyn:hasUnit`` — the canonical storage unit a derived value is
  expressed in.
- ``qudt:QuantityValue`` / ``qudt:standardUncertainty`` — measurement
  values and the uncertainty propagated from them.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` — the Qt executor
  of the same rules; its helpers listed under Notes should delegate
  here so the two executors share one implementation.
- :mod:`dynamat.ontology.rule_conformance` — turns a
  :class:`RuleOutcome` into save-gate violations.
- :mod:`dynamat.ontology.rules.constraint_manager`,
  :mod:`~dynamat.ontology.rules.condition_evaluator`,
  :mod:`~dynamat.ontology.rules.calculation_engine`,
  :mod:`~dynamat.ontology.rules.generation_engine` — the engines.
- :mod:`dynamat.ontology.query.quantity_helpers` — the measurement
  BNode reader behind :func:`record_values`.

Notes
-----
**The pass.**  :meth:`RuleEvaluator.evaluate` replays
``DependencyManager``'s full pass (the one it runs when a form is built
and again after a record loads) over the record's values: every rule of
the class chain, in descending ``gui:priority``; a rule whose condition
holds applies visibility, generation and filter ops in that order; a
rule that fails applies its inverse when it manages one visibility
direction (or filters); population runs whatever the condition, and
re-runs the rules triggered by every field it fills.  A field whose
visibility changes re-runs the rules it triggers, and a filter that
drops a selected value re-runs that field's rules.  The last rule to
touch a field wins.  Calculated fields are settled after the pass (see
:meth:`RuleEvaluator.evaluate`).  Only fields on the class's form
(``get_class_metadata_for_form``) take part, as only they have widgets.

**Hidden fields.**  A field the rules hid is ignored while hidden: as a
trigger it reads as unset (``None``), except to the rule governing its
own visibility (:func:`rule_trigger_values`); as a calculation input it
does not resolve; as a calculated target it is cleared.  The record
must not contain it (the gate's visibility finding).

**Placeholders.**  ``"(Select...)"`` is never a value
(:func:`condition_evaluator.is_placeholder`): it does not fire
``gui:anyValue``, select a population source, start a nested input or
name a generation's material.

**Reading a stored value as a widget value.**  A condition sees what
the widget would show: a measurement its number (``0.0`` when unset,
the spinbox default, which ``gui:anyValue`` matches), a single-valued
object field its URI (the ``"(Select...)"`` placeholder when unset), a
multi-valued one the list of URIs (``None`` when empty), a checkbox a
bool (``False`` when unset).  :func:`widget_kind` mirrors the widget
factory's ``resolve_widget_type`` to decide which.

**Deliberate differences from the live form** (each documented where
it lives):

- A population rule whose trigger is empty leaves the record's values
  alone.  On the form a user clearing the trigger resets the populated
  fields, but that is a transition (clearing what a previous selection
  filled); in a settled record those fields hold what the user typed.
  The form's own full passes skip that reset too.
- A nested input's value is converted to SI with its own
  ``qudt:unit``; the form uses the final property's ``dyn:hasUnit``.
  They agree whenever the individual stores its canonical unit, which
  the unit shapes now enforce at every save.
- Nested inputs' ``qudt:standardUncertainty`` is propagated; the form
  propagates flat (widget) inputs' only and the SHPB equipment page
  injects the full propagation afterwards.
- An individual the ontology graph does not type (a dangling
  reference) populates nothing, and a calculation through it is
  ``"unverifiable"``: the form only ever offers known individuals, and
  ``sh:class`` already reports the reference.
- A generation whose material input is empty or a placeholder sets no
  expectation (the form no longer fires ``gui:anyValue`` on a
  placeholder, so it generates nothing either).

**Convergence items** (helpers ``DependencyManager`` holds privately
today and should delegate here): ``_collect_class_chain`` and the
chain-and-priority constraint collection in ``setup_dependencies``
(:meth:`RuleEvaluator.class_chain`, :meth:`constraints_for_class`);
``_should_apply_inverse`` (:func:`should_apply_inverse`);
``_resolve_calculation_inputs`` / ``_resolve_flat_input`` /
``_resolve_nested_input`` / ``_resolve_input_uncertainties``
(:meth:`resolve_flat_input`, :meth:`resolve_nested_input`);
``_convert_to_si`` / ``_convert_result_to_target_unit``
(:meth:`storage_unit` plus the ``domain_queries`` façade);
``_query_nested_properties`` (:meth:`query_nested_properties`); the
material lookup in ``_action_generate``
(:meth:`GenerationEngine.template_pattern`); and the widget factory's
``resolve_widget_type`` (:func:`widget_kind`).  The display-side
helpers (``_derive_compositional_target_unit``, ``precision.decimals_for``)
stay in the form (the value's rounding does not: a calculated value is
rounded with :func:`~dynamat.ontology.core.precision.round_calculated`
here as on the form, GUI-parity audit D3): the gate compares in the canonical storage unit,
so a display unit only matters through the rounding it leaves behind
(see :mod:`dynamat.ontology.rule_conformance`).  Already shared
(2026-10-09): :func:`rule_trigger_values` (the trigger read with
hidden-field masking), :func:`calculation_rules_by_target` /
:func:`generation_rules_by_target` (what the calculation and generation
settlements walk) and :data:`MAX_RETRIGGER_DEPTH`.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from rdflib import BNode, Graph, URIRef
from rdflib import Literal as RDFLiteral
from rdflib.namespace import RDF, RDFS

from dynamat.ontology import NamespaceManager
from dynamat.ontology.core.precision import round_calculated
from dynamat.ontology.query.quantity_helpers import (
    BOUNDS_PATTERN,
    QUANTITY_VALUE_PATTERN,
    extract_measurement_dict,
)
from dynamat.ontology.value_roles import is_own_determination

from ._kwarg_helpers import _extract_kwarg
from .calculation_engine import CalculationEngine
from .condition_evaluator import (
    evaluate_condition,
    is_instance_of_class,
    is_placeholder,
    masked_trigger_values,
)
from .constraint_manager import Constraint, ConstraintManager
from .generation_engine import GenerationEngine

if TYPE_CHECKING:
    from pathlib import Path

    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.schema.metadata import PropertyMetadata

logger = logging.getLogger(__name__)

_DYN_NS = "https://dynamat.utep.edu/ontology#"
_HAS_MATERIAL = _DYN_NS + "hasMaterial"
_HAS_UNIT = URIRef(_DYN_NS + "hasUnit")

# Text of the empty entry the widget factory puts on an optional object combo.
_COMBO_PLACEHOLDER = "(Select...)"

# Value a measurement spinbox shows before anything is entered.
_EMPTY_MEASUREMENT = 0.0

#: Bound on re-trigger cascades (a population filling a trigger, a
#: visibility change on a trigger, a filter dropping a selection).  Real
#: chains are one or two levels (batch -> material -> composite phases);
#: the bound only stops a cyclic rule set.  ``DependencyManager`` bounds
#: its visibility cascades with the same value.
MAX_RETRIGGER_DEPTH = 8

#: Outcome of one calculation rule (see :class:`CalculationOutcome`).
CalculationStatus = Literal[
    "computed", "inputs_missing", "failed", "unverifiable", "not_applicable",
]

#: Outcome of a generation target (see :class:`GenerationOutcome`).
GenerationStatus = Literal["generated", "inputs_missing", "not_applicable"]

#: Widget families :func:`widget_kind` distinguishes.
WidgetKind = Literal[
    "measurement", "object_combo", "object_multi", "combo", "checkbox",
    "date", "spinbox", "double_spinbox", "text", "none",
]


# ============================================================================
# Outcome types
# ============================================================================

@dataclass(frozen=True)
class CalculationOutcome:
    """
    What one calculation rule expects of its target.

    Parameters
    ----------
    constraint : Constraint
        The rule (``gui:calculationFunction`` set).
    status : {"computed", "inputs_missing", "failed", "unverifiable", "not_applicable"}
        ``"computed"`` — every input resolved and the formula ran;
        ``"inputs_missing"`` — an input is absent, zero, hidden or
        unreachable, so the form clears the target; ``"failed"`` — the
        formula rejected its inputs (e.g. a negative diameter), so the
        form leaves the target alone and nothing is expected;
        ``"unverifiable"`` — a nested input starts at an individual the
        ontology graph does not know (a dangling reference, which
        ``sh:class`` reports), so nothing is expected either;
        ``"not_applicable"`` — no rule deriving the target has a
        condition that holds, so the form clears the target (the
        constraint is then the last rule that derives it).
    value : float or None
        Expected value in :attr:`unit` (``None`` unless computed).
    uncertainty : float
        Expected absolute standard uncertainty in :attr:`unit`; ``0.0``
        when no input carries one.
    unit : str or None
        Full URI of the target's ``dyn:hasUnit``; ``None`` for a target
        without one (a plain count), whose value is SI as computed.
    missing_inputs : tuple of str
        Inputs that did not resolve (form-field URI of a nested input).
    recorded : bool
        The record holds its own copy of the rule's input
        (``gui:targetRecordsInput``) and the other rules were run with
        it; :attr:`value` is then what the catalog gives today.  Only
        set by ``evaluate(..., recorded_inputs=True)``.
    """

    constraint: Constraint
    status: CalculationStatus
    value: float | None = None
    uncertainty: float = 0.0
    unit: str | None = None
    missing_inputs: tuple[str, ...] = ()
    recorded: bool = False


@dataclass(frozen=True)
class PopulationOutcome:
    """
    A value a population rule copies onto a field.

    Parameters
    ----------
    constraint : Constraint
        The rule (``gui:populateFields`` set).
    source : str
        URI of the selected individual the value comes from.
    expected : Any
        The individual's value as
        :meth:`OntologyManager.get_individual_property_values` returns
        it (URI or literal string, measurement dict, or list); ``None``
        when the individual has none, in which case the form empties
        the field.
    read_only : bool
        ``gui:makeReadOnly``: the user cannot change the copied value.
    """

    constraint: Constraint
    source: str
    expected: Any
    read_only: bool


@dataclass(frozen=True)
class GenerationOutcome:
    """
    The pattern a generated value must match.

    Parameters
    ----------
    constraint : Constraint
        The rule (``gui:generationTemplate`` set).
    material : str or None
        Material URI the template was rendered for.
    pattern : re.Pattern or None
        :meth:`GenerationEngine.template_pattern`; ``None`` when the
        template could not be rendered (nothing to check).
    status : {"generated", "inputs_missing", "not_applicable"}
        ``"generated"`` — a rule's condition holds and its material
        renders (:attr:`pattern` set); ``"inputs_missing"`` — a rule's
        condition holds but no material code resolves; ``"not_applicable"``
        — no generation rule for the target applies (the constraint is
        then the last rule that generates it).  On the form the last two
        clear a generated value when a user change leads there, but a
        loaded record keeps its stored ID, so neither sets an
        expectation for a stored record.
    """

    constraint: Constraint
    material: str | None
    pattern: re.Pattern[str] | None
    status: GenerationStatus = "generated"


@dataclass
class RuleOutcome:
    """
    The state the rules leave a record's form in.

    Attributes
    ----------
    class_uri : str
        Full URI of the class the record was evaluated as.
    constraints : list of Constraint
        Rules that applied (class chain, descending priority).
    visibility : dict of str to bool
        Final visibility of every form field a visibility op touched;
        a field absent from the dict was never touched and is visible.
    visibility_source : dict of str to tuple of (Constraint, bool)
        The rule that last set each entry of :attr:`visibility`, and
        whether it did so through its inverse (condition not met).
    calculations : dict of str to CalculationOutcome
        Per visible calculation target on the form, what the
        settlement after the pass left in it (see
        :meth:`RuleEvaluator.evaluate`); a hidden target has no entry
        (it is cleared, and its presence is a visibility finding).
    populations : dict of str to PopulationOutcome
        Per populated field, the last population that wrote it.
    generations : dict of str to GenerationOutcome
        Per generation target on the form, what the settlement after the
        pass left in it: the last rule whose condition held, or a
        ``"not_applicable"`` outcome.
    filters : dict of str to Constraint
        Filter rules whose condition held at the end of the pass, by
        rule URI.
    form_values : dict of str to Any
        The record's values after population and calculation, as the
        form would hold them.
    errors : list of tuple of (str, str)
        ``(rule URI, message)`` for rules that could not be evaluated
        (``gui:triggers`` / ``gui:whenValue`` count mismatch); the form
        logs and skips the same rules.
    """

    class_uri: str
    constraints: list[Constraint] = field(default_factory=list)
    visibility: dict[str, bool] = field(default_factory=dict)
    visibility_source: dict[str, tuple[Constraint, bool]] = field(default_factory=dict)
    calculations: dict[str, CalculationOutcome] = field(default_factory=dict)
    populations: dict[str, PopulationOutcome] = field(default_factory=dict)
    generations: dict[str, GenerationOutcome] = field(default_factory=dict)
    filters: dict[str, Constraint] = field(default_factory=dict)
    form_values: dict[str, Any] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)

    def is_hidden(self, field_uri: str) -> bool:
        """``True`` when the rules leave *field_uri* hidden."""
        return self.visibility.get(field_uri, True) is False


# ============================================================================
# Pure helpers
# ============================================================================

def record_values(
    graph: Graph, subject: URIRef | BNode, ontology_graph: Graph | None = None,
) -> dict[str, Any]:
    """
    Read one record's property values the way the form loads them.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the record (and its measurement blank nodes).
    subject : rdflib.URIRef or rdflib.BNode
        The record node.
    ontology_graph : rdflib.Graph, optional
        Graph holding the property definitions.  Given, the record's own
        determination of something it also reads is left out
        (:func:`~dynamat.ontology.value_roles.is_own_determination`: a
        striker velocity from the incident pulse), as no form field or
        rule input holds it.

    Returns
    -------
    dict of str to Any
        Full property URI to value; ``rdf:type`` is skipped.  An object
        URI reads as its string, a literal as its Python value (unknown
        datatypes as their lexical form), a ``qudt:QuantityValue`` or
        bounds blank node as its
        :func:`~dynamat.ontology.query.quantity_helpers.extract_measurement_dict`
        dict.  A property with several values maps to a list.  Other
        blank nodes (nested structured records) are skipped: no rule
        reads them.
    """
    collected: dict[str, list[Any]] = defaultdict(list)
    for predicate, obj in graph.predicate_objects(subject):
        if predicate == RDF.type:
            continue
        if ontology_graph is not None and is_own_determination(graph, subject, obj, predicate, ontology_graph):
            continue
        if isinstance(obj, URIRef):
            value: Any = str(obj)
        elif isinstance(obj, RDFLiteral):
            python = obj.toPython()
            value = str(obj) if isinstance(python, RDFLiteral) else python
        else:
            value = extract_measurement_dict(graph, obj)
            if value is None:
                continue
        collected[str(predicate)].append(value)
    return {k: v[0] if len(v) == 1 else v for k, v in collected.items()}


def widget_kind(meta: PropertyMetadata | None) -> WidgetKind:
    """
    Name the widget family the form builds for a property.

    Qt-free mirror of
    :func:`dynamat.gui.core.widget_factory.resolve_widget_type` (which
    sits in a module that imports PyQt6), collapsed to the families
    whose read-back differs.

    Parameters
    ----------
    meta : PropertyMetadata or None
        The property's form metadata; ``None`` when unknown.

    Returns
    -------
    str
        One of :data:`WidgetKind`.
    """
    if meta is None:
        return "none"
    if meta.is_read_only and meta.data_type == "string":
        return "none"                    # a QLabel; never read back
    if meta.compatible_units:
        return "measurement"
    if meta.data_type == "object":
        if meta.range_class:
            return "object_combo" if meta.is_functional else "object_multi"
        return "combo"
    suggested = meta.suggested_widget_type
    if suggested in ("combo", "checkbox", "date", "spinbox", "double_spinbox"):
        return suggested
    if suggested in ("line_edit", "specimen_id"):
        return "text"
    return "none"                        # text_area / label: no read-back branch


def empty_widget_value(meta: PropertyMetadata | None) -> Any:
    """
    Value a widget reads back when its field has nothing stored.

    Parameters
    ----------
    meta : PropertyMetadata or None
        The property's form metadata.

    Returns
    -------
    Any
        ``0.0`` for a measurement, the ``"(Select...)"`` placeholder for
        a single-valued object combo, the first enumeration value for a
        literal combo, ``False`` (or the declared default) for a
        checkbox, ``0`` / ``0.0`` (or the default) for a spinbox, ``""``
        for a text field, ``None`` otherwise (empty multi-select, date,
        unknown).
    """
    kind = widget_kind(meta)
    default = meta.default_value if meta is not None else None
    if kind == "measurement":
        return None if meta.is_bounds else _EMPTY_MEASUREMENT
    if kind == "object_combo":
        return _COMBO_PLACEHOLDER
    if kind == "combo":
        return meta.valid_values[0] if meta.valid_values else ""
    if kind == "checkbox":
        return bool(default) if default is not None else False
    if kind == "spinbox":
        return int(default) if default is not None else 0
    if kind == "double_spinbox":
        return float(default) if default is not None else 0.0
    if kind == "text":
        return ""
    return None


def as_widget_value(value: Any, meta: PropertyMetadata | None) -> Any:
    """
    Read a stored value as the widget bound to its field would return it.

    Parameters
    ----------
    value : Any
        A :func:`record_values` value, or ``None`` when absent.
    meta : PropertyMetadata or None
        The property's form metadata.

    Returns
    -------
    Any
        What ``widget_values.extract_widget_value`` would return; see
        the module Notes.
    """
    if value is None:
        return empty_widget_value(meta)
    kind = widget_kind(meta)
    if isinstance(value, dict):
        if kind == "measurement" and value.get("pattern") != BOUNDS_PATTERN:
            return value.get("value", _EMPTY_MEASUREMENT)
        return value
    if kind == "object_multi":
        items = value if isinstance(value, list) else [value]
        return [str(v) for v in items] or None
    if isinstance(value, list):
        # A functional field holding several values: a combo shows one.
        value = value[0] if value else None
        if value is None:
            return empty_widget_value(meta)
    if kind == "checkbox":
        return bool(value)
    if kind in ("date", "none"):
        return None
    return value


def should_apply_inverse(constraint: Constraint) -> bool:
    """
    Whether a rule's inverse fires when its condition fails.

    Mirror of ``DependencyManager._should_apply_inverse``: filters
    always invert (the dropdown is restored), and a visibility rule
    inverts only when it manages exactly one direction (show XOR hide);
    a rule naming both directions is complete on its own.

    Parameters
    ----------
    constraint : Constraint
        The rule.

    Returns
    -------
    bool
        ``True`` when the inverse applies.
    """
    if constraint.has_filter_op():
        return True
    if not constraint.has_visibility_ops():
        return False
    return bool(constraint.show_fields) != bool(constraint.hide_fields)


def calculation_rules_by_target(rules: list[Constraint]) -> dict[str, list[Constraint]]:
    """
    Group the calculation rules of a form by the field they derive.

    Both executors settle a calculated field from this grouping (see
    :meth:`RuleEvaluator.evaluate` Notes): several rules may derive one
    field (``gui:specimen_c005`` / ``c007`` / ``c009`` all write
    ``dyn:hasOriginalCrossSection``, one per shape).

    Parameters
    ----------
    rules : list of Constraint
        The form's rules in pass order (descending ``gui:priority``).

    Returns
    -------
    dict of str to list of Constraint
        Target URI to the rules deriving it, in pass order; targets in
        order of first appearance.
    """
    by_target: dict[str, list[Constraint]] = {}
    for rule in rules:
        if rule.has_calculation_op() and rule.calculation_target:
            by_target.setdefault(rule.calculation_target, []).append(rule)
    return by_target


def generation_rules_by_target(rules: list[Constraint]) -> dict[str, list[Constraint]]:
    """
    Group the generation rules of a form by the field they generate.

    The generation twin of :func:`calculation_rules_by_target`, walked
    by both executors' generation settlement.

    Parameters
    ----------
    rules : list of Constraint
        The form's rules in pass order (descending ``gui:priority``).

    Returns
    -------
    dict of str to list of Constraint
        Target URI to the rules generating it, in pass order.
    """
    by_target: dict[str, list[Constraint]] = {}
    for rule in rules:
        if rule.has_generation_op() and rule.generation_target:
            by_target.setdefault(rule.generation_target, []).append(rule)
    return by_target


def rule_trigger_values(
    rule: Constraint,
    read: Callable[[str], Any],
    on_form: Callable[[str], bool],
    is_hidden: Callable[[str], bool],
) -> dict[str, Any]:
    """
    Read a rule's trigger values, with the triggers the rules hid unset.

    The one trigger read both executors use: every trigger on the form
    is read, then :func:`condition_evaluator.masked_trigger_values`
    turns a hidden one into ``None`` unless the rule governs that
    field's own visibility.

    Parameters
    ----------
    rule : Constraint
        The rule whose ``gui:triggers`` are read.
    read : callable
        ``read(property_uri)`` -> the field's widget value.
    on_form : callable
        ``on_form(property_uri)`` -> whether the form has the field.
    is_hidden : callable
        ``is_hidden(property_uri)`` -> whether the rules hid the field.

    Returns
    -------
    dict of str to Any
        Trigger URI to value, in ``gui:triggers`` order; triggers not
        on the form are left out.
    """
    raw = {t: read(t) for t in rule.triggers if on_form(t)}
    own = set(rule.show_fields or ()) | set(rule.hide_fields or ())
    return masked_trigger_values(raw, is_hidden, own)


# ============================================================================
# Evaluator
# ============================================================================

@dataclass(frozen=True)
class _RecordedInput:
    """The record's own copy of a nested input, in SI (``gui:targetRecordsInput``)."""

    field_uri: str
    si_value: float
    si_uncertainty: float


@dataclass
class _PassState:
    """Mutable state of one :meth:`RuleEvaluator.evaluate` pass."""

    outcome: RuleOutcome
    fields: dict[str, PropertyMetadata]
    values: dict[str, Any]
    by_trigger: dict[str, list[Constraint]]
    recorded: dict[tuple[str, ...], _RecordedInput] = field(default_factory=dict)

    def on_form(self, field_uri: str) -> bool:
        return field_uri in self.fields

    def is_hidden(self, field_uri: str) -> bool:
        """Whether the rules have hidden *field_uri* so far in this pass."""
        return self.outcome.is_hidden(field_uri)

    def widget_value(self, field_uri: str) -> Any:
        return as_widget_value(self.values.get(field_uri), self.fields.get(field_uri))

    def trigger_values(self, rule: Constraint) -> dict[str, Any]:
        """*rule*'s trigger values, hidden triggers unset (:func:`rule_trigger_values`)."""
        return rule_trigger_values(rule, self.widget_value, self.on_form, self.is_hidden)


class RuleEvaluator:
    """
    Run the ``gui:`` form rules over one record's values, without Qt.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology: the class hierarchy, form metadata, catalog
        individuals (bars, materials, batches) and the QUDT unit façade
        (``domain_queries``).
    constraint_dir : pathlib.Path or None, optional
        Directory of ``gui_*_rules.ttl`` files; ``None`` reads the
        shipped rules (``Config.ONTOLOGY_DIR / "constraints"``).
    constraint_manager : ConstraintManager or None, optional
        An already-loaded manager to share; overrides *constraint_dir*.

    Attributes
    ----------
    ontology_manager : OntologyManager
        The injected manager.
    calculation_engine : CalculationEngine
        Formula and uncertainty registry.

    See Also
    --------
    DependencyManager : Executes the same rules against live widgets.
    dynamat.ontology.rule_conformance.check_rule_conformance : Compares
        a stored record with :meth:`evaluate`'s outcome.

    Notes
    -----
    Construction is cheap: the rule files are parsed, and form
    metadata read, on first use, so a save gate can hold an evaluator
    it may never call.  Per-class results (class chain, rules, form
    fields) are cached for the evaluator's lifetime; build a new one
    after an ontology reload.

    Examples
    --------
    >>> evaluator = RuleEvaluator(ontology_manager)  # doctest: +SKIP
    >>> outcome = evaluator.evaluate("dyn:Specimen", {  # doctest: +SKIP
    ...     DYN + "hasShape": DYN + "CylindricalShape",
    ...     DYN + "hasOriginalDiameter": {"value": 6.35, "unit": "unit:MilliM"},
    ... })
    >>> outcome.calculations[DYN + "hasOriginalCrossSection"].value  # doctest: +SKIP
    31.669217...
    """

    def __init__(
        self,
        ontology_manager: OntologyManager,
        *,
        constraint_dir: Path | None = None,
        constraint_manager: ConstraintManager | None = None,
    ) -> None:
        self.ontology_manager = ontology_manager
        self.calculation_engine = CalculationEngine()
        self._constraint_dir = constraint_dir
        self._constraint_manager = constraint_manager
        self._generation_engine: GenerationEngine | None = None
        self._chain_cache: dict[str, list[str]] = {}
        self._rule_cache: dict[str, list[Constraint]] = {}
        self._field_cache: dict[str, dict[str, PropertyMetadata]] = {}
        self._unit_cache: dict[str, str | None] = {}

    # ------------------------------------------------------------------
    # Lazy engines
    # ------------------------------------------------------------------

    @property
    def constraint_manager(self) -> ConstraintManager:
        """The rule registry, loaded on first access."""
        if self._constraint_manager is None:
            self._constraint_manager = ConstraintManager(self._constraint_dir)
        return self._constraint_manager

    @property
    def generation_engine(self) -> GenerationEngine:
        """The ID-template engine, built on first access."""
        if self._generation_engine is None:
            self._generation_engine = GenerationEngine(self.ontology_manager)
        return self._generation_engine

    # ------------------------------------------------------------------
    # Class-level lookups
    # ------------------------------------------------------------------

    def class_chain(self, class_uri: str) -> list[str]:
        """
        Return *class_uri* followed by every named ``rdfs:subClassOf`` ancestor.

        Mirror of ``DependencyManager._collect_class_chain``: a rule on
        an abstract parent (``dyn:SpecimenModel``) reaches a form for a
        subclass (``dyn:LatticeManufacturingInstance``).

        Parameters
        ----------
        class_uri : str
            Full class URI.

        Returns
        -------
        list of str
            The class first, then ancestors breadth-unordered; blank-node
            superclasses (OWL restrictions) are skipped.
        """
        cached = self._chain_cache.get(class_uri)
        if cached is not None:
            return cached
        graph = self.ontology_manager.graph
        chain = [class_uri]
        visited = {class_uri}
        queue = [URIRef(class_uri)]
        while queue:
            current = queue.pop()
            for parent in graph.objects(current, RDFS.subClassOf):
                if isinstance(parent, URIRef) and str(parent) not in visited:
                    visited.add(str(parent))
                    chain.append(str(parent))
                    queue.append(parent)
        self._chain_cache[class_uri] = chain
        return chain

    def constraints_for_class(self, class_uri: str) -> list[Constraint]:
        """
        Return the rules that apply to a form for *class_uri*.

        Collects the rules of every class in :meth:`class_chain`,
        removes duplicates by URI, and sorts by descending
        ``gui:priority`` (stable), as
        ``DependencyManager.setup_dependencies`` does.

        Parameters
        ----------
        class_uri : str
            Full or prefixed class URI.

        Returns
        -------
        list of Constraint
            Possibly empty.
        """
        class_uri = self._full_uri(class_uri)
        cached = self._rule_cache.get(class_uri)
        if cached is not None:
            return cached
        seen: set[str] = set()
        rules: list[Constraint] = []
        for cls in self.class_chain(class_uri):
            for rule in self.constraint_manager.get_constraints_for_class(cls):
                if rule.uri not in seen:
                    seen.add(rule.uri)
                    rules.append(rule)
        rules.sort(key=lambda c: c.priority, reverse=True)
        self._rule_cache[class_uri] = rules
        return rules

    def governed_classes(self, type_uris: list[str]) -> list[str]:
        """
        Pick the classes a record with these ``rdf:type`` values is evaluated as.

        Parameters
        ----------
        type_uris : list of str
            The record's explicit types.

        Returns
        -------
        list of str
            Each type that has rules (through its chain), minus any
            type that is an ancestor of another such type: the most
            specific form wins, as it carries every ancestor's rules.
        """
        candidates = [t for t in dict.fromkeys(type_uris) if self.constraints_for_class(t)]
        return [
            t for t in candidates
            if not any(t != u and t in self.class_chain(u) for u in candidates)
        ]

    def form_fields(self, class_uri: str) -> dict[str, PropertyMetadata]:
        """
        Return the fields the form for *class_uri* shows, by property URI.

        Parameters
        ----------
        class_uri : str
            Full class URI.

        Returns
        -------
        dict of str to PropertyMetadata
            From :meth:`OntologyManager.get_class_metadata_for_form`;
            properties without a ``gui:hasFormGroup`` have no widget and
            so never take part in a rule.
        """
        cached = self._field_cache.get(class_uri)
        if cached is None:
            metadata = self.ontology_manager.get_class_metadata_for_form(class_uri)
            cached = {prop.uri: prop for prop in metadata.properties}
            self._field_cache[class_uri] = cached
        return cached

    def display_units(self, class_uri: str, property_uri: str) -> list[str]:
        """
        Return the units the form's measurement widget offers for a field.

        Parameters
        ----------
        class_uri : str
            Full class URI of the form.
        property_uri : str
            Full property URI of the field.

        Returns
        -------
        list of str
            Full unit URIs of the field's ``compatible_units`` (QUDT
            units of its quantity kind); empty for a field that is not
            a measurement or not on the form.
        """
        meta = self.form_fields(class_uri).get(property_uri)
        if meta is None or not meta.compatible_units:
            return []
        return [self._full_uri(unit.uri) for unit in meta.compatible_units]

    def storage_unit(self, property_uri: str) -> str | None:
        """
        Return the full URI of a property's ``dyn:hasUnit`` storage unit.

        Parameters
        ----------
        property_uri : str
            Full property URI.

        Returns
        -------
        str or None
            ``None`` when the property declares no unit (a count or a
            non-measurement).
        """
        if property_uri not in self._unit_cache:
            annotation = self.ontology_manager.graph.value(URIRef(property_uri), _HAS_UNIT)
            self._unit_cache[property_uri] = (
                self._full_uri(str(annotation)) if annotation is not None else None
            )
        return self._unit_cache[property_uri]

    # ------------------------------------------------------------------
    # The pass
    # ------------------------------------------------------------------

    def evaluate(
        self, class_uri: str, values: dict[str, Any], *, recorded_inputs: bool = False,
    ) -> RuleOutcome:
        """
        Run the rules for *class_uri* over one record's values.

        Parameters
        ----------
        class_uri : str
            Full or prefixed class URI the record is evaluated as.
        values : dict of str to Any
            Full property URI to stored value (:func:`record_values`
            shape).  Not mutated.
        recorded_inputs : bool, optional
            ``True`` for a stored record (the save gate): a nested input
            the record keeps its own copy of (the target of a
            ``gui:targetRecordsInput`` rule) is read from that copy, not
            from the catalog, whose value may have moved on since.
            ``False`` (default) for values being entered, which the form
            derives from today's catalog.

        Returns
        -------
        RuleOutcome
            The state the rules leave the record's form in.

        Raises
        ------
        SyntaxError, TypeError
            A programming error in class-membership matching (see
            :func:`condition_evaluator.is_instance_of_class`).

        Notes
        -----
        The order is the form's: every rule in descending
        ``gui:priority`` (then the order the rules files declare them),
        with the cascades the form runs inline — a population re-runs
        the rules of each field it fills, a filter that drops a selected
        value re-runs that field's rules, and a field whose visibility
        changes re-runs the rules it triggers (a hidden trigger reads as
        unset).  The record's key order never matters.

        Calculated fields are settled once the pass is done, as
        ``DependencyManager._settle_calculations`` does after every
        user change and after a record loads.  Per target: a hidden
        target is cleared; otherwise the last rule (in pass order) whose
        condition holds and whose inputs resolve writes it; with none,
        the target is cleared (inputs missing, or no rule applicable).
        So a rule whose inputs are missing never clears a value another
        rule for the same target derived.

        Generated fields are settled the same way
        (``DependencyManager._settle_generations``): the last generation
        rule whose condition holds gives the outcome; with none it is
        ``"not_applicable"``.  The form clears a generated value only on a
        user change (never while a record loads, never on a locked ID),
        so for a stored record only a ``"generated"`` outcome is checked.
        """
        class_uri = self._full_uri(class_uri)
        rules = self.constraints_for_class(class_uri)
        outcome = RuleOutcome(class_uri=class_uri, constraints=rules)
        by_trigger: dict[str, list[Constraint]] = defaultdict(list)
        for rule in rules:
            for trigger in rule.triggers:
                by_trigger[trigger].append(rule)
        state = _PassState(
            outcome=outcome,
            fields=self.form_fields(class_uri) if rules else {},
            values=dict(values),
            by_trigger=by_trigger,
        )
        if recorded_inputs:
            state.recorded = self._recorded_inputs(rules, state)
        for rule in rules:
            self._evaluate_rule(rule, state, depth=0)
        self._settle_calculations(state)
        self._settle_generations(state)
        outcome.form_values = state.values
        return outcome

    def _condition(self, rule: Constraint, trigger_values: dict[str, Any]) -> bool:
        """Decide a rule's condition; raises ``ValueError`` on a count mismatch."""
        return evaluate_condition(
            trigger_values, rule.when_values, rule.trigger_logic,
            self.ontology_manager.graph,
        )

    def _evaluate_rule(self, rule: Constraint, state: _PassState, depth: int) -> None:
        """Evaluate one rule and apply its ops (``DependencyManager._evaluate_constraint``)."""
        trigger_values = state.trigger_values(rule)
        try:
            met = self._condition(rule, trigger_values)
        except ValueError as exc:
            # Mismatched triggers / whenValue counts: a TTL authoring
            # error the form also logs and skips per rule.
            logger.warning("Rule %s not evaluated: %s", rule.uri, exc)
            state.outcome.errors.append((rule.uri, str(exc)))
            return

        if rule.has_population_op():
            self._populate(rule, trigger_values, state, depth)

        outcome = state.outcome
        if met:
            if rule.has_visibility_ops():
                self._set_visibility(rule.show_fields, True, rule, state, depth, inverted=False)
                self._set_visibility(rule.hide_fields, False, rule, state, depth, inverted=False)
            # Calculations and generations are settled after the pass.
            if rule.has_filter_op():
                outcome.filters[rule.uri] = rule
                self._drop_filtered_selections(rule, state, depth)
        elif should_apply_inverse(rule):
            if rule.has_visibility_ops():
                self._set_visibility(rule.show_fields, False, rule, state, depth, inverted=True)
                self._set_visibility(rule.hide_fields, True, rule, state, depth, inverted=True)
            if rule.has_filter_op():
                outcome.filters.pop(rule.uri, None)

    def _on_trigger_changed(self, trigger: str, state: _PassState, depth: int) -> None:
        """Re-run every rule *trigger* feeds (``DependencyManager._on_trigger_changed``)."""
        if depth > MAX_RETRIGGER_DEPTH:
            logger.warning("Re-trigger chain deeper than %d at %s; stopped",
                           MAX_RETRIGGER_DEPTH, trigger)
            return
        for rule in sorted(state.by_trigger.get(trigger, []),
                           key=lambda c: c.priority, reverse=True):
            self._evaluate_rule(rule, state, depth)

    def _set_visibility(
        self, field_uris: list[str] | None, visible: bool, rule: Constraint,
        state: _PassState, depth: int, *, inverted: bool,
    ) -> None:
        """Record a show / hide on the on-form fields; cascade through changed triggers.

        ``DependencyManager._set_field_visibility``: a field whose
        visibility changes re-runs the rules it triggers, since a
        hidden trigger reads as unset.
        """
        for field_uri in field_uris or ():
            if not state.on_form(field_uri):
                continue
            was_visible = state.outcome.visibility.get(field_uri, True)
            state.outcome.visibility[field_uri] = visible
            state.outcome.visibility_source[field_uri] = (rule, inverted)
            if was_visible != visible and field_uri in state.by_trigger:
                self._on_trigger_changed(field_uri, state, depth + 1)

    def _drop_filtered_selections(self, rule: Constraint, state: _PassState, depth: int) -> None:
        """Empty a filtered dropdown whose selection the filter removes.

        ``DependencyManager._repopulate_combo_with_filter``: the combo is
        rebuilt from the filtered list and a selection no longer in it
        falls back to the placeholder, which re-runs that field's rules
        (``gui:specimen_c021`` drops a Monolithic structure for a
        composite, and ``gui:specimen_c022`` then hides the topology).
        """
        graph = self.ontology_manager.graph
        for field_uri in rule.apply_to_fields or ():
            if widget_kind(state.fields.get(field_uri)) != "object_combo":
                continue
            selected = state.widget_value(field_uri)
            if not isinstance(selected, str) or is_placeholder(selected):
                continue
            excluded = any(is_instance_of_class(graph, selected, c)
                           for c in rule.exclude_classes or ())
            included = not rule.filter_by_classes or any(
                is_instance_of_class(graph, selected, c) for c in rule.filter_by_classes
            )
            if excluded or not included:
                state.values.pop(field_uri, None)
                if field_uri in state.by_trigger:
                    self._on_trigger_changed(field_uri, state, depth + 1)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate(
        self, rule: Constraint, trigger_values: dict[str, Any], state: _PassState, depth: int,
    ) -> None:
        """Copy the selected individual's values onto the populated fields.

        ``DependencyManager._action_populate`` for a settled record: an
        empty, placeholder or hidden trigger is a no-op (see module
        Notes) and a ``gui:targetWidget`` rule only fills a display
        panel, never a form field.  A populated field that is itself a
        trigger re-runs its rules, whether it was filled or emptied.
        """
        if not rule.populate_fields or not rule.triggers:
            return
        selected = trigger_values.get(rule.triggers[0])
        if (not selected or isinstance(selected, list)
                or is_placeholder(selected) or rule.target_widget is not None):
            return
        source = str(selected)
        if not self.is_known_individual(source):
            # The form only offers individuals it knows; a dangling
            # reference is sh:class's finding, and copies nothing here.
            return
        properties = [prop for prop, _ in rule.populate_fields]
        source_values = self.query_nested_properties(source, properties)
        retrigger: list[str] = []
        for prop in properties:
            if not state.on_form(prop):
                continue
            value = source_values.get(prop)
            state.outcome.populations[prop] = PopulationOutcome(
                constraint=rule, source=source,
                expected=value if value else None, read_only=rule.make_read_only,
            )
            if value:
                state.values[prop] = value
                if prop in state.by_trigger:
                    retrigger.append(prop)
            elif state.values.pop(prop, None) is not None and prop in state.by_trigger:
                retrigger.append(prop)           # the form resets the widget
        for prop in retrigger:
            self._on_trigger_changed(prop, state, depth + 1)

    def is_known_individual(self, uri: str) -> bool:
        """``True`` when the ontology graph types *uri* (the form could offer it)."""
        return (URIRef(uri), RDF.type, None) in self.ontology_manager.graph

    def query_nested_properties(self, individual_uri: str, property_uris: list[str]) -> dict[str, Any]:
        """
        Read properties off an individual, then off its material for the rest.

        Mirror of ``DependencyManager._query_nested_properties``.

        Parameters
        ----------
        individual_uri : str
            Full URI of the selected individual.
        property_uris : list of str
            Full property URIs wanted.

        Returns
        -------
        dict of str to Any
            :meth:`OntologyManager.get_individual_property_values`
            shape; a property neither the individual nor its
            ``dyn:hasMaterial`` carries is absent.
        """
        om = self.ontology_manager
        values = om.get_individual_property_values(individual_uri, property_uris)
        missing = [p for p in property_uris if p not in values]
        if missing:
            material = om.get_individual_property_values(
                individual_uri, [_HAS_MATERIAL],
            ).get(_HAS_MATERIAL)
            if isinstance(material, str) and material:
                values.update(om.get_individual_property_values(material, missing))
                if _HAS_MATERIAL in property_uris:
                    values[_HAS_MATERIAL] = material
        return values

    # ------------------------------------------------------------------
    # Calculation
    # ------------------------------------------------------------------

    def _recorded_inputs(
        self, rules: list[Constraint], state: _PassState,
    ) -> dict[tuple[str, ...], _RecordedInput]:
        """The record's own copies of nested inputs, by input path (without the param name).

        One per ``gui:targetRecordsInput`` rule whose target holds a
        usable number; without one the catalog value is read, and the
        missing copy is reported as any missing derived value is.
        """
        recorded: dict[tuple[str, ...], _RecordedInput] = {}
        for rule in rules:
            if not rule.target_records_input:
                continue
            target = rule.calculation_target
            if not state.on_form(target):
                continue
            copy = self.resolve_flat_input(target, state.values.get(target), state.fields.get(target))
            if copy is not None:
                recorded[rule.calculation_inputs[0][:-1]] = _RecordedInput(target, *copy[1:])
        return recorded

    def _settle_calculations(self, state: _PassState) -> None:
        """Settle every calculated field after the pass (see :meth:`evaluate` Notes).

        Mirror of ``DependencyManager._settle_calculations``.  Writes the
        winning rule's value into the form values, or removes the
        target, and records the outcome the gate compares against.
        """
        for target, rules in calculation_rules_by_target(state.outcome.constraints).items():
            if not state.on_form(target):
                continue
            if state.is_hidden(target):
                state.values.pop(target, None)   # a hidden derived value is cleared
                continue
            winner: CalculationOutcome | None = None
            missing: CalculationOutcome | None = None
            for rule in rules:
                try:
                    if not self._condition(rule, state.trigger_values(rule)):
                        continue
                except ValueError:
                    continue                     # recorded in outcome.errors by the pass
                calc = self._calculate(rule, state)
                if calc.status == "inputs_missing":
                    missing = calc
                else:
                    winner = calc
            if winner is None:
                state.values.pop(target, None)
                state.outcome.calculations[target] = missing or CalculationOutcome(
                    rules[-1], "not_applicable", unit=self.storage_unit(target),
                )
                continue
            if winner.status == "computed" and not winner.recorded:   # a recorded copy stays
                state.values[target] = (
                    {"pattern": QUANTITY_VALUE_PATTERN, "value": winner.value,
                     "unit": winner.unit, "uncertainty": winner.uncertainty}
                    if winner.unit is not None else winner.value
                )
            state.outcome.calculations[target] = winner

    def _settle_generations(self, state: _PassState) -> None:
        """Settle every generated field after the pass (see :meth:`evaluate` Notes)."""
        for target, rules in generation_rules_by_target(state.outcome.constraints).items():
            if not state.on_form(target):
                continue
            winner: GenerationOutcome | None = None
            for rule in rules:
                trigger_values = state.trigger_values(rule)
                try:
                    if self._condition(rule, trigger_values):
                        winner = self._generation(rule, trigger_values)
                except ValueError:
                    continue                     # recorded in outcome.errors by the pass
            state.outcome.generations[target] = winner or GenerationOutcome(
                constraint=rules[-1], material=None, pattern=None, status="not_applicable",
            )

    def _calculate(self, rule: Constraint, state: _PassState) -> CalculationOutcome:
        """Resolve inputs, run the formula, express the result in storage units.

        Reads the pass state without changing it.  A hidden input field
        does not resolve: a field the rules hid is ignored while hidden.
        """
        resolved: dict[str, float] = {}
        uncertainties: dict[str, float] = {}
        missing: list[str] = []
        is_recorded = False
        for entry in rule.calculation_inputs or []:
            if isinstance(entry, tuple):
                selected = (state.widget_value(entry[0])
                            if state.on_form(entry[0]) and not state.is_hidden(entry[0])
                            else None)
                if (isinstance(selected, str) and NamespaceManager.looks_like_uri(selected)
                        and not self.is_known_individual(selected)):
                    # A dangling reference (sh:class reports it): what the
                    # form would derive through it is unknowable.
                    return CalculationOutcome(rule, "unverifiable",
                                              unit=self.storage_unit(rule.calculation_target))
                result = self.resolve_nested_input(entry, selected)
                label = entry[0]
                copy = state.recorded.get(entry[:-1])
                if result is not None and copy is not None and not state.is_hidden(copy.field_uri):
                    if copy.field_uri == rule.calculation_target:
                        is_recorded = True      # compared with the catalog itself
                    else:
                        result = (result[0], copy.si_value, copy.si_uncertainty)
            else:
                result = (self.resolve_flat_input(entry, state.values.get(entry),
                                                  state.fields.get(entry))
                          if state.on_form(entry) and not state.is_hidden(entry) else None)
                label = entry
            if result is None:
                missing.append(label)
                continue
            name, si_value, si_uncertainty = result
            resolved[name] = si_value
            if si_uncertainty > 0:
                uncertainties[name] = si_uncertainty

        target = rule.calculation_target
        unit = self.storage_unit(target)
        if missing:
            return CalculationOutcome(rule, "inputs_missing", unit=unit,
                                      missing_inputs=tuple(missing))

        si_result, si_uncertainty = self.calculation_engine.calculate_with_uncertainty(
            rule.calculation_function, resolved, uncertainties,
        )
        if si_result is None:
            return CalculationOutcome(rule, "failed", unit=unit)
        # The form holds a calculated value to decimals_for decimals; so does
        # the headless pass (GUI-parity audit D3).
        value = round_calculated(self._from_si(si_result, unit))
        uncertainty = self._from_si(si_uncertainty, unit) if si_uncertainty else 0.0
        return CalculationOutcome(rule, "computed", value=value,
                                  uncertainty=uncertainty, unit=unit, recorded=is_recorded)

    def resolve_flat_input(
        self, property_uri: str, stored: Any, meta: PropertyMetadata | None,
    ) -> tuple[str, float, float] | None:
        """
        Resolve a flat calculation input to ``(param, SI value, SI uncertainty)``.

        Mirror of ``DependencyManager._resolve_flat_input`` plus
        ``_resolve_input_uncertainties``: an empty, zero or non-numeric
        value and a bounds corridor do not resolve; the value converts
        to SI from its own ``qudt:unit`` (the unit the widget shows),
        else from the property's ``dyn:hasUnit``.

        Parameters
        ----------
        property_uri : str
            Full property URI (the param name is its local name).
        stored : Any
            The record's value (:func:`record_values` shape) or ``None``.
        meta : PropertyMetadata or None
            The field's form metadata.

        Returns
        -------
        tuple of (str, float, float) or None
            ``None`` when the input does not resolve.  The uncertainty
            is ``0.0`` when the value carries none.
        """
        raw = as_widget_value(stored, meta)
        if raw is None or raw == "" or raw == 0:
            return None
        if isinstance(raw, dict):
            if "value" not in raw:
                return None                     # a bounds corridor has no scalar
            raw = raw["value"]
        try:
            number = float(raw)
        except (TypeError, ValueError):
            return None
        unit = stored.get("unit") if isinstance(stored, dict) else None
        uncertainty = stored.get("uncertainty") if isinstance(stored, dict) else None
        return (
            NamespaceManager.extract_local_name(property_uri),
            self._to_si(number, unit, property_uri),
            self._to_si(float(uncertainty), unit, property_uri)
            if uncertainty and uncertainty > 0 else 0.0,
        )

    def resolve_nested_input(
        self, path: tuple[str, ...], selected: Any,
    ) -> tuple[str, float, float] | None:
        """
        Resolve a nested calculation input by following object links.

        Mirror of ``DependencyManager._resolve_nested_input``; see the
        module Notes for the unit and uncertainty differences.

        Parameters
        ----------
        path : tuple of str
            ``(form_field, *link_properties, param_name)`` as parsed by
            :class:`ConstraintManager`, e.g. ``(dyn:hasIncidentBar,
            dyn:hasMaterial, dyn:hasWaveSpeed, "bar_wave_speed")``.
        selected : Any
            Widget value of the form field: the selected individual's
            URI (or a placeholder / ``None`` when nothing is selected).

        Returns
        -------
        tuple of (str, float, float) or None
            ``(param_name, SI value, SI uncertainty)``; ``None`` when
            nothing is selected or a link along the path is missing.
        """
        if (len(path) < 3 or not selected or isinstance(selected, (list, dict))
                or is_placeholder(selected)):
            return None
        links, param = list(path[1:-1]), path[-1]
        current = str(selected).strip()
        if not current:
            return None
        om = self.ontology_manager
        for i, prop in enumerate(links):
            value = om.get_individual_property_values(current, [prop]).get(prop)
            if value is None:
                return None
            if i < len(links) - 1:
                if not isinstance(value, str):
                    return None
                current = value
                continue
            unit = uncertainty = None
            if isinstance(value, dict):
                if "value" not in value:
                    return None
                unit, uncertainty = value.get("unit"), value.get("uncertainty")
                value = value["value"]
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return (
                param,
                self._to_si(number, unit, prop),
                self._to_si(float(uncertainty), unit, prop)
                if uncertainty and uncertainty > 0 else 0.0,
            )
        return None

    def _to_si(self, value: float, unit: str | None, property_uri: str) -> float:
        """Convert from *unit*, else from the property's storage unit."""
        dq = self.ontology_manager.domain_queries
        if unit:
            return dq.convert_value_to_si(value, unit)
        return dq.convert_property_to_si(value, property_uri)

    def _from_si(self, si_value: float, unit: str | None) -> float:
        """Convert an SI value to *unit*; a unit-less target keeps SI."""
        if unit is None:
            return si_value
        return self.ontology_manager.domain_queries.convert_si_to_unit(si_value, unit)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _generation(self, rule: Constraint, trigger_values: dict[str, Any]) -> GenerationOutcome:
        """Resolve the template pattern (``DependencyManager._action_generate``)."""
        inputs = {
            prop: trigger_values[prop]
            for prop in rule.generation_inputs or []
            if prop in trigger_values
        }
        material = _extract_kwarg(inputs, "Material")
        # A placeholder names no material: the form's own lookup would fall
        # back to the placeholder text, which no ID is meant to hold.
        material_uri = str(material) if material and not is_placeholder(material) else None
        pattern = self.generation_engine.template_pattern(rule.generation_template, material_uri)
        return GenerationOutcome(
            constraint=rule,
            material=material_uri,
            pattern=pattern,
            status="generated" if pattern is not None else "inputs_missing",
        )

    # ------------------------------------------------------------------
    # URI helpers
    # ------------------------------------------------------------------

    def _full_uri(self, uri: str) -> str:
        """Expand a prefixed URI (``dyn:``, ``unit:``, ``qkdv:``, ...) to full form."""
        uri = NamespaceManager.normalize_qudt_uri(uri)
        if NamespaceManager.looks_like_uri(uri) and "://" in uri:
            return uri
        return str(self.ontology_manager.namespace_manager.resolve_prefixed_uri(uri))
