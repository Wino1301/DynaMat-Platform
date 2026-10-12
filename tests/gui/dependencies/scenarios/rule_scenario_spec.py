"""
Driver-agnostic contract for the form-rule scenario baseline.

Role
----
Defines the data shapes shared by every form-rule driver: the user
:class:`Action` a scenario replays, the :class:`Expected` outcome it
pins, the :class:`Outcome` a driver reports after the form settles, and
the :class:`RuleDriver` protocol (``apply(form_class, actions) ->
Outcome``).  The Qt driver (``rule_scenario_qt_driver.py``) implements
the protocol against the real ``OntologyFormBuilder`` +
``DependencyManager``; the headless driver
(``rule_scenario_headless_driver.py``) implements it against the
Qt-free ``RuleEvaluator`` behind the save gate, and must reproduce every
pinned outcome.

Nothing here imports Qt, so a headless driver can depend on this module
alone.

Ontology Terms
--------------
- ``gui:Constraint`` -- every rule a scenario ``covers``.
- ``gui:showFields`` / ``gui:hideFields`` -- the fields reported in
  ``Outcome['visible']`` / ``['hidden']`` / ``['absent']``.
- ``gui:calculationTarget`` / ``gui:generationTarget`` /
  ``gui:populateFields`` / ``gui:applyToFields`` -- the fields whose
  value / read-only state / dropdown options an outcome reports.
- ``qudt:QuantityValue`` -- measurement values are reported as
  ``{'value', 'unit', 'uncertainty', 'source'}`` dicts.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.constraint_manager` -- produces the
  ``Constraint`` objects :func:`governed_fields` walks.
- ``rule_scenario_qt_driver`` / ``rule_scenario_headless_driver`` --
  the two implementations of :class:`RuleDriver`.
- ``rule_scenarios`` -- the scenario data checked against this contract.

Notes
-----
Scenario format.  A scenario is a :class:`Scenario` dict::

    {
        "id": "specimen_cylinder_area",
        "form": "dyn:Specimen",
        "covers": ["gui:specimen_c005"],
        "actions": [set_("dyn:hasShape", "dyn:CylindricalShape"),
                    set_("dyn:hasOriginalDiameter", 10.0)],
        "expected": {"visible": ["dyn:hasOriginalDiameter"],
                     "values": {"dyn:hasOriginalCrossSection":
                                {"value": 78.5398, "unit": "unit:MilliM2"}}},
    }

Field and individual URIs are written prefixed (``dyn:``, ``gui:``,
``unit:``); :func:`expand` resolves them.  ``expected`` is partial: only
the listed keys and fields are checked, except ``visible_only``, which
pins the exact set of visible rule-governed fields.  A value of ``None``
means "empty" (combo on its placeholder, no uncertainty), ``[]`` an
empty multi-select, and :data:`TODAY` a date widget still on its
construction default.  A bare number checks a quantity's ``value``; a
quantity dict checks only the keys it lists (``'uncertainty': None``
pins "no uncertainty").

Driver protocol.  ``apply`` builds a fresh form for ``form_class``,
replays ``actions`` in order the way a user would (a ``set`` on a
disabled field is an error -- a user cannot edit it), lets every cascade
settle, and returns an :class:`Outcome` covering every field governed
by the class's rules (:func:`governed_fields`).  ``load`` replays the
persisted-record path (``OntologyFormBuilder.set_form_data``, loading
mode on, generation suppressed, one full rule pass at the end).

A driver may declare, as attributes, what it does not model:
``unsupported`` (expected keys it cannot produce, left out of the
comparison), ``skips`` (scenario id -> reason, skipped on that driver
only) and ``express(quantity, unit)`` (when present, a quantity
expectation is compared against the reported quantity as the form would
display it in the expectation's unit: converted, uncertainty rounded as
the widget rounds it).  The Qt driver declares none,
so every expectation is checked in full against the form.

Adding a scenario for a new rule: append a dict to ``SCENARIOS`` in
``rule_scenarios.py`` whose ``covers`` lists the new rule URI, with one
scenario for the condition met and one for not met (or the inverse).
The coverage guard in ``test_form_rule_scenarios.py`` fails until every
loaded ``gui:Constraint`` is covered or allow-listed in
``UNREACHABLE_RULES`` with a reason.
"""

from __future__ import annotations

import math
from datetime import date
from collections.abc import Callable
from typing import Any, Literal, NotRequired, Protocol, TypedDict

# Prefixes a scenario may use; everything else is taken verbatim.
_PREFIXES: dict[str, str] = {
    "dyn:": "https://dynamat.utep.edu/ontology#",
    "gui:": "https://dynamat.utep.edu/ontology/gui#",
    "unit:": "http://qudt.org/vocab/unit/",
}

# Relative / absolute tolerance for numeric comparisons (calculated
# values travel through SI conversion and QDoubleSpinBox rounding).
_REL_TOL = 1e-5
_ABS_TOL = 1e-9

# Expected-value sentinel for a date widget left on its construction
# default (today), e.g. a population target the populate path cannot set.
TODAY = "<today>"

#: ``express(quantity, unit)`` -> the quantity as the form displays it in *unit*.
Express = Callable[[dict[str, Any], "str | None"], dict[str, Any]]


# ============================================================================
# Data shapes
# ============================================================================

class Action(TypedDict):
    """One user action replayed against a form."""

    op: Literal["set", "clear", "load"]
    field: str | None
    value: Any


class Expected(TypedDict, total=False):
    """Partial expected outcome; only the listed keys are checked."""

    visible: list[str]
    # Exact set of visible rule-governed fields (everything else hidden).
    visible_only: list[str]
    hidden: list[str]
    absent: list[str]
    values: dict[str, Any]
    read_only: list[str]
    editable: list[str]
    options: dict[str, list[str | None]]
    display: dict[str, dict[str, str]]


class Scenario(TypedDict):
    """One pinned rule outcome: form class, user actions, expected state."""

    id: str
    form: str
    covers: list[str]
    actions: list[Action]
    expected: Expected
    # Alternative action orders (index permutations of ``actions``) that
    # the GUI claims reach the same expected outcome.
    reorderings: NotRequired[list[list[int]]]
    # Strict-xfail reason when the scenario pins intended behaviour the
    # tree does not show yet (names the pending change).
    xfail: NotRequired[str]
    note: NotRequired[str]


class QuantityOutcome(TypedDict):
    """Normalised ``qudt:QuantityValue`` widget state."""

    value: float
    unit: str | None
    uncertainty: float | None
    source: str | None


class Outcome(TypedDict):
    """Settled form state over every field the class's rules govern."""

    visible: frozenset[str]
    hidden: frozenset[str]
    absent: frozenset[str]
    values: dict[str, Any]
    disabled: frozenset[str]
    # Filtered dropdown -> option URIs (``None`` = the placeholder entry).
    options: dict[str, frozenset[str | None]]
    # ``gui:targetWidget`` constraint URI -> property URI -> shown text.
    display: dict[str, dict[str, str]]
    errors: list[tuple[str, str]]


class RuleDriver(Protocol):
    """Anything that can replay scenario actions against a form class.

    Optional attributes (see the module Notes): ``unsupported``,
    ``skips``, ``express``.
    """

    name: str

    def apply(self, form_class: str, actions: list[Action]) -> Outcome:
        """Build *form_class*, replay *actions*, return the settled outcome."""
        ...


# ============================================================================
# Action constructors
# ============================================================================

def set_(field: str, value: Any) -> Action:
    """Return an action that sets *field* to *value* as a user would."""
    return {"op": "set", "field": field, "value": value}


def clear(field: str) -> Action:
    """Return an action that empties *field* (placeholder / zero / unchecked)."""
    return {"op": "clear", "field": field, "value": None}


def load(data: dict[str, Any]) -> Action:
    """Return an action that loads *data* through the persisted-record path."""
    return {"op": "load", "field": None, "value": data}


# ============================================================================
# Helpers shared by drivers and assertions
# ============================================================================

def expand(term: Any) -> Any:
    """Expand a prefixed URI string; return any other value unchanged.

    Parameters
    ----------
    term : Any
        ``"dyn:hasShape"``-style string, full URI, or non-string value.

    Returns
    -------
    Any
        The full URI for a known prefix, otherwise *term* itself.
    """
    if isinstance(term, str):
        for prefix, namespace in _PREFIXES.items():
            if term.startswith(prefix):
                return namespace + term[len(prefix):]
    return term


def governed_fields(constraints: list[Any]) -> dict[str, set[str]]:
    """Group the fields a set of constraints governs by the aspect governed.

    Parameters
    ----------
    constraints : list of Constraint
        Constraints active on one form (``ConstraintManager`` objects or
        anything with the same attributes).

    Returns
    -------
    dict[str, set[str]]
        ``'visibility'`` (show / hide targets), ``'value'`` (triggers,
        calculation / generation / population targets, filter targets),
        ``'options'`` (filter targets).
    """
    groups: dict[str, set[str]] = {"visibility": set(), "value": set(), "options": set()}
    for c in constraints:
        groups["visibility"].update(c.show_fields or [])
        groups["visibility"].update(c.hide_fields or [])
        groups["value"].update(c.triggers or [])
        if c.target_widget is None:
            groups["value"].update(p for p, _ in (c.populate_fields or []))
        if c.calculation_target:
            groups["value"].add(c.calculation_target)
        if c.generation_target:
            groups["value"].add(c.generation_target)
        groups["value"].update(c.apply_to_fields or [])
        groups["options"].update(c.apply_to_fields or [])
    return groups


def _numbers_match(expected: float, actual: Any) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    return math.isclose(float(expected), float(actual), rel_tol=_REL_TOL, abs_tol=_ABS_TOL)


def value_matches(
    expected: Any, actual: Any, express: Express | None = None,
) -> bool:
    """Return whether an outcome value satisfies a scenario expectation.

    Parameters
    ----------
    expected : Any
        Scenario value: ``None``, bool, number, (prefixed) string, list
        of (prefixed) strings, or a partial quantity dict.
    actual : Any
        Normalised outcome value.
    express : callable or None, optional
        ``express(quantity, unit)``; when given, a reported quantity is
        first re-expressed in the expectation's ``unit`` (``None``: its
        own) the way the form would display it.

    Returns
    -------
    bool
        ``True`` on match.  A bare number checks a quantity's ``value``;
        a quantity dict checks only the keys it lists; lists compare as
        sets.
    """
    if expected is None:
        return actual is None
    if expected == TODAY:
        return actual == date.today().isoformat()
    if isinstance(expected, bool):
        return actual is expected
    if isinstance(expected, (int, float)):
        if isinstance(actual, dict):
            actual = actual.get("value")
        return _numbers_match(expected, actual)
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        if express is not None:
            actual = express(actual, expand(expected.get("unit")))
        for key, want in expected.items():
            got = actual.get(key)
            if isinstance(want, (int, float)) and not isinstance(want, bool):
                if not _numbers_match(want, got):
                    return False
            elif expand(want) != got:
                return False
        return True
    if isinstance(expected, list):
        return actual is not None and sorted(expand(e) for e in expected) == sorted(actual)
    return expand(expected) == actual


def mismatches(
    expected: Expected, outcome: Outcome,
    express: Express | None = None,
) -> list[str]:
    """List every way *outcome* departs from *expected* (empty = pass).

    Parameters
    ----------
    expected : Expected
        Partial expectation from a scenario.
    outcome : Outcome
        Settled state reported by a driver.
    express : callable or None, optional
        Display re-expression of quantities (see :func:`value_matches`).

    Returns
    -------
    list of str
        Human-readable mismatch lines.
    """
    problems: list[str] = []
    if "visible_only" in expected:
        want = frozenset(expand(f) for f in expected["visible_only"])
        for field in sorted(want - outcome["visible"]):
            problems.append(f"{field}: expected visible, is not")
        for field in sorted(outcome["visible"] - want):
            problems.append(f"{field}: expected hidden, is visible")
    for key, bucket in (("visible", "visible"), ("hidden", "hidden"), ("absent", "absent")):
        for field in expected.get(key, []):
            if expand(field) not in outcome[bucket]:
                where = next(
                    (b for b in ("visible", "hidden", "absent") if expand(field) in outcome[b]),
                    "not governed",
                )
                problems.append(f"{field}: expected {key}, is {where}")
    for field, want in expected.get("values", {}).items():
        got = outcome["values"].get(expand(field), "<not reported>")
        if not value_matches(want, got, express):
            problems.append(f"{field}: expected value {want!r}, got {got!r}")
    for field in expected.get("read_only", []):
        if expand(field) not in outcome["disabled"]:
            problems.append(f"{field}: expected read-only, is editable")
    for field in expected.get("editable", []):
        if expand(field) in outcome["disabled"]:
            problems.append(f"{field}: expected editable, is read-only")
    for field, want in expected.get("options", {}).items():
        got = outcome["options"].get(expand(field))
        if got != frozenset(expand(o) for o in want):
            problems.append(f"{field}: expected options {sorted(map(str, want))}, got {got}")
    for rule, want in expected.get("display", {}).items():
        got = outcome["display"].get(expand(rule), {})
        for prop, text in want.items():
            if got.get(expand(prop)) != text:
                problems.append(f"{rule} display {prop}: expected {text!r}, got {got.get(expand(prop))!r}")
    return problems
