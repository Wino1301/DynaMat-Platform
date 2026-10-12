"""
Match trigger values against constraint ``gui:whenValue`` patterns.

Role
----
Pure-function backend for :meth:`DependencyManager._evaluate_condition`.
Implements the four trigger-pattern shapes a ``gui:Constraint`` can
declare, plus the underlying value-matching primitives (exact /
local-name / case-insensitive / class-membership) and the
``gui:anyValue`` / ``gui:noValue`` special cases.  Lives outside
:class:`DependencyManager` so the matching logic can be unit-tested
in isolation and the orchestrator stays focused on lifecycle (signal
wiring, action dispatch, statistics).

Ontology Terms
--------------
- ``gui:Constraint`` — root class whose ``gui:triggerLogic`` /
  ``gui:whenValue`` shape determines which pattern fires.
- ``gui:triggerLogic`` — gate (ANY / ALL / XOR) consumed by
  :func:`_apply_logic_gate`.
- ``gui:whenValue`` — expected value list compared against current
  trigger widget values.
- ``gui:anyValue`` — special sentinel matching any non-empty trigger
  value (never the ``"(Select...)"`` placeholder).
- ``gui:noValue`` — special sentinel matching empty / cleared trigger
  values, the placeholder included.
- ``gui:showFields`` / ``gui:hideFields`` — a rule's own visibility
  targets, exempt from :func:`masked_trigger_values`.
- ``rdf:type``, ``rdfs:subClassOf`` — walked by
  :func:`is_instance_of_class` for class-membership comparisons.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` — the Qt
  executor; threads its loaded ontology graph into
  :func:`evaluate_condition`.
- :mod:`dynamat.gui.dependencies.rule_evaluator` — the Qt-free
  executor behind the save gate; the same functions, so both paths
  decide every condition, placeholder and hidden trigger identically.
- :mod:`dynamat.gui.dependencies.constraint_manager` — supplies the
  :class:`TriggerLogic` enum.
- :mod:`dynamat.ontology.core` — :class:`NamespaceManager` for
  local-name extraction.

Notes
-----
The four matching patterns supported by :func:`evaluate_condition`
match the original behaviour of
``DependencyManager._evaluate_condition``:

1. **Single trigger, multiple ``when_values``** — match if the
   trigger equals ANY (or ALL / XOR) of the expected values.
2. **Multiple triggers, single ``when_value``** — match if ALL (or
   ANY / XOR) triggers equal the value.
3. **Equal counts (parallel or 1-to-1)** — pair-wise compare with
   the requested gate.  The 1-trigger / 1-value case is the
   simplest instance of this shape.
4. **Mismatched counts** — fall back to "any trigger matches any
   when_value" with the requested gate.

All four route through the shared :func:`_apply_logic_gate` helper,
replacing four copy-pasted gate dispatches in the original.

Two inputs never count as values: the combo placeholder
(:func:`is_placeholder`, the single placeholder predicate of the rule
layer) and a trigger the rules hid (:func:`masked_trigger_values` turns
it into ``None`` before any condition sees it).  A literal
``gui:whenValue "(Select...)"`` still matches the placeholder text,
because explicit values go through :func:`value_matches_single`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection
from typing import Any

from rdflib import Graph, URIRef

from dynamat.ontology import NamespaceManager

from .constraint_manager import TriggerLogic

logger = logging.getLogger(__name__)


# ============================================================================
# Logic-gate dispatch
# ============================================================================

def _apply_logic_gate(
    matches: list[bool],
    trigger_logic: TriggerLogic | None,
    *,
    default_gate: TriggerLogic,
) -> bool:
    """Apply ANY / ALL / XOR gate to a list of per-pattern match results.

    Parameters
    ----------
    matches : list[bool]
        Per-pattern match outcomes assembled by the caller.
    trigger_logic : TriggerLogic or None
        Explicit gate from the constraint; ``None`` defers to
        *default_gate*.
    default_gate : TriggerLogic
        Pattern-specific fallback (single-trigger-multi-value
        defaults to ``ANY``; everything else defaults to ``ALL``).

    Returns
    -------
    bool
        ``True`` when the chosen gate is satisfied by *matches*.
    """
    logic = trigger_logic or default_gate
    if logic == TriggerLogic.ANY:
        return any(matches)
    if logic == TriggerLogic.ALL:
        return all(matches)
    if logic == TriggerLogic.XOR:
        return sum(matches) == 1
    return False


# ============================================================================
# Value matching
# ============================================================================

def is_instance_of_class(graph: Graph, instance_uri: str, class_uri: str) -> bool:
    """Return ``True`` if *instance_uri* is a member of *class_uri*.

    Walks ``rdf:type/rdfs:subClassOf*`` so subclass instances are
    recognised.  Failure handling is split by error category:

    - ``SyntaxError``, ``TypeError``, ``ValueError`` — programming
      bugs (malformed SPARQL, bad URIRef inputs).  Logged and
      re-raised so callers see the problem instead of silently
      receiving ``False``.
    - All other exceptions — operational errors (graph state /
      rdflib internals).  Logged at warning level and ``False``
      returned (fail-closed for class membership).

    Parameters
    ----------
    graph : rdflib.Graph
        Ontology graph holding the type / subclass triples.
    instance_uri : str
        Full URI of the candidate instance.
    class_uri : str
        Full URI of the class to test membership against.

    Returns
    -------
    bool
        ``True`` on positive ASK answer, ``False`` on negative answer
        or operational graph error.

    Raises
    ------
    SyntaxError
        SPARQL query failed to parse (programming bug).
    TypeError, ValueError
        URIRef construction rejected an input (programming bug).
    """
    query = """
    ASK {
        ?instance rdf:type/rdfs:subClassOf* ?class .
    }
    """
    try:
        result = graph.query(
            query,
            initBindings={
                "instance": URIRef(instance_uri),
                "class": URIRef(class_uri),
            },
        )
        # Explicit ASK semantics — `bool(result)` happens to work but
        # depends on rdflib internals; .askAnswer is the documented attr.
        return bool(result.askAnswer)
    except (SyntaxError, TypeError, ValueError) as e:
        logger.error(
            f"Class membership check failed (programming bug): "
            f"instance={instance_uri!r}, class={class_uri!r}, error={e}"
        )
        raise
    except Exception as e:
        logger.warning(
            f"Class membership check failed (operational error, fail-closed): "
            f"instance={instance_uri!r}, class={class_uri!r}, error={e}"
        )
        return False


def is_placeholder(value: Any) -> bool:
    """Return ``True`` for combo placeholder text such as ``"(Select...)"``.

    The one placeholder predicate of the rule layer: both rule
    executors (:class:`DependencyManager` on widgets,
    :class:`RuleEvaluator` on stored records) and the condition
    matchers here use it, so "nothing selected" means the same thing on
    both paths.

    The widget extractor returns the visible text of a ``QComboBox``
    when ``currentData()`` is empty so explicit-literal constraints
    (``gui:whenValue "(Select...)"``, ``gui:specimen_c011``) can match
    against it.  Everything else treats that same text as "nothing
    selected": the ``gui:noValue`` / ``gui:anyValue`` sentinels, a
    population trigger, a nested calculation input and a generation
    input.

    Treats any string starting with ``(`` and ending with ``)`` as a
    placeholder (covers ``"(Select...)"``, ``"(none)"``, ``"(no value)"``,
    etc.) — that's the platform's convention for combo placeholder
    text, with no real value ever wrapped in parens.

    Parameters
    ----------
    value : Any
        A widget value (or a stored value read as one).

    Returns
    -------
    bool
        ``True`` only for a parenthesised string.
    """
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return stripped.startswith("(") and stripped.endswith(")")


def has_any_value(value: Any) -> bool:
    """Return whether *value* fires the ``gui:anyValue`` short-circuit.

    The test :func:`evaluate_condition` applies when a rule's first
    ``gui:whenValue`` is ``gui:anyValue``: a falsy value (``None``,
    ``""``, ``[]``, numeric zero, ``False``) and a combo placeholder
    are not values; anything else is.  The 0.0 / ``False`` handling is
    the shortcut's long-standing truthiness and differs on purpose from
    :func:`value_matches`, where ``0.0`` does match ``gui:anyValue``
    (decided 2026-10-09: the condition semantics stay as they are; only
    the placeholder changed, so a fresh form no longer fires
    ``gui:anyValue`` rules on ``"(Select...)"``).

    Parameters
    ----------
    value : Any
        A trigger value.

    Returns
    -------
    bool
        ``True`` when the value counts as filled.
    """
    return bool(value) and bool(str(value).strip()) and not is_placeholder(value)


def masked_trigger_values(
    trigger_values: dict[str, Any],
    is_hidden: Callable[[str], bool],
    own_fields: Collection[str] = (),
) -> dict[str, Any]:
    """Replace the value of every hidden trigger with ``None`` (unset).

    A field the rules hid is ignored while hidden: its widget keeps
    what the user typed (so it reappears if the field is shown again),
    but its value must not drive other rules.  Both executors pass
    their trigger values through here before evaluating a condition, a
    population, a generation or a calculation.

    A rule's own visibility targets are exempt (*own_fields*): a
    self-triggered show rule (``gui:specimen_batch_c001`` shows
    ``dyn:hasModel`` when it holds a value) must still see the value of
    the field it governs, or a hidden field could never be revealed.

    Parameters
    ----------
    trigger_values : dict of str to Any
        Trigger property URI to its current value.
    is_hidden : callable
        ``is_hidden(property_uri)`` -> whether the rules hid that field.
    own_fields : collection of str, optional
        The rule's ``gui:showFields`` and ``gui:hideFields``.

    Returns
    -------
    dict of str to Any
        A new dict; hidden triggers map to ``None``.
    """
    return {
        uri: None if uri not in own_fields and is_hidden(uri) else value
        for uri, value in trigger_values.items()
    }


def _is_unset(value: Any) -> bool:
    """Return True when *value* carries nothing to compare.

    ``None``, ``""``, ``[]`` and numeric zero are unset, as they always
    were.  A boolean is never unset: a checkbox at ``False`` is a
    definite state, and ``gui:whenValue ("false")`` has to be able to
    match it (it never could while ``False`` was dropped as falsy, so a
    "false" rule only ever worked through another rule's inverse).
    """
    return not value and not isinstance(value, bool)


def value_matches_single(
    value: Any,
    expected_str: str,
    ontology_graph: Graph | None = None,
) -> bool:
    """Match a single (non-list) *value* against *expected_str*.

    Strategies tried in order: exact string match, local-name
    equality (URIs only), case-insensitive string match, then
    class-membership check (only when both look like URIs and
    *ontology_graph* is provided).  An unset *value* (``None``, ``""``,
    numeric zero) never matches; a boolean compares as its string, so
    ``True`` / ``False`` match ``"true"`` / ``"false"`` case-insensitively.

    A single debug log per call records the outcome — either the
    successful strategy or "no match" — instead of one log per
    strategy attempt.

    Parameters
    ----------
    value : Any
        Current widget value (typically str, may be other primitive).
    expected_str : str
        Expected value from ``gui:whenValue`` (URI or literal).
    ontology_graph : rdflib.Graph or None, optional
        Graph used for the class-membership fallback.  When ``None``,
        that strategy is skipped.

    Returns
    -------
    bool
        ``True`` when any strategy matches, ``False`` otherwise.
    """
    if _is_unset(value):
        return False
    value_str = str(value).strip()

    matched_via: str | None = None

    if value_str == expected_str:
        matched_via = "exact"
    else:
        value_local = NamespaceManager.extract_local_name(value_str)
        expected_local = NamespaceManager.extract_local_name(expected_str)
        if value_local and value_local == expected_local:
            matched_via = "local"
        elif value_str.lower() == expected_str.lower():
            matched_via = "case-insensitive"
        elif (
            ontology_graph is not None
            and NamespaceManager.looks_like_uri(expected_str)
            and NamespaceManager.looks_like_uri(value_str)
        ):
            # No try/except here: is_instance_of_class handles
            # operational graph errors internally (logs warning,
            # returns False) and deliberately re-raises programming
            # bugs (SyntaxError / TypeError / ValueError) so they
            # surface in _evaluate_constraint's outer handler with
            # full traceback.  Catching them here would silently
            # demote those bugs to "no class match" — the
            # anti-pattern Commit P fixed at the source.
            if is_instance_of_class(ontology_graph, value_str, expected_str):
                matched_via = "class membership"

    if matched_via is not None:
        logger.debug(f"    Match ({matched_via}): '{value_str}' == '{expected_str}'")
        return True

    logger.debug(f"    No match: '{value_str}' != '{expected_str}'")
    return False


def value_matches(
    value: Any,
    expected: str,
    ontology_graph: Graph | None = None,
) -> bool:
    """Match *value* against *expected*, handling list values and special cases.

    Special cases handled before strategy dispatch:

    - List values (multi-select widgets) — matches if ANY item
      matches.
    - ``gui:anyValue`` — matches any non-None / non-empty value.
    - ``gui:noValue`` — matches when value is ``None`` / empty / ``[]``.

    All other comparisons delegate to :func:`value_matches_single`.
    There an unset value (``None``, ``""``, numeric zero) never matches
    and a boolean (checkbox) compares as ``"true"`` / ``"false"``.

    Parameters
    ----------
    value : Any
        Current widget value (str, list, or other primitive).
    expected : str
        Expected value or sentinel from ``gui:whenValue``.
    ontology_graph : rdflib.Graph or None, optional
        Graph used for the class-membership fallback inside
        :func:`value_matches_single`.

    Returns
    -------
    bool
        ``True`` on match, ``False`` otherwise.
    """
    expected_str = str(expected).strip() if expected else ""
    # Normalise to local name so the sentinel check matches both
    # full URI (`https://…#anyValue`) and prefixed short (`gui:anyValue`)
    # without false-positive substring matches in unrelated literals.
    expected_local = NamespaceManager.extract_local_name(expected_str) if expected_str else ""

    # gui:anyValue — matches any non-None / non-empty value
    if expected_local == "anyValue":
        if isinstance(value, list):
            has_value = len(value) > 0
        else:
            has_value = (
                value is not None
                and str(value).strip() != ""
                and not is_placeholder(value)
            )
        logger.debug(f"    Match (anyValue): value={'present' if has_value else 'absent'}")
        return has_value

    # gui:noValue — matches when value is None / empty / a combo
    # placeholder string. The widget extractor returns the placeholder
    # text (``"(Select...)"``) when ``currentData()`` is empty so
    # explicit-literal constraints can match against it; for the
    # ``gui:noValue`` sentinel we treat that same placeholder as
    # equivalent to "nothing selected" by stripping the surrounding
    # parens and checking emptiness.
    if expected_local == "noValue":
        if isinstance(value, list):
            is_empty = len(value) == 0
        else:
            is_empty = (
                value is None
                or str(value).strip() == ""
                or is_placeholder(value)
            )
        logger.debug(f"    Match (noValue): value={'absent' if is_empty else 'present'}")
        return is_empty

    if isinstance(value, list):
        if not value:
            return False
        for item in value:
            if value_matches_single(item, expected_str, ontology_graph):
                logger.debug(f"    Match (list item): {item} matches {expected_str}")
                return True
        return False

    if _is_unset(value) or not expected:
        return False

    return value_matches_single(value, expected_str, ontology_graph)


# ============================================================================
# Top-level: evaluate_condition
# ============================================================================

def evaluate_condition(
    trigger_values: dict[str, Any],
    when_values: list[str],
    trigger_logic: TriggerLogic | None,
    ontology_graph: Graph | None = None,
) -> bool:
    """Evaluate whether a constraint's trigger condition is met.

    Handles four trigger-pattern shapes — see module ``Notes``.

    Parameters
    ----------
    trigger_values : dict[str, Any]
        Mapping of trigger property URI to current widget value.
    when_values : list[str]
        Expected values declared on the constraint (URIs or literals).
    trigger_logic : TriggerLogic or None
        Logic gate (ANY / ALL / XOR); ``None`` defers to each
        pattern's sensible default.
    ontology_graph : rdflib.Graph or None, optional
        Used for class-membership comparisons inside
        :func:`value_matches_single`; pass ``None`` to skip.

    Returns
    -------
    bool
        ``True`` when the constraint's trigger condition is met.

    Raises
    ------
    ValueError
        Pattern 4 (mismatched ``gui:triggers`` / ``gui:whenValue``
        counts that don't fit Patterns 1-3) is treated as a constraint
        TTL authoring error and surfaced loudly so the constraint can
        be fixed at source.
    """
    if not trigger_values:
        return False

    # gui:anyValue special case — fires when any trigger has a value
    # (has_any_value: falsy values and the combo placeholder do not count).
    # Local-name comparison so both `gui:anyValue` and the full URI match.
    if when_values:
        first_local = NamespaceManager.extract_local_name(str(when_values[0]))
        if first_local == "anyValue":
            return any(has_any_value(v) for v in trigger_values.values())

    num_triggers = len(trigger_values)
    num_when_values = len(when_values)

    # Pattern 1: Single trigger with multiple when_values
    if num_triggers == 1 and num_when_values > 1:
        trigger_value = next(iter(trigger_values.values()))
        matches = [value_matches(trigger_value, wv, ontology_graph) for wv in when_values]
        return _apply_logic_gate(matches, trigger_logic, default_gate=TriggerLogic.ANY)

    # Pattern 2: Multiple triggers with single when_value
    if num_triggers > 1 and num_when_values == 1:
        when_value = when_values[0]
        matches = [value_matches(v, when_value, ontology_graph) for v in trigger_values.values()]
        return _apply_logic_gate(matches, trigger_logic, default_gate=TriggerLogic.ALL)

    # Pattern 3: Equal counts — parallel pair-wise matching.
    # The 1-trigger / 1-value case is the simplest instance of this shape
    # (Patterns 1 and 2 require strict inequality on the other side).
    if num_triggers == num_when_values:
        matches = [
            value_matches(v, when_values[i], ontology_graph)
            for i, v in enumerate(trigger_values.values())
        ]
        return _apply_logic_gate(matches, trigger_logic, default_gate=TriggerLogic.ALL)

    # Pattern 4: Mismatched counts — bad TTL authoring.  Surface as a hard
    # error rather than silently best-effort matching; the upstream
    # _evaluate_constraint try/except will catch and log it per constraint
    # without crashing the form.  Forces TTL authors to declare matching
    # counts (Patterns 1-3) — single trigger with N when_values, N
    # triggers with single when_value, or equal counts.
    raise ValueError(
        f"Mismatched gui:triggers / gui:whenValue counts: "
        f"{num_triggers} triggers, {num_when_values} when_values. "
        f"Use one of the supported patterns: 1 trigger with N when_values, "
        f"N triggers with 1 when_value, or equal counts (parallel)."
    )
