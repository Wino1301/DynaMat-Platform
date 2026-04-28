"""
DynaMat Platform - Condition Evaluator

Pure functions for matching trigger values against constraint
``when_values`` patterns.  Extracted from :mod:`dependency_manager`
so the matching logic can be tested in isolation and the orchestrator
itself stays focused on lifecycle (signal wiring, action dispatch,
statistics).

The four matching patterns supported by :func:`evaluate_condition`
match the original behaviour of
``DependencyManager._evaluate_condition``:

1. **Single trigger, multiple ``when_values``** — match if the trigger
   equals ANY (or ALL / XOR) of the expected values.
2. **Multiple triggers, single ``when_value``** — match if ALL (or
   ANY / XOR) triggers equal the value.
3. **Parallel matching** — equal counts of triggers and ``when_values``;
   pair-wise compare with the requested gate.
4. **Mismatched counts** — fall back to "any trigger matches any
   when_value" with the requested gate.

All four patterns route through the shared :func:`_apply_logic_gate`
helper, replacing four copy-pasted gate dispatches in the original.
"""

import logging
from typing import Any, Dict, List, Optional

from rdflib import Graph, URIRef

from dynamat.ontology import NamespaceManager

from .constraint_manager import TriggerLogic

logger = logging.getLogger(__name__)


# ============================================================================
# Logic-gate dispatch
# ============================================================================

def _apply_logic_gate(
    matches: List[bool],
    trigger_logic: Optional[TriggerLogic],
    *,
    default_gate: TriggerLogic,
) -> bool:
    """Apply ANY / ALL / XOR gate to a list of per-pattern match results.

    *default_gate* is used when ``trigger_logic`` is None.  Each pattern
    in :func:`evaluate_condition` carries its own sensible default
    (single-trigger-multi-value defaults to ANY; everything else
    defaults to ALL).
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
    """Return True if *instance_uri* is a member of *class_uri* in *graph*.

    Walks ``rdf:type/rdfs:subClassOf*`` so subclass instances are
    recognised.  Returns False on any query exception (logged).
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
        return bool(result)
    except Exception as e:
        logger.error(f"Class membership check failed: {e}")
        return False


def value_matches_single(
    value: Any,
    expected_str: str,
    ontology_graph: Optional[Graph] = None,
) -> bool:
    """Match a single (non-list) *value* against *expected_str*.

    Compared in this order: exact string match, local-name equality
    (URIs only), case-insensitive string match, then class-membership
    check (only when both look like URIs and *ontology_graph* is
    provided).
    """
    if not value:
        return False
    value_str = str(value).strip()

    if value_str == expected_str:
        logger.debug(f"    Match (exact): '{value_str}' == '{expected_str}'")
        return True

    value_local = NamespaceManager.extract_local_name(value_str)
    expected_local = NamespaceManager.extract_local_name(expected_str)
    if value_local and value_local == expected_local:
        logger.debug(f"    Match (local): '{value_local}' == '{expected_local}'")
        return True

    if value_str.lower() == expected_str.lower():
        logger.debug(f"    Match (case-insensitive): '{value_str}' == '{expected_str}'")
        return True

    # Class membership check — only when both look like URIs and we have a graph
    if (
        ontology_graph is not None
        and ('#' in expected_str or '/' in expected_str)
        and ('#' in value_str or '/' in value_str)
    ):
        try:
            if is_instance_of_class(ontology_graph, value_str, expected_str):
                logger.debug(
                    f"    Match (class membership): '{value_str}' is instance of '{expected_str}'"
                )
                return True
        except Exception as e:
            logger.debug(f"    Class membership check skipped: {e}")

    logger.debug(
        f"    No match: '{value_str}' != '{expected_str}' "
        f"(locals: '{value_local}' vs '{expected_local}')"
    )
    return False


def value_matches(
    value: Any,
    expected: str,
    ontology_graph: Optional[Graph] = None,
) -> bool:
    """Match *value* against *expected*, handling list values and special cases.

    Supports:
      - List values (multi-select widgets) — matches if ANY item matches.
      - ``gui:anyValue`` — matches any non-None / non-empty value.
      - ``gui:noValue`` — matches when value is None / empty / [].
      - All comparisons documented on :func:`value_matches_single` for
        non-list inputs.
    """
    expected_str = str(expected).strip() if expected else ""

    # gui:anyValue — matches any non-None / non-empty value
    if "anyValue" in expected_str:
        if isinstance(value, list):
            has_value = len(value) > 0
        else:
            has_value = value is not None and str(value).strip() != ""
        logger.debug(f"    Match (anyValue): value={'present' if has_value else 'absent'}")
        return has_value

    # gui:noValue — matches when value is None or empty
    if "noValue" in expected_str:
        if isinstance(value, list):
            is_empty = len(value) == 0
        else:
            is_empty = value is None or str(value).strip() == ""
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

    if not value or not expected:
        return False

    return value_matches_single(value, expected_str, ontology_graph)


# ============================================================================
# Top-level: evaluate_condition
# ============================================================================

def evaluate_condition(
    trigger_values: Dict[str, Any],
    when_values: List[str],
    trigger_logic: Optional[TriggerLogic],
    ontology_graph: Optional[Graph] = None,
) -> bool:
    """Evaluate whether a constraint's trigger condition is met.

    Handles four trigger-pattern shapes — see module docstring.

    Parameters
    ----------
    trigger_values : dict
        Mapping of trigger property URI to current widget value.
    when_values : list of str
        Expected values declared on the constraint (URIs or literals).
    trigger_logic : TriggerLogic or None
        Logic gate (ANY / ALL / XOR); None defers to each pattern's
        sensible default.
    ontology_graph : rdflib.Graph or None
        Used for class-membership comparisons; pass None to skip.
    """
    if not trigger_values:
        return False

    # gui:anyValue special case — fires when any trigger has a non-empty value
    if when_values and "anyValue" in str(when_values[0]):
        return any(v and str(v).strip() for v in trigger_values.values())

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

    # Pattern 3: Parallel matching
    if num_triggers == num_when_values:
        matches = [
            value_matches(v, when_values[i], ontology_graph)
            for i, v in enumerate(trigger_values.values())
        ]
        return _apply_logic_gate(matches, trigger_logic, default_gate=TriggerLogic.ALL)

    # Pattern 4: Mismatched counts — best-effort fallback
    logger.warning(
        f"Mismatched trigger/when_value counts: {num_triggers} triggers, "
        f"{num_when_values} when_values. Using fallback matching."
    )
    matches = [
        any(value_matches(v, wv, ontology_graph) for wv in when_values)
        for v in trigger_values.values()
    ]
    return _apply_logic_gate(matches, trigger_logic, default_gate=TriggerLogic.ALL)
