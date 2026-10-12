"""Unit tests for dynamat.gui.dependencies.condition_evaluator.

The pure-pattern-matching layer that decides whether a constraint's
trigger condition is satisfied. Five functions: ``_apply_logic_gate``,
``is_instance_of_class``, ``value_matches_single``, ``value_matches``,
``evaluate_condition`` — covering ANY/ALL/XOR gates, exact/local-name/
case-insensitive/class-membership match strategies, and the four
documented trigger-pattern shapes.

Validates that:
- ``_apply_logic_gate`` implements ANY / ALL / XOR semantics with
  trigger_logic defaulting to *default_gate* when None.
- ``is_instance_of_class`` follows ``rdf:type/rdfs:subClassOf*`` and
  returns False on graph errors; programming-bug errors (SyntaxError,
  TypeError, ValueError) propagate.
- ``value_matches_single`` tries each strategy in order (exact, local
  name, case-insensitive, class membership).
- ``value_matches`` handles list values (any-item match), the
  ``gui:anyValue`` sentinel, the ``gui:noValue`` sentinel, and empty
  values (return False unless sentinel matches).
- A boolean trigger (checkbox) is a definite value: ``False`` matches
  ``gui:whenValue ("false")`` and ``True`` matches ``"true"``, while
  ``None`` / ``""`` / numeric zero stay unset and the sentinels keep
  their meaning (``False`` is neither ``gui:anyValue`` nor
  ``gui:noValue``; a 0.0 measurement scalar is not ``gui:anyValue``).
- ``evaluate_condition`` selects the right pattern based on counts:
  1 trigger + N values (ANY default), N triggers + 1 value (ALL),
  equal counts (parallel ALL), mismatched counts (ValueError).
- The ``gui:anyValue`` shortcut never fires on the ``"(Select...)"``
  placeholder (``is_placeholder``, the one placeholder predicate) and
  keeps treating 0.0 / ``False`` as unset; a literal
  ``gui:whenValue "(Select...)"`` still matches the placeholder.
- ``masked_trigger_values`` unsets a hidden trigger, except for the
  rule governing that field's own visibility.
"""

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS

from dynamat.gui.dependencies.condition_evaluator import (
    _apply_logic_gate,
    evaluate_condition,
    has_any_value,
    is_instance_of_class,
    is_placeholder,
    masked_trigger_values,
    value_matches,
    value_matches_single,
)
from dynamat.gui.dependencies.constraint_manager import TriggerLogic


# ============================================================================
# _apply_logic_gate
# ============================================================================

class TestApplyLogicGate:

    def test_any_with_some_true(self):
        assert _apply_logic_gate(
            [False, True, False], TriggerLogic.ANY,
            default_gate=TriggerLogic.ALL,
        ) is True

    def test_any_all_false(self):
        assert _apply_logic_gate(
            [False, False], TriggerLogic.ANY,
            default_gate=TriggerLogic.ALL,
        ) is False

    def test_all_requires_every_true(self):
        assert _apply_logic_gate(
            [True, True, True], TriggerLogic.ALL,
            default_gate=TriggerLogic.ANY,
        ) is True

    def test_all_one_false_fails(self):
        assert _apply_logic_gate(
            [True, False, True], TriggerLogic.ALL,
            default_gate=TriggerLogic.ANY,
        ) is False

    def test_xor_exactly_one_true(self):
        assert _apply_logic_gate(
            [False, True, False], TriggerLogic.XOR,
            default_gate=TriggerLogic.ALL,
        ) is True

    def test_xor_two_true_fails(self):
        assert _apply_logic_gate(
            [True, True, False], TriggerLogic.XOR,
            default_gate=TriggerLogic.ALL,
        ) is False

    def test_xor_zero_true_fails(self):
        assert _apply_logic_gate(
            [False, False], TriggerLogic.XOR,
            default_gate=TriggerLogic.ALL,
        ) is False

    def test_none_logic_uses_default_any(self):
        """None gate → falls back to default_gate (here ANY)."""
        assert _apply_logic_gate(
            [False, True], None, default_gate=TriggerLogic.ANY,
        ) is True

    def test_none_logic_uses_default_all(self):
        assert _apply_logic_gate(
            [True, False], None, default_gate=TriggerLogic.ALL,
        ) is False

    def test_empty_matches_any(self):
        """ANY over [] is False (any([]) == False)."""
        assert _apply_logic_gate(
            [], TriggerLogic.ANY, default_gate=TriggerLogic.ALL,
        ) is False

    def test_empty_matches_all(self):
        """ALL over [] is True (vacuous all() == True)."""
        assert _apply_logic_gate(
            [], TriggerLogic.ALL, default_gate=TriggerLogic.ANY,
        ) is True


# ============================================================================
# is_instance_of_class
# ============================================================================

DYN_NS = "https://dynamat.utep.edu/ontology#"


@pytest.fixture
def class_hierarchy_graph() -> Graph:
    """Tiny ontology: Animal -> Cat / Dog; Felix is a Cat."""
    g = Graph()
    animal = URIRef(DYN_NS + "Animal")
    cat = URIRef(DYN_NS + "Cat")
    dog = URIRef(DYN_NS + "Dog")
    felix = URIRef(DYN_NS + "Felix")
    g.add((cat, RDFS.subClassOf, animal))
    g.add((dog, RDFS.subClassOf, animal))
    g.add((felix, RDF.type, cat))
    return g


class TestIsInstanceOfClass:

    def test_direct_membership(self, class_hierarchy_graph):
        assert is_instance_of_class(
            class_hierarchy_graph,
            DYN_NS + "Felix", DYN_NS + "Cat",
        ) is True

    def test_indirect_membership_via_subclass(self, class_hierarchy_graph):
        """Felix is a Cat, Cat subClassOf Animal → Felix is an Animal."""
        assert is_instance_of_class(
            class_hierarchy_graph,
            DYN_NS + "Felix", DYN_NS + "Animal",
        ) is True

    def test_not_a_member(self, class_hierarchy_graph):
        assert is_instance_of_class(
            class_hierarchy_graph,
            DYN_NS + "Felix", DYN_NS + "Dog",
        ) is False

    def test_unknown_instance_returns_false(self, class_hierarchy_graph):
        assert is_instance_of_class(
            class_hierarchy_graph,
            DYN_NS + "Nonexistent", DYN_NS + "Cat",
        ) is False


# ============================================================================
# value_matches_single
# ============================================================================

class TestValueMatchesSingleStrategies:

    def test_empty_value_returns_false(self):
        assert value_matches_single("", "anything") is False
        assert value_matches_single(None, "anything") is False

    def test_exact_string_match(self):
        assert value_matches_single("Foo", "Foo") is True

    def test_exact_string_no_match(self):
        assert value_matches_single("Foo", "Bar") is False

    def test_local_name_match_for_uris(self):
        """Full URI vs prefixed-short URI → local names compare equal."""
        full = DYN_NS + "Specimen"
        prefixed = "dyn:Specimen"
        assert value_matches_single(full, prefixed) is True

    def test_case_insensitive_match(self):
        assert value_matches_single("YES", "yes") is True

    def test_class_membership_match(self, class_hierarchy_graph):
        """Felix vs Animal — via subclass chain in the graph."""
        assert value_matches_single(
            DYN_NS + "Felix", DYN_NS + "Animal",
            ontology_graph=class_hierarchy_graph,
        ) is True

    def test_class_membership_skipped_without_graph(self, class_hierarchy_graph):
        """Without ontology_graph, the class-membership strategy is
        unavailable — Felix vs Animal no longer matches."""
        assert value_matches_single(
            DYN_NS + "Felix", DYN_NS + "Animal",
            ontology_graph=None,
        ) is False

    def test_class_membership_only_when_both_are_uris(self):
        """Plain string vs plain string never reaches class-membership
        (looks_like_uri returns False for both)."""
        assert value_matches_single(
            "Felix", "Animal", ontology_graph=Graph(),
        ) is False


# ============================================================================
# value_matches — special-case sentinel handling
# ============================================================================

class TestValueMatchesSentinels:

    def test_anyvalue_matches_non_empty(self):
        assert value_matches("foo", "gui:anyValue") is True

    def test_anyvalue_no_match_for_empty(self):
        assert value_matches("", "gui:anyValue") is False
        assert value_matches(None, "gui:anyValue") is False

    def test_anyvalue_matches_non_empty_list(self):
        assert value_matches(["x"], "gui:anyValue") is True

    def test_anyvalue_empty_list(self):
        assert value_matches([], "gui:anyValue") is False

    def test_novalue_matches_empty(self):
        assert value_matches("", "gui:noValue") is True
        assert value_matches(None, "gui:noValue") is True

    def test_novalue_no_match_for_non_empty(self):
        assert value_matches("foo", "gui:noValue") is False

    def test_novalue_empty_list(self):
        assert value_matches([], "gui:noValue") is True

    def test_novalue_full_uri_form(self):
        """The sentinel matches both prefixed and full URI shapes
        (local-name normalisation)."""
        full_anyvalue = "https://dynamat.utep.edu/ontology/gui#anyValue"
        assert value_matches("foo", full_anyvalue) is True


class TestBooleanTriggerValues:
    """A checkbox reports ``True`` / ``False``; both are real values.

    ``False`` used to be dropped as falsy before any comparison, so a
    rule with ``gui:whenValue ("false")`` (``gui:calibration_c002``)
    could never fire on its own merit.
    """

    def test_false_matches_false_literal(self):
        assert value_matches_single(False, "false") is True
        assert value_matches(False, "false") is True

    def test_true_matches_true_literal(self):
        assert value_matches(True, "true") is True

    def test_booleans_do_not_cross_match(self):
        assert value_matches(False, "true") is False
        assert value_matches(True, "false") is False

    def test_string_false_matches_false_literal(self):
        assert value_matches("false", "false") is True
        assert value_matches("False", "false") is True

    def test_numeric_zero_stays_unset(self):
        """Only ``bool`` is exempt from the falsy guard; a 0 / 0.0
        measurement scalar still compares as no value."""
        assert value_matches(0, "0") is False
        assert value_matches(0.0, "0.0") is False
        assert value_matches(0.0, "false") is False

    def test_false_is_neither_anyvalue_nor_novalue(self):
        """Sentinel semantics are unchanged by the boolean exemption."""
        assert evaluate_condition({"p": False}, ["gui:anyValue"], None) is False
        assert value_matches(False, "gui:noValue") is False

    def test_zero_scalar_is_not_anyvalue(self):
        assert evaluate_condition({"p": 0.0}, ["gui:anyValue"], None) is False

    def test_condition_fires_on_unchecked_box(self):
        """The shape of ``gui:calibration_c002``: one trigger, ALL, "false"."""
        trigger = {"dyn:hasEnsembleEnabled": False}
        assert evaluate_condition(trigger, ["false"], TriggerLogic.ALL) is True
        assert evaluate_condition(trigger, ["true"], TriggerLogic.ALL) is False


class TestValueMatchesList:

    def test_list_any_item_matches(self):
        """For multi-select widgets: any item matching expected → True."""
        assert value_matches(["dyn:A", "dyn:B", "dyn:C"], "dyn:B") is True

    def test_list_no_item_matches(self):
        assert value_matches(["dyn:A", "dyn:B"], "dyn:Z") is False

    def test_empty_list_no_match(self):
        assert value_matches([], "anything") is False


# ============================================================================
# evaluate_condition — the four trigger patterns
# ============================================================================

class TestEvaluateConditionPatterns:

    def test_empty_trigger_values_returns_false(self):
        assert evaluate_condition({}, ["any"], None) is False

    # Pattern 1: 1 trigger + N values, default ANY
    def test_pattern1_single_trigger_multi_value_any_match(self):
        """1 trigger matches at least one of N values."""
        assert evaluate_condition(
            {"dyn:hasFoo": "B"}, ["A", "B", "C"], None,
        ) is True

    def test_pattern1_single_trigger_multi_value_no_match(self):
        assert evaluate_condition(
            {"dyn:hasFoo": "Z"}, ["A", "B", "C"], None,
        ) is False

    def test_pattern1_with_explicit_xor(self):
        """1 trigger value matches exactly one of multiple values →
        XOR returns True. (Trivially true here since 1 trigger can only
        match 1 value at most via exact match.)"""
        assert evaluate_condition(
            {"dyn:hasFoo": "B"}, ["A", "B"], TriggerLogic.XOR,
        ) is True

    # Pattern 2: N triggers + 1 value, default ALL
    def test_pattern2_multi_trigger_single_value_all_match(self):
        """Every trigger must match the single value (default ALL)."""
        assert evaluate_condition(
            {"dyn:hasA": "X", "dyn:hasB": "X"}, ["X"], None,
        ) is True

    def test_pattern2_multi_trigger_single_value_one_misses(self):
        assert evaluate_condition(
            {"dyn:hasA": "X", "dyn:hasB": "Y"}, ["X"], None,
        ) is False

    def test_pattern2_explicit_any(self):
        """N triggers + 1 value with ANY: at least one trigger matches."""
        assert evaluate_condition(
            {"dyn:hasA": "X", "dyn:hasB": "Y"}, ["X"],
            TriggerLogic.ANY,
        ) is True

    # Pattern 3: equal counts, parallel pair-wise
    def test_pattern3_parallel_all_match(self):
        assert evaluate_condition(
            {"dyn:hasA": "X", "dyn:hasB": "Y"}, ["X", "Y"], None,
        ) is True

    def test_pattern3_parallel_one_fails(self):
        assert evaluate_condition(
            {"dyn:hasA": "X", "dyn:hasB": "Z"}, ["X", "Y"], None,
        ) is False

    # 1 trigger + 1 value is the simplest Pattern 3 instance
    def test_pattern3_single_trigger_single_value_match(self):
        assert evaluate_condition(
            {"dyn:hasFoo": "X"}, ["X"], None,
        ) is True

    # Pattern 4: mismatched counts — raises
    def test_pattern4_mismatched_counts_raises(self):
        """3 triggers + 2 values doesn't fit Patterns 1-3 → raise
        ValueError so the bad TTL surfaces at parse-debug time."""
        with pytest.raises(ValueError):
            evaluate_condition(
                {"a": "1", "b": "2", "c": "3"},
                ["x", "y"],
                None,
            )


class TestEvaluateConditionAnyValueShortCircuit:

    def test_anyvalue_first_in_when_values_short_circuits(self):
        """When ``when_values[0]`` resolves to ``gui:anyValue``, the
        condition fires when ANY trigger has a non-empty value —
        regardless of pattern."""
        assert evaluate_condition(
            {"dyn:hasA": "", "dyn:hasB": "filled"},
            ["gui:anyValue"], None,
        ) is True

    def test_anyvalue_all_empty_no_match(self):
        assert evaluate_condition(
            {"dyn:hasA": "", "dyn:hasB": ""},
            ["gui:anyValue"], None,
        ) is False

    def test_anyvalue_placeholder_is_not_a_value(self):
        """D8: an unselected combo reads its placeholder text, which must
        not fire a gui:anyValue rule (a fresh Specimen form generated
        'DYNML-(Select...)-0001'; the SHPB pulse rules fired on it)."""
        assert evaluate_condition(
            {"dyn:hasMaterial": "(Select...)"}, ["gui:anyValue"], None,
        ) is False
        assert evaluate_condition(
            {"dyn:hasStrikerVelocity": 0.0, "dyn:hasStrikerBar": "(Select...)",
             "dyn:hasIncidentBar": "(Select...)"},
            ["gui:anyValue"], TriggerLogic.ANY,
        ) is False

    def test_anyvalue_shortcut_keeps_zero_and_false_unset(self):
        """Decision 0: the shortcut's 0.0 / False handling is unchanged."""
        assert evaluate_condition({"dyn:hasA": 0.0}, ["gui:anyValue"], None) is False
        assert evaluate_condition({"dyn:hasA": False}, ["gui:anyValue"], None) is False
        assert evaluate_condition({"dyn:hasA": 19.05}, ["gui:anyValue"], None) is True

    def test_masked_hidden_trigger_does_not_fire(self):
        assert evaluate_condition({"dyn:hasA": None}, ["gui:anyValue"], None) is False


class TestPlaceholderPredicate:
    """``is_placeholder`` is the one placeholder test of the rule layer."""

    @pytest.mark.parametrize("value", ["(Select...)", " (none) ", "(no value)"])
    def test_parenthesised_text_is_a_placeholder(self, value):
        assert is_placeholder(value)

    @pytest.mark.parametrize("value", [None, "", "Select...", 0.0, ["(Select...)"],
                                       "https://dynamat.utep.edu/ontology#X"])
    def test_anything_else_is_not(self, value):
        assert not is_placeholder(value)

    def test_has_any_value(self):
        assert not has_any_value("(Select...)")
        assert not has_any_value(0.0) and not has_any_value(False) and not has_any_value([])
        assert has_any_value(["dyn:X"]) and has_any_value("dyn:X") and has_any_value(1)

    def test_literal_placeholder_when_value_still_matches(self):
        """gui:specimen_c011 hides every dimension on whenValue "(Select...)"."""
        assert evaluate_condition({"dyn:hasShape": "(Select...)"}, ["(Select...)"], None)
        assert value_matches("(Select...)", "gui:noValue")
        assert not value_matches("(Select...)", "gui:anyValue")


class TestMaskedTriggerValues:
    """A trigger the rules hid reads as unset, except to its own visibility rule."""

    def test_hidden_trigger_becomes_none(self):
        values = {"dyn:hasBuildOrientation": "dyn:CustomOrientation", "dyn:hasShape": "dyn:X"}
        masked = masked_trigger_values(
            values, is_hidden=lambda uri: uri == "dyn:hasBuildOrientation",
        )
        assert masked == {"dyn:hasBuildOrientation": None, "dyn:hasShape": "dyn:X"}
        assert values["dyn:hasBuildOrientation"] == "dyn:CustomOrientation"  # not mutated

    def test_rule_own_field_is_exempt(self):
        """gui:specimen_batch_c001 shows dyn:hasModel when it holds a value."""
        masked = masked_trigger_values(
            {"dyn:hasModel": ["dyn:M"]}, is_hidden=lambda uri: True,
            own_fields={"dyn:hasModel"},
        )
        assert masked == {"dyn:hasModel": ["dyn:M"]}
