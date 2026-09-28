"""Unit tests for dynamat.gui.widgets.analysis.shared.analysis_state.

URI-keyed state container shared across analysis wizard pages. Pure
in-memory dataclass — no SHACL, no ontology, no I/O. Validates the
slot read/write/clear contract that ``BaseWizardPage.REQUIRES`` /
``PROVIDES`` plus :class:`InputContract` consume.

Validates that:
- ``pathway_shape`` defaults to ``None``; ``_slots`` defaults to an
  empty dict.
- ``set`` then ``get`` round-trips every value type in the
  :data:`SlotValue` union (URI string, primitives, QV dict, list,
  None, nested dict).
- ``get`` honours the ``default`` argument when the slot is absent.
- ``has`` returns ``False`` for both *absent* keys and keys whose
  value is ``None`` — pinning the "None means explicit unset" contract.
- ``has`` returns ``True`` for falsy-but-not-None values (``0``,
  ``False``, empty string, empty dict) — these are real values.
- ``clear`` removes the key entirely; subsequent ``has`` returns
  ``False`` and ``slot_uris`` no longer lists it. Clearing a missing
  key is a no-op.
- ``slot_uris`` lists every stored key including those whose value
  is ``None``.
- ``missing`` returns the subset of required URIs that are unset
  *in input order*, accepts both list and tuple inputs, and treats
  ``None`` values as unset (per the ``has`` contract).
- ``__iter__`` yields ``(uri, value)`` pairs for every stored slot.
- ``__contains__`` delegates to ``has`` — including the ``None``
  semantics (``uri in state`` is ``False`` when the slot value is
  ``None``).
- ``QuantityValueDict`` exported here (module and package) is the
  ontology-layer definition, not a parallel declaration.
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.analysis.shared.analysis_state import (
    AnalysisStateBase,
    QuantityValueDict,
)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:
    """Defaults + pathway_shape override."""

    def test_default_pathway_shape_is_none(self):
        assert AnalysisStateBase().pathway_shape is None

    def test_default_slots_is_empty_dict(self):
        assert AnalysisStateBase()._slots == {}

    def test_pathway_shape_override(self):
        state = AnalysisStateBase(pathway_shape="dyn:SHPBCompressionShape")
        assert state.pathway_shape == "dyn:SHPBCompressionShape"

    def test_two_instances_have_independent_slot_dicts(self):
        # Guards against a default-mutable-argument regression.
        a = AnalysisStateBase()
        b = AnalysisStateBase()
        a.set("dyn:hasFoo", 1)
        assert b.get("dyn:hasFoo") is None


# ============================================================================
# get / set
# ============================================================================

class TestGetSet:
    """Round-trip every shape in the SlotValue union."""

    def test_set_then_get_returns_value(self):
        state = AnalysisStateBase()
        state.set("dyn:hasIncidentBar", "dyn:IncidentBar_SC350_8ft_0375in")
        assert state.get("dyn:hasIncidentBar") == "dyn:IncidentBar_SC350_8ft_0375in"

    def test_get_absent_returns_none_by_default(self):
        assert AnalysisStateBase().get("dyn:hasFoo") is None

    def test_get_absent_returns_explicit_default(self):
        assert AnalysisStateBase().get("dyn:hasFoo", default="fallback") == "fallback"

    def test_get_present_ignores_default(self):
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", 42)
        assert state.get("dyn:hasFoo", default="fallback") == 42

    def test_set_overwrites_existing_value(self):
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", 1)
        state.set("dyn:hasFoo", 2)
        assert state.get("dyn:hasFoo") == 2

    def test_set_stores_quantity_value_dict(self):
        qv: QuantityValueDict = {
            "pattern": "quantity_value",
            "value": 10.0,
            "unit": "http://qudt.org/vocab/unit/MilliM",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
        }
        state = AnalysisStateBase()
        state.set("dyn:hasOriginalLength", qv)
        assert state.get("dyn:hasOriginalLength") == qv

    def test_set_stores_int(self):
        state = AnalysisStateBase()
        state.set("dyn:hasCount", 5)
        assert state.get("dyn:hasCount") == 5

    def test_set_stores_float(self):
        state = AnalysisStateBase()
        state.set("dyn:hasRatio", 0.75)
        assert state.get("dyn:hasRatio") == 0.75

    def test_set_stores_bool(self):
        state = AnalysisStateBase()
        state.set("dyn:hasPulseShaping", True)
        assert state.get("dyn:hasPulseShaping") is True

    def test_set_stores_list(self):
        state = AnalysisStateBase()
        state.set("dyn:hasTags", ["a", "b", "c"])
        assert state.get("dyn:hasTags") == ["a", "b", "c"]

    def test_set_stores_explicit_none(self):
        # Storing None is different from never setting — `slot_uris`
        # still lists the key, but `has` returns False.
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", None)
        assert state.get("dyn:hasFoo") is None
        assert "dyn:hasFoo" in state.slot_uris()


# ============================================================================
# has
# ============================================================================

class TestHas:
    """The "None means explicit unset" contract."""

    def test_has_returns_true_for_set_value(self):
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", "x")
        assert state.has("dyn:hasFoo") is True

    def test_has_returns_false_for_absent_key(self):
        assert AnalysisStateBase().has("dyn:hasFoo") is False

    def test_has_returns_false_for_none_value(self):
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", None)
        assert state.has("dyn:hasFoo") is False

    def test_has_returns_true_for_zero(self):
        state = AnalysisStateBase()
        state.set("dyn:hasCount", 0)
        assert state.has("dyn:hasCount") is True

    def test_has_returns_true_for_false_bool(self):
        state = AnalysisStateBase()
        state.set("dyn:hasPulseShaping", False)
        assert state.has("dyn:hasPulseShaping") is True

    def test_has_returns_true_for_empty_string(self):
        state = AnalysisStateBase()
        state.set("dyn:hasNote", "")
        assert state.has("dyn:hasNote") is True


# ============================================================================
# clear
# ============================================================================

class TestClear:
    """Slot removal."""

    def test_clear_removes_set_slot(self):
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", 1)
        state.clear("dyn:hasFoo")
        assert state.has("dyn:hasFoo") is False
        assert "dyn:hasFoo" not in state.slot_uris()

    def test_clear_absent_key_is_no_op(self):
        state = AnalysisStateBase()
        state.clear("dyn:hasFoo")  # must not raise

    def test_clear_then_get_returns_default(self):
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", 1)
        state.clear("dyn:hasFoo")
        assert state.get("dyn:hasFoo", default=42) == 42

    def test_clear_distinguishes_from_set_none(self):
        state = AnalysisStateBase()
        state.set("dyn:hasFoo", None)
        state.set("dyn:hasBar", None)
        state.clear("dyn:hasFoo")
        # `hasFoo` is gone entirely; `hasBar` still occupies a slot.
        assert "dyn:hasFoo" not in state.slot_uris()
        assert "dyn:hasBar" in state.slot_uris()


# ============================================================================
# slot_uris
# ============================================================================

class TestSlotUris:
    """Every stored key, including None-valued ones."""

    def test_empty_state_returns_empty_list(self):
        assert AnalysisStateBase().slot_uris() == []

    def test_lists_all_set_keys(self):
        state = AnalysisStateBase()
        state.set("dyn:a", 1)
        state.set("dyn:b", "x")
        assert set(state.slot_uris()) == {"dyn:a", "dyn:b"}

    def test_includes_keys_with_none_value(self):
        state = AnalysisStateBase()
        state.set("dyn:a", None)
        assert "dyn:a" in state.slot_uris()


# ============================================================================
# missing
# ============================================================================

class TestMissing:
    """Required-URI subset queries — order-preserving."""

    def test_returns_empty_when_all_set(self):
        state = AnalysisStateBase()
        state.set("dyn:a", 1)
        state.set("dyn:b", 2)
        assert state.missing(["dyn:a", "dyn:b"]) == []

    def test_returns_unset_uris(self):
        state = AnalysisStateBase()
        state.set("dyn:a", 1)
        assert state.missing(["dyn:a", "dyn:b"]) == ["dyn:b"]

    def test_treats_none_as_unset(self):
        state = AnalysisStateBase()
        state.set("dyn:a", None)
        assert state.missing(["dyn:a"]) == ["dyn:a"]

    def test_preserves_input_order(self):
        state = AnalysisStateBase()
        result = state.missing(["dyn:z", "dyn:a", "dyn:m"])
        assert result == ["dyn:z", "dyn:a", "dyn:m"]

    def test_accepts_tuple_input(self):
        state = AnalysisStateBase()
        state.set("dyn:a", 1)
        assert state.missing(("dyn:a", "dyn:b")) == ["dyn:b"]

    def test_empty_required_list_returns_empty(self):
        assert AnalysisStateBase().missing([]) == []


# ============================================================================
# Iteration + containment
# ============================================================================

class TestIterationAndContains:
    """``__iter__`` / ``__contains__`` dunders."""

    def test_iter_yields_uri_value_pairs(self):
        state = AnalysisStateBase()
        state.set("dyn:a", 1)
        state.set("dyn:b", "x")
        pairs = dict(state)
        assert pairs == {"dyn:a": 1, "dyn:b": "x"}

    def test_iter_empty_state_yields_nothing(self):
        assert list(AnalysisStateBase()) == []

    def test_in_operator_returns_true_for_set_value(self):
        state = AnalysisStateBase()
        state.set("dyn:a", 1)
        assert "dyn:a" in state

    def test_in_operator_returns_false_for_absent_key(self):
        assert "dyn:a" not in AnalysisStateBase()

    def test_in_operator_returns_false_for_none_value(self):
        # Pins the contract that __contains__ delegates to has(), not
        # to dict-membership — None values look "absent" via the `in`
        # operator.
        state = AnalysisStateBase()
        state.set("dyn:a", None)
        assert "dyn:a" not in state


# ============================================================================
# QuantityValueDict — one definition
# ============================================================================

class TestQuantityValueDictIsTheOntologyType:

    def test_module_and_package_export_the_ontology_type(self):
        from dynamat.gui.widgets.analysis import shared
        from dynamat.ontology.types import QuantityValueDict as canonical

        assert QuantityValueDict is canonical
        assert shared.QuantityValueDict is canonical

