"""Tests for dynamat.ontology.types.

Cross-module TypedDicts (``QuantityValueDict``, ``InstanceResult``).
``TypedDict`` is a type-checker construct — at runtime it's
effectively a plain ``dict`` factory.  Tests pin the documented
field schema (``__required_keys__`` / ``__optional_keys__``), the
``__all__`` surface, and instantiation semantics.

Validates that:
- ``__all__`` exposes exactly the two documented public types.
- ``QuantityValueDict`` requires the documented two keys (``value``,
  ``unit``) and lists every documented optional key.
- ``InstanceResult`` requires every documented attribute
  (``uri``, ``name``, ``label``) — there are no optionals on this dict.
- TypedDict instantiation at runtime returns a plain ``dict``.
- Constructing with only the required keys is valid; constructing
  with the full optional set is also valid.
"""

from __future__ import annotations

from dynamat.ontology import types as types_mod
from dynamat.ontology.types import InstanceResult, QuantityValueDict


# ============================================================================
# __all__ contract
# ============================================================================

class TestPublicSurface:

    def test_all_exposes_two_types(self):
        assert set(types_mod.__all__) == {"QuantityValueDict", "InstanceResult"}

    def test_all_has_no_duplicates(self):
        assert len(types_mod.__all__) == len(set(types_mod.__all__))


# ============================================================================
# QuantityValueDict schema
# ============================================================================

class TestQuantityValueDictSchema:

    def test_required_keys(self):
        # value + unit are the only required keys per the docstring.
        assert QuantityValueDict.__required_keys__ == frozenset({"value", "unit"})

    def test_optional_keys_match_documented(self):
        expected_optional = {
            "unit_symbol",
            "quantity_kind",
            "pattern",
            "uncertainty",
            "source",
            "activity",
        }
        assert QuantityValueDict.__optional_keys__ == frozenset(expected_optional)

    def test_total_key_count(self):
        # 2 required + 6 optional = 8 documented fields.
        all_keys = (QuantityValueDict.__required_keys__
                    | QuantityValueDict.__optional_keys__)
        assert len(all_keys) == 8
        # The removed read-side duplicate of ``unit`` must not come back.
        assert "reference_unit" not in all_keys

    def test_minimal_instantiation_returns_plain_dict(self):
        qv = QuantityValueDict(value=1.0, unit="unit:MilliM")
        # TypedDict at runtime is a plain dict.
        assert isinstance(qv, dict)
        assert qv == {"value": 1.0, "unit": "unit:MilliM"}

    def test_full_instantiation_round_trips(self):
        qv = QuantityValueDict(
            value=10.0,
            unit="unit:MilliM",
            unit_symbol="mm",
            quantity_kind="qkdv:Length",
            pattern="quantity_value",
            uncertainty=0.01,
            source="Literature",
            activity="dyn:Test_001",
        )
        assert qv["value"] == 10.0
        assert qv["uncertainty"] == 0.01
        assert qv["source"] == "Literature"


# ============================================================================
# InstanceResult schema
# ============================================================================

class TestInstanceResultSchema:

    def test_required_keys(self):
        # All three documented attributes are required (no NotRequired).
        assert InstanceResult.__required_keys__ == frozenset({"uri", "name", "label"})

    def test_no_optional_keys(self):
        assert InstanceResult.__optional_keys__ == frozenset()

    def test_three_fields_total(self):
        all_keys = (InstanceResult.__required_keys__
                    | InstanceResult.__optional_keys__)
        assert len(all_keys) == 3

    def test_instantiation_returns_plain_dict(self):
        ir = InstanceResult(
            uri="https://dynamat.utep.edu/ontology#Al6061_T6",
            name="Al6061-T6",
            label="Aluminum 6061-T6",
        )
        assert isinstance(ir, dict)
        assert ir["uri"].endswith("Al6061_T6")
        assert ir["name"] == "Al6061-T6"
        assert ir["label"] == "Aluminum 6061-T6"

    def test_empty_label_is_documented_default(self):
        # Docstring: label is the rdfs:label literal when present,
        # empty string otherwise.  Empty string is a valid value.
        ir = InstanceResult(uri="dyn:X", name="X", label="")
        assert ir["label"] == ""
