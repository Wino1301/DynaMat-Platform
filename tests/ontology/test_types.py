"""Tests for dynamat.ontology.types.

Cross-module TypedDicts (``QuantityValueDict``, ``InstanceResult``)
and the shared ``COMPUTED_SOURCE`` ``dc:source`` constant.
``TypedDict`` is a type-checker construct — at runtime it's
effectively a plain ``dict`` factory.  Tests pin the documented
field schema (``__required_keys__`` / ``__optional_keys__``), the
``__all__`` surface, and instantiation semantics.

Validates that:
- ``__all__`` exposes exactly the documented public surface: the two
  TypedDicts plus ``COMPUTED_SOURCE``, the ``dc:source`` text of an
  engine-filled value.  Commit cffb0d50 moved the constant here so the
  calculation engine, the widgets and the H9 migration tool share one
  definition (the SHPB constants module re-exports it), and
  ``COMPUTED_SOURCE`` is ``"Computed"``.
- ``QuantityValueDict`` has no required key (one shape for a point
  value and a bounds corridor, so presence depends on ``pattern``) and
  lists every documented key, including the corridor and catalog
  provenance keys the shared reader emits.
- ``InstanceResult`` requires every documented attribute
  (``uri``, ``name``, ``label``) — there are no optionals on this dict.
- TypedDict instantiation at runtime returns a plain ``dict``.
- Constructing a minimal point value or corridor is valid;
  constructing with the full point-value key set is also valid.
"""

from __future__ import annotations

from dynamat.ontology import types as types_mod
from dynamat.ontology.types import InstanceResult, QuantityValueDict


# ============================================================================
# __all__ contract
# ============================================================================

class TestPublicSurface:

    def test_all_exposes_documented_surface(self):
        assert set(types_mod.__all__) == {
            "COMPUTED_SOURCE", "QuantityValueDict", "InstanceResult",
        }

    def test_computed_source_value(self):
        # The stored dc:source text; the H9 backfill wrote this literal
        # into the data tree, so the string itself is a contract.
        assert types_mod.COMPUTED_SOURCE == "Computed"

    def test_all_has_no_duplicates(self):
        assert len(types_mod.__all__) == len(set(types_mod.__all__))


# ============================================================================
# QuantityValueDict schema
# ============================================================================

class TestQuantityValueDictSchema:

    def test_no_required_keys(self):
        # One shape for a point value and a corridor: which keys are
        # present depends on ``pattern``, so none is required.
        assert QuantityValueDict.__required_keys__ == frozenset()

    def test_optional_keys_match_documented(self):
        expected_optional = {
            "pattern",
            "value",
            "lower_bound",
            "upper_bound",
            "unit",
            "unit_symbol",
            "quantity_kind",
            "uncertainty",
            "role",
            "source",
            "activity",
            "citation",
            "contributor",
            "created",
        }
        assert QuantityValueDict.__optional_keys__ == frozenset(expected_optional)

    def test_total_key_count(self):
        all_keys = (QuantityValueDict.__required_keys__
                    | QuantityValueDict.__optional_keys__)
        assert len(all_keys) == 14
        # The removed read-side duplicate of ``unit`` must not come back.
        assert "reference_unit" not in all_keys

    def test_every_reader_key_is_declared(self):
        """Every key the shared graph reader can emit is a declared field,
        so the TypedDict is the complete contract for reader output."""
        from rdflib import BNode, Graph, Literal, Namespace, URIRef
        from rdflib.namespace import RDF, XSD

        from dynamat.ontology.query.quantity_helpers import (
            extract_bounds_dict,
            extract_quantity_value_dict,
        )

        qudt = Namespace("http://qudt.org/schema/qudt/")
        dc = Namespace("http://purl.org/dc/terms/")
        prov = Namespace("http://www.w3.org/ns/prov#")
        g, qv, corridor = Graph(), BNode(), BNode()
        g.add((qv, RDF.type, qudt.QuantityValue))
        g.add((qv, qudt.numericValue, Literal(1.0)))
        g.add((qv, qudt.unit, URIRef("http://qudt.org/vocab/unit/M")))
        g.add((qv, qudt.hasQuantityKind, URIRef("http://qudt.org/vocab/quantitykind/Length")))
        g.add((qv, qudt.standardUncertainty, Literal(0.1)))
        g.add((qv, dc.source, Literal("Literature")))
        g.add((qv, prov.wasGeneratedBy, URIRef("https://example.org/Test_1")))
        g.add((qv, dc.bibliographicCitation, Literal("Doe 2020")))
        g.add((qv, dc.contributor, Literal("ecazares")))
        g.add((qv, dc.created, Literal("2026-09-25", datatype=XSD.date)))
        g.add((corridor, RDF.type,
               URIRef("https://dynamat.utep.edu/ontology#BoundsQuantityValue")))
        g.add((corridor, qudt.lowerBound, Literal(0.0)))
        g.add((corridor, qudt.upperBound, Literal(1.0)))
        emitted = (set(extract_quantity_value_dict(g, qv))
                   | set(extract_bounds_dict(g, corridor)))
        assert emitted <= QuantityValueDict.__optional_keys__

    def test_minimal_instantiation_returns_plain_dict(self):
        qv = QuantityValueDict(value=1.0, unit="unit:MilliM")
        # TypedDict at runtime is a plain dict.
        assert isinstance(qv, dict)
        assert qv == {"value": 1.0, "unit": "unit:MilliM"}

    def test_minimal_corridor_instantiation(self):
        qv = QuantityValueDict(pattern="bounds", lower_bound=0.0, upper_bound=1.0)
        assert qv == {"pattern": "bounds", "lower_bound": 0.0, "upper_bound": 1.0}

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
