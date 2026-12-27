"""Unit tests for dynamat.ontology.query.quantity_helpers.

Two jobs.  The single graph reader for measurement BNodes (point
``qudt:QuantityValue`` and ``dyn:BoundsQuantityValue`` corridor), which every
reader in the platform delegates to; and two pure adapters that funnel
every "value source" (``QuantityValue`` dicts, rdflib literals,
``Decimal``, numeric strings, bare scalars) into a single coerced
``float`` (or ``None``).

Validates that:
- ``extract_numeric_value`` returns the embedded float for every
  documented input shape and ``None`` for non-numeric inputs.
- ``extract_uncertainty_value`` reads ``uncertainty`` from a QV dict or
  treats the input as a bare scalar, then filters to ``> 0``.
- Edge cases (``None``, missing keys, non-numeric strings, rdflib URIRef,
  empty dict, empty string) all degrade to ``None`` rather than raising.
- ``is_bounds_bnode`` is type-first: a BNode typed
  ``dyn:BoundsQuantityValue`` is a corridor (even without
  ``qudt:lowerBound``); an untyped BNode with ``qudt:lowerBound`` is a
  corridor through the legacy fallback, which logs at DEBUG; a BNode
  typed ``qudt:QuantityValue`` is never a corridor (even with
  ``qudt:lowerBound``); URIs, literals and id strings are not corridors.
- The platform writer types every corridor ``dyn:BoundsQuantityValue``
  and never ``qudt:QuantityValue``.
- ``extract_bounds_dict`` reads a bounds BNode into the ``'bounds'`` dict:
  unit / quantity_kind present only when the BNode has them (a corridor
  stored before 2026-12-25 with no unit reads with none; no duplicate
  unit key is emitted),
  and the output round-trips through ``create_bounds_quantity_value``.
- ``is_quantity_value_bnode`` detects a point value by ``rdf:type``, not
  by a ``qudt:unit`` triple.
- ``extract_quantity_value_dict`` reads a point value with and without
  uncertainty and provenance; ``include_provenance=False`` drops exactly
  the five provenance keys; the output round-trips through
  ``create_quantity_value``.
- First-object semantics: a non-literal first ``qudt:standardUncertainty``
  leaves ``uncertainty`` absent (it does not fall through to a later
  literal), while ``qudt:numericValue`` skips a non-literal object.
- ``extract_measurement_dict`` dispatches bounds first, then point
  value, and returns ``None`` for anything else; an untyped legacy
  corridor reads identically to a typed one.
- Value roles: a typed point value or corridor reads its ``role``; an
  untyped one has no ``role`` key; ``include_provenance=False`` drops
  it.  ``preferred_measurement`` with the property ranks by its role
  order before ``dc:source`` (the pulse's striker velocity before the
  gate's "User" one; a typed role over the source's), and a Consensus
  value still goes last while ``config.PREFER_CONSENSUS_VALUES`` is off.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.ontology.query.quantity_helpers import (
    BOUNDS_PATTERN,
    QUANTITY_VALUE_PATTERN,
    extract_bounds_dict,
    extract_measurement_dict,
    extract_numeric_value,
    extract_quantity_value_dict,
    extract_uncertainty_value,
    is_bounds_bnode,
    is_quantity_value_bnode,
    preferred_measurement,
    source_rank,
)


# ============================================================================
# extract_numeric_value — happy paths
# ============================================================================

class TestExtractNumericValueScalars:

    def test_float_passthrough(self):
        assert extract_numeric_value(3.14) == pytest.approx(3.14)

    def test_int_to_float(self):
        result = extract_numeric_value(42)
        assert result == 42.0
        assert isinstance(result, float)

    def test_zero(self):
        """Zero is a valid numeric input — must not be confused with None."""
        result = extract_numeric_value(0)
        assert result == 0.0
        assert result is not None

    def test_negative(self):
        assert extract_numeric_value(-3.14) == pytest.approx(-3.14)

    def test_decimal(self):
        result = extract_numeric_value(Decimal("6.35"))
        assert result == pytest.approx(6.35)
        assert isinstance(result, float)

    def test_decimal_zero(self):
        assert extract_numeric_value(Decimal("0")) == 0.0


class TestExtractNumericValueStrings:

    def test_numeric_string(self):
        assert extract_numeric_value("3.14") == pytest.approx(3.14)

    def test_integer_string(self):
        assert extract_numeric_value("42") == 42.0

    def test_negative_string(self):
        assert extract_numeric_value("-1.5") == pytest.approx(-1.5)

    def test_scientific_notation(self):
        assert extract_numeric_value("1e-3") == pytest.approx(0.001)

    def test_non_numeric_string_returns_none(self):
        assert extract_numeric_value("not a number") is None

    def test_empty_string_returns_none(self):
        assert extract_numeric_value("") is None

    def test_whitespace_string_returns_none(self):
        # float() actually accepts whitespace: float("  3.14  ") == 3.14
        # Pure whitespace is a no-op for float, so it raises → None
        assert extract_numeric_value("   ") is None


class TestExtractNumericValueQVDict:

    def test_qv_dict_value_float(self):
        d = {"value": 6.35, "unit": "unit:MilliM"}
        assert extract_numeric_value(d) == pytest.approx(6.35)

    def test_qv_dict_value_int(self):
        assert extract_numeric_value({"value": 42}) == 42.0

    def test_qv_dict_value_decimal(self):
        assert extract_numeric_value({"value": Decimal("3.14")}) == pytest.approx(3.14)

    def test_qv_dict_value_numeric_string(self):
        assert extract_numeric_value({"value": "6.35"}) == pytest.approx(6.35)

    def test_qv_dict_value_none_returns_none(self):
        assert extract_numeric_value({"value": None}) is None

    def test_qv_dict_missing_value_returns_none(self):
        """A dict without a 'value' key — e.g. an incomplete QV record."""
        assert extract_numeric_value({"unit": "unit:M"}) is None

    def test_qv_dict_empty_returns_none(self):
        assert extract_numeric_value({}) is None

    def test_qv_dict_value_non_numeric_returns_none(self):
        """A 'value' present but not coercible (e.g. nested dict) → None."""
        assert extract_numeric_value({"value": "not a number"}) is None
        assert extract_numeric_value({"value": ["not", "a", "number"]}) is None


class TestExtractNumericValueRdflib:

    def test_literal_double(self):
        lit = Literal(3.14, datatype=XSD.double)
        assert extract_numeric_value(lit) == pytest.approx(3.14)

    def test_literal_integer(self):
        lit = Literal(42, datatype=XSD.integer)
        assert extract_numeric_value(lit) == 42.0

    def test_literal_decimal(self):
        lit = Literal("6.35", datatype=XSD.decimal)
        assert extract_numeric_value(lit) == pytest.approx(6.35)

    def test_literal_string_numeric(self):
        """A plain string literal with numeric content unwraps to a Python
        str and then parses via the float fallback."""
        lit = Literal("3.14")
        assert extract_numeric_value(lit) == pytest.approx(3.14)

    def test_literal_string_non_numeric_returns_none(self):
        lit = Literal("hello")
        assert extract_numeric_value(lit) is None

    def test_uriref_returns_none(self):
        """URIRef.toPython() returns the URI string; not coercible to float."""
        uri = URIRef("http://example.org/Specimen")
        assert extract_numeric_value(uri) is None

    def test_bnode_returns_none(self):
        bnode = BNode()
        assert extract_numeric_value(bnode) is None


# ============================================================================
# extract_numeric_value — edge cases / fall-through
# ============================================================================

class TestExtractNumericValueEdgeCases:

    def test_none_returns_none(self):
        assert extract_numeric_value(None) is None

    def test_list_returns_none(self):
        assert extract_numeric_value([1.0, 2.0]) is None

    def test_tuple_returns_none(self):
        assert extract_numeric_value((1.0, 2.0)) is None

    def test_set_returns_none(self):
        assert extract_numeric_value({1.0, 2.0}) is None

    def test_object_without_float_returns_none(self):
        class Opaque:
            pass
        assert extract_numeric_value(Opaque()) is None

    def test_bool_true_yields_one(self):
        """``bool`` is a subclass of ``int``; the int branch matches first.
        Probably not what you want, but documenting current behavior."""
        assert extract_numeric_value(True) == 1.0

    def test_bool_false_yields_zero(self):
        assert extract_numeric_value(False) == 0.0


# ============================================================================
# extract_uncertainty_value — QV dict path
# ============================================================================

class TestExtractUncertaintyValueQVDict:

    def test_qv_dict_positive_uncertainty(self):
        d = {"value": 6.35, "uncertainty": 0.01}
        assert extract_uncertainty_value(d) == pytest.approx(0.01)

    def test_qv_dict_zero_uncertainty_returns_none(self):
        """Zero uncertainty is invalid for inverse-variance weighting — must
        return None, not 0.0."""
        d = {"value": 6.35, "uncertainty": 0.0}
        assert extract_uncertainty_value(d) is None

    def test_qv_dict_negative_uncertainty_returns_none(self):
        d = {"value": 6.35, "uncertainty": -0.01}
        assert extract_uncertainty_value(d) is None

    def test_qv_dict_missing_uncertainty_returns_none(self):
        d = {"value": 6.35}  # No 'uncertainty' key
        assert extract_uncertainty_value(d) is None

    def test_qv_dict_uncertainty_none_returns_none(self):
        d = {"value": 6.35, "uncertainty": None}
        assert extract_uncertainty_value(d) is None

    def test_qv_dict_uncertainty_decimal(self):
        d = {"value": 6.35, "uncertainty": Decimal("0.01")}
        assert extract_uncertainty_value(d) == pytest.approx(0.01)

    def test_qv_dict_uncertainty_numeric_string(self):
        d = {"value": 6.35, "uncertainty": "0.01"}
        assert extract_uncertainty_value(d) == pytest.approx(0.01)

    def test_qv_dict_uncertainty_non_numeric_returns_none(self):
        d = {"value": 6.35, "uncertainty": "not a number"}
        assert extract_uncertainty_value(d) is None


# ============================================================================
# extract_uncertainty_value — scalar input path
# ============================================================================

class TestExtractUncertaintyValueScalar:

    def test_positive_float(self):
        assert extract_uncertainty_value(0.05) == pytest.approx(0.05)

    def test_positive_int(self):
        assert extract_uncertainty_value(5) == 5.0

    def test_zero_returns_none(self):
        """Zero is filtered out regardless of input shape."""
        assert extract_uncertainty_value(0.0) is None
        assert extract_uncertainty_value(0) is None

    def test_negative_returns_none(self):
        assert extract_uncertainty_value(-0.01) is None
        assert extract_uncertainty_value(-5) is None

    def test_none_returns_none(self):
        assert extract_uncertainty_value(None) is None

    def test_non_numeric_string_returns_none(self):
        assert extract_uncertainty_value("hello") is None

    def test_numeric_string_positive(self):
        assert extract_uncertainty_value("0.01") == pytest.approx(0.01)

    def test_decimal(self):
        assert extract_uncertainty_value(Decimal("0.01")) == pytest.approx(0.01)

    def test_rdflib_literal_positive(self):
        assert extract_uncertainty_value(Literal(0.01, datatype=XSD.double)) == pytest.approx(0.01)

    def test_rdflib_literal_zero_returns_none(self):
        assert extract_uncertainty_value(Literal(0.0, datatype=XSD.double)) is None


# ============================================================================
# Cross-cutting parity — extract_uncertainty_value delegates to extract_numeric
# ============================================================================

class TestUncertaintyDelegatesToNumeric:
    """Every input shape ``extract_numeric_value`` handles is reachable
    via ``extract_uncertainty_value``'s scalar path. The only added
    behavior is the strictly-positive filter."""

    @pytest.mark.parametrize("scalar", [
        0.5,            # float
        Decimal("0.5"), # Decimal
        "0.5",          # numeric string
        Literal(0.5, datatype=XSD.double),  # rdflib Literal
    ])
    def test_positive_scalar_passes_through(self, scalar):
        assert extract_uncertainty_value(scalar) == pytest.approx(0.5)

    def test_positive_int_passes_through(self):
        """Int handled separately — distinct expected value avoids
        smuggling it into the 0.5-parametrize set."""
        assert extract_uncertainty_value(5) == 5.0

    @pytest.mark.parametrize("scalar", [
        None,
        "",
        "hello",
        [0.5],
        URIRef("http://example.org/x"),
    ])
    def test_non_numeric_returns_none(self, scalar):
        assert extract_uncertainty_value(scalar) is None


# ============================================================================
# Bounds BNode reader — is_bounds_bnode / extract_bounds_dict
# ============================================================================

_QUDT = Namespace("http://qudt.org/schema/qudt/")
_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_MEGA_PA = URIRef("http://qudt.org/vocab/unit/MegaPA")
_FORCE_PER_AREA = URIRef("http://qudt.org/vocab/quantitykind/ForcePerArea")


def _bounds_graph(*, unit: bool) -> tuple[Graph, BNode]:
    """One bounds BNode written by the platform writer (the round-trip
    partner), with or without the optional unit / quantity kind."""
    from dynamat.gui.parsers.rdf_core import create_bounds_quantity_value

    g = Graph()
    payload = {"lower_bound": 30.0, "upper_bound": 2000.0}
    if unit:
        payload.update(unit=str(_MEGA_PA), quantity_kind=str(_FORCE_PER_AREA))
    return g, create_bounds_quantity_value(g, payload)


def _untyped_bounds_graph() -> tuple[Graph, BNode]:
    """One legacy corridor: ``qudt:lowerBound`` / ``qudt:upperBound``
    with no ``rdf:type``, as written before ``dyn:BoundsQuantityValue``
    existed."""
    g, b = Graph(), BNode()
    g.add((b, _QUDT.lowerBound, Literal(30.0, datatype=XSD.double)))
    g.add((b, _QUDT.upperBound, Literal(2000.0, datatype=XSD.double)))
    g.add((b, _QUDT.unit, _MEGA_PA))
    g.add((b, _QUDT.hasQuantityKind, _FORCE_PER_AREA))
    return g, b


def _point_graph() -> tuple[Graph, BNode]:
    g, b = Graph(), BNode()
    g.add((b, RDF.type, _QUDT.QuantityValue))
    g.add((b, _QUDT.numericValue, Literal(6.35, datatype=XSD.double)))
    g.add((b, _QUDT.unit, _MEGA_PA))
    return g, b


class TestIsBoundsBnode:

    def test_bounds_bnode(self):
        g, b = _bounds_graph(unit=True)
        assert is_bounds_bnode(g, b) is True

    def test_writer_types_the_corridor(self):
        g, b = _bounds_graph(unit=True)
        assert set(g.objects(b, RDF.type)) == {_DYN.BoundsQuantityValue}

    def test_untyped_legacy_corridor_via_fallback(self, caplog):
        g, b = _untyped_bounds_graph()
        with caplog.at_level(
            "DEBUG", logger="dynamat.ontology.query.quantity_helpers",
        ):
            assert is_bounds_bnode(g, b) is True
        assert "untyped legacy corridor" in caplog.text

    def test_typed_corridor_does_not_log_fallback(self, caplog):
        g, b = _bounds_graph(unit=True)
        with caplog.at_level(
            "DEBUG", logger="dynamat.ontology.query.quantity_helpers",
        ):
            assert is_bounds_bnode(g, b) is True
        assert "untyped legacy corridor" not in caplog.text

    def test_typed_node_without_lower_bound_is_a_corridor(self):
        """The type decides, so a malformed corridor still dispatches as
        one; the missing bound is left absent, as for any missing
        literal."""
        g, b = Graph(), BNode()
        g.add((b, RDF.type, _DYN.BoundsQuantityValue))
        g.add((b, _QUDT.upperBound, Literal(1.0, datatype=XSD.double)))
        assert is_bounds_bnode(g, b) is True
        assert extract_measurement_dict(g, b) == {
            "pattern": BOUNDS_PATTERN, "upper_bound": 1.0,
        }

    def test_point_quantity_value_bnode_is_not_bounds(self):
        g, b = _point_graph()
        assert is_bounds_bnode(g, b) is False

    def test_quantity_value_typed_node_is_never_a_corridor(self):
        """A ``qudt:QuantityValue`` node with a stray ``qudt:lowerBound``
        is a point value: the legacy fallback covers untyped nodes only."""
        g, b = _point_graph()
        g.add((b, _QUDT.lowerBound, Literal(1.0, datatype=XSD.double)))
        assert is_bounds_bnode(g, b) is False
        assert extract_measurement_dict(g, b)["pattern"] == QUANTITY_VALUE_PATTERN

    def test_untyped_bnode_without_lower_bound_is_not_bounds(self):
        g, b = Graph(), BNode()
        g.add((b, _QUDT.upperBound, Literal(1.0, datatype=XSD.double)))
        assert is_bounds_bnode(g, b) is False

    @pytest.mark.parametrize("node", [
        URIRef("http://example.org/x"), Literal(1.0), "n123", None,
    ])
    def test_non_bnodes_are_not_bounds(self, node):
        g, _ = _bounds_graph(unit=True)
        assert is_bounds_bnode(g, node) is False


class TestExtractBoundsDict:

    def test_dimensioned_corridor(self):
        g, b = _bounds_graph(unit=True)
        result = extract_bounds_dict(g, b)
        assert result == {
            "pattern": "bounds",
            "lower_bound": 30.0,
            "upper_bound": 2000.0,
            "unit": str(_MEGA_PA),
            "quantity_kind": str(_FORCE_PER_AREA),
        }
        assert "reference_unit" not in result

    def test_dimensionless_corridor_omits_unit(self):
        """A corridor stored with no ``qudt:unit`` (written before
        2026-12-25) reads with the key absent rather than an invented
        ``unit:UNITLESS``, so ``setData`` keeps the widget's own unit."""
        g, b = _bounds_graph(unit=False)
        assert extract_bounds_dict(g, b) == {
            "pattern": "bounds", "lower_bound": 30.0, "upper_bound": 2000.0,
        }

    def test_round_trips_through_the_writer(self):
        """Reader output is a writer-valid payload: write it back and the
        new BNode reads identically."""
        from dynamat.gui.parsers.rdf_core import create_bounds_quantity_value

        g, b = _bounds_graph(unit=True)
        first = extract_bounds_dict(g, b)
        g2 = Graph()
        second = extract_bounds_dict(g2, create_bounds_quantity_value(g2, first))
        assert second == first


# ============================================================================
# Point-value reader — is_quantity_value_bnode / extract_quantity_value_dict
# ============================================================================

_PROV = Namespace("http://www.w3.org/ns/prov#")
_DC = Namespace("http://purl.org/dc/terms/")
_MILLI_M = URIRef("http://qudt.org/vocab/unit/MilliM")
_LENGTH = URIRef("http://qudt.org/vocab/quantitykind/Length")
_ACTIVITY = URIRef("https://dynamat.utep.edu/ontology#TEST_001")
_CONTRIBUTOR = URIRef("https://dynamat.utep.edu/ontology#User_ecazares")
_PROVENANCE_KEYS = {"source", "activity", "citation", "contributor", "created"}


def _qv_graph(*, uncertainty: bool = True, provenance: bool = False) -> tuple[Graph, BNode]:
    """One point-value BNode written by the platform writer, optionally
    carrying uncertainty and the five provenance triples."""
    from dynamat.gui.parsers.rdf_core import create_quantity_value

    g = Graph()
    payload = {"value": 6.35, "unit": str(_MILLI_M), "quantity_kind": str(_LENGTH)}
    if uncertainty:
        payload["uncertainty"] = 0.01
    b = create_quantity_value(g, payload)
    if provenance:
        g.add((b, _DC.source, Literal("Literature")))
        g.add((b, _PROV.wasGeneratedBy, _ACTIVITY))
        g.add((b, _DC.bibliographicCitation, Literal("Doe et al. 2020")))
        g.add((b, _DC.contributor, _CONTRIBUTOR))
        g.add((b, _DC.created, Literal("2026-09-25", datatype=XSD.date)))
    return g, b


def _objects_non_literal_first(predicate):
    """A ``Graph.objects`` replacement that yields non-literal objects of
    *predicate* before literal ones, so an order-dependent rule can be
    pinned (a graph promises no iteration order)."""
    original = Graph.objects

    def ordered(self, subject=None, pred=None, unique=False):
        objs = list(original(self, subject, pred, unique))
        if pred == predicate:
            objs.sort(key=lambda o: isinstance(o, Literal))
        return iter(objs)

    return ordered


class TestIsQuantityValueBnode:

    def test_typed_point_value(self):
        g, b = _qv_graph()
        assert is_quantity_value_bnode(g, b) is True

    def test_corridor_is_not_a_point_value(self):
        g, b = _bounds_graph(unit=True)
        assert is_quantity_value_bnode(g, b) is False

    def test_untyped_bnode_with_unit_is_not_claimed(self):
        """Detection is by rdf:type, not by a qudt:unit triple."""
        g, b = Graph(), BNode()
        g.add((b, _QUDT.numericValue, Literal(1.0)))
        g.add((b, _QUDT.unit, _MILLI_M))
        assert is_quantity_value_bnode(g, b) is False

    @pytest.mark.parametrize("node", [URIRef("http://example.org/x"), Literal(1.0), None])
    def test_non_bnodes(self, node):
        g, _ = _qv_graph()
        assert is_quantity_value_bnode(g, node) is False


class TestExtractQuantityValueDict:

    def test_point_value_with_uncertainty(self):
        g, b = _qv_graph()
        assert extract_quantity_value_dict(g, b) == {
            "pattern": QUANTITY_VALUE_PATTERN,
            "value": 6.35,
            "unit": str(_MILLI_M),
            "quantity_kind": str(_LENGTH),
            "uncertainty": 0.01,
        }

    def test_point_value_without_uncertainty(self):
        g, b = _qv_graph(uncertainty=False)
        result = extract_quantity_value_dict(g, b)
        assert "uncertainty" not in result
        assert result["value"] == 6.35

    def test_provenance_present(self):
        from datetime import date

        g, b = _qv_graph(provenance=True)
        result = extract_quantity_value_dict(g, b)
        assert result["source"] == "Literature"
        assert result["activity"] == str(_ACTIVITY)
        assert result["citation"] == "Doe et al. 2020"
        assert result["contributor"] == str(_CONTRIBUTOR)
        assert result["created"] == date(2026, 9, 25)

    def test_a_nested_activity_is_not_read(self):
        """A Consensus value's run is a blank node: its label names nothing outside this graph."""
        g, b = _qv_graph(provenance=True)
        g.set((b, URIRef("http://www.w3.org/ns/prov#wasGeneratedBy"), BNode()))
        assert "activity" not in extract_quantity_value_dict(g, b)

    def test_provenance_absent_leaves_keys_out(self):
        g, b = _qv_graph()
        assert not (_PROVENANCE_KEYS & set(extract_quantity_value_dict(g, b)))

    def test_include_provenance_false_drops_exactly_the_provenance_keys(self):
        g, b = _qv_graph(provenance=True)
        full = extract_quantity_value_dict(g, b)
        bare = extract_quantity_value_dict(g, b, include_provenance=False)
        assert set(full) - set(bare) == _PROVENANCE_KEYS
        assert bare == {k: v for k, v in full.items() if k not in _PROVENANCE_KEYS}

    def test_non_literal_uncertainty_leaves_key_absent(self):
        g, b = Graph(), BNode()
        g.add((b, RDF.type, _QUDT.QuantityValue))
        g.add((b, _QUDT.numericValue, Literal(6.35)))
        g.add((b, _QUDT.standardUncertainty, URIRef("http://example.org/x")))
        assert "uncertainty" not in extract_quantity_value_dict(g, b)

    def test_non_literal_first_uncertainty_does_not_fall_through(self, monkeypatch):
        """First object wins: the reader stops at a non-literal first
        qudt:standardUncertainty and never reaches the literal behind it
        (the retired SHPB loader copy skipped ahead to the literal)."""
        g, b = Graph(), BNode()
        g.add((b, RDF.type, _QUDT.QuantityValue))
        g.add((b, _QUDT.numericValue, Literal(6.35)))
        g.add((b, _QUDT.standardUncertainty, URIRef("http://example.org/x")))
        g.add((b, _QUDT.standardUncertainty, Literal(0.01)))
        monkeypatch.setattr(
            Graph, "objects", _objects_non_literal_first(_QUDT.standardUncertainty),
        )
        assert "uncertainty" not in extract_quantity_value_dict(g, b)

    def test_non_literal_first_numeric_value_is_skipped(self, monkeypatch):
        """qudt:numericValue is the one predicate that takes the first
        *literal* object."""
        g, b = Graph(), BNode()
        g.add((b, RDF.type, _QUDT.QuantityValue))
        g.add((b, _QUDT.numericValue, URIRef("http://example.org/x")))
        g.add((b, _QUDT.numericValue, Literal(6.35)))
        monkeypatch.setattr(
            Graph, "objects", _objects_non_literal_first(_QUDT.numericValue),
        )
        assert extract_quantity_value_dict(g, b)["value"] == 6.35

    def test_round_trips_through_the_writer(self):
        from dynamat.gui.parsers.rdf_core import create_quantity_value

        g, b = _qv_graph(provenance=True)
        first = extract_quantity_value_dict(g, b)
        g2 = Graph()
        second = extract_quantity_value_dict(g2, create_quantity_value(g2, first))
        assert second == first


class TestExtractMeasurementDict:

    def test_dispatches_corridor(self):
        g, b = _bounds_graph(unit=True)
        result = extract_measurement_dict(g, b)
        assert result == extract_bounds_dict(g, b)
        assert result["pattern"] == BOUNDS_PATTERN

    def test_untyped_legacy_corridor_reads_like_a_typed_one(self):
        g_typed, b_typed = _bounds_graph(unit=True)
        g_legacy, b_legacy = _untyped_bounds_graph()
        assert extract_measurement_dict(g_legacy, b_legacy) == (
            extract_measurement_dict(g_typed, b_typed)
        )

    def test_dispatches_point_value(self):
        g, b = _qv_graph(provenance=True)
        assert extract_measurement_dict(g, b) == extract_quantity_value_dict(g, b)

    def test_forwards_include_provenance(self):
        g, b = _qv_graph(provenance=True)
        assert extract_measurement_dict(g, b, include_provenance=False) == (
            extract_quantity_value_dict(g, b, include_provenance=False)
        )

    @pytest.mark.parametrize("node", [
        URIRef("http://example.org/x"), Literal(1.0), BNode(), None,
    ], ids=["uri", "literal", "untyped-bnode", "none"])  # BNode ids are random; xdist needs stable ids
    def test_other_nodes_return_none(self, node):
        g, _ = _qv_graph()
        assert extract_measurement_dict(g, node) is None


# ============================================================================
# source_rank / preferred_measurement — several values on one property
# ============================================================================

_QUDT_NS = Namespace("http://qudt.org/schema/qudt/")
_DCT = Namespace("http://purl.org/dc/terms/")


def _sourced_qv(g: Graph, value: float, source: str | None) -> BNode:
    b = BNode()
    g.add((b, RDF.type, _QUDT_NS.QuantityValue))
    g.add((b, _QUDT_NS.numericValue, Literal(value, datatype=XSD.double)))
    if source is not None:
        g.add((b, _DCT.source, Literal(source, datatype=XSD.string)))
    return b


class TestSourceRank:

    def test_consensus_first_when_preferred(self, monkeypatch):
        from dynamat.config import config
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", True)
        ranks = [source_rank(s) for s in ("Consensus", "User", "Experimental", "Literature", None, "Other")]
        assert ranks == sorted(ranks) and ranks[0] < ranks[1] and ranks[-1] == ranks[-2]

    def test_consensus_last_listed_when_not_preferred(self, monkeypatch):
        from dynamat.config import config
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", False)
        assert source_rank("Literature") < source_rank("Consensus") < source_rank(None)

    def test_reads_rdflib_literals(self):
        assert source_rank(Literal("User", datatype=XSD.string)) == source_rank("User")


class TestPreferredMeasurement:

    def test_consensus_over_literature(self, monkeypatch):
        from dynamat.config import config
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", True)
        g = Graph()
        lit = _sourced_qv(g, 4953.321, "Literature")
        con = _sourced_qv(g, 4941.5, "Consensus")
        assert preferred_measurement(g, [lit, con]) == con
        assert preferred_measurement(g, [con, lit]) == con

    def test_ties_break_by_value(self):
        g = Graph()
        a, b = _sourced_qv(g, 2.0, None), _sourced_qv(g, 1.0, None)
        assert preferred_measurement(g, [a, b]) == b

    def test_other_multivalued_shapes_are_not_claimed(self):
        g = Graph()
        qv = _sourced_qv(g, 1.0, "User")
        assert preferred_measurement(g, [qv, URIRef("http://example.org/x")]) is None
        assert preferred_measurement(g, [Literal("a"), Literal("b")]) is None
        assert preferred_measurement(g, []) is None


# ============================================================================
# Value roles: read with the value, ranked by the property's read order
# ============================================================================

_ROLE_DYN = Namespace("https://dynamat.utep.edu/ontology#")

_ROLE_TBOX = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:hasStrikerVelocity dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:MeasuredValue dyn:SpecifiedValue ) .
dyn:hasWaveSpeed dyn:hasValueRole dyn:MeasuredValue ;
    dyn:hasValueRoleOrder ( dyn:DeterminedValue dyn:MeasuredValue dyn:SpecifiedValue ) .
"""


def _role_graph() -> Graph:
    g = Graph()
    g.parse(data=_ROLE_TBOX, format="turtle")
    return g


class TestRoleRead:

    def test_typed_point_value(self):
        g = Graph()
        b = _sourced_qv(g, 13.8, None)
        g.add((b, RDF.type, _ROLE_DYN.DeterminedValue))
        assert extract_quantity_value_dict(g, b)["role"] == "Determined"

    def test_untyped_value_has_no_role_key(self):
        g = Graph()
        assert "role" not in extract_quantity_value_dict(g, _sourced_qv(g, 1.0, "Computed"))

    def test_role_dropped_with_provenance(self):
        g = Graph()
        b = _sourced_qv(g, 13.8, None)
        g.add((b, RDF.type, _ROLE_DYN.MeasuredValue))
        assert "role" not in extract_quantity_value_dict(g, b, include_provenance=False)

    def test_corridor(self):
        g = Graph()
        b = BNode()
        g.add((b, RDF.type, _ROLE_DYN.BoundsQuantityValue))
        g.add((b, RDF.type, _ROLE_DYN.SpecifiedValue))
        g.add((b, _QUDT_NS.lowerBound, Literal(1.0)))
        g.add((b, _QUDT_NS.upperBound, Literal(2.0)))
        assert extract_bounds_dict(g, b)["role"] == "Specified"
        assert "role" not in extract_measurement_dict(g, b, include_provenance=False)


class TestPreferredMeasurementByRole:

    def test_role_order_before_source(self):
        """The pulse's striker velocity is read before the laser gate's,
        although "User" outranks "Computed" by source."""
        g = _role_graph()
        gate = _sourced_qv(g, 12.0, "User")          # written before roles: Measured
        pulse = _sourced_qv(g, 13.8, "Computed")     # Determined by its source
        prop = _ROLE_DYN.hasStrikerVelocity
        assert preferred_measurement(g, [gate, pulse], prop) == pulse
        assert preferred_measurement(g, [gate, pulse]) == gate   # no property: by source

    def test_typed_role_wins_over_source(self):
        g = _role_graph()
        gate = _sourced_qv(g, 12.0, "User")
        typed = _sourced_qv(g, 13.8, "User")
        g.add((typed, RDF.type, _ROLE_DYN.DeterminedValue))
        assert preferred_measurement(g, [gate, typed], _ROLE_DYN.hasStrikerVelocity) == typed

    def test_consensus_demoted_when_not_preferred(self, monkeypatch):
        from dynamat.config import config
        g = _role_graph()
        lit = _sourced_qv(g, 4953.321, "Literature")
        con = _sourced_qv(g, 4941.5, "Consensus")
        prop = _ROLE_DYN.hasWaveSpeed
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", True)
        assert preferred_measurement(g, [lit, con], prop) == con
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", False)
        assert preferred_measurement(g, [lit, con], prop) == lit
