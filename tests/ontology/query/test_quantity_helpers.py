"""Unit tests for dynamat.ontology.query.quantity_helpers.

Two pure adapters that funnel every "value source" in the platform —
``QuantityValue`` dicts, rdflib literals, ``Decimal``, numeric strings,
bare scalars — into a single coerced ``float`` (or ``None``). Tests
exercise every input shape and the strictly-positive filter on the
uncertainty side.

Validates that:
- ``extract_numeric_value`` returns the embedded float for every
  documented input shape and ``None`` for non-numeric inputs.
- ``extract_uncertainty_value`` reads ``uncertainty`` from a QV dict or
  treats the input as a bare scalar, then filters to ``> 0``.
- Edge cases (``None``, missing keys, non-numeric strings, rdflib URIRef,
  empty dict, empty string) all degrade to ``None`` rather than raising.
- ``is_bounds_bnode`` accepts only a BNode carrying ``qudt:lowerBound``
  (not a point ``qudt:QuantityValue`` BNode, URI, literal or id string).
- ``extract_bounds_dict`` reads a bounds BNode into the ``'bounds'`` dict:
  unit / quantity_kind present only when the BNode has them (a
  dimensionless corridor omits ``unit``, matching the writer; no
  duplicate unit key is emitted),
  the output round-trips through ``create_bounds_quantity_value``, and
  ``IndividualWriter`` consumes this reader rather than a private copy.
"""

from decimal import Decimal

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.ontology.query.quantity_helpers import (
    extract_bounds_dict,
    extract_numeric_value,
    extract_uncertainty_value,
    is_bounds_bnode,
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

    def test_point_quantity_value_bnode_is_not_bounds(self):
        g, b = _point_graph()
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
        """The writer emits no ``qudt:unit`` for a dimensionless corridor;
        the reader leaves the key absent rather than inventing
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

    def test_is_the_individual_writer_reader(self):
        """Single source: the catalog load-existing flow reads bounds
        through this function, not a private copy."""
        from dynamat.gui.parsers import individual_writer

        assert individual_writer.extract_bounds_dict is extract_bounds_dict
        assert not hasattr(individual_writer.IndividualWriter, "_extract_bounds")
