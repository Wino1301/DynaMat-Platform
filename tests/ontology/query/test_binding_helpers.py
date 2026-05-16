"""Unit tests for dynamat.ontology.query.binding_helpers module.

Covers the SPARQL clause + initBindings co-minting helpers used by the
SPARQL hardening pass. Validates the fresh-variable counter, the
plain-vs-typed Literal distinction, predicate formatting (absolute vs
prefixed), and each filter_* clause shape.
"""

from datetime import date

import pytest
from rdflib import Literal, URIRef
from rdflib.namespace import XSD

from dynamat.ontology.query import binding_helpers as bh


# Cross-cutting helpers ------------------------------------------------------


class TestNextVar:
    def test_counter_starts_at_zero(self):
        b = {}
        name = bh._next_var(b)
        assert name == "_b0"
        assert b["_n"] == 1

    def test_counter_increments(self):
        b = {}
        names = [bh._next_var(b) for _ in range(3)]
        assert names == ["_b0", "_b1", "_b2"]
        assert b["_n"] == 3

    def test_counter_persists_across_helpers(self):
        b = {}
        bh.bind_uri(b, "http://example.org/x")
        bh.bind_literal(b, "y")
        assert b["_n"] == 2


class TestFormatPredicate:
    def test_absolute_http(self):
        assert bh._format_predicate("http://example.org/p") == "<http://example.org/p>"

    def test_absolute_https(self):
        assert bh._format_predicate("https://example.org/p") == "<https://example.org/p>"

    def test_absolute_urn(self):
        assert bh._format_predicate("urn:foo:bar") == "<urn:foo:bar>"

    def test_prefixed_passthrough(self):
        assert bh._format_predicate("dyn:hasShape") == "dyn:hasShape"

    def test_qname_with_colon_only(self):
        assert bh._format_predicate("rdf:type") == "rdf:type"


# bind_uri -------------------------------------------------------------------


class TestBindUri:
    def test_returns_question_mark_ref(self):
        b = {}
        ref = bh.bind_uri(b, "http://example.org/x")
        assert ref == "?_b0"

    def test_registers_uriref(self):
        b = {}
        bh.bind_uri(b, "http://example.org/x")
        assert b["_b0"] == URIRef("http://example.org/x")
        assert isinstance(b["_b0"], URIRef)

    def test_accepts_uriref_input(self):
        b = {}
        bh.bind_uri(b, URIRef("http://example.org/x"))
        assert b["_b0"] == URIRef("http://example.org/x")

    def test_multiple_uris_get_fresh_names(self):
        b = {}
        r1 = bh.bind_uri(b, "http://example.org/a")
        r2 = bh.bind_uri(b, "http://example.org/b")
        assert r1 == "?_b0"
        assert r2 == "?_b1"
        assert b["_b0"] != b["_b1"]


# bind_literal ---------------------------------------------------------------


class TestBindLiteral:
    def test_default_is_plain_literal(self):
        """Default datatype=None must produce a plain literal, not xsd:string."""
        b = {}
        bh.bind_literal(b, "A356")
        lit = b["_b0"]
        assert isinstance(lit, Literal)
        assert lit.datatype is None

    def test_plain_literal_not_equal_to_xsd_string(self):
        """The contract that motivates the plain default — rdflib treats
        Literal('X') and Literal('X', datatype=XSD.string) as unequal."""
        plain = Literal("A356")
        typed = Literal("A356", datatype=XSD.string)
        assert plain != typed

    def test_explicit_xsd_string(self):
        b = {}
        bh.bind_literal(b, "A356", datatype=XSD.string)
        assert b["_b0"].datatype == XSD.string

    def test_xsd_date(self):
        b = {}
        bh.bind_literal(b, "2026-05-15", datatype=XSD.date)
        assert b["_b0"].datatype == XSD.date

    def test_int_payload(self):
        b = {}
        bh.bind_literal(b, 42)
        assert b["_b0"] == Literal(42)


# filter_uri -----------------------------------------------------------------


class TestFilterUri:
    def test_emits_clause_and_binding(self):
        clauses, bindings = [], {}
        bh.filter_uri(clauses, bindings, "?spec", "dyn:hasMaterial", "http://example.org/A356")
        assert clauses == ["?spec dyn:hasMaterial ?_b0"]
        assert bindings["_b0"] == URIRef("http://example.org/A356")

    def test_absolute_predicate_wrapped_in_angles(self):
        clauses, bindings = [], {}
        bh.filter_uri(clauses, bindings, "?spec", "http://example.org/p", "http://example.org/o")
        assert clauses == ["?spec <http://example.org/p> ?_b0"]


# filter_literal -------------------------------------------------------------


class TestFilterLiteral:
    def test_default_plain_literal(self):
        clauses, bindings = [], {}
        bh.filter_literal(clauses, bindings, "?m", "dyn:hasMaterialName", "A356")
        assert clauses == ["?m dyn:hasMaterialName ?_b0"]
        assert bindings["_b0"].datatype is None
        assert str(bindings["_b0"]) == "A356"

    def test_explicit_datatype(self):
        clauses, bindings = [], {}
        bh.filter_literal(
            clauses, bindings, "?m", "dyn:hasMaterialName", "A356",
            datatype=XSD.string,
        )
        assert bindings["_b0"].datatype == XSD.string


# filter_literal_path --------------------------------------------------------


class TestFilterLiteralPath:
    def test_path_emitted_verbatim(self):
        clauses, bindings = [], {}
        bh.filter_literal_path(
            clauses, bindings, "?spec",
            "dyn:hasMaterial/dyn:hasMaterialName", "A356",
        )
        assert clauses == ["?spec dyn:hasMaterial/dyn:hasMaterialName ?_b0"]
        assert bindings["_b0"] == Literal("A356")

    def test_datatype_passthrough(self):
        clauses, bindings = [], {}
        bh.filter_literal_path(
            clauses, bindings, "?s", "a/b", "x", datatype=XSD.string,
        )
        assert bindings["_b0"].datatype == XSD.string


# filter_literal_path_str ----------------------------------------------------


class TestFilterLiteralPathStr:
    def test_clause_shape(self):
        """Free var + bound var, STR coercion on the free var."""
        clauses, bindings = [], {}
        bh.filter_literal_path_str(
            clauses, bindings, "?spec",
            "dyn:hasMaterial/dyn:hasMaterialName", "A356",
        )
        assert clauses == [
            "?spec dyn:hasMaterial/dyn:hasMaterialName ?_b0 . "
            "FILTER(STR(?_b0) = ?_b1)"
        ]

    def test_free_var_has_no_binding(self):
        """The first slot is a *free* SPARQL variable — counter bumped, no entry added."""
        clauses, bindings = [], {}
        bh.filter_literal_path_str(
            clauses, bindings, "?s", "a/b", "X",
        )
        # _b0 is the free var (not bound); _b1 holds the literal.
        assert "_b0" not in bindings
        assert bindings["_b1"] == Literal("X")
        assert bindings["_n"] == 2

    def test_bound_value_is_plain_literal(self):
        clauses, bindings = [], {}
        bh.filter_literal_path_str(clauses, bindings, "?s", "a/b", "X")
        assert bindings["_b1"].datatype is None


# filter_date ----------------------------------------------------------------


class TestFilterDate:
    def test_default_op_and_var(self):
        clauses, bindings = [], {}
        bh.filter_date(clauses, bindings, "?test", "dyn:hasTestDate", "2026-01-01")
        assert clauses == [
            "?test dyn:hasTestDate ?filterDate . "
            "FILTER(?filterDate >= ?_b0)"
        ]
        assert bindings["_b0"].datatype == XSD.date

    def test_custom_op(self):
        clauses, bindings = [], {}
        bh.filter_date(
            clauses, bindings, "?test", "dyn:hasTestDate", "2026-12-31",
            op="<=",
        )
        assert "FILTER(?filterDate <= ?_b0)" in clauses[0]

    def test_custom_date_var(self):
        clauses, bindings = [], {}
        bh.filter_date(
            clauses, bindings, "?test", "dyn:hasTestDate", "2026-01-01",
            date_var="?d",
        )
        assert clauses == [
            "?test dyn:hasTestDate ?d . FILTER(?d >= ?_b0)"
        ]

    def test_range_uses_shared_date_var(self):
        """Two calls with the same date_var produce a dup BGP — SPARQL treats
        duplicated BGPs as a single triple, so dual-filter semantics hold."""
        clauses, bindings = [], {}
        bh.filter_date(clauses, bindings, "?t", "dyn:d", "2026-01-01", op=">=", date_var="?d")
        bh.filter_date(clauses, bindings, "?t", "dyn:d", "2026-12-31", op="<=", date_var="?d")
        assert len(clauses) == 2
        assert "FILTER(?d >= ?_b0)" in clauses[0]
        assert "FILTER(?d <= ?_b1)" in clauses[1]

    def test_absolute_predicate_wrapped(self):
        clauses, bindings = [], {}
        bh.filter_date(
            clauses, bindings, "?t", "http://example.org/when", "2026-01-01",
        )
        assert clauses[0].startswith("?t <http://example.org/when> ")


# filter_contains ------------------------------------------------------------


class TestFilterContains:
    def test_clause_shape(self):
        clauses, bindings = [], {}
        bh.filter_contains(clauses, bindings, "?colName", "incident")
        assert clauses == ["FILTER(CONTAINS(STR(?colName), ?_b0))"]
        assert bindings["_b0"] == Literal("incident")

    def test_substring_is_plain_literal(self):
        clauses, bindings = [], {}
        bh.filter_contains(clauses, bindings, "?x", "foo")
        assert bindings["_b0"].datatype is None


# finalize -------------------------------------------------------------------


class TestFinalize:
    def test_strips_counter_key(self):
        b = {"_n": 5, "_b0": URIRef("http://x"), "_b1": Literal("y")}
        out = bh.finalize(b)
        assert "_n" not in out
        assert out["_b0"] == URIRef("http://x")
        assert out["_b1"] == Literal("y")

    def test_returns_new_dict(self):
        b = {"_n": 1, "_b0": Literal("x")}
        out = bh.finalize(b)
        assert out is not b
        assert "_n" in b  # original untouched

    def test_empty_bindings(self):
        assert bh.finalize({}) == {}

    def test_counter_only(self):
        assert bh.finalize({"_n": 0}) == {}


# End-to-end -----------------------------------------------------------------


class TestIntegration:
    def test_realistic_filter_assembly(self):
        """Mirror the domain_queries usage pattern: build a clause list and
        bindings dict together, then finalize for execute_query."""
        clauses, bindings = [], {}

        bh.filter_uri(
            clauses, bindings, "?spec", "dyn:hasMaterial",
            "http://example.org/Al6061",
        )
        bh.filter_literal_path(
            clauses, bindings, "?spec",
            "dyn:hasMaterial/dyn:hasMaterialName", "Al6061-T6",
        )
        bh.filter_date(
            clauses, bindings, "?test", "dyn:hasTestDate", "2026-01-01",
        )

        final = bh.finalize(bindings)

        assert len(clauses) == 3
        # Three values bound across the three filters; counter stripped.
        assert set(final.keys()) == {"_b0", "_b1", "_b2"}
        assert final["_b0"] == URIRef("http://example.org/Al6061")
        assert final["_b1"] == Literal("Al6061-T6")
        assert final["_b2"].datatype == XSD.date

    def test_bindings_safe_for_execute_query(self):
        """initBindings keys must be plain strings without leading '?', and
        values must be rdflib terms. Verify finalize honours that contract."""
        clauses, bindings = [], {}
        bh.filter_uri(clauses, bindings, "?s", "dyn:p", "http://x")
        final = bh.finalize(bindings)
        for k, v in final.items():
            assert not k.startswith("?")
            assert isinstance(v, (URIRef, Literal))
