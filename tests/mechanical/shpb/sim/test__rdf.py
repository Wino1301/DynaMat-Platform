"""Tests for the shared SHPB-sim RDF read helpers.

Validates that:
- ``qv_numeric`` extracts the float through a QuantityValue BNode.
- ``qv_numeric`` returns None for an absent predicate or non-numeric value.
- ``parse_ttl`` returns a graph for valid turtle and None (logged) for
  malformed turtle.
"""
from __future__ import annotations

import pytest
from rdflib import BNode, Graph, Literal, Namespace
from rdflib.namespace import XSD

from dynamat.mechanical.shpb.sim._rdf import parse_ttl, qv_numeric

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")


class TestQvNumeric:

    def test_extracts_through_bnode(self):
        g = Graph()
        subj = DYN.Mat
        qv = BNode()
        g.add((subj, DYN.hasDensity, qv))
        g.add((qv, QUDT.numericValue, Literal(2.713, datatype=XSD.double)))
        assert qv_numeric(g, subj, DYN.hasDensity) == pytest.approx(2.713)

    def test_absent_predicate_returns_none(self):
        g = Graph()
        assert qv_numeric(g, DYN.Mat, DYN.hasDensity) is None

    def test_non_numeric_returns_none(self):
        g = Graph()
        qv = BNode()
        g.add((DYN.Mat, DYN.hasDensity, qv))
        g.add((qv, QUDT.numericValue, Literal("oops")))
        assert qv_numeric(g, DYN.Mat, DYN.hasDensity) is None


class TestParseTtl:

    def test_parses_valid_turtle(self, tmp_path):
        ttl = tmp_path / "ok.ttl"
        ttl.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:Mat a dyn:Material .\n",
            encoding="utf-8",
        )
        g = parse_ttl(ttl)
        assert g is not None
        assert (DYN.Mat, None, None) in [(s, None, None) for s, _, _ in g]

    def test_malformed_turtle_returns_none(self, tmp_path):
        ttl = tmp_path / "bad.ttl"
        ttl.write_text("this is not turtle <<<", encoding="utf-8")
        assert parse_ttl(ttl) is None
