"""Tests for :mod:`dynamat.ontology.card_digest`.

The checksum of a card's values: it follows the values a run or a
simulation takes from the card, and nothing else in the card's file.  The
text it hashes is pinned here as the ontology specifies it on
``dyn:SHA256_ValueDigest``.
"""

from __future__ import annotations

import hashlib

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.ontology import card_digest as CD
from dynamat.ontology import payload_checksum as PC
from dynamat.ontology.payload_checksum import DYN

QUDT = Namespace("http://qudt.org/schema/qudt/")
CARD = DYN.JCPINN_SS316_001_CalibCard
BOUNDS = DYN.SS316_JCBounds_001


def _value(graph: Graph, subject: URIRef, prop: str, **fields: float) -> BNode:
    """Hang a value node with *fields* (numericValue, lowerBound, ...) off *subject*."""
    node = BNode()
    graph.add((subject, DYN[prop], node))
    graph.add((node, RDF.type, QUDT.QuantityValue))
    for field, number in fields.items():
        graph.add((node, QUDT[field], Literal(number, datatype=XSD.double)))
    return node


def _card(A: float = 574.5, rate: float = 1700.0) -> Graph:
    """A small parameter card: A and n, the reference rate, and what is left out."""
    graph = Graph()
    graph.add((CARD, RDF.type, DYN.JCParameterCard))
    a_node = _value(graph, CARD, "hasJCYieldStrength", numericValue=A)
    graph.add((a_node, QUDT.standardUncertainty, Literal(3.0, datatype=XSD.double)))
    _value(graph, CARD, "hasJCHardeningExponent", numericValue=0.28)
    _value(graph, CARD, "hasReferenceStrainRate", numericValue=rate)
    graph.add((CARD, DYN.hasCreatedDate, Literal("2026-12-22T10:00:00", datatype=XSD.dateTime)))
    graph.add((CARD, DYN.hasRMSE, Literal(12.5, datatype=XSD.double)))
    return graph


class TestText:
    def test_as_the_ontology_specifies(self):
        assert CD.card_values_text(_card(), CARD) == (
            "dynamat card values 1\n"
            "hasJCHardeningExponent numericValue 0.28000000000000003\n"
            "hasJCYieldStrength numericValue 574.5\n"
            "hasReferenceStrainRate numericValue 1700\n"
        )

    def test_digest_is_the_sha256_of_the_text(self):
        text = CD.card_values_text(_card(), CARD)
        assert CD.card_value_digest(_card(), CARD) == hashlib.sha256(text.encode()).hexdigest()

    def test_a_bounds_corridor(self):
        graph = Graph()
        _value(graph, BOUNDS, "hasStrainRateCoefficient", lowerBound=0.005, upperBound=0.03)
        _value(graph, BOUNDS, "hasDerivationStrainRange", lowerBound=0.015, upperBound=0.14)
        assert CD.card_values_text(graph, BOUNDS).splitlines()[1:] == [
            "hasStrainRateCoefficient lowerBound 0.0050000000000000001",
            "hasStrainRateCoefficient upperBound 0.029999999999999999",
        ]

    def test_a_za_card(self):
        graph = Graph()
        _value(graph, CARD, "hasZA_C2", numericValue=1000.0)
        assert CD.card_values_text(graph, CARD).splitlines()[1:] == ["hasZA_C2 numericValue 1000"]

    def test_a_card_without_values(self):
        graph = Graph()
        graph.add((CARD, RDF.type, DYN.JCParameterCard))
        assert CD.card_values_text(graph, CARD) is None
        assert CD.stamp_card_digest(graph, CARD) is None
        assert (CARD, DYN.hasChecksum, None) not in graph


class TestWhatChangesIt:
    def test_a_parameter(self):
        assert CD.card_value_digest(_card(A=575.0), CARD) != CD.card_value_digest(_card(), CARD)

    def test_the_reference_strain_rate(self):
        assert CD.card_value_digest(_card(rate=1.0), CARD) != CD.card_value_digest(_card(), CARD)

    def test_not_the_rest_of_the_file(self):
        """Uncertainties, scores, stamps and number formatting leave it alone."""
        before = CD.card_value_digest(_card(), CARD)
        graph = _card()
        graph.set((CARD, DYN.hasRMSE, Literal(99.0, datatype=XSD.double)))
        graph.set((CARD, DYN.hasCreatedDate, Literal("2027-01-01T00:00:00", datatype=XSD.dateTime)))
        for node in graph.objects(CARD, DYN.hasJCYieldStrength):
            graph.set((node, QUDT.standardUncertainty, Literal(9.0, datatype=XSD.double)))
        assert CD.card_value_digest(graph, CARD) == before
        text = graph.serialize(format="turtle")
        assert "5.745e+02" in text
        rewritten = Graph().parse(data=text.replace("5.745e+02", '"574.500"^^xsd:double'),
                                  format="turtle")
        assert CD.card_value_digest(rewritten, CARD) == before

    def test_only_the_card_itself(self):
        """A card in a larger graph (the catalog): another card's values are not its own."""
        graph = _card()
        _value(graph, BOUNDS, "hasJCYieldStrength", lowerBound=1.0, upperBound=2.0)
        assert CD.card_value_digest(graph, CARD) == CD.card_value_digest(_card(), CARD)


class TestStamp:
    def test_on_the_card_as_a_value_digest(self):
        graph = _card()
        digest = CD.stamp_card_digest(graph, CARD)
        assert PC.read_checksums(graph, CARD, PC.VALUE_DIGEST) == {digest}
        assert PC.read_checksums(graph, CARD) == frozenset()

    def test_its_own_checksum_is_not_a_value(self):
        graph = _card()
        first = CD.stamp_card_digest(graph, CARD)
        assert CD.stamp_card_digest(graph, CARD) == first

    @pytest.mark.parametrize("card", [str(CARD), CARD])
    def test_a_card_by_string_or_uri(self, card):
        assert CD.card_value_digest(_card(), card) == CD.card_value_digest(_card(), CARD)
