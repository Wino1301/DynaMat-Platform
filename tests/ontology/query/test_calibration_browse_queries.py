"""Tests for dynamat.ontology.query.calibration_browse_queries.

Covers the P6b read-side model resolution: a parameter-card graph is
mapped to the constitutive model it was written with, so the browse query
(and the FEA resolver downstream) read the right parameter set.

Validates that:
- ``_resolve_card_model`` returns Johnson-Cook when the card carries the
  JC yield predicate (or no ZA predicate at all).
- A card carrying ``dyn:hasZAYieldStrength`` resolves to a Zerilli-Armstrong
  variant — FCC when ``dyn:hasZA_C6`` is absent, BCC when present (the
  card RDF class alone does not distinguish the variant).
"""

from __future__ import annotations

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.ontology.query.calibration_browse_queries import _resolve_card_model

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")


def _card_with(predicates: list[str], card_type: str = "JCParameterCard") -> tuple[Graph, URIRef]:
    """Build a minimal card graph carrying a QV BNode under each predicate."""
    g = Graph()
    card = DYN["TestCard"]
    g.add((card, RDF.type, DYN[card_type]))
    for local in predicates:
        bnode = BNode()
        g.add((card, DYN[local], bnode))
        g.add((bnode, QUDT.numericValue, Literal(1.0, datatype=XSD.double)))
    return g, card


class TestResolveCardModel:

    def test_jc_card_resolves_johnson_cook(self):
        g, card = _card_with(["hasJCYieldStrength", "hasHardeningConstant"])
        assert _resolve_card_model(g, card).key == "johnson_cook"

    def test_no_param_predicates_defaults_johnson_cook(self):
        g, card = _card_with([])
        assert _resolve_card_model(g, card).key == "johnson_cook"

    def test_za_card_without_c6_resolves_fcc(self):
        g, card = _card_with(
            ["hasZAYieldStrength", "hasZA_C2", "hasZA_C5", "hasZAHardeningExponent"],
            card_type="ZAParameterCard",
        )
        assert _resolve_card_model(g, card).key == "zerilli_armstrong_fcc"

    def test_za_card_with_c6_resolves_bcc(self):
        g, card = _card_with(
            ["hasZAYieldStrength", "hasZA_C2", "hasZA_C5", "hasZA_C6",
             "hasZAHardeningExponent"],
            card_type="ZAParameterCard",
        )
        assert _resolve_card_model(g, card).key == "zerilli_armstrong_bcc"

    def test_za_ensemble_card_detected_by_predicate_not_type(self):
        # An EnsembleParameterCard carrying ZA params still resolves to ZA
        # (detection is by predicate presence, not the card RDF class).
        g, card = _card_with(
            ["hasZAYieldStrength", "hasZA_C2", "hasZAHardeningExponent"],
            card_type="EnsembleParameterCard",
        )
        assert _resolve_card_model(g, card).key == "zerilli_armstrong_fcc"
