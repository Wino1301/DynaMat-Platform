"""SHACL tests for the response end on ``dyn:AlignmentParamsShape`` (2026-12-10).

``dyn:hasResponseEndIndex`` is the operator's end of the specimen
response, an exclusive sample index on the incident segment
(``shpb_compression_shapes.ttl``).  The writers never store a 0 or a
negative (0 means "the whole segment" and is not written), so the shape
holds every stored value to a positive integer, at most one.

Validation runs the production save gate,
:func:`dynamat.gui.parsers.rdf_core.validate_graph`, on a minimal
``dyn:AlignmentParams`` node; assertions filter to the response-end
message.

Ontology Terms
--------------
- ``dyn:AlignmentParams``, ``dyn:hasResponseEndIndex``
"""

from __future__ import annotations

import pytest
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")
_MESSAGE = "Response end index must be one positive integer"


def _issues(ontology_manager, *values) -> list:
    from dynamat.gui.parsers import rdf_core

    graph = Graph()
    node = DYN._val_alignment
    graph.add((node, RDF.type, DYN.AlignmentParams))
    for value in values:
        graph.add((node, DYN.hasResponseEndIndex, value))
    result = rdf_core.validate_graph(graph, ontology_manager)
    return [i for i in result.violations if _MESSAGE in str(i.message)]


class TestResponseEndShape:
    def test_a_positive_index_passes(self, ontology_manager):
        assert _issues(ontology_manager, Literal(15000, datatype=XSD.integer)) == []

    def test_absent_passes(self, ontology_manager):
        assert _issues(ontology_manager) == []

    @pytest.mark.parametrize("value", [
        Literal(0, datatype=XSD.integer),
        Literal(-3, datatype=XSD.integer),
        Literal(12.5, datatype=XSD.double),
    ])
    def test_zero_negative_or_not_an_integer_is_a_violation(self, ontology_manager, value):
        assert len(_issues(ontology_manager, value)) == 1

    def test_two_values_are_a_violation(self, ontology_manager):
        assert _issues(ontology_manager, Literal(100, datatype=XSD.integer),
                       Literal(200, datatype=XSD.integer))
