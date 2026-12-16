"""Cross-reader equivalence for measurement BNodes.

Every reader that turns a ``qudt:QuantityValue`` point value or a
``dyn:BoundsQuantityValue`` (``qudt:lowerBound`` / ``qudt:upperBound``)
corridor into a
``QuantityValueDict`` delegates to
:mod:`dynamat.ontology.query.quantity_helpers`.  Before the 2026-09-25
convergence pass the loop existed in five copies plus a SPARQL variant,
and they had drifted (the SHPB loader dropped the pattern tag and the
provenance, the index path tagged corridors ``'bounds_quantity_value'``).
This suite parses one TTL fixture and asserts every reader returns the
same dict for the same node.

Validates that:
- ``InstanceQueryBuilder.load_full_instance_data`` (A),
  ``IndividualWriter.read_individual_data`` (B),
  ``TestTTLLoader._python_value`` (C) and the shared
  ``extract_measurement_dict`` return equal dicts for a point value with
  uncertainty and full provenance; A, B and the shared reader also agree
  on a dimensioned corridor typed ``dyn:BoundsQuantityValue`` (what the
  writers emit).  C has no corridor branch (SHPB TTLs carry no bounds).
- An untyped legacy corridor (``qudt:lowerBound`` and no ``rdf:type``,
  written before the class existed) reads through A, B, F and the
  shared reader to the same dict as the typed one.
- ``OntologyManager.get_individual_property_values`` (F) returns the
  shared reader's ``include_provenance=False`` dict for the point value
  and the same corridor dicts.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
from rdflib import Graph, URIRef

from dynamat.gui.parsers.individual_writer import IndividualWriter
from dynamat.mechanical.shpb.io.ttl_loader import TestTTLLoader
from dynamat.ontology import InstanceQueryBuilder, OntologyManager
from dynamat.ontology.query.quantity_helpers import extract_measurement_dict

DYN = "https://dynamat.utep.edu/ontology#"
SPECIMEN_CLASS = DYN + "Specimen"
SUBJECT = DYN + "SPN_EQ"
POINT = DYN + "hasOriginalLength"
CORRIDOR = DYN + "hasMassRange"
LEGACY_CORRIDOR = DYN + "hasLegacyMassRange"

_FIXTURE = dedent("""\
    @prefix dyn: <https://dynamat.utep.edu/ontology#> .
    @prefix qudt: <http://qudt.org/schema/qudt/> .
    @prefix unit: <http://qudt.org/vocab/unit/> .
    @prefix quantitykind: <http://qudt.org/vocab/quantitykind/> .
    @prefix dc: <http://purl.org/dc/terms/> .
    @prefix prov: <http://www.w3.org/ns/prov#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

    dyn:SPN_EQ a dyn:Specimen ;
        dyn:hasOriginalLength [
            a qudt:QuantityValue ;
            qudt:numericValue "6.35"^^xsd:double ;
            qudt:unit unit:MilliM ;
            qudt:hasQuantityKind quantitykind:Length ;
            qudt:standardUncertainty "0.01"^^xsd:double ;
            dc:source "Measurement"^^xsd:string ;
            prov:wasGeneratedBy dyn:TEST_EQ_001 ;
            dc:bibliographicCitation "Doe et al. 2020"^^xsd:string ;
            dc:contributor dyn:User_ecazares ;
            dc:created "2026-09-25"^^xsd:date
        ] ;
        dyn:hasMassRange [
            a dyn:BoundsQuantityValue ;
            qudt:lowerBound "1.0"^^xsd:double ;
            qudt:upperBound "5.0"^^xsd:double ;
            qudt:unit unit:KiloGM ;
            qudt:hasQuantityKind quantitykind:Mass
        ] ;
        dyn:hasLegacyMassRange [
            qudt:lowerBound "1.0"^^xsd:double ;
            qudt:upperBound "5.0"^^xsd:double ;
            qudt:unit unit:KiloGM ;
            qudt:hasQuantityKind quantitykind:Mass
        ] .
    """)

_EXPECTED_POINT = {
    "pattern": "quantity_value",
    "value": 6.35,
    "unit": "http://qudt.org/vocab/unit/MilliM",
    "quantity_kind": "http://qudt.org/vocab/quantitykind/Length",
    "uncertainty": 0.01,
    "source": "Measurement",
    "activity": DYN + "TEST_EQ_001",
    "citation": "Doe et al. 2020",
    "contributor": DYN + "User_ecazares",
    "created": date(2026, 9, 25),
}
_EXPECTED_CORRIDOR = {
    "pattern": "bounds",
    "lower_bound": 1.0,
    "upper_bound": 5.0,
    "unit": "http://qudt.org/vocab/unit/KiloGM",
    "quantity_kind": "http://qudt.org/vocab/quantitykind/Mass",
}
_PROVENANCE_KEYS = {"source", "activity", "citation", "contributor", "created"}


@pytest.fixture
def fixture_ttl(tmp_path: Path) -> Path:
    folder = tmp_path / "specimens" / "SPN-EQ"
    folder.mkdir(parents=True)
    path = folder / "SPN-EQ_specimen.ttl"
    path.write_text(_FIXTURE, encoding="utf-8")
    return path


@pytest.fixture
def graph(fixture_ttl: Path) -> Graph:
    return Graph().parse(fixture_ttl, format="turtle")


def _object(graph: Graph, predicate: str):
    return graph.value(URIRef(SUBJECT), URIRef(predicate))


def _shared(graph: Graph, predicate: str, **kwargs):
    return extract_measurement_dict(graph, _object(graph, predicate), **kwargs)


class TestSharedReaderBaseline:

    def test_point_value(self, graph):
        assert _shared(graph, POINT) == _EXPECTED_POINT

    def test_corridor(self, graph):
        assert _shared(graph, CORRIDOR) == _EXPECTED_CORRIDOR

    def test_untyped_legacy_corridor(self, graph):
        assert _shared(graph, LEGACY_CORRIDOR) == _EXPECTED_CORRIDOR


class TestReadersAgree:

    def test_instance_query_builder(self, fixture_ttl, graph):
        builder = InstanceQueryBuilder()
        builder.scan_and_index(fixture_ttl.parent.parent, SPECIMEN_CLASS, "*_specimen.ttl", recursive=True)
        data = builder.load_full_instance_data(SUBJECT)
        assert data[POINT] == _shared(graph, POINT)
        assert data[CORRIDOR] == _shared(graph, CORRIDOR)
        assert data[LEGACY_CORRIDOR] == _shared(graph, CORRIDOR)

    def test_individual_writer(self, graph):
        writer = IndividualWriter(SimpleNamespace(graph=graph, namespace_manager=None))
        data = writer.read_individual_data(SUBJECT)
        assert data[POINT] == _shared(graph, POINT)
        assert data[CORRIDOR] == _shared(graph, CORRIDOR)
        assert data[LEGACY_CORRIDOR] == _shared(graph, CORRIDOR)

    def test_shpb_ttl_loader(self, graph):
        # Point values only: TestTTLLoader._python_value has no corridor
        # branch (SHPB test TTLs carry no bounds), so C is not compared
        # on the corridor fixtures.
        loader = TestTTLLoader(qudt_manager=None, ontology_graph=Graph())
        loader._graph = graph
        assert loader._python_value(_object(graph, POINT)) == _shared(graph, POINT)

    def test_ontology_manager_population_path(self, graph):
        stub = SimpleNamespace(graph=graph)
        values = OntologyManager.get_individual_property_values(
            stub, SUBJECT, [POINT, CORRIDOR, LEGACY_CORRIDOR],
        )
        point = values[POINT]
        assert point == _shared(graph, POINT, include_provenance=False)
        assert not (_PROVENANCE_KEYS & set(point))
        assert values[CORRIDOR] == _shared(graph, CORRIDOR)
        assert values[LEGACY_CORRIDOR] == _shared(graph, CORRIDOR)
