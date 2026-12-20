"""SHACL tests for ``dyn:ModelGenerationActivityShape``: what a mesh run uses.

A run uses one design and, when there is one, one specimen batch: both
are inputs, so both are ``prov:used`` (2026-12-19; the batch was under
``prov:wasInformedBy``, which is for activities).

Ontology Terms
--------------
- ``dyn:ModelGenerationActivity``
- ``prov:used``
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pyshacl import validate
from rdflib import Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import PROV

import dynamat.ontology

DYN = Namespace("https://dynamat.utep.edu/ontology#")
_ONTOLOGY = Path(dynamat.ontology.__file__).parent


@pytest.fixture(scope="module")
def shapes() -> Graph:
    """The mesh run's shape alone: its file and duration shapes are tested elsewhere."""
    graph = Graph().parse(_ONTOLOGY / "shapes" / "lattice_generation_activity_shapes.ttl")
    graph.parse(_ONTOLOGY / "shapes" / "qudt_shapes.ttl")
    return graph


@pytest.mark.parametrize("used, conforms", [
    (["GyrTest_001"], True),
    (["GyrTest_001", "BATCH_X"], True),
    ([], False),
    (["GyrTest_001", "BATCH_X", "BATCH_Y"], False),
])
def test_design_and_batch(shapes, used, conforms):
    run, file = DYN.BATCH_X_ModelGen_001, DYN.BATCH_X_ModelGen_001_KFile
    graph = Graph()
    graph.add((run, RDF.type, DYN.ModelGenerationActivity))
    graph.add((run, PROV.generated, DYN.BATCH_X_Model_001))
    graph.add((run, DYN.hasAnalysisFile, file))
    graph.add((file, RDF.type, DYN.AnalysisFile))
    graph.add((file, DYN.hasFilePath, Literal("model.k")))
    for name in used:
        graph.add((run, PROV.used, URIRef(DYN[name])))
    assert validate(graph, shacl_graph=shapes, inference=None, advanced=True)[0] is conforms
