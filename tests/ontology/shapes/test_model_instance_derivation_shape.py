"""SHACL tests for the batch-re-rooting P1 changes in specimen_model_shapes.ttl.

Pins the 2026-06-11 P1 ontology edits for the per-batch mesh-model
migration (see the batch-mesh-models-migration memory):

- ``ModelInstanceShape`` no longer hard-requires
  ``wasDerivedFromSpecimen``.  A ModelInstance is now rooted at EITHER a
  specimen (per-specimen override) OR a batch (default batch-scoped
  variant), enforced by an ``sh:or`` over
  ``{wasDerivedFromSpecimen, hasModelBatch}`` — exactly-one-or-more, each
  at most one.
- ``SpecimenBatchIDHasModelShape`` dropped its ``sh:maxCount 1`` on
  ``dyn:hasModel`` — a batch now carries one manufacturing model plus N
  FEA mesh variants.

Tests run ``pyshacl`` against a minimal in-memory data graph; the shapes
graph is ``specimen_model_shapes.ttl`` + ``qudt_shapes.ttl`` (the latter
supplies ``dyn:QuantityValueShape``, referenced by the geometry fields).
Loading only these two files isolates the ModelInstance / batch-hasModel
shapes from unrelated batch-metadata shapes defined elsewhere.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")

_SHAPES_DIR = (
    Path(__file__).resolve().parents[3]
    / "src" / "dynamat" / "ontology" / "shapes"
)


@pytest.fixture(scope="module")
def shapes_graph():
    """ModelInstance + batch-hasModel shapes plus the QV shape they depend on."""
    g = Graph()
    g.parse(str(_SHAPES_DIR / "specimen_model_shapes.ttl"), format="turtle")
    g.parse(str(_SHAPES_DIR / "qudt_shapes.ttl"), format="turtle")
    return g


def _validate(data_graph: Graph, shapes_graph: Graph) -> bool:
    from pyshacl import validate
    conforms, _, _ = validate(
        data_graph=data_graph, shacl_graph=shapes_graph,
        inference=None, advanced=True,
    )
    return conforms


def _qv(g: Graph, value: float) -> BNode:
    """A length QuantityValue BNode satisfying dyn:QuantityValueShape."""
    bn = BNode()
    g.add((bn, RDF.type, QUDT.QuantityValue))
    g.add((bn, QUDT.numericValue, Literal(value, datatype=XSD.double)))
    g.add((bn, QUDT.unit, UNIT.MilliM))
    g.add((bn, QUDT.hasQuantityKind, QKDV.Length))
    return bn


def _model_instance(
    name: str,
    *,
    specimen: URIRef | None = None,
    batch: URIRef | None = None,
) -> Graph:
    """A ModelInstance with every required geometry field, varying derivation."""
    g = Graph()
    s = DYN[name]
    g.add((s, RDF.type, DYN.ModelInstance))
    g.add((s, DYN.usedDesign, DYN.GyrTest_001))
    for axis in ("X", "Y", "Z"):
        g.add((s, DYN[f"hasModelSize{axis}"], _qv(g, 6.34)))
    shape = DYN.CylindricalShape
    g.add((shape, RDF.type, DYN.Shape))  # satisfies sh:class dyn:Shape
    g.add((s, DYN.hasModelShape, shape))
    g.add((s, DYN.hasVoxelSize, _qv(g, 0.1)))
    if specimen is not None:
        g.add((s, DYN.wasDerivedFromSpecimen, specimen))
    if batch is not None:
        g.add((s, DYN.hasModelBatch, batch))
    return g


class TestDerivationSource:
    """ModelInstance must be rooted at exactly one of specimen | batch."""

    def test_specimen_derived_conforms(self, shapes_graph):
        # Per-specimen override path — the pre-migration shape.
        data = _model_instance("ms_spec", specimen=DYN.DYNML_SS316A356_0001)
        assert _validate(data, shapes_graph) is True

    def test_batch_derived_conforms(self, shapes_graph):
        # Default batch-scoped variant path — the P1 addition.
        data = _model_instance("ms_batch", batch=DYN.BATCH_SS316_A356_2025_01)
        assert _validate(data, shapes_graph) is True

    def test_no_derivation_source_violates(self, shapes_graph):
        # sh:or fires — a provenance-less model is rejected.
        data = _model_instance("ms_orphan")
        assert _validate(data, shapes_graph) is False

    def test_both_sources_conforms(self, shapes_graph):
        # sh:or is at-least-one; carrying both is permitted (not xone).
        data = _model_instance(
            "ms_both",
            specimen=DYN.DYNML_SS316A356_0001,
            batch=DYN.BATCH_SS316_A356_2025_01,
        )
        assert _validate(data, shapes_graph) is True


class TestBatchHasModelCardinality:
    """SpecimenBatchID carries one manufacturing model + N FEA variants."""

    def _batch(self, name: str, *models: URIRef) -> Graph:
        g = Graph()
        b = DYN[name]
        g.add((b, RDF.type, DYN.SpecimenBatchID))
        for m in models:
            g.add((b, DYN.hasModel, m))
        return g

    def test_single_model_conforms(self, shapes_graph):
        data = self._batch("batch_one", DYN.Model_A)
        assert _validate(data, shapes_graph) is True

    def test_multiple_models_conform(self, shapes_graph):
        # The P1 change: was sh:maxCount 1, now unbounded (variant sweep).
        data = self._batch(
            "batch_many", DYN.Model_Mfg, DYN.Model_V1, DYN.Model_V2, DYN.Model_V3,
        )
        assert _validate(data, shapes_graph) is True
