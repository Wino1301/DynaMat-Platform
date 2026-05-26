"""SHACL tests for the BatchInheritanceConstraint in specimen_shapes.ttl.

The shape is the belt-and-suspenders complement to the Python
strip-on-write contract in
``dynamat.ontology.query.batch_inheritance.strip_batch_owned_for_export``:
when a specimen carries ``dyn:hasSpecimenBatchID`` it must not also
duplicate any of the eight batch-owned predicates directly.  The form
widget's save flow strips them automatically; hand-authored TTL,
migration tools, and any future non-GUI writer that skips the strip
helper are caught here.

Tests build minimal in-memory data graphs (no full ontology load) and
run pyshacl against ``specimen_shapes.ttl`` directly, mirroring
``test_phase_description_shape.py``.

Validates that:
- Specimen with batch link and no batch-owned predicates conforms.
- Specimen with no batch link and one batch-owned predicate conforms
  (the constraint only fires when the link is set — pre-strip
  specimens without a batch link stay legal).
- Specimen with batch link AND each of the eight batch-owned
  predicates individually violates.
- ``hasMaterial`` is NOT in the constraint set: a specimen with batch
  link + hasMaterial conforms.  Asymmetry mirrors
  ``BATCH_OWNED_PREDICATE_LOCALS`` (8 entries; populate list in
  ``gui:specimen_c002`` is 9 — material is populated for UX but
  lives on the specimen instance per ``sh:minCount 1``).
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


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="module")
def shapes_graph():
    """Load specimen_shapes.ttl as the SHACL shapes graph."""
    path = (
        Path(__file__).resolve().parents[3]
        / "src" / "dynamat" / "ontology" / "shapes" / "specimen_shapes.ttl"
    )
    g = Graph()
    g.parse(str(path), format="turtle")
    return g


def _qv_bnode(g: Graph, value: float, unit_uri: URIRef, qk_uri: URIRef) -> BNode:
    """Build a qudt:QuantityValue BNode and attach it to *g*."""
    bn = BNode()
    g.add((bn, RDF.type, QUDT.QuantityValue))
    g.add((bn, QUDT.numericValue, Literal(value, datatype=XSD.double)))
    g.add((bn, QUDT.unit, unit_uri))
    g.add((bn, QUDT.hasQuantityKind, qk_uri))
    return bn


def _specimen(
    name: str,
    *,
    batch: URIRef | None = None,
    extra: dict[URIRef, object] | None = None,
) -> Graph:
    """Minimal in-memory specimen graph.

    Carries only what the BatchInheritanceConstraint cares about plus
    the bare-minimum ``rdf:type``.  Other ``dyn:SpecimenShape`` minCount
    requirements (hasSpecimenID, hasMaterial, hasSpecimenRole, ...) are
    deliberately omitted — they would surface as additional violations
    and pollute the conformance assertions.  This test isolates one
    constraint axis at a time.
    """
    g = Graph()
    subj = DYN[name]
    g.add((subj, RDF.type, DYN.Specimen))
    if batch is not None:
        g.add((subj, DYN.hasSpecimenBatchID, batch))
    if extra:
        for pred, obj in extra.items():
            g.add((subj, pred, obj))
    return g


def _validate_batch_shape_only(data_graph: Graph, shapes_graph: Graph) -> tuple[bool, list[str]]:
    """Run pyshacl, return (conforms-w.r.t.-batch-shape, list of messages).

    The full specimen_shapes.ttl file carries many other constraints
    that would fire on the minimal data graphs used here (missing
    hasSpecimenID, missing hasMaterial, etc.).  Filter the report to
    only the BatchInheritanceConstraint so the assertions stay tight.
    """
    from pyshacl import validate
    _, report_graph, _ = validate(
        data_graph=data_graph, shacl_graph=shapes_graph,
        inference=None, advanced=True,
    )
    SH = Namespace("http://www.w3.org/ns/shacl#")
    batch_msgs: list[str] = []
    for result in report_graph.subjects(RDF.type, SH.ValidationResult):
        for src in report_graph.objects(result, SH.sourceShape):
            if src == DYN.BatchInheritanceConstraint:
                for msg in report_graph.objects(result, SH.resultMessage):
                    batch_msgs.append(str(msg))
    return (len(batch_msgs) == 0), batch_msgs


# ============================================================================
# BatchInheritanceConstraint — positive cases
# ============================================================================

class TestConformingSpecimens:
    """Cases that must NOT trip the BatchInheritanceConstraint."""

    def test_batch_link_only_no_duplicates(self, shapes_graph):
        """Canonical post-strip specimen: batch link, no manufacturing
        triples on the specimen itself."""
        data = _specimen("clean_with_batch", batch=DYN.BATCH_SS316_2025_01)
        conforms, _ = _validate_batch_shape_only(data, shapes_graph)
        assert conforms is True

    def test_no_batch_link_carries_predicate_legally(self, shapes_graph):
        """Specimen without a batch link is allowed to carry a
        manufacturing predicate directly — the constraint only fires
        when both the link AND the duplicate are present."""
        data = _specimen(
            "no_batch",
            extra={DYN.hasManufacturedDate: Literal("2025-04-02", datatype=XSD.date)},
        )
        conforms, _ = _validate_batch_shape_only(data, shapes_graph)
        assert conforms is True

    def test_batch_link_with_material_conforms(self, shapes_graph):
        """``hasMaterial`` is deliberately NOT in the batch-owned set
        (``sh:minCount 1`` on the specimen forces it to live on the
        specimen instance).  Regression guard for the populate-list ⊇
        strip-set asymmetry — see batch_inheritance.py docstring."""
        data = _specimen(
            "batch_plus_material",
            batch=DYN.BATCH_SS316_2025_01,
            extra={DYN.hasMaterial: DYN.SS316},
        )
        conforms, _ = _validate_batch_shape_only(data, shapes_graph)
        assert conforms is True


# ============================================================================
# BatchInheritanceConstraint — each batch-owned predicate violates
# ============================================================================

class TestBatchOwnedPredicateViolations:
    """A batch-linked specimen carrying any one of the eight batch-owned
    predicates directly must violate."""

    @pytest.mark.parametrize("pred_local", [
        "hasManufacturingMethod",
        "hasManufacturedDate",
        "hasBuildOrientation",
        "hasLayerThickness",
        "hasMachiningTolerance",
        "hasMoltenMetalTemperature",
        "hasMoldTemperature",
        "hasCastCoolingDuration",
    ])
    def test_single_predicate_with_batch_link_violates(
        self, shapes_graph, pred_local
    ):
        pred = URIRef(str(DYN) + pred_local)
        # Use a QV BNode for measurement predicates, a URI for object
        # properties, a date Literal for hasManufacturedDate — the
        # constraint fires on the predicate's presence, not its value
        # shape, so a placeholder Literal is enough for non-QV preds.
        if pred_local == "hasManufacturingMethod":
            obj: object = DYN.Machining
        elif pred_local == "hasBuildOrientation":
            obj = DYN.DiagonalOrientation45
        elif pred_local == "hasManufacturedDate":
            obj = Literal("2025-04-02", datatype=XSD.date)
        else:
            data_holder = Graph()
            obj = _qv_bnode(data_holder, 1.0, UNIT.MilliM, QKDV.Length)
            # Merge the QV BNode triples into the specimen graph below.
            data = _specimen(
                f"violating_{pred_local}",
                batch=DYN.BATCH_SS316_2025_01,
                extra={pred: obj},
            )
            for t in data_holder:
                data.add(t)
            conforms, msgs = _validate_batch_shape_only(data, shapes_graph)
            assert conforms is False, (
                f"Expected violation for {pred_local}, got conforming"
            )
            assert len(msgs) == 1
            return

        data = _specimen(
            f"violating_{pred_local}",
            batch=DYN.BATCH_SS316_2025_01,
            extra={pred: obj},
        )
        conforms, msgs = _validate_batch_shape_only(data, shapes_graph)
        assert conforms is False, (
            f"Expected violation for {pred_local}, got conforming"
        )
        assert len(msgs) == 1


# ============================================================================
# Predicate-set integrity vs. Python contract
# ============================================================================

class TestShapePredicateSetMatchesPython:
    """The SHACL FILTER list and ``BATCH_OWNED_PREDICATE_LOCALS`` must
    stay in lockstep.  Drift between the two means the Python strip and
    the SHACL invariant disagree on which predicates are batch-owned.
    """

    def test_shacl_filter_matches_python_set(self, shapes_graph):
        from dynamat.ontology.query.batch_inheritance import BATCH_OWNED_PREDICATE_LOCALS

        # Pull the SPARQL select string out of the shape graph and grep
        # for the dyn: prefix references.  Keeping the cross-check
        # surface-level (string match) is intentional — a structural
        # parse of the SPARQL would be brittle and the SHACL shape file
        # is small.
        SH = Namespace("http://www.w3.org/ns/shacl#")
        select_strs = list(
            shapes_graph.objects(
                predicate=SH.select,
            )
        )
        batch_select = None
        for s in select_strs:
            text = str(s)
            if "hasManufacturingMethod" in text and "hasSpecimenBatchID" in text:
                batch_select = text
                break
        assert batch_select is not None, "BatchInheritanceConstraint SELECT not found in shapes"

        for local in BATCH_OWNED_PREDICATE_LOCALS:
            assert f"dyn:{local}" in batch_select, (
                f"Python set has {local} but the SHACL FILTER list does not"
            )
