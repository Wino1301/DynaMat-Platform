"""Unit tests for dynamat.ontology.query.batch_inheritance.

The module is the single source of truth for the predicates owned by
``dyn:SpecimenBatchID`` and inherited by linked specimens via
``dyn:hasSpecimenBatchID``.  The writer (specimen form save) strips
these on export; the readers (InstanceQueryBuilder + SpecimenLoader)
merge them back at read time so consumers see a complete payload
without duplication on disk.

Validates that:
- ``BATCH_OWNED_PREDICATE_LOCALS`` mirrors the ``gui:populateFields``
  list on the ``gui:specimen_c002`` constraint -- both sides drift
  together or the strip/populate contract breaks.
- ``strip_batch_owned_for_export`` drops the nine batch-owned keys when
  ``dyn:hasSpecimenBatchID`` is present, is a no-op when absent, and
  handles both prefixed and full-URI key forms.
- ``merge_batch_inherited`` fills missing keys from the linked batch,
  leaves direct-on-specimen values untouched, unwraps
  ``qudt:QuantityValue`` BNodes, and degrades safely when no batch
  link / batch not in graph.
"""

from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.query.batch_inheritance import (
    BATCH_OWNED_PREDICATE_LOCALS,
    BATCH_OWNED_PREDICATE_URIS,
    merge_batch_inherited,
    strip_batch_owned_for_export,
)


DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="session")
def specimen_rules_graph() -> Graph:
    """Parse the gui_specimen_rules.ttl constraint file standalone."""
    g = Graph()
    rules_path = (
        Path(__file__).resolve().parents[3]
        / "src" / "dynamat" / "ontology" / "constraints"
        / "gui_specimen_rules.ttl"
    )
    g.parse(rules_path, format="turtle")
    return g


@pytest.fixture
def ns_manager() -> NamespaceManager:
    return NamespaceManager()


@pytest.fixture
def batch_graph() -> Graph:
    """Minimal graph carrying one SpecimenBatchID with all 9 owned predicates."""
    g = Graph()
    batch = DYN.BATCH_FIXTURE
    g.add((batch, RDF.type, DYN.SpecimenBatchID))
    g.add((batch, DYN.hasMaterial, DYN.Al6061))
    g.add((batch, DYN.hasManufacturingMethod, DYN.Casting))
    g.add((batch, DYN.hasManufacturedDate, Literal("2025-03-15", datatype=XSD.date)))
    g.add((batch, DYN.hasBuildOrientation, DYN.Vertical))
    g.add((batch, DYN.hasMoldTemperature, Literal(200.0, datatype=XSD.double)))

    # One predicate as a QuantityValue BNode to exercise unwrap.
    qv = BNode()
    g.add((qv, RDF.type, QUDT.QuantityValue))
    g.add((qv, QUDT.numericValue, Literal(50.0, datatype=XSD.double)))
    g.add((qv, QUDT.unit, UNIT.MicroM))
    g.add((batch, DYN.hasLayerThickness, qv))

    return g


# ============================================================================
# Constants -- contract with gui:specimen_c002
# ============================================================================

class TestBatchOwnedPredicates:
    """The frozenset mirrors gui:specimen_c002's populateFields."""

    def test_predicate_count_matches_c002(self):
        assert len(BATCH_OWNED_PREDICATE_LOCALS) == 9

    def test_includes_has_manufactured_date(self):
        # Regression: hasManufacturedDate was the missing 9th predicate
        # added to c002 in this same change set.
        assert "hasManufacturedDate" in BATCH_OWNED_PREDICATE_LOCALS

    def test_full_uris_derived_from_locals(self):
        assert BATCH_OWNED_PREDICATE_URIS == frozenset(
            f"https://dynamat.utep.edu/ontology#{local}"
            for local in BATCH_OWNED_PREDICATE_LOCALS
        )

    def test_c002_populate_list_matches_constant(self, specimen_rules_graph):
        # Walk the gui:populateFields RDF list on c002 and collect the
        # first element of each (prop_uri, label) inner pair.
        c002 = GUI.specimen_c002
        populate_list = next(
            specimen_rules_graph.objects(c002, GUI.populateFields),
            None,
        )
        assert populate_list is not None, "c002 has no gui:populateFields"

        from rdflib.collection import Collection

        pairs = list(Collection(specimen_rules_graph, populate_list))
        c002_locals = set()
        for pair in pairs:
            inner = list(Collection(specimen_rules_graph, pair))
            prop_uri = str(inner[0])
            c002_locals.add(prop_uri.rsplit("#", 1)[-1])

        assert c002_locals == set(BATCH_OWNED_PREDICATE_LOCALS), (
            "c002 populateFields drifted from BATCH_OWNED_PREDICATE_LOCALS"
        )


# ============================================================================
# strip_batch_owned_for_export
# ============================================================================

class TestStripBatchOwnedForExport:
    """Drop batch-owned keys when hasSpecimenBatchID is set."""

    def test_strips_when_batch_present_prefixed(self):
        data = {
            "dyn:hasSpecimenBatchID": "dyn:BATCH_A",
            "dyn:hasMaterial": "dyn:Al6061",
            "dyn:hasManufacturingMethod": "dyn:Casting",
            "dyn:hasManufacturedDate": "2025-03-15",
            "dyn:hasMoldTemperature": 200.0,
            "dyn:hasOriginalLength": 10.0,  # not batch-owned, must survive
        }
        result = strip_batch_owned_for_export(data)
        assert "dyn:hasMaterial" not in result
        assert "dyn:hasManufacturingMethod" not in result
        assert "dyn:hasManufacturedDate" not in result
        assert "dyn:hasMoldTemperature" not in result
        # Specimen-only fields and the batch link itself survive.
        assert result["dyn:hasOriginalLength"] == 10.0
        assert result["dyn:hasSpecimenBatchID"] == "dyn:BATCH_A"

    def test_strips_when_batch_present_full_uri(self):
        data = {
            f"{DYN}hasSpecimenBatchID": "dyn:BATCH_A",
            f"{DYN}hasMaterial": "dyn:Al6061",
            f"{DYN}hasOriginalLength": 10.0,
        }
        result = strip_batch_owned_for_export(data)
        assert f"{DYN}hasMaterial" not in result
        assert result[f"{DYN}hasOriginalLength"] == 10.0

    def test_noop_when_no_batch_link(self):
        data = {
            "dyn:hasMaterial": "dyn:Al6061",
            "dyn:hasOriginalLength": 10.0,
        }
        original = dict(data)
        result = strip_batch_owned_for_export(data)
        assert result == original

    def test_noop_when_batch_link_empty(self):
        data = {
            "dyn:hasSpecimenBatchID": "",
            "dyn:hasMaterial": "dyn:Al6061",
        }
        result = strip_batch_owned_for_export(data)
        assert result["dyn:hasMaterial"] == "dyn:Al6061"

    def test_mutates_in_place_and_returns_same_dict(self):
        data = {
            "dyn:hasSpecimenBatchID": "dyn:BATCH_A",
            "dyn:hasMaterial": "dyn:Al6061",
        }
        result = strip_batch_owned_for_export(data)
        assert result is data
        assert "dyn:hasMaterial" not in data

    def test_strips_all_nine_predicates_when_present(self):
        data = {"dyn:hasSpecimenBatchID": "dyn:BATCH_A"}
        for local in BATCH_OWNED_PREDICATE_LOCALS:
            data[f"dyn:{local}"] = "value"
        result = strip_batch_owned_for_export(data)
        # Only the batch link key remains.
        assert set(result.keys()) == {"dyn:hasSpecimenBatchID"}


# ============================================================================
# merge_batch_inherited
# ============================================================================

class TestMergeBatchInherited:
    """Fill missing keys from the linked batch's triples."""

    def test_fills_missing_keys(self, batch_graph, ns_manager):
        data = {
            f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_FIXTURE),
            f"{DYN}hasOriginalLength": 10.0,
        }
        result = merge_batch_inherited(data, batch_graph, ns_manager)
        assert result[f"{DYN}hasMaterial"] == str(DYN.Al6061)
        assert result[f"{DYN}hasManufacturingMethod"] == str(DYN.Casting)
        assert result[f"{DYN}hasManufacturedDate"]  # date literal coerced
        # Pre-existing specimen-only key survives.
        assert result[f"{DYN}hasOriginalLength"] == 10.0

    def test_direct_values_win(self, batch_graph, ns_manager):
        # Specimen carries its own hasMaterial (pre-strip back-compat);
        # merge must not overwrite it with the batch value.
        data = {
            f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_FIXTURE),
            f"{DYN}hasMaterial": str(DYN.Ti6Al4V),  # NOT the batch's Al6061
        }
        result = merge_batch_inherited(data, batch_graph, ns_manager)
        assert result[f"{DYN}hasMaterial"] == str(DYN.Ti6Al4V)

    def test_unwraps_quantity_value_bnode(self, batch_graph, ns_manager):
        data = {f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_FIXTURE)}
        result = merge_batch_inherited(data, batch_graph, ns_manager)
        layer = result[f"{DYN}hasLayerThickness"]
        assert isinstance(layer, dict)
        assert layer.get("pattern") == "quantity_value"
        assert layer["value"] == pytest.approx(50.0)

    def test_noop_when_no_batch_link(self, batch_graph, ns_manager):
        data = {f"{DYN}hasOriginalLength": 10.0}
        result = merge_batch_inherited(data, batch_graph, ns_manager)
        assert result == {f"{DYN}hasOriginalLength": 10.0}

    def test_noop_when_batch_not_in_graph(self, ns_manager):
        # Empty graph -- batch URI is referenced but has no triples,
        # so the merge must not raise.
        empty_graph = Graph()
        data = {
            f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_MISSING),
            f"{DYN}hasOriginalLength": 10.0,
        }
        result = merge_batch_inherited(data, empty_graph, ns_manager)
        assert result == {
            f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_MISSING),
            f"{DYN}hasOriginalLength": 10.0,
        }

    def test_mutates_in_place_and_returns_same_dict(self, batch_graph, ns_manager):
        data = {f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_FIXTURE)}
        result = merge_batch_inherited(data, batch_graph, ns_manager)
        assert result is data


# ============================================================================
# SpecimenLoader integration -- batch fall-through in get_specimen_data
# ============================================================================

class TestSpecimenLoaderBatchFallThrough:
    """SpecimenLoader.get_specimen_data falls through hasSpecimenBatchID.

    Wires the writer -> reader contract end-to-end: a specimen TTL that
    only references the batch URI (no duplicated triples) must still
    resolve material + manufacturing data when queried through the
    public consumer surface.
    """

    def test_get_specimen_data_inherits_material_from_batch(self, ontology_manager):
        # Inject a minimal specimen + batch into the manager's graph.
        # Specimen carries ONLY hasSpecimenBatchID -- exercising the
        # post-strip world where the redundant triples are gone.
        graph = ontology_manager.graph
        specimen = DYN.SPECIMEN_BATCHFALLTEST
        batch = DYN.BATCH_BATCHFALLTEST

        try:
            graph.add((specimen, RDF.type, DYN.Specimen))
            graph.add((specimen, DYN.hasSpecimenID, Literal("DYNML-BATCHFALL-0001")))
            graph.add((specimen, DYN.hasSpecimenBatchID, batch))

            graph.add((batch, RDF.type, DYN.SpecimenBatchID))
            graph.add((batch, DYN.hasMaterial, DYN.Al6061))
            graph.add((batch, DYN.hasManufacturingMethod, DYN.Casting))
            graph.add((batch, DYN.hasMoldTemperature, Literal(200.0, datatype=XSD.double)))

            from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

            loader = SpecimenLoader(ontology_manager)
            data = loader.get_specimen_data(str(specimen))

            assert data["material"].get("hasMaterial") == str(DYN.Al6061)
            assert data["manufacturing"].get("hasManufacturingMethod") == str(
                DYN.Casting
            )
            assert data["manufacturing"].get("hasMoldTemperature") == pytest.approx(200.0)
        finally:
            graph.remove((specimen, None, None))
            graph.remove((batch, None, None))

    def test_direct_specimen_value_wins_over_batch(self, ontology_manager):
        # Pre-strip back-compat: a specimen that still carries its own
        # hasMaterial must keep that value even when the batch
        # disagrees.  Mirrors merge_batch_inherited's contract on the
        # bucketed code path.
        graph = ontology_manager.graph
        specimen = DYN.SPECIMEN_DIRECTWINS
        batch = DYN.BATCH_DIRECTWINS

        try:
            graph.add((specimen, RDF.type, DYN.Specimen))
            graph.add((specimen, DYN.hasSpecimenID, Literal("DYNML-DIRECTWINS-0001")))
            graph.add((specimen, DYN.hasSpecimenBatchID, batch))
            graph.add((specimen, DYN.hasMaterial, DYN.Ti6Al4V))

            graph.add((batch, RDF.type, DYN.SpecimenBatchID))
            graph.add((batch, DYN.hasMaterial, DYN.Al6061))

            from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

            loader = SpecimenLoader(ontology_manager)
            data = loader.get_specimen_data(str(specimen))

            assert data["material"].get("hasMaterial") == str(DYN.Ti6Al4V)
        finally:
            graph.remove((specimen, None, None))
            graph.remove((batch, None, None))
