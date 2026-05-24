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
    """The frozenset is the strip-set: subset of c002's populateFields."""

    def test_predicate_count(self):
        # Eight predicates -- c002 populates nine fields, but
        # dyn:hasMaterial is intentionally not stripped (it lives on
        # the specimen instance, populated from the batch only for UX).
        assert len(BATCH_OWNED_PREDICATE_LOCALS) == 8

    def test_includes_has_manufactured_date(self):
        assert "hasManufacturedDate" in BATCH_OWNED_PREDICATE_LOCALS

    def test_excludes_has_material(self):
        # Regression guard: hasMaterial must NOT be in the strip-set.
        # Was briefly included during the initial strip migration; the
        # design was revised so material stays on the specimen.
        assert "hasMaterial" not in BATCH_OWNED_PREDICATE_LOCALS

    def test_full_uris_derived_from_locals(self):
        assert BATCH_OWNED_PREDICATE_URIS == frozenset(
            f"https://dynamat.utep.edu/ontology#{local}"
            for local in BATCH_OWNED_PREDICATE_LOCALS
        )

    def test_c002_populate_list_is_superset_of_strip_set(self, specimen_rules_graph):
        # c002 populates {hasMaterial} ∪ BATCH_OWNED_PREDICATE_LOCALS.
        # The asymmetry is intentional; this test pins it.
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

        # Every batch-owned predicate must be in c002's populate list.
        assert set(BATCH_OWNED_PREDICATE_LOCALS) <= c002_locals, (
            f"c002 populateFields missing batch-owned predicates: "
            f"{set(BATCH_OWNED_PREDICATE_LOCALS) - c002_locals}"
        )
        # The difference must be exactly {hasMaterial}.
        assert c002_locals - set(BATCH_OWNED_PREDICATE_LOCALS) == {"hasMaterial"}, (
            "c002 populateFields drifted: difference from batch-owned set "
            f"must be exactly {{hasMaterial}}, got "
            f"{c002_locals - set(BATCH_OWNED_PREDICATE_LOCALS)}"
        )


# ============================================================================
# strip_batch_owned_for_export
# ============================================================================

class TestStripBatchOwnedForExport:
    """Drop batch-owned keys when hasSpecimenBatchID is set."""

    def test_strips_when_batch_present_prefixed(self):
        data = {
            "dyn:hasSpecimenBatchID": "dyn:BATCH_A",
            "dyn:hasMaterial": "dyn:Al6061",  # NOT batch-owned, must survive
            "dyn:hasManufacturingMethod": "dyn:Casting",
            "dyn:hasManufacturedDate": "2025-03-15",
            "dyn:hasMoldTemperature": 200.0,
            "dyn:hasOriginalLength": 10.0,  # specimen-only, must survive
        }
        result = strip_batch_owned_for_export(data)
        assert "dyn:hasManufacturingMethod" not in result
        assert "dyn:hasManufacturedDate" not in result
        assert "dyn:hasMoldTemperature" not in result
        # hasMaterial lives on the specimen instance, must survive.
        assert result["dyn:hasMaterial"] == "dyn:Al6061"
        assert result["dyn:hasOriginalLength"] == 10.0
        assert result["dyn:hasSpecimenBatchID"] == "dyn:BATCH_A"

    def test_strips_when_batch_present_full_uri(self):
        data = {
            f"{DYN}hasSpecimenBatchID": "dyn:BATCH_A",
            f"{DYN}hasManufacturingMethod": "dyn:Casting",
            f"{DYN}hasMaterial": "dyn:Al6061",
            f"{DYN}hasOriginalLength": 10.0,
        }
        result = strip_batch_owned_for_export(data)
        assert f"{DYN}hasManufacturingMethod" not in result
        # Specimen-owned keys survive.
        assert result[f"{DYN}hasMaterial"] == "dyn:Al6061"
        assert result[f"{DYN}hasOriginalLength"] == 10.0

    def test_noop_when_no_batch_link(self):
        data = {
            "dyn:hasManufacturingMethod": "dyn:Casting",
            "dyn:hasOriginalLength": 10.0,
        }
        original = dict(data)
        result = strip_batch_owned_for_export(data)
        assert result == original

    def test_noop_when_batch_link_empty(self):
        data = {
            "dyn:hasSpecimenBatchID": "",
            "dyn:hasManufacturingMethod": "dyn:Casting",
        }
        result = strip_batch_owned_for_export(data)
        assert result["dyn:hasManufacturingMethod"] == "dyn:Casting"

    def test_mutates_in_place_and_returns_same_dict(self):
        data = {
            "dyn:hasSpecimenBatchID": "dyn:BATCH_A",
            "dyn:hasManufacturingMethod": "dyn:Casting",
        }
        result = strip_batch_owned_for_export(data)
        assert result is data
        assert "dyn:hasManufacturingMethod" not in data

    def test_strips_all_eight_predicates_when_present(self):
        data = {"dyn:hasSpecimenBatchID": "dyn:BATCH_A"}
        for local in BATCH_OWNED_PREDICATE_LOCALS:
            data[f"dyn:{local}"] = "value"
        # Material is populated from batch on the form but never stripped.
        data["dyn:hasMaterial"] = "dyn:Al6061"
        result = strip_batch_owned_for_export(data)
        # Batch link + hasMaterial survive; the eight batch-owned go.
        assert set(result.keys()) == {"dyn:hasSpecimenBatchID", "dyn:hasMaterial"}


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
        assert result[f"{DYN}hasManufacturingMethod"] == str(DYN.Casting)
        assert result[f"{DYN}hasManufacturedDate"]  # date literal coerced
        # Pre-existing specimen-only key survives.
        assert result[f"{DYN}hasOriginalLength"] == 10.0

    def test_material_not_inherited(self, batch_graph, ns_manager):
        # Regression: hasMaterial is NOT in BATCH_OWNED_PREDICATE_LOCALS
        # so the merge must leave it alone -- material lives on the
        # specimen instance, never inherited from the batch at read
        # time even if the batch happens to have it set.
        data = {f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_FIXTURE)}
        result = merge_batch_inherited(data, batch_graph, ns_manager)
        assert f"{DYN}hasMaterial" not in result

    def test_direct_values_win(self, batch_graph, ns_manager):
        # Specimen carries its own hasManufacturingMethod -- merge must
        # not overwrite it with the batch value.
        data = {
            f"{DYN}hasSpecimenBatchID": str(DYN.BATCH_FIXTURE),
            f"{DYN}hasManufacturingMethod": str(DYN.Machining),  # NOT batch's Casting
        }
        result = merge_batch_inherited(data, batch_graph, ns_manager)
        assert result[f"{DYN}hasManufacturingMethod"] == str(DYN.Machining)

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

    Wires the writer -> reader contract end-to-end: a post-strip
    specimen (only hasMaterial + hasSpecimenBatchID directly) must
    still resolve the batch-owned manufacturing data when queried
    through the public consumer surface.
    """

    def test_get_specimen_data_inherits_manufacturing_from_batch(self, ontology_manager):
        # Inject a minimal specimen + batch into the manager's graph.
        # Specimen carries hasMaterial directly (instance-owned) plus
        # the batch link -- exercising the post-strip world where the
        # batch-owned manufacturing predicates are gone from the
        # specimen TTL.
        graph = ontology_manager.graph
        specimen = DYN.SPECIMEN_BATCHFALLTEST
        batch = DYN.BATCH_BATCHFALLTEST

        try:
            graph.add((specimen, RDF.type, DYN.Specimen))
            graph.add((specimen, DYN.hasSpecimenID, Literal("DYNML-BATCHFALL-0001")))
            graph.add((specimen, DYN.hasMaterial, DYN.Al6061))  # specimen-owned
            graph.add((specimen, DYN.hasSpecimenBatchID, batch))

            graph.add((batch, RDF.type, DYN.SpecimenBatchID))
            graph.add((batch, DYN.hasManufacturingMethod, DYN.Casting))
            graph.add((batch, DYN.hasMoldTemperature, Literal(200.0, datatype=XSD.double)))

            from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

            loader = SpecimenLoader(ontology_manager)
            data = loader.get_specimen_data(str(specimen))

            # Direct on specimen.
            assert data["material"].get("hasMaterial") == str(DYN.Al6061)
            # Inherited from batch.
            assert data["manufacturing"].get("hasManufacturingMethod") == str(
                DYN.Casting
            )
            assert data["manufacturing"].get("hasMoldTemperature") == pytest.approx(200.0)
        finally:
            graph.remove((specimen, None, None))
            graph.remove((batch, None, None))

    def test_direct_specimen_value_wins_over_batch(self, ontology_manager):
        # When a specimen explicitly carries one of the batch-owned
        # predicates (legacy override or future per-specimen tweak),
        # merge must not overwrite it with the batch value.
        graph = ontology_manager.graph
        specimen = DYN.SPECIMEN_DIRECTWINS
        batch = DYN.BATCH_DIRECTWINS

        try:
            graph.add((specimen, RDF.type, DYN.Specimen))
            graph.add((specimen, DYN.hasSpecimenID, Literal("DYNML-DIRECTWINS-0001")))
            graph.add((specimen, DYN.hasSpecimenBatchID, batch))
            graph.add((specimen, DYN.hasManufacturingMethod, DYN.Machining))

            graph.add((batch, RDF.type, DYN.SpecimenBatchID))
            graph.add((batch, DYN.hasManufacturingMethod, DYN.Casting))

            from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

            loader = SpecimenLoader(ontology_manager)
            data = loader.get_specimen_data(str(specimen))

            assert data["manufacturing"].get("hasManufacturingMethod") == str(
                DYN.Machining
            )
        finally:
            graph.remove((specimen, None, None))
            graph.remove((batch, None, None))
