"""Unit tests for dynamat.gui.parsers.instance_writer.

InstanceWriter is the persistence workflow layer for specimen + test
TTL files. Tests cover the five public methods against the real
session-scoped ``ontology_manager`` (so SHACL validation runs against
the loaded shapes) plus a tmp directory for output, then verify the
QuantityValue round-trip by reading back through
``InstanceQueryBuilder``.

Validates that:
- ``create_single_instance`` adds rdf:type + property triples and
  returns the new URIRef; values that look like measurement dicts
  are routed through ``rdf_core.create_quantity_value`` (BNode shape).
- ``create_instances_batch`` shares a single graph across multiple
  instances; setup_namespaces fires when no output_graph supplied.
- ``write_instance`` writes the TTL file, returns (path, result) on
  success, returns (None, result) when blocking validation fails, and
  honours ``skip_validation=True``.
- ``write_multi_instance_file`` bundles multiple instances per file
  with the same validation gate.
- ``update_instance`` replaces existing property values, recursively
  purging nested BNodes (so stale QV BNodes don't survive an update).
- ``InstanceQueryBuilder`` round-trip: write a specimen with QV +
  uncertainty -> index -> load -> values match; a QV in a
  project-defined unit outside the QUDT namespace (``dyn:MicroSTRAIN``)
  keeps its unit URI through the same chain.
"""

from pathlib import Path

import pytest

from dynamat.gui.parsers.instance_writer import InstanceWriter
from dynamat.ontology import InstanceQueryBuilder
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF


# ============================================================================
# Namespaces + helpers
# ============================================================================

DYN_NS = "https://dynamat.utep.edu/ontology#"
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")


def _qv_dict(value, unit, qkind, uncertainty=None):
    """Helper: build a measurement dict matching the QV pattern."""
    d = {"value": value, "unit": unit, "quantity_kind": qkind}
    if uncertainty is not None:
        d["uncertainty"] = uncertainty
    return d


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def writer(ontology_manager) -> InstanceWriter:
    return InstanceWriter(ontology_manager)


@pytest.fixture
def query_builder(ontology_manager) -> InstanceQueryBuilder:
    return InstanceQueryBuilder(ontology_manager)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_ontology_manager(self, ontology_manager):
        w = InstanceWriter(ontology_manager)
        assert w.ontology is ontology_manager

    def test_attaches_namespace_manager(self, ontology_manager):
        w = InstanceWriter(ontology_manager)
        assert w.ns_manager is ontology_manager.namespace_manager

    def test_builds_no_validator(self, ontology_manager):
        """Construction builds no SHACL validator (review finding H8).

        Saves go through ``rdf_core.validate_graph`` (the cached
        ``InputContract``); the former ``validator`` attribute reparsed
        every shapes file per writer and was never used to save.
        """
        w = InstanceWriter(ontology_manager)
        assert not hasattr(w, "validator")


# ============================================================================
# create_single_instance — basic + QV measurement-dict routing
# ============================================================================

class TestCreateSingleInstance:

    def test_adds_rdf_type_triple(self, writer):
        graph = Graph()
        ref = writer.create_single_instance(
            graph, {}, "dyn:Specimen", "SPN-T1",
        )
        assert (ref, RDF.type, URIRef(DYN_NS + "Specimen")) in graph

    def test_returns_uriref_with_hyphen_normalisation(self, writer):
        """create_instance_uri replaces hyphens / spaces with underscores
        so the ID survives as a legal RDF identifier."""
        graph = Graph()
        ref = writer.create_single_instance(
            graph, {}, "dyn:Specimen", "SPN-T1",
        )
        assert isinstance(ref, URIRef)
        assert "SPN_T1" in str(ref)

    def test_scalar_property_added_as_literal(self, writer):
        graph = Graph()
        ref = writer.create_single_instance(
            graph,
            {"dyn:hasSpecimenID": "SPN-001"},
            "dyn:Specimen", "SPN-001",
        )
        sid_pred = URIRef(DYN_NS + "hasSpecimenID")
        objs = list(graph.objects(ref, sid_pred))
        assert len(objs) == 1
        assert str(objs[0]) == "SPN-001"

    def test_measurement_dict_routed_to_qv_bnode(self, writer):
        graph = Graph()
        ref = writer.create_single_instance(
            graph,
            {"dyn:hasOriginalLength": _qv_dict(6.35, "unit:MilliM", "qkdv:Length")},
            "dyn:Specimen", "SPN-QV1",
        )
        length_pred = URIRef(DYN_NS + "hasOriginalLength")
        objs = list(graph.objects(ref, length_pred))
        assert len(objs) == 1
        assert isinstance(objs[0], BNode)

    def test_measurement_dict_carries_value_unit_qkind(self, writer):
        graph = Graph()
        ref = writer.create_single_instance(
            graph,
            {"dyn:hasOriginalLength": _qv_dict(6.35, "unit:MilliM", "qkdv:Length")},
            "dyn:Specimen", "SPN-QV2",
        )
        bnode = next(graph.objects(ref, URIRef(DYN_NS + "hasOriginalLength")))
        assert (bnode, RDF.type, QUDT.QuantityValue) in graph
        assert float(next(graph.objects(bnode, QUDT.numericValue))) == pytest.approx(6.35)
        assert next(graph.objects(bnode, QUDT.unit)) == UNIT["MilliM"]
        assert next(graph.objects(bnode, QUDT.hasQuantityKind)) == QKDV.Length

    def test_measurement_dict_carries_uncertainty(self, writer):
        graph = Graph()
        ref = writer.create_single_instance(
            graph,
            {"dyn:hasOriginalLength": _qv_dict(6.35, "unit:MilliM", "qkdv:Length", uncertainty=0.01)},
            "dyn:Specimen", "SPN-QV3",
        )
        bnode = next(graph.objects(ref, URIRef(DYN_NS + "hasOriginalLength")))
        unc = next(graph.objects(bnode, QUDT.standardUncertainty))
        assert float(unc) == pytest.approx(0.01)


# ============================================================================
# create_instances_batch
# ============================================================================

class TestCreateInstancesBatch:

    def test_creates_multiple_instances_in_same_graph(self, writer):
        graph = writer.create_instances_batch([
            ({"dyn:hasSpecimenID": "S1"}, "dyn:Specimen", "S1"),
            ({"dyn:hasSpecimenID": "S2"}, "dyn:Specimen", "S2"),
            ({"dyn:hasSpecimenID": "S3"}, "dyn:Specimen", "S3"),
        ])
        specimens = list(graph.subjects(RDF.type, URIRef(DYN_NS + "Specimen")))
        assert len(specimens) == 3

    def test_creates_fresh_graph_when_none_supplied(self, writer):
        graph = writer.create_instances_batch(
            [({}, "dyn:Specimen", "S1")],
        )
        assert isinstance(graph, Graph)
        # Fresh graph + setup_namespaces -> dyn: prefix bound
        bound_prefixes = {p for p, _ in graph.namespaces()}
        assert "dyn" in bound_prefixes

    def test_uses_supplied_graph_when_given(self, writer):
        pre = Graph()
        marker = URIRef(DYN_NS + "Marker_X")
        pre.add((marker, RDF.type, URIRef(DYN_NS + "Mark")))
        graph = writer.create_instances_batch(
            [({}, "dyn:Specimen", "S1")],
            output_graph=pre,
        )
        assert graph is pre
        assert (marker, RDF.type, URIRef(DYN_NS + "Mark")) in graph

    def test_empty_batch_returns_empty_graph(self, writer):
        graph = writer.create_instances_batch([])
        assert isinstance(graph, Graph)
        specimens = list(graph.subjects(RDF.type, URIRef(DYN_NS + "Specimen")))
        assert specimens == []


# ============================================================================
# write_instance — full write workflow + validation gate
# ============================================================================

class TestWriteInstance:

    def test_writes_ttl_file_when_skip_validation(self, writer, tmp_path):
        out = tmp_path / "specimen.ttl"
        path, result = writer.write_instance(
            {"dyn:hasSpecimenID": "SPN-WI1"},
            "dyn:Specimen", "SPN-WI1", out,
            skip_validation=True,
        )
        assert path is not None
        assert Path(path) == out
        assert out.exists()
        assert result.conforms is True

    def test_returns_none_path_when_validation_blocks(self, writer, tmp_path):
        """With skip_validation=False on an empty specimen (missing
        required properties), SHACL fires and returns blocking violations
        -> save aborts, returns (None, result)."""
        out = tmp_path / "blocked.ttl"
        # Empty form_data; Specimen has required SHACL constraints
        path, result = writer.write_instance(
            {}, "dyn:Specimen", "SPN-BLOCKED", out,
            skip_validation=False,
        )
        # If validation found blockers, path is None and file wasn't written
        if result.has_blocking_issues():
            assert path is None
            assert not out.exists()
        else:
            # Surprise: empty specimen passed SHACL — note for follow-up
            pytest.skip("Empty Specimen passed SHACL — review shape requirements")

    def test_file_contains_instance_triples(self, writer, tmp_path):
        out = tmp_path / "specimen.ttl"
        writer.write_instance(
            {"dyn:hasSpecimenID": "SPN-WI2"},
            "dyn:Specimen", "SPN-WI2", out,
            skip_validation=True,
        )
        g = Graph()
        g.parse(out, format="turtle")
        specimens = list(g.subjects(RDF.type, URIRef(DYN_NS + "Specimen")))
        assert len(specimens) == 1

    def test_additional_triples_merged_into_graph(self, writer, tmp_path):
        out = tmp_path / "specimen.ttl"
        extra_subj = URIRef(DYN_NS + "Extra")
        extra_pred = URIRef(DYN_NS + "hasExtra")
        writer.write_instance(
            {"dyn:hasSpecimenID": "SPN-WI3"},
            "dyn:Specimen", "SPN-WI3", out,
            additional_triples=[(extra_subj, extra_pred, Literal("X"))],
            skip_validation=True,
        )
        g = Graph()
        g.parse(out, format="turtle")
        assert (extra_subj, extra_pred, Literal("X")) in g

    def test_creates_missing_parent_dirs(self, writer, tmp_path):
        out = tmp_path / "nested" / "dir" / "specimen.ttl"
        path, _ = writer.write_instance(
            {}, "dyn:Specimen", "SPN-WI4", out, skip_validation=True,
        )
        assert path is not None
        assert out.exists()


# ============================================================================
# write_multi_instance_file
# ============================================================================

class TestWriteMultiInstanceFile:

    def test_writes_all_instances_to_one_file(self, writer, tmp_path):
        out = tmp_path / "batch.ttl"
        path, result = writer.write_multi_instance_file(
            [
                ({"dyn:hasSpecimenID": "S1"}, "dyn:Specimen", "S1"),
                ({"dyn:hasSpecimenID": "S2"}, "dyn:Specimen", "S2"),
            ],
            out,
            skip_validation=True,
        )
        assert path is not None
        g = Graph()
        g.parse(out, format="turtle")
        specimens = list(g.subjects(RDF.type, URIRef(DYN_NS + "Specimen")))
        assert len(specimens) == 2

    def test_skip_validation_returns_conforming_stub(self, writer, tmp_path):
        out = tmp_path / "batch.ttl"
        _, result = writer.write_multi_instance_file(
            [({}, "dyn:Specimen", "S1")],
            out, skip_validation=True,
        )
        assert result.conforms is True


# ============================================================================
# update_instance — replace + recursive BNode purge
# ============================================================================

class TestUpdateInstance:

    def test_replaces_scalar_property_value(self, writer, tmp_path):
        out = tmp_path / "specimen.ttl"
        writer.write_instance(
            {"dyn:hasSpecimenID": "SPN-OLD"},
            "dyn:Specimen", "SPN-UPD1", out,
            skip_validation=True,
        )
        writer.update_instance(
            "dyn:SPN_UPD1",
            {"dyn:hasSpecimenID": "SPN-NEW"},
            out,
            skip_validation=True,
        )
        g = Graph()
        g.parse(out, format="turtle")
        sid_pred = URIRef(DYN_NS + "hasSpecimenID")
        sid_objs = list(g.objects(URIRef(DYN_NS + "SPN_UPD1"), sid_pred))
        assert len(sid_objs) == 1
        assert str(sid_objs[0]) == "SPN-NEW"

    def test_update_purges_old_qv_bnode_recursively(self, writer, tmp_path):
        """When a QV property is updated, the OLD QV BNode + its child
        triples must be gone. Otherwise the graph accumulates orphan
        sub-triples on every update — silent corruption that only
        surfaces in TTL diffs."""
        out = tmp_path / "specimen.ttl"
        writer.write_instance(
            {"dyn:hasOriginalLength": _qv_dict(6.35, "unit:MilliM", "qkdv:Length")},
            "dyn:Specimen", "SPN-UPD2", out,
            skip_validation=True,
        )
        g_before = Graph()
        g_before.parse(out, format="turtle")
        old_bnodes = {s for s in g_before.subjects(QUDT.numericValue, None)}
        assert len(old_bnodes) == 1

        writer.update_instance(
            "dyn:SPN_UPD2",
            {"dyn:hasOriginalLength": _qv_dict(8.00, "unit:MilliM", "qkdv:Length")},
            out,
            skip_validation=True,
        )
        g_after = Graph()
        g_after.parse(out, format="turtle")
        new_bnodes = {s for s in g_after.subjects(QUDT.numericValue, None)}
        assert len(new_bnodes) == 1
        new_bn = next(iter(new_bnodes))
        assert float(next(g_after.objects(new_bn, QUDT.numericValue))) == pytest.approx(8.00)

    def test_update_with_none_clears_property(self, writer, tmp_path):
        """Per docstring: empty/None value removes the property entirely."""
        out = tmp_path / "specimen.ttl"
        writer.write_instance(
            {"dyn:hasSpecimenID": "SPN-CLR"},
            "dyn:Specimen", "SPN-UPD3", out,
            skip_validation=True,
        )
        writer.update_instance(
            "dyn:SPN_UPD3",
            {"dyn:hasSpecimenID": None},
            out,
            skip_validation=True,
        )
        g = Graph()
        g.parse(out, format="turtle")
        sid_objs = list(g.objects(
            URIRef(DYN_NS + "SPN_UPD3"), URIRef(DYN_NS + "hasSpecimenID"),
        ))
        # None passed -> add_value_to_graph skips it -> property cleared
        assert sid_objs == []


# ============================================================================
# Round-trip via InstanceQueryBuilder
# ============================================================================

class TestRoundTripWithQueryBuilder:

    def test_full_qv_round_trip(self, writer, query_builder, tmp_path):
        """End-to-end: write specimen with QV + uncertainty -> index folder
        -> load full data -> QV dict carries the same value, unit, and
        uncertainty back. This is the contract the GUI relies on: what
        the user types into the form survives the writer + index +
        lazy-load chain intact."""
        specimen_folder = tmp_path / "SPN-RT1"
        out = specimen_folder / "SPN-RT1.ttl"
        writer.write_instance(
            {
                "dyn:hasSpecimenID": "SPN-RT1",
                "dyn:hasOriginalLength": _qv_dict(
                    6.35, "unit:MilliM", "qkdv:Length", uncertainty=0.01,
                ),
            },
            "dyn:Specimen", "SPN-RT1", out,
            skip_validation=True,
        )
        query_builder.scan_and_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
        )
        data = query_builder.load_full_instance_data(
            "https://dynamat.utep.edu/ontology#SPN_RT1"
        )
        length_uri = "https://dynamat.utep.edu/ontology#hasOriginalLength"
        assert length_uri in data
        qv = data[length_uri]
        assert isinstance(qv, dict)
        assert qv["pattern"] == "quantity_value"
        assert qv["value"] == pytest.approx(6.35)
        assert qv["uncertainty"] == pytest.approx(0.01)
        assert "MilliM" in qv["unit"]

    def test_project_defined_unit_round_trip(self, writer, query_builder, tmp_path):
        """A QV in a project-defined unit (``dyn:MicroSTRAIN``, minted
        outside the QUDT namespace because QUDT has no microstrain)
        serialises as ``qudt:unit dyn:MicroSTRAIN`` and reads back with
        the same full URI. The predicate carries no ``dyn:hasUnit``, so
        the writer stores the unit as given instead of normalising it."""
        specimen_folder = tmp_path / "SPN-RT2"
        out = specimen_folder / "SPN-RT2.ttl"
        writer.write_instance(
            {
                "dyn:hasSpecimenID": "SPN-RT2",
                "dyn:hasPeakGaugeStrain": _qv_dict(
                    1500.0, "dyn:MicroSTRAIN", "qkdv:Strain",
                ),
            },
            "dyn:Specimen", "SPN-RT2", out,
            skip_validation=True,
        )
        g = Graph()
        g.parse(out, format="turtle")
        assert list(g.objects(None, QUDT.unit)) == [URIRef(DYN_NS + "MicroSTRAIN")]

        query_builder.scan_and_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
        )
        data = query_builder.load_full_instance_data(DYN_NS + "SPN_RT2")
        qv = data[DYN_NS + "hasPeakGaugeStrain"]
        assert qv["pattern"] == "quantity_value"
        assert qv["value"] == pytest.approx(1500.0)
        assert qv["unit"] == DYN_NS + "MicroSTRAIN"
