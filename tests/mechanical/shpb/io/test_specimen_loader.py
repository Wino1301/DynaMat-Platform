"""Unit tests for dynamat.mechanical.shpb.io.specimen_loader module.

Validates :class:`SpecimenLoader` against the real ontology + the
golden ``DYNML-SS316-0040`` specimen:

- :meth:`load_specimen_files` parses every ``*.ttl`` under each
  per-specimen subfolder of the target dir; returns the parsed count;
  returns ``0`` when the directory is missing; logs (does not raise)
  on malformed TTL.
- :meth:`find_specimens` accepts material in three forms (plain name,
  prefixed URI, full URI) and the shape / structure filters as URIs
  or bare local names.  Returns the documented dict shape per match.
- :meth:`get_specimen_data` returns the five-bucket layout (material,
  dimensions, manufacturing, metadata, properties) plus ``uri`` /
  ``id``, with QV BNode values unwrapped via SPARQL ``COALESCE`` and
  Decimal/int coerced to float.
- :meth:`_merge_batch_owned_into_buckets` fills the buckets from the
  linked ``dyn:SpecimenBatchID``: literals keep the main ``SELECT``'s
  decoding, a ``qudt:QuantityValue`` BNode is read through the shared
  ``quantity_helpers`` reader and reduced to a float, a corridor or
  untyped BNode is skipped, ``dyn:hasMaterial`` on the batch is not
  inherited, direct specimen values win.
- The three generic-individual-property delegators
  (:meth:`get_individual_property`,
  :meth:`get_individual_property_with_metadata`,
  :meth:`get_property_uncertainty`,
  :meth:`get_multiple_properties`) forward to
  ``ontology_manager.shpb_queries`` without transformation.

Validates that:
- File loading is per-subfolder, glob ``*.ttl``, malformed files
  warn instead of raising.
- ``specimens_dir`` argument overrides the config default; without
  it both specimen roots are walked (open and restricted).
- Missing directory returns 0 and warns.
- ``find_specimens`` filter dispatch (URI vs plain name).
- ``get_specimen_data`` categorises properties into the right
  buckets and unwraps QV BNodes.
- Delegators preserve return values from shpb_queries.

Isolation: :meth:`load_specimen_files` parses into its manager's
``loader.graph`` (by design, for notebooks), so the loading tests bind
the loader to a throwaway graph (``private_loader``), never the session
``ontology_manager``.  Until 2026-12-10 they parsed the golden
SS316-0040 record into the session graph; a later test on the same
xdist worker then saw it, and on a machine without the lab catalog
``test_cross_individual_referential_integrity`` failed five times
(``DYNML_SS316_0040 -> SS316``, the three SC350 bars,
``User_ErwinCazares``: GitHub CI at f47871be).  The default-root test
redirected only ``SPECIMENS_DIR``, so on a lab machine it also walked
the restricted tree into the session graph (and failed, 20 == 0).
"""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
import shutil

import pytest
from rdflib import BNode, Graph, Literal, Namespace
from rdflib.namespace import RDF, XSD

from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_loader(ontology_manager):
    """SpecimenLoader bound to the session OntologyManager (read-only use).

    For the query methods; the session manager holds no specimen records
    (the platform never parses the tree into it).  File loading writes
    into the manager's graph: use :func:`private_loader`."""
    return SpecimenLoader(ontology_manager)


@pytest.fixture
def private_loader(ontology_manager):
    """SpecimenLoader whose manager parses into a throwaway graph.

    :meth:`SpecimenLoader.load_specimen_files` parses into
    ``ontology_manager.loader.graph``; with the session manager every
    parsed record would stay in the graph every later test on the
    worker reads.  The stand-in keeps the session manager's SPARQL
    executor and namespaces (the constructor reads them) and its own
    ``loader.graph``."""
    graph = Graph()
    stand_in = SimpleNamespace(
        loader=SimpleNamespace(graph=graph),
        graph=graph,
        sparql_executor=ontology_manager.sparql_executor,
        namespace_manager=ontology_manager.namespace_manager,
    )
    return SpecimenLoader(stand_in)


@pytest.fixture
def specimens_in_tmp(ss316_0040_dir, tmp_path):
    """Copy the SS316_0040 golden fixture into a fresh tmp specimens dir.

    Replicates the directory shape ``specimens_dir/<specimen>/*.ttl``
    that load_specimen_files walks."""
    target_dir = tmp_path / "specimens"
    target_dir.mkdir()
    specimen_dir = target_dir / "DYNML-SS316-0040"
    specimen_dir.mkdir()
    for ttl in ss316_0040_dir.glob("*.ttl"):
        shutil.copy(ttl, specimen_dir / ttl.name)
    return target_dir


@pytest.fixture
def loader_with_specimen(ontology_manager, specimens_in_tmp):
    """SpecimenLoader over the session graph with the golden record in it, for one test.

    The queries need the catalog (materials, bars) in the graph the
    record is in, so the record joins the session graph: the triples it
    lacks are added and exactly those removed on teardown, caches cleared
    on both sides (the ``sample_catalog`` pattern, tests/conftest.py).
    Until 2026-12-10 the record was parsed in and left there: a later
    test on the worker saw ``DYNML_SS316_0040`` (on CI, without the lab
    catalog, five dangling-reference failures in
    ``test_cross_individual_referential_integrity``).
    """
    record = Graph()
    for ttl in (specimens_in_tmp / "DYNML-SS316-0040").glob("*.ttl"):
        record.parse(ttl, format="turtle")
    graph = ontology_manager.graph
    added = [triple for triple in record if triple not in graph]
    for triple in added:
        graph.add(triple)
    ontology_manager.clear_caches()
    yield SpecimenLoader(ontology_manager)
    for triple in added:
        graph.remove(triple)
    ontology_manager.clear_caches()


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:
    def test_stores_manager(self, ontology_manager):
        loader = SpecimenLoader(ontology_manager)
        assert loader.ontology_manager is ontology_manager

    def test_caches_sparql_executor(self, ontology_manager):
        loader = SpecimenLoader(ontology_manager)
        assert loader.sparql is ontology_manager.sparql_executor

    def test_caches_namespace_manager(self, ontology_manager):
        loader = SpecimenLoader(ontology_manager)
        assert loader.ns is ontology_manager.namespace_manager


# ============================================================================
# load_specimen_files
# ============================================================================

class TestLoadSpecimenFiles:
    """Every test here loads through ``private_loader``: nothing reaches the session graph."""

    def test_returns_zero_for_missing_directory(
        self, private_loader, tmp_path, caplog
    ):
        missing = tmp_path / "does_not_exist"
        with caplog.at_level('WARNING'):
            count = private_loader.load_specimen_files(missing)
        assert count == 0
        assert any('not found' in r.message for r in caplog.records)

    def test_loads_ttl_files_from_subfolders(
        self, private_loader, specimens_in_tmp, ontology_manager
    ):
        session_size = len(ontology_manager.graph)
        count = private_loader.load_specimen_files(specimens_in_tmp)
        # Golden has 2 TTL files (specimen + test)
        assert count >= 2
        # into the loader's own graph, the session graph untouched
        assert (DYN.DYNML_SS316_0040, None, None) in private_loader.ontology_manager.loader.graph
        assert len(ontology_manager.graph) == session_size

    def test_skips_non_directory_entries_at_top_level(
        self, private_loader, specimens_in_tmp
    ):
        # Drop a stray TTL at the top level (no enclosing folder).  It
        # must be ignored — loader only walks first-level subfolders.
        (specimens_in_tmp / "stray.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n", encoding="utf-8"
        )
        count = private_loader.load_specimen_files(specimens_in_tmp)
        # 2 from the SS316 folder; the stray is skipped
        assert count == 2

    def test_malformed_ttl_logged_not_raised(
        self, private_loader, tmp_path, caplog
    ):
        target = tmp_path / "specimens"
        target.mkdir()
        bad_specimen = target / "BAD"
        bad_specimen.mkdir()
        (bad_specimen / "broken.ttl").write_text(
            "this is not turtle ::: <<<", encoding="utf-8"
        )
        with caplog.at_level('ERROR'):
            count = private_loader.load_specimen_files(target)
        assert count == 0
        assert any('Error loading' in r.message for r in caplog.records)

    @staticmethod
    def _roots(tmp_path, monkeypatch):
        """Both specimen roots (``config.specimen_roots()``) at empty temp folders."""
        from dynamat import config as _cfg
        roots = []
        for attr in ("SPECIMENS_DIR", "RESTRICTED_SPECIMENS_DIR"):
            root = tmp_path / attr.lower()
            root.mkdir()
            monkeypatch.setattr(_cfg.config, attr, root)
            roots.append(root)
        return roots

    def test_uses_config_default_when_specimens_dir_none(
        self, private_loader, tmp_path, monkeypatch
    ):
        # The no-arg call walks the config's roots: empty, nothing loaded.
        self._roots(tmp_path, monkeypatch)
        assert private_loader.load_specimen_files() == 0

    def test_the_default_walks_the_restricted_root_too(
        self, private_loader, specimens_in_tmp, tmp_path, monkeypatch
    ):
        _open, restricted = self._roots(tmp_path, monkeypatch)
        shutil.copytree(specimens_in_tmp / "DYNML-SS316-0040", restricted / "DYNML-SS316-0040")
        assert private_loader.load_specimen_files() == 2


# ============================================================================
# find_specimens
# ============================================================================

class TestFindSpecimens:
    """Filter dispatch over the session graph (which holds no specimen
    records: the platform never parses the tree into it); the result shape
    against the golden record (``loader_with_specimen``)."""

    def test_no_filters_returns_list(self, fresh_loader):
        results = fresh_loader.find_specimens()
        assert isinstance(results, list)

    def test_results_carry_documented_keys(self, loader_with_specimen):
        # Skipped until 2026-12-10 unless a leaked record was in the graph.
        results = loader_with_specimen.find_specimens()
        assert results
        expected_keys = {
            'uri', 'id', 'material_name', 'material_uri',
            'shape', 'structure', 'batch_id', 'manufactured_date',
        }
        assert set(results[0].keys()) == expected_keys

    def test_material_prefixed_uri_filter_dispatches(self, fresh_loader):
        # Filter does not need to match anything to pin the dispatch
        # — only verify it does not raise.
        results = fresh_loader.find_specimens(material_name="dyn:NonexistentMaterial")
        assert isinstance(results, list)

    def test_material_full_uri_filter_dispatches(self, fresh_loader):
        results = fresh_loader.find_specimens(
            material_name="https://dynamat.utep.edu/ontology#A356"
        )
        assert isinstance(results, list)

    def test_material_plain_name_filter_dispatches(self, fresh_loader):
        # Plain alloy name routes through dyn:hasMaterialName/STR coercion
        results = fresh_loader.find_specimens(material_name="NonexistentAlloy")
        assert isinstance(results, list)

    def test_shape_filter_dispatches(self, fresh_loader):
        results = fresh_loader.find_specimens(shape="CylindricalShape")
        assert isinstance(results, list)

    def test_structure_filter_dispatches(self, fresh_loader):
        results = fresh_loader.find_specimens(structure="MonolithicMaterial")
        assert isinstance(results, list)

    def test_combined_filters_dispatch(self, fresh_loader):
        results = fresh_loader.find_specimens(
            material_name="dyn:SS316",
            shape="CylindricalShape",
            structure="MonolithicMaterial",
        )
        assert isinstance(results, list)


# ============================================================================
# get_specimen_data
# ============================================================================
# Against the golden record, in the session graph for one test
# (``loader_with_specimen``).

class TestGetSpecimenData:
    """Bucket categorisation against the golden specimen."""

    @pytest.fixture
    def specimen_uri(self):
        return "https://dynamat.utep.edu/ontology#DYNML_SS316_0040"

    def test_top_level_keys(self, loader_with_specimen, specimen_uri):
        data = loader_with_specimen.get_specimen_data(specimen_uri)
        assert data['uri'] == specimen_uri
        for bucket in (
            'material', 'dimensions', 'manufacturing', 'metadata', 'properties'
        ):
            assert bucket in data
            assert isinstance(data[bucket], dict)

    def test_specimen_id_populated(self, loader_with_specimen, specimen_uri):
        data = loader_with_specimen.get_specimen_data(specimen_uri)
        assert data['id'] == "DYNML-SS316-0040"

    def test_material_bucket_carries_material_uri(
        self, loader_with_specimen, specimen_uri
    ):
        data = loader_with_specimen.get_specimen_data(specimen_uri)
        assert 'hasMaterial' in data['material']
        assert 'SS316' in data['material']['hasMaterial']

    def test_material_bucket_carries_shape_and_structure(
        self, loader_with_specimen, specimen_uri
    ):
        data = loader_with_specimen.get_specimen_data(specimen_uri)
        assert 'hasShape' in data['material']
        assert 'hasStructure' in data['material']
        assert 'Cylindrical' in data['material']['hasShape']

    def test_material_follow_up_carries_name(
        self, loader_with_specimen, specimen_uri, require_user_materials,
    ):
        data = loader_with_specimen.get_specimen_data(specimen_uri)
        # materialName is populated by the follow-up SPARQL, which joins on
        # the dyn:SS316 material individual from the user-data tree.
        assert 'materialName' in data['material']

    def test_dimensions_are_numeric(self, loader_with_specimen, specimen_uri):
        data = loader_with_specimen.get_specimen_data(specimen_uri)
        for key, value in data['dimensions'].items():
            assert isinstance(value, (int, float)), (
                f"{key} dimension should be numeric, got {type(value)}"
            )

    def test_dimensions_bucket_unwraps_qv_bnodes(
        self, loader_with_specimen, specimen_uri
    ):
        # Golden SS316 specimen has hasOriginalHeight as QV BNode
        data = loader_with_specimen.get_specimen_data(specimen_uri)
        # At least one dimension should be present and numeric (not a URI)
        assert len(data['dimensions']) > 0

    def test_missing_specimen_returns_empty_buckets(
        self, fresh_loader
    ):
        data = fresh_loader.get_specimen_data(
            "https://dynamat.utep.edu/ontology#NoSuchSpecimen"
        )
        assert data['id'] is None
        assert data['material'] == {}
        assert data['dimensions'] == {}


# ============================================================================
# Delegator methods
# ============================================================================
# These four methods forward verbatim to ontology_manager.shpb_queries.
# Use the real shpb_queries via the session manager — but stub it to
# isolate the delegator contract from underlying SPARQL behaviour.

class TestDelegators:

    @pytest.fixture
    def loader_with_stub_queries(self, fresh_loader, monkeypatch):
        class _StubQueries:
            def __init__(self):
                self.calls = []

            def get_property_value(self, uri, prop):
                self.calls.append(('value', uri, prop))
                return 42.5

            def get_property_with_metadata(self, uri, prop):
                self.calls.append(('metadata', uri, prop))
                return {'value': 42.5, 'unit': 'unit:M'}

            def get_property_uncertainty(self, uri, prop):
                self.calls.append(('uncertainty', uri, prop))
                return 0.01

            def get_multiple_properties(self, uri, props):
                self.calls.append(('multi', uri, tuple(props)))
                return {p: 1.0 for p in props}

        stub = _StubQueries()
        monkeypatch.setattr(
            fresh_loader.ontology_manager, "shpb_queries", stub
        )
        return fresh_loader, stub

    def test_get_individual_property_delegates(self, loader_with_stub_queries):
        loader, stub = loader_with_stub_queries
        result = loader.get_individual_property("dyn:X", "dyn:Y")
        assert result == 42.5
        assert stub.calls == [('value', 'dyn:X', 'dyn:Y')]

    def test_get_individual_property_with_metadata_delegates(
        self, loader_with_stub_queries
    ):
        loader, stub = loader_with_stub_queries
        result = loader.get_individual_property_with_metadata("dyn:X", "dyn:Y")
        assert result == {'value': 42.5, 'unit': 'unit:M'}
        assert stub.calls == [('metadata', 'dyn:X', 'dyn:Y')]

    def test_get_property_uncertainty_delegates(self, loader_with_stub_queries):
        loader, stub = loader_with_stub_queries
        result = loader.get_property_uncertainty("dyn:X", "dyn:Y")
        assert result == 0.01
        assert stub.calls == [('uncertainty', 'dyn:X', 'dyn:Y')]

    def test_get_multiple_properties_delegates(self, loader_with_stub_queries):
        loader, stub = loader_with_stub_queries
        props = ["dyn:A", "dyn:B", "dyn:C"]
        result = loader.get_multiple_properties("dyn:X", props)
        assert result == {"dyn:A": 1.0, "dyn:B": 1.0, "dyn:C": 1.0}
        assert stub.calls == [('multi', 'dyn:X', tuple(props))]

    def test_delegators_pass_none_through(self, fresh_loader, monkeypatch):
        class _NoneStub:
            def get_property_value(self, *a):
                return None

            def get_property_with_metadata(self, *a):
                return None

            def get_property_uncertainty(self, *a):
                return None

            def get_multiple_properties(self, *a):
                return {}

        monkeypatch.setattr(
            fresh_loader.ontology_manager, "shpb_queries", _NoneStub()
        )
        assert fresh_loader.get_individual_property("dyn:X", "dyn:Y") is None
        assert (
            fresh_loader.get_individual_property_with_metadata("dyn:X", "dyn:Y")
            is None
        )
        assert fresh_loader.get_property_uncertainty("dyn:X", "dyn:Y") is None
        assert fresh_loader.get_multiple_properties("dyn:X", ["a"]) == {}


# ============================================================================
# Batch merge-on-read (_merge_batch_owned_into_buckets)
# ============================================================================

# The manufacturing bucket as get_specimen_data declares it.
_MANUFACTURING_PROPS = [
    'hasManufacturingMethod', 'hasManufacturedDate',
    'hasBuildOrientation', 'hasLayerThickness',
    'hasMachiningTolerance', 'hasMoltenMetalTemperature',
    'hasMoldTemperature', 'hasCastCoolingDuration',
]


def _empty_buckets(batch_uri=None):
    """The get_specimen_data payload shape, optionally batch-linked."""
    data = {
        'uri': str(DYN.SPEC_MERGE), 'id': None, 'material': {},
        'dimensions': {}, 'manufacturing': {}, 'metadata': {},
        'properties': {},
    }
    if batch_uri is not None:
        # The main SELECT stores the link as the toPython() of a URIRef.
        data['properties']['hasSpecimenBatchID'] = batch_uri
    return data


class TestMergeBatchOwnedIntoBuckets:
    """Batch merge reads BNodes through the shared reader, keeps scalars.

    Drives the private merge directly against a private graph (a stub
    manager exposing only ``graph`` / ``namespace_manager``) so the
    session graph is not mutated.  One end-to-end test goes through
    :meth:`get_specimen_data` to pin the QV path on the public surface.
    """

    @pytest.fixture
    def batch_graph(self):
        g = Graph()
        batch = DYN.BATCH_MERGE
        g.add((batch, RDF.type, DYN.SpecimenBatchID))

        # Typed point QuantityValue -> float.
        qv = BNode()
        g.add((batch, DYN.hasMoldTemperature, qv))
        g.add((qv, RDF.type, QUDT.QuantityValue))
        g.add((qv, QUDT.numericValue, Literal("200.5", datatype=XSD.double)))
        g.add((qv, QUDT.unit, UNIT.DEG_C))
        g.add((qv, QUDT.standardUncertainty, Literal(0.5)))
        # Plain xsd:double -> float.
        g.add((batch, DYN.hasLayerThickness,
               Literal("0.03", datatype=XSD.double)))
        # xsd:integer -> float.
        g.add((batch, DYN.hasCastCoolingDuration,
               Literal("45", datatype=XSD.integer)))
        # String literal -> unchanged (a numeric-looking one must not
        # become a float).
        g.add((batch, DYN.hasBuildOrientation, Literal("45")))
        # xsd:date -> datetime.date unchanged.
        g.add((batch, DYN.hasManufacturedDate,
               Literal("2026-01-15", datatype=XSD.date)))
        # URI -> str.
        g.add((batch, DYN.hasManufacturingMethod, DYN.Casting))
        # Corridor on the batch -> skipped.
        corridor = BNode()
        g.add((batch, DYN.hasMachiningTolerance, corridor))
        g.add((corridor, QUDT.lowerBound, Literal(0.01)))
        g.add((corridor, QUDT.upperBound, Literal(0.05)))
        g.add((corridor, QUDT.unit, UNIT.MilliM))
        # Direct value on the specimen wins over this one.
        g.add((batch, DYN.hasMoltenMetalTemperature,
               Literal("700.0", datatype=XSD.double)))
        # Not batch-owned -> ignored (hasMaterial lives on the specimen).
        g.add((batch, DYN.hasMaterial, DYN.Al6061))
        g.add((batch, DYN.hasBatchNotes, Literal("ignored")))
        return g

    @pytest.fixture
    def make_loader(self, ontology_manager):
        def _make(graph):
            stub = SimpleNamespace(
                graph=graph,
                sparql_executor=None,
                namespace_manager=ontology_manager.namespace_manager,
            )
            return SpecimenLoader(stub)
        return _make

    @pytest.fixture
    def merged(self, batch_graph, make_loader):
        data = _empty_buckets(str(DYN.BATCH_MERGE))
        data['manufacturing']['hasMoltenMetalTemperature'] = 650.0
        make_loader(batch_graph)._merge_batch_owned_into_buckets(
            data, _MANUFACTURING_PROPS,
        )
        return data

    def test_quantity_value_bnode_becomes_float(self, merged):
        value = merged['manufacturing']['hasMoldTemperature']
        assert type(value) is float
        assert value == pytest.approx(200.5)

    def test_double_literal_becomes_float(self, merged):
        value = merged['manufacturing']['hasLayerThickness']
        assert type(value) is float
        assert value == pytest.approx(0.03)

    def test_integer_literal_becomes_float_not_bool(self, merged):
        value = merged['manufacturing']['hasCastCoolingDuration']
        assert type(value) is float
        assert value == 45.0

    def test_string_literal_unchanged(self, merged):
        assert merged['manufacturing']['hasBuildOrientation'] == "45"

    def test_date_literal_unchanged(self, merged):
        assert merged['manufacturing']['hasManufacturedDate'] == date(2026, 1, 15)

    def test_uri_object_becomes_string(self, merged):
        assert merged['manufacturing']['hasManufacturingMethod'] == str(DYN.Casting)

    def test_corridor_bnode_skipped(self, merged):
        assert 'hasMachiningTolerance' not in merged['manufacturing']
        assert 'hasMachiningTolerance' not in merged['properties']

    def test_direct_specimen_value_wins(self, merged):
        assert merged['manufacturing']['hasMoltenMetalTemperature'] == 650.0

    def test_batch_material_not_inherited(self, merged):
        # hasMaterial is populated from the batch by the form (c002)
        # but stored on the specimen; it is not batch-owned.
        assert merged['material'] == {}

    def test_non_batch_owned_predicate_ignored(self, merged):
        assert 'hasBatchNotes' not in merged['properties']
        assert 'hasBatchNotes' not in merged['manufacturing']

    def test_other_buckets_untouched(self, merged):
        assert merged['dimensions'] == {}
        assert merged['metadata'] == {}
        assert merged['properties'] == {
            'hasSpecimenBatchID': str(DYN.BATCH_MERGE),
        }

    def test_batch_owned_local_outside_manufacturing_goes_to_properties(
        self, batch_graph, make_loader,
    ):
        data = _empty_buckets(str(DYN.BATCH_MERGE))
        props = [p for p in _MANUFACTURING_PROPS if p != 'hasLayerThickness']
        make_loader(batch_graph)._merge_batch_owned_into_buckets(data, props)
        assert 'hasLayerThickness' not in data['manufacturing']
        assert data['properties']['hasLayerThickness'] == pytest.approx(0.03)

    def test_no_batch_link_is_noop(self, batch_graph, make_loader):
        data = _empty_buckets()
        make_loader(batch_graph)._merge_batch_owned_into_buckets(
            data, _MANUFACTURING_PROPS,
        )
        assert data == _empty_buckets()

    def test_batch_not_in_graph_is_noop(self, batch_graph, make_loader):
        data = _empty_buckets(str(DYN.NO_SUCH_BATCH))
        make_loader(batch_graph)._merge_batch_owned_into_buckets(
            data, _MANUFACTURING_PROPS,
        )
        assert data == _empty_buckets(str(DYN.NO_SUCH_BATCH))

    def test_untyped_bnode_skipped(self, make_loader):
        # The shared reader claims a point value by rdf:type, not by
        # the presence of qudt:numericValue (the writer types every
        # point value).  The pre-convergence private read took any
        # BNode's numericValue; an untyped node is now skipped.
        g = Graph()
        batch = DYN.BATCH_UNTYPED
        g.add((batch, RDF.type, DYN.SpecimenBatchID))
        node = BNode()
        g.add((batch, DYN.hasMoldTemperature, node))
        g.add((node, QUDT.numericValue, Literal(200.0)))
        data = _empty_buckets(str(batch))
        make_loader(g)._merge_batch_owned_into_buckets(
            data, _MANUFACTURING_PROPS,
        )
        assert 'hasMoldTemperature' not in data['manufacturing']

    def test_quantity_value_without_numeric_value_skipped(self, make_loader):
        g = Graph()
        batch = DYN.BATCH_VALUELESS
        g.add((batch, RDF.type, DYN.SpecimenBatchID))
        qv = BNode()
        g.add((batch, DYN.hasMoldTemperature, qv))
        g.add((qv, RDF.type, QUDT.QuantityValue))
        g.add((qv, QUDT.unit, UNIT.DEG_C))
        data = _empty_buckets(str(batch))
        make_loader(g)._merge_batch_owned_into_buckets(
            data, _MANUFACTURING_PROPS,
        )
        assert 'hasMoldTemperature' not in data['manufacturing']

    def test_get_specimen_data_inherits_quantity_value_as_float(
        self, ontology_manager,
    ):
        # Public path: the main SELECT stores the batch link, the merge
        # reads the QV BNode on the batch through the shared reader.
        graph = ontology_manager.graph
        specimen = DYN.SPECIMEN_QVMERGE
        batch = DYN.BATCH_QVMERGE
        qv = BNode()
        try:
            graph.add((specimen, RDF.type, DYN.Specimen))
            graph.add((specimen, DYN.hasSpecimenID,
                       Literal("DYNML-QVMERGE-0001")))
            graph.add((specimen, DYN.hasSpecimenBatchID, batch))
            graph.add((batch, RDF.type, DYN.SpecimenBatchID))
            graph.add((batch, DYN.hasMoldTemperature, qv))
            graph.add((qv, RDF.type, QUDT.QuantityValue))
            graph.add((qv, QUDT.numericValue,
                       Literal("210.0", datatype=XSD.double)))
            graph.add((qv, QUDT.unit, UNIT.DEG_C))

            data = SpecimenLoader(ontology_manager).get_specimen_data(
                str(specimen)
            )
            value = data['manufacturing']['hasMoldTemperature']
            assert type(value) is float
            assert value == pytest.approx(210.0)
        finally:
            graph.remove((specimen, None, None))
            graph.remove((batch, None, None))
            graph.remove((qv, None, None))
