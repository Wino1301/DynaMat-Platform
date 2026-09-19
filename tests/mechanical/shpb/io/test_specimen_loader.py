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
- The three generic-individual-property delegators
  (:meth:`get_individual_property`,
  :meth:`get_individual_property_with_metadata`,
  :meth:`get_property_uncertainty`,
  :meth:`get_multiple_properties`) forward to
  ``ontology_manager.shpb_queries`` without transformation.

Validates that:
- File loading is per-subfolder, glob ``*.ttl``, malformed files
  warn instead of raising.
- ``specimens_dir`` argument overrides the config default.
- Missing directory returns 0 and warns.
- ``find_specimens`` filter dispatch (URI vs plain name).
- ``get_specimen_data`` categorises properties into the right
  buckets and unwraps QV BNodes.
- Delegators preserve return values from shpb_queries.
"""

from pathlib import Path
import shutil

import pytest
from rdflib import Graph

from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_loader(ontology_manager):
    """SpecimenLoader bound to the session OntologyManager.

    The session manager already has user_data specimens loaded; the
    loader's load_specimen_files is therefore tested separately with
    a tmp_path override."""
    return SpecimenLoader(ontology_manager)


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

    def test_returns_zero_for_missing_directory(
        self, fresh_loader, tmp_path, caplog
    ):
        missing = tmp_path / "does_not_exist"
        with caplog.at_level('WARNING'):
            count = fresh_loader.load_specimen_files(missing)
        assert count == 0
        assert any('not found' in r.message for r in caplog.records)

    def test_loads_ttl_files_from_subfolders(
        self, fresh_loader, specimens_in_tmp
    ):
        count = fresh_loader.load_specimen_files(specimens_in_tmp)
        # Golden has 2 TTL files (specimen + test)
        assert count >= 2

    def test_skips_non_directory_entries_at_top_level(
        self, fresh_loader, specimens_in_tmp
    ):
        # Drop a stray TTL at the top level (no enclosing folder).  It
        # must be ignored — loader only walks first-level subfolders.
        (specimens_in_tmp / "stray.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n", encoding="utf-8"
        )
        count = fresh_loader.load_specimen_files(specimens_in_tmp)
        # 2 from the SS316 folder; the stray is skipped
        assert count == 2

    def test_malformed_ttl_logged_not_raised(
        self, fresh_loader, tmp_path, caplog
    ):
        target = tmp_path / "specimens"
        target.mkdir()
        bad_specimen = target / "BAD"
        bad_specimen.mkdir()
        (bad_specimen / "broken.ttl").write_text(
            "this is not turtle ::: <<<", encoding="utf-8"
        )
        with caplog.at_level('ERROR'):
            count = fresh_loader.load_specimen_files(target)
        assert count == 0
        assert any('Error loading' in r.message for r in caplog.records)

    def test_uses_config_default_when_specimens_dir_none(
        self, fresh_loader, tmp_path, monkeypatch
    ):
        # Point config.SPECIMENS_DIR at empty tmp; ensure the no-arg
        # call uses it (returns 0 because tmp dir is empty).
        from dynamat import config as _cfg
        target = tmp_path / "no_specimens"
        target.mkdir()
        monkeypatch.setattr(_cfg.config, "SPECIMENS_DIR", target)
        count = fresh_loader.load_specimen_files()
        assert count == 0


# ============================================================================
# find_specimens
# ============================================================================

class TestFindSpecimens:
    """Filter dispatch coverage against the session manager's loaded
    user_data tree (which holds production specimens during dev runs)."""

    def test_no_filters_returns_list(self, fresh_loader):
        results = fresh_loader.find_specimens()
        assert isinstance(results, list)

    def test_results_carry_documented_keys(self, fresh_loader):
        results = fresh_loader.find_specimens()
        if not results:
            pytest.skip("No specimens loaded in session manager")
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
# The session ontology_manager has user_data loaded; we test against
# the SS316_0040 specimen which exists in user_data when present.

class TestGetSpecimenData:
    """Bucket categorisation against the golden specimen."""

    @pytest.fixture
    def loader_with_specimen(self, ontology_manager, specimens_in_tmp):
        """SpecimenLoader with the golden specimen loaded into its graph."""
        # Load the fixture into the manager graph (a separate fresh
        # manager would re-parse everything; reuse the session one).
        ttl_files = list(
            (specimens_in_tmp / "DYNML-SS316-0040").glob("*.ttl")
        )
        for ttl in ttl_files:
            ontology_manager.loader.graph.parse(ttl, format="turtle")
        return SpecimenLoader(ontology_manager)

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
