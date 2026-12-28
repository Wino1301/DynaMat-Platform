"""Unit tests for dynamat.ontology.query.instance_query_builder.

InstanceQueryBuilder maintains a SPARQL-queryable index over per-instance
TTL files plus a lazy full-graph loader. Tests build small TTL fixture
trees under ``tmp_path``, exercise scan / find / filter / load round-trips,
and pin the QV BNode + bounds BNode decoders.

Validates that:
- ``scan_and_index`` walks the directory tree, indexes matching TTLs,
  and returns the count; a second directory adds to the index, a file
  scanned again replaces its entry.
- ``refresh`` re-parses only new or changed files (by
  ``(st_mtime_ns, st_size)``), drops vanished ones, keeps a copy left
  behind in another root, retries an unparseable file only when it
  changes, and with ``force=True`` re-parses a rewrite that kept both.
- ``find_all_instances`` returns indexed rows with the documented
  ``uri`` + ``file_path`` shape, both with and without ``display_properties``.
- ``filter_instances`` dispatches per value type (URI / bool / int /
  float / str) and returns matching rows.
- ``get_instance_file_path`` resolves the synthetic ``dyn:hasFilePath``
  predicate; returns ``None`` for unknown instances.
- ``load_full_instance_data`` re-parses the source TTL and exposes
  every property, including ``qudt:QuantityValue`` BNodes as
  ``QuantityValueDict`` (single ``unit`` key, no ``reference_unit``
  duplicate) and bounds BNodes as their ``'bounds'`` dict form (the
  shared ``quantity_helpers`` tag; the index path's old
  ``'bounds_quantity_value'`` tag is retired).
- The builder keeps no private BNode reader: both BNode shapes go
  through ``quantity_helpers.extract_measurement_dict``.
"""

from __future__ import annotations

import os
from pathlib import Path
from textwrap import dedent

import pytest
from rdflib import URIRef

from dynamat.ontology import InstanceQueryBuilder


# ============================================================================
# TTL fixture builders
# ============================================================================

SPECIMEN_CLASS = "https://dynamat.utep.edu/ontology#Specimen"


def write_basic_specimen(
    folder: Path, specimen_id: str, diameter: float = 10.0,
) -> Path:
    """Write a minimal Specimen TTL with the common properties."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{specimen_id}_specimen.ttl"
    ttl = dedent(f"""\
        @prefix dyn: <https://dynamat.utep.edu/ontology#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

        dyn:{specimen_id} rdf:type dyn:Specimen ;
            dyn:hasSpecimenID "{specimen_id}" ;
            dyn:hasMaterialName "Test Material" ;
            dyn:hasOriginalDiameter "{diameter}"^^xsd:double .
        """)
    path.write_text(ttl)
    return path


def write_specimen_with_qv(folder: Path, specimen_id: str) -> Path:
    """Write a specimen with a QuantityValue BNode for hasOriginalLength."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{specimen_id}_specimen.ttl"
    ttl = dedent(f"""\
        @prefix dyn: <https://dynamat.utep.edu/ontology#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix qudt: <http://qudt.org/schema/qudt/> .
        @prefix unit: <http://qudt.org/vocab/unit/> .
        @prefix qkdv: <http://qudt.org/vocab/quantitykind/> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        @prefix dc: <http://purl.org/dc/terms/> .

        dyn:{specimen_id} rdf:type dyn:Specimen ;
            dyn:hasSpecimenID "{specimen_id}" ;
            dyn:hasOriginalLength [
                rdf:type qudt:QuantityValue ;
                qudt:numericValue "6.35"^^xsd:double ;
                qudt:standardUncertainty "0.01"^^xsd:double ;
                qudt:unit unit:MilliM ;
                qudt:hasQuantityKind qkdv:Length ;
                dc:source "Measurement"
            ] .
        """)
    path.write_text(ttl)
    return path


def write_specimen_with_bounds(folder: Path, specimen_id: str) -> Path:
    """Write a specimen with a ``dyn:BoundsQuantityValue`` corridor BNode
    (qudt:lowerBound / upperBound), as the writers emit it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{specimen_id}_specimen.ttl"
    ttl = dedent(f"""\
        @prefix dyn: <https://dynamat.utep.edu/ontology#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
        @prefix qudt: <http://qudt.org/schema/qudt/> .
        @prefix unit: <http://qudt.org/vocab/unit/> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

        dyn:{specimen_id} rdf:type dyn:Specimen ;
            dyn:hasSpecimenID "{specimen_id}" ;
            dyn:hasMassRange [
                a dyn:BoundsQuantityValue ;
                qudt:lowerBound "1.0"^^xsd:double ;
                qudt:upperBound "5.0"^^xsd:double ;
                qudt:unit unit:KiloGM
            ] .
        """)
    path.write_text(ttl)
    return path


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def query_builder(ontology_manager) -> InstanceQueryBuilder:
    return InstanceQueryBuilder(ontology_manager)


@pytest.fixture
def single_specimen_dir(tmp_path) -> Path:
    """One specimen folder under tmp_path/specimens/."""
    spec_root = tmp_path / "specimens"
    folder = spec_root / "SPN-001"
    write_basic_specimen(folder, "SPN-001", diameter=10.0)
    return spec_root


@pytest.fixture
def multi_specimen_dir(tmp_path) -> Path:
    """Three specimen folders with different diameters."""
    spec_root = tmp_path / "specimens"
    write_basic_specimen(spec_root / "SPN-001", "SPN-001", diameter=10.0)
    write_basic_specimen(spec_root / "SPN-002", "SPN-002", diameter=20.0)
    write_basic_specimen(spec_root / "SPN-003", "SPN-003", diameter=30.0)
    return spec_root


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_ontology_manager(self, ontology_manager):
        builder = InstanceQueryBuilder(ontology_manager)
        assert builder.ontology_manager is ontology_manager

    def test_index_graph_starts_empty(self, query_builder):
        assert len(query_builder.index_graph) == 0

    def test_indexed_classes_starts_empty(self, query_builder):
        assert query_builder.indexed_classes == {}

    def test_works_without_ontology_manager(self):
        """Constructor accepts ``None`` — supports lightweight tests
        without a fully loaded ontology."""
        builder = InstanceQueryBuilder(None)
        assert builder.ontology_manager is None
        # Hardcoded namespaces are used as the fallback
        assert str(builder.DYN) == "https://dynamat.utep.edu/ontology#"
        assert str(builder.GUI).startswith("https://dynamat.utep.edu/ontology/gui#")

    def test_file_path_predicate_is_dyn_namespaced(self, query_builder):
        assert str(query_builder.FILE_PATH).endswith("hasFilePath")
        assert str(query_builder.LAST_INDEXED).endswith("hasLastIndexed")


# ============================================================================
# scan_and_index
# ============================================================================

class TestScanAndIndex:

    def test_returns_count_single_file(self, query_builder, single_specimen_dir):
        count = query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        assert count == 1

    def test_returns_count_multiple_files(self, query_builder, multi_specimen_dir):
        count = query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        assert count == 3

    def test_empty_directory_returns_zero(self, query_builder, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        count = query_builder.scan_and_index(empty, SPECIMEN_CLASS)
        assert count == 0

    def test_index_graph_populated_after_scan(self, query_builder, multi_specimen_dir):
        before = len(query_builder.index_graph)
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        assert len(query_builder.index_graph) > before

    def test_indexed_classes_records_scan(self, query_builder, single_specimen_dir):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        assert SPECIMEN_CLASS in query_builder.indexed_classes
        entry = query_builder.indexed_classes[SPECIMEN_CLASS]
        assert "dir" in entry
        assert "count" in entry
        assert "last_scan" in entry
        assert entry["count"] == 1

    def test_scan_of_second_directory_adds_to_index(
        self, query_builder, multi_specimen_dir, tmp_path,
    ):
        """Scanning a second directory adds its instances: the union the
        manager builds over the open and restricted roots.  The return
        value counts this scan; ``indexed_classes`` counts the index.

        (Its docstring used to say the old entries are cleared; they never
        were, and the export-control union depends on that.)"""
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        assert query_builder.indexed_classes[SPECIMEN_CLASS]["count"] == 3
        new_root = tmp_path / "specimens_new"
        write_basic_specimen(new_root / "SPN-NEW", "SPN-NEW", diameter=99.0)
        count = query_builder.scan_and_index(new_root, SPECIMEN_CLASS)
        assert count == 1
        assert query_builder.indexed_classes[SPECIMEN_CLASS]["count"] == 4
        assert len(query_builder.find_all_instances(SPECIMEN_CLASS)) == 4

    def test_re_scan_of_edited_file_keeps_new_value_only(
        self, query_builder, single_specimen_dir,
    ):
        """A file scanned again replaces its entry; before 2026-12-28 the
        re-scan only added, so the edited record held both values."""
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        write_basic_specimen(single_specimen_dir / "SPN-001", "SPN-001", diameter=12.5)
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        assert _diameters(query_builder, "SPN-001") == [12.5]
        assert len(query_builder.find_all_instances(SPECIMEN_CLASS)) == 1


DIAMETER = "https://dynamat.utep.edu/ontology#hasOriginalDiameter"


def _diameters(builder: InstanceQueryBuilder, specimen_id: str) -> list[float]:
    """Every indexed diameter of *specimen_id*, sorted."""
    subject = URIRef(f"https://dynamat.utep.edu/ontology#{specimen_id}")
    return sorted(float(o) for o in builder.index_graph.objects(subject, URIRef(DIAMETER)))


def _bump_mtime(path: Path) -> None:
    """Move *path*'s mtime one second on, so a same-size rewrite shows."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


# ============================================================================
# refresh
# ============================================================================

class TestRefresh:
    """``refresh`` follows the disk by file stamp, whoever wrote it (H22)."""

    def test_unchanged_tree_parses_nothing(
        self, query_builder, multi_specimen_dir, monkeypatch,
    ):
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        parsed: list[Path] = []
        original = query_builder._extract_index_metadata
        monkeypatch.setattr(
            query_builder, "_extract_index_metadata",
            lambda f, c: parsed.append(f) or original(f, c),
        )
        assert query_builder.refresh([multi_specimen_dir], SPECIMEN_CLASS) is False
        assert parsed == []

    def test_new_file_is_indexed(self, query_builder, single_specimen_dir):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        write_basic_specimen(single_specimen_dir / "SPN-002", "SPN-002")
        assert query_builder.refresh([single_specimen_dir], SPECIMEN_CLASS) is True
        assert len(query_builder.find_all_instances(SPECIMEN_CLASS)) == 2
        assert query_builder.indexed_classes[SPECIMEN_CLASS]["count"] == 2

    def test_changed_file_keeps_new_value_only(
        self, query_builder, single_specimen_dir,
    ):
        path = single_specimen_dir / "SPN-001" / "SPN-001_specimen.ttl"
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        write_basic_specimen(path.parent, "SPN-001", diameter=55.0)
        _bump_mtime(path)
        assert query_builder.refresh([single_specimen_dir], SPECIMEN_CLASS) is True
        assert _diameters(query_builder, "SPN-001") == [55.0]

    def test_vanished_file_is_dropped(self, query_builder, multi_specimen_dir):
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        (multi_specimen_dir / "SPN-002" / "SPN-002_specimen.ttl").unlink()
        assert query_builder.refresh([multi_specimen_dir], SPECIMEN_CLASS) is True
        uris = {i["uri"] for i in query_builder.find_all_instances(SPECIMEN_CLASS)}
        assert uris == {
            "https://dynamat.utep.edu/ontology#SPN-001",
            "https://dynamat.utep.edu/ontology#SPN-003",
        }
        assert query_builder.get_instance_file_path(
            "https://dynamat.utep.edu/ontology#SPN-002") is None
        assert query_builder.indexed_classes[SPECIMEN_CLASS]["count"] == 2

    def test_moved_folder_points_at_new_path(self, query_builder, single_specimen_dir):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        (single_specimen_dir / "SPN-001").rename(single_specimen_dir / "SPN-001-moved")
        query_builder.refresh([single_specimen_dir], SPECIMEN_CLASS)
        path = query_builder.get_instance_file_path(
            "https://dynamat.utep.edu/ontology#SPN-001")
        assert path is not None and path.parent.name == "SPN-001-moved"
        assert len(query_builder.find_all_instances(SPECIMEN_CLASS)) == 1

    def test_copy_left_behind_stays_indexed(self, query_builder, tmp_path):
        """Two roots holding one record: deleting one copy keeps the other."""
        open_root, restricted_root = tmp_path / "open", tmp_path / "restricted"
        write_basic_specimen(open_root / "SPN-001", "SPN-001", diameter=10.0)
        write_basic_specimen(restricted_root / "SPN-001", "SPN-001", diameter=10.0)
        for root in (open_root, restricted_root):
            query_builder.scan_and_index(root, SPECIMEN_CLASS)
        (open_root / "SPN-001" / "SPN-001_specimen.ttl").unlink()
        query_builder.refresh([open_root, restricted_root], SPECIMEN_CLASS)
        path = query_builder.get_instance_file_path(
            "https://dynamat.utep.edu/ontology#SPN-001")
        assert path is not None and "restricted" in path.parts
        assert _diameters(query_builder, "SPN-001") == [10.0]

    def test_unparseable_file_is_not_reparsed_until_it_changes(
        self, query_builder, single_specimen_dir, monkeypatch,
    ):
        broken = single_specimen_dir / "SPN-BAD" / "SPN-BAD_specimen.ttl"
        broken.parent.mkdir()
        broken.write_text("this is not turtle")
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        parsed: list[Path] = []
        original = query_builder._extract_index_metadata
        monkeypatch.setattr(
            query_builder, "_extract_index_metadata",
            lambda f, c: parsed.append(f) or original(f, c),
        )
        assert query_builder.refresh([single_specimen_dir], SPECIMEN_CLASS) is False
        assert parsed == []
        write_basic_specimen(broken.parent, "SPN-BAD")
        query_builder.refresh([single_specimen_dir], SPECIMEN_CLASS)
        assert parsed == [broken]
        assert len(query_builder.find_all_instances(SPECIMEN_CLASS)) == 2

    def test_force_reparses_a_rewrite_that_kept_size_and_mtime(
        self, query_builder, single_specimen_dir,
    ):
        """The stamp's blind spot, and the cover the manager applies."""
        path = single_specimen_dir / "SPN-001" / "SPN-001_specimen.ttl"
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        st = path.stat()
        write_basic_specimen(path.parent, "SPN-001", diameter=20.0)   # same length as 10.0
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert path.stat().st_size == st.st_size
        assert query_builder.refresh([single_specimen_dir], SPECIMEN_CLASS) is False
        assert _diameters(query_builder, "SPN-001") == [10.0]
        assert query_builder.refresh(
            [single_specimen_dir], SPECIMEN_CLASS, force=True) is True
        assert _diameters(query_builder, "SPN-001") == [20.0]

    def test_directory_created_after_first_scan(self, query_builder, tmp_path):
        root = tmp_path / "late"
        assert query_builder.refresh([root], SPECIMEN_CLASS) is False
        write_basic_specimen(root / "SPN-001", "SPN-001")
        assert query_builder.refresh([root], SPECIMEN_CLASS) is True
        assert len(query_builder.find_all_instances(SPECIMEN_CLASS)) == 1


# ============================================================================
# find_all_instances
# ============================================================================

class TestFindAllInstances:

    def test_returns_list_with_uri_and_filepath_keys(
        self, query_builder, single_specimen_dir,
    ):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        instances = query_builder.find_all_instances(SPECIMEN_CLASS)
        assert len(instances) == 1
        assert "uri" in instances[0]
        assert "file_path" in instances[0]

    def test_with_display_properties_returns_only_listed(
        self, query_builder, single_specimen_dir,
    ):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        instances = query_builder.find_all_instances(
            SPECIMEN_CLASS,
            display_properties=["https://dynamat.utep.edu/ontology#hasSpecimenID"],
        )
        assert len(instances) == 1
        # The requested property is present
        assert (
            instances[0]["https://dynamat.utep.edu/ontology#hasSpecimenID"]
            == "SPN-001"
        )

    def test_without_display_properties_returns_all(
        self, query_builder, single_specimen_dir,
    ):
        """Default branch (display_properties=None) returns every indexed
        property on each instance."""
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        instances = query_builder.find_all_instances(SPECIMEN_CLASS)
        # hasSpecimenID and hasMaterialName both indexed
        keys = set(instances[0].keys())
        assert "https://dynamat.utep.edu/ontology#hasSpecimenID" in keys

    def test_unknown_class_returns_empty(self, query_builder, single_specimen_dir):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        instances = query_builder.find_all_instances(
            "https://dynamat.utep.edu/ontology#NonexistentClass"
        )
        assert instances == []

    def test_internal_predicates_filtered_from_default_results(
        self, query_builder, single_specimen_dir,
    ):
        """`dyn:hasFilePath` and `dyn:hasLastIndexed` are stamped on every
        indexed instance but must NOT appear as property keys in the
        default-mode find_all_instances result (they have dedicated
        ``file_path`` keys instead)."""
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        instances = query_builder.find_all_instances(SPECIMEN_CLASS)
        keys = set(instances[0].keys())
        # FILE_PATH and LAST_INDEXED stamps must not leak as property URIs
        assert str(query_builder.FILE_PATH) not in keys
        assert str(query_builder.LAST_INDEXED) not in keys

    def test_multiple_instances_returned(self, query_builder, multi_specimen_dir):
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        instances = query_builder.find_all_instances(SPECIMEN_CLASS)
        assert len(instances) == 3
        uris = {i["uri"] for i in instances}
        assert len(uris) == 3  # all unique


# ============================================================================
# filter_instances — per-type value dispatch
# ============================================================================

class TestFilterInstances:

    def test_filter_by_string_value(self, query_builder, multi_specimen_dir):
        """Plain str → bound as plain Literal (no datatype) per the
        storage convention."""
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        results = query_builder.filter_instances(
            SPECIMEN_CLASS,
            {"https://dynamat.utep.edu/ontology#hasSpecimenID": "SPN-002"},
        )
        assert len(results) == 1
        assert results[0]["uri"].endswith("SPN-002")

    def test_filter_by_float_value(self, query_builder, multi_specimen_dir):
        """Float → bound as xsd:double Literal, matching storage."""
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        results = query_builder.filter_instances(
            SPECIMEN_CLASS,
            {"https://dynamat.utep.edu/ontology#hasOriginalDiameter": 20.0},
        )
        assert len(results) == 1
        assert results[0]["uri"].endswith("SPN-002")

    def test_filter_no_match_returns_empty(self, query_builder, multi_specimen_dir):
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        results = query_builder.filter_instances(
            SPECIMEN_CLASS,
            {"https://dynamat.utep.edu/ontology#hasSpecimenID": "NONEXISTENT"},
        )
        assert results == []

    def test_filter_with_bare_property_name_prepends_dyn(
        self, query_builder, multi_specimen_dir,
    ):
        """Bare property names (no http prefix) get ``dyn:`` prepended."""
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        results = query_builder.filter_instances(
            SPECIMEN_CLASS, {"hasSpecimenID": "SPN-001"},
        )
        assert len(results) == 1
        assert results[0]["uri"].endswith("SPN-001")

    def test_filter_returns_dicts_with_file_path(
        self, query_builder, multi_specimen_dir,
    ):
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        results = query_builder.filter_instances(
            SPECIMEN_CLASS,
            {"hasSpecimenID": "SPN-001"},
        )
        assert "file_path" in results[0]
        assert "uri" in results[0]

    def test_empty_filters_returns_all(self, query_builder, multi_specimen_dir):
        """No filter clauses → SPARQL pattern collapses to just the type
        constraint → all three specimens."""
        query_builder.scan_and_index(multi_specimen_dir, SPECIMEN_CLASS)
        results = query_builder.filter_instances(SPECIMEN_CLASS, {})
        assert len(results) == 3


# ============================================================================
# get_instance_file_path
# ============================================================================

class TestGetInstanceFilePath:

    def test_returns_path_for_indexed_instance(
        self, query_builder, single_specimen_dir,
    ):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        path = query_builder.get_instance_file_path(
            "https://dynamat.utep.edu/ontology#SPN-001"
        )
        assert path is not None
        assert isinstance(path, Path)
        assert path.name == "SPN-001_specimen.ttl"

    def test_returns_none_for_unknown_instance(
        self, query_builder, single_specimen_dir,
    ):
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        path = query_builder.get_instance_file_path(
            "https://dynamat.utep.edu/ontology#NotIndexed"
        )
        assert path is None

    def test_returns_none_when_nothing_indexed(self, query_builder):
        path = query_builder.get_instance_file_path(
            "https://dynamat.utep.edu/ontology#Anything"
        )
        assert path is None


# ============================================================================
# load_full_instance_data
# ============================================================================

class TestLoadFullInstanceData:

    def test_loads_all_properties_from_file(
        self, query_builder, single_specimen_dir,
    ):
        """The index stores only a projection; full load must surface
        every property in the source TTL."""
        query_builder.scan_and_index(single_specimen_dir, SPECIMEN_CLASS)
        data = query_builder.load_full_instance_data(
            "https://dynamat.utep.edu/ontology#SPN-001"
        )
        # hasOriginalDiameter is in the source file
        diameter_uri = "https://dynamat.utep.edu/ontology#hasOriginalDiameter"
        assert diameter_uri in data
        assert float(data[diameter_uri]) == 10.0

    def test_returns_empty_dict_for_unknown_instance(self, query_builder):
        """Instance not in index → no file path → empty dict (not raise)."""
        data = query_builder.load_full_instance_data(
            "https://dynamat.utep.edu/ontology#NotIndexed"
        )
        assert data == {}

    def test_quantity_value_bnode_decoded_to_dict(
        self, query_builder, tmp_path,
    ):
        spec_root = tmp_path / "specimens"
        write_specimen_with_qv(spec_root / "SPN-QV", "SPN-QV")
        query_builder.scan_and_index(spec_root, SPECIMEN_CLASS)
        data = query_builder.load_full_instance_data(
            "https://dynamat.utep.edu/ontology#SPN-QV"
        )
        length_uri = "https://dynamat.utep.edu/ontology#hasOriginalLength"
        assert length_uri in data
        qv = data[length_uri]
        assert isinstance(qv, dict)
        assert qv["pattern"] == "quantity_value"
        assert qv["value"] == pytest.approx(6.35)
        assert qv["uncertainty"] == pytest.approx(0.01)
        assert "MilliM" in qv["unit"]
        assert "reference_unit" not in qv
        assert "Length" in qv["quantity_kind"]
        assert qv["source"] == "Measurement"

    def test_bounds_bnode_decoded_to_dict(self, query_builder, tmp_path):
        spec_root = tmp_path / "specimens"
        write_specimen_with_bounds(spec_root / "SPN-B", "SPN-B")
        query_builder.scan_and_index(spec_root, SPECIMEN_CLASS)
        data = query_builder.load_full_instance_data(
            "https://dynamat.utep.edu/ontology#SPN-B"
        )
        range_uri = "https://dynamat.utep.edu/ontology#hasMassRange"
        assert range_uri in data
        bounds = data[range_uri]
        assert isinstance(bounds, dict)
        assert bounds["pattern"] == "bounds"
        assert bounds["lower_bound"] == pytest.approx(1.0)
        assert bounds["upper_bound"] == pytest.approx(5.0)
        assert "KiloGM" in bounds["unit"]

    def test_repeated_predicates_collected_into_list(
        self, query_builder, tmp_path,
    ):
        """Multi-valued object properties (e.g. multiple
        ``dyn:hasManufacturingMethod`` or several
        ``dyn:hasSHPBCompressionTest`` links on one specimen) must
        round-trip as a list, not be truncated to the last seen value."""
        spec_root = tmp_path / "specimens"
        folder = spec_root / "SPN-MULTI"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "SPN-MULTI_specimen.ttl"
        ttl = dedent("""\
            @prefix dyn: <https://dynamat.utep.edu/ontology#> .
            @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

            dyn:SPN-MULTI rdf:type dyn:Specimen ;
                dyn:hasSpecimenID "SPN-MULTI" ;
                dyn:hasManufacturingMethod dyn:3DPrinting, dyn:Machining ;
                dyn:hasSHPBCompressionTest dyn:Test_A, dyn:Test_B, dyn:Test_C .
            """)
        path.write_text(ttl)
        query_builder.scan_and_index(spec_root, SPECIMEN_CLASS)
        data = query_builder.load_full_instance_data(
            "https://dynamat.utep.edu/ontology#SPN-MULTI"
        )

        mfg_uri = "https://dynamat.utep.edu/ontology#hasManufacturingMethod"
        methods = data[mfg_uri]
        assert isinstance(methods, list)
        assert set(methods) == {
            "https://dynamat.utep.edu/ontology#3DPrinting",
            "https://dynamat.utep.edu/ontology#Machining",
        }

        tests_uri = "https://dynamat.utep.edu/ontology#hasSHPBCompressionTest"
        tests = data[tests_uri]
        assert isinstance(tests, list)
        assert set(tests) == {
            "https://dynamat.utep.edu/ontology#Test_A",
            "https://dynamat.utep.edu/ontology#Test_B",
            "https://dynamat.utep.edu/ontology#Test_C",
        }

        # Singletons remain scalar (back-compat).
        id_uri = "https://dynamat.utep.edu/ontology#hasSpecimenID"
        assert data[id_uri] == "SPN-MULTI"


# ============================================================================
# QuantityValue index-cell formatting (display string baked at scan time)
# ============================================================================

class TestQuantityValueIndexFormat:
    """``_add_to_index`` stores QuantityValue / bounds dicts as
    display-ready string literals so SPARQL projections in
    :meth:`find_all_instances` return ``"6.0 mm"`` instead of the raw
    Python ``repr`` of the decoded dict.  The entity selector reads
    values through ``str(...)`` — the fix lives at index-write time
    so every read path benefits without further plumbing."""

    def test_quantity_value_dict_rendered_as_value_unit(
        self, query_builder, tmp_path,
    ):
        spec_root = tmp_path / "specimens"
        spec_dir = spec_root / "SPN-QV-FMT"
        spec_dir.mkdir(parents=True)
        path = spec_dir / "SPN-QV-FMT_specimen.ttl"
        ttl = (
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
            "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "\n"
            "dyn:SPN-QV-FMT a dyn:Specimen ;\n"
            "    dyn:hasOriginalLength [\n"
            "        a qudt:QuantityValue ;\n"
            "        qudt:numericValue \"6.0\"^^xsd:double ;\n"
            "        qudt:unit unit:MilliM\n"
            "    ] .\n"
        )
        path.write_text(ttl)
        query_builder.scan_and_index(
            spec_root,
            "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )

        results = query_builder.find_all_instances(
            "https://dynamat.utep.edu/ontology#Specimen",
            display_properties=[
                "https://dynamat.utep.edu/ontology#hasOriginalLength",
            ],
        )
        assert results
        cell = results[0]["https://dynamat.utep.edu/ontology#hasOriginalLength"]
        # Numeric + unit symbol/local-name — never the raw dict repr.
        assert "{" not in cell
        assert "6" in cell
        # NamespaceManager local-name fallback returns "MilliM" when
        # qudt_manager isn't seeded by the lightweight fixture.
        assert "MilliM" in cell or "mm" in cell

    @pytest.mark.parametrize("gate, pulse", [(21.7, 20.9), (20.9, 21.7)])
    def test_of_two_striker_velocities_the_determined_one(self, query_builder, tmp_path, gate, pulse):
        """The property's read order, not whichever the parser met last."""
        path = tmp_path / "T1" / "T1_SHPBTest.ttl"
        path.parent.mkdir()
        values = ", ".join(
            f'[ a qudt:QuantityValue, dyn:{role} ; qudt:numericValue "{value}"^^xsd:double ; qudt:unit unit:M-PER-SEC ]'
            for value, role in ((gate, "MeasuredValue"), (pulse, "DeterminedValue")))
        path.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
            "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            f"dyn:T1 a dyn:SHPBCompression ; dyn:hasStrikerVelocity {values} .\n")
        test_class = "https://dynamat.utep.edu/ontology#SHPBCompression"
        velocity = "https://dynamat.utep.edu/ontology#hasStrikerVelocity"
        query_builder.scan_and_index(tmp_path, test_class, "*_SHPBTest.ttl")
        (row,) = query_builder.find_all_instances(test_class, display_properties=[velocity])
        assert str(pulse) in row[velocity]

    def test_formatter_handles_missing_unit(self, query_builder):
        """A QV dict with no unit URI renders as just the number."""
        out = query_builder._format_quantity_value_dict({
            "pattern": "quantity_value",
            "value": 3.14,
        })
        assert out == "3.14"

    def test_formatter_returns_none_for_missing_numeric(self, query_builder):
        out = query_builder._format_quantity_value_dict({
            "pattern": "quantity_value",
            "unit": "http://qudt.org/vocab/unit/MilliM",
        })
        assert out is None

    def test_bounds_dict_renders_as_range(self, query_builder):
        out = query_builder._format_quantity_value_dict({
            "pattern": "bounds",
            "lower_bound": 1.0,
            "upper_bound": 5.0,
            "unit": "http://qudt.org/vocab/unit/MilliM",
        })
        assert out is not None
        assert "1" in out and "5" in out
        assert "[" in out and "]" in out

    def test_retired_bounds_tag_is_not_recognised(self, query_builder):
        """The index path no longer emits 'bounds_quantity_value'."""
        assert query_builder._format_quantity_value_dict({
            "pattern": "bounds_quantity_value",
            "lower_bound": 1.0,
            "upper_bound": 5.0,
        }) is None

    def test_unknown_pattern_returns_none(self, query_builder):
        # The caller drops the triple when None comes back — keeps
        # the index clean of garbage rather than indexing unrecognised
        # shapes as their Python repr.
        assert query_builder._format_quantity_value_dict({
            "pattern": "something_else", "value": 1.0,
        }) is None


# ============================================================================
# Single source: no private BNode reader
# ============================================================================

class TestSharedMeasurementReader:

    def test_builder_keeps_no_private_reader(self):
        from dynamat.ontology.query import instance_query_builder, quantity_helpers

        assert instance_query_builder.extract_measurement_dict is (
            quantity_helpers.extract_measurement_dict
        )
        for name in (
            "_extract_quantity_value",
            "_extract_bounds_quantity_value",
            "_is_bounds_bnode",
        ):
            assert not hasattr(InstanceQueryBuilder, name), name

