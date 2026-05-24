"""Unit tests for dynamat.gui.parsers.lattice_writer_helpers (pure-logic surface).

Covers the helpers that don't require a running generation pipeline:

- URI lookups via ``dyn:hasCodeName`` (topology / rasterizer / symmetry /
  export-format), plus the inverse :func:`uri_to_code_name`.
- ``shape_uri_to_pipeline`` / ``pipeline_to_shape_uri`` round-trip.
- The ``_ModelGen_{NNN}`` slot discovery used by both the manufacturing
  flow (subfolder pattern) and the FEA flow (file pattern).
- The four URI / filename minters: ``activity_local_name``,
  ``model_local_name``, ``activity_ttl_filename``,
  ``activity_folder_name``.
- The :class:`ModelGenFile` dataclass + :func:`build_model_gen_files`
  builder + :func:`get_phase_uris_for_design` design-walk helper.
- The :class:`DesignFileInfo` dataclass + :func:`scan_design_files`
  filesystem scan.
- The ``qv`` payload builder.

Bundle-graph assembly (``_build_model_bundle_graph``) is exercised in
``test_model_writer_bundle.py`` so the integration with rdflib +
SHACL stays out of the pure-helper test surface here.
"""

from pathlib import Path
from textwrap import dedent

import pytest
from rdflib import Graph, URIRef

from dynamat.gui.parsers.lattice_writer_helpers import (
    DesignFileInfo,
    ModelGenFile,
    SHAPE_URI_TO_PIPELINE,
    PIPELINE_TO_SHAPE_URI,
    activity_folder_name,
    activity_local_name,
    activity_ttl_filename,
    build_model_gen_files,
    code_name_to_uri,
    export_format_to_uri,
    get_phase_uris_for_design,
    model_local_name,
    next_model_number,
    pipeline_to_shape_uri,
    qv,
    rasterizer_to_uri,
    scan_design_files,
    shape_uri_to_pipeline,
    symmetry_to_uri,
    topology_to_uri,
    uri_to_code_name,
)


DYN_NS = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# code_name_to_uri family (via dyn:hasCodeName)
# ============================================================================

class TestCodeNameToUri:

    def test_topology_known_code_name(self, ontology_manager):
        uri = topology_to_uri("gyroid", ontology_manager.graph)
        assert isinstance(uri, URIRef)
        assert "GyroidLattice" in str(uri)

    def test_rasterizer_known_code_name(self, ontology_manager):
        uri = rasterizer_to_uri("bresenham", ontology_manager.graph)
        assert isinstance(uri, URIRef)

    def test_symmetry_known_code_name(self, ontology_manager):
        uri = symmetry_to_uri("full", ontology_manager.graph)
        assert isinstance(uri, URIRef)

    def test_export_format_known_code_name(self, ontology_manager):
        uri = export_format_to_uri("kfile", ontology_manager.graph)
        assert isinstance(uri, URIRef)

    def test_unknown_code_name_raises(self, ontology_manager):
        with pytest.raises((ValueError, RuntimeError, KeyError)):
            topology_to_uri("nonexistent_topology", ontology_manager.graph)

    def test_generic_code_name_to_uri(self, ontology_manager):
        """Direct call with explicit class URI; mirrors what the typed
        helpers (topology_to_uri etc.) do internally."""
        uri = code_name_to_uri(
            "gyroid",
            f"{DYN_NS}LatticeType",
            ontology_manager.graph,
        )
        assert isinstance(uri, URIRef)
        assert "GyroidLattice" in str(uri)


class TestUriToCodeName:

    def test_inverse_of_code_name_to_uri(self, ontology_manager):
        code = uri_to_code_name(
            f"{DYN_NS}GyroidLattice", ontology_manager.graph,
        )
        assert code == "gyroid"

    def test_returns_none_for_unannotated_uri(self, ontology_manager):
        """An individual without dyn:hasCodeName returns None — used as
        a guard signal for round-trip readers."""
        # Use a dyn: URI that exists in the ontology but isn't a code-name
        # enum individual (e.g. a material doesn't carry hasCodeName)
        code = uri_to_code_name(
            f"{DYN_NS}Al6061_T6", ontology_manager.graph,
        )
        assert code is None


# ============================================================================
# shape_uri_to_pipeline + pipeline_to_shape_uri (hard-coded mapping)
# ============================================================================

class TestShapeUriToPipeline:

    def test_full_uri_cubic(self):
        assert shape_uri_to_pipeline(f"{DYN_NS}CubicShape") == "block"

    def test_full_uri_cylindrical(self):
        assert shape_uri_to_pipeline(f"{DYN_NS}CylindricalShape") == "cylinder"

    def test_prefixed_with_ns_manager(self, ontology_manager):
        result = shape_uri_to_pipeline(
            "dyn:CubicShape", ns_manager=ontology_manager.namespace_manager,
        )
        assert result == "block"

    def test_prefixed_without_ns_manager_fallback(self):
        """No ns_manager → falls back to direct dyn: prefix expansion."""
        assert shape_uri_to_pipeline("dyn:CubicShape") == "block"

    def test_unsupported_shape_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            shape_uri_to_pipeline(f"{DYN_NS}DogboneShape")

    def test_completely_unknown_uri_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            shape_uri_to_pipeline("http://example.org/CompletelyOther")


class TestPipelineToShapeUri:

    def test_block_to_cubic(self):
        assert pipeline_to_shape_uri("block") == f"{DYN_NS}CubicShape"

    def test_cylinder_to_cylindrical(self):
        assert pipeline_to_shape_uri("cylinder") == f"{DYN_NS}CylindricalShape"

    def test_unknown_pipeline_shape_raises(self):
        with pytest.raises(ValueError, match="no Shape URI mapping"):
            pipeline_to_shape_uri("triangle")


class TestShapeUriPipelineRoundTrip:

    @pytest.mark.parametrize("pipeline", list(PIPELINE_TO_SHAPE_URI.keys()))
    def test_round_trip(self, pipeline):
        """pipeline → URI → pipeline yields the same string."""
        uri = pipeline_to_shape_uri(pipeline)
        assert shape_uri_to_pipeline(uri) == pipeline


# ============================================================================
# next_model_number — discovers next free _ModelGen_{NNN} slot
#
# Single regex matches both shapes:
#   manufacturing flow → subfolder {batch_id}_ModelGen_{NNN}/
#   FEA flow           → file       {specimen_id}_ModelGen_{NNN}.ttl
# ============================================================================

class TestNextModelNumber:

    def test_missing_dir_returns_one(self, tmp_path):
        nonexistent = tmp_path / "absent"
        assert next_model_number(nonexistent, "BATCH-X-00001") == 1

    def test_empty_dir_returns_one(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert next_model_number(empty, "BATCH-X-00001") == 1

    def test_returns_next_after_existing_subfolders(self, tmp_path):
        """Manufacturing flow: each activity owns a subfolder."""
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "BATCH-X-00001_ModelGen_001").mkdir()
        (folder / "BATCH-X-00001_ModelGen_002").mkdir()
        assert next_model_number(folder, "BATCH-X-00001") == 3

    def test_returns_next_after_existing_files(self, tmp_path):
        """FEA flow (legacy fallback shape): activity ttls sit flat."""
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "DYNML-A356-001_ModelGen_001.ttl").write_text("")
        (folder / "DYNML-A356-001_ModelGen_002.ttl").write_text("")
        assert next_model_number(folder, "DYNML-A356-001") == 3

    def test_fills_gaps(self, tmp_path):
        """If 1 and 3 exist, next is 2 (smallest unused)."""
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "BATCH-X-00001_ModelGen_001").mkdir()
        (folder / "BATCH-X-00001_ModelGen_003").mkdir()
        assert next_model_number(folder, "BATCH-X-00001") == 2

    def test_mixed_subfolder_and_file(self, tmp_path):
        """Subfolders and files for the same base_id count together."""
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "BATCH-X-00001_ModelGen_001").mkdir()
        (folder / "BATCH-X-00001_ModelGen_002.ttl").write_text("")
        assert next_model_number(folder, "BATCH-X-00001") == 3

    def test_ignores_other_base_ids(self, tmp_path):
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "OTHER-Y-00099_ModelGen_001").mkdir()
        # Different base_id — does NOT count toward our counter
        assert next_model_number(folder, "BATCH-X-00001") == 1

    def test_ignores_non_matching_entries(self, tmp_path):
        folder = tmp_path / "scan"
        folder.mkdir()
        # Not _ModelGen_{NNN}
        (folder / "BATCH-X-00001_other").mkdir()
        (folder / "BATCH-X-00001_ModelGen_abc").mkdir()  # non-digit
        # Lowercase from the prior naming convention should not match.
        (folder / "BATCH-X-00001_model_001.ttl").write_text("")
        assert next_model_number(folder, "BATCH-X-00001") == 1


# ============================================================================
# URI + filename minters
# ============================================================================

class TestUriMinters:

    def test_activity_local_name_zero_padded(self):
        assert activity_local_name("BATCH-X-00001", 1) == "BATCH-X-00001_ModelGen_001"
        assert activity_local_name("BATCH-X-00001", 42) == "BATCH-X-00001_ModelGen_042"
        assert activity_local_name("BATCH-X-00001", 999) == "BATCH-X-00001_ModelGen_999"

    def test_model_local_name_zero_padded(self):
        assert model_local_name("BATCH-X-00001", 1) == "BATCH-X-00001_Model_001"
        assert model_local_name("BATCH-X-00001", 7) == "BATCH-X-00001_Model_007"

    def test_activity_ttl_filename(self):
        assert (
            activity_ttl_filename("BATCH-X-00001", 1)
            == "BATCH-X-00001_ModelGen_001.ttl"
        )

    def test_activity_folder_name_matches_local_name(self):
        """The subfolder name is the same as the activity URI's local-name
        — that's the discovery contract :func:`next_model_number` relies on."""
        assert (
            activity_folder_name("BATCH-X-00001", 3)
            == activity_local_name("BATCH-X-00001", 3)
        )


# ============================================================================
# ModelGenFile + build_model_gen_files
# ============================================================================

class TestModelGenFile:

    def test_dataclass_holds_fields(self, tmp_path):
        f = ModelGenFile(
            uri_suffix="NPZ",
            path=tmp_path / "thing.npz",
            file_format="NPZ",
        )
        assert f.uri_suffix == "NPZ"
        assert f.path == tmp_path / "thing.npz"
        assert f.file_format == "NPZ"
        assert f.applies_to_phase is None

    def test_applies_to_phase_optional(self, tmp_path):
        f = ModelGenFile(
            uri_suffix="STL_Phase1", path=tmp_path / "p1.stl",
            file_format="STL", applies_to_phase="dyn:SS316",
        )
        assert f.applies_to_phase == "dyn:SS316"


class TestBuildModelGenFiles:

    def test_kfile_only(self, tmp_path):
        files = build_model_gen_files({"kfile": [tmp_path / "x.k"]})
        assert len(files) == 1
        assert files[0].uri_suffix == "KFile"
        assert files[0].file_format == "KFILE"
        assert files[0].applies_to_phase is None

    def test_npz_only(self, tmp_path):
        files = build_model_gen_files({"npz": [tmp_path / "x.npz"]})
        assert len(files) == 1
        assert files[0].uri_suffix == "NPZ"
        assert files[0].file_format == "NPZ"

    def test_stl_per_phase_with_phase_uris(self, tmp_path):
        files = build_model_gen_files(
            {"stl": [tmp_path / "p1.stl", tmp_path / "p2.stl"]},
            phase_uris=("dyn:SS316", "dyn:A356"),
        )
        assert len(files) == 2
        assert files[0].uri_suffix == "STL_Phase1"
        assert files[0].applies_to_phase == "dyn:SS316"
        assert files[1].uri_suffix == "STL_Phase2"
        assert files[1].applies_to_phase == "dyn:A356"

    def test_stl_without_phase_uris(self, tmp_path):
        """Phase URIs default to None when not supplied."""
        files = build_model_gen_files(
            {"stl": [tmp_path / "p1.stl", tmp_path / "p2.stl"]},
        )
        assert all(f.applies_to_phase is None for f in files)

    def test_obj_per_phase(self, tmp_path):
        files = build_model_gen_files(
            {"obj": [tmp_path / "p1.obj", tmp_path / "p2.obj"]},
            phase_uris=("dyn:M1", None),
        )
        assert [f.uri_suffix for f in files] == ["OBJ_Phase1", "OBJ_Phase2"]
        assert files[0].applies_to_phase == "dyn:M1"
        assert files[1].applies_to_phase is None

    def test_deterministic_order(self, tmp_path):
        """kfile, npz, stl (per-phase), obj (per-phase) — stable across runs."""
        files = build_model_gen_files({
            "obj": [tmp_path / "o1.obj"],
            "stl": [tmp_path / "s1.stl"],
            "npz": [tmp_path / "x.npz"],
            "kfile": [tmp_path / "x.k"],
        })
        assert [f.uri_suffix for f in files] == [
            "KFile", "NPZ", "STL_Phase1", "OBJ_Phase1",
        ]

    def test_empty_export_paths(self):
        assert build_model_gen_files({}) == []


# ============================================================================
# get_phase_uris_for_design — walks design --hasPhaseDescription--> pd
# ============================================================================

class TestGetPhaseUrisForDesign:

    def test_design_with_phase_description(self):
        """Synthetic design ttl referencing a PhaseDescription with two phase
        materials → both URIs returned."""
        g = Graph()
        g.parse(data=dedent("""\
            @prefix dyn: <https://dynamat.utep.edu/ontology#> .
            dyn:DesignA dyn:hasPhaseDescription dyn:PD1 .
            dyn:PD1 dyn:hasPhase1Material dyn:SS316 ;
                    dyn:hasPhase2Material dyn:A356 .
        """), format="turtle")
        phase1, phase2 = get_phase_uris_for_design(f"{DYN_NS}DesignA", g)
        assert phase1 == f"{DYN_NS}SS316"
        assert phase2 == f"{DYN_NS}A356"

    def test_design_without_phase_description(self):
        """Monolithic designs (no PhaseDescription) → (None, None)."""
        g = Graph()
        g.parse(data=dedent("""\
            @prefix dyn: <https://dynamat.utep.edu/ontology#> .
            dyn:MonoA dyn:hasDesignMaterial dyn:SS316 .
        """), format="turtle")
        assert get_phase_uris_for_design(f"{DYN_NS}MonoA", g) == (None, None)

    def test_design_with_partial_phase_description(self):
        """Phase description with only phase1 → (phase1_uri, None)."""
        g = Graph()
        g.parse(data=dedent("""\
            @prefix dyn: <https://dynamat.utep.edu/ontology#> .
            dyn:DesignB dyn:hasPhaseDescription dyn:PDb .
            dyn:PDb dyn:hasPhase1Material dyn:SS316 .
        """), format="turtle")
        phase1, phase2 = get_phase_uris_for_design(f"{DYN_NS}DesignB", g)
        assert phase1 == f"{DYN_NS}SS316"
        assert phase2 is None


# ============================================================================
# qv — QuantityValue payload builder
# ============================================================================

class TestQvBuilder:

    def test_minimal_with_unit_only(self):
        payload = qv(6.35, "unit:MilliM")
        assert payload["value"] == 6.35
        assert payload["unit"] == "unit:MilliM"
        assert payload["pattern"] == "quantity_value"
        assert "quantity_kind" not in payload

    def test_with_quantity_kind(self):
        payload = qv(6.35, "unit:MilliM", quantity_kind="qkdv:Length")
        assert payload["quantity_kind"] == "qkdv:Length"

    def test_value_coerced_to_float(self):
        payload = qv(42, "unit:M")
        assert payload["value"] == 42.0
        assert isinstance(payload["value"], float)

    def test_pattern_tag_present(self):
        """Pattern tag is the discriminator add_value_to_graph uses to
        route the dict to create_quantity_value."""
        payload = qv(1.0, "unit:M")
        assert payload["pattern"] == "quantity_value"


# ============================================================================
# DesignFileInfo dataclass
# ============================================================================

class TestDesignFileInfo:

    def test_holds_four_fields(self):
        info = DesignFileInfo(
            path=Path("/tmp/d.ttl"),
            design_uri="dyn:Lattice_A",
            name="Lattice_A",
            class_uri=f"{DYN_NS}LatticeDesign",
        )
        assert info.path == Path("/tmp/d.ttl")
        assert info.design_uri == "dyn:Lattice_A"
        assert info.name == "Lattice_A"
        assert info.class_uri == f"{DYN_NS}LatticeDesign"

    def test_equality_is_value_based(self):
        a = DesignFileInfo(Path("x"), "u", "n", "c")
        b = DesignFileInfo(Path("x"), "u", "n", "c")
        assert a == b


# ============================================================================
# scan_design_files
# ============================================================================

def _write_lattice_design_ttl(folder: Path, name: str) -> Path:
    path = folder / f"{name}.ttl"
    ttl = dedent(f"""\
        @prefix dyn: <https://dynamat.utep.edu/ontology#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

        dyn:{name} rdf:type dyn:LatticeDesign .
        """)
    path.write_text(ttl)
    return path


def _write_monolithic_design_ttl(folder: Path, name: str) -> Path:
    path = folder / f"{name}.ttl"
    ttl = dedent(f"""\
        @prefix dyn: <https://dynamat.utep.edu/ontology#> .
        @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

        dyn:{name} rdf:type dyn:MonolithicDesign .
        """)
    path.write_text(ttl)
    return path


class TestScanDesignFiles:

    def test_missing_dir_returns_empty(self, tmp_path):
        nonexistent = tmp_path / "absent"
        assert scan_design_files(nonexistent) == []

    def test_empty_dir_returns_empty(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert scan_design_files(empty) == []

    def test_discovers_lattice_design(self, tmp_path):
        designs = tmp_path / "designs"
        designs.mkdir()
        _write_lattice_design_ttl(designs, "Lattice_A")
        result = scan_design_files(designs)
        assert len(result) == 1
        assert result[0].name == "Lattice_A"
        assert result[0].class_uri == f"{DYN_NS}LatticeDesign"
        assert result[0].design_uri == f"{DYN_NS}Lattice_A"

    def test_discovers_monolithic_design(self, tmp_path):
        designs = tmp_path / "designs"
        designs.mkdir()
        _write_monolithic_design_ttl(designs, "Mono_B")
        result = scan_design_files(designs)
        assert len(result) == 1
        assert result[0].class_uri == f"{DYN_NS}MonolithicDesign"

    def test_discovers_both_kinds_in_same_dir(self, tmp_path):
        designs = tmp_path / "designs"
        designs.mkdir()
        _write_lattice_design_ttl(designs, "Lat")
        _write_monolithic_design_ttl(designs, "Mono")
        result = scan_design_files(designs)
        assert len(result) == 2
        class_uris = {r.class_uri for r in result}
        assert class_uris == {f"{DYN_NS}LatticeDesign", f"{DYN_NS}MonolithicDesign"}

    def test_skips_unparsable_ttl(self, tmp_path):
        designs = tmp_path / "designs"
        designs.mkdir()
        _write_lattice_design_ttl(designs, "Good")
        (designs / "broken.ttl").write_text("this is not turtle {{{")
        result = scan_design_files(designs)
        # Good file is found; broken one is silently skipped (logged)
        assert len(result) == 1
        assert result[0].name == "Good"

    def test_skips_ttl_without_design_class(self, tmp_path):
        """A .ttl with no dyn:LatticeDesign / dyn:MonolithicDesign
        individual is silently skipped — not all TTLs in a designs dir
        are designs."""
        designs = tmp_path / "designs"
        designs.mkdir()
        unrelated = designs / "other.ttl"
        unrelated.write_text(dedent("""\
            @prefix dyn: <https://dynamat.utep.edu/ontology#> .
            @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
            dyn:Foo rdf:type dyn:Material .
        """))
        result = scan_design_files(designs)
        assert result == []
