"""Unit tests for dynamat.gui.parsers.lattice_writer_helpers (pure-logic surface).

The lattice writer pass is deferred until the lattice_generation module
settles (per MEMORY.md). This test file covers only the pure-logic
helpers that are unaffected by that ongoing work: URI lookups via
``dyn:hasCodeName``, shape-URI / pipeline-string round-trips, the
sequential ``_model_{NNN}.ttl`` discovery, the ``qv`` payload builder,
the ``DesignFileInfo`` dataclass, and ``scan_design_files``.

The form-data builders (``lattice_design_form_data``,
``lattice_instance_form_data``, ``monolithic_*_form_data``,
``load_lattice_design_fields``, ``load_monolithic_design_material``,
``artifact_form_data``) are deferred — they require ``LatticeConfig``
inputs and assume the lattice-generation module is stable.

Validates that:
- ``code_name_to_uri`` + topology / rasterizer / symmetry / export-format
  variants resolve known code names to their ontology URIs using the
  real ontology graph; unknown code names raise.
- ``shape_uri_to_pipeline`` handles full URI, prefixed form, and the
  no-ns_manager fallback; unsupported shapes raise.
- ``pipeline_to_shape_uri`` is the inverse, with the same error contract.
- ``next_model_number`` finds the next free 3-digit slot, returns 1 for
  empty / missing dirs, and skips files that don't match the pattern.
- ``model_filename`` emits the canonical zero-padded filename.
- ``qv`` payload always carries ``value`` + ``unit`` + ``pattern``;
  quantity_kind is optional.
- ``uri_to_code_name`` is the inverse of ``code_name_to_uri``.
- ``DesignFileInfo`` dataclass holds the four documented fields.
- ``scan_design_files`` returns ``[]`` for missing dirs and recognises
  Lattice / Monolithic design files.
"""

from pathlib import Path
from textwrap import dedent

import pytest
from rdflib import Graph, URIRef

from dynamat.gui.parsers.lattice_writer_helpers import (
    DesignFileInfo,
    SHAPE_URI_TO_PIPELINE,
    PIPELINE_TO_SHAPE_URI,
    code_name_to_uri,
    export_format_to_uri,
    model_filename,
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
# next_model_number + model_filename
# ============================================================================

class TestNextModelNumber:

    def test_missing_dir_returns_one(self, tmp_path):
        nonexistent = tmp_path / "absent"
        assert next_model_number(nonexistent, "BATCH-X-00001") == 1

    def test_empty_dir_returns_one(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert next_model_number(empty, "BATCH-X-00001") == 1

    def test_returns_next_after_existing(self, tmp_path):
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "BATCH-X-00001_model_001.ttl").write_text("")
        (folder / "BATCH-X-00001_model_002.ttl").write_text("")
        assert next_model_number(folder, "BATCH-X-00001") == 3

    def test_fills_gaps(self, tmp_path):
        """If 1 and 3 exist, next is 2 (smallest unused)."""
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "BATCH-X-00001_model_001.ttl").write_text("")
        (folder / "BATCH-X-00001_model_003.ttl").write_text("")
        assert next_model_number(folder, "BATCH-X-00001") == 2

    def test_ignores_other_base_ids(self, tmp_path):
        folder = tmp_path / "scan"
        folder.mkdir()
        (folder / "OTHER-Y-00099_model_001.ttl").write_text("")
        # Different base_id — does NOT count toward our counter
        assert next_model_number(folder, "BATCH-X-00001") == 1

    def test_ignores_non_matching_files(self, tmp_path):
        folder = tmp_path / "scan"
        folder.mkdir()
        # Not a _model_{NNN}.ttl file
        (folder / "BATCH-X-00001_other.ttl").write_text("")
        (folder / "BATCH-X-00001_model_abc.ttl").write_text("")  # non-digit
        assert next_model_number(folder, "BATCH-X-00001") == 1


class TestModelFilename:

    def test_zero_padded_three_digits(self):
        assert model_filename("BATCH-X-00001", 1) == "BATCH-X-00001_model_001.ttl"
        assert model_filename("BATCH-X-00001", 42) == "BATCH-X-00001_model_042.ttl"
        assert model_filename("BATCH-X-00001", 999) == "BATCH-X-00001_model_999.ttl"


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
