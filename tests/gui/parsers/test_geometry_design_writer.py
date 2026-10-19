"""Unit tests for dynamat.gui.parsers.geometry_design_writer build-only surface.

Targets the two new public ``build_*_graph`` methods on
:class:`GeometryDesignWriter` that back the TTL preview pane in
:class:`LatticeDesignFormWidget`. These methods construct the in-memory
graph for a design without running SHACL or persisting to disk, so a
partially-filled form can be rendered to Turtle. The write-path
methods (``write_lattice_design`` / ``write_lattice_design_from_form_data``
/ ``write_monolithic_design``) are still validated end-to-end by the
existing smoke / integration tooling — this file covers only the new
build-only surface.

Validates that:
- ``build_monolithic_design_graph`` with ``material_uri=None`` and no
  extra metadata emits only the class triple (preview-friendly partial
  rendering).
- ``build_monolithic_design_graph`` with a material URI plus the standard
  provenance trio emits the class triple, ``dyn:hasDesignMaterial``, and
  the three creation-metadata triples.
- ``build_lattice_design_graph_from_form_data`` with sparse form data
  emits the always-emit defaults required by the ontology pass
  (orientation hkl zeros, origin offset frac zeros, ``hasNodeRadiusFraction = 0``
  on strut-family topologies).
- ``build_lattice_design_graph_from_form_data`` with
  ``phase_description_uri=None`` omits the ``dyn:hasPhaseDescription``
  triple entirely (preview-friendly partial rendering).
- ``build_lattice_design_graph_from_form_data`` drops the four
  denormalised phase fields surfaced read-only by ``gui:design_c005``
  regardless of phase-description state — those fields are only ever
  visual confirmation for the user, never written to disk on a
  LatticeDesign.
- ``write_design_graph`` returns ``(None, gate)`` and writes nothing when
  the gate blocks or on a dry run, and ``(path, gate)`` after a save that
  bumped the disk-reload count; the ``write_*`` methods built on it still
  raise ``ValueError`` on a blocked gate.  (A gated save that passes needs
  a catalog material: ``tests/services/test_designs.py`` covers it.)
"""

import pytest
from rdflib import Literal, URIRef

from dynamat.gui.parsers.geometry_design_writer import GeometryDesignWriter


DYN_NS = "https://dynamat.utep.edu/ontology#"
RDF_TYPE = URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="session")
def writer(ontology_manager):
    """Single GeometryDesignWriter for the session — backed by the shared OM."""
    return GeometryDesignWriter(ontology_manager)


# ============================================================================
# Monolithic build path
# ============================================================================

class TestBuildMonolithicDesignGraph:
    """Cover ``GeometryDesignWriter.build_monolithic_design_graph``."""

    def test_empty_material_emits_only_class_triple(self, writer):
        graph = writer.build_monolithic_design_graph(
            name="TestEmpty", material_uri=None, extra_metadata=None,
        )
        subject = URIRef(DYN_NS + "TestEmpty")
        triples = list(graph.triples((subject, None, None)))
        assert triples == [(
            subject, RDF_TYPE, URIRef(DYN_NS + "MonolithicDesign"),
        )]

    def test_empty_material_omits_design_material_predicate(self, writer):
        graph = writer.build_monolithic_design_graph(
            name="TestEmpty", material_uri=None, extra_metadata=None,
        )
        subject = URIRef(DYN_NS + "TestEmpty")
        predicate = URIRef(DYN_NS + "hasDesignMaterial")
        assert list(graph.triples((subject, predicate, None))) == []

    def test_material_uri_stamped_as_object_property(self, writer):
        graph = writer.build_monolithic_design_graph(
            name="Test01", material_uri="dyn:A356", extra_metadata=None,
        )
        subject = URIRef(DYN_NS + "Test01")
        predicate = URIRef(DYN_NS + "hasDesignMaterial")
        objects = [o for _, _, o in graph.triples((subject, predicate, None))]
        assert objects == [URIRef(DYN_NS + "A356")]

    def test_extra_metadata_propagates_provenance_trio(self, writer):
        graph = writer.build_monolithic_design_graph(
            name="Test01",
            material_uri="dyn:A356",
            extra_metadata={
                "dyn:hasAppVersion": "0.1.0",
                "dyn:hasCreatedBy": "dyn:User_ErwinCazares",
                "dyn:hasCreatedDate": "2026-05-23T14:01:57.725713",
            },
        )
        subject = URIRef(DYN_NS + "Test01")

        version_objs = list(graph.objects(subject, URIRef(DYN_NS + "hasAppVersion")))
        assert [str(o) for o in version_objs] == ["0.1.0"]

        creator_objs = list(graph.objects(subject, URIRef(DYN_NS + "hasCreatedBy")))
        assert creator_objs == [URIRef(DYN_NS + "User_ErwinCazares")]

        date_objs = list(graph.objects(subject, URIRef(DYN_NS + "hasCreatedDate")))
        assert [str(o) for o in date_objs] == ["2026-05-23T14:01:57.725713"]


# ============================================================================
# Lattice build path
# ============================================================================

class TestBuildLatticeDesignGraphFromFormData:
    """Cover ``GeometryDesignWriter.build_lattice_design_graph_from_form_data``."""

    def test_sparse_form_emits_orientation_zero_defaults(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={DYN_NS + "hasLatticeType": DYN_NS + "MonoclinicCLattice"},
            name="MonoPreview",
            phase_description_uri="dyn:PhaseDescription_SS316_33_A356_66",
        )
        subject = URIRef(DYN_NS + "MonoPreview")
        for axis in ("H", "K", "L"):
            objs = list(graph.objects(
                subject, URIRef(DYN_NS + f"hasOrientation{axis}"),
            ))
            assert objs == [Literal(0)], f"hasOrientation{axis} not at zero default"

    def test_sparse_form_emits_origin_offset_zero_defaults(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={DYN_NS + "hasLatticeType": DYN_NS + "MonoclinicCLattice"},
            name="MonoPreview",
            phase_description_uri="dyn:PhaseDescription_SS316_33_A356_66",
        )
        subject = URIRef(DYN_NS + "MonoPreview")
        for axis in ("X", "Y", "Z"):
            objs = list(graph.objects(
                subject, URIRef(DYN_NS + f"hasOriginOffsetFrac{axis}"),
            ))
            assert len(objs) == 1, f"hasOriginOffsetFrac{axis} missing"
            assert float(objs[0]) == 0.0

    def test_strut_topology_emits_zero_node_radius_default(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={DYN_NS + "hasLatticeType": DYN_NS + "MonoclinicCLattice"},
            name="MonoPreview",
            phase_description_uri="dyn:PhaseDescription_SS316_33_A356_66",
        )
        subject = URIRef(DYN_NS + "MonoPreview")
        objs = list(graph.objects(subject, URIRef(DYN_NS + "hasNodeRadiusFraction")))
        assert len(objs) == 1
        assert float(objs[0]) == 0.0

    def test_tpms_topology_omits_node_radius(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={DYN_NS + "hasLatticeType": DYN_NS + "GyroidLattice"},
            name="GyroidPreview",
            phase_description_uri="dyn:PhaseDescription_SS316_33_A356_66",
        )
        subject = URIRef(DYN_NS + "GyroidPreview")
        objs = list(graph.objects(subject, URIRef(DYN_NS + "hasNodeRadiusFraction")))
        assert objs == []

    def test_none_phase_description_omits_link_triple(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={DYN_NS + "hasLatticeType": DYN_NS + "MonoclinicCLattice"},
            name="MonoPreview",
            phase_description_uri=None,
        )
        subject = URIRef(DYN_NS + "MonoPreview")
        objs = list(graph.objects(subject, URIRef(DYN_NS + "hasPhaseDescription")))
        assert objs == []

    def test_phase_description_uri_overrides_form_data(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={
                DYN_NS + "hasLatticeType": DYN_NS + "MonoclinicCLattice",
                DYN_NS + "hasPhaseDescription": "dyn:WrongPD",
            },
            name="MonoPreview",
            phase_description_uri="dyn:PhaseDescription_SS316_33_A356_66",
        )
        subject = URIRef(DYN_NS + "MonoPreview")
        objs = list(graph.objects(subject, URIRef(DYN_NS + "hasPhaseDescription")))
        assert objs == [URIRef(DYN_NS + "PhaseDescription_SS316_33_A356_66")]

    def test_denormalised_phase_fields_dropped_when_pd_supplied(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={
                DYN_NS + "hasLatticeType": DYN_NS + "MonoclinicCLattice",
                DYN_NS + "hasPhase1Material": "dyn:SS316",
                DYN_NS + "hasPhase2Material": "dyn:A356",
                DYN_NS + "hasPhase1VolumeFraction": 0.33,
                DYN_NS + "hasPhase2VolumeFraction": 0.67,
            },
            name="MonoPreview",
            phase_description_uri="dyn:PhaseDescription_SS316_33_A356_66",
        )
        subject = URIRef(DYN_NS + "MonoPreview")
        for redundant in (
            "hasPhase1Material", "hasPhase2Material",
            "hasPhase1VolumeFraction", "hasPhase2VolumeFraction",
        ):
            objs = list(graph.objects(subject, URIRef(DYN_NS + redundant)))
            assert objs == [], f"{redundant} should not be written on LatticeDesign"

    def test_denormalised_phase_fields_dropped_when_pd_omitted(self, writer):
        graph = writer.build_lattice_design_graph_from_form_data(
            form_data={
                DYN_NS + "hasLatticeType": DYN_NS + "MonoclinicCLattice",
                DYN_NS + "hasPhase1Material": "dyn:SS316",
                DYN_NS + "hasPhase2Material": "dyn:A356",
            },
            name="MonoPreview",
            phase_description_uri=None,
        )
        subject = URIRef(DYN_NS + "MonoPreview")
        for redundant in ("hasPhase1Material", "hasPhase2Material"):
            objs = list(graph.objects(subject, URIRef(DYN_NS + redundant)))
            assert objs == []


# ============================================================================
# Save tail
# ============================================================================

class TestWriteDesignGraph:
    """Cover ``GeometryDesignWriter.write_design_graph`` (gate, dry run, save)."""

    def _graph(self, writer):
        # No provenance stamps: dyn:ProvenanceStampRequiredShape blocks it.
        return writer.build_monolithic_design_graph(name="WDG_Test", material_uri=None)

    def test_blocked_gate_writes_nothing(self, writer, tmp_path):
        path, gate = writer.write_design_graph(
            self._graph(writer), tmp_path / "WDG_Test.ttl", context="test",
        )
        assert path is None
        assert gate.has_blocking_issues()
        assert not (tmp_path / "WDG_Test.ttl").exists()

    def test_dry_run_writes_nothing(self, writer, tmp_path):
        path, gate = writer.write_design_graph(
            self._graph(writer), tmp_path / "WDG_Test.ttl", context="test",
            dry_run=True, skip_validation=True,
        )
        assert path is None and gate.conforms
        assert not (tmp_path / "WDG_Test.ttl").exists()

    def test_save_writes_and_bumps(self, writer, tmp_path):
        before = writer.ontology.disk_reload_count
        target = tmp_path / "sub" / "WDG_Test.ttl"
        path, gate = writer.write_design_graph(
            self._graph(writer), target, context="test", skip_validation=True,
        )
        assert path == target and target.exists()
        assert writer.ontology.disk_reload_count == before + 1

    def test_write_methods_still_raise_on_a_blocked_gate(self, writer, tmp_path):
        with pytest.raises(ValueError, match="SHACL validation blocked"):
            writer.write_monolithic_design(
                name="WDG_Test", material_uri=f"{DYN_NS}NoSuchMaterial", output_dir=tmp_path,
            )
        assert not (tmp_path / "WDG_Test.ttl").exists()
