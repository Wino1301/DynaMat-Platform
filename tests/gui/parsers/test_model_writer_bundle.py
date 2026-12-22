"""Bundle-graph tests for dynamat.gui.parsers.model_writer.

Covers the private bundle assembler :func:`_build_model_bundle_graph`
without spinning up a real generation pipeline.  Synthetic
:class:`ModelGenFile` records + minimal form-data dicts feed the
assembler directly, so we can assert the produced graph shape (URIs,
predicates, AnalysisFile per-file metadata, PROV-O edges) cheaply.

End-to-end "real generator → SHACL → saved ttl" coverage is exercised
by hand-run smoke scripts; tests here keep to the unit-level surface.

Validates:

- The three-node bundle shape: one :class:`dyn:ModelGenerationActivity`,
  one Model instance, N :class:`dyn:ModelGenArtifact` files.
- ``prov:used`` → design and batch (optional),
  ``prov:generated`` → Model, ``prov:wasGeneratedBy`` back-links on
  both the Model and every file.
- ``dyn:hasAnalysisFile`` attaches every file to the Activity.
- Per-file ``dyn:hasFilePath`` is folder-relative POSIX,
  ``dyn:hasFileFormat`` / ``dyn:hasFileName`` / ``dyn:hasFileSize``
  populated, and ``dyn:appliesToPhase`` emitted only when supplied.
- Provenance stamps (``dyn:hasCreatedBy`` / ``hasCreatedDate`` /
  ``hasAppVersion``) appear on the Activity when the operator URI
  is set, and on the Model too (both are stamp-scope records, H8);
  the operator is ``dyn:hasUser`` and mirrors ``dyn:hasCreatedBy``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from rdflib import Literal, URIRef
from rdflib.namespace import RDF

from dynamat.gui.parsers import rdf_core
from dynamat.gui.parsers.lattice_writer_helpers import MeshStats, ModelGenFile
from dynamat.gui.parsers.model_writer import (
    _activity_extra,
    _build_model_bundle_graph,
)


DYN = "https://dynamat.utep.edu/ontology#"
PROV = "http://www.w3.org/ns/prov#"


@pytest.fixture
def staged_files(tmp_path):
    """Three synthetic files (NPZ + 2 STLs per phase) sized at write time."""
    activity_dir = tmp_path / "BATCH_X_ModelGen_001"
    activity_dir.mkdir()
    npz = activity_dir / "BATCH_X_Model_001.npz"
    npz.write_bytes(b"\x00" * 128)
    s1 = activity_dir / "lattice_Phase1.stl"
    s1.write_bytes(b"\x00" * 256)
    s2 = activity_dir / "lattice_Phase2.stl"
    s2.write_bytes(b"\x00" * 512)
    return activity_dir, [
        ModelGenFile(uri_suffix="NPZ", path=npz, file_format="NPZ"),
        ModelGenFile(
            uri_suffix="STL_Phase1", path=s1, file_format="STL",
            applies_to_phase=f"{DYN}SS316",
        ),
        ModelGenFile(
            uri_suffix="STL_Phase2", path=s2, file_format="STL",
            applies_to_phase=f"{DYN}A356",
        ),
    ]


@pytest.fixture
def activity_extra():
    start = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 5, 24, 12, 0, 5, tzinfo=timezone.utc)
    return _activity_extra(
        start_time=start, end_time=end,
        operator_uri="dyn:User_TestUser",
        max_workers=2,
        app_version="0.1.0-test",
    )


def _build(graph_inputs, ontology_manager):
    """Thin wrapper to keep call sites readable."""
    return _build_model_bundle_graph(
        ontology_manager=ontology_manager,
        **graph_inputs,
    )


class TestBundleShape:

    def test_three_named_individuals_plus_files(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={
                    "dyn:usedDesign": "dyn:GyrTest_001",
                },
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri="dyn:BATCH_X",
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )

        activity = URIRef(f"{DYN}BATCH_X_ModelGen_001")
        model = URIRef(f"{DYN}BATCH_X_Model_001")
        files_uris = [URIRef(f"{DYN}BATCH_X_Model_001_{s}")
                      for s in ("NPZ", "STL_Phase1", "STL_Phase2")]

        # Type assertions
        assert (activity, RDF.type, URIRef(f"{DYN}ModelGenerationActivity")) in g
        assert (model, RDF.type, URIRef(f"{DYN}LatticeManufacturingInstance")) in g
        for f_uri in files_uris:
            assert (f_uri, RDF.type, URIRef(f"{DYN}ModelGenArtifact")) in g

    def test_activity_prov_edges(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri="dyn:BATCH_X",
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        activity = URIRef(f"{DYN}BATCH_X_ModelGen_001")
        model = URIRef(f"{DYN}BATCH_X_Model_001")

        assert (activity, URIRef(f"{PROV}used"), URIRef(f"{DYN}GyrTest_001")) in g
        assert (activity, URIRef(f"{PROV}generated"), model) in g
        assert (activity, URIRef(f"{PROV}used"), URIRef(f"{DYN}BATCH_X")) in g

    def test_batch_optional(
        self, ontology_manager, staged_files, activity_extra,
    ):
        """Without batch_uri the run uses the design only."""
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        activity = URIRef(f"{DYN}BATCH_X_ModelGen_001")
        assert list(g.objects(activity, URIRef(f"{PROV}used"))) == [URIRef(f"{DYN}GyrTest_001")]

    def test_model_back_link(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        model = URIRef(f"{DYN}BATCH_X_Model_001")
        activity = URIRef(f"{DYN}BATCH_X_ModelGen_001")
        assert (model, URIRef(f"{PROV}wasGeneratedBy"), activity) in g

    def test_model_carries_the_activity_stamps(
        self, ontology_manager, staged_files, activity_extra,
    ):
        """The Model node is stamped like its Activity (review finding H8).

        A stored ``dyn:MonolithicManufacturingInstance`` had no stamps:
        the writer stamped only the Activity. The Model is a
        ``dyn:Entity``, so ``dyn:ProvenanceStampRequiredShape`` requires them.
        """
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:MonolithicManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        model = URIRef(f"{DYN}BATCH_X_Model_001")
        activity = URIRef(f"{DYN}BATCH_X_ModelGen_001")
        for local in ("hasCreatedBy", "hasCreatedDate", "hasAppVersion"):
            pred = URIRef(f"{DYN}{local}")
            assert list(g.objects(model, pred)) == list(g.objects(activity, pred)) != []
        # The code stamps name a computation: the Activity only.
        assert list(g.objects(activity, URIRef(f"{DYN}hasSoftware"))) == [
            URIRef(f"{DYN}DynaMat_Platform")]
        for local in ("hasSoftware", "hasAppCommit", "hasUncommittedChanges"):
            assert list(g.objects(model, URIRef(f"{DYN}{local}"))) == []
        # The operator stays on the Activity only.
        assert list(g.objects(activity, URIRef(f"{DYN}hasUser"))) == [
            URIRef(f"{DYN}User_TestUser")
        ]
        assert list(g.objects(model, URIRef(f"{DYN}hasUser"))) == []
        assert list(g.triples((None, URIRef(f"{DYN}hasOperator"), None))) == []

    def test_files_attached_via_has_analysis_file(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        activity = URIRef(f"{DYN}BATCH_X_ModelGen_001")
        attached = list(g.objects(activity, URIRef(f"{DYN}hasAnalysisFile")))
        assert len(attached) == 3
        names = {str(o).rsplit("#", 1)[-1] for o in attached}
        assert names == {
            "BATCH_X_Model_001_NPZ",
            "BATCH_X_Model_001_STL_Phase1",
            "BATCH_X_Model_001_STL_Phase2",
        }


class TestHasModelBatchEmission:
    """Verify the manufacturing-only gating of ``dyn:hasModelBatch``.

    Manufacturing flows emit a denormalised ``Model → Batch`` link so
    the entity-selector grid can surface the batch column without
    traversing the parent Activity's ``prov:used``.  FEA
    flows leave it off — the batch is reachable via the specimen's
    ``isMemberOfBatch`` edge, and an extra denormalised hop here would
    be redundant + would mint a spurious manufacturing-style link off
    a per-specimen instance.
    """

    def test_emitted_when_flag_true_and_batch_present(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri="dyn:BATCH_X",
                activity_form_data_extra=activity_extra,
                emit_model_batch_link=True,
            ),
            ontology_manager,
        )
        model = URIRef(f"{DYN}BATCH_X_Model_001")
        batch = URIRef(f"{DYN}BATCH_X")
        assert (model, URIRef(f"{DYN}hasModelBatch"), batch) in g

    def test_omitted_when_flag_false_even_with_batch(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:ModelInstance",
                instance_form_data={
                    "dyn:usedDesign": "dyn:GyrTest_001",
                    "dyn:wasDerivedFromSpecimen": "dyn:DYNML_SS316A356_0001",
                },
                activity_local="DYNML_SS316A356_0001_ModelGen_001",
                model_local="DYNML_SS316A356_0001_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri="dyn:BATCH_X",
                activity_form_data_extra=activity_extra,
                # emit_model_batch_link defaults to False
            ),
            ontology_manager,
        )
        model = URIRef(f"{DYN}DYNML_SS316A356_0001_Model_001")
        # Zero hasModelBatch triples on the FEA model.
        assert list(g.objects(model, URIRef(f"{DYN}hasModelBatch"))) == []
        # But the Activity still names it (separate edge).
        activity = URIRef(f"{DYN}DYNML_SS316A356_0001_ModelGen_001")
        assert (activity, URIRef(f"{PROV}used"), URIRef(f"{DYN}BATCH_X")) in g

    def test_omitted_when_flag_true_but_batch_none(
        self, ontology_manager, staged_files, activity_extra,
    ):
        """Flag-on but no batch URI: still no triple (nothing to point at)."""
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
                emit_model_batch_link=True,
            ),
            ontology_manager,
        )
        model = URIRef(f"{DYN}BATCH_X_Model_001")
        assert list(g.objects(model, URIRef(f"{DYN}hasModelBatch"))) == []


class TestPerFileMetadata:

    def test_relative_paths_folder_relative_posix(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        npz_node = URIRef(f"{DYN}BATCH_X_Model_001_NPZ")
        paths = list(g.objects(npz_node, URIRef(f"{DYN}hasFilePath")))
        assert len(paths) == 1
        # Just the filename, no leading slash, no drive letter — proves
        # the relative path computation hit relative_to(activity_folder).
        assert str(paths[0]) == "BATCH_X_Model_001.npz"

    def test_file_format_recorded(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        for suffix, expected in (
            ("NPZ", "NPZ"), ("STL_Phase1", "STL"), ("STL_Phase2", "STL"),
        ):
            node = URIRef(f"{DYN}BATCH_X_Model_001_{suffix}")
            fmt = list(g.objects(node, URIRef(f"{DYN}hasFileFormat")))
            assert len(fmt) == 1
            assert str(fmt[0]) == expected

    def test_file_size_recorded_for_existing_files(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        npz_node = URIRef(f"{DYN}BATCH_X_Model_001_NPZ")
        sizes = list(g.objects(npz_node, URIRef(f"{DYN}hasFileSize")))
        assert len(sizes) == 1
        assert int(sizes[0]) == 128  # matches the fixture's write_bytes

    def test_checksum_of_each_file(
        self, ontology_manager, staged_files, activity_extra,
    ):
        """A file's node carries its SHA-256, so a simulation can name the mesh it read."""
        import hashlib

        from dynamat.ontology.payload_checksum import read_checksums

        activity_dir, files = staged_files
        files[1].digest = "e" * 64  # given: the file is not at its path yet
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        assert read_checksums(g, URIRef(f"{DYN}BATCH_X_Model_001_NPZ")) == {
            hashlib.sha256(b"\x00" * 128).hexdigest()}
        assert read_checksums(g, URIRef(f"{DYN}BATCH_X_Model_001_STL_Phase1")) == {"e" * 64}

    def test_staged_files_give_size_and_checksum(self, tmp_path):
        """The bundle is built before the files move: both come from the staged file."""
        from dynamat.gui.parsers.model_writer import _staged_model_files
        from dynamat.ontology.payload_checksum import digest_file

        staged = tmp_path / "stage"
        staged.mkdir()
        kfile = staged / "model_000.k"
        kfile.write_text("*KEYWORD\n*END\n", encoding="utf-8")
        slot = tmp_path / "BATCH_X_ModelGen_002"
        files, _, moves = _staged_model_files({"kfile": [kfile]}, slot, 2)
        assert moves == [(kfile, slot / "Model_002.k")]
        assert (files[0].size_bytes, files[0].digest) == (kfile.stat().st_size, digest_file(kfile))

    def test_applies_to_phase_only_when_supplied(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        # NPZ is not phase-scoped — no appliesToPhase triple.
        npz_node = URIRef(f"{DYN}BATCH_X_Model_001_NPZ")
        assert list(g.objects(npz_node, URIRef(f"{DYN}appliesToPhase"))) == []

        # STL nodes carry the phase URIs from the fixture.
        for suffix, expected in (
            ("STL_Phase1", f"{DYN}SS316"),
            ("STL_Phase2", f"{DYN}A356"),
        ):
            node = URIRef(f"{DYN}BATCH_X_Model_001_{suffix}")
            phases = list(g.objects(node, URIRef(f"{DYN}appliesToPhase")))
            assert len(phases) == 1
            assert str(phases[0]) == expected

    def test_each_file_has_prov_back_link(
        self, ontology_manager, staged_files, activity_extra,
    ):
        activity_dir, files = staged_files
        g = _build(
            dict(
                instance_class_uri="dyn:LatticeManufacturingInstance",
                instance_form_data={"dyn:usedDesign": "dyn:GyrTest_001"},
                activity_local="BATCH_X_ModelGen_001",
                model_local="BATCH_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        activity = URIRef(f"{DYN}BATCH_X_ModelGen_001")
        for suffix in ("NPZ", "STL_Phase1", "STL_Phase2"):
            node = URIRef(f"{DYN}BATCH_X_Model_001_{suffix}")
            assert (node, URIRef(f"{PROV}wasGeneratedBy"), activity) in g


class TestFEAMeshDescriptorEmission:
    """Verify per-artifact :class:`dyn:FEAMeshDescriptor` emission.

    Solid-element artifacts (k-file) carry mesh stats on the
    :class:`ModelGenFile.mesh_stats` slot; the bundle writer mints a
    BNode under ``dyn:hasMeshDescriptor``.  Surface / voxel artifacts
    leave the slot ``None`` and skip the link entirely.
    """

    @pytest.fixture
    def kfile_with_stats(self, tmp_path):
        activity_dir = tmp_path / "DYNML_X_ModelGen_001"
        activity_dir.mkdir()
        kf = activity_dir / "DYNML_X_Model_001.k"
        kf.write_bytes(b"*KEYWORD\n*END\n")
        npz = activity_dir / "DYNML_X_Model_001.npz"
        npz.write_bytes(b"\x00" * 32)
        return activity_dir, [
            ModelGenFile(
                uri_suffix="KFile", path=kf, file_format="KFILE",
                mesh_stats=MeshStats(
                    element_count=12345,
                    node_count=15000,
                    mean_element_size_mm=0.05,
                    element_type_uri="dyn:HexElement",
                ),
            ),
            # NPZ alongside — no stats, no descriptor expected.
            ModelGenFile(uri_suffix="NPZ", path=npz, file_format="NPZ"),
        ]

    def test_descriptor_emitted_for_kfile(
        self, ontology_manager, kfile_with_stats, activity_extra,
    ):
        activity_dir, files = kfile_with_stats
        g = _build(
            dict(
                instance_class_uri="dyn:ModelInstance",
                instance_form_data={
                    "dyn:usedDesign": "dyn:GyrTest_001",
                    "dyn:wasDerivedFromSpecimen": "dyn:DYNML_X",
                },
                activity_local="DYNML_X_ModelGen_001",
                model_local="DYNML_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        kfile_ref = URIRef(f"{DYN}DYNML_X_Model_001_KFile")
        has_descriptor = URIRef(f"{DYN}hasMeshDescriptor")
        descriptors = list(g.objects(kfile_ref, has_descriptor))
        assert len(descriptors) == 1
        descriptor = descriptors[0]
        # Type assertion
        assert (descriptor, RDF.type, URIRef(f"{DYN}FEAMeshDescriptor")) in g
        # Element + node counts
        assert (descriptor, URIRef(f"{DYN}hasElementCount"),
                Literal(12345)) in g
        assert (descriptor, URIRef(f"{DYN}hasNodeCount"),
                Literal(15000)) in g
        # Element type points at the HexElement individual
        assert (descriptor, URIRef(f"{DYN}hasElementType"),
                URIRef(f"{DYN}HexElement")) in g
        # Mean element size emitted as a QV BNode
        size_objs = list(g.objects(descriptor, URIRef(f"{DYN}hasMeanElementSize")))
        assert len(size_objs) == 1

    def test_descriptor_skipped_for_npz(
        self, ontology_manager, kfile_with_stats, activity_extra,
    ):
        activity_dir, files = kfile_with_stats
        g = _build(
            dict(
                instance_class_uri="dyn:ModelInstance",
                instance_form_data={
                    "dyn:usedDesign": "dyn:GyrTest_001",
                    "dyn:wasDerivedFromSpecimen": "dyn:DYNML_X",
                },
                activity_local="DYNML_X_ModelGen_001",
                model_local="DYNML_X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        npz_ref = URIRef(f"{DYN}DYNML_X_Model_001_NPZ")
        # Zero descriptor links on the NPZ artifact.
        assert list(g.objects(npz_ref, URIRef(f"{DYN}hasMeshDescriptor"))) == []

    def test_partial_stats_emit_only_what_is_present(
        self, ontology_manager, tmp_path, activity_extra,
    ):
        """A MeshStats with only some fields populated still emits a valid descriptor."""
        activity_dir = tmp_path / "X"
        activity_dir.mkdir()
        kf = activity_dir / "model.k"
        kf.write_bytes(b"")
        files = [
            ModelGenFile(
                uri_suffix="KFile", path=kf, file_format="KFILE",
                mesh_stats=MeshStats(element_count=99),  # nothing else
            ),
        ]
        g = _build(
            dict(
                instance_class_uri="dyn:ModelInstance",
                instance_form_data={
                    "dyn:usedDesign": "dyn:GyrTest_001",
                    "dyn:wasDerivedFromSpecimen": "dyn:DYNML_X",
                },
                activity_local="X_ModelGen_001",
                model_local="X_Model_001",
                activity_folder=activity_dir,
                files=files,
                design_uri="dyn:GyrTest_001",
                batch_uri=None,
                activity_form_data_extra=activity_extra,
            ),
            ontology_manager,
        )
        kfile_ref = URIRef(f"{DYN}X_Model_001_KFile")
        descriptor = next(g.objects(kfile_ref, URIRef(f"{DYN}hasMeshDescriptor")))
        # element_count present, the others absent.
        assert (descriptor, URIRef(f"{DYN}hasElementCount"), Literal(99)) in g
        assert list(g.objects(descriptor, URIRef(f"{DYN}hasNodeCount"))) == []
        assert list(g.objects(descriptor, URIRef(f"{DYN}hasMeanElementSize"))) == []
        assert list(g.objects(descriptor, URIRef(f"{DYN}hasElementType"))) == []


class TestActivityExtraStamps:

    def test_stamps_present_when_operator_set(self):
        start = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
        end = datetime(2026, 5, 24, 12, 0, 5, tzinfo=timezone.utc)
        extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri="dyn:User_X",
            max_workers=4,
            app_version="0.1.0-test",
        )
        # The operator is dyn:hasUser (H8); dyn:hasOperator is never written.
        assert extra["dyn:hasUser"] == "dyn:User_X"
        assert "dyn:hasOperator" not in extra
        # hasCreatedBy mirrors operator — single-shot run = activity author.
        assert extra["dyn:hasCreatedBy"] == "dyn:User_X"
        assert extra["dyn:hasAppVersion"] == "0.1.0-test"
        assert "dyn:hasCreatedDate" in extra
        # hasCreatedDate defaults to end_time when no created_at supplied.
        assert extra["dyn:hasCreatedDate"] == end.isoformat()

    @pytest.mark.parametrize("modified_by", [None, "dyn:User_Y"])
    def test_names_the_running_code_also_on_an_overwrite(self, pin_code, modified_by):
        # An overwrite saves a new generation run: its code is the running one.
        from dynamat.code_version import CodeState
        from dynamat.ontology.provenance import (
            DYNAMAT_PLATFORM, HAS_APP_COMMIT, HAS_SOFTWARE, HAS_UNCOMMITTED_CHANGES,
        )

        commit = "0123456789abcdef0123456789abcdef01234567"
        pin_code(CodeState(commit, uncommitted=True))
        start = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
        end = datetime(2026, 5, 24, 12, 0, 5, tzinfo=timezone.utc)
        extra = _activity_extra(
            start_time=start, end_time=end, operator_uri="dyn:User_X",
            max_workers=1, modified_by=modified_by,
            preserved_created={"dyn:hasAppVersion": "0.0.9"},
        )
        assert extra[HAS_SOFTWARE] == DYNAMAT_PLATFORM
        assert extra[HAS_APP_COMMIT] == commit
        assert extra[HAS_UNCOMMITTED_CHANGES] is True

    def test_stamps_omit_user_when_operator_none(self):
        start = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
        end = datetime(2026, 5, 24, 12, 0, 5, tzinfo=timezone.utc)
        extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri=None,
            max_workers=1,
            app_version="0.1.0-test",
        )
        # No operator → no hasUser / hasCreatedBy stamps (the save gate
        # then rejects the bundle; only previews and skip_validation
        # callers pass None).
        assert "dyn:hasUser" not in extra
        assert "dyn:hasOperator" not in extra
        assert "dyn:hasCreatedBy" not in extra
        # AppVersion + CreatedDate still recorded — they're machine
        # provenance independent of the human author.
        assert extra["dyn:hasAppVersion"] == "0.1.0-test"
        assert "dyn:hasCreatedDate" in extra

    def test_duration_uses_qv_pattern(self):
        start = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
        end = datetime(2026, 5, 24, 12, 0, 5, tzinfo=timezone.utc)
        extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri="dyn:User_X",
            max_workers=1,
        )
        dur = extra["dyn:hasGenerationDuration"]
        assert dur["pattern"] == "quantity_value"
        assert dur["unit"] == "unit:SEC"
        assert dur["value"] == 5.0


class TestActivityExtraEditMode:
    """Edit/overwrite preserves creation provenance + adds modification stamps.

    Mirrors the specimen-form save contract: an edit keeps the original
    ``hasCreatedBy`` / ``hasCreatedDate`` (from ``preserved_created``)
    and adds ``hasModifiedBy`` / ``hasModifiedDate``.
    """

    _START = datetime(2026, 6, 12, 12, 0, 0, tzinfo=timezone.utc)
    _END = datetime(2026, 6, 12, 12, 0, 5, tzinfo=timezone.utc)

    def test_preserved_created_reused_and_modified_added(self):
        preserved = {
            "dyn:hasCreatedBy": "dyn:User_Original",
            "dyn:hasCreatedDate": "2026-01-01T00:00:00+00:00",
            "dyn:hasAppVersion": "0.0.9",
        }
        extra = _activity_extra(
            start_time=self._START, end_time=self._END,
            operator_uri="dyn:User_Editor",
            max_workers=1,
            modified_by="dyn:User_Editor",
            preserved_created=preserved,
        )
        # Creation provenance taken verbatim from preserved (not re-minted).
        assert extra["dyn:hasCreatedBy"] == "dyn:User_Original"
        assert extra["dyn:hasCreatedDate"] == "2026-01-01T00:00:00+00:00"
        assert extra["dyn:hasAppVersion"] == "0.0.9"
        # Modification provenance added.
        assert extra["dyn:hasModifiedBy"] == "dyn:User_Editor"
        assert extra["dyn:hasModifiedDate"] == self._END.isoformat()
        # Operator still mirrors the active user.
        assert extra["dyn:hasUser"] == "dyn:User_Editor"

    def test_legacy_bundle_without_creation_stamps_is_credited(self):
        """An edit of a bundle that never carried creation stamps fills them.

        ``dyn:ProvenanceStampRequiredShape`` requires creator, date and version
        (H8); a pre-H8 bundle offers nothing to preserve, so the save
        credits the editing user and this save's time and version.
        """
        extra = _activity_extra(
            start_time=self._START, end_time=self._END,
            operator_uri="dyn:User_Editor",
            max_workers=1,
            modified_by="dyn:User_Editor",
            preserved_created={"dyn:hasAppVersion": "0.0.9"},
        )
        assert extra["dyn:hasCreatedBy"] == "dyn:User_Editor"
        assert extra["dyn:hasCreatedDate"] == self._END.isoformat()
        assert extra["dyn:hasAppVersion"] == "0.0.9"

    def test_modified_at_overrides_default(self):
        mod_at = datetime(2026, 6, 12, 13, 0, 0, tzinfo=timezone.utc)
        extra = _activity_extra(
            start_time=self._START, end_time=self._END,
            operator_uri="dyn:User_Editor",
            max_workers=1,
            modified_by="dyn:User_Editor",
            modified_at=mod_at,
            preserved_created={"dyn:hasCreatedBy": "dyn:User_Original"},
        )
        assert extra["dyn:hasModifiedDate"] == mod_at.isoformat()

    def test_edit_without_preserved_mints_created_and_modified(self):
        """An edit lacking preserved provenance still stamps both halves."""
        extra = _activity_extra(
            start_time=self._START, end_time=self._END,
            operator_uri="dyn:User_Editor",
            max_workers=1,
            app_version="0.1.0-test",
            modified_by="dyn:User_Editor",
            preserved_created=None,
        )
        # Falls back to minting creation provenance from the operator.
        assert extra["dyn:hasCreatedBy"] == "dyn:User_Editor"
        assert extra["dyn:hasCreatedDate"] == self._END.isoformat()
        assert extra["dyn:hasAppVersion"] == "0.1.0-test"
        # Modification stamps still present.
        assert extra["dyn:hasModifiedBy"] == "dyn:User_Editor"
        assert "dyn:hasModifiedDate" in extra

    def test_fresh_save_has_no_modification_stamps(self):
        """No modified_by → a plain creation record, no modification keys."""
        extra = _activity_extra(
            start_time=self._START, end_time=self._END,
            operator_uri="dyn:User_X",
            max_workers=1,
        )
        assert "dyn:hasModifiedBy" not in extra
        assert "dyn:hasModifiedDate" not in extra
