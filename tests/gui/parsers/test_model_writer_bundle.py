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
- ``prov:used`` → design, ``prov:wasInformedBy`` → batch (optional),
  ``prov:generated`` → Model, ``prov:wasGeneratedBy`` back-links on
  both the Model and every file.
- ``dyn:hasAnalysisFile`` attaches every file to the Activity.
- Per-file ``dyn:hasFilePath`` is folder-relative POSIX,
  ``dyn:hasFileFormat`` / ``dyn:hasFileName`` / ``dyn:hasFileSize``
  populated, and ``dyn:appliesToPhase`` emitted only when supplied.
- Provenance stamps (``dyn:hasCreatedBy`` / ``hasCreatedDate`` /
  ``hasAppVersion``) appear on the Activity when the operator URI
  is set; ``dyn:hasOperator`` mirrors ``dyn:hasCreatedBy``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from rdflib import URIRef
from rdflib.namespace import RDF

from dynamat.gui.parsers import rdf_core
from dynamat.gui.parsers.lattice_writer_helpers import ModelGenFile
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
        assert (activity, URIRef(f"{PROV}wasInformedBy"), URIRef(f"{DYN}BATCH_X")) in g

    def test_batch_optional(
        self, ontology_manager, staged_files, activity_extra,
    ):
        """Without batch_uri the wasInformedBy edge is omitted entirely."""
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
        # Zero wasInformedBy triples on the activity.
        assert list(g.objects(activity, URIRef(f"{PROV}wasInformedBy"))) == []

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
        assert extra["dyn:hasOperator"] == "dyn:User_X"
        # hasCreatedBy mirrors operator — single-shot run = activity author.
        assert extra["dyn:hasCreatedBy"] == "dyn:User_X"
        assert extra["dyn:hasAppVersion"] == "0.1.0-test"
        assert "dyn:hasCreatedDate" in extra
        # hasCreatedDate defaults to end_time when no created_at supplied.
        assert extra["dyn:hasCreatedDate"] == end.isoformat()

    def test_stamps_omit_user_when_operator_none(self):
        start = datetime(2026, 5, 24, 12, 0, 0, tzinfo=timezone.utc)
        end = datetime(2026, 5, 24, 12, 0, 5, tzinfo=timezone.utc)
        extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri=None,
            max_workers=1,
            app_version="0.1.0-test",
        )
        # No operator → no hasOperator / hasCreatedBy stamps.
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
