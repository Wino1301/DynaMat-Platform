"""Tests for the SHPB SimRun bundle writer.

Naming + artifact helpers are tested hermetically. The graph-build and
full-write paths use the session ``ontology_manager`` fixture (for
namespaces + SHACL shapes) with ``config.resolve_specimen_dir``
monkeypatched at a tmp tree, so a real bundle is built, SHACL-validated,
and round-tripped without touching user data.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.gui.parsers import simulation_writer as W

DYN = Namespace("https://dynamat.utep.edu/ontology#")
PROV = Namespace("http://www.w3.org/ns/prov#")


# ----------------------------------------------------------------------
# Naming + artifact helpers
# ----------------------------------------------------------------------

class TestNaming:

    def test_local_names(self):
        assert W.simrun_local_name("DYNML-A356-0001", 1) == "DYNML-A356-0001_SimRun_001"
        assert W.sim_result_local_name("DYNML-A356-0001", 12) == "DYNML-A356-0001_SimResult_012"
        assert W.sim_deck_filename("DYNML-A356-0001", 3) == "DYNML-A356-0001_Sim_003.k"
        assert W.result_csv_filename("DYNML-A356-0001", 3) == "DYNML-A356-0001_Sim_003_stress_strain.csv"

    def test_next_simrun_number_empty(self, tmp_path):
        assert W.next_simrun_number(tmp_path / "nope", "DYNML-A356-0001") == 1

    def test_next_simrun_number_skips_used(self, tmp_path):
        (tmp_path / "DYNML-A356-0001_SimRun_001").mkdir()
        (tmp_path / "DYNML-A356-0001_SimRun_003").mkdir()
        # gap at 002 is filled first
        assert W.next_simrun_number(tmp_path, "DYNML-A356-0001") == 2

    def test_next_simrun_number_ignores_other_ids(self, tmp_path):
        (tmp_path / "DYNML-A356-0001_SimRun_001").mkdir()
        (tmp_path / "DYNML-A356-0001_ModelGen_001").mkdir()
        assert W.next_simrun_number(tmp_path, "DYNML-A356-0001") == 2


class TestSimArtifact:

    def test_format_from_extension(self, tmp_path):
        a = W.SimArtifact(path=tmp_path / "x.k", role="deck")
        assert a.resolved_format() == "k"

    def test_format_explicit_wins(self, tmp_path):
        a = W.SimArtifact(path=tmp_path / "x.bin", role="binout", file_format="binout")
        assert a.resolved_format() == "binout"

    def test_format_falls_back_to_role(self, tmp_path):
        a = W.SimArtifact(path=tmp_path / "x.weird", role="d3plot")
        assert a.resolved_format() == "d3plot"


# ----------------------------------------------------------------------
# Bundle build + write
# ----------------------------------------------------------------------

def _record(folder: Path, *, status="Completed", with_result=True) -> W.SimRunRecord:
    folder.mkdir(parents=True, exist_ok=True)
    deck = folder / "DYNML-A356-0001_Sim_001.k"
    deck.write_text("*KEYWORD\n*END\n", encoding="utf-8")
    artifacts = [W.SimArtifact(path=deck, role="deck")]
    if with_result:
        proc = folder / "processed"
        proc.mkdir(exist_ok=True)
        csv = proc / "DYNML-A356-0001_Sim_001_stress_strain.csv"
        csv.write_text("strain,stress\n0,0\n", encoding="utf-8")
        artifacts.append(
            W.SimArtifact(path=csv, role="stress_strain", attach_to="result")
        )
    return W.SimRunRecord(
        specimen_id="DYNML-A356-0001",
        specimen_uri="dyn:DYNML_A356_0001",
        mesh_model_uri="dyn:DYNML_A356_0001_Model_001",
        jc_card_uri="dyn:JCPINN_A356_001_CalibCard",
        source_test_uri="dyn:DYNML_A356_0001_SHPBTest",
        status=status,
        ncpu=24, memory_gb=80.0, run_duration_s=412.5,
        started_at="2026-06-15T10:00:00", ended_at="2026-06-15T10:06:52",
        created_by_uri="dyn:User_ErwinCazares",
        created_date="2026-06-15T10:06:52", app_version="0.1.0",
        artifacts=artifacts,
    )


@pytest.fixture
def patched_specimen_dir(monkeypatch, tmp_path):
    from dynamat import config as config_mod
    root = tmp_path / "specimens"
    root.mkdir()
    monkeypatch.setattr(
        config_mod.config, "resolve_specimen_dir", lambda sid: root / sid,
    )
    return root


class TestBuildSimRunGraph:

    def test_status_is_plain_literal(self, ontology_manager, tmp_path):
        rec = _record(tmp_path / "f")
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        statuses = list(g.objects(None, DYN.hasSimulationStatus))
        assert statuses == [Literal("Completed")]
        # plain literal: no datatype (SHACL sh:in uses plain literals)
        assert statuses[0].datatype is None

    def test_invalid_status_raises(self, ontology_manager, tmp_path):
        rec = _record(tmp_path / "f", status="Bogus")
        with pytest.raises(ValueError, match="Invalid simulation status"):
            W.build_sim_run_graph(
                ontology_manager, rec,
                activity_local="A", result_local="R",
                activity_folder=tmp_path / "f",
            )

    def test_failed_run_has_no_result(self, ontology_manager, tmp_path):
        rec = _record(tmp_path / "f", status="Failed", with_result=False)
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        assert list(g.subjects(RDF.type, DYN.SHPBSimulationResult)) == []
        assert list(g.objects(None, PROV.generated)) == []

    def test_specimen_back_link(self, ontology_manager, tmp_path):
        rec = _record(tmp_path / "f")
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        # create_instance_uri converts hyphens -> underscores when minting
        # the URI local-name (folder stays hyphenated, URI is underscored).
        links = list(g.objects(DYN.DYNML_A356_0001, DYN.hasSimulation))
        assert links == [DYN.DYNML_A356_0001_SimRun_001]


class TestWriteSimRunBundle:

    def test_completed_run_validates_and_writes(
        self, ontology_manager, patched_specimen_dir,
    ):
        folder = patched_specimen_dir / "DYNML-A356-0001" / "DYNML-A356-0001_SimRun_001"
        rec = _record(folder)
        res = W.write_sim_run_bundle(ontology_manager, rec, run_number=1)
        assert res.ttl_path.exists()
        assert res.run_number == 1
        assert res.result_uri is not None

        # Round-trip: the saved bundle reparses + carries the activity.
        g = Graph().parse(res.ttl_path, format="turtle")
        acts = list(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        assert len(acts) == 1
        assert (acts[0], PROV.generated, None) in g

    def test_auto_run_number_increments(
        self, ontology_manager, patched_specimen_dir, tmp_path,
    ):
        f1 = patched_specimen_dir / "DYNML-A356-0001" / "DYNML-A356-0001_SimRun_001"
        W.write_sim_run_bundle(ontology_manager, _record(f1), run_number=1)
        # Second run's artifacts live in a neutral dir so they don't seed a
        # SimRun_NNN folder and skew the slot scan; the writer auto-picks 002.
        res2 = W.write_sim_run_bundle(
            ontology_manager, _record(tmp_path / "artifacts2"),
        )
        assert res2.run_number == 2

    def test_failed_run_writes_without_result(
        self, ontology_manager, patched_specimen_dir,
    ):
        folder = patched_specimen_dir / "DYNML-A356-0001" / "DYNML-A356-0001_SimRun_001"
        rec = _record(folder, status="Failed", with_result=False)
        res = W.write_sim_run_bundle(ontology_manager, rec, run_number=1)
        assert res.result_uri is None
        g = Graph().parse(res.ttl_path, format="turtle")
        assert list(g.objects(None, DYN.hasSimulationStatus)) == [Literal("Failed")]
