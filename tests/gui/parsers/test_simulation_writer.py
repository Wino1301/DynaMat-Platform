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
from rdflib.namespace import RDF, XSD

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
        mesh_files={str(DYN.DYNML_A356_0001_Model_001_KFile): "b" * 64},
        jc_card_uri="dyn:PINN_A356_001_CalibCard",
        jc_card_digest="c" * 64,
        source_test_uri="dyn:DYNML_A356_0001_SHPBTest",
        source_files={str(DYN.DYNML_A356_0001_SHPBTest_processed_parquet_aaaaaaaa): "a" * 64},
        source_analysis_uri=str(DYN.DYNML_A356_0001_SHPBTest_Analysis_20261219T101500),
        batch_uri="dyn:BATCH_A356",
        status=status,
        ncpu=24, memory_gb=80.0, run_duration_s=412.5,
        started_at="2026-06-15T10:00:00", ended_at="2026-06-15T10:06:52",
        # The operator is required on every activity (dyn:ActivityShape,
        # review finding H8); the runner passes the same user as creator.
        operator_uri="dyn:User_ErwinCazares",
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

    def test_inputs_are_used_activities_inform(self, ontology_manager, tmp_path):
        from dynamat.ontology.payload_checksum import (
            read_used_files, read_used_inputs, read_used_values,
        )

        rec = _record(tmp_path / "f")
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        act = next(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        assert set(g.objects(act, PROV.used)) == {
            DYN.DYNML_A356_0001_Model_001, DYN.DYNML_A356_0001_Model_001_KFile,
            DYN.PINN_A356_001_CalibCard, DYN.BATCH_A356,
            DYN.DYNML_A356_0001_SHPBTest_processed_parquet_aaaaaaaa}
        assert set(g.objects(act, PROV.wasInformedBy)) == {
            DYN.DYNML_A356_0001_SHPBTest, DYN.DYNML_A356_0001_SHPBTest_Analysis_20261219T101500}
        # The mesh's k-file and the card are recorded with their checksums
        # (2026-12-22); the test files alone are the run's test files.
        assert read_used_files(g, act) == rec.source_files
        assert read_used_inputs(g, act) == {**rec.source_files, **rec.mesh_files}
        assert read_used_values(g, act) == {str(DYN.PINN_A356_001_CalibCard): "c" * 64}

    def test_a_run_without_mesh_file_or_card_checksum(self, ontology_manager, tmp_path):
        """A mesh its record does not describe, a card read without its checksum."""
        from dataclasses import replace

        from dynamat.ontology.payload_checksum import read_used_inputs, read_used_values

        rec = replace(_record(tmp_path / "f"), mesh_files={}, jc_card_digest=None)
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        act = next(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        assert (act, PROV.used, DYN.PINN_A356_001_CalibCard) in g
        assert read_used_values(g, act) == {}
        assert read_used_inputs(g, act) == rec.source_files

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

    def test_operator_written_as_has_user(self, ontology_manager, tmp_path):
        # dyn:hasUser is the one operator predicate (H8); dyn:hasOperator
        # is reserved for the criterion-node comparison string.
        rec = _record(tmp_path / "f")
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        act = next(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        assert list(g.objects(act, DYN.hasUser)) == [DYN.User_ErwinCazares]
        assert list(g.triples((None, DYN.hasOperator, None))) == []

    def test_all_three_stamps_on_activity(self, ontology_manager, tmp_path):
        rec = _record(tmp_path / "f")
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        act = next(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        for pred in (DYN.hasCreatedBy, DYN.hasCreatedDate, DYN.hasAppVersion):
            assert len(list(g.objects(act, pred))) == 1, pred

    @pytest.mark.parametrize("uncommitted", [False, True, None])
    def test_activity_names_the_code_it_ran_with(
        self, ontology_manager, tmp_path, uncommitted,
    ):
        from dataclasses import replace

        from dynamat.code_version import CodeState

        commit = "0123456789abcdef0123456789abcdef01234567"
        code = None if uncommitted is None else CodeState(commit, uncommitted)
        rec = replace(_record(tmp_path / "f"), code=code)
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        act = next(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        # DynaMat built the run, LS-DYNA solved it.
        assert list(g.objects(act, DYN.hasSoftware)) == [DYN.DynaMat_Platform]
        assert len(list(g.objects(act, DYN.hasSoftwareModel))) == 1
        expected = [] if code is None else [Literal(commit, datatype=XSD.string)]
        assert list(g.objects(act, DYN.hasAppCommit)) == expected
        expected = [Literal(True)] if uncommitted else []
        assert list(g.objects(act, DYN.hasUncommittedChanges)) == expected

    def test_no_specimen_link_in_bundle(self, ontology_manager, tmp_path):
        # The specimen → activity back-link now lives on the specimen TTL
        # (appended by write_sim_run_bundle via link_specimen_simulation),
        # NOT in the bundle graph.
        rec = _record(tmp_path / "f")
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        assert list(g.triples((None, DYN.hasSimulation, None))) == []

    def test_solver_is_the_program_and_the_build_is_the_runs(self, ontology_manager, tmp_path):
        """H35: one solver individual; each run states the build that solved, as printed."""
        from dataclasses import replace

        rec = replace(_record(tmp_path / "f"), solver_version="smp d R14",
                      solver_revision="R14.1.1-8-g2ef819c24f",
                      solver_precision="Double precision (I8R8)")
        g = W.build_sim_run_graph(
            ontology_manager, rec,
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        act = next(g.subjects(RDF.type, DYN.SHPBSimulationActivity))
        assert list(g.objects(act, DYN.hasSoftwareModel)) == [DYN.LSDYNA_Solver]
        for pred, text in ((DYN.hasSolverVersion, "smp d R14"),
                           (DYN.hasSolverRevision, "R14.1.1-8-g2ef819c24f"),
                           (DYN.hasSolverPrecision, "Double precision (I8R8)")):
            assert list(g.objects(act, pred)) == [Literal(text, datatype=XSD.string)], pred

    def test_no_build_read_writes_none(self, ontology_manager, tmp_path):
        g = W.build_sim_run_graph(
            ontology_manager, _record(tmp_path / "f"),
            activity_local="DYNML-A356-0001_SimRun_001",
            result_local="DYNML-A356-0001_SimResult_001",
            activity_folder=tmp_path / "f",
        )
        for pred in (DYN.hasSolverVersion, DYN.hasSolverRevision, DYN.hasSolverPrecision):
            assert list(g.triples((None, pred, None))) == [], pred


@pytest.mark.usefixtures("catalog_test_users")  # hasCreatedBy -> dyn:User (H8)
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

    def test_the_solver_build_passes_the_gate(self, ontology_manager, patched_specimen_dir):
        from dataclasses import replace

        folder = patched_specimen_dir / "DYNML-A356-0001" / "DYNML-A356-0001_SimRun_001"
        rec = replace(_record(folder), solver_version="smp d R14",
                      solver_revision="R14.1.1-8-g2ef819c24f",
                      solver_precision="Double precision (I8R8)")
        res = W.write_sim_run_bundle(ontology_manager, rec, run_number=1)
        g = Graph().parse(res.ttl_path, format="turtle")
        assert list(g.objects(None, DYN.hasSolverRevision)) == [
            Literal("R14.1.1-8-g2ef819c24f", datatype=XSD.string)]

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


def _write_specimen_ttl(root: Path, specimen_id: str = "DYNML-A356-0001") -> Path:
    """Write a minimal specimen TTL under ``root/{id}/{id}_specimen.ttl``."""
    sdir = root / specimen_id
    sdir.mkdir(parents=True, exist_ok=True)
    ttl = sdir / f"{specimen_id}_specimen.ttl"
    ttl.write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        f"dyn:{specimen_id.replace('-', '_')} a dyn:Specimen ;\n"
        f'    dyn:hasSpecimenID "{specimen_id}" .\n',
        encoding="utf-8",
    )
    return ttl


@pytest.mark.usefixtures("catalog_test_users")  # hasCreatedBy -> dyn:User (H8)
class TestSpecimenLink:
    """The dyn:hasSimulation link lives on the specimen TTL (round-trip)."""

    _ACT = "dyn:DYNML_A356_0001"
    _RUN = str(DYN.DYNML_A356_0001_SimRun_001)

    def test_link_appends_triple(self, ontology_manager, patched_specimen_dir):
        ttl = _write_specimen_ttl(patched_specimen_dir)
        changed = W.link_specimen_simulation(
            ontology_manager, "DYNML-A356-0001", self._ACT, self._RUN,
        )
        assert changed is True
        g = Graph().parse(ttl, format="turtle")
        assert (
            DYN.DYNML_A356_0001, DYN.hasSimulation, DYN.DYNML_A356_0001_SimRun_001
        ) in g

    def test_link_is_idempotent(self, ontology_manager, patched_specimen_dir):
        _write_specimen_ttl(patched_specimen_dir)
        args = (ontology_manager, "DYNML-A356-0001", self._ACT, self._RUN)
        assert W.link_specimen_simulation(*args) is True
        assert W.link_specimen_simulation(*args) is False

    def test_link_noop_when_specimen_ttl_absent(
        self, ontology_manager, patched_specimen_dir,
    ):
        assert W.link_specimen_simulation(
            ontology_manager, "DYNML-A356-0001", self._ACT, self._RUN,
        ) is False

    def test_unlink_removes_triple(self, ontology_manager, patched_specimen_dir):
        ttl = _write_specimen_ttl(patched_specimen_dir)
        W.link_specimen_simulation(
            ontology_manager, "DYNML-A356-0001", self._ACT, self._RUN,
        )
        assert W.unlink_specimen_simulation(
            ontology_manager, "DYNML-A356-0001", self._RUN,
        ) is True
        g = Graph().parse(ttl, format="turtle")
        assert list(g.triples((None, DYN.hasSimulation, None))) == []

    def test_unlink_noop_when_link_absent(
        self, ontology_manager, patched_specimen_dir,
    ):
        _write_specimen_ttl(patched_specimen_dir)
        assert W.unlink_specimen_simulation(
            ontology_manager, "DYNML-A356-0001", self._RUN,
        ) is False

    def test_write_bundle_links_specimen_ttl(
        self, ontology_manager, patched_specimen_dir,
    ):
        ttl = _write_specimen_ttl(patched_specimen_dir)
        folder = (
            patched_specimen_dir / "DYNML-A356-0001" / "DYNML-A356-0001_SimRun_001"
        )
        res = W.write_sim_run_bundle(ontology_manager, _record(folder), run_number=1)
        g = Graph().parse(ttl, format="turtle")
        assert (
            DYN.DYNML_A356_0001, DYN.hasSimulation, URIRef(res.activity_uri)
        ) in g
