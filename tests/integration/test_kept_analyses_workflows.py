"""
Integration test: the version of a test a run read is kept, and travels with the run.

Workflow
--------
1. A test is analysed; its record names the processed CSV by checksum.
2. A calibration, a bounds card or a simulation that read it is saved: the
   copy appears in the specimen's ``analyses/`` folder.
   If the test was analysed again before that, the run lists it without a
   link to a file, and the page that saved it says so.
3. The run is pushed to the hub: the copy is in the same commit, its CSV as
   a Git LFS object, and the ignore rule for ``processed/`` does not catch it.
4. The specimen is renumbered, or the test deleted: the copy follows.

Source modules under test:
- dynamat.ontology.kept_analyses
- dynamat.gui.parsers.simulation_writer, dynamat.models.calibration.bounds.writer,
  ...strength_model_calibration.state.calibration_writer (where runs are saved)
- the four places that push a run, dynamat.sync.manager, dynamat.sync.reconcile
- tools/gitea/data-repo/ (the data repository's templates)

Fixtures consumed:
- ontology_manager (session), tests/kept_analysis_helpers
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from kept_analysis_helpers import (
    CSV_NAME, SPECIMEN_ID, TEST, V1, V2, analyse, run_record, save_run,
)
from rdflib import Graph, URIRef
from rdflib.namespace import PROV

from dynamat.config import config
from dynamat.ontology import kept_analyses as KA
from dynamat.ontology.payload_checksum import DYN, digest_file
from dynamat.ontology.run_inputs import run_tests

TEMPLATES = Path(__file__).resolve().parents[2] / "tools" / "gitea" / "data-repo"


@pytest.fixture
def specimens(tmp_path, monkeypatch):
    root = tmp_path / "data" / "specimens"
    root.mkdir(parents=True)
    monkeypatch.setattr(config, "resolve_specimen_dir", lambda specimen_id: root / specimen_id)
    return root


@pytest.fixture
def files(specimens):
    """The test's processed CSV, as a run records it."""
    return analyse(specimens)


@pytest.fixture
def copy_dir(specimens, files):
    """Where the kept copy goes."""
    digest, = files.values()
    return specimens / SPECIMEN_ID / "analyses" / f"20261219_{digest[:8]}"


# ============================================================================
# Saving a run
# ============================================================================

class TestSavingARunKeepsWhatItRead:
    def _simulation(self, specimens, files, status="Completed"):
        from dynamat.gui.parsers import simulation_writer as W

        run = specimens / SPECIMEN_ID / f"{SPECIMEN_ID}_SimRun_001"
        (run / "processed").mkdir(parents=True)
        deck = run / "deck.k"
        curve = run / "processed" / "curve_stress_strain.csv"
        deck.write_text("*KEYWORD\n*END\n", encoding="utf-8")
        curve.write_text("strain,stress\n0,0\n", encoding="utf-8")
        return W.SimRunRecord(
            specimen_id=SPECIMEN_ID, specimen_uri="dyn:DYNML_SS316_0040",
            mesh_model_uri="dyn:DYNML_SS316_0040_Model_001", jc_card_uri="dyn:JCFIT_SS316_001_CalibCard",
            source_test_uri=f"dyn:{TEST}", source_files=files, status=status,
            ncpu=1, memory_gb=1.0, run_duration_s=1.0,
            started_at="2026-12-19T12:00:00", ended_at="2026-12-19T12:06:00",
            operator_uri="dyn:User_Test", created_by_uri="dyn:User_Test",
            created_date="2026-12-19T12:06:00", app_version="0.1.0",
            artifacts=[W.SimArtifact(path=deck, role="deck"),
                       W.SimArtifact(path=curve, role="stress_strain", attach_to="result")])

    def test_simulation(self, ontology_manager, specimens, files, copy_dir):
        from dynamat.gui.parsers import simulation_writer as W

        W.write_sim_run_bundle(ontology_manager, self._simulation(specimens, files), run_number=1,
                               skip_validation=True)
        assert (copy_dir / "processed" / CSV_NAME).read_bytes() == V1

    def test_a_refused_run_keeps_nothing(self, ontology_manager, specimens, files, copy_dir):
        from dynamat.gui.parsers import simulation_writer as W

        with pytest.raises(ValueError):
            W.write_sim_run_bundle(ontology_manager, self._simulation(specimens, files, "Bogus"), run_number=1)
        assert not copy_dir.exists()

    def test_bounds_card(self, tmp_path, files, copy_dir):
        from dynamat.models.calibration.bounds.engine import UnboundedFitResult
        from dynamat.models.calibration.bounds.writer import write_bounds_derivation
        from dynamat.models.constitutive import get_model

        names = {"A": 600.0, "B": 1500.0, "n": 0.7, "C": 0.05, "m": 1.0}
        (uri, digest), = files.items()
        write_bounds_derivation(
            tmp_path / "data" / "calibration", "SS316", str(DYN.SS316), get_model("johnson_cook"),
            UnboundedFitResult(params=names, sigma=dict.fromkeys(names, 0.0), rms_residual=1.0, n_tests=1,
                               n_effective=1, fixed_params={}, model_key="johnson_cook"),
            {name: (0.9 * value, 1.1 * value) for name, value in names.items()},
            test_manifest=[{"test_uri": str(DYN[TEST]), "included": True,
                            "file_uri": uri, "file_checksum": digest}],
            created_by_uri=str(DYN.User_Test))
        assert (copy_dir / f"{TEST}.ttl").is_file()

    def test_calibration(self, tmp_path, files, copy_dir):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import CalibrationState
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
            finalize_calibration_export,
        )

        state = CalibrationState()
        state.output_dir = save_run(tmp_path, files, "staged")
        assert not copy_dir.exists()  # staged and validated, not saved
        finalize_calibration_export(state, tmp_path / "data" / "calibration" / "JCFIT_SS316_001")
        assert (copy_dir / "processed" / CSV_NAME).read_bytes() == V1


# ============================================================================
# Saving a run whose test was analysed again since
# ============================================================================

class TestSavingARunAfterAReanalysis:
    @pytest.fixture
    def files(self, specimens):
        """The version the run read, replaced since."""
        read = analyse(specimens)
        analyse(specimens, V2, "2026-12-20T09:00:00")
        return read

    def _assert_listed_without_a_file(self, folder):
        graph = run_record(folder)
        activity, = set(graph.subjects(PROV.wasInformedBy, DYN[TEST]))
        assert run_tests(graph, activity) == [str(DYN[TEST])]
        assert not list(graph.triples((None, PROV.qualifiedUsage, None)))
        assert not [str(o) for o in graph.objects() if "_processed_csv_" in str(o) or "_Analysis_" in str(o)]
        assert TEST in KA.unlinked_note(folder)

    def test_simulation(self, ontology_manager, specimens, files):
        """The record still passes the save gate."""
        from dynamat.gui.parsers import simulation_writer as W
        from dynamat.ontology.input_contract import get_cached_contract

        record = TestSavingARunKeepsWhatItRead()._simulation(specimens, files)
        result = W.write_sim_run_bundle(ontology_manager, record, run_number=1, skip_validation=True)
        self._assert_listed_without_a_file(result.ttl_path.parent)
        contract, graph = get_cached_contract(ontology_manager), run_record(result.ttl_path.parent)
        linked = Graph().parse(data=graph.serialize(format="turtle"), format="turtle")
        linked.parse(data=run_record(save_run(specimens.parent, files, "run", activity=next(
            str(s).rsplit("#", 1)[-1] for s in graph.subjects(PROV.wasInformedBy, DYN[TEST])))).serialize(
                format="turtle"), format="turtle")
        assert ({v.message for v in contract.validate_graph(graph).violations}
                <= {v.message for v in contract.validate_graph(linked).violations})

    def test_ensemble_and_its_members(self, tmp_path, specimens, files):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import CalibrationState
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
            finalize_calibration_export,
        )

        staged = save_run(tmp_path, files, "staged", activity="_ensemble_CalibActivity",
                          file_name="calibration_activity.ttl")
        for n in (1, 2):
            save_run(staged, files, f"seed_{n:02d}", activity=f"_seed_{n}_CalibActivity",
                     file_name="calibration_activity.ttl")
        state = CalibrationState(material_name="SS316", method_uri=str(DYN.PINN), output_dir=staged,
                                 training_result=SimpleNamespace(consensus_params={}))
        root = tmp_path / "data" / "calibration" / "SS316"
        ensemble = finalize_calibration_export(state, root / "ensemble" / "PINN_SS316_Ensemble_001")
        members = sorted((root / "single_seed").iterdir())
        assert len(members) == 2
        for folder in (ensemble, *members):
            self._assert_listed_without_a_file(folder)

    def test_a_loaded_run_written_in_place_keeps_its_links(self, tmp_path, files):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import CalibrationState
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
            finalize_calibration_export,
        )

        state = CalibrationState()
        state.output_dir = save_run(tmp_path, files)
        finalize_calibration_export(state, state.output_dir)
        assert URIRef(*files) in set(run_record(state.output_dir).objects(None, PROV.used))

    def test_the_bounds_page_says_so(self, tmp_path, files, monkeypatch):
        from dynamat.gui.widgets.analysis.bounds_derivation.pages import export_page as page
        from dynamat.models.calibration.bounds import writer

        run = save_run(tmp_path, files, "JCBOUNDS_SS316_001")
        KA.keep_run_inputs(run)
        monkeypatch.setattr(writer, "write_bounds_derivation", lambda *_a, **_k: run)
        shown, pushed = [], []
        button = SimpleNamespace(setEnabled=lambda _on: None, isChecked=lambda: False)
        stub = SimpleNamespace(
            state=MagicMock(dataset=None, batch_uris=[], predecessor_folder=None),
            get_current_user=lambda: "dyn:User_Test", _resolve_destination=lambda: (tmp_path, "SS316"),
            _write_btn=button, _supersede_box=button, _refresh_summary=lambda: None,
            set_status=lambda text, **_k: shown.append(text),
            show_warning=lambda title, text: shown.append((title, text)),
            _push_to_hub=lambda folder, _amended: pushed.append(folder))
        page.BoundsExportPage._on_write.__wrapped__(stub)
        note = KA.unlinked_note(run)
        assert shown == [f"Written: {run}. {note}", ("Input Files Changed", note)]
        assert pushed == [run]


# ============================================================================
# Pushing a run
# ============================================================================

class TestThePushTakesTheCopies:
    @pytest.fixture
    def run(self, tmp_path, files):
        folder = save_run(tmp_path / "data" / "calibration", files)
        KA.keep_run_inputs(folder)
        return folder

    @pytest.fixture
    def manager(self, tmp_path):
        pushed = []
        return SimpleNamespace(
            repo_dir=tmp_path / "data", pushed=pushed,
            sync_out=lambda message, paths: pushed.append(paths) or SimpleNamespace(ok=True, pushed=True))

    def test_calibration_page(self, run, copy_dir, manager, monkeypatch):
        from dynamat.gui.widgets.analysis.strength_model_calibration.pages import export_page as page

        monkeypatch.setattr(page, "start_background_sync", lambda _window, task, _done: task())
        window = SimpleNamespace(sync_manager=manager)
        page.ExportPage._attempt_run_claim(
            SimpleNamespace(get_main_window=lambda: window, _on_run_claimed=None), run)
        assert manager.pushed == [[run, copy_dir]]

    def test_campaign(self, run, copy_dir, manager):
        from dynamat.gui.widgets.analysis.strength_model_calibration.workers.campaign_worker import CampaignWorker

        CampaignWorker._publish_member(SimpleNamespace(_sync_manager=manager), run)
        assert manager.pushed == [[run, copy_dir]]

    def test_bounds_page(self, run, copy_dir, manager, monkeypatch):
        from dynamat.gui.widgets.analysis.bounds_derivation.pages import export_page as page

        monkeypatch.setattr(page, "start_background_sync", lambda _window, task, _done: task())
        window = SimpleNamespace(sync_manager=manager)
        page.BoundsExportPage._push_to_hub(
            SimpleNamespace(get_main_window=lambda: window, _on_hub_pushed=None), run, None)
        assert manager.pushed == [[run, copy_dir]]

    def test_simulation_batch(self, tmp_path, files, copy_dir, monkeypatch):
        """Two meshes of one specimen read one version: one copy in the push."""
        from dynamat.gui.widgets.analysis.shpb_sim import fea_batch_runner_widget as widget

        runs = [save_run(tmp_path, files, f"{SPECIMEN_ID}_SimRun_00{n}") for n in (1, 2)]
        for run in runs:
            KA.keep_run_inputs(run)
        pushed = []
        monkeypatch.setattr(widget, "push_saved_paths", lambda _window, _message, paths: pushed.append(paths))
        page = widget.FEABatchRunnerWidget.__new__(widget.FEABatchRunnerWidget)
        page._summary = SimpleNamespace(setText=lambda _text: None)
        page._current_plot_specimen, page.main_window = None, None
        page._on_finished([SimpleNamespace(specimen_id=SPECIMEN_ID, status="Completed", ttl_path=run / "run.ttl")
                           for run in runs])
        assert pushed == [[*runs, copy_dir]]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available on PATH")
class TestDataRepository:
    @pytest.fixture
    def repo(self, tmp_path, specimens):
        data = specimens.parent
        for name in (".gitattributes", ".gitignore"):
            shutil.copy(TEMPLATES / f"{name}.template", data / name)
        subprocess.run(["git", "init", "-q", str(data)], check=True)
        return data

    def _git(self, repo, *args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout

    def test_a_copy_is_tracked_and_its_csv_goes_to_lfs(self, repo, tmp_path, files, copy_dir):
        KA.keep_run_inputs(save_run(tmp_path, files))
        csv, record = copy_dir / "processed" / CSV_NAME, copy_dir / f"{TEST}.ttl"
        live = repo / "specimens" / SPECIMEN_ID / "processed" / CSV_NAME
        assert self._git(repo, "check-ignore", str(csv), str(record)) == ""
        assert self._git(repo, "check-ignore", str(live)) != ""  # the current one is rebuilt, as before
        assert self._git(repo, "check-attr", "filter", str(csv)).strip().endswith("filter: lfs")
        assert self._git(repo, "check-attr", "filter", str(record)).strip().endswith("filter: unspecified")

    def test_a_path_outside_the_repository_does_not_stop_the_rest(self, repo, tmp_path):
        """A run's copies can be in the restricted tree, which is never synced."""
        from dynamat.sync import SyncManager

        (repo / "run.ttl").write_text("", encoding="utf-8")
        outside = tmp_path / "restricted" / "copy"
        outside.mkdir(parents=True)
        manager = SyncManager(repo)
        assert manager._stageable(repo / "run.ttl")
        assert not manager._stageable(outside)


# ============================================================================
# The specimen changes
# ============================================================================

class TestTheCopyFollowsItsSpecimen:
    def test_renumbered(self, specimens, tmp_path, files, copy_dir):
        from dynamat.sync.reconcile import rename_specimen, rewrite_referrers

        calibration = tmp_path / "data" / "calibration"
        run = save_run(calibration, files)
        KA.keep_run_inputs(run)
        new_id = "DYNML-SS316-0099"
        bundle = rename_specimen(specimens / SPECIMEN_ID, SPECIMEN_ID, new_id)
        rewrite_referrers(SPECIMEN_ID, new_id, [specimens, calibration], skip_dir=bundle)
        # the run's link leads to the copy under the specimen's new number
        kept = KA.keep_run_inputs(run)
        assert kept.missing == () and [p.name for p in kept.folders] == [copy_dir.name]
        csv, = copy_dir.parents[2].glob(f"{new_id}/analyses/*/processed/*.csv")
        assert csv.name == CSV_NAME.replace("0040", "0099") and digest_file(csv) in files.values()
        record = Graph().parse(csv.parents[1] / f"{TEST.replace('0040', '0099')}.ttl", format="turtle")
        assert not [term for triple in record for term in triple if "0040" in str(term)]

    def test_a_deleted_test_takes_its_copies(self, specimens, tmp_path, files, copy_dir):
        from dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page import SpecimenSelectionPage

        KA.keep_run_inputs(save_run(tmp_path, files))
        folder = specimens / SPECIMEN_ID
        (folder / f"{SPECIMEN_ID}_specimen.ttl").write_text("", encoding="utf-8")
        assert set(SpecimenSelectionPage._gather_test_artifacts(None, folder, TEST)) == {
            folder / f"{TEST}.ttl", folder / "processed" / CSV_NAME, copy_dir}
