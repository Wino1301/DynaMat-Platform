"""
Tests for :mod:`dynamat.ontology.kept_analyses`.

Validates that:
- saving a run keeps the CSV and the whole record of each test it read, byte
  for byte, once per version, under the day of the analysis;
- nothing is kept when the file changed since, when the record does not
  describe it, or when there is no test; the run's other files still are;
- a version that was replaced before the save loses its links in the run's
  records, the test stays, and the run says so; nothing else changes;
- a kept copy is never touched by a later analysis, and a failed copy leaves
  no partial folder;
- a new record describes the kept versions, so a run's link to a replaced
  file resolves, while the test still names only its current file;
- the shared walk leaves the copies out, and so do the reference index, the
  instance index, the tree validation and the Inspect tab.

Ontology Terms
--------------
- ``prov:qualifiedUsage`` / ``dyn:hasAnalysis`` / ``prov:wasGeneratedBy``
- ``dyn:AnalysisFile`` / ``dyn:hasFilePath`` / ``dyn:hasFileName``
"""

from __future__ import annotations

import logging

import pytest
from rdflib import Graph, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import PROV, RDF

from kept_analysis_helpers import (
    CSV_NAME, SPECIMEN_ID as ID, TEST, V1, V2, analyse, run_record, save_run,
)

from dynamat.config import config
from dynamat.ontology import kept_analyses as KA
from dynamat.ontology.payload_checksum import DYN, check_saved_file, recorded_checksums


@pytest.fixture
def specimens(tmp_path, monkeypatch):
    """The specimen root the tests write to."""
    root = tmp_path / "specimens"
    root.mkdir()
    monkeypatch.setattr(config, "resolve_specimen_dir", lambda specimen_id: root / specimen_id)
    return root


class TestKeepRunInputs:
    def test_copies_the_file_and_its_record(self, specimens, tmp_path):
        files = analyse(specimens, V1)
        digest, = files.values()
        kept = KA.keep_run_inputs(save_run(tmp_path, files))
        folder = specimens / ID / "analyses" / f"20261219_{digest[:8]}"
        assert kept == KA.KeptInputs((folder,), ())
        assert {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} == {
            f"{TEST}.ttl", f"processed/{CSV_NAME}"}
        assert (folder / "processed" / CSV_NAME).read_bytes() == V1
        assert (folder / f"{TEST}.ttl").read_bytes() == (specimens / ID / f"{TEST}.ttl").read_bytes()
        # the readers of a processed file work on the copy
        assert check_saved_file(folder / "processed" / CSV_NAME, folder / f"{TEST}.ttl") == "same"

    def test_one_copy_per_version(self, specimens, tmp_path):
        files = analyse(specimens, V1)
        first = KA.keep_run_inputs(save_run(tmp_path, files))
        csv = first.folders[0] / "processed" / CSV_NAME
        before = csv.stat().st_mtime_ns
        assert KA.keep_run_inputs(save_run(tmp_path, files, "JCFIT_SS316_002")) == first
        assert csv.stat().st_mtime_ns == before
        assert len(list((specimens / ID / "analyses").iterdir())) == 1

    def test_a_kept_version_outlives_its_replacement(self, specimens, tmp_path):
        old = analyse(specimens, V1)
        first = KA.keep_run_inputs(save_run(tmp_path, old))
        new = analyse(specimens, V2, "2026-12-20T09:00:00")
        assert (first.folders[0] / "processed" / CSV_NAME).read_bytes() == V1
        # a run still holding the old file when it is saved finds its copy
        assert KA.keep_run_inputs(save_run(tmp_path, old, "JCFIT_SS316_002")) == first
        second = KA.keep_run_inputs(save_run(tmp_path, new, "JCFIT_SS316_003"))
        assert [p.name[:8] for p in (*first.folders, *second.folders)] == ["20261219", "20261220"]

    @pytest.mark.parametrize("case", ["changed since", "not described", "no test"])
    def test_what_cannot_be_kept_is_reported(self, specimens, tmp_path, caplog, case):
        files = analyse(specimens, V1, described=case != "not described")
        if case == "changed since":
            analyse(specimens, V2, "2026-12-20T09:00:00")
        if case == "no test":
            (specimens / ID / f"{TEST}.ttl").unlink()
        other = analyse(specimens, V1, specimen_id="DYNML-SS316-0041")
        with caplog.at_level(logging.WARNING, logger=KA.__name__):
            kept = KA.keep_run_inputs(save_run(tmp_path, files | other))
        assert kept.replaced == (tuple(files) if case == "changed since" else ())
        assert kept.missing == tuple(files) and "JCFIT_SS316_001" in caplog.text and TEST in caplog.text
        assert [p.parents[1].name for p in kept.folders] == ["DYNML-SS316-0041"]
        assert not (specimens / ID / "analyses").exists()

    def test_a_damaged_copy_is_reported(self, specimens, tmp_path):
        files = analyse(specimens, V1)
        folder, = KA.keep_run_inputs(save_run(tmp_path, files)).folders
        (folder / "processed" / CSV_NAME).write_bytes(V2)
        assert KA.keep_run_inputs(save_run(tmp_path, files, "JCFIT_SS316_002")).missing == tuple(files)

    def test_a_failed_copy_leaves_nothing_and_never_raises(self, specimens, tmp_path, monkeypatch):
        files = analyse(specimens, V1)
        monkeypatch.setattr(KA.Path, "rename", lambda self, target: (_ for _ in ()).throw(OSError("disk")))
        kept = KA.keep_run_inputs(save_run(tmp_path, files))
        assert kept.missing == tuple(files) and not list((specimens / ID / "analyses").iterdir())

    def test_a_run_without_files(self, specimens, tmp_path):
        assert KA.keep_run_inputs(save_run(tmp_path, {})) == KA.KeptInputs()


class TestAVersionReplacedBeforeTheSave:
    @pytest.fixture
    def files(self, specimens):
        """What a run read of two tests; the first was analysed again since."""
        self.other = analyse(specimens, V1, specimen_id="DYNML-SS316-0041")
        self.read = analyse(specimens, V1)
        analyse(specimens, V2, "2026-12-20T09:00:00")
        return self.read | self.other

    def test_the_test_stays_without_its_file(self, files, tmp_path):
        run = save_run(tmp_path, files)
        KA.keep_run_inputs(run)
        expected = run_record(save_run(tmp_path / "expected", self.other))
        activity, = set(expected.subjects(PROV.qualifiedUsage))
        expected.add((activity, PROV.wasInformedBy, DYN[TEST]))
        assert isomorphic(run_record(run), expected)
        note = KA.unlinked_note(run)
        assert note.startswith("The processed file of 1 test changed") and TEST in note
        assert "0041" not in note

    def test_the_members_of_an_ensemble_too(self, files, tmp_path):
        run, member = (save_run(tmp_path, files, name) for name in ("ENS_001", "PINN_001"))
        KA.keep_run_inputs(run, members=[member])
        for folder in (run, member):
            assert not set(run_record(folder).subjects(PROV.entity, URIRef(*self.read)))
            assert KA.unlinked_note(folder)

    def test_a_run_saved_before_keeps_its_links(self, files, tmp_path):
        """Written again in place: its checksum is the evidence of what it read."""
        run = save_run(tmp_path, files)
        path, = run.glob("*.ttl")
        before = path.read_bytes()
        assert KA.keep_run_inputs(run, saved_before=True).replaced == tuple(self.read)
        assert path.read_bytes() == before and KA.unlinked_note(run) == ""

    def test_a_kept_version_is_not_replaced(self, specimens, tmp_path):
        files = analyse(specimens, V1)
        KA.keep_run_inputs(save_run(tmp_path, files))
        analyse(specimens, V2, "2026-12-20T09:00:00")
        run = save_run(tmp_path, files, "JCFIT_SS316_002")
        assert KA.keep_run_inputs(run).replaced == () and KA.unlinked_note(run) == ""

    def test_a_folder_that_cannot_be_seen_proves_nothing(self, specimens, tmp_path):
        """A drive that is not connected: the link is kept."""
        files = analyse(specimens, V1)
        (specimens / ID).rename(tmp_path / "elsewhere")
        run = save_run(tmp_path, files)
        kept = KA.keep_run_inputs(run)
        assert (kept.missing, kept.replaced) == (tuple(files), ())
        assert KA.unlinked_note(run) == ""

    def test_the_test_was_deleted(self, specimens, tmp_path):
        files = analyse(specimens, V1)
        for path in [p for p in (specimens / ID).rglob("*") if p.is_file()]:
            path.unlink()
        run = save_run(tmp_path, files)
        assert KA.keep_run_inputs(run).replaced == tuple(files)
        assert list(run_record(run).triples((None, None, None))) == [
            (DYN.JCFIT_SS316_001_CalibActivity, PROV.wasInformedBy, DYN[TEST])]


class TestKeptCopies:
    def test_names_the_copies_and_makes_none(self, specimens, tmp_path):
        files = analyse(specimens, V1)
        run = save_run(tmp_path, files)
        assert KA.kept_copies(run) == []
        assert not (specimens / ID / "analyses").exists()
        assert KA.keep_run_inputs(run).folders == tuple(KA.kept_copies(run))


class TestNewRecordDescribesKeptVersions:
    def _record(self, specimens):
        return Graph().parse(specimens / ID / f"{TEST}.ttl", format="turtle")

    def test_a_replaced_file_still_resolves(self, specimens, tmp_path):
        old = analyse(specimens, V1)
        folder, = KA.keep_run_inputs(save_run(tmp_path, old)).folders
        new = analyse(specimens, V2, "2026-12-20T09:00:00")
        record = self._record(specimens)
        node = URIRef(*old)
        assert (node, RDF.type, DYN.AnalysisFile) in record
        assert str(record.value(node, DYN.hasFilePath)) == f"analyses/{folder.name}/processed/{CSV_NAME}"
        assert (specimens / ID / str(record.value(node, DYN.hasFilePath))).read_bytes() == V1
        run = record.value(node, PROV.wasGeneratedBy)
        assert (run, RDF.type, DYN.SHPBAnalysisActivity) in record
        # the test names only what is current
        current = URIRef(*new)
        assert set(record.objects(DYN[TEST], DYN.hasAnalysisFile)) == {current}
        assert set(record.objects(DYN[TEST], DYN.hasAnalysis)) == {record.value(current, PROV.wasGeneratedBy)} != {run}
        # and the file name leads to the current file only
        assert recorded_checksums(specimens / ID / "processed" / CSV_NAME, record) == set(new.values())

    def test_a_version_no_run_read_is_forgotten(self, specimens):
        old = analyse(specimens, V1)
        analyse(specimens, V2, "2026-12-20T09:00:00")
        assert (URIRef(*old), None, None) not in self._record(specimens)

    def test_the_same_result_again(self, specimens, tmp_path):
        """One file node, made by the new run; the run that made the kept copy stays described."""
        files = analyse(specimens, V1)
        KA.keep_run_inputs(save_run(tmp_path, files))
        assert analyse(specimens, V1, "2026-12-20T09:00:00") == files
        record = self._record(specimens)
        node = URIRef(*files)
        assert list(record.objects(node, PROV.wasGeneratedBy)) == [DYN[f"{TEST}_Analysis_20261220T090000"]]
        assert str(record.value(node, DYN.hasFilePath)) == f"processed/{CSV_NAME}"
        assert len(set(record.subjects(RDF.type, DYN.SHPBAnalysisActivity))) == 2

    def test_an_unreadable_copy_does_not_stop_the_analysis(self, specimens, tmp_path):
        folder, = KA.keep_run_inputs(save_run(tmp_path, analyse(specimens, V1))).folders
        (folder / f"{TEST}.ttl").write_text("not turtle <", encoding="utf-8")
        analyse(specimens, V2, "2026-12-20T09:00:00")
        assert len(set(self._record(specimens).subjects(RDF.type, DYN.AnalysisFile))) == 1


class TestSearchesLeaveTheCopiesOut:
    @pytest.fixture
    def kept(self, specimens, tmp_path):
        (specimens / ID).mkdir()
        (specimens / ID / f"{ID}_specimen.ttl").write_text(
            f"<{DYN.DYNML_SS316_0040}> a <{DYN.Specimen}> .", encoding="utf-8")
        folder, = KA.keep_run_inputs(save_run(tmp_path, analyse(specimens, V1))).folders
        return folder

    def test_walk(self, kept, specimens):
        assert {p.name for p in KA.record_files(specimens)} == {f"{ID}_specimen.ttl", f"{TEST}.ttl"}
        assert {p.name for p in KA.record_files(specimens, "*.csv")} == {CSV_NAME}
        assert not any(p.is_relative_to(kept) for p in KA.record_files(specimens))
        assert [p.name for p in KA.record_files(kept)] == [f"{TEST}.ttl"]  # asked for directly
        assert list(KA.record_files(specimens / "missing")) == []

    def test_reference_index(self, kept, specimens):
        from dynamat.ontology.query.reference_index import PROV_WAS_INFORMED_BY, ReferenceIndex

        found = ReferenceIndex([specimens]).referrers(PROV_WAS_INFORMED_BY, {str(DYN[TEST])})
        assert [r.file for r in found] == [specimens / ID / f"{TEST}.ttl"]

    def test_instance_index(self, kept, specimens, ontology_manager):
        from dynamat.ontology.query import InstanceQueryBuilder

        builder = InstanceQueryBuilder(ontology_manager)
        assert builder.scan_and_index(specimens, str(DYN.SHPBCompression), recursive=True) == 1

    def test_tree_validation(self, kept, specimens):
        from dynamat.ontology.tree_validation import _collect_files

        assert {path.name for _, path in _collect_files([specimens])} == {f"{ID}_specimen.ttl", f"{TEST}.ttl"}
        assert len(_collect_files([specimens])) == 2
        assert len(_collect_files([kept])) == 1

    def test_inspect_tab(self, kept, specimens, monkeypatch):
        from dynamat.gui.widgets.inspection import ttl_source

        monkeypatch.setattr(ttl_source.config, "specimen_roots", lambda: (specimens,))
        entry, = ttl_source.discover_ttls()
        assert [p.name for p in entry.ttl_files] == [f"{ID}_specimen.ttl", f"{TEST}.ttl"]
        assert ttl_source.build_subject_index([specimens])[str(DYN[TEST])] == specimens / ID / f"{TEST}.ttl"
