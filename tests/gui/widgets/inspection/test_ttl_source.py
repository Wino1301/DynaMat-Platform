"""Unit tests for dynamat.gui.widgets.inspection.ttl_source.

Covers the filesystem-facing helpers with a synthetic specimen tree pointed at
via monkeypatched ``config.specimen_roots`` — no real user_data needed.

Validates that:
- ``discover_ttls`` groups a specimen's ``*.ttl`` files into one entry,
  *recurses* into per-activity subfolders (``*_SimRun_*/``), orders the
  ``_specimen.ttl`` file first, and ignores the ``raw/`` / ``processed/`` data
  subtrees (including those nested under an activity subfolder).
- ``categorize`` / ``SpecimenTtls.by_category`` bucket files for the grouped
  left tree.
- ``short_id`` strips the ``DYNML-`` prefix.
- ``load_graph`` merges multiple files and tolerates a malformed one.
- ``build_subject_index`` maps subject URIs to their defining file, preferring
  the file that carries the ``rdf:type`` triple.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.gui.widgets.inspection import ttl_source
from dynamat.gui.widgets.inspection.ttl_source import (
    CATEGORY_SIMULATIONS,
    CATEGORY_SPECIMEN,
    CATEGORY_TESTS,
    SpecimenTtls,
    build_subject_index,
    categorize,
    discover_ttls,
    load_graph,
)

_SPEC_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:DYNML_A356_0001 a dyn:Specimen .
"""

_TEST_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:DYNML_A356_0001 dyn:hasSHPBCompressionTest dyn:Test_1 .
"""

_SIM_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
dyn:DYNML_A356_0001_SimRun_001 a dyn:SHPBSimulationActivity .
"""


@pytest.fixture
def specimen_root(tmp_path: Path, monkeypatch) -> Path:
    """A one-specimen tree: two top-level TTLs + a nested activity TTL + data."""
    spec = tmp_path / "DYNML-A356-0001"
    (spec / "raw").mkdir(parents=True)
    (spec / "processed").mkdir(parents=True)
    (spec / "DYNML-A356-0001_specimen.ttl").write_text(_SPEC_TTL, encoding="utf-8")
    (spec / "DYNML-A356-0001_SHPBTest_2026.ttl").write_text(_TEST_TTL, encoding="utf-8")
    # Activity TTL nested in a subfolder — must be discovered recursively.
    sim = spec / "DYNML-A356-0001_SimRun_001"
    (sim / "processed").mkdir(parents=True)
    (sim / "DYNML-A356-0001_SimRun_001.ttl").write_text(_SIM_TTL, encoding="utf-8")
    # Decoys that must NOT be discovered as metadata TTLs.
    (spec / "raw" / "signals_raw.csv").write_text("time,incident\n0,0\n", encoding="utf-8")
    (sim / "processed" / "sim_stress.csv").write_text("a,b\n0,0\n", encoding="utf-8")

    monkeypatch.setattr(ttl_source.config, "specimen_roots", lambda: [tmp_path])
    return tmp_path


class TestDiscoverTtls:

    def test_groups_specimen_files(self, specimen_root):
        entries = discover_ttls()
        assert len(entries) == 1
        assert entries[0].specimen_id == "DYNML-A356-0001"
        assert len(entries[0].ttl_files) == 3

    def test_discovers_activity_subfolder_ttls(self, specimen_root):
        entries = discover_ttls()
        names = {p.name for p in entries[0].ttl_files}
        assert "DYNML-A356-0001_SimRun_001.ttl" in names

    def test_specimen_file_ordered_first(self, specimen_root):
        entries = discover_ttls()
        assert entries[0].ttl_files[0].stem.endswith("_specimen")

    def test_data_subtrees_ignored(self, specimen_root):
        entries = discover_ttls()
        names = {p.name for p in entries[0].ttl_files}
        assert all(n.endswith(".ttl") for n in names)
        assert "signals_raw.csv" not in names
        assert "sim_stress.csv" not in names

    def test_short_id_strips_prefix(self):
        entry = SpecimenTtls(specimen_id="DYNML-A356-0001", ttl_files=())
        assert entry.short_id == "A356-0001"


class TestCategorize:

    def test_categorize_by_filename(self, tmp_path):
        assert categorize(tmp_path / "X_specimen.ttl") == CATEGORY_SPECIMEN
        assert categorize(tmp_path / "X_SHPBTest.ttl") == CATEGORY_TESTS
        assert categorize(tmp_path / "X_SimRun_001.ttl") == CATEGORY_SIMULATIONS

    def test_by_category_groups_in_order(self, specimen_root):
        entry = discover_ttls()[0]
        cats = [cat for cat, _ in entry.by_category()]
        assert cats == [CATEGORY_SPECIMEN, CATEGORY_TESTS, CATEGORY_SIMULATIONS]


class TestLoadGraph:

    def test_merges_files(self, specimen_root):
        entries = discover_ttls()
        graph = load_graph(entries[0].ttl_files)
        # One triple from each of the three discovered files.
        assert len(graph) == 3

    def test_tolerates_malformed_file(self, tmp_path):
        good = tmp_path / "good.ttl"
        good.write_text(_SPEC_TTL, encoding="utf-8")
        bad = tmp_path / "bad.ttl"
        bad.write_text("this is not turtle @@@", encoding="utf-8")
        graph = load_graph([good, bad])
        assert len(graph) == 1  # good file survives, bad one skipped


class TestBuildSubjectIndex:

    def test_maps_subject_to_defining_file(self, tmp_path):
        root = tmp_path / "tree"
        root.mkdir()
        spec = root / "DYNML-A356-0001_specimen.ttl"
        spec.write_text(_SPEC_TTL, encoding="utf-8")
        index = build_subject_index([root])
        key = "https://dynamat.utep.edu/ontology#DYNML_A356_0001"
        assert index[key] == spec

    def test_typed_definition_wins_over_reference(self, tmp_path):
        root = tmp_path / "tree"
        root.mkdir()
        # The test file only *references* the specimen (no rdf:type); the
        # specimen file *defines* it (carries rdf:type) and should win.
        (root / "a_reference.ttl").write_text(_TEST_TTL, encoding="utf-8")
        defining = root / "z_specimen.ttl"
        defining.write_text(_SPEC_TTL, encoding="utf-8")
        index = build_subject_index([root])
        key = "https://dynamat.utep.edu/ontology#DYNML_A356_0001"
        assert index[key] == defining
