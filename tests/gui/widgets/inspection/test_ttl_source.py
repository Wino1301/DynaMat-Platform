"""Unit tests for dynamat.gui.widgets.inspection.ttl_source.

Covers the filesystem-facing helpers with a synthetic specimen tree pointed at
via monkeypatched ``config.specimen_roots`` — no real user_data needed.

Validates that:
- ``discover_ttls`` groups a specimen's top-level ``*.ttl`` files into one
  entry, orders the ``_specimen.ttl`` file first, and ignores the ``raw/`` /
  ``processed/`` data subtrees.
- ``short_id`` strips the ``DYNML-`` prefix.
- ``load_graph`` merges multiple files and tolerates a malformed one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.gui.widgets.inspection import ttl_source
from dynamat.gui.widgets.inspection.ttl_source import (
    SpecimenTtls,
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


@pytest.fixture
def specimen_root(tmp_path: Path, monkeypatch) -> Path:
    """A one-specimen tree with two metadata TTLs + ignored data subdirs."""
    spec = tmp_path / "DYNML-A356-0001"
    (spec / "raw").mkdir(parents=True)
    (spec / "processed").mkdir(parents=True)
    (spec / "DYNML-A356-0001_specimen.ttl").write_text(_SPEC_TTL, encoding="utf-8")
    (spec / "DYNML-A356-0001_SHPBTest_2026.ttl").write_text(_TEST_TTL, encoding="utf-8")
    # Decoys that must NOT be discovered as metadata TTLs.
    (spec / "raw" / "signals_raw.csv").write_text("time,incident\n0,0\n", encoding="utf-8")

    monkeypatch.setattr(ttl_source.config, "specimen_roots", lambda: [tmp_path])
    return tmp_path


class TestDiscoverTtls:

    def test_groups_specimen_files(self, specimen_root):
        entries = discover_ttls()
        assert len(entries) == 1
        assert entries[0].specimen_id == "DYNML-A356-0001"
        assert len(entries[0].ttl_files) == 2

    def test_specimen_file_ordered_first(self, specimen_root):
        entries = discover_ttls()
        assert entries[0].ttl_files[0].stem.endswith("_specimen")

    def test_data_subtrees_ignored(self, specimen_root):
        entries = discover_ttls()
        names = {p.name for p in entries[0].ttl_files}
        assert all(n.endswith(".ttl") for n in names)
        assert "signals_raw.csv" not in names

    def test_short_id_strips_prefix(self):
        entry = SpecimenTtls(specimen_id="DYNML-A356-0001", ttl_files=())
        assert entry.short_id == "A356-0001"


class TestLoadGraph:

    def test_merges_files(self, specimen_root):
        entries = discover_ttls()
        graph = load_graph(entries[0].ttl_files)
        # Triples from both the specimen and the test file are present.
        assert len(graph) == 2

    def test_tolerates_malformed_file(self, tmp_path):
        good = tmp_path / "good.ttl"
        good.write_text(_SPEC_TTL, encoding="utf-8")
        bad = tmp_path / "bad.ttl"
        bad.write_text("this is not turtle @@@", encoding="utf-8")
        graph = load_graph([good, bad])
        assert len(graph) == 1  # good file survives, bad one skipped
