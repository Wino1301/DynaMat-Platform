"""Tests for the mtime-refreshed reverse-reference index (:mod:`reference_index`).

The index backs the delete guards in :mod:`reference_check`.  Its
contract is that every lookup reflects the TTL files on disk *now*,
without any writer signalling it — the headless calibration producers
and a data-repo sync pull never bump ``disk_reload_count`` — while an
unchanged tree costs a stat pass and no parsing.

Validates that:
- each default predicate (``prov:used``, ``prov:hadMember``,
  ``dyn:usedDesign``) is indexed and looked up, across several files and
  several targets at once;
- a file added after the first lookup is seen on the next lookup with no
  signal; a file rewritten in place drops its old link and gains the new
  one; a deleted file loses its links;
- an unparseable file is logged, contributes nothing, and is not
  re-parsed until its stamp changes;
- missing roots are tolerated and picked up once they appear;
- a no-change refresh parses zero files (asserted on the summary, not on
  wall-clock);
- ``OntologyManager.get_reference_index`` returns one shared index per
  resolved root set.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from rdflib import URIRef

from dynamat.ontology.query import ReferenceIndex
from dynamat.ontology.query.reference_index import (
    DEFAULT_PREDICATES,
    DYN_USED_DESIGN,
    PROV_HAD_MEMBER,
    PROV_USED,
    PROV_WAS_DERIVED_FROM,
    PROV_WAS_INFORMED_BY,
    Referrer,
)

DYN = "https://dynamat.utep.edu/ontology#"

_PREFIXES = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n\n"
)


def _u(local: str) -> URIRef:
    return URIRef(f"{DYN}{local}")


def _write(path: Path, body: str) -> Path:
    """Write a TTL file (prefixes + *body*), creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_PREFIXES + body, encoding="utf-8")
    return path


def _bump_mtime(path: Path, seconds: int = 10) -> None:
    """Move *path*'s mtime forward explicitly so the test is not timing-bound."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + seconds * 1_000_000_000))


@pytest.fixture
def tree(tmp_path) -> Path:
    """A small calibration-like tree with one file per predicate."""
    root = tmp_path / "calibration"
    _write(
        root / "SS316" / "run_001" / "activity.ttl",
        "dyn:Run001_Activity prov:used dyn:Test_A, dyn:Test_B .\n",
    )
    _write(
        root / "SS316" / "run_002" / "activity.ttl",
        "dyn:Run002_Activity prov:used dyn:Test_B .\n",
    )
    _write(
        root / "SS316" / "ensemble" / "card.ttl",
        "dyn:Ens_Card prov:hadMember dyn:Card_001, dyn:Card_002 .\n",
    )
    _write(
        root / "batches" / "model.ttl",
        "dyn:Model_001 dyn:usedDesign dyn:Design_X ;\n"
        '    dyn:hasNote "not indexed" .\n',
    )
    return root


class TestLookup:
    """Build + lookup for each default predicate."""

    def test_default_predicates(self, tree):
        index = ReferenceIndex([tree])
        assert set(index.predicates) == {
            PROV_USED, PROV_WAS_INFORMED_BY, PROV_HAD_MEMBER,
            PROV_WAS_DERIVED_FROM, DYN_USED_DESIGN}
        assert dict(DEFAULT_PREDICATES)[PROV_USED] == "prov:used"

    def test_prov_used_across_files(self, tree):
        index = ReferenceIndex([tree])
        found = index.referrers(PROV_USED, {_u("Test_B")})
        assert {r.referrer_uri for r in found} == {
            f"{DYN}Run001_Activity", f"{DYN}Run002_Activity",
        }
        assert all(r.predicate == "prov:used" for r in found)
        assert all(r.target_uri == f"{DYN}Test_B" for r in found)
        assert {r.file.parent.name for r in found} == {"run_001", "run_002"}

    def test_several_targets_attributed(self, tree):
        index = ReferenceIndex([tree])
        found = index.referrers(
            PROV_HAD_MEMBER, [_u("Card_001"), _u("Card_002"), _u("Card_999")],
        )
        assert {r.target_uri for r in found} == {f"{DYN}Card_001", f"{DYN}Card_002"}
        assert {r.referrer_uri for r in found} == {f"{DYN}Ens_Card"}
        assert all(r.predicate == "prov:hadMember" for r in found)

    def test_used_design(self, tree):
        index = ReferenceIndex([tree])
        found = index.referrers(DYN_USED_DESIGN, {f"{DYN}Design_X"})  # str target
        assert found == [
            Referrer(
                referrer_uri=f"{DYN}Model_001",
                file=tree / "batches" / "model.ttl",
                predicate="dyn:usedDesign",
                target_uri=f"{DYN}Design_X",
            )
        ]

    def test_predicates_do_not_cross(self, tree):
        """A target linked by one predicate is not found under another."""
        index = ReferenceIndex([tree])
        assert index.referrers(PROV_HAD_MEMBER, {_u("Test_B")}) == []
        assert index.referrers(PROV_USED, {_u("Design_X")}) == []

    def test_results_sorted_by_file(self, tree):
        index = ReferenceIndex([tree])
        found = index.referrers(PROV_USED, {_u("Test_A"), _u("Test_B")})
        keys = [(str(r.file), r.referrer_uri, r.target_uri) for r in found]
        assert keys == sorted(keys)
        assert len(found) == 3

    def test_empty_targets_skip_the_disk(self, tree):
        index = ReferenceIndex([tree])
        assert index.referrers(PROV_USED, set()) == []
        assert index.referrers(PROV_USED, ["", ""]) == []
        # Nothing was parsed: the next refresh parses the whole tree.
        assert index.refresh().files_parsed == 4

    def test_unindexed_predicate_raises(self, tree):
        index = ReferenceIndex([tree])
        with pytest.raises(KeyError):
            index.referrers(URIRef(f"{DYN}hasNote"), {_u("x")})

    def test_custom_predicates(self, tree):
        index = ReferenceIndex([tree], predicates={PROV_USED: "used"})
        assert index.predicates == (PROV_USED,)
        found = index.referrers(PROV_USED, {_u("Test_A")})
        assert [r.predicate for r in found] == ["used"]
        with pytest.raises(KeyError):
            index.referrers(PROV_HAD_MEMBER, {_u("Card_001")})


class TestRefresh:
    """The index tracks disk by stamp, with no writer signal."""

    def test_no_change_parses_nothing(self, tree):
        index = ReferenceIndex([tree])
        first = index.refresh()
        assert (first.files_seen, first.files_parsed, first.files_dropped) == (4, 4, 0)
        second = index.refresh()
        assert (second.files_seen, second.files_parsed, second.files_dropped) == (4, 0, 0)

    def test_added_file_seen_next_call(self, tree):
        index = ReferenceIndex([tree])
        assert index.referrers(PROV_USED, {_u("Test_C")}) == []

        # A sync pull / headless runner drops a new run in: no bump.
        _write(
            tree / "SS316" / "run_003" / "activity.ttl",
            "dyn:Run003_Activity prov:used dyn:Test_C .\n",
        )
        found = index.referrers(PROV_USED, {_u("Test_C")})
        assert [r.referrer_uri for r in found] == [f"{DYN}Run003_Activity"]
        assert index.refresh().files_parsed == 0

    def test_modified_file_relinks(self, tree):
        index = ReferenceIndex([tree])
        path = tree / "SS316" / "run_002" / "activity.ttl"
        assert index.referrers(PROV_USED, {_u("Test_B")})

        _write(path, "dyn:Run002_Activity prov:used dyn:Test_D .\n")
        _bump_mtime(path)

        found_b = index.referrers(PROV_USED, {_u("Test_B")})
        assert {r.referrer_uri for r in found_b} == {f"{DYN}Run001_Activity"}
        found_d = index.referrers(PROV_USED, {_u("Test_D")})
        assert [r.referrer_uri for r in found_d] == [f"{DYN}Run002_Activity"]

    def test_deleted_file_drops_links(self, tree):
        index = ReferenceIndex([tree])
        assert index.referrers(DYN_USED_DESIGN, {_u("Design_X")})

        (tree / "batches" / "model.ttl").unlink()
        assert index.referrers(DYN_USED_DESIGN, {_u("Design_X")}) == []
        summary = index.refresh()
        assert summary.files_seen == 3
        assert summary.files_dropped == 0  # already dropped by the lookup

    def test_deleted_file_counted_in_summary(self, tree):
        index = ReferenceIndex([tree])
        index.refresh()
        (tree / "SS316" / "run_001" / "activity.ttl").unlink()
        summary = index.refresh()
        assert (summary.files_seen, summary.files_parsed, summary.files_dropped) == (3, 0, 1)

    def test_unparseable_file_logged_once(self, tree, caplog):
        bad = _write(tree / "SS316" / "broken" / "bad.ttl", "dyn:X prov:used .\n")
        index = ReferenceIndex([tree])

        with caplog.at_level(logging.WARNING, logger="dynamat.ontology.query.reference_index"):
            first = index.refresh()
        assert first.parse_failures == 1
        assert first.files_parsed == 5
        assert any("bad.ttl" in rec.getMessage() for rec in caplog.records)
        # The good files still answer.
        assert index.referrers(PROV_USED, {_u("Test_A")})

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dynamat.ontology.query.reference_index"):
            second = index.refresh()
        assert (second.files_parsed, second.parse_failures) == (0, 0)
        assert not caplog.records

        # Repaired in place: re-parsed because its stamp moved.
        _write(bad, "dyn:X prov:used dyn:Test_Z .\n")
        _bump_mtime(bad)
        third = index.refresh()
        assert (third.files_parsed, third.parse_failures) == (1, 0)
        assert [r.referrer_uri for r in index.referrers(PROV_USED, {_u("Test_Z")})] == [
            f"{DYN}X"
        ]

    def test_missing_roots_tolerated(self, tmp_path, tree):
        later = tmp_path / "restricted" / "calibration"
        index = ReferenceIndex([tmp_path / "never", later, tree])
        assert len(index.referrers(PROV_USED, {_u("Test_B")})) == 2

        # The restricted root appears later and is picked up.
        _write(later / "run" / "activity.ttl", "dyn:Hidden prov:used dyn:Test_B .\n")
        assert len(index.referrers(PROV_USED, {_u("Test_B")})) == 3

    def test_all_roots_missing(self, tmp_path):
        index = ReferenceIndex([tmp_path / "a", tmp_path / "b"])
        assert index.referrers(PROV_USED, {_u("Test_A")}) == []
        assert index.refresh().files_seen == 0

    def test_only_ttl_files_indexed(self, tree):
        """Non-TTL files and a directory named ``*.ttl`` are not indexed."""
        (tree / "SS316" / "run_001" / "notes.txt").write_text(
            _PREFIXES + "dyn:Txt prov:used dyn:Test_A .\n", encoding="utf-8",
        )
        _write(
            tree / "odd.ttl" / "inner.ttl",
            "dyn:Nested prov:used dyn:Test_A .\n",
        )
        index = ReferenceIndex([tree])
        assert index.refresh().files_seen == 5
        assert {r.referrer_uri for r in index.referrers(PROV_USED, {_u("Test_A")})} == {
            f"{DYN}Run001_Activity", f"{DYN}Nested",
        }

    def test_overlapping_roots_count_once(self, tree):
        index = ReferenceIndex([tree, tree / "SS316"])
        assert index.refresh().files_seen == 4
        assert len(index.referrers(PROV_USED, {_u("Test_B")})) == 2


class TestManagerRegistry:
    """``OntologyManager.get_reference_index`` shares one index per root set."""

    def test_same_roots_same_index(self, ontology_manager, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        first = ontology_manager.get_reference_index((a, b))
        # Same roots spelled differently resolve to the same key.
        again = ontology_manager.get_reference_index([tmp_path / "x" / ".." / "a", b])
        assert again is first
        assert first.roots == (a, b)

    def test_different_roots_different_index(self, ontology_manager, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        assert (
            ontology_manager.get_reference_index((a, b))
            is not ontology_manager.get_reference_index((a,))
        )
        assert (
            ontology_manager.get_reference_index((a, b))
            is not ontology_manager.get_reference_index((b, a))
        )

    def test_writer_bump_keeps_index(self, ontology_manager, tmp_path):
        """A writer bump does not replace the index (it needs no signal)."""
        index = ontology_manager.get_reference_index((tmp_path,))
        ontology_manager.bump_disk_reload_count()
        assert ontology_manager.get_reference_index((tmp_path,)) is index
