"""
Tests for :mod:`dynamat.sync.reconcile` — specimen-bundle reconciliation.

Builds synthetic specimen bundles (specimen TTL + test TTL + nested FEA
model folder, with the identity token embedded in URIs, the
``hasSpecimenID`` literal, and filenames) and exercises:

- ``classify`` → DEDUPE / UNION / CONFLICT (file-centric, BNode-safe)
- ``union_into`` copies only the complementary files
- ``rename_specimen`` rewrites the identity token everywhere — graph
  URIs, literals, filenames, nested folders, and the bundle folder
- ``rewrite_referrers`` retargets cross-bundle references (a calibration
  run that ``prov:used`` a renamed specimen's test) and skips the bundle
- the token rewrite keeps every other byte of a file (line ends, exact
  numbers) and refuses a file where text and graph rewrites differ;
  ``find_referrers`` / ``referrer_roots`` find the records that name an ID
- ``rename_calibration_run`` applies the shared rename engine to a
  calibration run folder (single-spelling token: TTL URIs, JSON text,
  filename prefixes, folder) for the export-time contested re-claim
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, URIRef

from dynamat.sync import (
    classify,
    find_referrers,
    referrer_roots,
    rename_calibration_run,
    rename_specimen,
    rewrite_referrers,
    union_into,
    Verdict,
)

_DYN = "https://dynamat.utep.edu/ontology#"
_PROV_USED = URIRef("http://www.w3.org/ns/prov#used")


def _calibration_ttl(*sids: str) -> str:
    """A calibration activity that ``prov:used`` each specimen's SHPB test."""
    used = " ,\n        ".join(f"dyn:{s.replace('-', '_')}_SHPBTest" for s in sids)
    return (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix prov: <http://www.w3.org/ns/prov#> .\n\n"
        "dyn:PINN_A356_001_calibration_activity a dyn:JCCalibrationActivity ;\n"
        f"    prov:used {used} .\n"
    )


def _specimen_ttl(sid: str, *, note: str | None = None) -> str:
    u = sid.replace("-", "_")
    extra = f' ;\n    dyn:hasNote "{note}"' if note else ""
    return (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n"
        f"dyn:{u} a dyn:Specimen ;\n"
        f'    dyn:hasSpecimenID "{sid}"^^xsd:string ;\n'
        f"    dyn:hasSHPBCompressionTest dyn:{u}_SHPBTest{extra} .\n"
    )


def _test_ttl(sid: str) -> str:
    u = sid.replace("-", "_")
    return (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n\n"
        f"dyn:{u}_SHPBTest a dyn:SHPBCompressionTest ;\n"
        f"    dyn:hasDataSeries dyn:{u}_SHPBTest_stress_1w .\n"
    )


def _make_bundle(
    root: Path, sid: str, *, with_test: bool = True, note: str | None = None,
    with_model: bool = False,
) -> Path:
    u = sid.replace("-", "_")
    d = root / sid
    d.mkdir(parents=True)
    (d / f"{sid}_specimen.ttl").write_text(_specimen_ttl(sid, note=note), encoding="utf-8")
    if with_test:
        (d / f"{u}_SHPBTest.ttl").write_text(_test_ttl(sid), encoding="utf-8")
    if with_model:
        mg = d / f"{sid}_ModelGen_001"
        mg.mkdir()
        (mg / f"{sid}_ModelGen_001.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            f"dyn:{u}_Model_001 a dyn:ModelInstance .\n",
            encoding="utf-8",
        )
        (mg / f"{sid}_Model_001.k").write_text("*KEYWORD\n", encoding="utf-8")
    return d


class TestClassify:
    def test_dedupe_identical(self, tmp_path):
        a = _make_bundle(tmp_path / "local", "DYNML-A356-0001")
        b = _make_bundle(tmp_path / "incoming", "DYNML-A356-0001")
        c = classify(a, b)
        assert c.verdict is Verdict.DEDUPE

    def test_union_complementary_files(self, tmp_path):
        # local has only the specimen; incoming adds the test TTL.
        a = _make_bundle(tmp_path / "local", "DYNML-A356-0001", with_test=False)
        b = _make_bundle(tmp_path / "incoming", "DYNML-A356-0001", with_test=True)
        c = classify(a, b)
        assert c.verdict is Verdict.UNION
        assert any("SHPBTest.ttl" in f for f in c.extra_in_incoming)

    def test_conflict_shared_file_differs(self, tmp_path):
        a = _make_bundle(tmp_path / "local", "DYNML-A356-0001", note="local")
        b = _make_bundle(tmp_path / "incoming", "DYNML-A356-0001", note="incoming")
        c = classify(a, b)
        assert c.verdict is Verdict.CONFLICT
        assert any("specimen.ttl" in f for f in c.conflicting_files)

    def test_conflict_wins_over_extra_files(self, tmp_path):
        # A differing shared file makes it CONFLICT even with extra files.
        a = _make_bundle(tmp_path / "local", "DYNML-A356-0001", note="local", with_test=False)
        b = _make_bundle(tmp_path / "incoming", "DYNML-A356-0001", note="incoming", with_test=True)
        assert classify(a, b).verdict is Verdict.CONFLICT


class TestUnionInto:
    def test_copies_only_missing_files(self, tmp_path):
        a = _make_bundle(tmp_path / "local", "DYNML-A356-0001", with_test=False)
        b = _make_bundle(tmp_path / "incoming", "DYNML-A356-0001", with_test=True)
        copied = union_into(a, b)
        assert any("SHPBTest.ttl" in f for f in copied)
        assert (a / "DYNML_A356_0001_SHPBTest.ttl").exists()
        # the specimen TTL was already present — not re-copied
        assert all("specimen.ttl" not in f for f in copied)


class TestRenameSpecimen:
    def test_rewrites_token_everywhere(self, tmp_path):
        old, new = "DYNML-A356-0001", "DYNML-A356-0099"
        bundle = _make_bundle(tmp_path / "t", old, with_test=True, with_model=True)

        new_dir = rename_specimen(bundle, old, new)

        # folder renamed
        assert new_dir.name == new
        assert not bundle.exists()

        # files renamed (both hyphen and underscore spellings)
        assert (new_dir / f"{new}_specimen.ttl").exists()
        assert (new_dir / "DYNML_A356_0099_SHPBTest.ttl").exists()
        assert (new_dir / f"{new}_ModelGen_001" / f"{new}_Model_001.k").exists()

        # graph content rewritten: new URI + literal present, old token gone
        g = Graph()
        g.parse(str(new_dir / f"{new}_specimen.ttl"), format="turtle")
        subjects = {str(s) for s in g.subjects()}
        assert f"{_DYN}DYNML_A356_0099" in subjects
        assert f"{_DYN}DYNML_A356_0001" not in subjects
        ids = [str(o) for o in g.objects(predicate=None) if str(o) == new]
        assert new in ids  # hasSpecimenID literal updated

        # no trace of the old token anywhere in the renamed tree
        for path in new_dir.rglob("*"):
            assert "DYNML_A356_0001" not in path.name
            assert "DYNML-A356-0001" not in path.name
            if path.suffix == ".ttl":
                text = path.read_text(encoding="utf-8")
                assert "DYNML_A356_0001" not in text
                assert "DYNML-A356-0001" not in text


class TestRewriteReferrers:
    def test_retargets_calibration_prov_used(self, tmp_path):
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0099"
        specimens = tmp_path / "specimens"
        calibration = tmp_path / "calibration"
        calibration.mkdir(parents=True)
        bundle = _make_bundle(specimens, old, with_test=True)
        cal = calibration / "run.ttl"
        cal.write_text(_calibration_ttl(old), encoding="utf-8")

        new_dir = rename_specimen(bundle, old, new)
        modified = rewrite_referrers(
            old, new, (specimens, calibration), skip_dir=new_dir,
        )

        assert cal in modified
        g = Graph()
        g.parse(str(cal), format="turtle")
        used = {str(o) for o in g.objects(None, _PROV_USED)}
        assert f"{_DYN}DYNML_SS316_0099_SHPBTest" in used
        assert f"{_DYN}DYNML_SS316_0009_SHPBTest" not in used

    def test_skips_the_renamed_bundle(self, tmp_path):
        # The bundle's own TTLs are already rewritten by rename_specimen;
        # passing the bundle root via skip_dir must leave them out of the
        # returned set (no double-processing).
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0099"
        specimens = tmp_path / "specimens"
        bundle = _make_bundle(specimens, old, with_test=True)
        new_dir = rename_specimen(bundle, old, new)

        modified = rewrite_referrers(old, new, (specimens,), skip_dir=new_dir)
        assert modified == []


def _make_run(root: Path, run_name: str) -> Path:
    """Synthetic calibration run folder in the writer's on-disk shape."""
    d = root / "SS316" / "single_seed" / run_name
    d.mkdir(parents=True)
    (d / f"{run_name}_calibration_activity.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix prov: <http://www.w3.org/ns/prov#> .\n\n"
        f"dyn:{run_name}_CalibActivity a dyn:JCCalibrationActivity ;\n"
        "    prov:used dyn:DYNML_SS316_0009_SHPBTest .\n",
        encoding="utf-8",
    )
    (d / f"{run_name}_parameter_card.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix prov: <http://www.w3.org/ns/prov#> .\n\n"
        f"dyn:{run_name}_CalibCard a dyn:JCParameterCard ;\n"
        f"    prov:wasGeneratedBy dyn:{run_name}_CalibActivity .\n",
        encoding="utf-8",
    )
    (d / f"{run_name}_training_card.json").write_text(
        f'{{"run": "{run_name}", "material_name": "SS316"}}',
        encoding="utf-8",
    )
    (d / f"{run_name}_checkpoint_final.pt").write_bytes(b"\x00\x01\x02")
    logs = d / "logs"
    logs.mkdir()
    (logs / "epoch_metrics.csv").write_text("epoch,loss\n0,1.0\n", encoding="utf-8")
    return d


class TestRenameCalibrationRun:
    """Single-spelling token rename for the export-time contested re-claim."""

    def test_rewrites_token_everywhere(self, tmp_path):
        old, new = "JCPINN_SS316_021", "JCPINN_SS316_023"
        run = _make_run(tmp_path, old)

        new_dir = rename_calibration_run(run, old, new)

        # Folder + prefixed files renamed.
        assert new_dir.name == new
        assert not run.exists()
        assert (new_dir / f"{new}_calibration_activity.ttl").exists()
        assert (new_dir / f"{new}_parameter_card.ttl").exists()
        assert (new_dir / f"{new}_training_card.json").exists()
        assert (new_dir / f"{new}_checkpoint_final.pt").exists()
        # Unprefixed artefacts untouched.
        assert (new_dir / "logs" / "epoch_metrics.csv").exists()

        # Graph content rewritten, including the cross-file activity URI
        # on the card (prov:wasGeneratedBy).
        g = Graph()
        g.parse(str(new_dir / f"{new}_parameter_card.ttl"), format="turtle")
        subjects = {str(s) for s in g.subjects()}
        objects = {str(o) for o in g.objects()}
        assert f"{_DYN}{new}_CalibCard" in subjects
        assert f"{_DYN}{new}_CalibActivity" in objects
        assert not any(old in s for s in subjects | objects)

        # JSON text-rewritten; binary checkpoint bytes untouched.
        json_text = (new_dir / f"{new}_training_card.json").read_text(encoding="utf-8")
        assert new in json_text and old not in json_text
        assert (new_dir / f"{new}_checkpoint_final.pt").read_bytes() == b"\x00\x01\x02"

        # No trace of the old token anywhere in names or text content.
        for path in new_dir.rglob("*"):
            assert old not in path.name
            if path.suffix in (".ttl", ".json"):
                assert old not in path.read_text(encoding="utf-8")

    def test_outbound_specimen_reference_untouched(self, tmp_path):
        """The activity's prov:used test URI is a foreign token — preserved."""
        old, new = "JCPINN_SS316_021", "JCPINN_SS316_023"
        run = _make_run(tmp_path, old)
        new_dir = rename_calibration_run(run, old, new)
        g = Graph()
        g.parse(
            str(new_dir / f"{new}_calibration_activity.ttl"), format="turtle",
        )
        used = {str(o) for o in g.objects(None, _PROV_USED)}
        assert f"{_DYN}DYNML_SS316_0009_SHPBTest" in used

    def test_token_not_substring_of_ensemble_sibling(self):
        """Pin the substring-safety assumption the rename relies on.

        The single-seed token never appears inside the ensemble-run
        name for the same sequence — the ``_Ensemble_`` segment keeps
        the two counters' names disjoint, so a blanket text replace
        can't corrupt an ensemble sibling's name.
        """
        assert "JCPINN_SS316_021" not in "JCPINN_SS316_Ensemble_021"

    def test_no_referrers_is_noop(self, tmp_path):
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0099"
        specimens = tmp_path / "specimens"
        calibration = tmp_path / "calibration"
        calibration.mkdir(parents=True)
        # a calibration run that used a DIFFERENT specimen must be untouched
        cal = calibration / "other.ttl"
        cal.write_text(_calibration_ttl("DYNML-SS316-0010"), encoding="utf-8")
        before = cal.read_text(encoding="utf-8")

        bundle = _make_bundle(specimens, old, with_test=True)
        new_dir = rename_specimen(bundle, old, new)
        modified = rewrite_referrers(
            old, new, (specimens, calibration), skip_dir=new_dir,
        )

        assert modified == []
        assert cal.read_text(encoding="utf-8") == before

    def test_substring_safe_against_sibling_sequence(self, tmp_path):
        # Renaming -0009 must not touch a referrer that used -0099 (no
        # substring bleed; equal-length zero-padded sequences are safe).
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0500"
        specimens = tmp_path / "specimens"
        calibration = tmp_path / "calibration"
        calibration.mkdir(parents=True)
        cal = calibration / "run.ttl"
        cal.write_text(_calibration_ttl("DYNML-SS316-0009", "DYNML-SS316-0099"), encoding="utf-8")

        bundle = _make_bundle(specimens, old, with_test=True)
        new_dir = rename_specimen(bundle, old, new)
        rewrite_referrers(old, new, (specimens, calibration), skip_dir=new_dir)

        g = Graph()
        g.parse(str(cal), format="turtle")
        used = {str(o) for o in g.objects(None, _PROV_USED)}
        assert f"{_DYN}DYNML_SS316_0500_SHPBTest" in used  # renamed
        assert f"{_DYN}DYNML_SS316_0099_SHPBTest" in used  # untouched sibling
        assert f"{_DYN}DYNML_SS316_0009_SHPBTest" not in used


# -- the token rewrite keeps every other byte; the referrer search ------


_EXACT_SPEED = "4923.970707188033"


def _referrer_bytes(sid: str) -> bytes:
    """A CRLF calibration record with odd spacing and a 16-digit double."""
    u = sid.replace("-", "_")
    text = (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n"
        "dyn:RUN_X_001_CalibActivity   a dyn:JCCalibrationActivity ;\n"
        f'    dyn:hasNote "read {sid} on its first day"^^xsd:string ;\n'
        f'    dyn:hasPulseSpeed "{_EXACT_SPEED}"^^xsd:double ;\n'
        f"    prov:used dyn:{u}_SHPBTest .\n"
    )
    return text.replace("\n", "\r\n").encode("utf-8")


class TestTokenRewriteKeepsBytes:
    def test_referrer_keeps_every_other_byte(self, tmp_path):
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0099"
        calibration = tmp_path / "calibration"
        calibration.mkdir()
        record = calibration / "run.ttl"
        before = _referrer_bytes(old)
        record.write_bytes(before)

        assert rewrite_referrers(old, new, (calibration,)) == [record]

        expected = before.replace(b"DYNML_SS316_0009", b"DYNML_SS316_0099").replace(
            b"DYNML-SS316-0009", b"DYNML-SS316-0099")
        assert record.read_bytes() == expected
        assert f'"{_EXACT_SPEED}"'.encode() in record.read_bytes()

    def test_bundle_keeps_exact_numbers(self, tmp_path):
        old, new = "DYNML-A356-0001", "DYNML-A356-0099"
        bundle = _make_bundle(tmp_path / "t", old)
        test_ttl = bundle / "DYNML_A356_0001_SHPBTest.ttl"
        test_ttl.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n"
            "dyn:DYNML_A356_0001_SHPBTest a dyn:SHPBCompressionTest ;\n"
            f'    dyn:hasPulseSpeed "{_EXACT_SPEED}"^^xsd:double .\n',
            encoding="utf-8",
        )

        new_dir = rename_specimen(bundle, old, new)

        text = (new_dir / "DYNML_A356_0099_SHPBTest.ttl").read_text(encoding="utf-8")
        assert f'"{_EXACT_SPEED}"' in text
        assert "dyn:DYNML_A356_0099_SHPBTest" in text

    def test_refuses_a_token_the_text_does_not_spell_out(self, tmp_path):
        # An escaped underscore: the parsed literal holds the token, the
        # text does not, so a text replacement cannot give the rewritten
        # graph.  The file must be left as it was.
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0099"
        calibration = tmp_path / "calibration"
        calibration.mkdir()
        record = calibration / "run.ttl"
        before = (
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n\n"
            "dyn:RUN_X_001_CalibActivity dyn:hasNote \"DYNML\\u005FSS316_0009\" ;\n"
            "    dyn:hasOtherNote \"DYNML-SS316-0009\" .\n"
        ).encode("utf-8")
        record.write_bytes(before)

        with pytest.raises(ValueError, match="was not changed"):
            rewrite_referrers(old, new, (calibration,))
        assert record.read_bytes() == before


class TestFindReferrers:
    def test_both_spellings_outside_the_skipped_folder(self, tmp_path):
        old = "DYNML-SS316-0009"
        specimens = tmp_path / "specimens"
        calibration = tmp_path / "calibration"
        individuals = tmp_path / "individuals"
        bundle = _make_bundle(specimens, old)
        calibration.mkdir()
        individuals.mkdir()
        by_uri = calibration / "run.ttl"
        by_uri.write_text(_calibration_ttl(old), encoding="utf-8")
        by_literal = individuals / "bar_individuals.ttl"
        by_literal.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            'dyn:C350 dyn:hasNote "consensus over DYNML-SS316-0009" .\n',
            encoding="utf-8",
        )
        (calibration / "other.ttl").write_text(_calibration_ttl("DYNML-SS316-0010"), encoding="utf-8")

        found = find_referrers(old, (specimens, calibration, individuals, calibration), skip_dir=bundle)

        assert found == sorted([by_uri, by_literal])

    def test_rewrite_touches_exactly_the_files_found(self, tmp_path):
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0099"
        roots = [tmp_path / name for name in ("calibration", "individuals")]
        for root in roots:
            root.mkdir()
        (roots[0] / "run.ttl").write_text(_calibration_ttl(old), encoding="utf-8")
        (roots[1] / "consensus.ttl").write_text(_calibration_ttl(old, "DYNML-SS316-0010"), encoding="utf-8")
        untouched = roots[0] / "unrelated.ttl"
        untouched.write_text(_calibration_ttl("DYNML-SS316-0010"), encoding="utf-8")
        stamp = untouched.stat().st_mtime_ns

        found = find_referrers(old, roots)
        assert rewrite_referrers(old, new, roots) == found
        assert find_referrers(old, roots) == []
        assert untouched.stat().st_mtime_ns == stamp


    def test_a_file_root_is_checked_itself(self, tmp_path):
        old = "DYNML-SS316-0009"
        named = tmp_path / "run.ttl"
        named.write_text(_calibration_ttl(old), encoding="utf-8")
        other = tmp_path / "other.ttl"
        other.write_text(_calibration_ttl("DYNML-SS316-0010"), encoding="utf-8")
        assert find_referrers(old, [named, other, tmp_path / "gone.ttl"]) == [named]

    def test_rewrite_of_listed_files_searches_nothing_else(self, tmp_path):
        old, new = "DYNML-SS316-0009", "DYNML-SS316-0099"
        listed = tmp_path / "listed.ttl"
        unlisted = tmp_path / "unlisted.ttl"
        for record in (listed, unlisted):
            record.write_text(_calibration_ttl(old), encoding="utf-8")
        assert rewrite_referrers(old, new, (tmp_path,), files=[listed]) == [listed]
        assert find_referrers(old, (tmp_path,)) == [unlisted]


class TestReferrerRoots:
    def test_a_data_tree_gives_its_four_folders(self, tmp_path):
        assert referrer_roots(tmp_path) == tuple(
            tmp_path / name for name in ("specimens", "calibration", "batches", "individuals")
        )

    def test_the_configured_roots_include_the_catalog(self, tmp_path, monkeypatch):
        from dynamat.config import config

        for attr in ("SPECIMENS_DIR", "CALIBRATION_DIR", "BATCHES_DIR", "USER_INDIVIDUALS_DIR",
                     "RESTRICTED_SPECIMENS_DIR", "RESTRICTED_CALIBRATION_DIR",
                     "RESTRICTED_BATCHES_DIR", "RESTRICTED_INDIVIDUALS_DIR"):
            monkeypatch.setattr(config, attr, tmp_path / attr.lower())
        roots = referrer_roots()
        assert tmp_path / "user_individuals_dir" in roots
        assert tmp_path / "restricted_individuals_dir" in roots
        assert len(roots) == 8 == len(set(roots))
