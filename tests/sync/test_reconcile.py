"""
Tests for :mod:`dynamat.sync.reconcile` — specimen-bundle reconciliation.

Builds synthetic specimen bundles (specimen TTL + test TTL + nested FEA
model folder, with the identity token embedded in URIs, the
``hasSpecimenID`` literal, and filenames) and exercises:

- ``classify`` → DEDUPE / UNION / CONFLICT (file-centric, BNode-safe)
- ``union_into`` copies only the complementary files
- ``rename_specimen`` rewrites the identity token everywhere — graph
  URIs, literals, filenames, nested folders, and the bundle folder
"""

from __future__ import annotations

from pathlib import Path

from rdflib import Graph

from dynamat.sync import classify, rename_specimen, union_into, Verdict

_DYN = "https://dynamat.utep.edu/ontology#"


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
