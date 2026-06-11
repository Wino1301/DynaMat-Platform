"""
Tests for the bundle-merge CLI (``tools/reconcile_user_data.py``).

Exercises the importable core — ``plan_merge`` (classification across two
specimen trees) and ``apply_merge`` (copy-new / union / conflict
handling) — against synthetic trees. The engine itself is covered in
``test_reconcile.py``; these tests verify the tree-walk, verdict routing,
and the non-destructive apply semantics.
"""

from __future__ import annotations

from pathlib import Path

from tools.reconcile_user_data import apply_merge, plan_merge


def _specimen_ttl(sid: str, *, note: str | None = None) -> str:
    u = sid.replace("-", "_")
    extra = f' ;\n    dyn:hasNote "{note}"' if note else ""
    return (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n"
        f"dyn:{u} a dyn:Specimen ;\n"
        f'    dyn:hasSpecimenID "{sid}"^^xsd:string{extra} .\n'
    )


def _bundle(tree: Path, sid: str, *, with_test: bool = False, note: str | None = None) -> Path:
    u = sid.replace("-", "_")
    d = tree / sid
    d.mkdir(parents=True)
    (d / f"{sid}_specimen.ttl").write_text(_specimen_ttl(sid, note=note), encoding="utf-8")
    if with_test:
        (d / f"{u}_SHPBTest.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            f"dyn:{u}_SHPBTest a dyn:SHPBCompressionTest .\n",
            encoding="utf-8",
        )
    return d


def _two_trees(tmp_path: Path):
    base = tmp_path / "base"
    incoming = tmp_path / "incoming"
    # shared identical -> dedupe
    _bundle(base, "DYNML-A356-0001")
    _bundle(incoming, "DYNML-A356-0001")
    # shared, incoming adds a test TTL -> union
    _bundle(base, "DYNML-A356-0002", with_test=False)
    _bundle(incoming, "DYNML-A356-0002", with_test=True)
    # shared, conflicting note -> conflict
    _bundle(base, "DYNML-A356-0003", note="base")
    _bundle(incoming, "DYNML-A356-0003", note="incoming")
    # incoming-only -> new
    _bundle(incoming, "DYNML-A356-0004")
    return base, incoming


class TestPlanMerge:
    def test_routes_each_verdict(self, tmp_path):
        base, incoming = _two_trees(tmp_path)
        plan = plan_merge(base, incoming)
        assert plan.new == ["DYNML-A356-0004"]
        assert [c.specimen_id for c in plan.dedupe] == ["DYNML-A356-0001"]
        assert [c.specimen_id for c in plan.union] == ["DYNML-A356-0002"]
        assert [c.specimen_id for c in plan.conflict] == ["DYNML-A356-0003"]


class TestApplyMerge:
    def test_default_copies_new_unions_skips_conflict(self, tmp_path):
        base, incoming = _two_trees(tmp_path)
        plan = plan_merge(base, incoming)
        counts = apply_merge(plan, base, incoming, rename_conflicts=False)

        assert counts["new"] == 1
        assert counts["union"] == 1
        assert counts["skipped_conflict"] == 1
        # new specimen copied in
        assert (base / "DYNML-A356-0004" / "DYNML-A356-0004_specimen.ttl").exists()
        # union brought the incoming test TTL into the base bundle
        assert (base / "DYNML-A356-0002" / "DYNML_A356_0002_SHPBTest.ttl").exists()
        # conflict left untouched (base note preserved, not overwritten)
        text = (base / "DYNML-A356-0003" / "DYNML-A356-0003_specimen.ttl").read_text()
        assert '"base"' in text

    def test_rename_conflicts_adds_renamed_bundle(self, tmp_path):
        base, incoming = _two_trees(tmp_path)
        plan = plan_merge(base, incoming)
        counts = apply_merge(plan, base, incoming, rename_conflicts=True)

        assert counts["renamed"] == 1
        assert counts["skipped_conflict"] == 0
        # original base 0003 still present and unchanged
        assert '"base"' in (base / "DYNML-A356-0003" / "DYNML-A356-0003_specimen.ttl").read_text()
        # the incoming conflict was renamed to the next free seq (0005) and added
        renamed = base / "DYNML-A356-0005"
        assert renamed.exists()
        text = (renamed / "DYNML-A356-0005_specimen.ttl").read_text()
        assert '"incoming"' in text
        assert "DYNML-A356-0003" not in text  # token fully rewritten
