"""
Tests for :mod:`dynamat.sync.specimen_ids` -- the specimen-ID allocator.

Pins the one next-ID rule the form's generated ID, the form's
contested-ID renumber and the headless save service share: ``max(N) + 1``
over the ``DYNML-{code}-{N}`` folders of both specimen roots, start
anchored and case-insensitive, with a missing root counting as empty and
any other listing error propagating.  Every test uses temporary roots;
none reads the configured data tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.config import config
from dynamat.ontology.rules.generation_engine import GenerationEngine
from dynamat.sync.specimen_ids import (
    format_specimen_id,
    next_free_specimen_id,
    next_specimen_sequence,
)


def _folders(root: Path, *names: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        (root / name).mkdir()
    return root


class TestNextSpecimenSequence:
    def test_first_when_no_root_exists(self, tmp_path):
        assert next_specimen_sequence("A356", [tmp_path / "missing"]) == 1

    def test_max_plus_one_over_both_roots(self, tmp_path):
        open_root = _folders(tmp_path / "open", "DYNML-A356-0001", "DYNML-A356-0002")
        restricted = _folders(tmp_path / "restricted", "DYNML-A356-0007")
        assert next_specimen_sequence("A356", [open_root, restricted]) == 8

    def test_other_codes_and_files_do_not_count(self, tmp_path):
        root = _folders(tmp_path / "s", "DYNML-SS316-0040", "DYNML-A356-0003")
        (root / "DYNML-A356-0099").write_text("not a folder", encoding="utf-8")
        assert next_specimen_sequence("A356", [root]) == 4

    def test_case_insensitive(self, tmp_path):
        root = _folders(tmp_path / "s", "dynml-a356-0005")
        assert next_specimen_sequence("A356", [root]) == 6

    def test_suffixed_folder_counts(self, tmp_path):
        """A renamed-aside copy keeps its number from being handed out again."""
        root = _folders(tmp_path / "s", "DYNML-A356-0002", "DYNML-A356-0009-old")
        assert next_specimen_sequence("A356", [root]) == 10

    def test_listing_error_propagates(self, tmp_path, monkeypatch):
        root = _folders(tmp_path / "s", "DYNML-A356-0001")

        def _denied(self):
            raise PermissionError("denied")

        monkeypatch.setattr(Path, "iterdir", _denied)
        with pytest.raises(PermissionError):
            next_specimen_sequence("A356", [root])

    def test_default_roots_follow_config(self, tmp_path, monkeypatch):
        open_root = _folders(tmp_path / "open", "DYNML-ZZQ-0004")
        monkeypatch.setattr(config, "SPECIMENS_DIR", open_root)
        monkeypatch.setattr(config, "RESTRICTED_SPECIMENS_DIR", tmp_path / "none")
        assert next_specimen_sequence("ZZQ") == 5


class TestFormatting:
    def test_zero_padded_to_four(self):
        assert format_specimen_id("A356", 7) == "DYNML-A356-0007"

    def test_wider_past_9999(self):
        assert format_specimen_id("A356", 12345) == "DYNML-A356-12345"

    def test_next_free_id(self, tmp_path):
        root = _folders(tmp_path / "s", "DYNML-ZZUNIQUE-0001", "DYNML-ZZUNIQUE-0007")
        assert next_free_specimen_id("ZZUNIQUE", [root]) == "DYNML-ZZUNIQUE-0008"


class TestSharedByGenerationEngine:
    def test_generation_engine_delegates(self, monkeypatch):
        """The form's generated ID uses this allocator (one next-ID rule)."""
        calls: list[str] = []

        def _fake(code, roots=None):
            calls.append(code)
            return 42

        monkeypatch.setattr(
            "dynamat.ontology.rules.generation_engine.next_specimen_sequence", _fake,
        )
        engine = GenerationEngine(ontology_manager=None)
        assert engine._get_next_specimen_sequence("A356") == 42
        assert calls == ["A356"]


class TestClaimHelpers:
    """The claim mapping and renumber path the form and the service share."""

    @staticmethod
    def _report(**kw):
        from dynamat.sync.manager import SyncReport

        return SyncReport(action="sync_out", ok=kw.pop("ok", True), message="", **kw)

    def test_claim_status_mapping(self):
        from dynamat.sync.specimen_ids import claim_status

        assert claim_status(self._report(pushed=True)) == "confirmed"
        assert claim_status(self._report(ok=False, conflict=True)) == "contested"
        assert claim_status(self._report(ok=False)) == "provisional"
        assert claim_status(self._report(ok=True, pushed=False)) == "provisional"
        assert claim_status(None) == "provisional"

    def test_material_code_of(self):
        from dynamat.sync.specimen_ids import material_code_of

        assert material_code_of("DYNML-SS316A356-0012") == "SS316A356"
        assert material_code_of("not-an-id") is None

    def test_claim_outside_synced_tree_is_local(self, tmp_path):
        from types import SimpleNamespace

        from dynamat.sync.specimen_ids import claim_specimen_id

        hub = SimpleNamespace(repo_dir=tmp_path / "repo", sync_out=pytest.fail)
        (tmp_path / "repo").mkdir()
        assert claim_specimen_id(hub, "DYNML-X-0001", tmp_path / "restricted" / "x") == ("local", None)
        assert claim_specimen_id(None, "DYNML-X-0001", tmp_path / "repo" / "x") == ("local", None)

    def test_claim_pushes_the_bundle(self, tmp_path):
        from types import SimpleNamespace

        from dynamat.sync.specimen_ids import claim_specimen_id

        calls = []
        report = self._report(pushed=True)
        hub = SimpleNamespace(repo_dir=tmp_path,
                              sync_out=lambda msg, paths=None: calls.append((msg, paths)) or report)
        folder = tmp_path / "specimens" / "DYNML-X-0001"
        assert claim_specimen_id(hub, "DYNML-X-0001", folder) == ("confirmed", report)
        assert calls == [("Add specimen DYNML-X-0001", [folder])]

    def test_renumber_uses_the_reconcile_engine(self, tmp_path, monkeypatch):
        import dynamat.sync.reconcile as reconcile
        from dynamat.sync.specimen_ids import renumber_specimen

        calls = {}
        monkeypatch.setattr(reconcile, "referrer_roots", lambda: (tmp_path / "roots",))
        monkeypatch.setattr(reconcile, "rename_specimen",
                            lambda folder, old, new: calls.setdefault("rename", (folder, old, new))
                            and tmp_path / new)
        monkeypatch.setattr(reconcile, "rewrite_referrers",
                            lambda old, new, roots, *, skip_dir=None:
                            calls.setdefault("rewrite", (old, new, skip_dir)) and [])
        new_folder = renumber_specimen(tmp_path / "DYNML-X-0001", "DYNML-X-0001", "DYNML-X-0002")
        assert new_folder == tmp_path / "DYNML-X-0002"
        assert calls["rename"] == (tmp_path / "DYNML-X-0001", "DYNML-X-0001", "DYNML-X-0002")
        assert calls["rewrite"] == ("DYNML-X-0001", "DYNML-X-0002", tmp_path / "DYNML-X-0002")

    def _configured_tree(self, tmp_path, monkeypatch):
        from dynamat.config import config

        for attr, name in (("SPECIMENS_DIR", "specimens"), ("CALIBRATION_DIR", "calibration"),
                           ("BATCHES_DIR", "batches"), ("USER_INDIVIDUALS_DIR", "individuals")):
            monkeypatch.setattr(config, attr, tmp_path / name)
            monkeypatch.setattr(config, f"RESTRICTED_{attr.replace('USER_', '')}", tmp_path / f"restricted_{name}")
        bundle = tmp_path / "specimens" / "DYNML-X-0001"
        bundle.mkdir(parents=True)
        (bundle / "DYNML_X_0001_SHPBTest.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:DYNML_X_0001_SHPBTest a dyn:SHPBCompressionTest .\n", encoding="utf-8")
        catalog = tmp_path / "individuals" / "bar_individuals.ttl"
        catalog.parent.mkdir()
        catalog.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "dyn:C350_WaveSpeed_Consensus prov:used dyn:DYNML_X_0001_SHPBTest .\n", encoding="utf-8")
        return bundle, catalog

    def test_renumber_retargets_a_catalog_consensus_value(self, tmp_path, monkeypatch):
        from dynamat.sync.specimen_ids import renumber_specimen

        bundle, catalog = self._configured_tree(tmp_path, monkeypatch)
        renumber_specimen(bundle, "DYNML-X-0001", "DYNML-X-0002")
        text = catalog.read_text(encoding="utf-8")
        assert "dyn:DYNML_X_0002_SHPBTest" in text and "0001" not in text

    def test_renumber_logs_a_record_still_naming_the_old_id(self, tmp_path, monkeypatch, caplog):
        import dynamat.sync.reconcile as reconcile
        from dynamat.sync.specimen_ids import renumber_specimen

        bundle, catalog = self._configured_tree(tmp_path, monkeypatch)
        # A rewrite that reports the catalog record but leaves it naming
        # the old ID: the check afterwards reads it again and logs it.
        monkeypatch.setattr(reconcile, "rewrite_referrers", lambda *a, **k: [catalog])
        with caplog.at_level("ERROR", logger="dynamat.sync.specimen_ids"):
            renumber_specimen(bundle, "DYNML-X-0001", "DYNML-X-0002")
        assert "still name DYNML-X-0001" in caplog.text and str(catalog) in caplog.text
