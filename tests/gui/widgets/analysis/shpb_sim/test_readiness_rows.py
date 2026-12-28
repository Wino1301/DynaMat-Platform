"""Tests for the FEA Batch Runner's Qt-free data layer.

``list_specimen_ids`` (disk scan + batch query) and ``build_readiness_rows``
(resolver -> flat row) are exercised hermetically: the specimen dir and
material-card resolution are monkeypatched at a tmp tree, mirroring
``test_resolver``'s approach, so no real solver / calibration disk is used.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from dynamat.gui.widgets.analysis.shpb_sim import readiness_rows as RR
from dynamat.mechanical.shpb.sim import resolver as resolver_mod
from dynamat.mechanical.shpb.sim.material_cards import MaterialCardSpec


_DUMMY_SPEC = MaterialCardSpec(
    mid=1, name="dummy", density_kg_m3=2700.0, youngs_modulus_mpa=68900.0,
    poisson_ratio=0.3, params={"A": 250.0, "B": 380.0, "n": 0.15, "C": 0.02},
)


_DYN = "https://dynamat.utep.edu/ontology#"


class _FakeNS:
    @staticmethod
    def resolve_prefixed_uri(uri):
        # dyn:Foo -> full; full passes through.
        if uri.startswith("dyn:"):
            return _DYN + uri.split(":", 1)[1]
        return uri


class _FakeOM:
    namespace_manager = _FakeNS()


def _write_specimen(root, sid, *, batch_local=None):
    d = root / sid
    d.mkdir(parents=True)
    body = (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        f"dyn:{sid.replace('-', '_')} dyn:hasMaterial dyn:A356"
    )
    if batch_local:
        body += f" ;\n    dyn:hasSpecimenBatchID dyn:{batch_local}"
    body += " .\n"
    (d / f"{sid}_specimen.ttl").write_text(body, encoding="utf-8")
    return d


# ----------------------------------------------------------------------
# list_specimen_ids
# ----------------------------------------------------------------------

class TestListSpecimenIds:

    def test_all_scope_scans_disk(self, monkeypatch, tmp_path):
        from dynamat import config as config_mod
        root = tmp_path / "specimens"
        root.mkdir()
        (root / "DYNML-A356-0001").mkdir()
        (root / "DYNML-SS316-0001").mkdir()
        (root / "not-a-specimen").mkdir()
        monkeypatch.setattr(config_mod.config, "specimen_roots", lambda: (root,))

        ids = RR.list_specimen_ids(_FakeOM(), None)
        assert ids == ["DYNML-A356-0001", "DYNML-SS316-0001"]

    def test_batch_scope_filters_by_specimen_ttl(self, monkeypatch, tmp_path):
        from dynamat import config as config_mod
        root = tmp_path / "specimens"
        root.mkdir()
        _write_specimen(root, "DYNML-A356-0001", batch_local="BATCH_A")
        _write_specimen(root, "DYNML-A356-0002", batch_local="BATCH_A")
        _write_specimen(root, "DYNML-SS316-0001", batch_local="BATCH_B")
        monkeypatch.setattr(config_mod.config, "specimen_roots", lambda: (root,))

        ids = RR.list_specimen_ids(_FakeOM(), "dyn:BATCH_A")
        assert ids == ["DYNML-A356-0001", "DYNML-A356-0002"]

    def test_batch_scope_excludes_unlabeled(self, monkeypatch, tmp_path):
        from dynamat import config as config_mod
        root = tmp_path / "specimens"
        root.mkdir()
        _write_specimen(root, "DYNML-A356-0001", batch_local="BATCH_A")
        _write_specimen(root, "DYNML-A356-0009", batch_local=None)  # no batch
        monkeypatch.setattr(config_mod.config, "specimen_roots", lambda: (root,))

        ids = RR.list_specimen_ids(_FakeOM(), "dyn:BATCH_A")
        assert ids == ["DYNML-A356-0001"]


# ----------------------------------------------------------------------
# build_readiness_rows
# ----------------------------------------------------------------------

def _specimen_tree(root: Path, sid: str, *, ready=True):
    sdir = root / sid
    sdir.mkdir(parents=True)
    (sdir / f"{sid}_specimen.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        f"dyn:{sid.replace('-', '_')} dyn:hasMaterial dyn:A356 .\n",
        encoding="utf-8",
    )
    if ready:
        bundle = sdir / f"{sid}_ModelGen_001"
        bundle.mkdir()
        (bundle / f"{sid}_Model_001.k").write_text(
            "*KEYWORD\n*SET_SEGMENT\n*END\n", encoding="utf-8",
        )
        import pandas as pd
        proc = sdir / "processed"
        proc.mkdir()
        pd.DataFrame(
            {"time_windowed": [0.0, 1.0], "deformation_velocity": [0.0, 10.0]}
        ).to_csv(proc / f"{sid}_SHPBTest_processed.csv", index=False)
    return sdir


@pytest.fixture
def patched(monkeypatch, tmp_path):
    from dynamat import config as config_mod
    root = tmp_path / "specimens"
    root.mkdir()
    monkeypatch.setattr(
        config_mod.config, "resolve_specimen_dir", lambda sid: root / sid,
    )
    monkeypatch.setattr(
        resolver_mod, "resolve_material_card_spec",
        lambda om, uri, **kw: _DUMMY_SPEC,
    )
    return root


class TestBuildReadinessRows:

    def test_ready_specimen(self, patched, ontology_manager):
        _specimen_tree(patched, "DYNML-A356-0001", ready=True)
        rows = RR.build_readiness_rows(ontology_manager, ["DYNML-A356-0001"])
        assert len(rows) == 1
        r = rows[0]
        assert r.is_ready
        assert r.verdict == "Ready"
        assert r.has_mesh_sets and r.has_card and r.has_processed
        assert r.mesh_source == "specimen"
        assert r.material == "A356"

    def test_outside_the_card_is_ready_and_says_so(
        self, patched, ontology_manager, monkeypatch,
    ):
        """A deck past its card's ranges still runs; its verdict says why to look (2026-12-27)."""
        from dataclasses import replace

        real = RR.resolve_specimen_sim_inputs
        warning = "The strain rate reaches 9800 /s on 85% of the loading window, ..."
        monkeypatch.setattr(RR, "resolve_specimen_sim_inputs", lambda om, sid: replace(
            real(om, sid), range_warnings=(warning,), warnings=[warning]))
        _specimen_tree(patched, "DYNML-A356-0001", ready=True)
        r = RR.build_readiness_rows(ontology_manager, ["DYNML-A356-0001"])[0]
        assert r.is_ready
        assert r.verdict == "Ready, outside the card's ranges"
        assert r.range_warnings == [warning] and r.warnings == [warning]

    def test_not_ready_specimen_summarizes_issue(self, patched, ontology_manager):
        # No mesh bundle, no processed CSV -> not ready, verdict names the gap.
        _specimen_tree(patched, "DYNML-A356-0002", ready=False)
        rows = RR.build_readiness_rows(ontology_manager, ["DYNML-A356-0002"])
        r = rows[0]
        assert not r.is_ready
        assert not r.has_mesh_sets
        assert r.verdict != "Ready"
        assert r.issues

    def test_missing_specimen_is_non_ready_row(self, patched, ontology_manager):
        rows = RR.build_readiness_rows(ontology_manager, ["DYNML-NOPE-9999"])
        assert len(rows) == 1
        assert not rows[0].is_ready

    def test_card_run_name_reaches_the_row(
        self, patched, monkeypatch, ontology_manager,
    ):
        """The runner table names the calibration, not just its presence.

        The resolver hands the active card's run name back through the
        ``provenance`` out-param; the row must carry it through so a
        user can see *which* card their deck will be built from.
        """
        def _spec(om, uri, **kw):
            prov = kw.get("provenance")
            if prov is not None:
                prov["run_name"] = "PINN_A356_003"
            return _DUMMY_SPEC

        monkeypatch.setattr(resolver_mod, "resolve_material_card_spec", _spec)
        _specimen_tree(patched, "DYNML-A356-0003", ready=True)
        rows = RR.build_readiness_rows(ontology_manager, ["DYNML-A356-0003"])
        assert rows[0].card_run_name == "PINN_A356_003"

    def test_card_run_name_none_without_a_card(self, patched, monkeypatch,
                                               ontology_manager):
        monkeypatch.setattr(
            resolver_mod, "resolve_material_card_spec",
            lambda om, uri, **kw: None,
        )
        _specimen_tree(patched, "DYNML-A356-0004", ready=True)
        rows = RR.build_readiness_rows(ontology_manager, ["DYNML-A356-0004"])
        assert rows[0].has_card is False
        assert rows[0].card_run_name is None
