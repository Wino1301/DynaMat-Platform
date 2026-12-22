"""Tests for the experiment-vs-simulation curve loader (Qt-free)."""
from __future__ import annotations

import numpy as np
import pytest

from dynamat.gui.widgets.analysis.shpb_sim import comparison_curves as CC


def _write_exp(specimen_dir, *, strain, stress):
    import pandas as pd
    proc = specimen_dir / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "true_strain_3w": strain,
        "true_stress_1w": stress,
        "other": [0.0] * len(strain),
    }).to_csv(proc / "DYNML-SS316-0001_SHPBTest_processed.csv", index=False)


def _write_sim(specimen_dir, n, *, strain, stress, model_uri=None, card_uri=None):
    import pandas as pd
    run_dir = specimen_dir / f"DYNML-SS316-0001_SimRun_{n:03d}"
    proc = run_dir / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"true_strain": strain, "true_stress": stress}).to_csv(
        proc / f"DYNML-SS316-0001_Sim_{n:03d}_stress_strain.csv", index=False,
    )
    if model_uri is not None or card_uri is not None:
        # Minimal SimRun bundle so _sim_identities can resolve the mesh
        # model and/or the calibration card, as the real writer records
        # both under prov:used.
        # The writer records the mesh's k-file beside the model (2026-12-22).
        kfile = f"{model_uri}_KFile" if model_uri else None
        used = ", ".join(u for u in (kfile, model_uri, card_uri) if u)
        (run_dir / f"DYNML-SS316-0001_SimRun_{n:03d}.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            f"dyn:DYNML_SS316_0001_SimRun_{n:03d} prov:used {used} .\n",
            encoding="utf-8",
        )


def _write_modelgen(specimen_dir, n, *, model_uri, label=None):
    """Write a minimal ModelGen bundle so _sim_model_label can live-look-up
    the model's rdfs:label.  *model_uri* is a prefixed ``dyn:`` form matching
    the SimRun's prov:used object."""
    folder = specimen_dir / f"DYNML-SS316-0001_ModelGen_{n:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    lbl = f'    rdfs:label "{label}" ;\n' if label else ""
    (folder / f"DYNML-SS316-0001_ModelGen_{n:03d}.ttl").write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        f"{model_uri} a dyn:ModelInstance ;\n"
        f"{lbl}"
        "    dyn:usedDesign dyn:SomeDesign .\n",
        encoding="utf-8",
    )


@pytest.fixture
def patched_dir(monkeypatch, tmp_path):
    from dynamat import config as config_mod
    root = tmp_path / "specimens"
    root.mkdir()
    monkeypatch.setattr(
        config_mod.config, "resolve_specimen_dir", lambda sid: root / sid,
    )
    return root


class TestLoadComparisonCurves:

    def test_exp_and_sim(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        _write_sim(sdir, 1, strain=[0.0, 0.05], stress=[0.0, 840.0])
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c is not None
        assert c.has_sim
        assert np.allclose(c.exp_stress, [0.0, 900.0])
        assert len(c.sims) == 1
        assert np.allclose(c.sims[0].stress, [0.0, 840.0])
        assert c.sims[0].run_name == "DYNML-SS316-0001_SimRun_001"
        # No bundle TTL -> label falls back to the run folder name.
        assert c.sims[0].label == "DYNML-SS316-0001_SimRun_001"

    def test_all_sims_overlaid_sorted(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        _write_sim(sdir, 1, strain=[0.0, 0.05], stress=[0.0, 800.0])
        _write_sim(sdir, 2, strain=[0.0, 0.05], stress=[0.0, 850.0])
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert [s.run_name for s in c.sims] == [
            "DYNML-SS316-0001_SimRun_001", "DYNML-SS316-0001_SimRun_002",
        ]
        assert np.allclose(c.sims[1].stress, [0.0, 850.0])

    def test_sim_label_resolved_from_bundle_model(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        _write_sim(
            sdir, 1, strain=[0.0, 0.05], stress=[0.0, 840.0],
            model_uri="dyn:BATCH_SS316_2025_02_Model_002",
        )
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c.sims[0].label == "BATCH_SS316_2025_02_Model_002"

    def test_sim_label_uses_model_rdfs_label(self, patched_dir):
        """User-set rdfs:label on the model wins over the URI local-name."""
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        _write_sim(
            sdir, 1, strain=[0.0, 0.05], stress=[0.0, 840.0],
            model_uri="dyn:DYNML_SS316_0001_Model_001",
        )
        _write_modelgen(
            sdir, 1, model_uri="dyn:DYNML_SS316_0001_Model_001",
            label="Coarse mesh, 0.3 porosity",
        )
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c.sims[0].label == "Coarse mesh, 0.3 porosity"

    def test_sim_label_falls_back_when_model_unlabelled(self, patched_dir):
        """A ModelGen bundle with no rdfs:label falls back to the local-name."""
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        _write_sim(
            sdir, 1, strain=[0.0, 0.05], stress=[0.0, 840.0],
            model_uri="dyn:DYNML_SS316_0001_Model_001",
        )
        _write_modelgen(sdir, 1, model_uri="dyn:DYNML_SS316_0001_Model_001")
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c.sims[0].label == "DYNML_SS316_0001_Model_001"

    def test_exp_only_when_no_sim(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c is not None
        assert not c.has_sim
        assert c.sims == []

    def test_drops_nan_rows(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, np.nan, 0.05], stress=[0.0, 5.0, 900.0])
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert len(c.exp_strain) == 2

    def test_missing_specimen_returns_none(self, patched_dir):
        assert CC.load_comparison_curves("DYNML-NOPE-9999") is None


class TestAdaptiveLabels:
    """A curve is named by whichever identity varies across the overlay.

    Two methods (PINN, Fit) x two constitutive models (JC, ZA) put four
    physically distinct curves under one mesh, so a mesh-only label
    collapses them into four identical legend entries.  Printing both
    parts unconditionally would instead spend legend width on a
    component that is constant in the plot.
    """

    MESH_A = "dyn:BATCH_SS316_Model_001"
    MESH_B = "dyn:BATCH_SS316_Model_002"
    JC_PINN = "dyn:JCPINN_SS316_003_CalibCard"
    ZA_PINN = "dyn:ZAPINN_SS316_001_CalibCard"
    ZA_FIT = "dyn:ZAFIT_SS316_002_CalibCard"

    def _specimen(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        return sdir

    def _curve(self, sdir, n, **kw):
        _write_sim(sdir, n, strain=[0.0, 0.05], stress=[0.0, 840.0], **kw)

    def test_mesh_sweep_on_one_card_labels_by_mesh_only(self, patched_dir):
        """The pre-existing use case: constant card drops out."""
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        self._curve(sdir, 2, model_uri=self.MESH_B, card_uri=self.JC_PINN)
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert [s.label for s in c.sims] == [
            "BATCH_SS316_Model_001", "BATCH_SS316_Model_002",
        ]

    def test_card_comparison_on_one_mesh_labels_by_card_only(self, patched_dir):
        """The case that motivated this: 4 cards, 1 mesh."""
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        self._curve(sdir, 2, model_uri=self.MESH_A, card_uri=self.ZA_PINN)
        self._curve(sdir, 3, model_uri=self.MESH_A, card_uri=self.ZA_FIT)
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert [s.label for s in c.sims] == [
            "JC-PINN 003", "ZA-PINN 001", "ZA-Fit 002",
        ]

    def test_both_varying_carries_both_parts(self, patched_dir):
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        self._curve(sdir, 2, model_uri=self.MESH_B, card_uri=self.ZA_PINN)
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c.sims[0].label == "JC-PINN 003 · BATCH_SS316_Model_001"
        assert c.sims[1].label == "ZA-PINN 001 · BATCH_SS316_Model_002"

    def test_single_curve_is_named_by_its_card(self, patched_dir):
        """Nothing varies, so the label says what physics was solved."""
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c.sims[0].label == "JC-PINN 003"

    def test_resolves_the_same_pair_with_the_simrun_sequence(self, patched_dir):
        """Two re-solves of one (card, mesh) pair must not read alike."""
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        self._curve(sdir, 2, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert [s.label for s in c.sims] == [
            "JC-PINN 003 #001", "JC-PINN 003 #002",
        ]

    def test_full_identity_survives_an_abridged_label(self, patched_dir):
        """The label omits the constant part; the fields still carry it."""
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        self._curve(sdir, 2, model_uri=self.MESH_A, card_uri=self.ZA_PINN)
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c.sims[0].label == "JC-PINN 003"          # mesh dropped
        assert c.sims[0].mesh_label == "BATCH_SS316_Model_001"   # but known
        assert c.sims[0].card_label == "JC-PINN 003"

    def test_ensemble_card_is_distinguishable_from_a_seed(self, patched_dir):
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A, card_uri=self.JC_PINN)
        self._curve(
            sdir, 2, model_uri=self.MESH_A,
            card_uri="dyn:JCPINN_SS316_Ensemble_003_CalibCard",
        )
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert [s.label for s in c.sims] == ["JC-PINN 003", "JC-PINN E003"]

    def test_bundle_without_a_card_still_labels_by_mesh(self, patched_dir):
        """Pre-card bundles keep working — card parts are simply absent."""
        sdir = self._specimen(patched_dir)
        self._curve(sdir, 1, model_uri=self.MESH_A)
        self._curve(sdir, 2, model_uri=self.MESH_B)
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert [s.label for s in c.sims] == [
            "BATCH_SS316_Model_001", "BATCH_SS316_Model_002",
        ]
        assert c.sims[0].card_label is None

    def test_no_experiment_returns_none(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_sim(sdir, 1, strain=[0.0, 0.05], stress=[0.0, 840.0])
        # no processed CSV -> nothing to compare against
        assert CC.load_comparison_curves("DYNML-SS316-0001") is None


class TestExperimentResponseEnd:
    """The experiment curve stops at the test's response end, as the sim's boundary curve does (2026-12-10)."""

    def test_cut_at_the_end(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.02, 0.04, 0.06], stress=[0.0, 500.0, 900.0, 100.0])
        (sdir / "DYNML-SS316-0001_SHPBTest.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:DYNML_SS316_0001_SHPBTest dyn:hasAlignmentParams [ dyn:hasResponseEndIndex 3 ] .\n",
            encoding="utf-8")
        strain, stress = CC._load_experiment(sdir)
        assert np.allclose(stress, [0.0, 500.0, 900.0]) and len(strain) == 3

    def test_no_record_keeps_the_whole_curve(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.02, 0.04, 0.06], stress=[0.0, 500.0, 900.0, 100.0])
        assert len(CC._load_experiment(sdir)[1]) == 4
