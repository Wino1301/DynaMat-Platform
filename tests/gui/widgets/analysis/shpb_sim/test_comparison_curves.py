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
    }).to_parquet(proc / "DYNML-SS316-0001_SHPBTest_processed.parquet")


def _write_sim(specimen_dir, n, *, strain, stress, model_uri=None):
    import pandas as pd
    run_dir = specimen_dir / f"DYNML-SS316-0001_SimRun_{n:03d}"
    proc = run_dir / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"true_strain": strain, "true_stress": stress}).to_csv(
        proc / f"DYNML-SS316-0001_Sim_{n:03d}_stress_strain.csv", index=False,
    )
    if model_uri is not None:
        # Minimal SimRun bundle so _sim_model_label can resolve the model.
        (run_dir / f"DYNML-SS316-0001_SimRun_{n:03d}.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            f"dyn:DYNML_SS316_0001_SimRun_{n:03d} prov:used {model_uri} .\n",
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

    def test_no_experiment_returns_none(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_sim(sdir, 1, strain=[0.0, 0.05], stress=[0.0, 840.0])
        # no parquet -> nothing to compare against
        assert CC.load_comparison_curves("DYNML-SS316-0001") is None
