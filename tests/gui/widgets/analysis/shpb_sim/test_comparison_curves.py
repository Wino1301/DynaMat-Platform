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


def _write_sim(specimen_dir, n, *, strain, stress):
    import pandas as pd
    run = specimen_dir / f"DYNML-SS316-0001_SimRun_{n:03d}" / "processed"
    run.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"true_strain": strain, "true_stress": stress}).to_csv(
        run / f"DYNML-SS316-0001_Sim_{n:03d}_stress_strain.csv", index=False,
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
        assert np.allclose(c.sim_stress, [0.0, 840.0])
        assert c.sim_run_name == "DYNML-SS316-0001_SimRun_001"

    def test_picks_latest_sim_run(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        _write_sim(sdir, 1, strain=[0.0, 0.05], stress=[0.0, 800.0])
        _write_sim(sdir, 2, strain=[0.0, 0.05], stress=[0.0, 850.0])
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c.sim_run_name == "DYNML-SS316-0001_SimRun_002"
        assert np.allclose(c.sim_stress, [0.0, 850.0])

    def test_exp_only_when_no_sim(self, patched_dir):
        sdir = patched_dir / "DYNML-SS316-0001"
        sdir.mkdir()
        _write_exp(sdir, strain=[0.0, 0.05], stress=[0.0, 900.0])
        c = CC.load_comparison_curves("DYNML-SS316-0001")
        assert c is not None
        assert not c.has_sim
        assert c.sim_strain is None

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
