"""Tests for ``EnsembleRunner``'s output-listing helpers.

``_ensemble_surface_files`` feeds the ensemble activity TTL's
``analysis_files`` payload.  The inline training path never writes
ensemble-level surfaces, so the folder is normally absent and the
listing empty; the ensemble *merge* generates ``surfaces/`` into the
destination before driving the writers, and the activity TTL must list
what the folder actually ships — a file the TTL doesn't name is
invisible to provenance tooling.

Validates that:
- No ``surfaces/`` folder → empty list (the inline path's shape).
- Files are listed with ``surfaces/``-relative paths and activity-
  scoped URIs, in sorted order; sub-directories are skipped.
- A seed trained inside the ensemble names the dataset's bounds card and
  its ranges, as a single-seed run does.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamat.models.calibration.pinn.core.config import TrainingConfig
from dynamat.models.calibration.pinn.ensemble import runner as R
from dynamat.models.calibration.pinn.ensemble.runner import EnsembleConfig, EnsembleRunner


class TestEnsembleSurfaceFiles:

    def _call(self, tmp_path):
        stub = SimpleNamespace(output_dir=tmp_path)
        return EnsembleRunner._ensemble_surface_files(stub, "RUN_CalibActivity")

    def test_no_folder_is_empty(self, tmp_path):
        assert self._call(tmp_path) == []

    def test_lists_files_sorted_with_scoped_uris(self, tmp_path):
        surf = tmp_path / "surfaces"
        surf.mkdir()
        (surf / "sigma_vs_eps.csv").write_text("strain\n", encoding="utf-8")
        (surf / "surface_domain.json").write_text("{}", encoding="utf-8")
        (surf / "residual_surface.csv").write_text("strain\n", encoding="utf-8")
        (surf / "nested").mkdir()  # never produced; must be skipped if present

        entries = self._call(tmp_path)
        assert [e["path"] for e in entries] == [
            "surfaces/residual_surface.csv",
            "surfaces/sigma_vs_eps.csv",
            "surfaces/surface_domain.json",
        ]
        assert entries[0]["uri"] == (
            "RUN_CalibActivity_surface_residual_surface"
        )
        assert all(e["label"].startswith("Ensemble surface ") for e in entries)


class TestSeedPayloads:

    @pytest.mark.parametrize("source_uri", ["dyn:SS316_JCBounds_001", ""])
    def test_a_seed_names_its_bounds_card_and_ranges(self, monkeypatch, tmp_path, source_uri):
        from dynamat.models.calibration.io import ttl_writer
        from dynamat.models.calibration.pinn.core import training

        seen = {}

        class Stop(Exception):
            pass

        class Writer:
            def __init__(self, _om):
                pass

            def write_activity(self, payload, _path):
                seen["activity"] = payload

            def write_parameter_card(self, payload, _path):
                seen["card"] = payload
                raise Stop

        params = {"A": 280.0, "B": 900.0, "n": 0.6, "C": 0.02, "m": 1.0}
        trained = SimpleNamespace(jc_params=params, converged=True, convergence_epoch=10)
        monkeypatch.setattr(training, "PINNTrainer",
                            lambda *_a, **_k: SimpleNamespace(train=lambda: trained))
        monkeypatch.setattr(R, "rederive_seed_snapshot", lambda *_a, **_k: SimpleNamespace(
            jc_params=params, stage="final", fell_back=False,
            bundle=SimpleNamespace(
                network=None, parameter_layer=None, sigmoid_values={}, assessment={},
                uncertainty={"standard_errors": {}}, epoch=10)))
        monkeypatch.setattr(ttl_writer, "CalibrationTTLWriter", Writer)
        dataset = SimpleNamespace(
            material_name="SS316", material_uri="dyn:SS316", model=None, edot_ref=1.0, tests=[],
            strain_range=(0.0, 0.2), strain_rate_range=(1e3, 4e3), T_star_range=(0.0, 0.1),
            T_melt_K=1700.0, T_room_K=293.0, density=8000.0, specific_heat=500.0,
            taylor_quinney=0.9, elastic_modulus=193e3,
            jc_bounds=SimpleNamespace(source_uri=source_uri))
        runner = EnsembleRunner(
            dataset, EnsembleConfig(n_seeds=3, seeds=[1, 2, 3], training_config=TrainingConfig()),
            tmp_path, created_by="dyn:User_Test")
        with pytest.raises(Stop):
            runner._run_single_seed(1, 1)
        assert seen["activity"]["bounds_uri"] == source_uri
        assert [c["property"] for c in seen["card"]["applicability"]] == [
            "dyn:hasApplicableStrainRange", "dyn:hasApplicableStrainRateRange",
            "dyn:hasApplicableTstarRange"]


class TestConsensusAssessmentCsv:
    """The consensus vector's per-test fit: training tests and validation set apart (H34)."""

    @staticmethod
    def _write(tmp_path, consensus):
        EnsembleRunner._write_consensus_assessment_csv(
            SimpleNamespace(consensus_assessment=consensus), tmp_path,
        )
        return sorted(p.name for p in tmp_path.iterdir())

    def test_both_files(self, tmp_path):
        names = self._write(tmp_path, {
            "per_test": [{"test_id": "T1", "RMSE": 10.0}],
            "validation_per_test": [{"test_id": "V1", "RMSE": 30.0}],
        })
        assert names == [R._CONSENSUS_CSV, R._CONSENSUS_VALIDATION_CSV]
        assert "V1" in (tmp_path / R._CONSENSUS_VALIDATION_CSV).read_text()
        assert "V1" not in (tmp_path / R._CONSENSUS_CSV).read_text()

    def test_no_validation_set_no_file(self, tmp_path):
        assert self._write(tmp_path, {"per_test": [{"test_id": "T1"}]}) == [R._CONSENSUS_CSV]

    def test_no_consensus_no_files(self, tmp_path):
        assert self._write(tmp_path, None) == []
