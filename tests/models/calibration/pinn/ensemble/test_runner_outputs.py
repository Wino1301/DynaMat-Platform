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
"""

from __future__ import annotations

from types import SimpleNamespace

from dynamat.models.calibration.pinn.ensemble.runner import EnsembleRunner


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
