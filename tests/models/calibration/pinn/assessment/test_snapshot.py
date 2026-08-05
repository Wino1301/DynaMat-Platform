"""Tests for models.calibration.pinn.assessment.snapshot.

Snapshot re-derivation: rebuilding the head + uncertainty +
assessment + surface artefacts from an arbitrary stage checkpoint
instead of the final-epoch in-memory network.  This is the engine
behind the Export page's snapshot selector and the retrofit path for
runs (058/059) that shipped a ``best_clean`` tabulated surrogate
beside final-epoch cards.

The re-derivation tests run a real miniature :class:`PINNTrainer`
(40 epochs, (4, 4) branches, 2 synthetic tests) so the checkpoints
under test carry the production payload schema, then re-derive from
them with the same dataset.

Validates that:
- ``SNAPSHOT_STAGES`` mirrors the SHACL ``sh:in`` list of
  ``dyn:hasExportSnapshot`` and the battery's stage table — the three
  registries must move together.
- ``available_snapshot_stages`` resolves both bare and run-prefixed
  checkpoint names, in ``SNAPSHOT_STAGES`` order.
- ``rederive_snapshot`` returns the checkpoint's own head values,
  epoch, a dict-shaped assessment with a summary, an uncertainty dict
  with standard errors, and writes the ``assessment/`` CSVs in place.
- ``write_surfaces`` gates the surface CSVs.
- Unknown stages and missing checkpoints fail loudly
  (``ValueError`` / ``FileNotFoundError``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.assessment.run_battery import (  # noqa: E402
    CHECKPOINT_FILENAMES,
)
from dynamat.models.calibration.pinn.assessment.snapshot import (  # noqa: E402
    SNAPSHOT_STAGES,
    available_snapshot_stages,
    rederive_snapshot,
)
from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)

_SHAPES_TTL = (
    Path(__file__).resolve().parents[5]
    / "src" / "dynamat" / "ontology" / "shapes" / "jc_calibration_shapes.ttl"
)


# ----------------------------------------------------------------------
# Fixtures (mirrors core/test_best_clean.py's miniature run)
# ----------------------------------------------------------------------

def _make_test(rate: float, seed: int) -> CalibTestData:
    rng = np.random.default_rng(seed)
    n = 60
    time = np.linspace(0.0, 1e-4, n)
    strain = np.linspace(0.0, 0.3, n)
    stress = 300.0 + 400.0 * strain ** 0.3 + rng.normal(0.0, 1.0, n)
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}", specimen_id=f"S{seed}",
        time=time, stress=stress, strain=strain,
        strain_rate=np.full(n, rate),
        T_star=0.25 * strain,
        w_point=np.ones(n),
        loading_start=0, loading_end=n - 1,
        assessment_start=0, assessment_end=n - 1,
        w_test=1.0, W_spec=1.0, E_bal=1.0, specimen_volume_m3=1e-7,
    )


def _make_dataset() -> CalibrationDataset:
    bounds = ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    })
    return CalibrationDataset(
        material_uri="dyn:TestMaterial", material_name="TestMaterial",
        tests=[_make_test(500.0, 0), _make_test(3000.0, 1)],
        manifest=[],
        density=2700.0, specific_heat=896.0,
        melting_point=933.0, T_room=293.0,
        jc_bounds=bounds, edot_ref=2000.0,
        # Explicit envelope (the loader computes these from the pooled
        # windowed data; the dataclass defaults are the (0, 1) box) —
        # the tstar_ref re-slice test asserts the surface grids stop
        # at this eps max rather than the generator's 0.5 default.
        strain_range=(0.0, 0.3),
        strain_rate_range=(500.0, 3000.0),
        T_star_range=(0.0, 0.075),
    )


def _make_config() -> TrainingConfig:
    return TrainingConfig(
        branch_dims=(4, 4), coupling_dims=None,
        activation="tanh", output_activation="softplus",
        phase1_epochs=5, phase2_start=5, phase3_start=20,
        max_epochs=40,
        lr_initial=1e-3, lr_final=1e-5, ema_alpha=0.05,
        lambda_phys=0.3, lambda_constitutive_direct=1.0,
        lambda_phys_off=0.1, lambda_bound=1.0,
        constitutive_optimizer="sgd", constitutive_lr=1e-2,
        constitutive_lr_final=1e-4, constitutive_momentum=0.0,
        constitutive_grad_clip=10.0,
        collocation_ratio=0.5, collocation_early_strain=0.05,
        collocation_early_frac=0.5, on_trajectory_resample_interval=0,
        off_trajectory_n_points=50, off_trajectory_resample_interval=0,
        log_interval=200, convergence_check_interval=200, seed=123,
    )


@pytest.fixture(scope="module")
def mini_run(tmp_path_factory):
    """One trained miniature run shared by every re-derivation test."""
    run_dir = tmp_path_factory.mktemp("mini_run")
    dataset = _make_dataset()
    config = _make_config()
    PINNTrainer(dataset, config, output_dir=run_dir).train()
    return run_dir, dataset, config


# ----------------------------------------------------------------------
# Registry parity
# ----------------------------------------------------------------------

class TestStageRegistry:

    def test_stages_match_the_shacl_in_list(self):
        """SNAPSHOT_STAGES and the dyn:hasExportSnapshot sh:in list move together."""
        rdflib = pytest.importorskip("rdflib")
        from rdflib.collection import Collection
        from rdflib.namespace import SH

        g = rdflib.Graph()
        g.parse(str(_SHAPES_TTL), format="turtle")
        dyn = rdflib.Namespace("https://dynamat.utep.edu/ontology#")
        stages = None
        for shape in g.subjects(SH.path, dyn.hasExportSnapshot):
            in_list = g.value(shape, SH["in"])
            stages = {str(v) for v in Collection(g, in_list)}
        assert stages == set(SNAPSHOT_STAGES)

    def test_stages_match_the_battery_stage_table(self):
        battery_stages = {stage for stage, _fname in CHECKPOINT_FILENAMES}
        assert battery_stages == set(SNAPSHOT_STAGES)


# ----------------------------------------------------------------------
# Stage discovery
# ----------------------------------------------------------------------

class TestAvailableStages:

    def test_bare_names_resolve(self, tmp_path):
        (tmp_path / "checkpoint_final.pt").write_bytes(b"x")
        (tmp_path / "checkpoint_best_clean.pt").write_bytes(b"x")
        assert available_snapshot_stages(tmp_path) == ["final", "best_clean"]

    def test_prefixed_names_resolve(self, tmp_path):
        run = tmp_path / "JCPINN_SS316_058"
        run.mkdir()
        (run / "JCPINN_SS316_058_checkpoint_best_clean.pt").write_bytes(b"x")
        assert available_snapshot_stages(run) == ["best_clean"]

    def test_empty_folder_yields_no_stages(self, tmp_path):
        assert available_snapshot_stages(tmp_path) == []


# ----------------------------------------------------------------------
# Re-derivation
# ----------------------------------------------------------------------

class TestRederive:

    def test_bundle_head_matches_the_checkpoint_payload(self, mini_run):
        run_dir, dataset, config = mini_run
        payload = torch.load(
            run_dir / "checkpoint_final.pt",
            map_location="cpu", weights_only=False,
        )
        bundle = rederive_snapshot(run_dir, "final", dataset, config=config)
        assert bundle.stage == "final"
        assert bundle.epoch == int(payload["epoch"])
        for name, value in payload["jc_params"].items():
            assert bundle.jc_params[name] == pytest.approx(value, rel=1e-5)

    def test_assessment_and_uncertainty_shapes(self, mini_run):
        run_dir, dataset, config = mini_run
        bundle = rederive_snapshot(run_dir, "final", dataset, config=config)
        # Both are TypedDicts (plain dicts) — drop-in replacements for
        # state.assessment / state.uncertainty.
        assert "RMSE_median" in bundle.assessment["summary"]
        assert len(bundle.assessment["per_test"]) == len(dataset.tests)
        assert set(bundle.uncertainty["standard_errors"]) == {
            "A", "B", "n", "C", "m",
        }

    def test_csvs_are_written_in_place(self, mini_run):
        run_dir, dataset, config = mini_run
        rederive_snapshot(run_dir, "final", dataset, config=config)
        assert (run_dir / "assessment" / "material_summary.csv").is_file()
        assert (run_dir / "surfaces" / "sigma_vs_eps.csv").is_file()

    def test_write_surfaces_false_skips_the_surface_csvs(
        self, tmp_path, mini_run,
    ):
        run_dir, dataset, config = mini_run
        import shutil

        probe = tmp_path / "probe"
        probe.mkdir()
        shutil.copy2(
            run_dir / "checkpoint_phase1_end.pt",
            probe / "checkpoint_phase1_end.pt",
        )
        rederive_snapshot(
            probe, "phase1_end", dataset, config=config,
            write_surfaces=False,
        )
        assert not (probe / "surfaces").exists()
        assert (probe / "assessment" / "material_summary.csv").is_file()

    def test_distinct_stages_yield_distinct_heads(self, mini_run):
        """phase1_end (pre-physics) and final heads must differ — the
        whole point of stage selection is that they are different
        networks."""
        run_dir, dataset, config = mini_run
        early = rederive_snapshot(
            run_dir, "phase1_end", dataset, config=config,
            write_surfaces=False,
        )
        final = rederive_snapshot(
            run_dir, "final", dataset, config=config, write_surfaces=False,
        )
        assert early.epoch < final.epoch
        assert any(
            early.jc_params[k] != pytest.approx(final.jc_params[k], rel=1e-6)
            for k in ("A", "B", "n", "C")
        )

    def test_tstar_ref_reslices_the_surface_csvs(self, tmp_path, mini_run):
        """With tstar_ref, the sigma CSVs are sliced at that constant T*
        over the data envelope — a hotter reference must soften every
        stress, and the strain grid must stop at the data's eps max
        instead of the generator's 0.5 box."""
        import csv as csv_mod
        import shutil

        run_dir, dataset, config = mini_run

        def _surface_stats(ref):
            probe = tmp_path / f"ref_{ref if ref is not None else 'default'}"
            probe.mkdir()
            shutil.copy2(
                run_dir / "checkpoint_final.pt",
                probe / "checkpoint_final.pt",
            )
            rederive_snapshot(
                probe, "final", dataset, config=config, tstar_ref=ref,
            )
            with open(probe / "surfaces" / "sigma_vs_eps.csv", newline="") as f:
                rows = list(csv_mod.DictReader(f))
            # The analytic model's columns: their (1 - T*^m) factor is
            # exact, so a hotter slice must soften them.  The 40-epoch
            # fixture NN's temperature branch is arbitrary and is
            # deliberately not asserted on.
            jc_cols = [c for c in rows[0] if c.startswith("sigma_jc_")]
            total = sum(float(r[c]) for r in rows for c in jc_cols)
            eps_max = max(float(r["strain"]) for r in rows)
            # The residual grid must be sliced at the same reference —
            # it was historically hardcoded to T*=0, silently showing a
            # different temperature than the σ tabs.
            with open(
                probe / "surfaces" / "residual_surface.csv", newline="",
            ) as f:
                res_jc = sum(
                    float(r["sigma_jc"]) for r in csv_mod.DictReader(f)
                )
            return total, eps_max, res_jc

        cold_total, cold_eps_max, cold_res_jc = _surface_stats(0.0)
        hot_total, hot_eps_max, hot_res_jc = _surface_stats(0.2)
        assert hot_total < cold_total
        assert hot_res_jc < cold_res_jc
        # Envelope-ranged: the fixture data tops out at eps 0.3, far
        # below the generator's dataset-blind 0.5 box.
        assert cold_eps_max == pytest.approx(0.3, rel=1e-6)
        assert hot_eps_max == pytest.approx(0.3, rel=1e-6)

    def test_unknown_stage_raises(self, mini_run):
        run_dir, dataset, config = mini_run
        with pytest.raises(ValueError, match="Unknown snapshot stage"):
            rederive_snapshot(run_dir, "warmup", dataset, config=config)

    def test_missing_checkpoint_raises(self, tmp_path, mini_run):
        _run_dir, dataset, config = mini_run
        with pytest.raises(FileNotFoundError, match="best_clean"):
            rederive_snapshot(tmp_path, "best_clean", dataset, config=config)
