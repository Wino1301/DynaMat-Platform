"""Tests for on-trajectory collocation sampling (:meth:`PINNTrainer._sample_on_trajectory`).

The sampler splits each test's budget between an *early* window (uniform in
time, up to ``collocation_early_strain``) and a *later* region (a normal
centred in the post-yield flow, clipped to the window).

The load-bearing case here is a test whose loading window **peaks below**
``collocation_early_strain``.  Such a test has no later region: ``early_target``
falls back to the window maximum, ``t_early`` lands on ``t_end``, and the later
draw degenerates to ``N(t_end, 0)``.  Before the guard in ``_sample_on_trajectory``
every one of those ``n_later`` points was clipped onto the single final state of
the window -- half the test's collocation budget stacked on one ``(eps, edot, T*)``
triple.  On the SS316 campaign that hit 7 of 24 tests (the low-rate striker group,
peaking at eps = 0.067-0.174) and piled 107,371 of 600,000 on-trajectory points
onto their window maxima.

Validates that:
- a short test (peak strain < ``collocation_early_strain``) is drawn uniformly
  across its whole window, with no mass concentrated on the final state;
- a long test (peak strain > ``collocation_early_strain``) keeps the early-dense
  split at roughly ``collocation_early_frac``;
- the total point count still follows ``collocation_ratio``.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import PINNTrainer  # noqa: E402
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)

N_POINTS = 200


def _make_test(peak_strain: float, seed: int = 0) -> CalibTestData:
    """Synthetic test whose strain ramps linearly from 0 to ``peak_strain``."""
    time = np.linspace(0.0, 1e-4, N_POINTS)
    strain = np.linspace(0.0, peak_strain, N_POINTS)
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}",
        specimen_id=f"S{seed}",
        time=time,
        stress=300.0 + 400.0 * strain ** 0.3,
        strain=strain,
        strain_rate=np.full(N_POINTS, 3000.0),
        T_star=np.zeros(N_POINTS),
        w_point=np.ones(N_POINTS),
        loading_start=0,
        loading_end=N_POINTS - 1,
        assessment_start=0,
        assessment_end=N_POINTS - 1,
        w_test=1.0,
        W_spec=1.0,
        E_bal=1.0,
        specimen_volume_m3=1e-7,
    )


def _dataset(*tests: CalibTestData) -> CalibrationDataset:
    bounds = ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    })
    return CalibrationDataset(
        material_uri="dyn:TestMaterial",
        material_name="TestMaterial",
        tests=list(tests),
        manifest=[],
        density=2700.0,
        specific_heat=896.0,
        melting_point=933.0,
        T_room=293.0,
        jc_bounds=bounds,
        edot_ref=1.0,
    )


def _collocation_strains(dataset: CalibrationDataset, tmp_path) -> np.ndarray:
    cfg = TrainingConfig()
    trainer = PINNTrainer(dataset, cfg, output_dir=tmp_path, device="cpu", seed=0)
    trainer._prepare_data()
    return trainer._col_eps.cpu().numpy()


class TestShortTestNeverReachesEarlyStrain:
    """A window peaking below ``collocation_early_strain`` gets one uniform draw."""

    PEAK = 0.10  # < TrainingConfig().collocation_early_strain (0.20)

    def test_no_mass_stacked_on_the_final_state(self, tmp_path):
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        at_peak = (col >= self.PEAK - 1e-3 * self.PEAK).mean()
        # The degenerate draw put ~50% of the budget on exactly this state.
        assert at_peak < 0.05, f"{at_peak:.1%} of points stacked at the window maximum"

    def test_draw_is_uniform_across_the_window(self, tmp_path):
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        # Strain is linear in time, so a uniform time draw is uniform in strain.
        # The degenerate draw had mean ~0.75 * peak; a uniform draw has ~0.5.
        assert col.mean() == pytest.approx(0.5 * self.PEAK, rel=0.10)
        assert col.max() <= self.PEAK + 1e-9
        assert col.min() >= 0.0

    def test_every_strain_decile_is_populated(self, tmp_path):
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        counts, _ = np.histogram(col, bins=10, range=(0.0, self.PEAK))
        assert (counts > 0).all(), f"empty deciles: {counts}"


class TestLongTestKeepsTheEarlyDenseSplit:
    """A window that crosses ``collocation_early_strain`` still splits its budget."""

    PEAK = 0.30

    def test_early_fraction_matches_the_knob(self, tmp_path):
        cfg = TrainingConfig()
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        early = (col <= cfg.collocation_early_strain).mean()
        assert early == pytest.approx(cfg.collocation_early_frac, abs=0.08)

    def test_later_region_is_populated(self, tmp_path):
        cfg = TrainingConfig()
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        later = col[col > cfg.collocation_early_strain]
        assert later.size > 0
        # The later draw is a clipped normal, not a spike on the final state.
        assert (later >= self.PEAK - 1e-3 * self.PEAK).mean() < 0.20


class TestCollocationCount:
    """``collocation_ratio`` still sets the per-test budget."""

    def test_total_points_follow_the_ratio(self, tmp_path):
        cfg = TrainingConfig()
        dataset = _dataset(_make_test(0.10, seed=0), _make_test(0.30, seed=1))
        col = _collocation_strains(dataset, tmp_path)
        expected = 2 * max(1, int(cfg.collocation_ratio * N_POINTS))
        assert col.size == expected

    def test_mixed_campaign_keeps_both_tests_intact(self, tmp_path):
        """The uniform branch must not disturb the split branch's draw."""
        dataset = _dataset(_make_test(0.10, seed=0), _make_test(0.30, seed=1))
        col = _collocation_strains(dataset, tmp_path)
        short, long_ = col[:N_POINTS], col[N_POINTS:]
        assert short.max() <= 0.10 + 1e-9
        assert long_.max() > 0.20
