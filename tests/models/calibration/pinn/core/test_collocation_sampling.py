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
- ``on_trajectory_n_points`` is the campaign's total, split evenly across its
  tests whatever their number or record length.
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


def _make_test(
    peak_strain: float, seed: int = 0, gate_below: float | None = None,
    n_points: int = N_POINTS,
) -> CalibTestData:
    """Synthetic test whose strain ramps linearly from 0 to ``peak_strain``.

    ``gate_below`` mimics the loader's amplitude gates: points under that
    strain are zeroed in ``w_point`` while ``loading_start`` / ``loading_end``
    still span the whole record, exactly as the loader leaves them.
    """
    time = np.linspace(0.0, 1e-4, n_points)
    strain = np.linspace(0.0, peak_strain, n_points)
    w_point = np.ones(n_points)
    if gate_below is not None:
        w_point[strain < gate_below] = 0.0
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}",
        specimen_id=f"S{seed}",
        time=time,
        stress=300.0 + 400.0 * strain ** 0.3,
        strain=strain,
        strain_rate=np.full(n_points, 3000.0),
        T_star=np.zeros(n_points),
        w_point=w_point,
        loading_start=0,
        loading_end=n_points - 1,
        assessment_start=0,
        assessment_end=n_points - 1,
        w_test=1.0,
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


def _collocation_strains(
    dataset: CalibrationDataset, tmp_path, n_total: int | None = None, **overrides,
) -> np.ndarray:
    """Drawn strains, test after test; ``N_POINTS`` per test unless given a total."""
    cfg = TrainingConfig(
        on_trajectory_n_points=n_total or N_POINTS * len(dataset.tests), **overrides,
    )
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


class TestNearMissAboveEarlyStrainAlsoDrawsUniform:
    """A window clearing ``collocation_early_strain`` only just before it ends.

    The guard is on the later region's *duration*, not on whether the window
    reaches the early strain at all — a binary "peaks below" test misses this
    case.  Measured on SS316 with ``collocation_early_strain = 0.15``: test
    0031 peaks at eps = 0.151, leaving a later region 2.3% of the window
    duration that still received 60% of the test's budget.
    """

    PEAK = 0.21  # early_strain 0.20 -> later region is 4.8% of the window

    def test_falls_back_to_the_uniform_draw(self, tmp_path):
        cfg = TrainingConfig()
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        early = (col <= cfg.collocation_early_strain).mean()
        # Split branch would put `collocation_early_frac` here; a uniform draw
        # over [0, PEAK] puts early_strain / PEAK = 95%.
        assert early == pytest.approx(cfg.collocation_early_strain / self.PEAK,
                                      abs=0.05)
        assert early > cfg.collocation_early_frac + 0.3

    def test_no_density_spike_in_the_later_sliver(self, tmp_path):
        cfg = TrainingConfig()
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        later = (col > cfg.collocation_early_strain).mean()
        # Under the split branch this sliver held 1 - collocation_early_frac.
        assert later < 0.15, f"{later:.1%} of points crowded into the sliver"


class TestLaterRegionFractionBoundary:
    """The split is kept whenever the later region carries its share."""

    def test_just_below_the_threshold_draws_uniform(self, tmp_path):
        cfg = TrainingConfig()
        peak = 0.263  # later region ~24% of the window
        col = _collocation_strains(_dataset(_make_test(peak)), tmp_path)
        early = (col <= cfg.collocation_early_strain).mean()
        assert early == pytest.approx(cfg.collocation_early_strain / peak,
                                      abs=0.06)

    def test_just_above_the_threshold_keeps_the_split(self, tmp_path):
        cfg = TrainingConfig()
        peak = 0.30  # later region ~33% of the window
        col = _collocation_strains(_dataset(_make_test(peak)), tmp_path)
        early = (col <= cfg.collocation_early_strain).mean()
        assert early == pytest.approx(cfg.collocation_early_frac, abs=0.08)


class TestAmplitudeGatesAreRespected:
    """Sampling follows ``w_point``, not the ungated loading bounds.

    The loader zeroes the sub-yield head of the window in ``w_point`` when
    ``min_stress_threshold`` / ``min_strain_threshold`` are set, but leaves
    ``loading_start`` / ``loading_end`` spanning the raw window.  Drawing from
    the raw bounds put collocation points in a band where ``L_data`` supplies
    no supervision at all — the network is unconstrained there, and ``L_phys``
    would pull the parametric head toward that unconstrained extrapolation.
    On the 23-test SS316 campaign it placed 21,689 of 575,000 points (3.8%)
    below a 0.005 strain gate, down to a minimum sampled strain of 1e-6.
    """

    PEAK = 0.30
    GATE = 0.05

    def test_no_points_below_the_gate(self, tmp_path):
        dataset = _dataset(_make_test(self.PEAK, gate_below=self.GATE))
        col = _collocation_strains(dataset, tmp_path)
        assert col.min() >= self.GATE - 1e-9, (
            f"{(col < self.GATE).mean():.1%} of points fell below the gate"
        )

    def test_ungated_test_still_spans_the_whole_window(self, tmp_path):
        # Same test without gates: w_point > 0 everywhere, so the bounds
        # coincide with loading_start / loading_end and nothing changes.
        col = _collocation_strains(_dataset(_make_test(self.PEAK)), tmp_path)
        assert col.min() < self.GATE

    def test_early_dense_split_still_applies_above_the_gate(self, tmp_path):
        # The gate must shift where the early region starts, not disable it.
        cfg = TrainingConfig()
        dataset = _dataset(_make_test(self.PEAK, gate_below=self.GATE))
        col = _collocation_strains(dataset, tmp_path)
        early = (col <= cfg.collocation_early_strain).mean()
        assert early == pytest.approx(cfg.collocation_early_frac, abs=0.10)

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "Latent, pre-dates the w_point sampling fix and lives in a "
            "different method. _sustained_rate_box takes "
            "np.median(|edot|[w_point > 0]) per test; a fully-masked test "
            "makes that an empty slice -> nan, which reaches the trainer "
            "first through _set_normalization (a nan rate edge) and then "
            "through _prepare_data as log(nan) -> _sample_off_trajectory "
            "raising OverflowError: Range exceeds valid bounds. Both boxes "
            "now share the helper, so one fix covers both. The on-trajectory "
            "sampler under test here already skips such a test correctly. "
            "Trigger: a test whose stress never reaches "
            "min_stress_threshold or whose strain never reaches "
            "min_strain_threshold, so its whole window is gated away. Not "
            "reachable on the 23-test AM SS316 campaign (smallest in-window "
            "count is 8,787 points). Fix is to drop fully-masked tests from "
            "the sustained-rate envelope; deferred deliberately."
        ),
    )
    def test_fully_masked_test_is_skipped_not_crashed(self, tmp_path):
        # A test gated out entirely contributes no collocation points (the
        # others share the total), and must not take the whole campaign down
        # with an empty-slice error.
        dataset = _dataset(
            _make_test(0.30, seed=0, gate_below=1.0),   # every point masked
            _make_test(0.30, seed=1),
        )
        col = _collocation_strains(dataset, tmp_path, n_total=500)
        assert col.size == 500


class TestCollocationCount:
    """``on_trajectory_n_points`` is the campaign's total, split evenly."""

    @pytest.mark.parametrize("n_tests", [1, 3, 7])
    def test_total_does_not_grow_with_the_number_of_tests(self, tmp_path, n_tests):
        dataset = _dataset(*(_make_test(0.30, seed=i) for i in range(n_tests)))
        assert _collocation_strains(dataset, tmp_path, n_total=1000).size == 1000

    def test_record_length_buys_no_points(self, tmp_path):
        # 10x the samples in the first test; both still get 300 points.
        dataset = _dataset(
            _make_test(0.05, seed=0, n_points=10 * N_POINTS), _make_test(0.15, seed=1),
        )
        col = _collocation_strains(dataset, tmp_path, n_total=600)
        assert col[:300].max() <= 0.05 + 1e-9
        assert (col[300:] > 0.05).mean() == pytest.approx(2 / 3, abs=0.1)

    def test_remainder_goes_one_each_to_the_first_tests(self, tmp_path):
        # 11 over 3 tests: 4 + 4 + 3.
        peaks = (0.001, 0.05, 0.15)
        dataset = _dataset(*(_make_test(p, seed=i) for i, p in enumerate(peaks)))
        col = _collocation_strains(dataset, tmp_path, n_total=11)
        assert col.size == 11
        blocks = np.split(col, [4, 8])
        assert all(b.max() <= p + 1e-9 for b, p in zip(blocks, peaks))

    @pytest.mark.parametrize("early_frac", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("n_total", [1, 2, 37])
    def test_split_draws_exactly_the_share(self, tmp_path, early_frac, n_total):
        # Each region used to get at least one point on top of the share.
        col = _collocation_strains(
            _dataset(_make_test(0.30)), tmp_path, n_total=n_total,
            collocation_early_frac=early_frac,
        )
        assert col.size == n_total

    def test_fewer_points_than_tests_is_refused(self, tmp_path):
        dataset = _dataset(*(_make_test(0.30, seed=i) for i in range(3)))
        with pytest.raises(ValueError, match="each of its 3 tests"):
            _collocation_strains(dataset, tmp_path, n_total=2)

    def test_mixed_campaign_keeps_both_tests_intact(self, tmp_path):
        """The uniform branch must not disturb the split branch's draw."""
        dataset = _dataset(_make_test(0.10, seed=0), _make_test(0.30, seed=1))
        col = _collocation_strains(dataset, tmp_path)
        short, long_ = col[:N_POINTS], col[N_POINTS:]
        assert short.max() <= 0.10 + 1e-9
        assert long_.max() > 0.20


# ============================================================================
# Off-trajectory pairs for the scaling form (PINNTrainer._draw_scaling_pairs)
# ============================================================================

#: In-window strain of the synthetic test below: 0.01 (amplitude gate) to 0.2.
_DATA_EPS = (0.01, 0.2)
#: The box is widened past the data on both sides, so both edges get pairs.
_BOX = dict(eps_box_min=0.002, eps_box_max=0.25, rate_box_min=100.0,
            rate_box_max=4000.0, tstar_box_min=0.0, tstar_box_max=0.1)


def _off_draw(tmp_path, form="scaling", n_off=4000, box=True):
    """Off-trajectory (eps, rate, T*) arrays plus the trainer's data strain range."""
    dataset = _dataset(_make_test(_DATA_EPS[1], seed=1, gate_below=_DATA_EPS[0]))
    cfg = TrainingConfig(
        on_trajectory_n_points=N_POINTS, off_trajectory_n_points=n_off,
        off_trajectory_form=form, **(_BOX if box else {}),
    )
    trainer = PINNTrainer(dataset, cfg, output_dir=tmp_path, device="cpu", seed=0)
    trainer._prepare_data()
    return (trainer._off_eps.cpu().numpy(), trainer._off_edot.cpu().numpy(),
            trainer._off_Tstar.cpu().numpy(), trainer._data_eps_range)


def _halves(*arrays):
    half = len(arrays[0]) // 2
    return [(a[:half], a[half:]) for a in arrays]


class TestScalingPairs:
    """Pairs share a strain, or anchor at the data's strain edge."""

    @pytest.mark.parametrize("n_off", [4000, 4001])
    def test_points_come_in_whole_pairs(self, tmp_path, n_off):
        eps, _, _, _ = _off_draw(tmp_path, n_off=n_off)
        assert len(eps) == 2 * (n_off // 2)

    def test_data_strain_range_is_the_in_window_span(self, tmp_path):
        _, _, _, (lo, hi) = _off_draw(tmp_path)
        assert lo == pytest.approx(_DATA_EPS[0], abs=2e-3)
        assert hi == pytest.approx(_DATA_EPS[1])

    def test_cross_pairs_share_strain_and_draw_their_own_rate_and_temperature(self, tmp_path):
        eps, rate, ts, (lo, hi) = _off_draw(tmp_path)
        (ea, eb), (ra, rb), (ta, tb) = _halves(eps, rate, ts)
        inside = (ea >= np.float32(lo)) & (ea <= np.float32(hi))
        assert inside.sum() > 1000
        np.testing.assert_array_equal(ea[inside], eb[inside])
        assert np.mean(ra[inside] != rb[inside]) > 0.99
        assert np.mean(ta[inside] != tb[inside]) > 0.99

    def test_edge_pairs_sit_at_the_nearest_data_edge_with_the_same_rate_and_temperature(self, tmp_path):
        eps, rate, ts, (lo, hi) = _off_draw(tmp_path)
        (ea, eb), (ra, rb), (ta, tb) = _halves(eps, rate, ts)
        below, above = ea < np.float32(lo), ea > np.float32(hi)
        assert below.sum() > 0 and above.sum() > 0
        np.testing.assert_allclose(eb[below], lo, rtol=1e-6)
        np.testing.assert_allclose(eb[above], hi, rtol=1e-6)
        edge = below | above
        np.testing.assert_array_equal(ra[edge], rb[edge])
        np.testing.assert_array_equal(ta[edge], tb[edge])

    def test_edge_share_matches_the_box_outside_the_data(self, tmp_path):
        eps, _, _, (lo, hi) = _off_draw(tmp_path)
        (ea, eb), = _halves(eps)
        expected = ((lo - 0.002) + (0.25 - hi)) / (0.25 - 0.002)
        assert np.mean(ea != eb) == pytest.approx(expected, abs=0.03)

    def test_no_edge_pairs_when_the_box_is_the_data(self, tmp_path):
        eps, _, _, _ = _off_draw(tmp_path, box=False)
        (ea, eb), = _halves(eps)
        np.testing.assert_array_equal(ea, eb)

    def test_value_form_stays_unpaired(self, tmp_path):
        eps, _, _, _ = _off_draw(tmp_path, form="value")
        assert len(eps) == 4000
        (ea, eb), = _halves(eps)
        assert np.mean(ea == eb) < 0.01
