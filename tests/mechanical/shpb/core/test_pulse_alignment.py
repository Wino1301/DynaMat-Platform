"""Unit tests for dynamat.mechanical.shpb.core.pulse_alignment.

``PulseAligner`` finds integer sample shifts that maximise physical
equilibrium between 1-wave and 3-wave SHPB analyses. Tests cover
the static fitness components and a happy-path convergence test
that uses pre-shifted synthetic pulses so the optimiser's recovered
shift is known.

Validates that:
- Module-level DE-config constants are the documented values; the
  default weights are the timing-decided fitness, the legacy four-term
  weights keep their proportions as tie-breaks.
- The 'toe' and 'timing' terms: T's toe target is
  ``decision_rules.t_estimate`` in absolute strain, both terms peak at
  the known shifts, the default fitness recovers known shifts in a wide
  box, the search is integer and unpolished.
- Constructor stores ``bar_wave_speed`` / ``specimen_height`` /
  ``k_linear`` / weights; defaults populate; warning fires when
  weights don't sum to 1.0.
- ``_find_linear_region`` returns a non-empty index slice spanning
  the falling-edge region of a synthetic half-sine pulse.
- ``_shift_signal`` zero-pads correctly for positive / negative /
  zero shifts and preserves the input length.
- Fitness components:
  - ``_force_balance_coefficient`` returns 1.0 for perfect balance
    (inc == trs - ref), 0.0 for fully misaligned signals.
  - ``_concordance_correlation`` returns 1.0 for inc == trs-ref,
    returns ``-1.0`` when std is zero.
  - ``_strain_rate_cv`` returns 0.0 for constant signal, ``inf``
    when mean is zero.
  - ``_normalized_rmse`` returns 0.0 for matching signals,
    ``inf`` when denominator is zero.
- ``_elastic_ncc`` returns 1.0 for identical pulses; zero std → 0.0.
- ``_elastic_nrmse`` returns ~0.0 for identical pulses;
  amplitude-normalises before computing RMSE.
- ``align`` recovers a known transmitted+reflected shift from a
  synthetic pre-shifted input (slow — uses scipy DE optimizer).
- ``align`` raises ``ValueError`` for mismatched input lengths.
- ``align_elastic`` recovers a known transmitted shift from a
  synthetic pre-shifted input.
- ``align_elastic`` raises ``ValueError`` for mismatched input
  lengths.
- ``compute_aligned_time`` returns a time vector with t=0 at the
  pulse front threshold crossing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.core import decision_rules as D
from dynamat.mechanical.shpb.core import pulse_alignment as PA
from dynamat.mechanical.shpb.core.pulse_alignment import (
    DEFAULT_WEIGHTS,
    GEOMETRIC_HALF_WIDTH_R_S,
    GEOMETRIC_HALF_WIDTH_T_S,
    LEGACY_WEIGHTS,
    WEIGHT_KEYS,
    geometric_search_bounds,
    geometric_shifts,
    PulseAligner,
    DEFAULT_FRONT_THRESHOLD,
    DE_POPSIZE,
    MEMBER_AGREEMENT_SAMPLES,
    SearchPass,
    _DE_MAXITER,
    _DE_STRATEGY,
    _DE_TOL,
)


# ============================================================================
# Module-level constants
# ============================================================================

class TestModuleConstants:

    def test_de_strategy(self):
        assert _DE_STRATEGY == "best2bin"

    def test_de_popsize(self):
        assert DE_POPSIZE == 15

    def test_de_maxiter(self):
        assert _DE_MAXITER == 250

    def test_de_tol(self):
        assert _DE_TOL == pytest.approx(5e-5)


# ============================================================================
# Constructor
# ============================================================================

class TestConstruction:

    def test_attrs_stored(self):
        a = PulseAligner(
            bar_wave_speed=4953.0, specimen_height=6.5, k_linear=0.30,
        )
        assert a.bar_wave_speed == pytest.approx(4953.0)
        assert a.specimen_height == pytest.approx(6.5)
        assert a.k_linear == pytest.approx(0.30)

    def test_default_k_linear(self):
        a = PulseAligner(bar_wave_speed=5000.0, specimen_height=6.0)
        assert a.k_linear == pytest.approx(0.35)

    def test_default_weights(self):
        a = PulseAligner(bar_wave_speed=5000.0, specimen_height=6.0)
        assert a.weights == DEFAULT_WEIGHTS
        assert a.weights is not DEFAULT_WEIGHTS          # a copy: callers may edit theirs
        assert set(DEFAULT_WEIGHTS) == set(WEIGHT_KEYS)
        assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)
        assert DEFAULT_WEIGHTS["toe"] == 0.63 and DEFAULT_WEIGHTS["timing"] == 0.27
        assert DEFAULT_WEIGHTS["ramp"] == DEFAULT_WEIGHTS["linearity"] == 0.0

    def test_legacy_weights_are_the_old_four_term_fitness(self):
        assert LEGACY_WEIGHTS == {"fbc": 0.35, "ccc": 0.25, "srcv": 0.25, "nrmse": 0.15}
        # The tie-breaks keep the old proportions at a tenth.
        for key, value in LEGACY_WEIGHTS.items():
            assert DEFAULT_WEIGHTS[key] == pytest.approx(0.1 * value)

    def test_custom_weights_passed_through(self):
        custom = {"fbc": 0.50, "ccc": 0.20, "srcv": 0.20, "nrmse": 0.10}
        a = PulseAligner(
            bar_wave_speed=5000.0, specimen_height=6.0, weights=custom,
        )
        assert a.weights == custom

    def test_weights_not_summing_to_one_warns(self, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            PulseAligner(
                bar_wave_speed=5000.0, specimen_height=6.0,
                weights={"fbc": 0.5, "ccc": 0.5, "srcv": 0.5, "nrmse": 0.5},
            )
        assert any("sum" in r.message.lower() for r in caplog.records)


# ============================================================================
# _find_linear_region
# ============================================================================

class TestFindLinearRegion:

    def test_returns_non_empty_for_half_sine(self):
        # Half-sine pulse has a clear falling edge
        n = 2000
        pulse = np.zeros(n)
        pulse[500:1500] = -np.sin(np.linspace(0.0, np.pi, 1000))
        idx = PulseAligner._find_linear_region(pulse, k_linear=0.35)
        assert len(idx) > 0
        # Linear region indices should be within the pulse footprint
        assert idx[0] >= 0
        assert idx[-1] < n

    def test_lower_k_widens_region(self):
        # Per the corrected source docstring (commit 95b14ab, 2026-05-18):
        # threshold = k_linear * min(grad).  Lower k -> less-negative
        # threshold -> satisfied by a wider span of the falling edge,
        # so lower k yields a WIDER region.  Pre-95b14ab the source
        # docstring had this inverted.
        n = 2000
        pulse = np.zeros(n)
        pulse[500:1500] = -np.sin(np.linspace(0.0, np.pi, 1000))
        idx_low_k = PulseAligner._find_linear_region(pulse, k_linear=0.10)
        idx_high_k = PulseAligner._find_linear_region(pulse, k_linear=0.60)
        assert len(idx_low_k) > len(idx_high_k)


def _masked_ramp_pulse(n=25000, rise=1500, plateau=12000, fall=1500, start=5000,
                      thresh=0.01, noise=0.0, seed=0):
    """A compressive trapezoid as segmentation leaves it: noisy, |x| < thresh*peak zeroed."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    x[start:start + rise] = np.linspace(0.0, 1.0, rise)
    x[start + rise:start + rise + plateau] = 1.0
    x[start + rise + plateau:start + rise + plateau + fall] = np.linspace(1.0, 0.0, fall)
    x = -(x + noise * rng.standard_normal(n))
    x[np.abs(x) < thresh * np.max(np.abs(x))] = 0.0
    return x


class TestScoringRegionOnTheRamp:
    """The scoring region is the loading ramp, not the amplitude-mask step.

    Before 2026-10-13 the region was grown around the global steepest
    raw gradient; with segmentation's 1 % amplitude mask that is the
    one-sample jump at the pulse foot, and the region was 3 samples on
    121 of 145 aligned corpus tests.
    """

    def test_mask_step_is_not_the_region(self):
        pulse = _masked_ramp_pulse(noise=0.002)
        start, end = PulseAligner.scoring_region(pulse, k_linear=0.35)
        # The ramp runs 5000-6500; the region covers most of it, give or
        # take the smoothing width (5 % of the 10-90 % edge), and is not
        # the few samples around the mask step at the pulse foot.
        assert end - start > 1000
        assert 4900 <= start and end <= 6600

    def test_curved_ramp_region_starts_above_the_mask_step(self):
        # A shaped (half-cosine) rise: steepest mid-ramp, flat at the foot.
        x = np.zeros(20000)
        x[4000:6000] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 2000))
        x[6000:15000] = 1.0
        x[15000:16000] = np.linspace(1.0, 0.0, 1000)
        x[x < 0.01] = 0.0
        start, end = PulseAligner.scoring_region(-x, k_linear=0.35)
        assert x[start] > 0.02                    # clear of the 1 % mask step
        assert 4000 < start < 5000 < end < 6000   # around the mid-ramp

    def test_positive_pulse_is_handled_the_same_way(self):
        pulse = _masked_ramp_pulse(noise=0.002)
        assert PulseAligner.scoring_region(-pulse, 0.35) == PulseAligner.scoring_region(pulse, 0.35)

    def test_all_zero_incident_has_no_region(self):
        assert PulseAligner.scoring_region(np.zeros(100), 0.35) == (0, 0)
        assert PulseAligner._find_linear_region(np.zeros(100), 0.35).size == 0

    def test_region_matches_private_indices(self):
        pulse = _masked_ramp_pulse()
        idx = PulseAligner._find_linear_region(pulse, 0.35)
        assert PulseAligner.scoring_region(pulse, 0.35) == (int(idx[0]), int(idx[-1]) + 1)

    def test_align_refuses_an_all_zero_incident(self):
        a = PulseAligner(bar_wave_speed=5000.0, specimen_height=6.0)
        z = np.zeros(100)
        with pytest.raises(ValueError, match="no loading ramp"):
            a.align(z, z, z, np.arange(100.0), search_bounds_t=(-5, 5), search_bounds_r=(-5, 5))


class TestSeededSearch:
    """``seed`` makes the differential-evolution search repeatable."""

    @staticmethod
    def _pulses(n=1500, shift_t=40, shift_r=-30):
        base = np.zeros(n)
        base[300:400] = -np.linspace(0, 1, 100)
        base[400:900] = -1.0
        base[900:1000] = -np.linspace(1, 0, 100)
        trs = 0.6 * np.roll(base, -shift_t)
        ref = -0.4 * np.roll(base, -shift_r)
        return base, trs, ref, np.arange(n, dtype=float)

    def test_same_seed_same_shifts(self):
        inc, trs, ref, t = self._pulses()
        a = PulseAligner(bar_wave_speed=5000.0, specimen_height=6.0)
        bounds = dict(search_bounds_t=(0, 120), search_bounds_r=(-120, 0))
        first = a.align(inc, trs, ref, t, seed=7, **bounds)[3:]
        second = a.align(inc, trs, ref, t, seed=7, **bounds)[3:]
        assert first == second

    def test_elastic_same_seed_same_shift(self):
        inc, trs, _, t = self._pulses()
        a = PulseAligner(bar_wave_speed=5000.0, specimen_height=1.0)
        first = a.align_elastic(inc, trs, t, search_bounds_t=(0, 120), seed=3)[2]
        assert a.align_elastic(inc, trs, t, search_bounds_t=(0, 120), seed=3)[2] == first


class TestOperatorCriterionTerms:
    """The 'ramp' and 'linearity' terms (S2) and their zero default."""

    @staticmethod
    def _pulses(n=3000):
        x = np.zeros(n)
        x[1000:1300] = np.linspace(0, 1, 300)
        x[1300:2000] = 1.0
        x[2000:2200] = np.linspace(1, 0, 200)
        inc = -x
        return inc, 0.6 * inc, -0.4 * inc       # T - R == I

    def test_zero_weights_leave_the_fitness_unchanged(self):
        inc, trs, ref = self._pulses()
        idx = PulseAligner._find_linear_region(inc, 0.35)
        base = PulseAligner(5000.0, 6.5, weights=LEGACY_WEIGHTS)
        extended = PulseAligner(5000.0, 6.5, weights={
            **LEGACY_WEIGHTS, "ramp": 0.0, "linearity": 0.0, "toe": 0.0, "timing": 0.0})
        t = np.arange(len(inc), dtype=float)
        for shifts in ((0, 0), (25, -40), (-60, 15)):
            assert extended._fitness_function(shifts, inc, trs, ref, idx, t) == \
                base._fitness_function(shifts, inc, trs, ref, idx, t)

    def test_ramp_match_peaks_when_the_ramps_coincide(self):
        inc, trs, ref = self._pulses()
        a = PulseAligner(5000.0, 6.5)
        aligned = a.score_terms(0, 0, inc, trs, ref)["ramp"]
        late = a.score_terms(150, 150, inc, trs, ref)["ramp"]
        assert aligned == pytest.approx(1.0, abs=1e-9)
        assert late < aligned

    def test_linearity_is_one_for_a_proportional_start_and_drops_with_a_toe(self):
        inc, trs, ref = self._pulses()
        # Constant strain rate (flat reflected) with stress rising
        # linearly from t = 0: a straight stress-strain start.
        n = len(inc)
        ref_flat = np.zeros(n)
        ref_flat[1000:2200] = 0.3
        trs_ramp = np.zeros(n)
        trs_ramp[1000:1600] = -np.linspace(0, 1, 600)
        trs_ramp[1600:2200] = -1.0
        a = PulseAligner(5000.0, 6.5)
        straight = a.score_terms(0, 0, inc, trs_ramp, ref_flat)["linearity"]
        # Transmitted late by 200 samples: strain builds before any stress.
        toe = a.score_terms(200, 0, inc, trs_ramp, ref_flat)["linearity"]
        assert straight > 0.99
        assert toe < straight

    def test_score_terms_fitness_is_the_weighted_sum(self):
        inc, trs, ref = self._pulses()
        a = PulseAligner(5000.0, 6.5, weights={
            "fbc": 0.2, "ccc": 0.1, "srcv": 0.1, "nrmse": 0.1, "ramp": 0.1, "linearity": 0.1,
            "toe": 0.2, "timing": 0.1})
        terms = a.score_terms(10, -5, inc, trs, ref)
        assert set(terms) == set(WEIGHT_KEYS) | {"fitness"}
        expected = sum(a.weights[k] * terms[k] for k in a.weights)
        assert terms["fitness"] == pytest.approx(expected)
        idx = PulseAligner._find_linear_region(inc, 0.35)
        assert -a._fitness_function((10, -5), inc, trs, ref, idx, None) == pytest.approx(expected)


def _volt_pulses(delay_t: int, delay_r: int, *, k_i: float = 2.0, k_t: float = 4.0, n: int = 12000):
    """Segments in volts whose strains satisfy ``I = T + R`` once T and R are shifted back.

    T follows I's toe and plateaus at 60 % of it (absolute strain), R is
    the rest; T is delayed by *delay_t*, R by *delay_r* samples.  The
    gauges differ (``k_i`` / ``k_t`` strain per volt), so the volts alone
    misplace T's toe.
    """
    I = np.zeros(n)
    I[3000:4000] = np.linspace(0.0, 1.0e-3, 1000)
    I[4000:8000] = 1.0e-3
    I[8000:9000] = np.linspace(1.0e-3, 0.0, 1000)
    T = np.roll(np.minimum(I, 0.6e-3), delay_t)
    R = np.roll(I - np.minimum(I, 0.6e-3), delay_r)
    return -I / k_i, -T / k_t, R / k_i, (k_i, k_t)


class TestTimingTerms:
    """The 'toe' and 'timing' terms (2026-10-15): the operator's criterion as timing."""

    def test_toe_target_is_the_t_estimate_in_absolute_strain(self):
        inc, trs, ref, factors = _volt_pulses(700, -400)
        a = PulseAligner(5000.0, 6.5, strain_factors=factors)
        I, T, _ = D.to_positive_strain(inc, trs, ref, *factors)
        assert a.toe_target(inc, trs) == D.t_estimate(I, T)[0] == -700

    def test_volts_alone_misplace_the_toe_when_the_gauges_differ(self):
        inc, trs, _, _ = _volt_pulses(700, -400)
        in_volts = PulseAligner(5000.0, 6.5).toe_target(inc, trs)
        assert abs(in_volts - (-700)) >= 40       # 50 samples: T's toe read 2x too low

    def test_both_terms_peak_at_the_known_shifts(self):
        inc, trs, ref, factors = _volt_pulses(700, -400)
        a = PulseAligner(5000.0, 6.5, strain_factors=factors)
        best = a.score_terms(-700, 400, inc, trs, ref)
        assert best["toe"] == pytest.approx(1.0)
        assert best["timing"] == pytest.approx(1.0, abs=1e-3)
        off_r = a.score_terms(-700, 600, inc, trs, ref)
        assert off_r["toe"] == pytest.approx(1.0)       # judges T alone
        assert off_r["timing"] < 0.5
        off_t = a.score_terms(-500, 400, inc, trs, ref)
        assert off_t["toe"] == pytest.approx(1.0 / (1.0 + (200 / PA.TOE_SCALE_SAMPLES) ** 2))

    def test_default_fitness_recovers_the_shifts_in_a_wide_box(self):
        inc, trs, ref, factors = _volt_pulses(700, -400)
        a = PulseAligner(5000.0, 6.5, strain_factors=factors)
        n = len(inc)
        *_, shift_t, shift_r = a.align(inc, trs, ref, np.arange(n, dtype=float),
                                       search_bounds_t=(-n // 2, n // 2),
                                       search_bounds_r=(-n // 2, n // 2), seed=1)
        assert abs(shift_t + 700) <= 5 and abs(shift_r - 400) <= 5

    def test_shifted_at_equals_the_shifted_window(self):
        x = np.arange(50, dtype=float) + 1.0
        idx = np.arange(10, 30)
        for s in (-35, -5, 0, 7, 40):
            np.testing.assert_array_equal(PulseAligner._shifted_at(x, s, idx),
                                          PulseAligner._shift_signal(x, s)[idx])

    def test_elastic_terms_time_t_alone_at_the_incident_scale(self):
        inc, _, _, factors = _volt_pulses(0, 0)
        # T = 0.9 I in strain, delayed by 300 samples
        trs = PulseAligner._shift_signal(0.9 * inc * factors[0] / factors[1], 300)
        a = PulseAligner(5000.0, 1.0, strain_factors=factors)
        terms_at = a._timing_for(inc, trs, None)
        # absolute strain: T = 0.9 I reaches 5 % of I's peak ~6 samples later on the ramp
        assert abs(terms_at[0] - (-300)) <= 10
        # timed although T never reaches 0.9 of I's peak
        assert terms_at[1](-300, 0) == pytest.approx(0.0, abs=1.0)
        idx = PulseAligner._find_linear_region(inc, 0.35)
        assert -a._elastic_fitness((-300,), inc, trs, idx) > -a._elastic_fitness((-150,), inc, trs, idx)

    def test_elastic_without_timing_weights_is_the_old_blend(self):
        inc, _, _, _ = _volt_pulses(0, 0)
        trs = PulseAligner._shift_signal(inc, 40)
        idx = PulseAligner._find_linear_region(inc, 0.35)
        legacy = PulseAligner(5000.0, 1.0, weights=LEGACY_WEIGHTS)
        for s in (-40, -10, 25):
            t_shifted = PulseAligner._shift_signal(trs, s)
            expected = (0.5 * max(0.0, PulseAligner._elastic_ncc(inc, t_shifted, idx))
                        + 0.5 / (1.0 + PulseAligner._elastic_nrmse(inc, t_shifted, idx)))
            assert -legacy._elastic_fitness((s,), inc, trs, idx) == pytest.approx(expected)

    def test_search_is_integer_and_unpolished(self, monkeypatch):
        seen = {}
        real = PA.differential_evolution

        def _spy(*args, **kwargs):
            seen.update(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(PA, "differential_evolution", _spy)
        inc, trs, ref, factors = _volt_pulses(70, -40)
        a = PulseAligner(5000.0, 6.5, strain_factors=factors)
        a.align(inc, trs, ref, np.arange(12000.0), search_bounds_t=(-100, 0),
                search_bounds_r=(0, 100), seed=2)
        assert seen["polish"] is False and list(seen["integrality"]) == [True, True]
        assert seen["popsize"] == DE_POPSIZE
        a.align_elastic(inc, trs, np.arange(12000.0), search_bounds_t=(-100, 0), seed=2)
        assert seen["polish"] is False and list(seen["integrality"]) == [True]


class TestAlignEnsemble:
    """The two-pass seeded ensemble (R7, 2026-10-15)."""

    @staticmethod
    def _setup():
        inc, trs, ref, factors = _volt_pulses(700, -400)
        return PulseAligner(5000.0, 6.5, strain_factors=factors), inc, trs, ref, np.arange(len(inc), dtype=float)

    def test_the_choice_replays_with_one_seeded_search(self):
        a, inc, trs, ref, t = self._setup()
        e = a.align_ensemble(inc, trs, ref, t, (-1500, 0), (0, 1500), seed=1)
        assert not e.asks and not e.widened and len(e.passes) == 2
        p1, p2 = e.passes
        assert p1.seeds == (1, 2, 3, 4, 5) and p2.seeds == (6, 7, 8, 9, 10)
        assert p1.bounds_t[0] <= p2.bounds_t[0] <= p2.bounds_t[1] <= p1.bounds_t[1]
        assert (e.bounds_t, e.bounds_r) == (p2.bounds_t, p2.bounds_r) and e.seed in p2.seeds
        assert abs(e.shift_t + 700) <= 5 and abs(e.shift_r - 400) <= 5
        *_, st, sr = a.align(inc, trs, ref, t, search_bounds_t=e.bounds_t, search_bounds_r=e.bounds_r,
                             seed=e.seed)
        assert (st, sr) == e.shifts                      # the replay is exact
        assert e.to_dict()["passes"][1]["seeds"] == [6, 7, 8, 9, 10]

    def test_pass_two_box_is_floored_around_the_pass_one_median(self):
        a, inc, trs, ref, t = self._setup()
        e = a.align_ensemble(inc, trs, ref, t, (-1500, 0), (0, 1500), seed=1)
        p1, p2 = e.passes
        centre = int(round(p1.median[0]))
        assert p2.bounds_t == (centre - PA._PASS2_HALF_MIN, centre + PA._PASS2_HALF_MIN)

    def test_a_bound_hit_widens_once(self):
        a, inc, trs, ref, t = self._setup()
        # T's optimum (-700) lies outside (-600, 0); widened x2 about -300: (-900, 300)
        e = a.align_ensemble(inc, trs, ref, t, (-600, 0), (0, 1500), seed=1)
        assert e.widened and not e.asks and len(e.passes) == 3
        assert e.passes[1].bounds_t == (-900, 300)
        assert abs(e.shift_t + 700) <= 5

    def test_a_second_bound_hit_asks(self):
        a, inc, trs, ref, t = self._setup()
        e = a.align_ensemble(inc, trs, ref, t, (0, 400), (0, 1500), seed=1)
        assert e.widened and len(e.passes) == 2              # pass 1 twice, no pass 2
        assert [ask.key for ask in e.asks] == ["bounds"]
        assert "after widening once" in e.asks[0].message
        assert (e.bounds_t, e.bounds_r) == (e.passes[1].bounds_t, e.passes[1].bounds_r)

    def test_without_widening_the_first_bound_hit_asks(self):
        a, inc, trs, ref, t = self._setup()
        e = a.align_ensemble(inc, trs, ref, t, (-600, 0), (0, 1500), seed=1, widen=False)
        assert not e.widened and len(e.passes) == 1 and [ask.key for ask in e.asks] == ["bounds"]

    def test_pinned_bounds_and_the_replay_mode_run_one_search(self):
        a, inc, trs, ref, t = self._setup()
        pinned = a.align_ensemble(inc, trs, ref, t, (-700, -700), (400, 400), seed=4)
        assert pinned.shifts == (-700, 400) and pinned.seed == 4 and len(pinned.passes[0].seeds) == 1
        once = a.align_ensemble(inc, trs, ref, t, (-800, -600), (300, 500), seed=4, n_pass1=1, n_pass2=0)
        *_, st, sr = a.align(inc, trs, ref, t, search_bounds_t=(-800, -600), search_bounds_r=(300, 500), seed=4)
        assert once.shifts == (st, sr) and len(once.passes) == 1 and not once.asks

    def test_elastic_ensemble_searches_t_alone(self):
        inc, _, _, factors = _volt_pulses(0, 0)
        trs = PulseAligner._shift_signal(inc * factors[0] / factors[1], 300)
        a = PulseAligner(5000.0, 1.0, strain_factors=factors)
        e = a.align_ensemble(inc, trs, None, np.arange(len(inc), dtype=float), (-800, 200), seed=1)
        assert e.shift_r == 0 and e.bounds_r == (0, 0) and not e.asks
        assert abs(e.shift_t + 300) <= 5
        assert a.align_elastic(inc, trs, np.arange(len(inc), dtype=float), search_bounds_t=e.bounds_t,
                               seed=e.seed)[2] == e.shift_t


class TestMemberAgreement:
    """``SearchPass.agreement``: members within the tolerance of the chosen pair (run dashboard)."""

    def test_default_tolerance_is_20_samples(self):
        assert MEMBER_AGREEMENT_SAMPLES == 20

    def test_counts_members_within_the_tolerance_on_both_axes(self):
        p = SearchPass((0, 1000), (-1000, 0), (6, 7, 8, 9, 10),
                       ((500, -500), (520, -500), (521, -500), (500, -479), (500, -521)))
        assert p.agreement((500, -500)) == 2              # 520 is in, 521 / -479 / -521 are out
        assert p.agreement((500, -500), tolerance=21) == 5

    def test_a_pinned_axis_is_not_judged(self):
        elastic = SearchPass((0, 1000), (0, 0), (1, 2, 3), ((500, 0), (510, 0), (600, 0)))
        assert elastic.agreement((500, 99)) == 2


class TestProposeFrontThreshold:
    @pytest.mark.parametrize("rise_us, expected", [
        (None, 0.08), (0.0, 0.08), (10.0, 0.08),     # floor: the default
        (16.2, 0.08), (18.8, 0.0928), (28.4, 0.1402),
        (80.0, 0.2),                                 # cap
    ])
    def test_scales_with_rise_time(self, rise_us, expected):
        rise = None if rise_us is None else rise_us * 1e-6
        assert PulseAligner.propose_front_threshold(rise) == pytest.approx(expected, abs=5e-4)


class TestGeometricShifts:
    def test_formula(self):
        dt = 12.5e-9
        raw = {"incident": 27000, "transmitted": 60000, "reflected": 63000}
        t, r = geometric_shifts(
            raw, incident_gauge_distance=1.146, transmitted_gauge_distance=0.806,
            incident_wave_speed=4953.3, transmitted_wave_speed=4953.3, sampling_interval=dt)
        assert t == pytest.approx(33000 - (1.146 + 0.806) / 4953.3 / dt)
        assert r == pytest.approx(36000 - 2 * 1.146 / 4953.3 / dt)

    def test_bounds_are_centred_with_corpus_half_widths(self):
        dt = 12.5e-9
        bt, br = geometric_search_bounds((1000.4, -500.6), dt)
        assert bt == (1000 - 2200, 1000 + 2200)
        assert br == (-501 - 2800, -501 + 2800)
        assert GEOMETRIC_HALF_WIDTH_T_S == pytest.approx(27.5e-6)
        assert GEOMETRIC_HALF_WIDTH_R_S == pytest.approx(35e-6)


# ============================================================================
# _shift_signal
# ============================================================================

class TestShiftSignal:

    def test_positive_shift_pads_left(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = PulseAligner._shift_signal(x, 2)
        # Original [1,2,3,4,5] → padded [0,0,1,2,3,4,5] → trimmed to len 5 → [0,0,1,2,3]
        np.testing.assert_array_equal(out, [0.0, 0.0, 1.0, 2.0, 3.0])

    def test_negative_shift_pads_right(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = PulseAligner._shift_signal(x, -2)
        # [3,4,5] + [0,0] padding = [3,4,5,0,0]
        np.testing.assert_array_equal(out, [3.0, 4.0, 5.0, 0.0, 0.0])

    def test_zero_shift_returns_copy(self):
        x = np.array([1.0, 2.0, 3.0])
        out = PulseAligner._shift_signal(x, 0)
        np.testing.assert_array_equal(out, x)
        # Verify it's a copy — independent buffer
        out[0] = 99
        assert x[0] == 1.0

    def test_preserves_length(self):
        x = np.arange(100)
        for shift in (-30, -1, 0, 1, 50):
            assert len(PulseAligner._shift_signal(x, shift)) == len(x)

    def test_rounds_non_integer_shifts(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        # 1.5 rounds to 2 (banker's rounding) or 1 — either way an int
        out = PulseAligner._shift_signal(x, 1.4)
        # 1.4 rounds to 1 → pads left by 1
        np.testing.assert_array_equal(out, [0.0, 1.0, 2.0, 3.0, 4.0])


# ============================================================================
# apply_shifts — deterministic re-application of stored shifts
# ============================================================================

class TestApplyShifts:
    """The reproducible counterpart to align(): apply stored shifts, no search."""

    def test_matches_shift_signal_per_pulse(self):
        inc = np.arange(10.0)
        trs = np.arange(10.0, 20.0)
        ref = np.arange(20.0, 30.0)
        i, t, r = PulseAligner.apply_shifts(inc, trs, ref, shift_t=2, shift_r=-3)
        np.testing.assert_array_equal(i, inc)  # incident unchanged
        np.testing.assert_array_equal(t, PulseAligner._shift_signal(trs, 2))
        np.testing.assert_array_equal(r, PulseAligner._shift_signal(ref, -3))

    def test_incident_returned_is_a_copy(self):
        inc = np.arange(5.0)
        i, _, _ = PulseAligner.apply_shifts(inc, inc, inc, shift_t=0)
        i[0] = 99.0
        assert inc[0] == 0.0

    def test_reflected_none_returns_none(self):
        inc = np.arange(5.0)
        trs = np.arange(5.0, 10.0)
        i, t, r = PulseAligner.apply_shifts(inc, trs, None, shift_t=1)
        assert r is None
        np.testing.assert_array_equal(t, PulseAligner._shift_signal(trs, 1))

    def test_reproduces_align_output_given_its_shifts(self):
        # apply_shifts with align()'s returned shifts must equal align()'s pulses.
        rng = np.linspace(0, 2 * math.pi, 400)
        inc = -np.sin(rng) ** 2
        trs = np.roll(inc, 15)
        ref = -np.roll(inc, -10) * 0.5
        aligner = PulseAligner(bar_wave_speed=4953.3, specimen_height=6.5)
        _, t_al, r_al, shift_t, shift_r = aligner.align(
            inc, trs, ref, rng, search_bounds_t=(0, 40), search_bounds_r=(-40, 0)
        )
        _, t_ap, r_ap = PulseAligner.apply_shifts(inc, trs, ref, shift_t, shift_r)
        np.testing.assert_array_equal(t_ap, t_al)
        np.testing.assert_array_equal(r_ap, r_al)


# ============================================================================
# Fitness components — 3-pulse
# ============================================================================

class TestForceBalanceCoefficient:

    def test_perfect_balance_returns_one(self):
        # inc = trs - ref → front == back → FBC = 1.0
        n = 100
        inc = np.linspace(1.0, 5.0, n)
        trs = np.linspace(2.0, 7.0, n)
        ref = trs - inc  # ref so that trs - ref == inc
        idx = np.arange(n)
        fbc = PulseAligner._force_balance_coefficient(inc, trs, ref, idx)
        assert fbc == pytest.approx(1.0)

    def test_zero_signals_returns_zero(self):
        inc = np.zeros(50)
        trs = np.zeros(50)
        ref = np.zeros(50)
        idx = np.arange(50)
        fbc = PulseAligner._force_balance_coefficient(inc, trs, ref, idx)
        assert fbc == 0.0

    def test_returns_in_zero_one_range(self):
        rng = np.random.default_rng(0)
        inc = rng.normal(0, 1, 100)
        trs = rng.normal(0, 1, 100)
        ref = rng.normal(0, 1, 100)
        idx = np.arange(100)
        fbc = PulseAligner._force_balance_coefficient(inc, trs, ref, idx)
        assert 0.0 <= fbc <= 1.0


class TestConcordanceCorrelation:

    def test_perfect_match_returns_one(self):
        n = 100
        x = np.linspace(0.0, 1.0, n)
        # Build so inc[idx] == (trs - ref)[idx]
        inc = x
        trs = 2 * x
        ref = x  # trs - ref == x == inc
        idx = np.arange(n)
        ccc = PulseAligner._concordance_correlation(inc, trs, ref, idx)
        assert ccc == pytest.approx(1.0)

    def test_zero_std_returns_minus_one(self):
        inc = np.zeros(50)
        trs = np.zeros(50)
        ref = np.zeros(50)
        idx = np.arange(50)
        ccc = PulseAligner._concordance_correlation(inc, trs, ref, idx)
        assert ccc == -1.0


class TestStrainRateCV:

    def test_constant_signal_returns_zero(self):
        ref = np.ones(50) * 2.5
        idx = np.arange(50)
        cv = PulseAligner._strain_rate_cv(ref, idx)
        assert cv == pytest.approx(0.0)

    def test_zero_mean_returns_inf(self):
        ref = np.zeros(50)
        idx = np.arange(50)
        cv = PulseAligner._strain_rate_cv(ref, idx)
        assert cv == float("inf")


class TestNormalizedRMSE:

    def test_perfect_match_returns_zero(self):
        n = 100
        x = np.linspace(1.0, 2.0, n)
        inc = x
        # Build so that trs - ref == inc
        trs = 2 * x
        ref = x
        idx = np.arange(n)
        nrmse = PulseAligner._normalized_rmse(inc, trs, ref, idx)
        assert nrmse == pytest.approx(0.0)

    def test_zero_denominator_returns_inf(self):
        # trs - ref == 0 → mean(|trs-ref|) == 0
        inc = np.array([1.0, 2.0, 3.0])
        trs = np.array([0.0, 0.0, 0.0])
        ref = np.array([0.0, 0.0, 0.0])
        idx = np.arange(3)
        nrmse = PulseAligner._normalized_rmse(inc, trs, ref, idx)
        assert nrmse == float("inf")


# ============================================================================
# Fitness components — elastic (2-pulse)
# ============================================================================

class TestElasticNCC:

    def test_identical_pulses_return_one(self):
        n = 100
        x = np.linspace(0.0, 1.0, n)
        idx = np.arange(n)
        assert PulseAligner._elastic_ncc(x, x, idx) == pytest.approx(1.0)

    def test_zero_std_returns_zero(self):
        x = np.zeros(50)
        idx = np.arange(50)
        assert PulseAligner._elastic_ncc(x, x, idx) == 0.0


class TestElasticNRMSE:

    def test_identical_pulses_near_zero(self):
        n = 100
        x = np.linspace(1.0, 2.0, n)
        idx = np.arange(n)
        nrmse = PulseAligner._elastic_nrmse(x, x, idx)
        # After amplitude-scaling self → self, RMSE is 0
        assert nrmse == pytest.approx(0.0)

    def test_amplitude_normalised(self):
        # Same shape, different amplitude — NRMSE should still be ~0
        x = np.linspace(1.0, 2.0, 100)
        idx = np.arange(100)
        nrmse = PulseAligner._elastic_nrmse(x, 5.0 * x, idx)
        assert nrmse == pytest.approx(0.0, abs=1e-10)

    def test_zero_peak_returns_inf(self):
        x = np.zeros(50)
        y = np.linspace(0.0, 1.0, 50)
        idx = np.arange(50)
        # peak_x == 0 → infinite
        assert PulseAligner._elastic_nrmse(x, y, idx) == float("inf")


# ============================================================================
# align — 3-pulse happy path (slow; uses scipy DE)
# ============================================================================

class TestAlign:

    def _make_three_pulses(self, n=2000):
        """Build inc / trs / ref so that trs - ref ≈ inc on the linear region."""
        # Half-sine incident
        inc = np.zeros(n)
        body = -np.sin(np.linspace(0.0, np.pi, n // 2))
        inc[n // 4:n // 4 + len(body)] = body

        # Transmitted: identical shape, slight offset
        trs = np.copy(inc) * 0.8
        # Reflected: a small negative pulse so trs - ref ≈ inc
        ref = trs - inc  # by construction
        time = np.arange(n) * 1e-7
        return inc, trs, ref, time

    def test_align_runs_to_completion(self):
        inc, trs, ref, time = self._make_three_pulses()
        aligner = PulseAligner(
            bar_wave_speed=5000.0, specimen_height=6.0,
        )
        # Tight search bounds for speed (DE is slow on wide bounds)
        inc_a, trs_a, ref_a, shift_t, shift_r = aligner.align(
            inc, trs, ref, time,
            search_bounds_t=(-5, 5),
            search_bounds_r=(-5, 5),
        )
        # Original incident unchanged
        np.testing.assert_array_equal(inc_a, inc)
        # Shifts within bounds
        assert -5 <= shift_t <= 5
        assert -5 <= shift_r <= 5
        # Returned arrays have same length as inputs
        assert len(trs_a) == len(trs)
        assert len(ref_a) == len(ref)

    def test_align_rejects_mismatched_lengths(self):
        aligner = PulseAligner(bar_wave_speed=5000.0, specimen_height=6.0)
        with pytest.raises(ValueError, match="same length"):
            aligner.align(
                incident=np.zeros(100),
                transmitted=np.zeros(50),  # wrong length
                reflected=np.zeros(100),
                time_vector=np.zeros(100),
            )


# ============================================================================
# align_elastic — 2-pulse happy path
# ============================================================================

class TestAlignElastic:

    def _make_two_pulses(self, n=2000, shift=10):
        """Identical pulse shapes with transmitted shifted by ``shift``."""
        inc = np.zeros(n)
        body = -np.sin(np.linspace(0.0, np.pi, n // 2))
        inc[n // 4:n // 4 + len(body)] = body
        # Transmitted: same shape, shifted right by `shift` samples
        trs = PulseAligner._shift_signal(inc, shift)
        time = np.arange(n) * 1e-7
        return inc, trs, time

    def test_elastic_runs_to_completion(self):
        inc, trs, time = self._make_two_pulses(shift=10)
        aligner = PulseAligner(bar_wave_speed=5000.0, specimen_height=0.0)
        inc_a, trs_a, shift_t = aligner.align_elastic(
            inc, trs, time, search_bounds_t=(-20, 20),
        )
        # Original incident unchanged
        np.testing.assert_array_equal(inc_a, inc)
        # Recovered shift should be close to -10 (to undo the +10 shift)
        # The optimizer maximises shape similarity, so it should find the
        # negative of the introduced offset.
        assert -20 <= shift_t <= 20
        # We expect roughly -10 to undo the +10 forward shift
        assert abs(shift_t + 10) < 5

    def test_align_elastic_rejects_mismatched_lengths(self):
        aligner = PulseAligner(bar_wave_speed=5000.0, specimen_height=0.0)
        with pytest.raises(ValueError, match="same length"):
            aligner.align_elastic(
                incident=np.zeros(100),
                transmitted=np.zeros(50),
                time_vector=np.zeros(100),
            )


# ============================================================================
# compute_aligned_time
# ============================================================================

class TestComputeAlignedTime:

    def test_zero_at_front(self):
        # Pulse front at sample 50
        n = 200
        inc = np.zeros(n)
        inc[50:150] = np.linspace(0.0, -1.0, 100)  # ramp down to -1
        dt = 1e-7
        t, front_idx = PulseAligner.compute_aligned_time(inc, dt, front_thresh=0.08)
        # Front threshold = 0.08 × 1.0 = 0.08; |inc[i]| crosses 0.08 at
        # roughly index 58 (linear ramp 0 → 1 over 100 samples).
        assert front_idx > 0
        # t[front_idx] should be 0
        assert t[front_idx] == pytest.approx(0.0)
        # Times before front are negative
        assert t[0] < 0
        # Times after front are positive
        assert t[-1] > 0
        assert len(t) == n

    def test_default_front_thresh_matches_module_constant(self):
        # `front_thresh` used to default to a bare 0.08 literal that was
        # duplicated in the GUI page and the ontology.  The kwarg default
        # now resolves to the shared constant; calling with it explicitly
        # must be indistinguishable from omitting it.
        n = 200
        inc = np.zeros(n)
        inc[50:150] = np.linspace(0.0, -1.0, 100)
        dt = 1e-7

        t_default, idx_default = PulseAligner.compute_aligned_time(inc, dt)
        t_explicit, idx_explicit = PulseAligner.compute_aligned_time(
            inc, dt, front_thresh=DEFAULT_FRONT_THRESHOLD,
        )
        assert idx_default == idx_explicit
        assert np.array_equal(t_default, t_explicit)

    def test_higher_threshold_moves_t0_later_up_the_rise(self):
        # The knob's whole point: t=0 tracks where the rising edge
        # crosses the fraction of peak, so raising it must not move the
        # front earlier.
        n = 200
        inc = np.zeros(n)
        inc[50:150] = np.linspace(0.0, -1.0, 100)
        dt = 1e-7

        _, idx_low = PulseAligner.compute_aligned_time(inc, dt, front_thresh=0.02)
        _, idx_mid = PulseAligner.compute_aligned_time(inc, dt, front_thresh=0.08)
        _, idx_high = PulseAligner.compute_aligned_time(inc, dt, front_thresh=0.30)

        assert idx_low < idx_mid < idx_high
        # And the time axis shifts by exactly the index difference.
        assert (idx_high - idx_low) * dt == pytest.approx(
            abs(idx_high * dt - idx_low * dt)
        )

    def test_ignores_pre_pulse_noise_above_threshold(self):
        # The threshold is crossed many times on a noisy trace.  A lone
        # pre-pulse spike at 5% of peak must not capture t=0 when the
        # threshold is below it — searching backward from the peak finds
        # the rising edge that actually leads to the peak.
        n = 2000
        inc = np.zeros(n)
        inc[800:1200] = -np.sin(np.linspace(0.0, np.pi, 400))
        inc[200] = -0.05

        _, front_idx = PulseAligner.compute_aligned_time(
            inc, 1e-7, front_thresh=0.01,
        )
        # Foot of the real edge (starts at 800), not the spike at 200.
        assert 795 <= front_idx <= 815

    def test_front_index_monotonic_in_threshold_despite_noise(self):
        # Regression on the inverted-parameter behaviour: with a forward
        # scan, lowering the threshold could snap t=0 to unrelated noise
        # instead of moving it earlier along the rising edge.
        n = 2000
        inc = np.zeros(n)
        inc[800:1200] = -np.sin(np.linspace(0.0, np.pi, 400))
        inc[200] = -0.05

        indices = [
            PulseAligner.compute_aligned_time(inc, 1e-7, front_thresh=ft)[1]
            for ft in (0.01, 0.02, 0.08, 0.30)
        ]
        assert indices == sorted(indices)
        assert all(i > 700 for i in indices)

    def test_searches_backward_from_global_peak(self):
        # Two pulses in one buffer: the front belongs to the larger one.
        n = 3000
        inc = np.zeros(n)
        inc[400:600] = -0.3 * np.sin(np.linspace(0.0, np.pi, 200))
        inc[1800:2200] = -np.sin(np.linspace(0.0, np.pi, 400))

        _, front_idx = PulseAligner.compute_aligned_time(
            inc, 1e-7, front_thresh=0.08,
        )
        assert front_idx > 1800

    def test_front_index_zero_when_pulse_starts_above_threshold(self):
        # No sub-threshold sample before the peak — documented fallback.
        inc = -np.sin(np.linspace(0.4, np.pi, 100))
        _, front_idx = PulseAligner.compute_aligned_time(
            inc, 1e-7, front_thresh=0.01,
        )
        assert front_idx == 0

    def test_empty_signal_returns_empty_axis(self):
        t, front_idx = PulseAligner.compute_aligned_time(
            np.array([]), 1e-7,
        )
        assert t.size == 0
        assert front_idx == 0

    def test_all_zero_signal_does_not_raise(self):
        t, front_idx = PulseAligner.compute_aligned_time(
            np.zeros(100), 1e-7,
        )
        assert front_idx == 0
        assert len(t) == 100
