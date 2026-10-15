"""
Tests for :mod:`dynamat.mechanical.shpb.core.decision_rules`.

Synthetic pulses pin each decision's mechanism; the frozen
``DYNML-SS316-0040`` fixture (in the repository) and three data-tree
records (skipped when the tree is absent) pin the numbers the rules
gave in the 2026-10-14 validation on 95 operator-revised analyses
(variant P of that study: anchored windows, 25000-point segments at
threshold 0.01, v2 shifts).

Validates that:
- ``choose_windows`` decides on the anchored rung with geometry, falls
  to the no-geometry rung without it, and asks for windows when no rung
  finds three pulses in a possible order;
- ``choose_segment_points`` climbs while a lobe crowds an edge with no
  dropped energy, stops on dropped energy (keeping the previous rung),
  and notes a lobe still crowding the last rung;
- ``align_v2`` recovers known delays of T and R exactly, with zero
  estimator spread and timing RMS, and no asks;
- the verdicts of checks S, U, E keep their bands (300/600, 320/450,
  250/300 samples);
- ``pick_front_threshold`` takes the session mode (ties to the
  smallest), a given value over it, else 0.08 with an ask;
- the session deviation is leave-one-out, needs three tests, and asks
  beyond 1000/600 samples; the session data flags judge medians;
- raw lags and shifts round-trip across segmentations;
  ``gauge_conversion_factor`` is the calculator's own factor;
- regression: the SS316-0040 fixture gives windows I 32755-47523,
  T 73991-88759, R 69406-84174 and shifts (693, -2909); A356-0005,
  SS316A356-0028 (the one S ask of the 95) and SS316A356-0045 give
  their study values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.core import decision_rules as D
from dynamat.mechanical.shpb.core.pulse_alignment import DEFAULT_FRONT_THRESHOLD
from dynamat.mechanical.shpb.core.pulse_windows import PulseDetector
from dynamat.mechanical.shpb.core.stress_strain import StressStrainCalculator, gauge_conversion_factor

DT = 12.5e-9
C = 4953.321
D_INC = 1.2192
LAG = D_INC / C / DT                       # d_inc / c in samples
PP_18IN = D.striker_pulse_points(0.4572, C, DT)
PP_12IN = D.striker_pulse_points(0.3048, C, DT)
#: StrainGauge_SHPB_001 / _002 (and the service tests' synthetic catalog).
GAUGE = {"gauge_res": 120.0, "gauge_factor": 2.06, "cal_voltage": 2.0, "cal_resistance": 59950.0}
K_GAUGE = 0.0004848712101254039
FIXTURE_CSV = (Path(__file__).resolve().parents[3] / "fixtures" / "DYNML-SS316-0040" / "raw"
               / "DYNML_SS316_0040_SHPBTest_raw.csv")


def _trapezoid(n, start, length, rise, amplitude):
    x = np.zeros(n)
    x[start:start + rise] = np.linspace(0, 1, rise)
    x[start + rise:start + length - rise] = 1.0
    x[start + length - rise:start + length] = np.linspace(1, 0, rise)
    return amplitude * x


def _record(*, transmitted_at=None, rng_seed=0):
    """Incident + reflected on the incident bar, transmitted on the other, where the geometry puts them."""
    n = 130000
    start = 30000
    rng = np.random.default_rng(rng_seed)
    inc = (_trapezoid(n, start, PP_18IN, 1200, -1.0)
           + _trapezoid(n, start + int(round(2 * LAG)), PP_18IN, 1200, 0.45)
           + 0.002 * rng.standard_normal(n))
    t0 = start + int(round(LAG + 0.9144 / C / DT)) if transmitted_at is None else transmitted_at
    trs = _trapezoid(n, t0, PP_18IN, 1500, -0.5) + 0.002 * rng.standard_normal(n)
    return inc, trs


def _segments(inc, trs, windows, n_points=25000):
    signals = {"incident": inc, "transmitted": trs, "reflected": inc}
    out = {}
    for pulse, window in windows.items():
        polarity = "tensile" if pulse == "reflected" else "compressive"
        out[pulse] = PulseDetector(PP_18IN, polarity=polarity).segment(
            signals[pulse], window, n_points, polarity=polarity, thresh_ratio=0.01, sign_tolerance=0.0)
    return out


# ============================================================================
# Windows
# ============================================================================

class TestChooseWindows:
    def test_anchored_with_geometry(self):
        inc, trs = _record()
        decision = D.choose_windows(inc, trs, PP_18IN, lag_incident=LAG, lag_reflected=2 * LAG)
        assert decision.method == D.WINDOW_METHOD_ANCHORED and not decision.asks
        assert set(decision.windows) == {"incident", "transmitted", "reflected"}
        centres = {p: (s + e) / 2 for p, (s, e) in decision.windows.items()}
        assert abs(centres["incident"] - (30000 + PP_18IN / 2)) < 300
        assert abs(centres["reflected"] - centres["incident"] - 2 * LAG) < 300
        assert all(e - s == 2 * (PP_18IN // 2) for s, e in decision.windows.values())
        assert decision.parameters["lag_incident"] == LAG
        assert decision.evidence["rungs"][0]["problems"] == []

    def test_without_geometry_takes_the_second_rung(self):
        inc, trs = _record()
        with_geometry = D.choose_windows(inc, trs, PP_18IN, lag_incident=LAG, lag_reflected=2 * LAG)
        decision = D.choose_windows(inc, trs, PP_18IN)
        assert decision.method == D.WINDOW_METHOD_ANCHORED_NO_GEOMETRY
        assert decision.windows == with_geometry.windows

    def test_no_possible_order_asks_for_windows(self):
        n = 130000
        inc = (_trapezoid(n, 40000, PP_18IN, 1200, -1.0)
               + _trapezoid(n, 40000 + int(round(2 * LAG)), PP_18IN, 1200, 0.45))
        trs = _trapezoid(n, 15000, PP_18IN, 1500, -0.5)       # "transmitted" before the incident
        decision = D.choose_windows(inc, trs, PP_18IN, lag_incident=LAG, lag_reflected=2 * LAG)
        assert decision.method is None and decision.windows == {}
        assert [a.key for a in decision.asks] == ["windows"]
        assert [r["method"] for r in decision.evidence["rungs"]] == [
            D.WINDOW_METHOD_ANCHORED, D.WINDOW_METHOD_ANCHORED_NO_GEOMETRY, D.WINDOW_METHOD_DETECTOR]
        assert decision.to_dict()["asks"][0]["answer"] == D.ANSWERS["windows"]


# ============================================================================
# Segment length
# ============================================================================

class TestChooseSegmentPoints:
    @staticmethod
    def _measure(table):
        return lambda n: {"incident": (3000, 0.0), "transmitted": table[n]}

    def test_first_rung_that_clears_the_edges(self):
        decision = D.choose_segment_points(self._measure(
            {25000: (120, 0.0), 35000: (700, 0.0), 40000: (2000, 0.0)}))
        assert decision.segment_points == 35000 and not decision.notes
        assert [r["segment_points"] for r in decision.evidence["rungs"]] == [25000, 35000]

    def test_clear_at_the_default_stays(self):
        decision = D.choose_segment_points(self._measure({25000: (900, 0.0)}))
        assert decision.segment_points == 25000

    def test_dropped_energy_stops_the_climb(self):
        decision = D.choose_segment_points(self._measure(
            {25000: (120, 0.0), 35000: (100, 0.02), 40000: (2000, 0.0)}))
        assert decision.segment_points == 25000
        assert "drop" in decision.notes[0]
        first = D.choose_segment_points(self._measure({25000: (120, 0.01)}))
        assert first.segment_points == 25000 and not first.notes     # check 5 judges it

    def test_long_tail_is_a_descriptor(self):
        decision = D.choose_segment_points(self._measure(
            {25000: (10, 0.0), 35000: (100, 0.0), 40000: (300, 0.0)}))
        assert decision.segment_points == 40000
        assert "descriptor" in decision.notes[0]

    def test_containment_of_a_real_segment(self):
        inc, trs = _record()
        windows = D.choose_windows(inc, trs, PP_18IN, lag_incident=LAG, lag_reflected=2 * LAG).windows
        segment = _segments(inc, trs, windows)["incident"]
        margin, dropped = D.containment(inc, segment, 25000)
        assert margin >= D.LOBE_MARGIN_MIN and dropped < D.DROPPED_ENERGY_MAX
        front, back = D.lobe_bounds(segment.data)
        assert 0 < front < back < 25000


# ============================================================================
# Shifts
# ============================================================================

def _strain_pulses(delay_t: int, delay_r: int):
    """``I = T + R`` at zero shift (T follows I's toe, then plateaus), then T and R delayed."""
    n = 25000
    I = _trapezoid(n, 6000, 12000, 2000, 1.0e-3)
    T_true = np.minimum(I, 0.6e-3)
    R_true = I - T_true
    T = np.roll(T_true, delay_t)
    R = np.roll(R_true, delay_r)
    return I, T, R


class TestAlignV2:
    def test_recovers_known_delays(self):
        I, T, R = _strain_pulses(700, -400)
        decision = D.align_v2(I, T, R)
        assert decision.shifts == (-700, 400)
        assert decision.spread_t == 0 and decision.r_disagreement <= 5
        assert decision.timing_rms == pytest.approx(0.0, abs=1.0)
        assert decision.asks == () and decision.review == ()
        assert decision.t_over_i == pytest.approx(0.6)
        lo, hi = decision.search_t
        assert lo <= decision.shift_t <= hi
        lo, hi = decision.search_r
        assert lo <= decision.shift_r <= hi
        assert decision.to_dict()["rules"] == D.RULES_VERSION

    def test_equilibrium_timing_is_zero_at_the_answer(self):
        I, T, R = _strain_pulses(300, 200)
        assert D.equilibrium_timing(I, T, R, -300, -200) == pytest.approx(0.0, abs=0.5)
        assert D.equilibrium_timing(I, T, R, -300, 300) > 100
        assert D.equilibrium_timing(I, np.zeros_like(T), np.zeros_like(R), 0, 0) == float("inf")

    def test_t_estimate_is_the_t_half_of_align_v2(self):
        I, T, R = _strain_pulses(700, -400)
        shift, candidates = D.t_estimate(I, T)
        decision = D.align_v2(I, T, R)
        assert shift == decision.shift_t == -700
        assert candidates == decision.t_candidates

    def test_equilibrium_timing_object_matches_the_function(self):
        I, T, R = _strain_pulses(300, 200)
        timing = D.EquilibriumTiming(I, T, R)
        for pair in ((-300, -200), (-300, 300), (0, 0), (-250, -180)):
            assert timing(*pair) == D.equilibrium_timing(I, T, R, *pair)
        assert D.EquilibriumTiming(np.zeros_like(I), T, R)(0, 0) == float("inf")

    def test_low_transmission_is_noted(self):
        I = _trapezoid(25000, 6000, 12000, 2000, 1.0e-3)
        T = np.minimum(I, 0.3e-3)
        decision = D.align_v2(I, T, I - T)
        assert any("T/I" in note for note in decision.review)

    def test_to_positive_strain(self):
        I, T, R = D.to_positive_strain(np.array([-1.0]), np.array([-2.0]), np.array([3.0]), 0.5, 0.25)
        assert (I[0], T[0], R[0]) == (0.5, 0.5, 1.5)


def _decision(spread_t=0, r_disagreement=0) -> D.AlignmentDecision:
    return D.AlignmentDecision(
        shift_t=0, shift_r=0, t_candidates={}, r_l2=0, onset_guess=(0, 0), rescued=False,
        timing_rms=0.0, spread_t=spread_t, r_disagreement=r_disagreement, t_over_i=0.8,
        search_t=(-1, 1), search_r=(-1, 1))


class TestVerdicts:
    @pytest.mark.parametrize("spread, disagreement, status", [
        (250, 300, "pass"), (251, 0, "fail"), (0, 301, "fail"),
    ])
    def test_spread(self, spread, disagreement, status):
        assert D.spread_verdict(_decision(spread, disagreement)).status == status

    @pytest.mark.parametrize("given, status", [
        ((300, 0), "pass"), ((0, -301), "warn"), ((600, 0), "warn"), ((601, 0), "fail"),
    ])
    def test_user_shift(self, given, status):
        verdict = D.user_shift_verdict(given, (0, 0))
        assert verdict.status == status and verdict.value == max(abs(v) for v in given)

    @pytest.mark.parametrize("rms, status", [
        (320.0, "pass"), (320.5, "warn"), (450.0, "warn"), (451.0, "fail"), (float("inf"), "fail"),
    ])
    def test_equilibrium_timing(self, rms, status):
        assert D.equilibrium_timing_verdict(rms).status == status


# ============================================================================
# t = 0
# ============================================================================

class TestFrontThreshold:
    def test_session_mode_ties_to_the_smallest(self):
        decision = D.pick_front_threshold([0.10, 0.12, 0.12, 0.10, 0.08])
        assert decision.value == 0.10 and decision.rule == "session mode of 5" and not decision.asks

    def test_given_wins(self):
        decision = D.pick_front_threshold([0.10, 0.10], given=0.05)
        assert decision.value == 0.05 and decision.rule == "given" and not decision.review
        assert D.pick_front_threshold([], given=0.2).review

    def test_no_session_uses_the_default_and_asks(self):
        decision = D.pick_front_threshold(None)
        assert decision.value == DEFAULT_FRONT_THRESHOLD == 0.08
        assert [a.key for a in decision.asks] == ["front_threshold"]


# ============================================================================
# Session
# ============================================================================

class TestSession:
    def test_needs_three_tests(self):
        decision = D.session_deviation((100, 100), [(0, 0)])
        assert decision.deviation is None and D.session_verdict(decision).status == "n/a"

    @pytest.mark.parametrize("lags, status", [
        ((40100, 39100), "pass"), ((40500, 39000), "warn"), ((41200, 39000), "fail"), ((40000, 39700), "fail"),
    ])
    def test_bands(self, lags, status):
        peers = [(40000, 39000), (40050, 39020), (39950, 38980)]
        decision = D.session_deviation(lags, peers)
        assert D.session_verdict(decision).status == status
        assert bool(decision.asks) == (status == "fail")

    def test_leave_one_out(self):
        lags = {"a": (40000, 39000), "b": (40010, 39010), "c": (42000, 39000), "d": (40020, 39005)}
        out = D.session_deviations(lags)
        assert [k for k, v in out.items() if v.asks] == ["c"]
        assert out["c"].median == (40010.0, 39005.0)

    def test_data_flags(self):
        assert D.session_wave_speed_flag([4490, 4500, 4510]).status == "fail"
        assert D.session_wave_speed_flag([4900, 4950, None]).status == "n/a"
        assert D.session_wave_speed_flag([4900, 4950, 5000]).status == "pass"
        flag = D.session_gauge_distance_flag([1.25, 1.26, 1.24], 0.9144)
        assert flag.status == "fail" and flag.value == pytest.approx(1.25 / 0.9144 - 1, abs=1e-3)
        assert D.session_gauge_distance_flag([0.91, 0.92, 0.915], 0.9144).status == "pass"


# ============================================================================
# Conventions
# ============================================================================

def test_raw_lags_round_trip():
    starts_a = {"incident": 27648, "transmitted": 69087, "reflected": 63782}
    starts_b = {"incident": 27000, "transmitted": 69500, "reflected": 63000}
    lags = D.raw_lags(starts_a, 693, -2909)
    assert lags == (40746, 39043)
    shifts_b = D.shifts_from_raw_lags(starts_b, *lags)
    assert D.raw_lags(starts_b, *shifts_b) == lags


def test_pulse_points_and_gauge_factor():
    assert (PP_12IN, PP_18IN) == (9846, 14768)
    assert gauge_conversion_factor(GAUGE) == pytest.approx(K_GAUGE, rel=1e-12)
    volts = np.array([1.0, -2.0])
    np.testing.assert_allclose(StressStrainCalculator.voltage_to_strain(None, volts, GAUGE), volts * K_GAUGE)


# ============================================================================
# Regression on the 2026-10-14 study (variant P)
# ============================================================================

def _analyse(csv: Path, striker_length: float):
    frame = pd.read_csv(csv)
    inc, trs = frame["incident"].to_numpy(float), frame["transmitted"].to_numpy(float)
    pp = D.striker_pulse_points(striker_length, C, DT)
    detection = D.choose_windows(inc, trs, pp, lag_incident=LAG, lag_reflected=2 * LAG)
    segments = _segments(inc, trs, detection.windows)
    I, T, R = D.to_positive_strain(segments["incident"].data, segments["transmitted"].data,
                                   segments["reflected"].data, K_GAUGE, K_GAUGE)
    return detection, D.align_v2(I, T, R)


def test_fixture_ss316_0040_reproduces_the_study():
    detection, alignment = _analyse(FIXTURE_CSV, 0.4572)
    assert detection.method == D.WINDOW_METHOD_ANCHORED
    assert detection.windows == {"incident": (32755, 47523), "transmitted": (73991, 88759),
                                 "reflected": (69406, 84174)}
    assert alignment.shifts == (693, -2909)
    assert alignment.t_candidates == {"cross0.05": 590, "toe0.1": 693, "toe0.15": 777}
    assert alignment.r_l2 == -2953 and alignment.asks == ()


def _live_csv(specimen: str) -> Path:
    from dynamat.config import Config

    return Config.SPECIMENS_DIR / specimen / "raw" / f"{specimen.replace('-', '_')}_SHPBTest_raw.csv"


@pytest.mark.parametrize("specimen, striker, windows, shifts, asks", [
    ("DYNML-A356-0005", 0.3048,      # the ontology's default detection finds no window here
     {"incident": (33302, 43148), "transmitted": (75094, 84940), "reflected": (72680, 82526)},
     (765, -366), []),
    ("DYNML-SS316A356-0028", 0.4572,  # R timing vs amplitude 988 apart: the one S ask of the 95
     {"incident": (32588, 47356), "transmitted": (75325, 90093), "reflected": (71024, 85792)},
     (2600, -1929), ["S"]),
    ("DYNML-SS316A356-0045", 0.3048,  # session 2025-11-12 (incident geometry suspect)
     {"incident": (32727, 42573), "transmitted": (69990, 79836), "reflected": (75178, 85024)},
     (1192, -888), []),
])
def test_data_tree_records_reproduce_the_study(specimen, striker, windows, shifts, asks):
    csv = _live_csv(specimen)
    if not csv.exists():
        pytest.skip("user data tree not present")
    detection, alignment = _analyse(csv, striker)
    assert detection.windows == windows
    assert alignment.shifts == shifts
    assert [a.key for a in alignment.asks] == asks
