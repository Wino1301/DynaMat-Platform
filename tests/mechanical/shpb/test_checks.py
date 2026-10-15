"""
Tests for :mod:`dynamat.mechanical.shpb.checks`.

A synthetic SHPB record (trapezoid pulses placed where the bar geometry
puts them, 12.5 ns sampling) passes every check; each failure the
corpus showed is then injected one at a time and must be the check that
fails: a wrong catalog gauge distance (StrainGauge_SHPB_002), a late
reflected pulse (SS316A356-0045..0050), a wrong striker label
(SS316A356-0058/59/61, 0063/64/66), a shift on its bound, a window
that does not replay.  Diagnostics: JSON + PNG per test, batch HTML
with failures first.

Validates that:
- the clean record passes checks 1-7 and 9 (8 does not fail);
- each injected defect fails its own check, with the value that shows
  it (the implied gauge distance, the wave speed, the width ratio);
- hand-set windows / shifts make checks 1, 7 and 8 ``n/a``;
- the Stage-4 bands map Pass / Acceptable / Failed to pass / warn / fail;
- ``write_diagnostics`` and ``write_batch_report`` write their files,
  failures listed first;
- an elastic bar-on-bar record (two pulses) measures the bar wave speed
  incident -> transmitted (check 2), judges the transmitted shift only
  (7), repeats the 1-D elastic search (8) and the transmission
  coefficient band (9); a wrong gauge distance fails 2 and 3; its
  diagnostics plot draws the 1-D score curve.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dynamat.mechanical.shpb.checks import (
    CheckInputs,
    DetectionReplay,
    run_checks,
    write_batch_report,
    write_diagnostics,
)
from dynamat.mechanical.shpb.core.pulse_alignment import geometric_shifts
from dynamat.mechanical.shpb.core.pulse_windows import PulseDetector

DT = 12.5e-9
C = 4953.3
D_INC, D_TRS = 1.146, 0.806
STRIKER = 0.4572
PULSE = int(round(2 * STRIKER / C / DT))          # 14768 samples
INC_START = 30000
N_SEG = 25000


def _trapezoid(n, start, length, rise, amplitude):
    x = np.zeros(n)
    x[start:start + rise] = np.linspace(0, 1, rise)
    x[start + rise:start + length - rise] = 1.0
    x[start + length - rise:start + length] = np.linspace(1, 0, rise)
    return amplitude * x


def _record(*, reflected_delay=0, rng_seed=0):
    """The raw channels of a clean record: in equilibrium at the geometric shifts.

    The transmitted pulse rises as fast as the incident (1200 samples), so
    T + R follows I's rise once aligned: the alignment's toe and timing
    terms (2026-10-15) then agree on the geometric pair.  With a slower T
    rise (1500, as before) no pair matches I's rise, the fitness is a flat
    ridge and seeded runs land up to 21 samples apart on it.
    """
    n = 130000
    lag_r = int(round(2 * D_INC / C / DT)) + reflected_delay
    lag_t = int(round((D_INC + D_TRS) / C / DT))
    rng = np.random.default_rng(rng_seed)
    inc_channel = (_trapezoid(n, INC_START, PULSE, 1200, -1.0)
                   + _trapezoid(n, INC_START + lag_r, PULSE, 1200, 0.45)
                   + 0.002 * rng.standard_normal(n))
    trs_channel = _trapezoid(n, INC_START + lag_t, PULSE, 1200, -0.5) + 0.002 * rng.standard_normal(n)
    return inc_channel, trs_channel


def _inputs(**overrides) -> CheckInputs:
    reflected_delay = overrides.pop("reflected_delay", 0)
    inc_channel, trs_channel = _record(reflected_delay=reflected_delay)
    polarity = {"incident": "compressive", "transmitted": "compressive", "reflected": "tensile"}
    signals = {"incident": inc_channel, "transmitted": trs_channel, "reflected": inc_channel}
    bounds = {"incident": (10000, 50000), "transmitted": (50000, 90000), "reflected": (55000, 100000)}
    detection, windows, segments = {}, {}, {}
    for pulse in signals:
        replay = DetectionReplay(pulse_points=PULSE, k_trials=(6000.0, 4000.0, 2000.0),
                                 polarity=polarity[pulse], lower_bound=bounds[pulse][0],
                                 upper_bound=bounds[pulse][1])
        detector = PulseDetector(PULSE, replay.k_trials, polarity[pulse])
        windows[pulse] = detector.find_window(signals[pulse], *bounds[pulse])
        detection[pulse] = replay
        segments[pulse] = detector.segment(signals[pulse], windows[pulse], N_SEG, polarity=polarity[pulse])
    shift_t, shift_r = (int(round(v)) for v in geometric_shifts(
        {p: s.raw_start for p, s in segments.items()},
        incident_gauge_distance=D_INC, transmitted_gauge_distance=D_TRS,
        incident_wave_speed=C, transmitted_wave_speed=C, sampling_interval=DT))
    base = CheckInputs(
        test_id="SYN_0001_SHPBTest", incident_signal=inc_channel, transmitted_signal=trs_channel,
        sampling_interval=DT, windows=windows, polarity=polarity, segment_points=N_SEG,
        segment_threshold=0.01, sign_tolerance=0.0, shifts=(shift_t, shift_r),
        bounds_t=(shift_t - 200, shift_t + 200), bounds_r=(shift_r - 200, shift_r + 200),
        stored_windows=dict(windows), detection=detection,
        incident_gauge_distance=D_INC, transmitted_gauge_distance=D_TRS,
        incident_wave_speed=C, transmitted_wave_speed=C, striker_length=STRIKER, striker_wave_speed=C,
        equilibrium={"FBC_Plateau": 0.95, "CCC": 0.97, "NRMSE": 0.08, "SRCV": 0.1},
        run_search=False,
    )
    return replace(base, **overrides)


def _status(report):
    return {r.number: r.status for r in report.results}


@pytest.fixture(scope="module")
def clean_report():
    return run_checks(_inputs())


class TestCleanRecord:
    def test_every_check_passes(self, clean_report):
        status = _status(clean_report)
        assert {n: status[n] for n in (1, 2, 3, 4, 5, 6, 7, 9)} == {
            1: "pass", 2: "pass", 3: "pass", 4: "pass", 5: "pass", 6: "pass", 7: "pass", 9: "pass"}
        assert status[8] == "n/a"                        # run_search=False

    def test_values(self, clean_report):
        by = {r.number: r for r in clean_report.results}
        assert by[2].value == pytest.approx(C, rel=0.02)
        assert abs(by[3].value) < 300
        assert 0.85 <= by[4].value <= 1.05
        assert by[6].value >= 200

    def test_seeded_search_is_stable(self):
        report = run_checks(_inputs(run_search=True))
        result = next(r for r in report.results if r.number == 8)
        assert result.status in ("pass", "warn")
        assert result.value <= 10
        assert "score_map" in report.context


class TestInjectedDefects:
    def test_wrong_catalog_gauge_distance_fails_the_lag(self):
        report = run_checks(_inputs(transmitted_gauge_distance=0.5))
        result = next(r for r in report.results if r.number == 3)
        assert result.status == "fail"
        assert report.context["geometry"]["implied_transmitted_distance"] == pytest.approx(D_TRS, abs=0.02)

    def test_late_reflected_pulse_fails_the_wave_speed(self):
        report = run_checks(_inputs(reflected_delay=3900))
        result = next(r for r in report.results if r.number == 2)
        assert result.status == "fail"
        assert result.value < 4750

    def test_wrong_striker_label_fails_the_duration(self):
        report = run_checks(_inputs(striker_length=0.3048))
        result = next(r for r in report.results if r.number == 4)
        assert result.status == "fail"
        assert result.value > 1.05

    def test_shift_on_its_bound_fails(self):
        inputs = _inputs()
        st, sr = inputs.shifts
        report = run_checks(replace(inputs, bounds_t=(st - 200, st)))
        assert _status(report)[7] == "fail"

    def test_window_that_does_not_replay_fails(self):
        inputs = _inputs()
        stored = dict(inputs.stored_windows)
        s, e = stored["incident"]
        stored["incident"] = (s + 50, e + 50)
        report = run_checks(replace(inputs, stored_windows=stored))
        result = next(r for r in report.results if r.number == 1)
        assert result.status == "fail" and result.value == 50

    def test_short_segment_fails_containment(self):
        report = run_checks(_inputs(segment_points=15500))
        assert _status(report)[5] == "fail"


class TestHandSetChoices:
    def test_user_windows_and_shifts_are_not_judged_as_searched(self):
        report = run_checks(_inputs(window_source="User", shift_source="User", run_search=True))
        status = _status(report)
        assert status[1] == status[7] == status[8] == "n/a"
        assert "score_map" in report.context            # still mapped for the plot


class TestEquilibriumBands:
    @pytest.mark.parametrize("values, expected", [
        ({"FBC_Plateau": 0.95, "CCC": 0.97, "NRMSE": 0.08, "SRCV": 0.1}, "pass"),
        ({"FBC_Plateau": 0.87, "CCC": 0.97, "NRMSE": 0.08, "SRCV": 0.1}, "warn"),
        ({"FBC_Plateau": 0.95, "CCC": 0.5, "NRMSE": 0.08, "SRCV": 0.1}, "fail"),
        ({}, "n/a"),
    ])
    def test_bands(self, values, expected):
        report = run_checks(_inputs(equilibrium=values))
        assert _status(report)[9] == expected


class TestDiagnostics:
    def test_json_and_png_written(self, clean_report, tmp_path):
        paths = write_diagnostics(clean_report, tmp_path)
        assert paths["png"].stat().st_size > 10_000
        assert '"status": "pass"' in paths["json"].read_text(encoding="utf-8")

    def test_batch_report_lists_failures_first(self, clean_report, tmp_path):
        failing = run_checks(_inputs(test_id="ZZZ_FAILING", striker_length=0.3048))
        out = write_batch_report([clean_report, failing], tmp_path / "index.html",
                                 images={"ZZZ_FAILING": "zzz.png"})
        text = out.read_text(encoding="utf-8")
        assert text.index("ZZZ_FAILING") < text.index("SYN_0001_SHPBTest")
        assert "1 fail" in text and "zzz.png" in text


# ============================================================================
# Elastic bar-on-bar tests
# ============================================================================

def _elastic_inputs(**overrides) -> CheckInputs:
    """Incident and transmitted pulses only, the transmitted where both gauge distances put it."""
    n = 130000
    lag_t = int(round((D_INC + D_TRS) / C / DT))
    rng = np.random.default_rng(1)
    inc_channel = _trapezoid(n, INC_START, PULSE, 1200, -1.0) + 0.002 * rng.standard_normal(n)
    trs_channel = _trapezoid(n, INC_START + lag_t, PULSE, 1200, -0.98) + 0.002 * rng.standard_normal(n)
    signals = {"incident": inc_channel, "transmitted": trs_channel}
    bounds = {"incident": (10000, 50000), "transmitted": (50000, 90000)}
    windows, segments = {}, {}
    for pulse, signal in signals.items():
        detector = PulseDetector(PULSE, (6000.0, 4000.0, 2000.0), "compressive")
        windows[pulse] = detector.find_window(signal, *bounds[pulse])
        segments[pulse] = detector.segment(signal, windows[pulse], N_SEG, polarity="compressive")
    shift_t, shift_r = geometric_shifts(
        {p: s.raw_start for p, s in segments.items()},
        incident_gauge_distance=D_INC, transmitted_gauge_distance=D_TRS,
        incident_wave_speed=C, transmitted_wave_speed=C, sampling_interval=DT)
    assert shift_r == 0.0                       # no reflected start: no reflected shift
    shift_t = int(round(shift_t))
    base = CheckInputs(
        test_id="ELASTIC_SHPB_20260411_0001", incident_signal=inc_channel, transmitted_signal=trs_channel,
        sampling_interval=DT, windows=windows,
        polarity={"incident": "compressive", "transmitted": "compressive"},
        segment_points=N_SEG, segment_threshold=0.01, sign_tolerance=0.0, shifts=(shift_t, 0),
        bounds_t=(shift_t - 200, shift_t + 200), bounds_r=(-100, 100),
        incident_gauge_distance=D_INC, transmitted_gauge_distance=D_TRS,
        incident_wave_speed=C, transmitted_wave_speed=C, striker_length=STRIKER, striker_wave_speed=C,
        equilibrium={"TC": 0.98}, run_search=False, is_elastic=True,
    )
    return replace(base, **overrides)


@pytest.fixture(scope="module")
def elastic_report():
    return run_checks(_elastic_inputs())


class TestElastic:
    def test_clean_record(self, elastic_report):
        status = _status(elastic_report)
        assert {n: status[n] for n in (2, 3, 4, 5, 6, 7, 9)} == {
            2: "pass", 3: "pass", 4: "pass", 5: "pass", 6: "pass", 7: "pass", 9: "pass"}
        assert status[1] == "n/a" and status[8] == "n/a"   # no stored windows; search skipped
        by = {r.number: r for r in elastic_report.results}
        assert "transmitted" in by[2].title and by[2].value == pytest.approx(C, rel=0.02)
        assert by[9].key == "transmission_coefficient" and by[9].value == pytest.approx(0.98)

    def test_reflected_bounds_are_not_judged(self):
        # The reflected shift sits on its (meaningless) bound: an elastic test ignores it.
        report = run_checks(_elastic_inputs(bounds_r=(0, 100)))
        assert _status(report)[7] == "pass"

    def test_transmitted_shift_on_its_bound_fails(self):
        inputs = _elastic_inputs()
        report = run_checks(replace(inputs, bounds_t=(inputs.shifts[0], inputs.shifts[0] + 400)))
        assert _status(report)[7] == "fail"

    def test_wrong_gauge_distance_fails_the_speed_and_the_lag(self):
        status = _status(run_checks(_elastic_inputs(transmitted_gauge_distance=0.5)))
        assert status[2] == "fail" and status[3] == "fail"

    @pytest.mark.parametrize("tc, expected", [(0.98, "pass"), (1.07, "warn"), (0.8, "fail")])
    def test_transmission_coefficient_band(self, tc, expected):
        assert _status(run_checks(_elastic_inputs(equilibrium={"TC": tc})))[9] == expected

    def test_elastic_search_is_stable_and_plotted(self, tmp_path):
        report = run_checks(_elastic_inputs(run_search=True))
        result = next(r for r in report.results if r.number == 8)
        assert result.status in ("pass", "warn") and result.value <= 10
        assert len(report.facts["seeded_runs"]) == 3 and set(report.facts["basin_width"]) == {"T"}
        assert "r" not in report.context["score_map"]      # one curve over T
        paths = write_diagnostics(report, tmp_path)
        assert paths["png"].stat().st_size > 10_000
