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
- the clean record passes every check (1-12; the shift replay of check 1
  runs with the search checks);
- each injected defect fails its own check, with the value that shows
  it (the implied gauge distance, the wave speed, the width ratio, a
  shift that does not replay, a hand-set shift far from the v2
  estimate, a window on another wave);
- hand-set windows / shifts make check 1 ``n/a`` and check 7 judge U;
- the Stage-4 bands are a test descriptor: Pass / Acceptable / Failed map
  to pass / warn / warn (never a failure on a specimen test);
- ``write_diagnostics`` and ``write_batch_report`` write their files,
  failures listed first;
- an elastic bar-on-bar record (two pulses) measures the bar wave speed
  incident -> transmitted (check 2), replays its one shift (1), leaves 7
  and 8 ``n/a`` (three-pulse rules) and judges the transmission
  coefficient band (9, which can fail); a wrong gauge distance fails 2
  and 3; its diagnostics plot draws the 1-D score curve;
- check 2's band is -4.0 % / +3.1 % of the incident bar material's wave
  speed (the fixed C350 band 4750-5100 m/s without one): a measured speed
  above 5100 m/s passes on a faster bar material (ST4140, 5079 m/s) and
  fails on C350;
- check 12 warns on a loading slope stiffer than the material's
  ``dyn:hasElasticModulus`` by more than ``E_REFERENCE_TOLERANCE``, notes a
  far softer one without flagging it, is ``n/a`` without a slope or a
  reference; ``elastic_slope`` reads the slope off the state's 1-wave curve
  (the 10-40 % fit) and the reference through the material.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dynamat.mechanical.shpb.checks import (
    E_REFERENCE_TOLERANCE,
    FRONT_THRESHOLD_CANDIDATES,
    TOE_STRAIN_FLAG,
    TOE_STRESS_FRACTION,
    CheckInputs,
    DetectionReplay,
    elastic_slope,
    elastic_slope_verdict,
    run_checks,
    toe_strain,
    write_batch_report,
    write_diagnostics,
)
from dynamat.mechanical.shpb.core.pulse_alignment import PulseAligner, geometric_shifts
from dynamat.mechanical.shpb.core.pulse_windows import PulseDetector

DT = 12.5e-9
C = 4953.3
D_INC, D_TRS = 1.146, 0.806
STRIKER = 0.4572
PULSE = int(round(2 * STRIKER / C / DT))          # 14768 samples
HEIGHT = 6.5e-3                                   # specimen height (m)
FACTORS = (1e-3, 1e-3)                            # volts-to-strain: a 1 V incident is 1e-3 strain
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
    bounds_t, bounds_r = (shift_t - 200, shift_t + 200), (shift_r - 200, shift_r + 200)
    # The shifts a seeded search finds on that box (seed 1), as a searched record stores them.
    *_, shift_t, shift_r = PulseAligner(C, 1.0, strain_factors=FACTORS).align(
        segments["incident"].data, segments["transmitted"].data, segments["reflected"].data,
        np.arange(N_SEG, dtype=float), search_bounds_t=bounds_t, search_bounds_r=bounds_r, seed=1)
    base = CheckInputs(
        test_id="SYN_0001_SHPBTest", incident_signal=inc_channel, transmitted_signal=trs_channel,
        sampling_interval=DT, windows=windows, polarity=polarity, segment_points=N_SEG,
        segment_threshold=0.01, sign_tolerance=0.0, shifts=(shift_t, shift_r),
        bounds_t=bounds_t, bounds_r=bounds_r, strain_factors=FACTORS, specimen_height=HEIGHT,
        stored_windows=dict(windows), detection=detection,
        incident_gauge_distance=D_INC, transmitted_gauge_distance=D_TRS,
        incident_wave_speed=C, transmitted_wave_speed=C, striker_length=STRIKER, striker_wave_speed=C,
        equilibrium={"FBC_Plateau": 0.95, "CCC": 0.97, "NRMSE": 0.08, "SRCV": 0.1},
        run_search=False,
        loading_modulus_gpa=70.0, reference_modulus_gpa=71.7, yield_mpa=520.0,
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
        assert status == {n: "pass" for n in range(1, 13)}, \
            {r.number: (r.status, r.detail) for r in clean_report.results if r.status != "pass"}
        by = {r.number: r for r in clean_report.results}
        assert by[7].key == "S" and by[8].key == "E"         # searched shifts: the v2 estimators agree
        assert "replay skipped" in by[1].detail             # run_search=False

    def test_values(self, clean_report):
        by = {r.number: r for r in clean_report.results}
        assert by[2].value == pytest.approx(C, rel=0.02)
        assert abs(by[3].value) < 300
        assert 0.85 <= by[4].value <= 1.05
        assert by[6].value >= 200
        assert by[8].value <= 320
        assert "rules_v2" in clean_report.facts and "anchored_windows" in clean_report.facts

    def test_the_stored_search_replays(self):
        report = run_checks(_inputs(run_search=True))
        result = next(r for r in report.results if r.number == 1)
        assert result.status == "pass" and result.value == 0
        assert tuple(report.facts["shift_replay"]) == _inputs().shifts
        assert "score_map" in report.context

    def test_the_search_is_reported_when_passed(self):
        search = {"shifts": [1, 2], "passes": [{"spread": [0.0, 1.5]}]}
        assert run_checks(_inputs(search=search)).facts["alignment_search"] == search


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

    def test_the_wave_speed_band_follows_the_bar_material(self):
        by = {r.number: r for r in run_checks(_inputs(incident_wave_speed=5300.0)).results}
        assert by[2].status == "fail"                  # ~4953 m/s measured, below 5300 x 0.96
        assert by[2].limits.startswith("5088-5464 m/s")

    def test_without_a_bar_wave_speed_the_corpus_band_applies(self):
        by = {r.number: r for r in run_checks(_inputs(incident_wave_speed=None)).results}
        assert by[2].status == "pass" and by[2].limits.startswith("4750-5100 m/s")

    def test_wrong_striker_label_fails_the_duration(self):
        report = run_checks(_inputs(striker_length=0.3048))
        result = next(r for r in report.results if r.number == 4)
        assert result.status == "fail"
        assert result.value > 1.05

    def test_a_stored_shift_that_does_not_replay_fails(self):
        inputs = _inputs(run_search=True)
        st, sr = inputs.shifts
        report = run_checks(replace(inputs, shifts=(st + 5, sr)))
        result = next(r for r in report.results if r.number == 1)
        assert result.status == "fail" and result.value == 5

    def test_a_hand_set_shift_far_from_the_estimate_fails_u(self):
        inputs = _inputs(shift_source="User")
        st, sr = inputs.shifts
        result = next(r for r in run_checks(replace(inputs, shifts=(st + 700, sr))).results if r.number == 7)
        assert (result.key, result.status) == ("U", "fail") and result.value >= 600

    def test_a_reflected_shift_off_the_rise_fails_e(self):
        inputs = _inputs()
        st, sr = inputs.shifts
        warned = next(r for r in run_checks(replace(inputs, shifts=(st, sr + 800))).results if r.number == 8)
        assert warned.status == "warn" and 320 < warned.value <= 450
        result = next(r for r in run_checks(replace(inputs, shifts=(st, sr + 2000))).results if r.number == 8)
        assert result.status == "fail" and result.value > 450

    def test_a_window_on_another_wave_is_flagged(self):
        inputs = _inputs()
        windows = dict(inputs.windows)
        s, e = windows["reflected"]
        windows["reflected"] = (s + PULSE, e + PULSE)
        result = next(r for r in run_checks(replace(inputs, windows=windows)).results if r.number == 10)
        assert result.status == "warn" and result.value > PULSE / 2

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


class TestFrontThresholdDescriptor:
    """Check 11: the toe strain at the chosen t = 0 threshold, beside the candidates."""

    def test_the_candidates_are_tabulated(self, clean_report):
        facts = clean_report.facts["front_threshold"]
        assert facts["chosen"] == 0.08 and facts["stress_fraction"] == TOE_STRESS_FRACTION
        assert list(facts["candidates"]) == [f"{c:.2f}" for c in FRONT_THRESHOLD_CANDIDATES]
        assert facts["candidates"]["0.08"] == pytest.approx(facts["toe_strain"])
        assert facts["toe_strain"] < TOE_STRAIN_FLAG
        assert set(clean_report.context["toe_curves"]) == {0.02, 0.08, 0.2}

    def test_strain_before_stress_is_flagged_not_failed(self):
        # the transmitted pulse 2500 samples late: strain accumulates before any stress
        inputs = _inputs()
        st, sr = inputs.shifts
        result = next(r for r in run_checks(replace(inputs, shifts=(st + 2500, sr))).results if r.number == 11)
        assert result.status == "warn" and result.value > TOE_STRAIN_FLAG

    def test_stress_at_t0_is_the_pulse_start_not_a_defect(self):
        # the transmitted pulse 600 samples early: stress already rising at t = 0
        inputs = _inputs()
        st, sr = inputs.shifts
        result = next(r for r in run_checks(replace(inputs, shifts=(st - 600, sr))).results if r.number == 11)
        assert result.status == "pass"

    def test_needs_the_specimen_height(self):
        assert _status(run_checks(_inputs(specimen_height=None)))[11] == "n/a"

    def test_the_response_end_bounds_the_pulses_and_their_peak(self, clean_report):
        """Check 11 reads the aligned pulses up to the operator's end (2026-12-10)."""
        from dynamat.mechanical.shpb.core.pulse_alignment import PulseAligner

        inputs = _inputs()
        segments = clean_report.context["segments"]
        inc, trs, ref = PulseAligner.apply_shifts(segments["incident"].data, segments["transmitted"].data,
                                                  segments["reflected"].data, *inputs.shifts)
        _, front = PulseAligner.compute_aligned_time(inc, 1.0, front_thresh=inputs.front_threshold)
        end = int(front) + 900                     # inside the rising ramp: a lower peak
        expected = toe_strain(inc[:end], trs[:end], ref[:end], front_threshold=inputs.front_threshold,
                              bar_wave_speed=inputs.incident_wave_speed, specimen_height=inputs.specimen_height,
                              sampling_interval=inputs.sampling_interval, strain_factors=inputs.strain_factors)
        report = run_checks(replace(inputs, response_end=end))
        cut = next(r for r in report.results if r.number == 11)
        assert cut.value == pytest.approx(round(expected, 6))
        assert report.facts["front_threshold"]["toe_strain"] != pytest.approx(
            clean_report.facts["front_threshold"]["toe_strain"])
        whole = run_checks(replace(inputs, response_end=len(inc)))
        assert whole.facts["front_threshold"]["toe_strain"] == pytest.approx(
            clean_report.facts["front_threshold"]["toe_strain"])

    def test_toe_strain_against_a_hand_count(self):
        # Constant reflected strain r from sample 1000 on, transmitted ramping from 1000 to 2000:
        # stress reaches TOE_STRESS_FRACTION of its peak after 1000 * fraction samples.
        n, r = 5000, 1e-4
        inc = np.zeros(n)
        inc[1000:4000] = -1.0
        ref = np.zeros(n)
        ref[1000:4000] = r
        trs = np.zeros(n)
        trs[1000:2000] = -np.linspace(0, 1, 1000)
        trs[2000:4000] = -1.0
        value = toe_strain(inc, trs, ref, front_threshold=0.08, bar_wave_speed=5000.0, specimen_height=0.005,
                           sampling_interval=1e-8, strain_factors=(1.0, 1.0))
        reached = int(np.ceil(TOE_STRESS_FRACTION * 999))           # samples after t = 0
        assert value == pytest.approx(2 * 5000.0 * r / 0.005 * reached * 1e-8, rel=0.01)


class TestHandSetChoices:
    def test_user_windows_and_shifts_are_not_replayed(self):
        report = run_checks(_inputs(window_source="User", shift_source="User", run_search=True))
        status = _status(report)
        assert status[1] == "n/a"
        by = {r.number: r for r in report.results}
        assert by[7].key == "U" and by[7].status == "pass"   # the hand-set pair agrees with v2
        assert by[8].status == "pass"
        assert "score_map" in report.context            # still mapped for the plot

    def test_without_gauge_factors_the_v2_checks_do_not_run(self):
        status = _status(run_checks(_inputs(strain_factors=None)))
        assert status[7] == status[8] == "n/a"


class TestEquilibriumBands:
    @pytest.mark.parametrize("values, expected", [
        ({"FBC_Plateau": 0.95, "CCC": 0.97, "NRMSE": 0.08, "SRCV": 0.1}, "pass"),
        ({"FBC_Plateau": 0.87, "CCC": 0.97, "NRMSE": 0.08, "SRCV": 0.1}, "warn"),
        # a test descriptor: a Failed band warns, never fails (the operators pass 5/95)
        ({"FBC_Plateau": 0.95, "CCC": 0.5, "NRMSE": 0.08, "SRCV": 0.1}, "warn"),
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
        assert {n: status[n] for n in (2, 3, 4, 5, 6, 9, 10)} == {
            2: "pass", 3: "pass", 4: "pass", 5: "pass", 6: "pass", 9: "pass", 10: "pass"}
        assert status[1] == "n/a"                          # no stored windows; replay skipped
        assert status[7] == status[8] == status[11] == status[12] == "n/a"   # three-pulse rules; no specimen
        by = {r.number: r for r in elastic_report.results}
        assert "transmitted" in by[2].title and by[2].value == pytest.approx(C, rel=0.02)
        assert by[9].key == "transmission_coefficient" and by[9].value == pytest.approx(0.98)

    def test_wrong_gauge_distance_fails_the_speed_and_the_lag(self):
        status = _status(run_checks(_elastic_inputs(transmitted_gauge_distance=0.5)))
        assert status[2] == "fail" and status[3] == "fail"

    @pytest.mark.parametrize("bar_wave_speed, expected", [(4947.2, "fail"), (5078.7, "pass")])
    def test_a_fast_bar_material_is_judged_against_its_own_wave_speed(self, bar_wave_speed, expected):
        # gauge distances 4 % long: the measured speed reads ~5150 m/s, the DCS grease-both case
        result = next(r for r in run_checks(_elastic_inputs(
            incident_gauge_distance=D_INC * 1.04, transmitted_gauge_distance=D_TRS * 1.04,
            incident_wave_speed=bar_wave_speed)).results if r.number == 2)
        assert result.value == pytest.approx(C * 1.04, rel=0.01)
        assert result.status == expected

    @pytest.mark.parametrize("tc, expected", [(0.98, "pass"), (1.07, "warn"), (0.8, "fail")])
    def test_transmission_coefficient_band(self, tc, expected):
        assert _status(run_checks(_elastic_inputs(equilibrium={"TC": tc})))[9] == expected

    def test_elastic_shift_replays_and_is_plotted(self, tmp_path):
        inputs = _elastic_inputs(run_search=True)
        replayed = run_checks(inputs).facts["shift_replay"]
        report = run_checks(replace(inputs, shifts=(replayed[0], 0)))
        result = next(r for r in report.results if r.number == 1)
        assert result.status == "pass" and replayed[1] == 0
        assert "r" not in report.context["score_map"]      # one curve over T
        paths = write_diagnostics(report, tmp_path)
        assert paths["png"].stat().st_size > 10_000


E_REF = 71.7   # Al7075-T6's catalog modulus (GPa)
_DYN = "https://dynamat.utep.edu/ontology#"


class TestElasticSlope:
    @pytest.mark.parametrize("ratio, status, note", [
        (1.10, "pass", "agrees"),
        (1.0 + E_REFERENCE_TOLERANCE + 0.05, "warn", "stiffer"),
        (2.94, "warn", "stiffer"),                    # the Al7075-T6 median as stored (2026-11-25)
        (0.68, "pass", "softer"),                     # the SS316 median: noted, never flagged
    ])
    def test_verdict(self, ratio, status, note):
        got_status, got_ratio, got_note = elastic_slope_verdict(ratio * E_REF, E_REF)
        assert (got_status, round(got_ratio, 6)) == (status, round(ratio, 6))
        assert note in got_note

    @pytest.mark.parametrize("e, ref", [(None, E_REF), (70.0, None), (70.0, 0.0)])
    def test_verdict_needs_a_slope_and_a_reference(self, e, ref):
        assert elastic_slope_verdict(e, ref)[:2] == ("n/a", None)

    def test_check_12_reports_the_ratio_and_the_yield(self):
        report = run_checks(_inputs(loading_modulus_gpa=3 * E_REF, reference_modulus_gpa=E_REF, yield_mpa=640.0))
        result = next(r for r in report.results if r.number == 12)
        assert (result.key, result.status) == ("elastic_slope", "warn")
        assert result.value == pytest.approx(3.0)
        assert "640 MPa" in result.detail

    def test_check_12_without_a_reference_is_not_applicable(self):
        assert _status(run_checks(_inputs(reference_modulus_gpa=None)))[12] == "n/a"

    @staticmethod
    def _state(e_pa=70e9, is_elastic=False):
        from types import SimpleNamespace
        strain = np.linspace(0.0, 0.05, 5000)
        stress = np.where(strain < 0.007, e_pa * strain, e_pa * 0.007 + 2e9 * (strain - 0.007))
        return SimpleNamespace(is_elastic=is_elastic, specimen_data={_DYN + "hasMaterial": _DYN + "Al7075_T6"},
                               calculation_results_si={"strain_1w": strain, "stress_1w": stress})

    @staticmethod
    def _om(modulus_gpa=E_REF):
        from types import SimpleNamespace
        return SimpleNamespace(
            shpb_queries=SimpleNamespace(
                get_specimen_material_properties=lambda material: {"hasElasticModulus": modulus_gpa}),
            domain_queries=SimpleNamespace(convert_property_to_si=lambda value, prop: float(value) * 1e9))

    def test_elastic_slope_reads_the_curve_and_the_material(self):
        slope = elastic_slope(self._state(), self._om())
        assert slope.e_gpa == pytest.approx(70.0, rel=1e-3)
        assert slope.e_ref_gpa == pytest.approx(E_REF)
        assert slope.ratio == pytest.approx(70.0 / E_REF, rel=1e-3) and slope.status == "pass"
        assert slope.yield_mpa is not None

    def test_elastic_slope_of_a_stiff_curve_warns(self):
        assert elastic_slope(self._state(e_pa=210e9), self._om()).status == "warn"

    def test_elastic_slope_is_not_applicable_on_an_elastic_test(self):
        assert elastic_slope(self._state(is_elastic=True), self._om()).status == "n/a"

    def test_elastic_slope_reads_up_to_the_response_end(self):
        """A tail past the operator's end (here a 10x spike) does not reach check 12 (2026-12-10)."""
        base = self._state()
        spiky = self._state()
        spiky.calculation_results_si["stress_1w"] = base.calculation_results_si["stress_1w"].copy()
        spiky.calculation_results_si["stress_1w"][3000:] *= 10.0
        spiky.alignment_form_data = {_DYN + "hasResponseEndIndex": 3000}
        reference = self._state()
        reference.calculation_results_si = {k: v[:3000] for k, v in base.calculation_results_si.items()}
        cut, ref = elastic_slope(spiky, self._om()), elastic_slope(reference, self._om())
        assert (cut.e_gpa, cut.yield_mpa) == (pytest.approx(ref.e_gpa), pytest.approx(ref.yield_mpa))
