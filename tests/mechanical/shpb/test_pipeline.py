"""
Tests for :mod:`dynamat.mechanical.shpb.pipeline`, and regenerate's window check.

A synthetic two-channel record (trapezoid pulses where a 1.146 / 0.806 m
gauge geometry puts them, 12.5 ns sampling) runs through the stages.

Validates that:
- ``detect_windows`` finds the three pulses with the forms' parameters
  (the reflected one tensile, on the incident channel);
- ``segment_pulses`` stores segments, centring shifts and raw offsets;
- ``search_shifts`` writes the bounds, shifts, seed and front index into
  the alignment form and repeats exactly with the same seed;
- ``apply_stored_shifts`` replays them without searching;
- ``stored_windows`` reads ``dyn:hasStartIndex`` / ``dyn:hasEndIndex``;
- ``AnalysisState`` answers the accessors the writer and bridge use;
- ``regenerate._detect_and_segment`` reports a re-detected window that
  differs from the stored one and segments on the stored one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb import pipeline as P
from dynamat.mechanical.shpb import regenerate as R

DYN = "https://dynamat.utep.edu/ontology#"
DT_US = 0.0125
PULSE = 14768


def _trapezoid(n, start, length, rise, amplitude):
    x = np.zeros(n)
    x[start:start + rise] = np.linspace(0, 1, rise)
    x[start + rise:start + length - rise] = 1.0
    x[start + length - rise:start + length] = np.linspace(1, 0, rise)
    return amplitude * x


def _state() -> P.AnalysisState:
    n = 130000
    rng = np.random.default_rng(0)
    inc = (_trapezoid(n, 30000, PULSE, 1200, -1.0) + _trapezoid(n, 67000, PULSE, 1200, 0.45)
           + 0.002 * rng.standard_normal(n))
    trs = _trapezoid(n, 61500, PULSE, 1500, -0.5) + 0.002 * rng.standard_normal(n)
    state = P.AnalysisState()
    state.raw_df = pd.DataFrame({"time": np.arange(n) * DT_US * 1e-3, "incident": inc, "transmitted": trs})
    state.sampling_interval = DT_US
    common = {f"{DYN}hasPulsePoints": PULSE, f"{DYN}hasKTrials": "6000,4000,2000",
              f"{DYN}hasSelectionMetric": f"{DYN}MedianMetric"}
    state.detection_form_data = {
        "incident": {**common, f"{DYN}hasDetectionPolarity": f"{DYN}CompressivePolarity",
                     f"{DYN}hasDetectionLowerBound": 10000, f"{DYN}hasDetectionUpperBound": 55000},
        "transmitted": {**common, f"{DYN}hasDetectionPolarity": f"{DYN}CompressivePolarity",
                        f"{DYN}hasDetectionLowerBound": 50000, f"{DYN}hasDetectionUpperBound": 90000},
        "reflected": {**common, f"{DYN}hasDetectionPolarity": f"{DYN}TensilePolarity",
                      f"{DYN}hasDetectionLowerBound": 55000, f"{DYN}hasDetectionUpperBound": 100000},
    }
    state.segmentation_form_data = {f"{DYN}hasSegmentPoints": 25000, f"{DYN}hasSegmentThreshold": 0.01}
    state.alignment_form_data = {f"{DYN}hasFrontThreshold": 0.08}
    state.equipment_properties = {"incident_bar": {"wave_speed": 4953.3}}
    return state


@pytest.fixture(scope="module")
def segmented():
    state = _state()
    state.pulse_windows = P.detect_windows(state, P.SPECIMEN_PULSES)
    P.segment_pulses(state, P.SPECIMEN_PULSES)
    return state


class TestStages:
    def test_windows_around_each_pulse(self, segmented):
        w = segmented.pulse_windows
        assert 25000 < w["incident"][0] < 35000
        assert 55000 < w["transmitted"][0] < 66000
        assert 60000 < w["reflected"][0] < 72000

    def test_segments_and_offsets(self, segmented):
        for pulse in P.SPECIMEN_PULSES:
            assert len(segmented.segmented_pulses[pulse]) == 25000
            raw_start = segmented.segment_raw_starts[pulse]
            assert raw_start == segmented.pulse_windows[pulse][0] - (25000 - PULSE) // 2 \
                - segmented.centering_shifts[pulse]

    def test_seeded_search_writes_and_repeats(self, segmented):
        import copy

        first = copy.deepcopy(segmented)
        shifts = P.search_shifts(first, bounds_t=(1000, 1600), bounds_r=(-1800, -1200), seed=3)
        form = first.alignment_form_data
        assert (form[f"{DYN}hasTransmittedShiftValue"], form[f"{DYN}hasReflectedShiftValue"]) == shifts
        assert form[f"{DYN}hasAlignmentSeed"] == 3
        assert form[f"{DYN}hasTransmittedSearchMin"] == 1000
        assert form[f"{DYN}hasFrontIndex"] >= 0
        assert first.time_vector is not None and set(first.aligned_pulses) == set(P.SPECIMEN_PULSES)
        second = copy.deepcopy(segmented)
        assert P.search_shifts(second, bounds_t=(1000, 1600), bounds_r=(-1800, -1200), seed=3) == shifts

    def test_stored_shifts_replay_without_search(self, segmented, monkeypatch):
        import copy

        state = copy.deepcopy(segmented)
        state.alignment_form_data.update({f"{DYN}hasTransmittedShiftValue": 1300,
                                          f"{DYN}hasReflectedShiftValue": -1500})
        monkeypatch.setattr(P.PulseAligner, "align", lambda *a, **k: pytest.fail("searched"))
        P.apply_stored_shifts(state)
        np.testing.assert_array_equal(
            state.aligned_pulses["transmitted"][1300:], state.segmented_pulses["transmitted"][:-1300])


class TestStateAndForms:
    def test_stored_windows(self):
        state = _state()
        state.detection_form_data["incident"].update({f"{DYN}hasStartIndex": 5, f"{DYN}hasEndIndex": 9})
        assert P.stored_windows(state) == {"incident": (5, 9)}

    def test_accessors(self):
        state = _state()
        assert state.get_raw_signal("reflected") is not None
        np.testing.assert_array_equal(state.get_raw_signal("reflected"), state.get_raw_signal("incident"))
        assert state.get_alignment_param("hasFrontThreshold") == 0.08
        assert state.get_segmentation_param("hasSegmentPoints") == 25000
        assert not state.has_metrics() and state.get_metric("DSI") is None


class TestRegenerateWindowCheck:
    def test_differing_stored_window_is_reported_and_used(self, segmented):
        state = _state()
        detected = dict(segmented.pulse_windows)
        s, e = detected["incident"]
        for pulse, (ws, we) in detected.items():
            state.detection_form_data[pulse].update({f"{DYN}hasStartIndex": ws, f"{DYN}hasEndIndex": we})
        state.detection_form_data["incident"].update({f"{DYN}hasStartIndex": s + 1, f"{DYN}hasEndIndex": e + 1})
        mismatch = R._detect_and_segment(state, P.SPECIMEN_PULSES)
        assert mismatch == {"incident": ((s, e), (s + 1, e + 1))}
        assert state.pulse_windows["incident"] == (s + 1, e + 1)
        assert state.pulse_windows["transmitted"] == detected["transmitted"]
