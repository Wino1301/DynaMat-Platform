"""
Tests for :mod:`dynamat.mechanical.shpb.pipeline`, and regenerate's window check.

A synthetic two-channel record (trapezoid pulses where a 1.146 / 0.806 m
gauge geometry puts them, 12.5 ns sampling) runs through the stages.

Validates that:
- ``detect_windows`` finds the three pulses with the forms' parameters
  (the reflected one tensile, on the incident channel);
- ``segment_pulses`` stores segments, centring shifts and raw offsets;
- ``search_shifts`` records the shifts, front index and the search's
  evidence (passes, chosen seed and fitness) on ``state.shift_search``,
  leaves the alignment form (the inputs) alone, and repeats exactly with
  the same seed; the last pass's box and the chosen seed replay it;
- ``apply_stored_shifts`` replays ``state.shift_search``'s shifts without
  searching;
- ``search_mode`` (the wizard's and the service's rule) replays a stored
  seeded search while its inputs (requested box, weights with the legacy
  rule, k-linear, first seed) are unchanged, and searches anew on any
  change; the t = 0 threshold counts only under a weighted linearity term;
- ``align_shifts`` keeps a stored search's evidence when its replay
  reproduces the chosen run, and records a legacy record's replay as one
  seeded search;
- ``automatic_search_box`` (the wizard's and the service's new-analysis
  box) is the toe box, else the geometric one;
- ``derived_pulse_points`` (the wizard's and the service's rule) gives the
  striker's pulse points only where ``dyn:hasPulsePoints`` was not chosen;
- ``effective_windows`` is the operator's window over the computed one;
  ``settle_windows`` drops an operator window equal to the computed one
  and sets ``state.pulse_windows``; ``computed_settings`` is the striker's
  2L/C and the ontology defaults; ``note_operator_setting`` keeps a form
  value as the operator's only when it differs (2026-10-19);
  ``check_windows`` (the hand-set rule of the service and the wizard)
  wants one window per pulse inside the signal; formerly ``window_fields`` gave
  the four stored outputs of a window;
- ``AnalysisState`` answers the accessors the writer and bridge use;
- ``regenerate._detect_and_segment`` reports a re-detected window that
  differs from the stored one and segments on the stored one;
- elastic (bar-on-bar) tests: ``expected_shifts`` predicts the
  transmitted shift alone (reflected 0), the seeded search runs the 1-D
  elastic alignment, and ``evaluate_metrics`` evaluates the reduced card
  with the aligned time axis in seconds (the DSI rise time is the
  pulse's, not 1000x it) on ``dyn:<test_id>``.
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
        inputs = dict(first.alignment_form_data)
        # a box around this record's optimum (~(24, -188)): the ensemble does not ask
        result = P.search_shifts(first, bounds_t=(-400, 400), bounds_r=(-400, 400), seed=3)
        record = first.shift_search
        # the inputs are not touched; the alignment records the segment length it ran on
        assert first.alignment_form_data == {**inputs, P.RE.SEGMENT_POINTS_COPY: len(first.segmented_pulses["incident"])}
        assert record.shifts == result.shifts and record.source_t == record.source_r == "Computed"
        assert record.method == "SeededDEEnsemble" and record.seed == result.seed and 3 <= result.seed < 13
        assert len(record.passes) == 2 and not result.asks
        assert record.passes[0].bounds_t == (-400, 400) and record.passes[0].first_seed == 3
        assert record.passes[-1].bounds_t == result.bounds_t and record.passes[-1].first_seed == 8
        assert record.passes[-1].spread == pytest.approx(result.passes[-1].spread, rel=1e-5)   # stored at 6 s.f.
        assert record.passes[-1].agreeing == result.passes[-1].agreement(result.shifts)
        assert record.uncertainty("transmitted") == pytest.approx(result.passes[-1].spread[0], rel=1e-5)
        assert record.fitness is not None and 0.0 < record.fitness <= 1.0
        assert -400 <= result.bounds_t[0] <= result.bounds_t[1] <= 400
        assert record.front_index >= 0
        assert first.time_vector is not None and set(first.aligned_pulses) == set(P.SPECIMEN_PULSES)
        second = copy.deepcopy(segmented)
        assert P.search_shifts(second, bounds_t=(-400, 400), bounds_r=(-400, 400), seed=3).shifts \
            == result.shifts
        replay = copy.deepcopy(segmented)
        again = P.search_shifts(replay, bounds_t=result.bounds_t, bounds_r=result.bounds_r,
                                seed=result.seed, ensemble=False)
        assert again.shifts == result.shifts and len(again.passes) == 1

    def test_stored_shifts_replay_without_search(self, segmented, monkeypatch):
        import copy

        from dynamat.mechanical.shpb.io.shift_search import ShiftSearch

        state = copy.deepcopy(segmented)
        state.shift_search = ShiftSearch(1300, -1500, "Computed", "Computed")
        monkeypatch.setattr(P.PulseAligner, "align", lambda *a, **k: pytest.fail("searched"))
        front = P.apply_stored_shifts(state)
        assert state.shift_search.front_index == front
        np.testing.assert_array_equal(
            state.aligned_pulses["transmitted"][1300:], state.segmented_pulses["transmitted"][:-1300])


class TestStateAndForms:
    def test_effective_windows(self):
        state = _state()
        state.computed_windows = {"incident": (5, 9), "transmitted": (20, 30)}
        state.user_windows = {"transmitted": (21, 31)}
        assert P.effective_windows(state) == {"incident": (5, 9), "transmitted": (21, 31)}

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
        state.computed_windows = dict(detected)                  # the stored computed windows
        state.computed_windows["incident"] = (s + 1, e + 1)
        mismatch = R._detect_and_segment(state, P.SPECIMEN_PULSES)
        assert mismatch == {"incident": ((s, e), (s + 1, e + 1))}
        assert state.pulse_windows["incident"] == (s + 1, e + 1)
        assert state.pulse_windows["transmitted"] == detected["transmitted"]


class TestInputsAndGeometry:
    """``load_raw_csv``, ``shift_source`` and ``expected_shifts`` (the headless service's inputs)."""

    def test_load_raw_csv_maps_columns_and_converts_units(self, ontology_manager, tmp_path):
        n = 4001
        frame = pd.DataFrame({"t_us": np.arange(n) * DT_US - 5.0,      # microseconds
                              "ChA": np.full(n, -250.0004321),          # millivolts
                              "ChB": np.full(n, 120.0)})
        path = tmp_path / "shot.csv"
        frame.to_csv(path, index=False)
        state = P.AnalysisState()
        P.load_raw_csv(state, path, ontology_manager,
                       column_mapping={"time": "t_us", "incident": "ChA", "transmitted": "ChB"},
                       unit_mapping={"time": "unit:MicroSEC", "incident": "unit:MilliV",
                                     "transmitted": "unit:MilliV"})
        assert state.column_mapping == {"time": "t_us", "incident": "ChA", "transmitted": "ChB"}
        assert state.sampling_interval == pytest.approx(DT_US)              # us, rounded as the page does
        assert state.raw_dt_ms == pytest.approx(DT_US * 1e-3)
        assert state.raw_df["ChA"].iloc[0] == -0.25                         # V, to the stored 6 decimals
        assert state.raw_df["t_us"].iloc[0] == pytest.approx(-0.005)        # ms
        assert state.unit_mapping["time"]["unit"].endswith("MilliSEC")
        assert state.total_samples == n
        np.testing.assert_allclose(state.get_raw_signal("reflected"), state.raw_df["ChA"])

    def test_load_raw_csv_needs_every_channel(self, ontology_manager, tmp_path):
        path = tmp_path / "shot.csv"
        pd.DataFrame({"time": [0.0, 1e-5], "incident": [0.0, 0.0]}).to_csv(path, index=False)
        with pytest.raises(ValueError, match="transmitted"):
            P.load_raw_csv(P.AnalysisState(), path, ontology_manager)

    @pytest.mark.parametrize("bt, br, elastic, expected", [
        ((5, 5), (-3, -3), False, "User"), ((5, 5), (-9, -3), False, "Computed"),
        ((5, 9), (-3, -3), False, "Computed"), ((5, 5), (-9, -3), True, "User"),
    ])
    def test_shift_source(self, bt, br, elastic, expected):
        assert P.shift_source(bt, br, elastic) == expected

    def test_expected_shifts_from_the_bar_geometry(self, ontology_manager):
        from dynamat.mechanical.shpb.core.pulse_alignment import geometric_shifts

        state = P.AnalysisState()
        state.sampling_interval = DT_US
        state.segment_raw_starts = {"incident": 20000, "transmitted": 52000, "reflected": 57000}
        state.equipment_properties = {
            "incident_gauge": {"distance_from_specimen": 1219.2},            # mm (dyn:hasUnit)
            "transmission_gauge": {"distance_from_specimen": 914.4},
            "incident_bar": {"wave_speed": 4953.3},                          # m/s
            "transmission_bar": {"wave_speed": 4953.3},
        }
        assert P.expected_shifts(state, ontology_manager) == pytest.approx(geometric_shifts(
            state.segment_raw_starts, incident_gauge_distance=1.2192, transmitted_gauge_distance=0.9144,
            incident_wave_speed=4953.3, transmitted_wave_speed=4953.3, sampling_interval=DT_US * 1e-6))
        state.equipment_properties.pop("transmission_gauge")
        assert P.expected_shifts(state, ontology_manager) is None


# ----------------------------------------------------------------------
# Elastic (bar-on-bar) tests
# ----------------------------------------------------------------------

ELASTIC_RISE = 1200      # samples of the trapezoid's ramp


def _elastic_state() -> P.AnalysisState:
    """Two pulses, the transmitted 0.98 of the incident, where 1.146 + 0.806 m of bar put it."""
    n = 130000
    lag = int(round((1.146 + 0.806) / 4953.3 / (DT_US * 1e-6)))
    rng = np.random.default_rng(2)
    inc = _trapezoid(n, 30000, PULSE, ELASTIC_RISE, -1.0) + 0.002 * rng.standard_normal(n)
    trs = _trapezoid(n, 30000 + lag, PULSE, ELASTIC_RISE, -0.98) + 0.002 * rng.standard_normal(n)
    state = P.AnalysisState(test_id="ELASTIC_SHPB_20260411_0001", is_elastic=True)
    state.raw_df = pd.DataFrame({"time": np.arange(n) * DT_US * 1e-3, "incident": inc, "transmitted": trs})
    state.sampling_interval = DT_US
    common = {f"{DYN}hasPulsePoints": PULSE, f"{DYN}hasKTrials": "6000,4000,2000",
              f"{DYN}hasSelectionMetric": f"{DYN}MedianMetric",
              f"{DYN}hasDetectionPolarity": f"{DYN}CompressivePolarity"}
    state.detection_form_data = {
        "incident": {**common, f"{DYN}hasDetectionLowerBound": 10000, f"{DYN}hasDetectionUpperBound": 55000},
        "transmitted": {**common, f"{DYN}hasDetectionLowerBound": 50000, f"{DYN}hasDetectionUpperBound": 110000},
    }
    state.segmentation_form_data = {f"{DYN}hasSegmentPoints": 25000, f"{DYN}hasSegmentThreshold": 0.01}
    state.alignment_form_data = {f"{DYN}hasFrontThreshold": 0.08}
    state.equipment_properties = {
        "incident_gauge": {"distance_from_specimen": 1146.0},             # mm
        "transmission_gauge": {"distance_from_specimen": 806.0},
        "incident_bar": {"wave_speed": 4953.3, "diameter": 9.525},        # m/s, mm
        "transmission_bar": {"wave_speed": 4953.3},
        "striker_bar": {"length": 457.2},
    }
    return state


class TestElastic:
    def test_expected_transmitted_shift_alone(self, ontology_manager):
        state = _elastic_state()
        state.pulse_windows = P.detect_windows(state, P.ELASTIC_PULSES)
        P.segment_pulses(state, P.ELASTIC_PULSES)
        assert set(state.segment_raw_starts) == {"incident", "transmitted"}
        shift_t, shift_r = P.expected_shifts(state, ontology_manager)
        assert shift_r == 0.0
        assert abs(shift_t) < 50                                    # geometry consistent with the signal
        found = P.search_shifts(state, bounds_t=(int(shift_t) - 300, int(shift_t) + 300),
                                bounds_r=(-100, 100), seed=1).shifts
        assert found[1] == 0 and abs(found[0] - shift_t) < 50
        assert set(state.aligned_pulses) == {"incident", "transmitted"}
        record = state.shift_search
        assert record.passes[0].bounds_r is None and record.uncertainty("reflected") is None

    def test_reduced_card_in_seconds(self, ontology_manager):
        state = _elastic_state()
        state.pulse_windows = P.detect_windows(state, P.ELASTIC_PULSES)
        P.segment_pulses(state, P.ELASTIC_PULSES)
        from dynamat.mechanical.shpb.io.shift_search import ShiftSearch

        state.shift_search = ShiftSearch(0, 0, "Computed", "Computed")
        P.apply_stored_shifts(state)
        # What P.calculate leaves for the bridge: the aligned axis in seconds.
        state.calculation_results_si = {"time_windowed": np.asarray(state.time_vector) * 1e-3}
        result = P.evaluate_metrics(state, ontology_manager)
        assert state.metrics_result is result
        assert result.metrics["TC"].value == pytest.approx(0.98, abs=0.01)
        # 10-85 % of a 1200-sample ramp at 12.5 ns: 11.25 us (the ms axis gave 11.25 "s" x 1e-3)
        rise = result.metrics["DSI"].context["rise_time_s"]
        assert rise == pytest.approx(0.75 * ELASTIC_RISE * DT_US * 1e-6, rel=0.05)
        measurements = state.metrics_form_data[f"{ontology_manager.namespace_manager.DQV}hasQualityMeasurement"]
        assert {m["computed_on"] for m in measurements} == {"dyn:ELASTIC_SHPB_20260411_0001"}


class TestAlignmentWeights:
    """The one reader of the eight fitness weights (wizard, headless search, checks)."""

    def test_absent_weights_are_the_legacy_fitness(self):
        from dynamat.mechanical.shpb.core.pulse_alignment import LEGACY_WEIGHTS

        weights = P.alignment_weights({})
        assert {k: weights[k] for k in LEGACY_WEIGHTS} == LEGACY_WEIGHTS
        assert weights["toe"] == weights["timing"] == weights["ramp"] == weights["linearity"] == 0.0

    def test_stored_weights_win(self):
        form = {f"{P.DYN_NS}{prop}": 0.125 for prop in P.WEIGHT_PROPERTIES.values()}
        assert set(P.alignment_weights(form).values()) == {0.125}

    def test_strain_factors_from_the_gauges(self):
        from dynamat.mechanical.shpb.core.stress_strain import gauge_conversion_factor

        gauge = {"gauge_factor": 2.1, "gauge_resistance": 350.0,
                 "calibration_voltage": 5.0, "calibration_resistance": 59.0}
        equipment = {"incident_gauge": gauge, "transmission_gauge": {**gauge, "gauge_factor": 2.0}}
        k_i, k_t = P.strain_factors(equipment)
        assert k_i == pytest.approx(gauge_conversion_factor(
            {"gauge_res": 350.0, "gauge_factor": 2.1, "cal_voltage": 5.0, "cal_resistance": 59.0}))
        assert k_t == pytest.approx(k_i * 2.1 / 2.0)
        assert P.strain_factors({"incident_gauge": gauge}) is None
        assert P.strain_factors(None) is None


class TestSearchMode:
    """``search_mode``: replay a stored seeded search or search anew, the wizard's and the service's rule."""

    BOX = {"transmitted": (2, 212), "reflected": (-300, -90)}

    def _stored(self, **extra):
        from dynamat.mechanical.shpb.core.pulse_alignment import DEFAULT_WEIGHTS
        from dynamat.mechanical.shpb.io.shift_search import SHIFT_PROPERTIES, box_dict

        form = {SHIFT_PROPERTIES[axis]: box_dict(*box) for axis, box in self.BOX.items()}
        form.update({f"{DYN}{P.WEIGHT_PROPERTIES[k]}": w for k, w in DEFAULT_WEIGHTS.items()})
        form.update({f"{DYN}hasKLinear": 0.35, f"{DYN}hasFrontThreshold": 0.08})
        form.update({f"{DYN}{k}": v for k, v in extra.items()})
        return form

    def test_unchanged_inputs_replay(self):
        stored = self._stored()
        assert P.search_mode(stored, dict(stored), is_elastic=False) == "replay"
        assert P.search_mode(stored, dict(stored), is_elastic=False, stored_seed=8, seed=8) == "replay"

    def test_no_record_or_no_stored_box_searches(self):
        stored = self._stored()
        assert P.search_mode(None, stored, is_elastic=False) == "search"
        assert P.search_mode({}, stored, is_elastic=False) == "search"
        partial = {k: v for k, v in stored.items() if k != f"{DYN}hasReflectedShift"}
        assert P.search_mode(partial, stored, is_elastic=False) == "search"

    @pytest.mark.parametrize("prop, value", [
        ("hasTransmittedShift", (1, 212)), ("hasReflectedShift", (-300, -89)), ("hasToeWeight", 0.5),
        ("hasFBCWeight", 0.0), ("hasKLinear", 0.4),
    ])
    def test_a_changed_search_input_searches(self, prop, value):
        from dynamat.mechanical.shpb.io.shift_search import box_dict

        stored = self._stored()
        changed = box_dict(*value) if isinstance(value, tuple) else value
        assert P.search_mode(stored, {**stored, f"{DYN}{prop}": changed}, is_elastic=False) == "search"

    def test_a_changed_first_seed_searches(self):
        stored = self._stored()
        assert P.search_mode(stored, dict(stored), is_elastic=False, stored_seed=8, seed=9) == "search"

    def test_outputs_and_the_threshold_are_not_search_inputs(self):
        stored = self._stored()
        current = {**stored, f"{DYN}hasFrontThreshold": 0.12, f"{DYN}hasCenteredSegmentPoints": 25000,
                   f"{DYN}hasShiftSearchRegion": f"{DYN}GivenSearchRegion"}
        assert P.search_mode(stored, current, is_elastic=False) == "replay"

    def test_the_threshold_counts_under_a_weighted_linearity_term(self):
        stored = self._stored(hasInitialLinearityWeight=0.2)
        current = {**stored, f"{DYN}hasFrontThreshold": 0.12}
        assert P.search_mode(stored, current, is_elastic=False) == "search"

    def test_the_form_precision_is_unchanged(self):
        stored = self._stored()
        current = {**stored, f"{DYN}hasCCCWeight": stored[f"{DYN}hasCCCWeight"] + 1e-9}
        assert P.search_mode(stored, current, is_elastic=False) == "replay"

    def test_a_legacy_record_replays_with_its_legacy_weights_and_any_seed(self):
        """No toe / timing weight, no seed (aligned before 2026-10-15): absent = legacy, seed = the current."""
        from dynamat.mechanical.shpb.io.shift_search import SHIFT_PROPERTIES, box_dict

        legacy = {SHIFT_PROPERTIES[axis]: box_dict(*box) for axis, box in self.BOX.items()}
        legacy.update({f"{DYN}hasFBCWeight": 0.35, f"{DYN}hasCCCWeight": 0.25,
                       f"{DYN}hasSRCVWeight": 0.25, f"{DYN}hasNRMSEWeight": 0.15, f"{DYN}hasKLinear": 0.35})
        shown = {**P.absent_weights(legacy), **legacy}
        assert shown[f"{DYN}hasToeWeight"] == 0.0 and shown[f"{DYN}hasTimingWeight"] == 0.0
        assert P.search_mode(legacy, shown, is_elastic=False, stored_seed=None, seed=1) == "replay"
        assert P.search_mode(legacy, shown, is_elastic=False, stored_seed=None, seed=5) == "replay"
        # the current defaults are not the record's fitness: a new search
        current = {**shown, f"{DYN}hasToeWeight": 0.63, f"{DYN}hasTimingWeight": 0.27}
        assert P.search_mode(legacy, current, is_elastic=False) == "search"

    def test_elastic_ignores_the_unsearched_reflected_box(self):
        from dynamat.mechanical.shpb.io.shift_search import box_dict

        stored = self._stored()
        no_r = {k: v for k, v in stored.items() if "Reflected" not in k}
        assert P.search_mode(no_r, {**stored, f"{DYN}hasReflectedShift": box_dict(-5, 5)},
                             is_elastic=True) == "replay"
        assert P.search_mode(no_r, no_r, is_elastic=False) == "search"       # a specimen test needs R
        assert P.search_mode(no_r, {**no_r, f"{DYN}hasTransmittedShift": box_dict(2, 300)},
                             is_elastic=True) == "search"

    def test_absent_weights(self):
        from dynamat.mechanical.shpb.core.pulse_alignment import LEGACY_WEIGHTS

        assert P.absent_weights(self._stored()) == {}
        filled = P.absent_weights({f"{DYN}hasToeWeight": 0.5})
        assert f"{DYN}hasToeWeight" not in filled and filled[f"{DYN}hasTimingWeight"] == 0.0
        assert filled[f"{DYN}hasFBCWeight"] == LEGACY_WEIGHTS["fbc"]


class TestAlignShifts:
    """``align_shifts``: the replay keeps a reproduced search's evidence; a legacy replay is one seeded search."""

    def _searched(self, segmented):
        import copy

        from dynamat.mechanical.shpb.io.shift_search import SHIFT_PROPERTIES, box_dict

        first = copy.deepcopy(segmented)
        first.alignment_form_data.update({SHIFT_PROPERTIES["transmitted"]: box_dict(-400, 400),
                                          SHIFT_PROPERTIES["reflected"]: box_dict(-400, 400)})
        result = P.align_shifts(first, mode="search", bounds_t=(-400, 400), bounds_r=(-400, 400), seed=3)
        return first, result

    def test_a_searched_record_replays_its_shifts(self, segmented):
        """End to end: the stored inputs say replay, one seeded search repeats it, the evidence is kept."""
        import copy

        first, result = self._searched(segmented)
        stored_form, stored = dict(first.alignment_form_data), first.shift_search
        assert P.search_mode(stored_form, dict(stored_form), is_elastic=False,
                             stored_seed=stored.first_seed, seed=3) == "replay"
        replay = copy.deepcopy(segmented)
        replay.alignment_form_data = dict(stored_form)
        again = P.align_shifts(replay, mode="replay", bounds_t=(-400, 400), bounds_r=(-400, 400), seed=3,
                               stored=stored)
        assert again.shifts == result.shifts and len(again.passes) == 1
        assert again.bounds_t == stored.passes[-1].bounds_t and again.seed == stored.seed
        assert replay.shift_search == stored                         # the ensemble's record, kept

    def test_a_replay_that_does_not_reproduce_records_what_ran(self, segmented):
        import copy
        from dataclasses import replace

        first, _ = self._searched(segmented)
        drifted = replace(first.shift_search, shift_t=first.shift_search.shift_t + 50)
        replay = copy.deepcopy(segmented)
        replay.alignment_form_data = dict(first.alignment_form_data)
        P.align_shifts(replay, mode="replay", bounds_t=(-400, 400), bounds_r=(-400, 400), seed=3, stored=drifted)
        assert replay.shift_search.method == "SingleSeededSearch"
        assert replay.shift_search.shifts == first.shift_search.shifts
        assert len(replay.shift_search.passes) == 1 and replay.shift_search.passes[0].run_count == 1

    def test_a_legacy_replay_is_one_seeded_search_on_its_box(self, segmented):
        import copy

        from dynamat.mechanical.shpb.io.shift_search import SHIFT_PROPERTIES, ShiftSearch, box_dict

        first, result = self._searched(segmented)
        legacy = ShiftSearch(*result.shifts, "Computed", "Computed", seed=result.seed, legacy=True)
        replay = copy.deepcopy(segmented)
        replay.alignment_form_data.update({SHIFT_PROPERTIES["transmitted"]: box_dict(*result.bounds_t),
                                           SHIFT_PROPERTIES["reflected"]: box_dict(*result.bounds_r)})
        again = P.align_shifts(replay, mode="replay", bounds_t=result.bounds_t, bounds_r=result.bounds_r,
                               seed=1, stored=legacy)
        assert again.shifts == result.shifts
        record = replay.shift_search
        assert record.method == "SingleSeededSearch" and record.seed == result.seed
        assert record.passes[0].bounds_t == result.bounds_t and record.uncertainty("transmitted") is None

    def test_pinned_boxes_record_user_shifts_and_no_search(self, segmented):
        import copy

        state = copy.deepcopy(segmented)
        P.align_shifts(state, mode="search", bounds_t=(30, 30), bounds_r=(-190, -190), seed=1)
        record = state.shift_search
        assert record.shifts == (30, -190) and (record.source_t, record.source_r) == ("User", "User")
        assert record.method is None and not record.passes and record.source(False) == "User"

    def test_one_pinned_shift_is_user_the_other_searched(self, segmented):
        import copy

        state = copy.deepcopy(segmented)
        P.align_shifts(state, mode="search", bounds_t=(30, 30), bounds_r=(-400, 400), seed=1)
        record = state.shift_search
        assert record.shift_t == 30 and (record.source_t, record.source_r) == ("User", "Computed")
        assert record.method == "SeededDEEnsemble"
        assert all(p.bounds_t is None and p.bounds_r is not None for p in record.passes)
        assert record.uncertainty("transmitted") is None and record.uncertainty("reflected") is not None


class TestDerivedPulsePoints:
    """``derived_pulse_points``: the striker's 2L/C only where no pulse points were chosen."""

    def test_applies_where_none_chosen(self):
        assert P.derived_pulse_points({"pulse_points": 14768.0}, set()) == 14768
        assert P.derived_pulse_points({"pulse_points": 14768}, {f"{DYN}hasKTrials": "6000"}) == 14768

    def test_a_chosen_value_wins(self):
        assert P.derived_pulse_points({"pulse_points": 14768}, {f"{DYN}hasPulsePoints"}) is None
        assert P.derived_pulse_points({"pulse_points": 14768}, {f"{DYN}hasPulsePoints": 14200}) is None

    def test_nothing_derived(self):
        assert P.derived_pulse_points(None, set()) is None
        assert P.derived_pulse_points({}, set()) is None


class TestHandSetWindows:
    """``check_windows`` / ``settle_windows`` / the computed settings: operator values (D7, 2026-10-19)."""

    _PULSES = ("incident", "transmitted", "reflected")

    def test_check_windows_accepts_one_window_per_pulse(self):
        windows = {"incident": (10.0, 20), "transmitted": (30, 40), "reflected": (50, 60)}
        assert P.check_windows(windows, self._PULSES, 100) == {
            "incident": (10, 20), "transmitted": (30, 40), "reflected": (50, 60)}

    @pytest.mark.parametrize("windows, message", [
        ({"incident": (10, 20), "transmitted": (30, 40)}, "missing"),
        ({"incident": (10, 20), "transmitted": (30, 40), "reflected": (50, 60), "x": (1, 2)}, "does not have"),
        ({"incident": (10, 20), "transmitted": (30, 40), "reflected": (50, 101)}, "outside 0..100"),
        ({"incident": (20, 20), "transmitted": (30, 40), "reflected": (50, 60)}, "outside 0..100"),
    ])
    def test_check_windows_refuses(self, windows, message):
        with pytest.raises(ValueError, match=message):
            P.check_windows(windows, self._PULSES, 100)

    def test_settle_windows_keeps_only_differing_operator_windows(self):
        state = P.AnalysisState()
        state.computed_windows = {"incident": (100, 900), "transmitted": (1100, 1900), "reflected": (5, 50)}
        state.user_windows = {"incident": (120, 920), "transmitted": (1100, 1900)}     # T equals: accepted
        assert P.settle_windows(state) == {"incident": (120, 920), "transmitted": (1100, 1900),
                                           "reflected": (5, 50)}
        assert state.user_windows == {"incident": (120, 920)}
        assert state.pulse_windows["incident"] == (120, 920)

    def test_computed_settings_are_todays_rule(self, ontology_manager):
        from dynamat.mechanical.shpb.io import operator_values as OV

        state = P.AnalysisState(pulse_characteristics={"pulse_points": 14768})
        computed = P.computed_settings(state, ontology_manager)
        assert computed[OV.slot(OV.PULSE_POINTS, "reflected")] == 14768
        assert computed[OV.FRONT_THRESHOLD] == pytest.approx(0.08)
        assert computed[OV.SEGMENT_POINTS] == 25000
        assert computed[OV.SEGMENT_THRESHOLD] == pytest.approx(0.01) and computed[OV.SIGN_TOLERANCE] == 0.0
        assert computed[OV.slot(OV.MIN_SEPARATION, "transmitted")] == 12000
        # no ontology at hand: the pipeline's fallbacks are the same values
        assert P.computed_settings(state) == computed
        # without the pulse characteristics: the ontology default
        assert P.computed_settings(P.AnalysisState(), ontology_manager)[OV.slot(OV.PULSE_POINTS, "incident")] == 15000

    def test_note_operator_setting(self):
        from dynamat.mechanical.shpb.io import operator_values as OV

        state = P.AnalysisState()
        computed = {OV.FRONT_THRESHOLD: 0.08, OV.slot(OV.PULSE_POINTS, "incident"): 14768}
        assert P.note_operator_setting(state, OV.FRONT_THRESHOLD, {"value": 0.1}, computed) == 0.1
        assert P.note_operator_setting(state, OV.PULSE_POINTS, 14200.0, computed, "incident") == 14200
        assert state.operator_settings == {OV.FRONT_THRESHOLD: 0.1, OV.slot(OV.PULSE_POINTS, "incident"): 14200}
        # typing the computed value back drops the operator's
        assert P.note_operator_setting(state, OV.FRONT_THRESHOLD, 0.08, computed) is None
        assert OV.FRONT_THRESHOLD not in state.operator_settings


class TestToeSearchBounds:
    """The box around the v2 rules' pair: the first automatic search region (R8)."""

    GAUGE = {"gauge_factor": 2.1, "gauge_resistance": 350.0,
             "calibration_voltage": 5.0, "calibration_resistance": 59.0}

    def test_centred_on_the_v2_pair(self, segmented):
        import copy

        from dynamat.mechanical.shpb.core import decision_rules as D

        state = copy.deepcopy(segmented)
        state.equipment_properties = {**state.equipment_properties,
                                      "incident_gauge": self.GAUGE, "transmission_gauge": self.GAUGE}
        bounds_t, bounds_r, centre = P.toe_search_bounds(state)
        strain = D.to_positive_strain(*(state.segmented_pulses[p] for p in P.SPECIMEN_PULSES),
                                      *P.strain_factors(state.equipment_properties))
        assert centre == D.align_v2(*strain).shifts
        half = P.TOE_SEARCH_HALF_WIDTH
        assert bounds_t == (centre[0] - half, centre[0] + half) and bounds_r == (centre[1] - half, centre[1] + half)

    def test_needs_both_gauges(self, segmented):
        assert P.toe_search_bounds(segmented) is None        # no gauge parameters on the state


class TestAutomaticSearchBox:
    """``automatic_search_box``: the toe box, else the geometric one (both routes' new-analysis box)."""

    def test_toe_first_then_geometry(self, segmented, ontology_manager, monkeypatch):
        monkeypatch.setattr(P, "toe_search_bounds", lambda state: ((1, 3), (4, 6), (2, 5)))
        assert P.automatic_search_box(segmented, ontology_manager) == ("toe", (1, 3), (4, 6), (2, 5))
        monkeypatch.setattr(P, "toe_search_bounds", lambda state: None)
        monkeypatch.setattr(P, "expected_shifts", lambda state, om: (1000.0, -500.0))
        region, bounds_t, bounds_r, centre = P.automatic_search_box(segmented, ontology_manager)
        assert region == "geometric" and centre is None
        assert bounds_t[0] < 1000 < bounds_t[1] and bounds_r[0] < -500 < bounds_r[1]
        monkeypatch.setattr(P, "expected_shifts", lambda state, om: None)
        assert P.automatic_search_box(segmented, ontology_manager) is None


# ============================================================================
# The response end (dyn:hasResponseEndIndex, 2026-12-10)
# ============================================================================

END = f"{DYN}hasResponseEndIndex"
FRAME = f"{DYN}hasCenteredSegmentPoints"


class TestResponseEnd:
    """The operator's end of the response: kept with the shifts, cleared by a new length, cut views."""

    @staticmethod
    def _aligned(segmented, form):
        import copy

        from dynamat.mechanical.shpb.io.shift_search import ShiftSearch

        state = copy.deepcopy(segmented)
        state.alignment_form_data = {f"{DYN}hasFrontThreshold": 0.08, **form}
        state.shift_search = ShiftSearch(1300, -1500, "Computed", "Computed")
        P.apply_stored_shifts(state)
        return state

    def test_kept_in_its_frame_and_the_frame_recorded(self, segmented):
        state = self._aligned(segmented, {END: 15000, FRAME: 25000})
        assert P.response_end(state) == 15000
        assert state.alignment_form_data[FRAME] == 25000

    def test_a_caller_given_end_takes_this_frame(self, segmented):
        state = self._aligned(segmented, {END: 15000})
        assert P.response_end(state) == 15000 and state.alignment_form_data[FRAME] == 25000

    def test_another_segment_length_clears_it(self, segmented, caplog):
        given = {END: 15000, FRAME: 20000}
        state = self._aligned(segmented, given)
        assert P.response_end(state) is None and END not in state.alignment_form_data
        assert state.alignment_form_data[FRAME] == 25000
        assert "set in a 20000-point segment" in caplog.text
        assert given[END] == 15000                       # the caller's dict is not touched

    def test_clamped_to_the_segment_and_none_on_elastic(self, segmented):
        state = self._aligned(segmented, {END: 99999})
        assert P.response_end(state) == 25000
        state.is_elastic = True
        assert P.response_end(state) is None

    def test_problems(self, segmented):
        state = self._aligned(segmented, {END: 15000})
        assert P.response_end_problem(state) is None
        front = state.shift_search.front_index
        state.alignment_form_data[END] = front
        assert "before t = 0" in P.response_end_problem(state)
        state.alignment_form_data[END] = 25001
        assert "past the segment" in P.response_end_problem(state)
        state.alignment_form_data[END] = 0
        assert P.response_end_problem(state) is None      # 0: the whole segment
        state.alignment_form_data[END] = 15000
        state.is_elastic = True
        assert "elastic" in P.response_end_problem(state)

    def test_response_results_cut_both_unit_sets(self, segmented):
        state = self._aligned(segmented, {END: 15000})
        state.calculation_results = {"stress_1w": np.arange(25000.0), "tc": 0.9}
        state.calculation_results_si = {"stress_1w": np.arange(25000.0) * 1e6}
        assert len(P.response_results(state)["stress_1w"]) == 15000
        assert P.response_results(state)["tc"] == 0.9
        assert P.response_results(state, si=True)["stress_1w"][-1] == pytest.approx(14999e6)
        state.alignment_form_data.pop(END)
        assert len(P.response_results(state)["stress_1w"]) == 25000
