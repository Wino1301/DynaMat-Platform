"""Unit tests for dynamat.mechanical.shpb.metrics.bridge module.

Two-direction adapter:

- :func:`extract_metrics_inputs` — reads SHPBAnalysisState + stitches
  in SI-converted scalars from ``om.shpb_queries`` lookups.
- :func:`metrics_result_to_form_data` — turns a MetricsResult into the
  InstanceWriter's form-data shape (full URI keys, BNode pattern dicts).
- Private :func:`_extract_striker_velocity_pair` — pulls velocity +
  uncertainty from the shared form-data slot.

Validates that:
- metrics_result_to_form_data: emits card-level scalars
  (hasStagesCompleted / hasScienceWindow*), one quality_measurement
  BNode per non-skipped metric, no label and no flag; a measurement
  carries its metric's window as start_index / end_index and no
  windowSpec label (deprecated 2026-12-28).
- extract_elastic_metrics_inputs: the raw incident window for Stage 1,
  the pulse on the aligned segment [front, front + N_p) for SNR_trs.
- extract_metrics_inputs: raises ValueError on None om; calls
  convert_property_to_si for every scalar; returns the expected key
  set; missing material URI logs warning + returns bar_density=0.0.
- _extract_striker_velocity_pair: bare numeric, QV dict, missing slot.
"""

import logging

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.bridge import (
    _extract_striker_velocity_pair,
    extract_elastic_metrics_inputs,
    extract_metrics_inputs,
    metrics_result_to_form_data,
)
from dynamat.mechanical.shpb.metrics.dataclasses import (
    MetricsResult,
    MetricValue,
    ScienceWindow,
)


# ============================================================================
# Helpers
# ============================================================================

_DYN = "https://dynamat.utep.edu/ontology#"
_DQV = "http://www.w3.org/ns/dqv#"


class _StubNS:
    DYN = type("D", (), {"__str__": lambda s: _DYN})()
    DQV = type("Q", (), {"__str__": lambda s: _DQV})()


class _StubDomainQueries:
    def convert_property_to_si(self, value, prop):
        # Identity — bridge's contract just checks every scalar passes
        # through; per-unit conversion is owned by PropertyUnitResolver
        return value


class _StubSHPBQueries:
    def __init__(self, bar_density=7800.0, material_props=None):
        self._bar_density = bar_density
        self._material_props = material_props or {
            "hasDensity": 7800.0,
            "hasWaveSpeed": 5000.0,
            "hasElasticModulus": 200e9,
            "hasPoissonsRatio": 0.33,
            "hasSpecificHeat": 500.0,
        }

    def get_bar_density(self, uri):
        return self._bar_density

    def get_specimen_material_properties(self, uri):
        return dict(self._material_props)


class _StubOM:
    def __init__(self, bar_density=7800.0, material_props=None):
        self.namespace_manager = _StubNS()
        self.domain_queries = _StubDomainQueries()
        self.shpb_queries = _StubSHPBQueries(bar_density, material_props)


class _StubState:
    """Stand-in for SHPBAnalysisState with the attribute slice bridge reads."""

    def __init__(self, **kwargs):
        self.equipment_properties = kwargs.get('equipment_properties', {})
        self.specimen_data = kwargs.get('specimen_data', {})
        self.calculation_results_si = kwargs.get('calculation_results_si', {})
        self.calculation_results = kwargs.get('calculation_results', {})
        self.raw_df = kwargs.get('raw_df')
        self.time_vector = kwargs.get('time_vector')
        self.sampling_interval = kwargs.get('sampling_interval', 0.001)
        self.alignment_form_data = kwargs.get('alignment_form_data', {})
        self.shift_search = kwargs.get('shift_search')
        self.pulse_characteristics = kwargs.get('pulse_characteristics', {})
        self.detection_form_data = kwargs.get('detection_form_data', {})
        self.equipment_form_data = kwargs.get('equipment_form_data', {})
        self.daq_config = kwargs.get('daq_config', {})

    def get_raw_signal(self, sig_type):
        return None


# ============================================================================
# metrics_result_to_form_data
# ============================================================================

def _make_result(skipped=False, stage=4, with_sw=True, critical=False, window=(15, 85)):
    metrics = {
        "FBC_Plateau": MetricValue(
            name="FBC_Plateau", value=0.95, unit=None,
            assessment="HighTrust", stage=stage, category="X",
            tier="Pass", skipped=skipped, window=window,
        ),
    }
    sw = ScienceWindow(15, 85, 0.15, 0.85) if with_sw else None
    return MetricsResult(
        metrics=metrics,
        critical_failure=critical,
        science_window=sw,
        evaluation_stages_completed=8,
    )


class TestMetricsResultToFormData:
    def test_card_level_scalars(self):
        result = _make_result()
        out = metrics_result_to_form_data(result, "dyn:T1", _StubOM())
        assert out[f"{_DYN}hasStagesCompleted"] == 8

    def test_science_window_indices(self):
        result = _make_result()
        out = metrics_result_to_form_data(result, "dyn:T1", _StubOM())
        assert out[f"{_DYN}hasScienceWindowStart"] == 15
        assert out[f"{_DYN}hasScienceWindowEnd"] == 85

    def test_no_science_window_no_indices(self):
        result = _make_result(with_sw=False)
        out = metrics_result_to_form_data(result, "dyn:T1", _StubOM())
        assert f"{_DYN}hasScienceWindowStart" not in out

    def test_quality_measurement_emitted_per_non_skipped(self):
        result = _make_result()
        out = metrics_result_to_form_data(result, "dyn:T1", _StubOM())
        meas = out[f"{_DQV}hasQualityMeasurement"]
        assert len(meas) == 1
        assert meas[0]['pattern'] == 'quality_measurement'
        assert meas[0]['metric'] == "dyn:Metric_FBC_Plateau"
        assert meas[0]['value'] == 0.95
        assert meas[0]['computed_on'] == "dyn:T1"

    def test_skipped_metric_not_emitted(self):
        result = _make_result(skipped=True)
        out = metrics_result_to_form_data(result, "dyn:T1", _StubOM())
        meas = out[f"{_DQV}hasQualityMeasurement"]
        assert meas == []

    @pytest.mark.parametrize("stage", [1, 4, 6])
    def test_window_written_as_indices(self, stage):
        """Every stage's window, not Stage 4's alone (H49, 2026-12-28)."""
        result = _make_result(stage=stage, window=(4802, 19002))
        meas = metrics_result_to_form_data(result, "dyn:T1", _StubOM())[f"{_DQV}hasQualityMeasurement"][0]
        assert (meas['start_index'], meas['end_index']) == (4802, 19002)

    def test_no_window_no_indices(self):
        result = _make_result(stage=2, window=None)
        meas = metrics_result_to_form_data(result, "dyn:T1", _StubOM())[f"{_DQV}hasQualityMeasurement"][0]
        assert 'start_index' not in meas and 'end_index' not in meas

    def test_no_window_label(self):
        """dyn:windowSpec is deprecated: no new measurement carries it."""
        result = _make_result(stage=4, with_sw=True)
        meas = metrics_result_to_form_data(result, "dyn:T1", _StubOM())[f"{_DQV}hasQualityMeasurement"][0]
        assert 'window' not in meas

    @pytest.mark.parametrize("critical", [False, True])
    def test_nothing_judges_the_test(self, critical):
        """The card holds metrics and their window; no label, no flag (2026-12-28)."""
        out = metrics_result_to_form_data(_make_result(critical=critical), "dyn:T1", _StubOM())
        assert set(out) == {
            f"{_DYN}hasStagesCompleted", f"{_DYN}hasScienceWindowStart",
            f"{_DYN}hasScienceWindowEnd", f"{_DQV}hasQualityMeasurement",
        }

    def test_metric_with_uncertainty(self):
        m = MetricValue(
            name="X", value=1.0, unit="unit:K",
            assessment="X", stage=6, category="C", tier="Pass",
            uncertainty=0.1,
        )
        result = MetricsResult(
            metrics={"X": m}, critical_failure=False,
            science_window=None, evaluation_stages_completed=8,
        )
        out = metrics_result_to_form_data(result, "dyn:T1", _StubOM())
        meas = out[f"{_DQV}hasQualityMeasurement"][0]
        assert meas['unit'] == "unit:K"
        assert meas['uncertainty'] == 0.1


# ============================================================================
# extract_metrics_inputs
# ============================================================================

class TestExtractMetricsInputs:
    def test_raises_on_none_om(self):
        with pytest.raises(ValueError, match="ontology_manager"):
            extract_metrics_inputs(_StubState(), None)

    def test_returns_dict_with_expected_keys(self):
        state = _StubState(
            equipment_properties={
                'incident_bar': {
                    'wave_speed': 5000.0, 'elastic_modulus': 200e9,
                    'diameter': 0.012, 'cross_section': 1.13e-4,
                    'length': 1.5, 'material_uri': 'dyn:SS316',
                },
                'striker_bar': {'length': 0.3},
                'incident_gauge': {'distance_from_specimen': 1.0},
            },
            specimen_data={
                f'{_DYN}hasOriginalHeight': {'value': 5e-3},
                f'{_DYN}hasOriginalDiameter': {'value': 5e-3},
                f'{_DYN}hasOriginalCrossSection': {'value': 1.96e-5},
                f'{_DYN}hasMaterial': 'dyn:SS316',
            },
            calculation_results_si={
                'incident_windowed': np.zeros(100),
                'transmitted_windowed': np.zeros(100),
                'reflected_windowed': np.zeros(100),
                'stress_1w': np.zeros(100),
                'time_windowed': np.arange(100) * 1e-7,
            },
            sampling_interval=0.001,
        )
        out = extract_metrics_inputs(state, _StubOM())
        # Sample a few essential kwargs
        for key in (
            'raw_signals', 'time', 'sampling_interval', 'specimen_length',
            'specimen_diameter', 'bar_diameter', 'bar_wave_speed',
            'pulse_start_idx', 'pulse_end_idx',
            'aligned_incident', 'stress_1w',
        ):
            assert key in out

    def test_missing_bar_material_uri_warns_and_zero_density(self, caplog):
        state = _StubState(
            equipment_properties={
                'incident_bar': {
                    'wave_speed': 5000.0, 'elastic_modulus': 200e9,
                    'cross_section': 1e-4, 'material_uri': None,
                },
                'striker_bar': {'length': 0.3},
                'incident_gauge': {'distance_from_specimen': 1.0},
            },
            specimen_data={
                f'{_DYN}hasOriginalHeight': {'value': 5e-3},
            },
        )
        with caplog.at_level(logging.WARNING):
            out = extract_metrics_inputs(state, _StubOM())
        assert out['bar_density'] == 0.0
        assert any('bar density unavailable' in r.message for r in caplog.records)

    def test_missing_specimen_material_warns(self, caplog):
        state = _StubState(
            equipment_properties={
                'incident_bar': {'material_uri': 'dyn:SS316', 'wave_speed': 5000.0},
                'striker_bar': {'length': 0.3},
                'incident_gauge': {'distance_from_specimen': 1.0},
            },
            specimen_data={
                f'{_DYN}hasOriginalHeight': {'value': 5e-3},
                # no hasMaterial
            },
        )
        with caplog.at_level(logging.WARNING):
            extract_metrics_inputs(state, _StubOM())
        assert any('material URI missing' in r.message for r in caplog.records)

    def test_pulse_boundaries_from_the_front_index(self):
        from dynamat.mechanical.shpb.io.shift_search import ShiftSearch

        state = _StubState(
            equipment_properties={
                'incident_bar': {'material_uri': 'dyn:SS316'},
                'striker_bar': {'length': 0.3},
                'incident_gauge': {'distance_from_specimen': 1.0},
            },
            specimen_data={f'{_DYN}hasMaterial': 'dyn:SS316'},
            calculation_results_si={'stress_1w': np.zeros(1000)},
            shift_search=ShiftSearch(0, 0, "Computed", "Computed", front_index=250),
            pulse_characteristics={'pulse_points': 500},
        )
        out = extract_metrics_inputs(state, _StubOM())
        assert out['pulse_start_idx'] == 250
        assert out['pulse_end_idx'] == 750

    def test_an_operator_pulse_points_record_ends_the_pulse_at_its_value(self):
        """The pulse ends at front + the incident pulse points in effect (the operator's 420, not 2L/C 500).

        User decision 2026-10-19: the metrics follow the value in effect
        (``pipeline.effective_pulse_points``) on every route.
        """
        from dynamat.mechanical.shpb.io.shift_search import ShiftSearch

        state = _StubState(
            equipment_properties={
                'incident_bar': {'material_uri': 'dyn:SS316'},
                'striker_bar': {'length': 0.3},
                'incident_gauge': {'distance_from_specimen': 1.0},
            },
            specimen_data={f'{_DYN}hasMaterial': 'dyn:SS316'},
            calculation_results_si={'stress_1w': np.zeros(1000)},
            shift_search=ShiftSearch(0, 0, "Computed", "Computed", front_index=250),
            pulse_characteristics={'pulse_points': 500},
            detection_form_data={'incident': {f'{_DYN}hasPulsePoints': {'value': 420.0}}},
        )
        assert extract_metrics_inputs(state, _StubOM())['pulse_end_idx'] == 250 + 420

    @pytest.mark.parametrize("shift, expected", [(-40, 59), (35, 99), (None, 99)])
    def test_transmitted_end_skips_a_negative_shift_fill(self, shift, expected):
        from dynamat.mechanical.shpb.io.shift_search import ShiftSearch

        search = None if shift is None else ShiftSearch(shift, 0, "Computed", "Computed")
        state = _StubState(
            equipment_properties={
                'incident_bar': {'material_uri': 'dyn:SS316'},
                'striker_bar': {'length': 0.3},
                'incident_gauge': {'distance_from_specimen': 1.0},
            },
            specimen_data={f'{_DYN}hasMaterial': 'dyn:SS316'},
            calculation_results_si={'transmitted_windowed': np.zeros(100)},
            shift_search=search,
        )
        assert extract_metrics_inputs(state, _StubOM())['transmitted_end_idx'] == expected

    def test_empty_arrays_substitute_for_missing(self):
        state = _StubState(
            equipment_properties={
                'incident_bar': {'material_uri': 'dyn:SS316'},
                'striker_bar': {'length': 0.3},
                'incident_gauge': {},
            },
            specimen_data={},
        )
        out = extract_metrics_inputs(state, _StubOM())
        # Missing arrays return empty np arrays, not None
        assert isinstance(out['aligned_incident'], np.ndarray)
        assert len(out['aligned_incident']) == 0
        assert isinstance(out['stress_1w'], np.ndarray)
        assert len(out['stress_1w']) == 0


# ============================================================================
# _extract_striker_velocity_pair
# ============================================================================

class _Search:
    def __init__(self, front_index):
        self.front_index = front_index


class TestExtractElasticMetricsInputs:
    """Two pulse ranges, one per array: Stage 1 on the raw record, SNR_trs on the segment."""

    @staticmethod
    def _state(front_index=200, pulse_points=600):
        state = _StubState(
            calculation_results_si={'time_windowed': np.arange(1000) * 1e-7},
            pulse_characteristics={'pulse_points': pulse_points},
            shift_search=_Search(front_index) if front_index is not None else None,
        )
        state.aligned_pulses = {'incident': np.zeros(1000), 'transmitted': np.zeros(1000)}
        state.pulse_windows = {'incident': (32000, 32600)}
        return state

    def test_raw_window_for_stage_1_segment_pulse_for_snr(self):
        out = extract_elastic_metrics_inputs(self._state(), _StubOM())
        assert (out['pulse_start_idx'], out['pulse_end_idx']) == (32000, 32600)
        assert (out['segment_pulse_start_idx'], out['segment_pulse_end_idx']) == (200, 800)

    def test_segment_pulse_stops_at_the_segment_end(self):
        out = extract_elastic_metrics_inputs(self._state(front_index=700), _StubOM())
        assert (out['segment_pulse_start_idx'], out['segment_pulse_end_idx']) == (700, 1000)

    def test_no_front_no_segment_pulse(self):
        out = extract_elastic_metrics_inputs(self._state(front_index=None), _StubOM())
        assert out['segment_pulse_start_idx'] is None and out['segment_pulse_end_idx'] is None


class TestStrikerVelocityPair:
    def test_bare_numeric(self):
        state = _StubState(
            equipment_form_data={f'{_DYN}hasStrikerVelocity': 25.0},
        )
        v, u = _extract_striker_velocity_pair(state, _DYN)
        assert v == 25.0
        assert u is None

    def test_qv_dict_with_uncertainty(self):
        state = _StubState(
            equipment_form_data={
                f'{_DYN}hasStrikerVelocity': {
                    'value': 25.0, 'uncertainty': 0.5,
                }
            },
        )
        v, u = _extract_striker_velocity_pair(state, _DYN)
        assert v == 25.0
        assert u == 0.5

    def test_missing_slot_returns_none_pair(self):
        state = _StubState(equipment_form_data={})
        v, u = _extract_striker_velocity_pair(state, _DYN)
        assert v is None
        assert u is None

    def test_none_form_data_returns_none_pair(self):
        state = _StubState(equipment_form_data=None)
        v, u = _extract_striker_velocity_pair(state, _DYN)
        assert v is None
        assert u is None
