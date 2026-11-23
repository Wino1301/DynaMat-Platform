"""Unit tests for dynamat.mechanical.shpb.metrics.stage_2_preconditions module.

Pins the 5 setup-derived evaluators (GDI / IMR / SRI / DSI / TC) that
always run regardless of Stage 0 outcome.

Validates that:
- GDI: L/D actual vs Davies-Hunter minimum (sqrt(3·ν/4)); default
  ν=0.33; context carries the threshold breakdown; invalid dims skip.
- IMR: ρ·c·A ratio specimen / bar; falls back to c_s = sqrt(E/ρ);
  invalid bar / specimen properties skip.
- SRI: d_gauge_free_end / L_striker; banded via assess_sri; None or
  invalid striker length skip.
- DSI: d_bar / λ_dominant where λ = c · t_rise (10%–85% of peak);
  zero rise time / peak / pulse skip.
- TC: plateau mean transmitted / plateau mean incident (central half
  of the incident's span above 50 % of its peak); banded via
  assess_tc; short pulses / zero incident skip; a ringing incident
  peak does not lower it.
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.stage_2_preconditions import (
    calculate_dispersion_severity,
    calculate_geometry_deviation,
    calculate_impedance_ratio,
    calculate_secondary_reflection,
    calculate_transmission_coefficient,
)


# ============================================================================
# calculate_geometry_deviation (GDI)
# ============================================================================

class TestGeometryDeviation:
    def test_optimal_geometry_pass(self):
        # L/D = 1.0, davies minimum = sqrt(3*0.33/4) ≈ 0.497
        result = calculate_geometry_deviation(
            specimen_length=0.005, specimen_diameter=0.005,
            specimen_poissons_ratio=0.33,
        )
        assert result.name == "GDI"
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"
        assert result.assessment == "NearOptimalGeometry"

    def test_inertia_risk_failed(self):
        # L/D = 0.2 < 0.497 → InertiaRisk
        result = calculate_geometry_deviation(0.001, 0.005, 0.33)
        assert result.value == pytest.approx(0.2)
        assert result.tier == "Failed"
        assert result.assessment == "InertiaRisk"

    def test_default_poisson_when_none(self):
        result = calculate_geometry_deviation(0.005, 0.005, None)
        assert result.context["poissons_ratio_used"] == 0.33

    def test_threshold_in_context(self):
        result = calculate_geometry_deviation(0.005, 0.005, 0.33)
        assert result.context["ld_minimum_davies_hunter"] == pytest.approx(
            math.sqrt(3 * 0.33 / 4)
        )

    def test_zero_diameter_skipped(self):
        result = calculate_geometry_deviation(0.005, 0.0, 0.33)
        assert result.skipped is True

    def test_negative_length_skipped(self):
        result = calculate_geometry_deviation(-0.005, 0.005, 0.33)
        assert result.skipped is True


# ============================================================================
# calculate_impedance_ratio (IMR)
# ============================================================================

class TestImpedanceRatio:
    def test_well_matched(self):
        # ρ_s·c_s·A_s = ρ_b·c_b·A_b
        result = calculate_impedance_ratio(
            specimen_density=7800.0, specimen_wave_speed=5000.0,
            specimen_area=1e-4, specimen_elastic_modulus=None,
            bar_density=7800.0, bar_wave_speed=5000.0, bar_area=1e-4,
        )
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"

    def test_specimen_dominant(self):
        # Specimen 3x bar → SpecimenDominant
        result = calculate_impedance_ratio(
            specimen_density=20000.0, specimen_wave_speed=5000.0,
            specimen_area=1e-4, specimen_elastic_modulus=None,
            bar_density=7800.0, bar_wave_speed=5000.0, bar_area=1e-4,
        )
        assert result.value > 2.0
        assert result.tier == "Failed"

    def test_derive_wave_speed_from_modulus(self):
        # c = sqrt(E/ρ) = sqrt(200e9 / 7800) ≈ 5063
        result = calculate_impedance_ratio(
            specimen_density=7800.0, specimen_wave_speed=None,
            specimen_area=1e-4, specimen_elastic_modulus=200e9,
            bar_density=7800.0, bar_wave_speed=5063.0, bar_area=1e-4,
        )
        assert result.value == pytest.approx(1.0, rel=1e-2)

    def test_no_c_no_e_skipped(self):
        result = calculate_impedance_ratio(
            specimen_density=7800.0, specimen_wave_speed=None,
            specimen_area=1e-4, specimen_elastic_modulus=None,
            bar_density=7800.0, bar_wave_speed=5000.0, bar_area=1e-4,
        )
        assert result.skipped is True

    def test_zero_specimen_density_skipped(self):
        result = calculate_impedance_ratio(
            specimen_density=0.0, specimen_wave_speed=5000.0,
            specimen_area=1e-4, specimen_elastic_modulus=None,
            bar_density=7800.0, bar_wave_speed=5000.0, bar_area=1e-4,
        )
        assert result.skipped is True

    def test_zero_bar_density_skipped(self):
        result = calculate_impedance_ratio(
            specimen_density=7800.0, specimen_wave_speed=5000.0,
            specimen_area=1e-4, specimen_elastic_modulus=None,
            bar_density=0.0, bar_wave_speed=5000.0, bar_area=1e-4,
        )
        assert result.skipped is True


# ============================================================================
# calculate_secondary_reflection (SRI)
# ============================================================================

class TestSecondaryReflection:
    def test_no_risk_pass(self):
        # SRI = 1.0 / 0.3 = 3.33 > 1.5
        result = calculate_secondary_reflection(1.0, 5000.0, 0.3)
        assert result.value == pytest.approx(1.0 / 0.3)
        assert result.tier == "Pass"

    def test_overlap_failed(self):
        # SRI = 0.2 / 0.5 = 0.4 ≤ 1.0
        result = calculate_secondary_reflection(0.2, 5000.0, 0.5)
        assert result.tier == "Failed"

    def test_late_contamination_acceptable(self):
        # SRI = 0.65 / 0.5 = 1.3 → Acceptable
        result = calculate_secondary_reflection(0.65, 5000.0, 0.5)
        assert result.tier == "Acceptable"

    def test_none_gauge_skipped(self):
        result = calculate_secondary_reflection(None, 5000.0, 0.3)
        assert result.skipped is True

    def test_zero_striker_skipped(self):
        result = calculate_secondary_reflection(1.0, 5000.0, 0.0)
        assert result.skipped is True


# ============================================================================
# calculate_dispersion_severity (DSI)
# ============================================================================

class TestDispersionSeverity:
    def test_typical_pulse_passes(self):
        # Build a 100-sample pulse with linear rise from 0 to 1 over
        # 50 samples — 10–85% rise takes 0.85*50 - 0.10*50 = 37.5 samples.
        # At dt=1e-7, t_rise = 37.5e-7 = 3.75e-6 s
        # λ = 5000 * 3.75e-6 = 0.01875 m → DSI = 0.012 / 0.01875 = 0.64 → Failed
        pulse = np.concatenate([
            np.linspace(0, 1, 50),
            np.linspace(1, 0, 50),
        ])
        t = np.arange(100) * 1e-7
        result = calculate_dispersion_severity(
            pulse, t, bar_diameter=0.012, bar_wave_speed=5000.0
        )
        assert not math.isnan(result.value)
        # context has both keys
        assert "rise_time_s" in result.context
        assert "lambda_dominant_m" in result.context

    def test_zero_bar_diameter_skipped(self):
        pulse = np.linspace(0, 1, 100)
        t = np.arange(100) * 1e-7
        result = calculate_dispersion_severity(pulse, t, 0.0, 5000.0)
        assert result.skipped is True

    def test_negative_wave_speed_skipped(self):
        pulse = np.linspace(0, 1, 100)
        t = np.arange(100) * 1e-7
        result = calculate_dispersion_severity(pulse, t, 0.012, -5000.0)
        assert result.skipped is True

    def test_short_pulse_skipped(self):
        result = calculate_dispersion_severity(
            np.array([0.1, 0.2]), np.array([0.0, 1e-7]),
            0.012, 5000.0,
        )
        assert result.skipped is True

    def test_zero_amplitude_skipped(self):
        result = calculate_dispersion_severity(
            np.zeros(100), np.arange(100) * 1e-7, 0.012, 5000.0
        )
        assert result.skipped is True

    def test_metric_name_passthrough(self):
        pulse = np.concatenate([np.linspace(0, 1, 50), np.linspace(1, 0, 50)])
        t = np.arange(100) * 1e-7
        result = calculate_dispersion_severity(
            pulse, t, 0.012, 5000.0, metric_name="DSI_trs"
        )
        assert result.name == "DSI_trs"

    def test_indistinct_thresholds_skipped(self):
        # Constant peak → idx_low == idx_high
        pulse = np.full(100, 0.5)
        pulse[0] = 0  # so peak > 0
        t = np.arange(100) * 1e-7
        result = calculate_dispersion_severity(pulse, t, 0.012, 5000.0)
        assert result.skipped is True


# ============================================================================
# calculate_transmission_coefficient (TC)
# ============================================================================

class TestTransmissionCoefficient:
    def test_equal_peaks_excellent(self):
        inc = np.sin(np.linspace(0, np.pi, 100))
        trs = np.sin(np.linspace(0, np.pi, 100))
        result = calculate_transmission_coefficient(inc, trs)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"
        assert result.assessment == "ExcellentTransmission"

    def test_partial_transmission_acceptable(self):
        inc = np.sin(np.linspace(0, np.pi, 100))
        trs = 0.92 * np.sin(np.linspace(0, np.pi, 100))
        result = calculate_transmission_coefficient(inc, trs)
        assert result.tier == "Acceptable"

    def test_significant_loss_failed(self):
        inc = np.sin(np.linspace(0, np.pi, 100))
        trs = 0.5 * np.sin(np.linspace(0, np.pi, 100))
        result = calculate_transmission_coefficient(inc, trs)
        assert result.tier == "Failed"

    def test_overestimation_failed(self):
        inc = np.sin(np.linspace(0, np.pi, 100))
        trs = 1.3 * np.sin(np.linspace(0, np.pi, 100))
        result = calculate_transmission_coefficient(inc, trs)
        assert result.tier == "Failed"
        assert result.value == pytest.approx(1.3)

    def test_context_has_plateaus_and_peaks(self):
        inc = np.sin(np.linspace(0, np.pi, 100))
        trs = 0.9 * np.sin(np.linspace(0, np.pi, 100))
        result = calculate_transmission_coefficient(inc, trs)
        ctx = result.context
        assert ctx["peak_incident"] == pytest.approx(1.0, rel=1e-3)
        assert ctx["peak_transmitted"] == pytest.approx(0.9, rel=1e-3)
        assert ctx["plateau_transmitted"] / ctx["plateau_incident"] == pytest.approx(0.9)
        # The central half of the span above 50 % of the peak (samples 17-82 of a half sine).
        assert 30 <= ctx["plateau_start_idx"] < ctx["plateau_end_idx"] <= 70

    def test_ringing_incident_peak_does_not_lower_tc(self):
        # An unshaped incident pulse rings on its plateau (peak 15 % over it)
        # while the transmitted pulse arrives smooth: the plateaus transmit
        # 0.96, the peak ratio would read 0.83 (ELASTIC_SHPB_20261120_*).
        n = 1000
        inc = np.zeros(n)
        inc[100:900] = 1.0
        inc[720:900] += 0.15 * np.sin(np.linspace(0, 4 * np.pi, 180)) ** 2  # late in the pulse, as recorded
        trs = np.zeros(n)
        trs[100:900] = 0.96
        result = calculate_transmission_coefficient(inc, trs)
        assert result.context["peak_transmitted"] / result.context["peak_incident"] == pytest.approx(0.835, abs=0.01)
        assert result.value == pytest.approx(0.96, abs=0.01)
        assert result.tier == "Pass"

    def test_short_incident_skipped(self):
        result = calculate_transmission_coefficient(
            np.array([0.1, 0.2]), np.sin(np.linspace(0, np.pi, 100))
        )
        assert result.skipped is True

    def test_short_transmitted_skipped(self):
        result = calculate_transmission_coefficient(
            np.sin(np.linspace(0, np.pi, 100)), np.array([0.1])
        )
        assert result.skipped is True

    def test_zero_incident_skipped(self):
        result = calculate_transmission_coefficient(
            np.zeros(100), np.sin(np.linspace(0, np.pi, 100))
        )
        assert result.skipped is True

    def test_uses_absolute_peak(self):
        # Negative-going pulse should compute same TC
        inc = -np.sin(np.linspace(0, np.pi, 100))
        trs = -np.sin(np.linspace(0, np.pi, 100))
        result = calculate_transmission_coefficient(inc, trs)
        assert result.value == pytest.approx(1.0)
