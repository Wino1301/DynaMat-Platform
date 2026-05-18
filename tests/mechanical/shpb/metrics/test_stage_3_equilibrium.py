"""Unit tests for dynamat.mechanical.shpb.metrics.stage_3_equilibrium module.

Pins five Stage-3 evaluators (T_eq / IOD / EYR / REI / VCI_vel)
covering the equilibrium + timing checks of the SHPB pipeline.

Validates that:
- T_eq: finds sustained-FBC onset, returns full-duration on
  never-equilibrium, skip on insufficient / zero stress.
- IOD: returns Informational tier (never Pass/Fail), populates
  context with onset_time_s + onset_idx when detected, all four
  guard branches skip cleanly.
- EYR: reads IOD.context['onset_time_s'], banding cascade
  (>1.0 Pass / ≥0.8 Acceptable / else Failed), all 4 skip paths.
- REI: n_actual = c·T/(2L), derives c_s from E/ρ when missing,
  context carries n_actual + n_required.
- VCI_vel: (c·0.9·peak) / (v_striker/2), uncertainty RSS, banding via
  assess_vci_vel.
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import MetricValue
from dynamat.mechanical.shpb.metrics.stage_3_equilibrium import (
    calculate_equilibrium_yield_ratio,
    calculate_inelastic_onset,
    calculate_reverberation_index,
    calculate_time_to_equilibrium,
    calculate_velocity_consistency,
)


# ============================================================================
# calculate_time_to_equilibrium (T_eq)
# ============================================================================

class TestTimeToEquilibrium:
    def test_sustained_equilibrium_passes(self):
        # 1w and 3w identical → FBC = 1.0 throughout
        stress = np.linspace(0, 100e6, 1000)
        time = np.arange(1000) * 1e-7
        result = calculate_time_to_equilibrium(stress, stress, time)
        assert result.tier == "Pass"
        assert result.assessment == "EquilibriumAchieved"
        assert result.unit == "unit:SEC"

    def test_never_equilibrium_failed(self):
        # 1w and 3w wildly different magnitudes — FBC uses abs() so
        # we need actually-disparate magnitudes (not just signs)
        s1 = np.linspace(0, 100e6, 1000)
        s3 = np.linspace(0, 25e6, 1000)  # 4x smaller
        time = np.arange(1000) * 1e-7
        result = calculate_time_to_equilibrium(s1, s3, time)
        assert result.tier == "Failed"
        assert result.assessment == "EquilibriumNotAchieved"

    def test_short_data_skipped(self):
        result = calculate_time_to_equilibrium(
            np.zeros(5), np.zeros(5), np.zeros(5)
        )
        assert result.skipped is True

    def test_zero_peak_skipped(self):
        # All zero stress → peak=0
        result = calculate_time_to_equilibrium(
            np.zeros(1000), np.zeros(1000), np.arange(1000) * 1e-7
        )
        assert result.skipped is True

    def test_none_input_skipped(self):
        result = calculate_time_to_equilibrium(None, np.zeros(1000), np.zeros(1000))
        assert result.skipped is True


# ============================================================================
# calculate_inelastic_onset (IOD)
# ============================================================================

class TestInelasticOnset:
    def test_missing_data_skipped(self):
        result = calculate_inelastic_onset(
            None, np.zeros(100), np.zeros(100), np.zeros(100),
            1e-4, 5000.0, 200e9, np.zeros(100),
        )
        assert result.skipped is True
        assert result.tier == "Informational"

    def test_short_data_skipped(self):
        # n < 100 → skip
        n = 50
        result = calculate_inelastic_onset(
            np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
            1e-4, 5000.0, 200e9, np.arange(n) * 1e-7,
        )
        assert result.skipped is True

    def test_zero_energy_returns_informational(self):
        # Zero incident → e_inc_cum = 0 → no valid samples
        n = 300
        result = calculate_inelastic_onset(
            np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
            1e-4, 5000.0, 200e9, np.arange(n) * 1e-7,
        )
        # Tier always informational, NaN value or unset
        assert result.tier == "Informational"

    def test_tier_always_informational(self):
        n = 300
        result = calculate_inelastic_onset(
            np.full(n, 1e-3), np.full(n, 5e-4), np.full(n, 4e-4),
            np.linspace(0, 0.1, n),
            1e-4, 5000.0, 200e9, np.arange(n) * 1e-7,
        )
        assert result.tier == "Informational"
        assert result.assessment == "Informational"


# ============================================================================
# calculate_equilibrium_yield_ratio (EYR)
# ============================================================================

def _iod_with_onset_time(t_s):
    return MetricValue(
        name="IOD", value=0.01, unit=None,
        assessment="Informational", stage=3,
        category="StructuralEquilibrium", tier="Informational",
        context={"onset_time_s": t_s, "onset_idx": 100},
    )


class TestEquilibriumYieldRatio:
    def test_yield_after_equilibrium_pass(self):
        # t_yield = 2e-6, t_eq = 1e-6 → EYR = 2.0 > 1.0 → Pass
        result = calculate_equilibrium_yield_ratio(
            t_eq=1e-6, iod_metric=_iod_with_onset_time(2e-6)
        )
        assert result.value == pytest.approx(2.0)
        assert result.tier == "Pass"
        assert result.assessment == "ElasticDataValid"

    def test_yield_near_equilibrium_acceptable(self):
        # 0.85e-6 / 1e-6 = 0.85
        result = calculate_equilibrium_yield_ratio(
            t_eq=1e-6, iod_metric=_iod_with_onset_time(0.85e-6)
        )
        assert result.tier == "Acceptable"

    def test_yield_before_equilibrium_failed(self):
        # 0.5e-6 / 1e-6 = 0.5
        result = calculate_equilibrium_yield_ratio(
            t_eq=1e-6, iod_metric=_iod_with_onset_time(0.5e-6)
        )
        assert result.tier == "Failed"

    def test_zero_t_eq_skipped(self):
        result = calculate_equilibrium_yield_ratio(
            t_eq=0.0, iod_metric=_iod_with_onset_time(1e-6)
        )
        assert result.skipped is True

    def test_nan_t_eq_skipped(self):
        result = calculate_equilibrium_yield_ratio(
            t_eq=float('nan'), iod_metric=_iod_with_onset_time(1e-6)
        )
        assert result.skipped is True

    def test_none_iod_skipped(self):
        result = calculate_equilibrium_yield_ratio(t_eq=1e-6, iod_metric=None)
        assert result.skipped is True

    def test_skipped_iod_skipped(self):
        bad = MetricValue(
            name="IOD", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="X", tier="Skipped",
            skipped=True, skip_reason="x",
        )
        result = calculate_equilibrium_yield_ratio(t_eq=1e-6, iod_metric=bad)
        assert result.skipped is True

    def test_iod_without_onset_time_skipped(self):
        no_ctx = MetricValue(
            name="IOD", value=0.01, unit=None,
            assessment="Informational", stage=3,
            category="X", tier="Informational",
            context={},
        )
        result = calculate_equilibrium_yield_ratio(t_eq=1e-6, iod_metric=no_ctx)
        assert result.skipped is True


# ============================================================================
# calculate_reverberation_index (REI)
# ============================================================================

class TestReverberationIndex:
    def test_typical_pass(self):
        # c_s = 5000, T_eq = 1e-6, L_s = 5e-3 → n_actual = 0.5 → REI = 0.167
        result = calculate_reverberation_index(
            t_eq=1e-6, specimen_length=5e-3,
            specimen_wave_speed=5000.0,
            specimen_elastic_modulus=None, specimen_density=None,
        )
        assert result.value == pytest.approx(0.5 / 3)
        assert result.context["n_actual"] == pytest.approx(0.5)
        assert result.context["n_required"] == 3

    def test_high_rei_passes(self):
        # n_actual > 3 → REI > 1
        result = calculate_reverberation_index(
            t_eq=1e-5, specimen_length=5e-3, specimen_wave_speed=5000.0,
            specimen_elastic_modulus=None, specimen_density=None,
        )
        # n_actual = 5000 * 1e-5 / (2 * 5e-3) = 5, REI = 5/3 ≈ 1.67
        assert result.value == pytest.approx(5/3)
        assert result.tier == "Pass"

    def test_derives_c_from_e_and_rho(self):
        # c = sqrt(200e9 / 7800) ≈ 5063
        result = calculate_reverberation_index(
            t_eq=1e-5, specimen_length=5e-3,
            specimen_wave_speed=None,
            specimen_elastic_modulus=200e9, specimen_density=7800.0,
        )
        assert result.context["n_actual"] == pytest.approx(5.063, rel=0.01)

    def test_zero_t_eq_skipped(self):
        result = calculate_reverberation_index(
            t_eq=0.0, specimen_length=5e-3,
            specimen_wave_speed=5000.0,
            specimen_elastic_modulus=None, specimen_density=None,
        )
        assert result.skipped is True

    def test_nan_t_eq_skipped(self):
        result = calculate_reverberation_index(
            t_eq=float('nan'), specimen_length=5e-3,
            specimen_wave_speed=5000.0,
            specimen_elastic_modulus=None, specimen_density=None,
        )
        assert result.skipped is True

    def test_no_c_no_e_skipped(self):
        result = calculate_reverberation_index(
            t_eq=1e-6, specimen_length=5e-3,
            specimen_wave_speed=None,
            specimen_elastic_modulus=None, specimen_density=None,
        )
        assert result.skipped is True

    def test_zero_specimen_length_skipped(self):
        result = calculate_reverberation_index(
            t_eq=1e-6, specimen_length=0.0,
            specimen_wave_speed=5000.0,
            specimen_elastic_modulus=None, specimen_density=None,
        )
        assert result.skipped is True

    def test_custom_n_required(self):
        result = calculate_reverberation_index(
            t_eq=1e-5, specimen_length=5e-3, specimen_wave_speed=5000.0,
            specimen_elastic_modulus=None, specimen_density=None,
            n_required=5,
        )
        assert result.context["n_required"] == 5
        assert result.value == pytest.approx(5.0 / 5)


# ============================================================================
# calculate_velocity_consistency (VCI_vel)
# ============================================================================

class TestVelocityConsistency:
    def test_well_matched(self):
        # peak_strain = 0.001, c = 5000 → v_est = 5000 * 0.9 * 0.001 = 4.5
        # v_striker = 10 → expected = 5; ratio = 4.5/5 = 0.9 → Pass
        pulse = np.full(100, 0.001)
        pulse[0] = 0
        result = calculate_velocity_consistency(
            pulse, bar_wave_speed=5000.0, striker_velocity=10.0
        )
        assert result.value == pytest.approx(0.9)
        assert result.tier == "Pass"

    def test_context_has_velocities(self):
        pulse = np.full(100, 0.001)
        pulse[0] = 0
        result = calculate_velocity_consistency(
            pulse, bar_wave_speed=5000.0, striker_velocity=10.0
        )
        assert result.context["v_estimated_m_s"] == pytest.approx(4.5)
        assert result.context["v_striker_m_s"] == pytest.approx(10.0)

    def test_velocity_mismatch_failed(self):
        # peak = 0.01 → v_est = 5000*0.9*0.01 = 45; v_str/2 = 5 → 9 → Failed
        pulse = np.full(100, 0.01)
        pulse[0] = 0
        result = calculate_velocity_consistency(
            pulse, bar_wave_speed=5000.0, striker_velocity=10.0
        )
        assert result.tier == "Failed"

    def test_none_striker_skipped(self):
        pulse = np.full(100, 0.001)
        result = calculate_velocity_consistency(
            pulse, bar_wave_speed=5000.0, striker_velocity=None
        )
        assert result.skipped is True

    def test_zero_striker_skipped(self):
        result = calculate_velocity_consistency(
            np.full(100, 0.001), bar_wave_speed=5000.0, striker_velocity=0.0
        )
        assert result.skipped is True

    def test_short_pulse_skipped(self):
        result = calculate_velocity_consistency(
            np.array([0.001, 0.002]),
            bar_wave_speed=5000.0, striker_velocity=10.0,
        )
        assert result.skipped is True

    def test_zero_pulse_skipped(self):
        result = calculate_velocity_consistency(
            np.zeros(100), bar_wave_speed=5000.0, striker_velocity=10.0
        )
        assert result.skipped is True

    def test_uncertainty_rss(self):
        pulse = np.full(100, 0.001)
        pulse[0] = 0
        result = calculate_velocity_consistency(
            pulse, bar_wave_speed=5000.0, striker_velocity=10.0,
            striker_velocity_unc=0.1, velocity_rel_unc=0.02,
        )
        # rel_unc = sqrt(0.02² + (0.1/10)²) = sqrt(0.0004 + 0.0001) = sqrt(5e-4)
        rel = math.sqrt(0.02 ** 2 + (0.1 / 10) ** 2)
        assert result.uncertainty == pytest.approx(result.value * rel)
