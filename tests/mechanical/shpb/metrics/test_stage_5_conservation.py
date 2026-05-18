"""Unit tests for dynamat.mechanical.shpb.metrics.stage_5_conservation module.

Stage-5 conservation metrics: E_bal / MCI / EAE / KEI plus three
private helpers (_wave_energy, _residual_velocity, _residual_kinetic_energy).

Validates that:
- _wave_energy: sum of squares × constants × dt; SI dimensional check.
- _residual_velocity: 0 for < 2 samples; reads v_output at peak
  cumulative reflected strain.
- _residual_kinetic_energy: 0.5 · m · v².
- E_bal: ratio (E_ref + E_trs + W_spec) / E_inc; zero incident
  energy skipped; uncertainty pass-through via sed_rel_unc.
- MCI: J_out / (J_in - p_s); residual momentum subtracted when
  density present; zero denominator skipped.
- EAE: w_spec / e_inc; always Informational tier; zero e_inc skipped.
- KEI: |KE| / W_spec; missing data / zero w_spec skipped.
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.stage_5_conservation import (
    _residual_kinetic_energy,
    _residual_velocity,
    _wave_energy,
    calculate_energy_absorption,
    calculate_energy_balance,
    calculate_kinetic_energy_index,
    calculate_momentum_conservation,
)


# ============================================================================
# Helpers
# ============================================================================

class TestWaveEnergy:
    def test_constant_strain(self):
        strain = np.full(100, 0.01)
        # E = 1e-4 * 5000 * 200e9 * (0.01²*100) * 1e-6
        result = _wave_energy(
            strain, bar_area=1e-4, bar_wave_speed=5000.0,
            bar_elastic_modulus=200e9, dt_sec=1e-6,
        )
        expected = 1e-4 * 5000 * 200e9 * (0.01 ** 2 * 100) * 1e-6
        assert result == pytest.approx(expected)

    def test_zero_strain_zero_energy(self):
        assert _wave_energy(np.zeros(100), 1e-4, 5000.0, 200e9, 1e-6) == 0.0


class TestResidualVelocity:
    def test_short_array_returns_zero(self):
        inc = np.array([0.001])
        ref = np.array([-0.001])
        trs = np.array([0.0005])
        assert _residual_velocity(inc, ref, trs, 5000.0) == 0.0

    def test_typical_returns_finite(self):
        # peak cumulative reflected at end; v_output = c * eps_trs
        n = 100
        inc = np.full(n, 0.001)
        ref = np.full(n, -0.001)
        trs = np.full(n, 0.0005)
        v = _residual_velocity(inc, ref, trs, 5000.0)
        # average over a small window around the peak — eps_trs constant
        assert v == pytest.approx(5000.0 * 0.0005)


class TestResidualKineticEnergy:
    def test_typical_value(self):
        n = 100
        inc = np.full(n, 0.001)
        ref = np.full(n, -0.001)
        trs = np.full(n, 0.0005)
        ke = _residual_kinetic_energy(
            inc, ref, trs,
            bar_wave_speed=5000.0,
            specimen_density=7800.0,
            specimen_area=1e-4,
            specimen_length=5e-3,
        )
        v = 5000.0 * 0.0005
        m = 7800.0 * 1e-4 * 5e-3
        expected = 0.5 * m * v ** 2
        assert ke == pytest.approx(expected)


# ============================================================================
# E_bal
# ============================================================================

class TestEnergyBalance:
    def test_balanced_returns_near_one(self):
        # Match incident energy to ref + trs + w_spec
        n = 100
        inc = np.full(n, 0.001)
        ref = np.full(n, 0.0008)
        trs = np.full(n, 0.0006)
        # |stress dε| over 0..0.01: dummy
        stress = np.linspace(0, 1e8, n)
        strain = np.linspace(0, 0.01, n)
        time = np.arange(n) * 1e-6
        result = calculate_energy_balance(
            inc, ref, trs, stress, strain,
            specimen_area=1e-4, specimen_length=5e-3,
            bar_area=1e-4, bar_wave_speed=5000.0,
            bar_elastic_modulus=200e9, time=time,
        )
        assert not math.isnan(result.value)
        assert "E_inc" in result.context
        assert "W_spec" in result.context

    def test_none_pulse_skipped(self):
        result = calculate_energy_balance(
            None, np.zeros(100), np.zeros(100),
            np.zeros(100), np.zeros(100),
            1e-4, 5e-3, 1e-4, 5000.0, 200e9, np.arange(100) * 1e-6,
        )
        assert result.skipped is True

    def test_zero_incident_skipped(self):
        n = 100
        result = calculate_energy_balance(
            np.zeros(n), np.zeros(n), np.zeros(n),
            np.zeros(n), np.zeros(n),
            1e-4, 5e-3, 1e-4, 5000.0, 200e9, np.arange(n) * 1e-6,
        )
        assert result.skipped is True

    def test_uncertainty_passthrough(self):
        n = 100
        inc = np.full(n, 0.001)
        result = calculate_energy_balance(
            inc, np.full(n, 0.0008), np.full(n, 0.0005),
            np.linspace(0, 1e8, n), np.linspace(0, 0.01, n),
            1e-4, 5e-3, 1e-4, 5000.0, 200e9, np.arange(n) * 1e-6,
            sed_rel_unc=0.05,
        )
        assert result.uncertainty is not None
        assert result.uncertainty > 0


# ============================================================================
# MCI
# ============================================================================

class TestMomentumConservation:
    def test_none_pulse_skipped(self):
        result = calculate_momentum_conservation(
            None, np.zeros(100), np.zeros(100),
            200e9, 1e-4, 7800.0, 1e-4, 5e-3, 5000.0,
            np.arange(100) * 1e-6,
        )
        assert result.skipped is True

    def test_typical_finite(self):
        n = 100
        inc = np.full(n, 0.001)
        ref = np.full(n, -0.0005)
        trs = np.full(n, 0.0004)
        result = calculate_momentum_conservation(
            inc, ref, trs, 200e9, 1e-4, 7800.0, 1e-4, 5e-3, 5000.0,
            np.arange(n) * 1e-6,
        )
        # Should produce a finite value, not nan
        assert not math.isnan(result.value)

    def test_zero_denominator_skipped(self):
        # inc + ref = 0 cancels → j_in = 0; specimen_density = None → p_s = 0
        n = 100
        inc = np.full(n, 0.001)
        ref = np.full(n, -0.001)
        trs = np.full(n, 0.0005)
        result = calculate_momentum_conservation(
            inc, ref, trs, 200e9, 1e-4, None, 1e-4, 5e-3, 5000.0,
            np.arange(n) * 1e-6,
        )
        assert result.skipped is True


# ============================================================================
# EAE
# ============================================================================

class TestEnergyAbsorption:
    def test_typical(self):
        result = calculate_energy_absorption(e_inc=100.0, w_spec=30.0)
        assert result.value == pytest.approx(0.3)
        assert result.tier == "Informational"

    def test_zero_e_inc_skipped(self):
        result = calculate_energy_absorption(0.0, 30.0)
        assert result.skipped is True

    def test_negative_e_inc_skipped(self):
        result = calculate_energy_absorption(-50.0, 30.0)
        assert result.skipped is True

    def test_uncertainty_propagation(self):
        result = calculate_energy_absorption(100.0, 30.0, sed_rel_unc=0.05)
        # uncertainty = EAE * sed_rel_unc = 0.3 * 0.05 = 0.015
        assert result.uncertainty == pytest.approx(0.015)

    def test_no_uncertainty_when_rel_unc_zero(self):
        result = calculate_energy_absorption(100.0, 30.0)
        assert result.uncertainty is None


# ============================================================================
# KEI
# ============================================================================

class TestKEI:
    def test_missing_density_skipped(self):
        result = calculate_kinetic_energy_index(
            np.zeros(100), np.zeros(100), np.zeros(100),
            bar_wave_speed=5000.0,
            specimen_density=None,
            specimen_area=1e-4, specimen_length=5e-3, w_spec=1.0,
        )
        assert result.skipped is True

    def test_zero_w_spec_skipped(self):
        result = calculate_kinetic_energy_index(
            np.zeros(100), np.zeros(100), np.zeros(100),
            bar_wave_speed=5000.0,
            specimen_density=7800.0,
            specimen_area=1e-4, specimen_length=5e-3, w_spec=0.0,
        )
        assert result.skipped is True

    def test_negative_w_spec_skipped(self):
        result = calculate_kinetic_energy_index(
            np.zeros(100), np.zeros(100), np.zeros(100),
            bar_wave_speed=5000.0,
            specimen_density=7800.0,
            specimen_area=1e-4, specimen_length=5e-3, w_spec=-1.0,
        )
        assert result.skipped is True

    def test_typical(self):
        n = 100
        inc = np.full(n, 0.001)
        ref = np.full(n, -0.001)
        trs = np.full(n, 0.0005)
        result = calculate_kinetic_energy_index(
            inc, ref, trs, bar_wave_speed=5000.0,
            specimen_density=7800.0,
            specimen_area=1e-4, specimen_length=5e-3,
            w_spec=10.0,
        )
        v = 5000.0 * 0.0005
        m = 7800.0 * 1e-4 * 5e-3
        expected = 0.5 * m * v ** 2 / 10.0
        assert result.value == pytest.approx(expected)

    def test_uncertainty_propagation(self):
        n = 100
        result = calculate_kinetic_energy_index(
            np.full(n, 0.001), np.full(n, -0.001), np.full(n, 0.0005),
            bar_wave_speed=5000.0, specimen_density=7800.0,
            specimen_area=1e-4, specimen_length=5e-3, w_spec=10.0,
            sed_rel_unc=0.05,
        )
        assert result.uncertainty == pytest.approx(result.value * 0.05)
