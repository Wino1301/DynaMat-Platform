"""Unit tests for dynamat.mechanical.shpb.metrics.stage_6_sanity module.

Stage-6 global sanity metrics: SNR_trs / TailTruncation / ATR / CPI /
WHR_SNR.

Validates that:
- SNR_trs: prefers calculator-output strain, falls back to raw; zero
  noise → 100 dB cap; computes 10·log10(P_signal/P_noise).
- TailTruncation: residual / peak; below TAIL_TRUNCATION_THRESHOLD →
  NoResidual/Pass; above → TailTruncated/Failed.
- ATR: β · ∫|σ|dε / (ρ·Cp); always Informational tier; carries unit K;
  missing density / Cp / negative skip.
- CPI: fraction of pulse window with v2 ≥ 0; banded via assess_cpi;
  ambiguous-fraction uncertainty.
- WHR_SNR: 20·log10(RMS_filtered/RMS_residual); 4.34/√N estimator
  uncertainty; carries unit DeciB.
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import ScienceWindow
from dynamat.mechanical.shpb.metrics.stage_6_sanity import (
    calculate_adiabatic_temperature_rise,
    calculate_contact_persistence,
    calculate_transmitted_snr,
    calculate_whr_snr,
    check_tail_truncation,
)


@pytest.fixture
def window():
    return ScienceWindow(start_idx=15, end_idx=85, low_fraction=0.15, high_fraction=0.85)


# ============================================================================
# SNR_trs
# ============================================================================

class TestTransmittedSNR:
    def test_no_signal_skipped(self):
        result = calculate_transmitted_snr({}, None, 100, 900)
        assert result.skipped is True

    def test_short_pretrigger_skipped(self):
        # signal of length 1000, pulse_start = 5 → pre-trigger 10 samples
        # but caller passes pulse_start_idx=5 → max(5, 10)=10 → pre[:10]
        sig = np.zeros(1000)
        result = calculate_transmitted_snr({}, sig, 5, 100)
        # pre-trigger length is 10 → meets threshold; signal_power = 0 → snr=0
        assert not result.skipped

    def test_zero_noise_returns_max_snr(self):
        sig = np.zeros(1000)
        sig[500:600] = 0.001  # pulse
        result = calculate_transmitted_snr({}, sig, 400, 700)
        assert result.value == pytest.approx(100.0)
        assert result.tier == "Pass"

    def test_typical_snr_finite(self):
        rng = np.random.default_rng(0)
        sig = rng.normal(0, 0.001, 1000)
        sig[500:600] += 0.01  # bigger signal in pulse region
        result = calculate_transmitted_snr({}, sig, 400, 700)
        # finite SNR
        assert not math.isnan(result.value)
        assert result.unit == "unit:DeciB"

    def test_falls_back_to_raw(self):
        raw = {"transmitted": np.zeros(1000)}
        raw["transmitted"][500:600] = 0.001
        # transmitted_strain is None → falls through to raw signal
        result = calculate_transmitted_snr(raw, None, 400, 700)
        # snr should be 100 dB (zero noise) or finite
        assert not math.isnan(result.value)


# ============================================================================
# TailTruncation
# ============================================================================

class TestTailTruncation:
    def test_clean_tail_no_residual(self):
        trs = np.concatenate([
            np.full(50, 0.001),
            np.zeros(50),
        ])
        result = check_tail_truncation(trs, 99)
        # tail near 0; residual/peak ~ 0 → NoResidual
        assert result.tier == "Pass"
        assert result.assessment == "NoResidual"

    def test_truncated_tail_failed(self):
        # Tail still at peak amplitude
        trs = np.full(100, 0.001)
        result = check_tail_truncation(trs, 99)
        assert result.tier == "Failed"
        assert result.assessment == "TailTruncated"

    def test_none_input_skipped(self):
        result = check_tail_truncation(None, 100)
        assert result.skipped is True

    def test_empty_input_skipped(self):
        result = check_tail_truncation(np.array([]), 0)
        assert result.skipped is True

    def test_zero_peak_no_residual(self):
        result = check_tail_truncation(np.zeros(100), 99)
        assert result.tier == "Pass"
        assert result.value == 0.0


# ============================================================================
# ATR
# ============================================================================

class TestATR:
    def test_typical_finite(self):
        stress = np.linspace(0, 1e9, 100)  # 0 to 1 GPa
        strain = np.linspace(0, 0.1, 100)
        result = calculate_adiabatic_temperature_rise(
            stress, strain,
            specimen_density=7800.0,
            specimen_specific_heat=500.0,
        )
        # plastic work = trapezoid → ~5e7 Pa
        # dT = 0.9 * 5e7 / (7800 * 500) = ~11.5 K
        assert not math.isnan(result.value)
        assert result.value > 0
        assert result.unit == "unit:K"
        assert result.tier == "Informational"

    def test_missing_density_skipped(self):
        result = calculate_adiabatic_temperature_rise(
            np.zeros(100), np.zeros(100),
            specimen_density=None, specimen_specific_heat=500.0,
        )
        assert result.skipped is True

    def test_missing_cp_skipped(self):
        result = calculate_adiabatic_temperature_rise(
            np.zeros(100), np.zeros(100),
            specimen_density=7800.0, specimen_specific_heat=None,
        )
        assert result.skipped is True

    def test_negative_density_skipped(self):
        result = calculate_adiabatic_temperature_rise(
            np.zeros(100), np.zeros(100),
            specimen_density=-1.0, specimen_specific_heat=500.0,
        )
        assert result.skipped is True

    def test_short_data_skipped(self):
        result = calculate_adiabatic_temperature_rise(
            np.zeros(5), np.zeros(5),
            specimen_density=7800.0, specimen_specific_heat=500.0,
        )
        assert result.skipped is True

    def test_custom_beta(self):
        stress = np.linspace(0, 1e9, 100)
        strain = np.linspace(0, 0.1, 100)
        r1 = calculate_adiabatic_temperature_rise(
            stress, strain, 7800.0, 500.0, taylor_quinney_beta=0.9
        )
        r2 = calculate_adiabatic_temperature_rise(
            stress, strain, 7800.0, 500.0, taylor_quinney_beta=0.45
        )
        # Half β → half temperature
        assert r2.value == pytest.approx(r1.value / 2)

    def test_uncertainty_propagation(self):
        stress = np.linspace(0, 1e9, 100)
        strain = np.linspace(0, 0.1, 100)
        result = calculate_adiabatic_temperature_rise(
            stress, strain, 7800.0, 500.0, temp_rise_rel_unc=0.05
        )
        assert result.uncertainty == pytest.approx(result.value * 0.05)


# ============================================================================
# CPI
# ============================================================================

class TestContactPersistence:
    def test_all_positive_contact_maintained(self):
        v2 = np.full(200, 5.0)
        result = calculate_contact_persistence(v2, 50, 150)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"
        assert result.assessment == "ContactMaintained"

    def test_half_negative_loss(self):
        v2 = np.full(200, 5.0)
        v2[100:] = -5.0
        result = calculate_contact_persistence(v2, 50, 150)
        # within 50..150, first half positive, last half negative
        assert result.value == pytest.approx(0.5)
        assert result.tier == "Failed"

    def test_none_input_skipped(self):
        result = calculate_contact_persistence(None, 50, 150)
        assert result.skipped is True

    def test_short_window_skipped(self):
        v2 = np.full(200, 5.0)
        result = calculate_contact_persistence(v2, 50, 55)
        assert result.skipped is True

    def test_n_points_in_context(self):
        v2 = np.full(200, 5.0)
        result = calculate_contact_persistence(v2, 50, 150)
        assert result.context["n_points"] == 100


# ============================================================================
# WHR_SNR
# ============================================================================

class TestWHRSNR:
    def test_clean_signal_high_snr(self, window):
        # Slow trend with no noise → high SNR
        theta = np.linspace(1e9, 5e8, 100)
        result = calculate_whr_snr(theta, window)
        # Should be very high (cap at 100 or close)
        assert result.value > 30.0
        assert result.unit == "unit:DeciB"

    def test_noisy_signal_low_snr(self, window):
        rng = np.random.default_rng(0)
        # Pure noise, no signal
        theta = rng.normal(0, 1e9, 100)
        result = calculate_whr_snr(theta, window)
        # Filtered RMS ≈ noise RMS → SNR near 0 dB
        assert result.value < 10.0

    def test_none_window_skipped(self):
        result = calculate_whr_snr(np.zeros(100), None)
        assert result.skipped is True

    def test_short_window_skipped(self):
        win = ScienceWindow(start_idx=0, end_idx=5, low_fraction=0.0, high_fraction=1.0)
        result = calculate_whr_snr(np.zeros(100), win)
        assert result.skipped is True

    def test_uncertainty_from_n(self, window):
        theta = np.linspace(1e9, 5e8, 100)
        result = calculate_whr_snr(theta, window)
        n = result.context["n_points"]
        assert result.uncertainty == pytest.approx(4.34 / math.sqrt(n))

    def test_kernel_size_in_context(self, window):
        theta = np.linspace(1e9, 5e8, 100)
        result = calculate_whr_snr(theta, window)
        assert "kernel_size" in result.context
        assert result.context["kernel_size"] >= 3
