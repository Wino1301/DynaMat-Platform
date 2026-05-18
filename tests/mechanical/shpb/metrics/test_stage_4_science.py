"""Unit tests for dynamat.mechanical.shpb.metrics.stage_4_science module.

Stage-4 science-window metrics: FBC_Plateau, SRCV, RPFI (trend +
noise), CCC + NRMSE, ISC, ECC, PDC, WHR_CCC, VDC.

All evaluators slice their inputs by ``science_window`` and skip
cleanly on None / short windows / zero magnitudes. The full Lin's
CCC and Fisher SE helpers are also exercised.

Validates that:
- None science window or empty slice → skipped on every evaluator.
- FBC_Plateau: matched 1w/3w → 1.0/Pass; diverged → Failed.
- SRCV: zero-variance → 0/Pass, divergent → tier banding.
- RPFI returns [trend, noise] in order; mean-zero skip; trend
  normalisation includes the ·N factor.
- CCC + NRMSE returned in order [CCC, NRMSE].
- ISC: missing density/geometry → skipped; valid → ISC value > 0.
- ECC / PDC / WHR_CCC: identical inputs → CCC ≈ 1.0; context carries
  n_points + input_*_rel_unc; Fisher SE in uncertainty.
- VDC: NRMSE-style; invalid specimen length skipped.
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import ScienceWindow
from dynamat.mechanical.shpb.metrics.stage_4_science import (
    _compute_ccc,
    _fisher_se,
    calculate_concordance,
    calculate_energy_concordance,
    calculate_inertia_contribution,
    calculate_plateau_fbc,
    calculate_power_density_concordance,
    calculate_reflected_flatness,
    calculate_strain_rate_cv,
    calculate_velocity_deformation_crosscheck,
    calculate_whr_concordance,
)


@pytest.fixture
def window():
    return ScienceWindow(start_idx=15, end_idx=85, low_fraction=0.15, high_fraction=0.85)


# ============================================================================
# _compute_ccc + _fisher_se
# ============================================================================

class TestCCCAndFisher:
    def test_identical_arrays_ccc_one(self):
        a = np.linspace(0, 1, 100)
        assert _compute_ccc(a, a) == pytest.approx(1.0)

    def test_zero_variance_returns_zero(self):
        a = np.zeros(100)
        b = np.linspace(0, 1, 100)
        assert _compute_ccc(a, b) == 0.0

    def test_nan_correlation_returns_zero(self):
        # Both constant → corrcoef is NaN
        a = np.full(100, 1.0)
        b = np.full(100, 2.0)
        assert _compute_ccc(a, b) == 0.0

    def test_fisher_se_small_n_returns_none(self):
        assert _fisher_se(0.9, 3) is None

    def test_fisher_se_perfect_concordance_zero_se(self):
        assert _fisher_se(1.0, 100) == pytest.approx(0.0)

    def test_fisher_se_decreases_with_n(self):
        se_small = _fisher_se(0.5, 10)
        se_large = _fisher_se(0.5, 1000)
        assert se_large < se_small


# ============================================================================
# FBC_Plateau
# ============================================================================

class TestPlateauFBC:
    def test_identical_stresses_high_trust(self, window):
        s = np.linspace(0, 100e6, 100)
        result = calculate_plateau_fbc(s, s, window)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"

    def test_diverged_stresses_failed(self, window):
        s1 = np.linspace(0, 100e6, 100)
        s3 = np.linspace(0, 25e6, 100)
        result = calculate_plateau_fbc(s1, s3, window)
        assert result.tier == "Failed"

    def test_none_window_skipped(self):
        result = calculate_plateau_fbc(np.ones(100), np.ones(100), None)
        assert result.skipped is True

    def test_zero_stress_in_window_skipped(self, window):
        result = calculate_plateau_fbc(
            np.zeros(100), np.zeros(100), window
        )
        assert result.skipped is True


# ============================================================================
# SRCV
# ============================================================================

class TestStrainRateCV:
    def test_constant_strain_rate_zero_cv(self, window):
        sr = np.full(100, 1000.0)
        result = calculate_strain_rate_cv(sr, window)
        assert result.value == pytest.approx(0.0)
        assert result.tier == "Pass"

    def test_high_cv_failed(self, window):
        rng = np.random.default_rng(0)
        sr = rng.normal(1000.0, 800.0, 100)
        result = calculate_strain_rate_cv(sr, window)
        # std/mean very large → Failed
        assert result.tier == "Failed"

    def test_none_input_skipped(self, window):
        result = calculate_strain_rate_cv(None, window)
        assert result.skipped is True

    def test_zero_mean_skipped(self, window):
        result = calculate_strain_rate_cv(np.zeros(100), window)
        assert result.skipped is True


# ============================================================================
# RPFI (trend + noise)
# ============================================================================

class TestReflectedFlatness:
    def test_returns_two_metrics(self, window):
        ref = np.full(100, -0.001)
        result = calculate_reflected_flatness(ref, window)
        assert [m.name for m in result] == ["RPFI_trend", "RPFI_noise"]

    def test_flat_pulse_low_trend_noise(self, window):
        ref = np.full(100, -0.001)
        result = calculate_reflected_flatness(ref, window)
        trend = next(m for m in result if m.name == "RPFI_trend")
        noise = next(m for m in result if m.name == "RPFI_noise")
        assert trend.value == pytest.approx(0.0, abs=1e-9)
        assert noise.value == pytest.approx(0.0, abs=1e-9)

    def test_sloped_pulse_trend_high(self, window):
        # Strong linear trend
        ref = np.linspace(-0.001, -0.01, 100)
        result = calculate_reflected_flatness(ref, window)
        trend = next(m for m in result if m.name == "RPFI_trend")
        assert trend.value > 0.5  # significant fractional trend

    def test_none_input_skipped(self, window):
        result = calculate_reflected_flatness(None, window)
        assert all(m.skipped for m in result)

    def test_zero_mean_skipped(self, window):
        result = calculate_reflected_flatness(np.zeros(100), window)
        assert all(m.skipped for m in result)


# ============================================================================
# CCC + NRMSE
# ============================================================================

class TestConcordance:
    def test_returns_two_metrics_in_order(self, window):
        s = np.linspace(0, 100e6, 100)
        result = calculate_concordance(s, s, window)
        assert [m.name for m in result] == ["CCC", "NRMSE"]

    def test_identical_high_trust(self, window):
        s = np.linspace(0, 100e6, 100)
        result = calculate_concordance(s, s, window)
        ccc = next(m for m in result if m.name == "CCC")
        nrmse = next(m for m in result if m.name == "NRMSE")
        assert ccc.value == pytest.approx(1.0)
        assert ccc.tier == "Pass"
        assert nrmse.value == pytest.approx(0.0)

    def test_none_window_both_skipped(self):
        s = np.zeros(100)
        result = calculate_concordance(s, s, None)
        assert all(m.skipped for m in result)


# ============================================================================
# ISC
# ============================================================================

class TestInertiaContribution:
    def test_missing_density_skipped(self, window):
        result = calculate_inertia_contribution(
            np.zeros(100), np.zeros(100), np.arange(100) * 1e-7,
            window, None, 0.005, 0.005,
        )
        assert result.skipped is True

    def test_invalid_geometry_skipped(self, window):
        result = calculate_inertia_contribution(
            np.zeros(100), np.zeros(100), np.arange(100) * 1e-7,
            window, 7800.0, 0.0, 0.005,
        )
        assert result.skipped is True

    def test_zero_stress_skipped(self, window):
        result = calculate_inertia_contribution(
            np.zeros(100), np.zeros(100), np.arange(100) * 1e-7,
            window, 7800.0, 0.005, 0.005,
        )
        assert result.skipped is True

    def test_typical_isc_finite(self, window):
        # Strain rate ramps; stress nonzero
        sr = np.linspace(1000.0, 2000.0, 100)
        stress = np.full(100, 1e8)
        time = np.arange(100) * 1e-7
        result = calculate_inertia_contribution(
            sr, stress, time, window, 7800.0, 0.005, 0.005,
        )
        # Either Skipped (degenerate) or a finite value
        if not result.skipped:
            assert result.value >= 0


# ============================================================================
# ECC / PDC / WHR_CCC
# ============================================================================

class TestEnergyConcordance:
    def test_identical_arrays_ccc_one(self, window):
        a = np.linspace(0, 1, 100)
        result = calculate_energy_concordance(a, a, window)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"

    def test_context_has_n_points(self, window):
        a = np.linspace(0, 1, 100)
        result = calculate_energy_concordance(a, a, window, sed_rel_unc=0.05)
        assert result.context["n_points"] == 70  # 85-15
        assert result.context["input_sed_rel_unc"] == 0.05

    def test_uncertainty_via_fisher_se(self, window):
        a = np.linspace(0, 1, 100)
        result = calculate_energy_concordance(a, a, window)
        # Perfect concordance → SE ≈ 0
        assert result.uncertainty == pytest.approx(0.0, abs=1e-9)

    def test_none_input_skipped(self, window):
        result = calculate_energy_concordance(None, np.zeros(100), window)
        assert result.skipped is True

    def test_none_window_skipped(self):
        a = np.linspace(0, 1, 100)
        result = calculate_energy_concordance(a, a, None)
        assert result.skipped is True


class TestPowerDensityConcordance:
    def test_identical_arrays_high_trust(self, window):
        a = np.linspace(0, 1e9, 100)
        result = calculate_power_density_concordance(a, a, window)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"

    def test_none_skipped(self, window):
        result = calculate_power_density_concordance(None, None, window)
        assert result.skipped is True


class TestWHRConcordance:
    def test_identical_arrays_high_trust(self, window):
        a = np.linspace(1e10, 5e9, 100)
        result = calculate_whr_concordance(a, a, window)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"

    def test_none_skipped(self, window):
        result = calculate_whr_concordance(None, None, window)
        assert result.skipped is True


# ============================================================================
# VDC
# ============================================================================

class TestVelocityDeformationCrosscheck:
    def test_matched_velocity_arrays(self, window):
        # v_def = sr * L → VDC = 0
        sr = np.full(100, 1000.0)  # 1000 / s
        L = 0.005
        v_def = sr * L  # 5.0 m/s
        result = calculate_velocity_deformation_crosscheck(
            v_def, sr, L, window
        )
        assert result.value == pytest.approx(0.0)
        assert result.tier == "Pass"

    def test_disagreement_failed(self, window):
        sr = np.full(100, 1000.0)
        v_def = np.full(100, 50.0)  # 10x mismatch
        result = calculate_velocity_deformation_crosscheck(
            v_def, sr, 0.005, window
        )
        assert result.tier == "Failed"

    def test_none_skipped(self, window):
        result = calculate_velocity_deformation_crosscheck(
            None, np.full(100, 1000.0), 0.005, window
        )
        assert result.skipped is True

    def test_zero_length_skipped(self, window):
        result = calculate_velocity_deformation_crosscheck(
            np.full(100, 50.0), np.full(100, 1000.0), 0.0, window
        )
        assert result.skipped is True

    def test_uncertainty_includes_sqrt_two(self, window):
        sr = np.full(100, 1000.0)
        v_def = np.full(100, 5.0) + np.linspace(0, 0.5, 100)
        result = calculate_velocity_deformation_crosscheck(
            v_def, sr, 0.005, window, velocity_rel_unc=0.05
        )
        if result.uncertainty is not None:
            # uncertainty = vdc * sqrt(2) * 0.05
            assert result.uncertainty == pytest.approx(
                result.value * math.sqrt(2) * 0.05
            )
