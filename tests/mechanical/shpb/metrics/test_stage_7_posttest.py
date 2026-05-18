"""Unit tests for dynamat.mechanical.shpb.metrics.stage_7_posttest module.

Stage-7 post-test validation: VCI / BI / SVC.

Validates that:
- VCI: V_final / V_initial; always Informational; missing dims /
  invalid dims → skipped; uncertainty propagation via 4 partials.
- BI: D_final / (D_init·sqrt(L_init/L_final)); Informational; uncertainty.
- SVC: ε_signal / ε_measured = (Δstrain/strain) ratio; banded via
  assess_svc; zero measured strain skipped; uncertainty combines
  strain_rel_unc + caliper.
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.stage_7_posttest import (
    calculate_barreling_index,
    calculate_strain_verification,
    calculate_volume_conservation,
)


# ============================================================================
# VCI
# ============================================================================

class TestVCI:
    def test_volume_conserved_returns_one(self):
        # V_initial = π/4 · 5² · 10 = 196.35 mm³
        # If strain doubles diameter to ~7.07, length halves to 5:
        # V_final = π/4 · 7.07² · 5 ≈ 196.35
        result = calculate_volume_conservation(
            specimen_length=10.0, specimen_diameter=5.0,
            final_length=5.0, final_diameter=7.07,
        )
        assert result.value == pytest.approx(1.0, rel=0.001)
        assert result.tier == "Informational"

    def test_volume_loss_below_one(self):
        result = calculate_volume_conservation(
            specimen_length=10.0, specimen_diameter=5.0,
            final_length=5.0, final_diameter=5.0,  # didn't expand
        )
        assert result.value < 1.0

    def test_missing_final_dims_skipped(self):
        result = calculate_volume_conservation(10.0, 5.0, None, 7.0)
        assert result.skipped is True

    def test_zero_final_length_skipped(self):
        result = calculate_volume_conservation(10.0, 5.0, 0.0, 7.0)
        assert result.skipped is True

    def test_uncertainty_propagation(self):
        result = calculate_volume_conservation(
            10.0, 5.0, 5.0, 7.07,
            specimen_length_unc=0.01, specimen_diameter_unc=0.01,
            final_length_unc=0.01, final_diameter_unc=0.01,
        )
        assert result.uncertainty is not None
        assert result.uncertainty > 0


# ============================================================================
# BI
# ============================================================================

class TestBarrelingIndex:
    def test_uniform_deformation_bi_near_one(self):
        # D_pred = 5 · sqrt(10/5) = 5 · sqrt(2) ≈ 7.07
        result = calculate_barreling_index(10.0, 5.0, 5.0, 7.07)
        assert result.value == pytest.approx(1.0, rel=0.001)

    def test_barreling_bi_high(self):
        # Measured > predicted → barreling
        result = calculate_barreling_index(10.0, 5.0, 5.0, 8.5)
        assert result.value > 1.0
        assert result.tier == "Informational"

    def test_missing_dims_skipped(self):
        result = calculate_barreling_index(10.0, 5.0, None, 7.0)
        assert result.skipped is True

    def test_zero_init_diameter_skipped(self):
        result = calculate_barreling_index(10.0, 0.0, 5.0, 7.0)
        assert result.skipped is True

    def test_uncertainty_propagation(self):
        result = calculate_barreling_index(
            10.0, 5.0, 5.0, 7.07,
            final_diameter_unc=0.01, final_length_unc=0.01,
        )
        assert result.uncertainty is not None


# ============================================================================
# SVC
# ============================================================================

class TestStrainVerification:
    def test_matching_strain_pass(self):
        # ε_measured = (5-10)/10 = -0.5 → abs = 0.5
        # ε_signal = 0.5 (last value)
        strain = np.linspace(0, 0.5, 100)
        result = calculate_strain_verification(strain, 10.0, 5.0)
        assert result.value == pytest.approx(1.0)
        assert result.tier == "Pass"

    def test_signal_overestimates_failed(self):
        # ε_signal = 1.0, ε_measured = 0.5 → ratio = 2.0
        strain = np.linspace(0, 1.0, 100)
        result = calculate_strain_verification(strain, 10.0, 5.0)
        assert result.value == pytest.approx(2.0)
        assert result.tier == "Failed"
        assert result.assessment == "SignalOverestimates"

    def test_signal_underestimates_failed(self):
        strain = np.linspace(0, 0.1, 100)
        result = calculate_strain_verification(strain, 10.0, 5.0)
        # ε_signal=0.1, ε_measured=0.5 → ratio = 0.2 → underestimate
        assert result.tier == "Failed"
        assert result.assessment == "SignalUnderestimates"

    def test_missing_final_skipped(self):
        result = calculate_strain_verification(np.zeros(100), 10.0, None)
        assert result.skipped is True

    def test_zero_init_length_skipped(self):
        result = calculate_strain_verification(np.zeros(100), 0.0, 5.0)
        assert result.skipped is True

    def test_no_strain_data_skipped(self):
        result = calculate_strain_verification(np.array([]), 10.0, 5.0)
        assert result.skipped is True

    def test_zero_measured_strain_skipped(self):
        # final == initial → no measured strain
        result = calculate_strain_verification(np.linspace(0, 0.5, 100), 10.0, 10.0)
        assert result.skipped is True

    def test_uncertainty_combines_strain_and_caliper(self):
        strain = np.linspace(0, 0.5, 100)
        result = calculate_strain_verification(
            strain, 10.0, 5.0,
            final_length_unc=0.01, specimen_length_unc=0.01,
            strain_rel_unc=0.02,
        )
        assert result.uncertainty is not None
        assert result.uncertainty > 0
