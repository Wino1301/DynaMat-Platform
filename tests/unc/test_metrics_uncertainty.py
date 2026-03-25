"""Tests for uncertainty propagation in SHPB contextual validity metrics.

Validates that:
- evaluate_all() accepts and threads all calculator uncertainty channels
- Each metric uses the correct pre-computed uncertainty (not re-derived RSS)
- Stage 3: VCI_vel uses velocity_rel_unc (includes bar wave speed)
- Stage 4: ISC uses strain_rate_rel_unc, concordance metrics use pre-computed
  SED/power/WHR uncertainties, VDC uses velocity_rel_unc
- Stage 5: E_bal/EAE/KEI use sed_rel_unc directly
- Stage 6: ATR uses temp_rise_rel_unc (no hardcoded beta), CPI uses velocity_rel_unc
- Stage 7: Post-test metrics use direct dimensional uncertainties
- Zero uncertainty inputs produce None uncertainty on metric values
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import MetricValue, ScienceWindow
from dynamat.mechanical.shpb.metrics.stage_3_equilibrium import (
    calculate_velocity_consistency,
    calculate_inelastic_onset,
)
from dynamat.mechanical.shpb.metrics.stage_4_science import (
    calculate_inertia_contribution,
    calculate_energy_concordance,
    calculate_power_density_concordance,
    calculate_whr_concordance,
    calculate_velocity_deformation_crosscheck,
)
from dynamat.mechanical.shpb.metrics.stage_5_conservation import (
    calculate_energy_balance,
    calculate_energy_absorption,
    calculate_kinetic_energy_index,
)
from dynamat.mechanical.shpb.metrics.stage_6_sanity import (
    calculate_adiabatic_temperature_rise,
    calculate_contact_persistence,
)
from dynamat.mechanical.shpb.metrics.stage_7_posttest import (
    calculate_volume_conservation,
    calculate_barreling_index,
    calculate_strain_verification,
)


# ============================================================================
# Shared test parameters
# ============================================================================

# Representative uncertainty values (from calculator with full bar/material unc)
STRESS_REL_UNC = 0.030     # ~3% (dominated by bar E)
STRAIN_REL_UNC = 0.010     # ~1% (dominated by bar c)
STRAIN_RATE_REL_UNC = 0.010
VELOCITY_REL_UNC = 0.0101  # sqrt(c^2 + gauge^2)
SED_REL_UNC = 0.032        # sqrt(true_stress^2 + true_strain^2)
POWER_REL_UNC = 0.032
WHR_REL_UNC = 0.032
TEMP_RISE_REL_UNC = 0.038  # sqrt(sed^2 + density^2 + cp^2)

# Synthetic pulse data
N = 500
TIME = np.linspace(0, 0.0005, N)
DT = TIME[1] - TIME[0]

# Simple compressive pulse shapes
INCIDENT = np.sin(2 * np.pi * 2000 * TIME) * 0.001
TRANSMITTED = np.sin(2 * np.pi * 2000 * TIME + 0.5) * 0.0005
REFLECTED = -np.sin(2 * np.pi * 2000 * TIME + 1.0) * 0.0003

# Stress/strain arrays (SI units)
STRESS_1W = np.abs(TRANSMITTED) * 200e9 * (71e-6 / 31e-6)  # Pa
STRESS_3W = STRESS_1W * 0.98
STRAIN_1W = np.abs(np.cumsum(REFLECTED) * DT * 2 * 5000 / 0.006)
STRAIN_3W = STRAIN_1W * 1.01
STRAIN_RATE_1W = np.abs(REFLECTED) * 2 * 5000 / 0.006

# Derived arrays
SED_1W = np.cumsum(STRESS_1W * np.gradient(STRAIN_1W))
SED_3W = SED_1W * 0.97
POWER_1W = STRESS_1W * STRAIN_RATE_1W
POWER_3W = POWER_1W * 0.96
WHR_1W = np.gradient(STRESS_1W, STRAIN_1W)
WHR_1W = np.where(np.isfinite(WHR_1W), WHR_1W, 0.0)
WHR_3W = WHR_1W * 0.95

SCIENCE_WINDOW = ScienceWindow(
    start_idx=int(N * 0.15),
    end_idx=int(N * 0.85),
    low_fraction=0.15,
    high_fraction=0.85,
)


# ============================================================================
# Stage 3 — VCI_vel uses velocity_rel_unc
# ============================================================================

class TestStage3Uncertainty:

    def test_vci_vel_uses_velocity_unc(self):
        """VCI_vel uncertainty should use velocity_rel_unc, not strain_rel_unc."""
        striker_v = 15.0
        striker_unc = 0.5

        m = calculate_velocity_consistency(
            INCIDENT, 5000.0, striker_v, striker_unc,
            velocity_rel_unc=VELOCITY_REL_UNC,
        )

        assert not m.skipped
        assert m.uncertainty is not None

        # Expected: vci * sqrt(velocity_rel^2 + (striker_unc/striker_v)^2)
        expected_terms = VELOCITY_REL_UNC**2 + (striker_unc / striker_v)**2
        expected = m.value * math.sqrt(expected_terms)
        assert m.uncertainty == pytest.approx(expected, rel=1e-6)

    def test_vci_vel_zero_velocity_unc(self):
        """With zero velocity_rel_unc and no striker unc, uncertainty is None."""
        m = calculate_velocity_consistency(
            INCIDENT, 5000.0, 15.0, None,
            velocity_rel_unc=0.0,
        )
        assert m.uncertainty is None

    def test_iod_uses_strain_rel_unc(self):
        """IOD onset_strain uncertainty = onset_strain * strain_rel_unc."""
        m = calculate_inelastic_onset(
            INCIDENT, REFLECTED, TRANSMITTED,
            STRAIN_1W, 71e-6, 5000.0, 200e9, TIME,
            STRAIN_REL_UNC,
        )
        # IOD may or may not detect onset depending on data; if it does,
        # uncertainty should be strain-based
        if not m.skipped and m.uncertainty is not None:
            assert m.uncertainty == pytest.approx(
                m.value * STRAIN_REL_UNC, rel=0.01
            )


# ============================================================================
# Stage 4 — Concordance metrics use pre-computed uncertainties
# ============================================================================

class TestStage4Uncertainty:

    def test_isc_uses_strain_rate_rel_unc(self):
        """ISC uncertainty = isc * sqrt(strain_rate_rel^2 + stress_rel^2)."""
        m = calculate_inertia_contribution(
            STRAIN_RATE_1W, STRESS_1W, TIME, SCIENCE_WINDOW,
            specimen_density=2700.0,
            specimen_diameter=0.006,
            specimen_length=0.006,
            stress_rel_unc=STRESS_REL_UNC,
            strain_rate_rel_unc=STRAIN_RATE_REL_UNC,
        )
        if not m.skipped and m.uncertainty is not None:
            expected = m.value * math.sqrt(
                STRAIN_RATE_REL_UNC**2 + STRESS_REL_UNC**2
            )
            assert m.uncertainty == pytest.approx(expected, rel=1e-4)

    def test_ecc_context_uses_sed_rel_unc(self):
        """ECC context should store sed_rel_unc directly, not RSS(stress, strain)."""
        m = calculate_energy_concordance(
            SED_1W, SED_3W, SCIENCE_WINDOW,
            sed_rel_unc=SED_REL_UNC,
        )
        assert not m.skipped
        assert m.context['input_sed_rel_unc'] == SED_REL_UNC

    def test_pdc_context_uses_power_rel_unc(self):
        """PDC context should store power_density_rel_unc directly."""
        m = calculate_power_density_concordance(
            POWER_1W, POWER_3W, SCIENCE_WINDOW,
            power_density_rel_unc=POWER_REL_UNC,
        )
        assert not m.skipped
        assert m.context['input_power_rel_unc'] == POWER_REL_UNC

    def test_whr_ccc_context_uses_whr_rel_unc(self):
        """WHR_CCC context should store whr_rel_unc directly."""
        m = calculate_whr_concordance(
            WHR_1W, WHR_3W, SCIENCE_WINDOW,
            whr_rel_unc=WHR_REL_UNC,
        )
        assert not m.skipped
        assert m.context['input_whr_rel_unc'] == WHR_REL_UNC

    def test_vdc_uses_velocity_rel_unc(self):
        """VDC uncertainty = vdc * sqrt(2) * velocity_rel_unc."""
        deformation_vel = np.abs(STRAIN_RATE_1W * 0.006)  # v_def ~ eps_dot * L
        m = calculate_velocity_deformation_crosscheck(
            deformation_vel, STRAIN_RATE_1W, 0.006,
            SCIENCE_WINDOW, velocity_rel_unc=VELOCITY_REL_UNC,
        )
        if not m.skipped and m.uncertainty is not None:
            expected = m.value * math.sqrt(2) * VELOCITY_REL_UNC
            assert m.uncertainty == pytest.approx(expected, rel=1e-4)

    def test_vdc_zero_unc_gives_none(self):
        deformation_vel = np.abs(STRAIN_RATE_1W * 0.006)
        m = calculate_velocity_deformation_crosscheck(
            deformation_vel, STRAIN_RATE_1W, 0.006,
            SCIENCE_WINDOW, velocity_rel_unc=0.0,
        )
        assert m.uncertainty is None


# ============================================================================
# Stage 5 — Conservation metrics use sed_rel_unc directly
# ============================================================================

class TestStage5Uncertainty:

    def test_e_bal_uses_sed_rel_unc(self):
        """E_bal uncertainty should use sed_rel_unc, not RSS(stress, strain)."""
        m = calculate_energy_balance(
            INCIDENT, REFLECTED, TRANSMITTED,
            STRESS_1W, STRAIN_1W, 31e-6, 0.006,
            71e-6, 5000.0, 200e9, TIME,
            sed_rel_unc=SED_REL_UNC,
        )
        if not m.skipped and m.uncertainty is not None:
            # uncertainty = (w_spec * sed_rel_unc) / e_inc
            w_spec = m.context['W_spec']
            e_inc = m.context['E_inc']
            expected = (w_spec * SED_REL_UNC) / e_inc
            assert m.uncertainty == pytest.approx(expected, rel=1e-4)

    def test_e_bal_zero_unc(self):
        m = calculate_energy_balance(
            INCIDENT, REFLECTED, TRANSMITTED,
            STRESS_1W, STRAIN_1W, 31e-6, 0.006,
            71e-6, 5000.0, 200e9, TIME,
            sed_rel_unc=0.0,
        )
        assert m.uncertainty is None

    def test_eae_uses_sed_rel_unc(self):
        """EAE uncertainty = eae * sed_rel_unc."""
        m = calculate_energy_absorption(100.0, 50.0, sed_rel_unc=SED_REL_UNC)
        assert m.uncertainty is not None
        expected = m.value * SED_REL_UNC
        assert m.uncertainty == pytest.approx(expected, rel=1e-6)

    def test_eae_zero_unc(self):
        m = calculate_energy_absorption(100.0, 50.0, sed_rel_unc=0.0)
        assert m.uncertainty is None

    def test_kei_uses_sed_rel_unc(self):
        """KEI uncertainty = kei * sed_rel_unc."""
        m = calculate_kinetic_energy_index(
            INCIDENT, REFLECTED, TRANSMITTED,
            5000.0, 2700.0, 31e-6, 0.006, 50.0,
            sed_rel_unc=SED_REL_UNC,
        )
        if not m.skipped and m.uncertainty is not None:
            expected = m.value * SED_REL_UNC
            assert m.uncertainty == pytest.approx(expected, rel=1e-4)


# ============================================================================
# Stage 6 — ATR uses temp_rise_rel_unc, CPI uses velocity_rel_unc
# ============================================================================

class TestStage6Uncertainty:

    def test_atr_uses_temp_rise_rel_unc(self):
        """ATR uncertainty = delta_t * temp_rise_rel_unc (no hardcoded beta)."""
        m = calculate_adiabatic_temperature_rise(
            STRESS_1W, STRAIN_1W, 2700.0, 896.0,
            temp_rise_rel_unc=TEMP_RISE_REL_UNC,
        )
        assert not m.skipped
        assert m.uncertainty is not None
        expected = m.value * TEMP_RISE_REL_UNC
        assert m.uncertainty == pytest.approx(expected, rel=1e-6)

    def test_atr_no_hardcoded_beta_unc(self):
        """With zero temp_rise_rel_unc, ATR uncertainty should be None,
        proving there is no hardcoded beta_rel_unc = 0.1."""
        m = calculate_adiabatic_temperature_rise(
            STRESS_1W, STRAIN_1W, 2700.0, 896.0,
            temp_rise_rel_unc=0.0,
        )
        assert not m.skipped
        assert m.uncertainty is None

    def test_cpi_uses_velocity_rel_unc(self):
        """CPI noise threshold should use velocity_rel_unc."""
        v2 = np.abs(TRANSMITTED) * 5000.0  # output face velocity
        m = calculate_contact_persistence(
            v2, 0, len(v2),
            velocity_rel_unc=VELOCITY_REL_UNC,
        )
        assert not m.skipped
        # With non-zero velocity_rel_unc, there should be an uncertainty value
        # (fraction of ambiguous points)
        assert m.uncertainty is not None or VELOCITY_REL_UNC == 0.0

    def test_cpi_zero_unc_gives_none(self):
        v2 = np.abs(TRANSMITTED) * 5000.0
        m = calculate_contact_persistence(v2, 0, len(v2), velocity_rel_unc=0.0)
        assert m.uncertainty is None


# ============================================================================
# Stage 7 — Post-test uses direct dimensional uncertainties
# ============================================================================

class TestStage7Uncertainty:

    def test_vci_propagates_all_four_dimensions(self):
        """VCI uncertainty uses all 4 dimensional uncertainties via Taylor expansion."""
        m = calculate_volume_conservation(
            specimen_length=0.006, specimen_diameter=0.006,
            final_length=0.004, final_diameter=0.008,
            specimen_length_unc=0.00001, specimen_diameter_unc=0.00001,
            final_length_unc=0.00001, final_diameter_unc=0.00001,
        )
        assert not m.skipped
        assert m.uncertainty is not None
        # Should be small relative to VCI value
        assert m.uncertainty < 0.01 * abs(m.value)

    def test_vci_no_unc_gives_none(self):
        m = calculate_volume_conservation(
            specimen_length=0.006, specimen_diameter=0.006,
            final_length=0.004, final_diameter=0.008,
        )
        assert m.uncertainty is None

    def test_bi_propagates_diameter_and_length_unc(self):
        """BI uses final_diameter_unc and final_length_unc."""
        m = calculate_barreling_index(
            specimen_length=0.006, specimen_diameter=0.006,
            final_length=0.004, final_diameter=0.008,
            final_diameter_unc=0.00001, final_length_unc=0.00001,
        )
        assert not m.skipped
        assert m.uncertainty is not None
        # Check formula: bi * sqrt((D_unc/D)^2 + (0.5*L_unc/L)^2)
        bi = m.value
        expected = bi * math.sqrt(
            (0.00001 / 0.008)**2 + (0.5 * 0.00001 / 0.004)**2
        )
        assert m.uncertainty == pytest.approx(expected, rel=1e-4)

    def test_svc_combines_strain_and_caliper_unc(self):
        """SVC uncertainty combines signal strain_rel_unc with caliper dimensions."""
        strain = np.linspace(0, 0.2, N)
        m = calculate_strain_verification(
            strain, 0.006, 0.004,
            final_length_unc=0.00001, specimen_length_unc=0.00001,
            strain_rel_unc=STRAIN_REL_UNC,
        )
        if not m.skipped:
            assert m.uncertainty is not None
            # The uncertainty should include both strain and caliper terms
            assert m.uncertainty > 0


# ============================================================================
# evaluate_all integration: verify new channels are accepted
# ============================================================================

class TestEvaluateAllSignature:
    """Verify evaluate_all accepts all new uncertainty kwargs without error."""

    def test_accepts_all_new_channels(self):
        """evaluate_all should not raise when given all uncertainty channels."""
        from dynamat.mechanical.shpb.metrics import evaluate_all

        # Minimal valid input (will hit some skips, that's OK)
        raw_signals = {
            'incident': INCIDENT * 1e4,
            'transmitted': TRANSMITTED * 1e4,
            'reflected': REFLECTED * 1e4,
        }

        result = evaluate_all(
            raw_signals=raw_signals,
            time=TIME,
            sampling_interval=DT,
            specimen_length=0.006,
            specimen_diameter=0.006,
            specimen_density=2700.0,
            specimen_wave_speed=5000.0,
            specimen_elastic_modulus=69e9,
            specimen_poissons_ratio=0.33,
            specimen_specific_heat=896.0,
            bar_diameter=0.009525,
            bar_wave_speed=5000.0,
            bar_elastic_modulus=200e9,
            bar_density=8000.0,
            bar_area=71e-6,
            specimen_area=28e-6,
            striker_length=0.3,
            gauge_to_specimen=1.0,
            gauge_to_free_end=1.4,
            aligned_incident=INCIDENT,
            aligned_reflected=REFLECTED,
            aligned_transmitted=TRANSMITTED,
            stress_1w=STRESS_1W,
            stress_3w=STRESS_3W,
            strain_1w=STRAIN_1W,
            strain_3w=STRAIN_3W,
            strain_rate_1w=STRAIN_RATE_1W,
            strain_rate_3w=STRAIN_RATE_1W * 0.99,
            bar_force_1w=STRESS_1W * 71e-6,
            bar_force_3w=STRESS_3W * 71e-6,
            pulse_start_idx=0,
            pulse_end_idx=N,
            # All new uncertainty channels
            stress_rel_unc=STRESS_REL_UNC,
            strain_rel_unc=STRAIN_REL_UNC,
            strain_rate_rel_unc=STRAIN_RATE_REL_UNC,
            velocity_rel_unc=VELOCITY_REL_UNC,
            sed_rel_unc=SED_REL_UNC,
            power_density_rel_unc=POWER_REL_UNC,
            whr_rel_unc=WHR_REL_UNC,
            temp_rise_rel_unc=TEMP_RISE_REL_UNC,
            # Derived arrays
            sed_1w=SED_1W,
            sed_3w=SED_3W,
            power_density_1w=POWER_1W,
            power_density_3w=POWER_3W,
            whr_1w=WHR_1W,
            whr_3w=WHR_3W,
            output_face_velocity=np.abs(TRANSMITTED) * 5000.0,
            deformation_velocity=np.abs(STRAIN_RATE_1W) * 0.006,
        )

        assert result is not None
        assert result.evaluation_stages_completed >= 1
        # Critical failure may occur due to synthetic data clipping — that's OK,
        # we're only verifying the signature accepts all uncertainty kwargs.

    def test_zero_unc_channels_accepted(self):
        """evaluate_all should work with all zero uncertainty channels."""
        from dynamat.mechanical.shpb.metrics import evaluate_all

        raw_signals = {
            'incident': INCIDENT * 1e4,
            'transmitted': TRANSMITTED * 1e4,
            'reflected': REFLECTED * 1e4,
        }

        result = evaluate_all(
            raw_signals=raw_signals,
            time=TIME,
            sampling_interval=DT,
            specimen_length=0.006,
            specimen_diameter=0.006,
            specimen_density=2700.0,
            specimen_wave_speed=5000.0,
            specimen_elastic_modulus=69e9,
            specimen_poissons_ratio=0.33,
            specimen_specific_heat=896.0,
            bar_diameter=0.009525,
            bar_wave_speed=5000.0,
            bar_elastic_modulus=200e9,
            bar_density=8000.0,
            bar_area=71e-6,
            specimen_area=28e-6,
            striker_length=0.3,
            gauge_to_specimen=1.0,
            gauge_to_free_end=1.4,
            aligned_incident=INCIDENT,
            aligned_reflected=REFLECTED,
            aligned_transmitted=TRANSMITTED,
            stress_1w=STRESS_1W,
            stress_3w=STRESS_3W,
            strain_1w=STRAIN_1W,
            strain_3w=STRAIN_3W,
            strain_rate_1w=STRAIN_RATE_1W,
            strain_rate_3w=STRAIN_RATE_1W * 0.99,
            bar_force_1w=STRESS_1W * 71e-6,
            bar_force_3w=STRESS_3W * 71e-6,
            pulse_start_idx=0,
            pulse_end_idx=N,
            # All zero
            stress_rel_unc=0.0,
            strain_rel_unc=0.0,
            strain_rate_rel_unc=0.0,
            velocity_rel_unc=0.0,
            sed_rel_unc=0.0,
            power_density_rel_unc=0.0,
            whr_rel_unc=0.0,
            temp_rise_rel_unc=0.0,
        )

        assert result is not None
        # With zero uncertainty, metrics that only use calculator unc
        # should report None uncertainty
        atr = result.metrics.get('ATR')
        if atr and not atr.skipped:
            assert atr.uncertainty is None
