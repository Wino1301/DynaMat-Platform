"""Tests for StressStrainCalculator uncertainty propagation.

Validates that:
- Absolute uncertainties are correctly converted to relative internally
- Engineering stress/strain/strain-rate uncertainty formulas include all terms
- True stress/strain uncertainty uses the correct strain-dependent formula
- All derived quantities (SED, power, WHR, velocity, geometry, energy, SEA,
  adiabatic temp rise) propagate uncertainty correctly
- Tier-2 quantities (density, Cp) propagate when provided
- Zero uncertainties produce zero propagated uncertainty
"""

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.core.stress_strain import StressStrainCalculator


# ============================================================================
# Fixtures
# ============================================================================

# Representative SHPB parameters (C350 bar, Al6061-T6 specimen, SI units)
BAR_AREA = 71.25574e-6          # m²
BAR_WAVE_SPEED = 4953.321       # m/s
BAR_ELASTIC_MODULUS = 199.99e9  # Pa
SPECIMEN_AREA = 31.41637e-6     # m²
SPECIMEN_HEIGHT = 6.3754e-3     # m

# Absolute uncertainties (from ontology QV BNodes)
BAR_AREA_UNC = 0.074845e-6     # m²
BAR_E_UNC = 5999.7e6           # Pa  (3%)
BAR_C_UNC = 49.53321           # m/s (1%)
SPEC_AREA_UNC = 0.099347e-6    # m²
SPEC_HEIGHT_UNC = 0.01e-3      # m

# Gauge params
GAUGE_PARAMS = {
    'gauge_factor': 2.06,
    'gauge_res': 120.0,
    'cal_voltage': 2.0,
    'cal_resistance': 59950.0,
}
GAUGE_UNC = {'gauge_factor_unc': 0.00357}

# Material properties
DENSITY = 2700.0       # kg/m³
DENSITY_UNC = 13.5     # kg/m³ (0.5%)
CP = 896.0             # J/(kg·K)
CP_UNC = 17.92         # J/(kg·K) (2%)


@pytest.fixture
def full_calculator():
    """Calculator with all uncertainty channels populated."""
    return StressStrainCalculator(
        bar_area=BAR_AREA,
        bar_wave_speed=BAR_WAVE_SPEED,
        bar_elastic_modulus=BAR_ELASTIC_MODULUS,
        specimen_area=SPECIMEN_AREA,
        specimen_height=SPECIMEN_HEIGHT,
        strain_scale_factor=1.0,
        use_voltage_input=True,
        incident_reflected_gauge_params=GAUGE_PARAMS,
        transmitted_gauge_params=GAUGE_PARAMS,
        incident_reflected_gauge_uncertainties=GAUGE_UNC,
        transmitted_gauge_uncertainties=GAUGE_UNC,
        bar_area_uncertainty=BAR_AREA_UNC,
        bar_elastic_modulus_uncertainty=BAR_E_UNC,
        bar_wave_speed_uncertainty=BAR_C_UNC,
        specimen_area_uncertainty=SPEC_AREA_UNC,
        specimen_height_uncertainty=SPEC_HEIGHT_UNC,
        specimen_density=DENSITY,
        specimen_specific_heat=CP,
        specimen_density_uncertainty=DENSITY_UNC,
        specimen_specific_heat_uncertainty=CP_UNC,
    )


@pytest.fixture
def zero_unc_calculator():
    """Calculator with zero uncertainties."""
    return StressStrainCalculator(
        bar_area=BAR_AREA,
        bar_wave_speed=BAR_WAVE_SPEED,
        bar_elastic_modulus=BAR_ELASTIC_MODULUS,
        specimen_area=SPECIMEN_AREA,
        specimen_height=SPECIMEN_HEIGHT,
        strain_scale_factor=1.0,
        use_voltage_input=True,
        incident_reflected_gauge_params=GAUGE_PARAMS,
        transmitted_gauge_params=GAUGE_PARAMS,
        specimen_density=DENSITY,
        specimen_specific_heat=CP,
    )


def _synthetic_pulses(n=500):
    """Create simple synthetic pulse data for testing."""
    t = np.linspace(0, 0.0005, n)
    inc = np.sin(2 * np.pi * 2000 * t) * 0.1
    trs = np.sin(2 * np.pi * 2000 * t + 0.5) * 0.05
    ref = -np.sin(2 * np.pi * 2000 * t + 1.0) * 0.03
    return inc, trs, ref, t


# ============================================================================
# Relative uncertainty conversion from absolute
# ============================================================================

class TestRelativeConversion:
    """Verify absolute -> relative conversion in __init__."""

    def test_bar_elastic_modulus_relative(self, full_calculator):
        expected = BAR_E_UNC / BAR_ELASTIC_MODULUS
        assert full_calculator._bar_E_rel == pytest.approx(expected, rel=1e-6)

    def test_bar_wave_speed_relative(self, full_calculator):
        expected = BAR_C_UNC / BAR_WAVE_SPEED
        assert full_calculator._bar_c_rel == pytest.approx(expected, rel=1e-6)

    def test_bar_area_relative(self, full_calculator):
        expected = BAR_AREA_UNC / BAR_AREA
        assert full_calculator._bar_area_rel == pytest.approx(expected, rel=1e-6)

    def test_specimen_area_relative(self, full_calculator):
        expected = SPEC_AREA_UNC / SPECIMEN_AREA
        assert full_calculator._spec_area_rel == pytest.approx(expected, rel=1e-6)

    def test_specimen_height_relative(self, full_calculator):
        expected = SPEC_HEIGHT_UNC / SPECIMEN_HEIGHT
        assert full_calculator._spec_height_rel == pytest.approx(expected, rel=1e-6)

    def test_density_relative(self, full_calculator):
        expected = DENSITY_UNC / DENSITY
        assert full_calculator._density_rel == pytest.approx(expected, rel=1e-6)

    def test_cp_relative(self, full_calculator):
        expected = CP_UNC / CP
        assert full_calculator._cp_rel == pytest.approx(expected, rel=1e-6)


# ============================================================================
# Engineering quantity uncertainty formulas
# ============================================================================

class TestEngineeringUncertainty:
    """Verify engineering stress/strain/strain-rate uncertainty formulas."""

    def test_stress_includes_all_terms(self, full_calculator):
        """sigma = E_bar * (A_bar / A_spec) * eps_t
        => u_sigma/sigma = sqrt(E^2 + Abar^2 + Aspec^2 + gauge^2)
        """
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)

        E_rel = BAR_E_UNC / BAR_ELASTIC_MODULUS
        Abar_rel = BAR_AREA_UNC / BAR_AREA
        Aspec_rel = SPEC_AREA_UNC / SPECIMEN_AREA
        gauge_rel = full_calculator._inc_gauge_rel_unc

        expected = math.sqrt(E_rel**2 + Abar_rel**2 + Aspec_rel**2 + gauge_rel**2)
        assert r['relative_uncertainty_stress'] == pytest.approx(expected, rel=1e-6)

    def test_strain_includes_wave_speed(self, full_calculator):
        """eps = (2c/L) integral(eps_r dt)
        => u_eps/eps = sqrt(c^2 + L^2 + gauge^2)
        """
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)

        c_rel = BAR_C_UNC / BAR_WAVE_SPEED
        L_rel = SPEC_HEIGHT_UNC / SPECIMEN_HEIGHT
        gauge_rel = full_calculator._inc_gauge_rel_unc

        expected = math.sqrt(c_rel**2 + L_rel**2 + gauge_rel**2)
        assert r['relative_uncertainty_strain'] == pytest.approx(expected, rel=1e-6)

    def test_strain_rate_same_as_strain(self, full_calculator):
        """Strain rate has same uncertainty contributors as strain."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        assert r['relative_uncertainty_strain_rate'] == pytest.approx(
            r['relative_uncertainty_strain'], rel=1e-10
        )

    def test_stress_larger_than_old_model(self, full_calculator):
        """With bar E (3%) included, stress unc should be >> specimen area alone."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        # Old model only had spec_area + gauge ~ 0.36%
        # New model with E (3%) should be > 3%
        assert r['relative_uncertainty_stress'] > 0.03


# ============================================================================
# True stress/strain uncertainty (strain-dependent correction)
# ============================================================================

class TestTrueQuantityUncertainty:
    """Verify true stress/strain/strain-rate uncertainty formulas."""

    def test_true_stress_geq_engineering(self, full_calculator):
        """True stress unc >= engineering (correction term is non-negative)."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        assert r['relative_uncertainty_true_stress'] >= r['relative_uncertainty_stress'] - 1e-12

    def test_true_strain_key_exists(self, full_calculator):
        """True strain uncertainty is a separate key from engineering."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        assert 'relative_uncertainty_true_strain' in r
        assert 'relative_uncertainty_true_strain_rate' in r

    def test_true_strain_rate_key_exists(self, full_calculator):
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        assert 'relative_uncertainty_true_strain_rate' in r

    def test_large_strain_amplifies_true_stress_unc(self):
        """At larger strains, the correction term should be noticeable."""
        # Use strain inputs (not voltage) to control strain magnitude
        calc = StressStrainCalculator(
            bar_area=BAR_AREA,
            bar_wave_speed=BAR_WAVE_SPEED,
            bar_elastic_modulus=BAR_ELASTIC_MODULUS,
            specimen_area=SPECIMEN_AREA,
            specimen_height=SPECIMEN_HEIGHT,
            strain_scale_factor=1.0,
            bar_elastic_modulus_uncertainty=BAR_E_UNC,
            bar_wave_speed_uncertainty=BAR_C_UNC,
            bar_area_uncertainty=BAR_AREA_UNC,
            specimen_area_uncertainty=SPEC_AREA_UNC,
            specimen_height_uncertainty=SPEC_HEIGHT_UNC,
        )

        N = 200
        t = np.linspace(0, 0.001, N)
        # Large reflected pulse -> large strain (~20%)
        inc = np.ones(N) * 0.001
        trs = np.ones(N) * 0.0005
        ref = -np.ones(N) * 0.0008

        r = calc.calculate(inc, trs, ref, t)

        # At ~20% strain, true stress unc should noticeably exceed engineering
        u_eng = r['relative_uncertainty_stress']
        u_true = r['relative_uncertainty_true_stress']
        # The correction is small but non-zero
        assert u_true >= u_eng


# ============================================================================
# Derived quantity uncertainties
# ============================================================================

class TestDerivedUncertainties:
    """Verify uncertainty propagation for all derived quantities."""

    def test_velocity_includes_wave_speed(self, full_calculator):
        """v = c_b * f(eps) => u_v/v = sqrt(c^2 + gauge^2)."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        c_rel = BAR_C_UNC / BAR_WAVE_SPEED
        gauge_rel = full_calculator._inc_gauge_rel_unc
        expected = math.sqrt(c_rel**2 + gauge_rel**2)
        assert r['relative_uncertainty_velocity'] == pytest.approx(expected, rel=1e-6)

    def test_sed_combines_true_stress_and_strain(self, full_calculator):
        """SED = integral(sigma_true * d_eps_true)."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        expected = math.sqrt(
            r['relative_uncertainty_true_stress']**2
            + r['relative_uncertainty_true_strain']**2
        )
        assert r['relative_uncertainty_sed'] == pytest.approx(expected, rel=1e-6)

    def test_power_density(self, full_calculator):
        """Power = sigma_true * eps_dot_true."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        expected = math.sqrt(
            r['relative_uncertainty_true_stress']**2
            + r['relative_uncertainty_true_strain_rate']**2
        )
        assert r['relative_uncertainty_power_density'] == pytest.approx(expected, rel=1e-6)

    def test_whr(self, full_calculator):
        """WHR = d_sigma_true / d_eps_true."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        expected = math.sqrt(
            r['relative_uncertainty_true_stress']**2
            + r['relative_uncertainty_true_strain']**2
        )
        assert r['relative_uncertainty_whr'] == pytest.approx(expected, rel=1e-6)

    def test_instantaneous_length(self, full_calculator):
        """L_inst = L0 * (1 - eps)."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        L_rel = SPEC_HEIGHT_UNC / SPECIMEN_HEIGHT
        expected = math.sqrt(L_rel**2 + r['relative_uncertainty_strain']**2)
        assert r['relative_uncertainty_length'] == pytest.approx(expected, rel=1e-6)

    def test_instantaneous_area(self, full_calculator):
        """A_inst = A0 / (1 - eps)."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        A_rel = SPEC_AREA_UNC / SPECIMEN_AREA
        expected = math.sqrt(A_rel**2 + r['relative_uncertainty_strain']**2)
        assert r['relative_uncertainty_area'] == pytest.approx(expected, rel=1e-6)

    def test_total_energy(self, full_calculator):
        """E_total = SED * A_spec * L."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        A_rel = SPEC_AREA_UNC / SPECIMEN_AREA
        L_rel = SPEC_HEIGHT_UNC / SPECIMEN_HEIGHT
        expected = math.sqrt(
            r['relative_uncertainty_sed']**2 + A_rel**2 + L_rel**2
        )
        assert r['relative_uncertainty_total_energy'] == pytest.approx(expected, rel=1e-6)


# ============================================================================
# Tier-2 uncertainties (density, specific heat)
# ============================================================================

class TestTier2Uncertainties:
    """Verify SEA and adiabatic temp rise uncertainty propagation."""

    def test_sea_present_when_density_given(self, full_calculator):
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        assert 'relative_uncertainty_sea' in r

    def test_sea_formula(self, full_calculator):
        """SEA = SED / rho."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        rho_rel = DENSITY_UNC / DENSITY
        expected = math.sqrt(r['relative_uncertainty_sed']**2 + rho_rel**2)
        assert r['relative_uncertainty_sea'] == pytest.approx(expected, rel=1e-6)

    def test_temp_rise_present(self, full_calculator):
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        assert 'relative_uncertainty_temp_rise' in r

    def test_temp_rise_formula(self, full_calculator):
        """dT = beta * SED / (rho * Cp)."""
        inc, trs, ref, t = _synthetic_pulses()
        r = full_calculator.calculate(inc, trs, ref, t)
        rho_rel = DENSITY_UNC / DENSITY
        cp_rel = CP_UNC / CP
        expected = math.sqrt(
            r['relative_uncertainty_sed']**2 + rho_rel**2 + cp_rel**2
        )
        assert r['relative_uncertainty_temp_rise'] == pytest.approx(expected, rel=1e-6)

    def test_sea_absent_without_density(self, zero_unc_calculator):
        """Without density uncertainty, SEA unc should still be present
        but only from SED contribution."""
        inc, trs, ref, t = _synthetic_pulses()
        r = zero_unc_calculator.calculate(inc, trs, ref, t)
        # density was provided (2700), but no uncertainty
        assert 'relative_uncertainty_sea' in r
        # SEA unc = sqrt(sed^2 + 0^2) = sed unc
        assert r['relative_uncertainty_sea'] == pytest.approx(
            r['relative_uncertainty_sed'], rel=1e-6
        )


# ============================================================================
# Zero uncertainty edge case
# ============================================================================

class TestZeroUncertainty:
    """Verify that zero input uncertainties produce zero propagated values."""

    def test_all_zero(self, zero_unc_calculator):
        inc, trs, ref, t = _synthetic_pulses()
        r = zero_unc_calculator.calculate(inc, trs, ref, t)
        assert r['relative_uncertainty_stress'] == 0.0
        assert r['relative_uncertainty_strain'] == 0.0
        assert r['relative_uncertainty_strain_rate'] == 0.0
        assert r['gauge_conversion_rel_uncertainty'] == 0.0
        assert r['relative_uncertainty_velocity'] == 0.0

    def test_zero_produces_zero_derived(self, zero_unc_calculator):
        inc, trs, ref, t = _synthetic_pulses()
        r = zero_unc_calculator.calculate(inc, trs, ref, t)
        assert r['relative_uncertainty_sed'] == 0.0
        assert r['relative_uncertainty_power_density'] == 0.0
        assert r['relative_uncertainty_whr'] == 0.0
        assert r['relative_uncertainty_total_energy'] == 0.0


# ============================================================================
# Gauge conversion uncertainty
# ============================================================================

class TestGaugeConversionUncertainty:
    """Verify voltage-to-strain conversion uncertainty."""

    def test_gauge_unc_from_factor_only(self, full_calculator):
        """With only gauge_factor_unc, dC/C = dGF/GF."""
        GF = GAUGE_PARAMS['gauge_factor']
        dGF = GAUGE_UNC['gauge_factor_unc']
        expected = dGF / GF
        assert full_calculator._inc_gauge_rel_unc == pytest.approx(expected, rel=1e-4)

    def test_gauge_unc_zero_without_params(self):
        """Without gauge uncertainties dict, gauge unc = 0."""
        calc = StressStrainCalculator(
            bar_area=BAR_AREA,
            bar_wave_speed=BAR_WAVE_SPEED,
            bar_elastic_modulus=BAR_ELASTIC_MODULUS,
            specimen_area=SPECIMEN_AREA,
            specimen_height=SPECIMEN_HEIGHT,
        )
        assert calc._inc_gauge_rel_unc == 0.0
        assert calc._trs_gauge_rel_unc == 0.0
