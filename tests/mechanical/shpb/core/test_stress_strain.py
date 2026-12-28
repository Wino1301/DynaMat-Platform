"""Unit tests for dynamat.mechanical.shpb.core.stress_strain.

``StressStrainCalculator`` is the SHPB analysis pipeline's final
stage — engineering / true / energy / geometry / thermal quantities
from aligned incident, transmitted, reflected pulses.

Tests focus on:

- ``ProvenanceRule`` dataclass + ``SHPB_PROVENANCE_RULES`` table
  + ``walk_to_pulses`` transitive ancestry resolver.
- ``_compute_gauge_conversion_rel_uncertainty`` static helper.
- Constructor: input validation (use_voltage_input + missing params),
  relative-uncertainty conversion, defaults.
- ``_normalize_inputs`` strain-scale-factor + voltage path.
- Per-method physics formulas (1-wave + 3-wave + face velocities +
  true quantities + energy + power + geometry).
- ``voltage_to_strain`` gauge formula.

The full ``calculate()`` orchestrator's uncertainty surface is
covered by ``tests/unc/test_calculator_uncertainty.py``; here we
test it only on the happy path (verify keys + array lengths).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from dynamat.mechanical.shpb.core.stress_strain import (
    _strain_origin_index,
    ProvenanceRule,
    SHPB_PROVENANCE_RULES,
    StressStrainCalculator,
    walk_to_pulses,
)


# ============================================================================
# Realistic SS316 bar + Aluminum specimen values (all SI)
# ============================================================================

_BAR_AREA = 283.53e-6      # m² (~19 mm diameter)
_BAR_C = 4953.3            # m/s
_BAR_E = 199.99e9          # Pa (200 GPa)
_SPEC_AREA = 126.68e-6     # m²  (~12.7 mm diameter)
_SPEC_H = 6.5e-3           # m (6.5 mm height)


# ============================================================================
# ProvenanceRule dataclass
# ============================================================================

class TestProvenanceRule:

    def test_pulse_rule_construction(self):
        r = ProvenanceRule(kind='pulse', sources=('incident',))
        assert r.kind == 'pulse'
        assert r.sources == ('incident',)
        assert r.unc_channel is None

    def test_intermediate_rule_with_unc_channel(self):
        r = ProvenanceRule(
            kind='intermediate', sources=('strain_1w',), unc_channel='strain',
        )
        assert r.kind == 'intermediate'
        assert r.unc_channel == 'strain'

    def test_frozen(self):
        r = ProvenanceRule(kind='pulse', sources=('incident',))
        with pytest.raises(Exception):
            r.kind = 'intermediate'  # type: ignore


# ============================================================================
# SHPB_PROVENANCE_RULES sanity
# ============================================================================

class TestProvenanceRulesTable:

    def test_raw_pulse_rules_present(self):
        for key in ('time', 'incident', 'transmitted', 'reflected'):
            assert key in SHPB_PROVENANCE_RULES
            assert SHPB_PROVENANCE_RULES[key].kind == 'pulse'

    def test_one_wave_engineering_rules(self):
        for key in ('strain_1w', 'stress_1w', 'strain_rate_1w'):
            r = SHPB_PROVENANCE_RULES[key]
            assert r.kind == 'pulse'
            assert r.unc_channel is not None

    def test_true_quantities_are_intermediate(self):
        for key in (
            'true_strain_1w', 'true_stress_1w', 'true_strain_rate_1w',
            'true_strain_3w', 'true_stress_3w', 'true_strain_rate_3w',
        ):
            r = SHPB_PROVENANCE_RULES[key]
            assert r.kind == 'intermediate'

    def test_strain_energy_density_sources_are_true_quantities(self):
        r = SHPB_PROVENANCE_RULES['strain_energy_density_1w']
        assert set(r.sources) == {'true_stress_1w', 'true_strain_1w'}


# ============================================================================
# walk_to_pulses
# ============================================================================

class TestWalkToPulses:

    def test_raw_pulse_returns_itself(self):
        assert walk_to_pulses('incident') == ('incident',)

    def test_one_wave_engineering_resolves_to_raw(self):
        # strain_1w is 'pulse' kind with source 'reflected'
        assert walk_to_pulses('strain_1w') == ('reflected',)

    def test_true_stress_3w_walks_through_intermediates(self):
        # true_stress_3w ← (stress_3w, strain_3w) → both pulse
        # sources combined → (incident, reflected, transmitted)
        result = walk_to_pulses('true_stress_3w')
        assert set(result) == {'incident', 'reflected', 'transmitted'}

    def test_strain_energy_density_resolves_to_raw_pulses(self):
        # SED_1w ← (true_stress_1w, true_strain_1w)
        # true_stress_1w ← (stress_1w, strain_1w) → (transmitted, reflected)
        # true_strain_1w ← strain_1w → reflected
        # Union: (reflected, transmitted)
        result = walk_to_pulses('strain_energy_density_1w')
        assert set(result) == {'reflected', 'transmitted'}

    def test_result_is_sorted_unique(self):
        result = walk_to_pulses('strain_energy_density_3w')
        assert list(result) == sorted(set(result))

    def test_unknown_column_raises_keyerror(self):
        with pytest.raises(KeyError):
            walk_to_pulses('not_a_real_column')

    def test_custom_rules_table(self):
        custom = {
            'foo': ProvenanceRule(kind='pulse', sources=('time',)),
        }
        assert walk_to_pulses('foo', rules=custom) == ('time',)


# ============================================================================
# _compute_gauge_conversion_rel_uncertainty
# ============================================================================

class TestGaugeConversionRelUncertainty:

    def test_none_inputs_return_zero(self):
        assert StressStrainCalculator._compute_gauge_conversion_rel_uncertainty(
            None, None,
        ) == 0.0

    def test_no_uncertainties_returns_zero(self):
        params = {'gauge_factor': 2.0, 'gauge_res': 350.0,
                  'cal_voltage': 1.0, 'cal_resistance': 100e3}
        unc = {}
        result = StressStrainCalculator._compute_gauge_conversion_rel_uncertainty(
            params, unc,
        )
        assert result == 0.0

    def test_gauge_factor_uncertainty_only(self):
        params = {'gauge_factor': 2.0, 'gauge_res': 350.0,
                  'cal_voltage': 1.0, 'cal_resistance': 100e3}
        unc = {'gauge_factor_unc': 0.02}  # 1% relative
        result = StressStrainCalculator._compute_gauge_conversion_rel_uncertainty(
            params, unc,
        )
        # Only GF contributes — result = sqrt((0.02/2.0)²) = 0.01
        assert result == pytest.approx(0.01)

    def test_combined_rss_propagation(self):
        params = {'gauge_factor': 2.0, 'gauge_res': 350.0,
                  'cal_voltage': 1.0, 'cal_resistance': 100e3}
        unc = {
            'gauge_factor_unc': 0.02,    # 1%
            'cal_voltage_unc': 0.01,     # 1%
        }
        result = StressStrainCalculator._compute_gauge_conversion_rel_uncertainty(
            params, unc,
        )
        # sqrt((0.01)² + (0.01)²) = 0.01414
        assert result == pytest.approx(math.sqrt(0.01**2 + 0.01**2))


# ============================================================================
# Constructor
# ============================================================================

class TestConstruction:

    def _calc(self, **overrides):
        defaults = dict(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )
        defaults.update(overrides)
        return StressStrainCalculator(**defaults)

    def test_basic_attrs_stored(self):
        c = self._calc()
        assert c.bar_area == _BAR_AREA
        assert c.bar_wave_speed == _BAR_C
        assert c.bar_elastic_modulus == _BAR_E
        assert c.specimen_height == _SPEC_H

    def test_area_ratio_computed(self):
        c = self._calc()
        assert c.area_ratio == pytest.approx(_BAR_AREA / _SPEC_AREA)

    def test_no_specimen_no_area_ratio(self):
        c = self._calc(specimen_area=None)
        assert c.area_ratio is None

    def test_strain_scale_factor_default_1e4(self):
        assert self._calc().strain_scale_factor == 1e4

    def test_relative_uncertainty_conversion(self):
        c = self._calc(
            bar_area_uncertainty=_BAR_AREA * 0.01,           # 1%
            bar_elastic_modulus_uncertainty=_BAR_E * 0.02,    # 2%
        )
        assert c._bar_area_rel == pytest.approx(0.01)
        assert c._bar_E_rel == pytest.approx(0.02)

    def test_zero_uncertainty_yields_zero_relative(self):
        c = self._calc()
        assert c._bar_area_rel == 0.0
        assert c._bar_E_rel == 0.0
        assert c._bar_c_rel == 0.0


class TestConstructorVoltageValidation:

    _PARAMS = {
        'gauge_factor': 2.0, 'gauge_res': 350.0,
        'cal_voltage': 1.0, 'cal_resistance': 100e3,
    }

    def test_voltage_input_requires_ir_params(self):
        with pytest.raises(ValueError, match="incident_reflected_gauge_params"):
            StressStrainCalculator(
                bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
                bar_elastic_modulus=_BAR_E,
                specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
                use_voltage_input=True,
                transmitted_gauge_params=self._PARAMS,
            )

    def test_voltage_input_requires_transmitted_params(self):
        with pytest.raises(ValueError, match="transmitted_gauge_params"):
            StressStrainCalculator(
                bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
                bar_elastic_modulus=_BAR_E,
                specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
                use_voltage_input=True,
                incident_reflected_gauge_params=self._PARAMS,
            )

    def test_missing_key_in_ir_params(self):
        bad = {'gauge_factor': 2.0, 'gauge_res': 350.0}  # missing 2 keys
        with pytest.raises(ValueError, match="missing required keys"):
            StressStrainCalculator(
                bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
                bar_elastic_modulus=_BAR_E,
                specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
                use_voltage_input=True,
                incident_reflected_gauge_params=bad,
                transmitted_gauge_params=self._PARAMS,
            )

    def test_valid_voltage_setup_constructs(self):
        c = StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
            use_voltage_input=True,
            incident_reflected_gauge_params=self._PARAMS,
            transmitted_gauge_params=self._PARAMS,
        )
        assert c.use_voltage_input is True


# ============================================================================
# _normalize_inputs
# ============================================================================

class TestNormalizeInputs:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_scale_factor_division(self, calc):
        inc = np.ones(5) * 1e4
        trs = np.ones(5) * 2e4
        ref = np.ones(5) * 5e3
        i, t, r = calc._normalize_inputs(inc, trs, ref)
        np.testing.assert_array_equal(i, np.ones(5) * 1.0)
        np.testing.assert_array_equal(t, np.ones(5) * 2.0)
        np.testing.assert_array_equal(r, np.ones(5) * 0.5)

    def test_custom_scale_factor(self):
        c = StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
            strain_scale_factor=1.0,
        )
        inc = np.array([1.0, 2.0, 3.0])
        i, _, _ = c._normalize_inputs(inc, inc, inc)
        np.testing.assert_array_equal(i, inc)


# ============================================================================
# voltage_to_strain
# ============================================================================

class TestVoltageToStrain:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_conversion_formula(self, calc):
        # C = Rg / (Vcal * GF * (Rg + Rcal))
        # With Rg=350, GF=2, Vcal=1, Rcal=100000:
        # C = 350 / (1 * 2 * 100350) = 1.744e-3
        params = {
            'gauge_res': 350.0, 'gauge_factor': 2.0,
            'cal_voltage': 1.0, 'cal_resistance': 100e3,
        }
        voltage = np.array([1.0, 2.0, 5.0])
        strain = calc.voltage_to_strain(voltage, params)
        expected_C = 350.0 / (1.0 * 2.0 * (350.0 + 100e3))
        np.testing.assert_allclose(strain, voltage * expected_C)

    def test_missing_key_raises_keyerror(self, calc):
        with pytest.raises(KeyError):
            calc.voltage_to_strain(
                np.array([1.0]),
                {'gauge_res': 350.0},  # missing 3 keys
            )


# ============================================================================
# Individual 1-wave methods
# ============================================================================

class TestOneWaveMethods:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_particle_velocity_1w(self, calc):
        trs = np.array([0.0, 0.001, -0.002])
        v = calc.particle_velocity_1w(trs)
        expected = np.abs(_BAR_C * trs)
        np.testing.assert_allclose(v, expected)

    def test_bar_force_1w(self, calc):
        trs = np.array([0.001, 0.002])
        f = calc.bar_force_1w(trs)
        expected = np.abs(_BAR_AREA * _BAR_E * trs)
        np.testing.assert_allclose(f, expected)

    def test_strain_rate_1w(self, calc):
        # ε̇ = 2c/L * ε_ref
        ref = np.array([0.001, 0.0005])
        result = calc.strain_rate_1w(ref)
        expected = np.abs((2 * _BAR_C / _SPEC_H) * ref)
        np.testing.assert_allclose(result, expected)

    def test_stress_1w(self, calc):
        # σ = E * A_bar/A_spec * ε_trs
        trs = np.array([0.001, 0.002])
        sigma = calc.stress_1w(trs)
        expected = np.abs(_BAR_E * (_BAR_AREA / _SPEC_AREA) * trs)
        np.testing.assert_allclose(sigma, expected)

    def test_strain_1w_integral(self, calc):
        # ε = (2c/L) * ∫ ε_ref dt
        ref = np.ones(100) * 0.0001  # constant
        time = np.linspace(0.0, 1e-3, 100)
        eps = calc.strain_1w(ref, time)
        # Last point: (2c/L) * (0.0001 * 1e-3)
        expected_final = (2 * _BAR_C / _SPEC_H) * 0.0001 * 1e-3
        assert eps[-1] == pytest.approx(expected_final, rel=0.01)

    def test_true_strain_1w_compressive(self, calc):
        # true ε = -ln(1 - ε)
        eps = np.array([0.05, 0.10, 0.20])
        true_eps = calc.true_strain_1w(eps)
        np.testing.assert_allclose(true_eps, -np.log(1 - eps))

    def test_true_stress_1w_compressive(self, calc):
        # true σ = σ * (1 - ε)
        sigma = np.array([100e6, 200e6])
        eps = np.array([0.05, 0.10])
        ts = calc.true_stress_1w(sigma, eps)
        np.testing.assert_allclose(ts, sigma * (1 - eps))


# ============================================================================
# Individual 3-wave methods
# ============================================================================

class TestThreeWaveMethods:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_particle_velocity_3w(self, calc):
        # v_1 = c(ε_i - ε_r).  Signs as the processed files store them:
        # the incident pulse compressive (negative), the reflected one
        # tensile (positive).
        inc = np.array([-0.001, -0.002])
        ref = np.array([0.0005, 0.001])
        v = calc.particle_velocity_3w(inc, ref)
        np.testing.assert_allclose(v, np.abs(_BAR_C * (inc - ref)))
        np.testing.assert_array_equal(v, calc.input_face_velocity(inc, ref))

    def test_particle_velocity_3w_at_equilibrium_is_not_the_output_face(self, calc):
        # At equilibrium ε_i + ε_r = ε_t, so the sum the method used to
        # take gave the output-face velocity and lay on the 1-wave
        # curve.  DYNML-SS316-0016 at 60 µs: input face 26.4 m/s,
        # output face 11.8 m/s.
        inc, ref = np.array([-3.852e-3]), np.array([1.470e-3])
        trs = inc + ref
        assert calc.particle_velocity_3w(inc, ref)[0] == pytest.approx(26.36, abs=0.01)
        assert calc.output_face_velocity(trs)[0] == pytest.approx(11.80, abs=0.01)

    def test_bar_displacement_3w(self, calc):
        # u_1 = c ∫(ε_i - ε_r) dt: constant pulses give a straight line,
        # the running integral of the 3-wave velocity.
        n, dt = 101, 1e-7
        inc = np.full(n, -2e-3)
        ref = np.full(n, 1e-3)
        u = calc.bar_displacement_3w(inc, ref, dt=dt)
        np.testing.assert_allclose(u, _BAR_C * 3e-3 * np.arange(n) * dt)
        np.testing.assert_allclose(
            u,
            cumulative_trapezoid(calc.particle_velocity_3w(inc, ref), dx=dt, initial=0),
        )

    def test_calculate_writes_the_input_face_columns(self):
        # The orchestrator's 3-wave velocity column is the input-face
        # column, and its displacement integrates it.
        calc = StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
            strain_scale_factor=1.0,
        )
        n, front, dt = 200, 50, 1e-7
        t = (np.arange(n) - front) * dt
        inc = np.where(t >= 0, -2e-3, 0.0)
        ref = np.where(t >= 0, 0.8e-3, 0.0)
        results = calc.calculate(inc, inc + ref, ref, t)
        np.testing.assert_array_equal(
            results['particle_velocity_3w'], results['input_face_velocity'],
        )
        np.testing.assert_allclose(
            results['bar_displacement_3w'],
            cumulative_trapezoid(results['input_face_velocity'], dx=dt, initial=0),
        )

    def test_bar_force_3w(self, calc):
        inc = np.array([0.001])
        ref = np.array([0.0005])
        f = calc.bar_force_3w(inc, ref)
        np.testing.assert_allclose(f, np.abs(_BAR_AREA * _BAR_E * (inc + ref)))

    def test_strain_rate_3w(self, calc):
        # ε̇ = (c/L) * (ε_i - ε_r - ε_t)
        inc = np.array([0.001])
        ref = np.array([0.0002])
        trs = np.array([0.0003])
        rate = calc.strain_rate_3w(inc, ref, trs)
        np.testing.assert_allclose(
            rate, np.abs((_BAR_C / _SPEC_H) * (inc - ref - trs)),
        )

    def test_stress_3w(self, calc):
        # σ = E * A_bar/A_spec * (ε_i + ε_r)
        inc = np.array([0.001])
        ref = np.array([0.0005])
        sigma = calc.stress_3w(inc, ref)
        np.testing.assert_allclose(
            sigma, np.abs(_BAR_E * (_BAR_AREA / _SPEC_AREA) * (inc + ref)),
        )


# ============================================================================
# Face velocities
# ============================================================================

class TestFaceVelocities:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_input_face_velocity(self, calc):
        # v_1 = c(ε_i - ε_r)
        inc = np.array([0.001])
        ref = np.array([0.0005])
        v = calc.input_face_velocity(inc, ref)
        np.testing.assert_allclose(v, np.abs(_BAR_C * (inc - ref)))

    def test_output_face_velocity(self, calc):
        # v_2 = c * ε_t
        trs = np.array([0.001])
        v = calc.output_face_velocity(trs)
        np.testing.assert_allclose(v, np.abs(_BAR_C * trs))

    def test_deformation_velocity(self, calc):
        # v_def = c(ε_i - ε_r - ε_t)
        inc = np.array([0.001])
        ref = np.array([0.0002])
        trs = np.array([0.0003])
        v = calc.deformation_velocity(inc, ref, trs)
        np.testing.assert_allclose(
            v, np.abs(_BAR_C * (inc - ref - trs)),
        )


# ============================================================================
# Energy methods
# ============================================================================

class TestEnergyMethods:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
            specimen_density=2800.0,             # kg/m³ (Al)
            specimen_specific_heat=900.0,        # J/(kg·K)
        )

    def test_strain_energy_density_constant_stress(self, calc):
        # SED = ∫ σ dε. For constant σ=100 MPa over ε from 0 to 0.1:
        # SED at ε=0.1 should be 100e6 × 0.1 = 1e7 J/m³
        sigma = np.ones(101) * 100e6
        eps = np.linspace(0.0, 0.1, 101)
        sed = calc.strain_energy_density(sigma, eps)
        assert sed[-1] == pytest.approx(1e7, rel=0.01)

    def test_total_absorbed_energy(self, calc):
        # E = SED × A × L
        sed = np.array([1e6, 5e6])
        e = calc.total_absorbed_energy(sed)
        np.testing.assert_allclose(e, sed * _SPEC_AREA * _SPEC_H)

    def test_specific_energy_absorption(self, calc):
        # SEA = SED / ρ
        sed = np.array([1e6])
        sea = calc.specific_energy_absorption(sed)
        np.testing.assert_allclose(sea, sed / 2800.0)

    def test_specific_energy_absorption_requires_density(self):
        c = StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )
        with pytest.raises(ValueError, match="specimen_density"):
            c.specific_energy_absorption(np.array([1e6]))

    def test_adiabatic_temp_rise(self, calc):
        # ΔT = β × SED / (ρ × Cp); β=0.9 default
        sed = np.array([1e9])  # 1 GPa
        dT = calc.adiabatic_temp_rise(sed)
        expected = (0.9 * 1e9) / (2800.0 * 900.0)
        np.testing.assert_allclose(dT, expected)

    def test_adiabatic_temp_rise_requires_thermal_props(self):
        c = StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
            specimen_density=2800.0,
            # specific_heat omitted
        )
        with pytest.raises(ValueError, match="specific_heat"):
            c.adiabatic_temp_rise(np.array([1e6]))


# ============================================================================
# Power and work hardening
# ============================================================================

class TestPowerAndHardening:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_power_density(self, calc):
        # P = σ_true × ε̇_true
        sigma = np.array([100e6, 200e6])
        rate = np.array([1000.0, 2000.0])
        p = calc.power_density(sigma, rate)
        np.testing.assert_allclose(p, sigma * rate)

    def test_work_hardening_rate_linear_stress(self, calc):
        # θ = dσ/dε. For σ = 100 + 1000ε, θ = 1000 (Pa per unit strain).
        eps = np.linspace(0.0, 0.1, 11)
        sigma = 100.0 + 1000.0 * eps
        theta = calc.work_hardening_rate(sigma, eps)
        # Middle points should be ~1000 (gradients are noisy at endpoints)
        assert theta[5] == pytest.approx(1000.0, rel=0.01)

    def test_work_hardening_rate_replaces_non_finite_with_zero(self, calc):
        # Zero-strain region → infinite or NaN gradient
        eps = np.array([0.0, 0.0, 0.1, 0.2])  # repeated zero
        sigma = np.array([100.0, 100.0, 200.0, 300.0])
        theta = calc.work_hardening_rate(sigma, eps)
        # All values should be finite (NaN/inf replaced with 0)
        assert np.all(np.isfinite(theta))


# ============================================================================
# Geometry methods
# ============================================================================

class TestGeometryMethods:

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_instantaneous_length(self, calc):
        # L_inst = L₀ * (1 - ε)
        eps = np.array([0.0, 0.05, 0.10])
        L = calc.instantaneous_length(eps)
        np.testing.assert_allclose(L, _SPEC_H * (1 - eps))

    def test_instantaneous_area(self, calc):
        # A_inst = A₀ / (1 - ε)
        eps = np.array([0.0, 0.05, 0.10])
        A = calc.instantaneous_area(eps)
        np.testing.assert_allclose(A, _SPEC_AREA / (1 - eps))

    def test_instantaneous_area_clamps_denominator(self, calc):
        # Near ε=1.0, denominator clamps to 1e-10 to avoid divide-by-zero
        eps = np.array([0.999999999])
        A = calc.instantaneous_area(eps)
        # Should be finite even for ε very close to 1
        assert np.all(np.isfinite(A))


# ============================================================================
# Strain integration origin
# ============================================================================

class TestStrainIntegrationOrigin:
    """Strain accumulates from t=0, not from the segment buffer start.

    `PulseAligner.compute_aligned_time` puts t=0 at the incident-pulse
    front, so samples with t < 0 are pre-pulse baseline.  Integrating
    them produced a curve that sat flat at zero stress out to a finite
    strain and then rose almost vertically, because the polarity mask
    makes the reflected segment single-signed and the residue is
    therefore monotonic — it can never cancel.
    """

    def test_origin_index_zero_for_non_negative_axis(self):
        # Back-compat: callers passing arange(n)*dt keep integrating
        # from sample zero.
        t = np.arange(100) * 1e-7
        assert _strain_origin_index(t) == 0

    def test_origin_index_locates_zero_crossing(self):
        t = (np.arange(100) - 40) * 1e-7
        assert _strain_origin_index(t) == 40

    def test_origin_index_empty_array(self):
        assert _strain_origin_index(np.array([])) == 0

    @pytest.fixture
    def calc(self):
        return StressStrainCalculator(
            bar_area=_BAR_AREA, bar_wave_speed=_BAR_C,
            bar_elastic_modulus=_BAR_E,
            specimen_area=_SPEC_AREA, specimen_height=_SPEC_H,
        )

    def test_pre_pulse_baseline_excluded_from_strain(self, calc):
        # Constant baseline before t=0, real pulse after.  Only the
        # post-t0 part may contribute.
        n = 200
        front = 100
        t = (np.arange(n) - front) * 1e-6
        ref = np.zeros(n)
        ref[:front] = 1e-5      # pre-pulse residue
        ref[front:] = 1e-4      # the actual pulse

        eps = calc.strain_1w(ref, t)
        assert eps[front] == pytest.approx(0.0, abs=1e-15)
        assert np.all(eps[:front] == 0.0)
        # Final strain reflects only the post-t0 integral.
        expected = (2 * _BAR_C / _SPEC_H) * 1e-4 * (n - 1 - front) * 1e-6
        assert eps[-1] == pytest.approx(expected, rel=0.01)

    def test_baseline_residue_no_longer_offsets_final_strain(self, calc):
        # Same pulse, two baselines.  Final strain must not depend on
        # what sat in the buffer before t=0.
        n = 200
        front = 100
        t = (np.arange(n) - front) * 1e-6
        pulse = np.zeros(n)
        pulse[front:] = 1e-4

        clean = pulse.copy()
        dirty = pulse.copy()
        dirty[:front] = 5e-5

        assert calc.strain_1w(clean, t)[-1] == pytest.approx(
            calc.strain_1w(dirty, t)[-1], rel=1e-9
        )

    def test_non_negative_axis_matches_legacy_integration(self, calc):
        # Explicit back-compat pin: on a 0-based axis the result equals
        # a plain cumulative_trapezoid from sample zero.
        n = 100
        t = np.linspace(0.0, 1e-3, n)
        ref = np.ones(n) * 1e-4
        legacy = np.abs(
            (2 * _BAR_C / _SPEC_H) * cumulative_trapezoid(ref, t, initial=0)
        )
        np.testing.assert_allclose(calc.strain_1w(ref, t), legacy)

    def test_strain_3w_also_starts_at_origin(self, calc):
        n = 200
        front = 100
        t = (np.arange(n) - front) * 1e-6
        inc = np.zeros(n); inc[:front] = 1e-5
        ref = np.zeros(n); ref[:front] = -1e-5
        trs = np.zeros(n)
        eps = calc.strain_3w(inc, ref, trs, t)
        assert np.all(eps[:front] == 0.0)
        assert eps[-1] == pytest.approx(0.0, abs=1e-12)
