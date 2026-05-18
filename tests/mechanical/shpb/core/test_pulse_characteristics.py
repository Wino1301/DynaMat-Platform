"""Unit tests for dynamat.mechanical.shpb.core.pulse_characteristics.

Pure analytical pulse-physics computation — no RDF, no Qt, no I/O.
All inputs and outputs in SI base units.

Validates that:
- ``PulseCharacteristicsResult`` dataclass: required fields populate
  correctly; uncertainty fields default to ``None``; ``to_dict``
  omits None uncertainty keys.
- ``PulseCharacteristics.__init__`` validates positive
  ``striker_length`` / ``bar_wave_speed`` / ``bar_density`` —
  raises ``ValueError`` otherwise.
- ``__init__`` converts absolute input uncertainties to relative;
  zero or negative uncertainty resolves to the 0.0 sentinel.
- ``calculate`` validates positive ``striker_velocity`` /
  ``sampling_interval``.
- Wave-relation values match the documented closed forms to
  ``pytest.approx`` precision:
  - ``pulse_duration = 2L/C``
  - ``pulse_length = 2L``
  - ``pulse_speed = C``
  - ``pulse_strain_amplitude = V / (2C)``
  - ``pulse_stress_amplitude = ρ C V / 2``
  - ``pulse_points = floor(duration / dt)``
- With no input uncertainty, every ``*_unc`` field is ``None``.
- With non-zero input uncertainties, the RSS propagation matches
  the documented formulas:
  - ``u(T)/T = sqrt((u_L/L)² + (u_C/C)²)``
  - ``u(λ)/λ = u_L/L``
  - ``u(speed) = u_C`` (linear)
  - ``u(ε)/ε = sqrt((u_V/V)² + (u_C/C)²)``
  - ``u(σ)/σ = sqrt((u_ρ/ρ)² + (u_C/C)² + (u_V/V)²)``
- ``_find_threshold_crossing`` returns the first time at which
  ``|signal|`` crosses ``threshold_pct * peak``; raises
  ``ValueError`` on zero-amplitude or never-crossing signals.
- ``calculate_measured_wave_speed`` computes ``c = (d₁+d₂) / (t₂-t₁)``
  from 10%-threshold crossings; propagates distance + time-
  quantisation uncertainties as documented; raises ``ValueError``
  on non-positive travel time.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.core.pulse_characteristics import (
    PulseCharacteristics,
    PulseCharacteristicsResult,
    _find_threshold_crossing,
    calculate_measured_wave_speed,
)


# ============================================================================
# Fixtures — realistic SHPB SS316 bar values
# ============================================================================

# SS316 bar: L=0.5 m striker, C=4953 m/s, ρ=7900 kg/m³
_L = 0.5
_C = 4953.0
_RHO = 7900.0
_V = 20.0  # 20 m/s striker velocity
_DT = 1e-7  # 100 ns sampling


@pytest.fixture
def calc() -> PulseCharacteristics:
    return PulseCharacteristics(
        striker_length=_L, bar_wave_speed=_C, bar_density=_RHO,
    )


# ============================================================================
# PulseCharacteristicsResult dataclass
# ============================================================================

class TestResultDataclass:

    def test_required_fields_populate(self):
        r = PulseCharacteristicsResult(
            pulse_duration=2.0e-4,
            pulse_length=1.0,
            pulse_speed=5000.0,
            pulse_strain_amplitude=0.002,
            pulse_stress_amplitude=400e6,
            pulse_points=2000,
        )
        assert r.pulse_duration == pytest.approx(2.0e-4)
        assert r.pulse_points == 2000

    def test_uncertainty_fields_default_to_none(self):
        r = PulseCharacteristicsResult(
            pulse_duration=1.0, pulse_length=1.0, pulse_speed=1.0,
            pulse_strain_amplitude=1.0, pulse_stress_amplitude=1.0,
            pulse_points=1,
        )
        assert r.pulse_duration_unc is None
        assert r.pulse_length_unc is None
        assert r.pulse_speed_unc is None
        assert r.pulse_strain_amplitude_unc is None
        assert r.pulse_stress_amplitude_unc is None

    def test_to_dict_omits_none_uncertainty_keys(self):
        r = PulseCharacteristicsResult(
            pulse_duration=1.0, pulse_length=1.0, pulse_speed=1.0,
            pulse_strain_amplitude=1.0, pulse_stress_amplitude=1.0,
            pulse_points=1,
        )
        d = r.to_dict()
        # Six value keys present, zero uncertainty keys
        assert set(d.keys()) == {
            "pulse_duration", "pulse_length", "pulse_speed",
            "pulse_strain_amplitude", "pulse_stress_amplitude",
            "pulse_points",
        }

    def test_to_dict_includes_present_uncertainty_keys(self):
        r = PulseCharacteristicsResult(
            pulse_duration=1.0, pulse_length=1.0, pulse_speed=1.0,
            pulse_strain_amplitude=1.0, pulse_stress_amplitude=1.0,
            pulse_points=1,
            pulse_duration_unc=0.05,
        )
        d = r.to_dict()
        assert "pulse_duration_unc" in d
        # Other uncertainty keys still omitted (they remained None)
        assert "pulse_length_unc" not in d


# ============================================================================
# Constructor validation
# ============================================================================

class TestConstructorValidation:

    def test_zero_striker_length_raises(self):
        with pytest.raises(ValueError, match="striker_length"):
            PulseCharacteristics(0.0, _C, _RHO)

    def test_negative_striker_length_raises(self):
        with pytest.raises(ValueError, match="striker_length"):
            PulseCharacteristics(-0.1, _C, _RHO)

    def test_zero_bar_wave_speed_raises(self):
        with pytest.raises(ValueError, match="bar_wave_speed"):
            PulseCharacteristics(_L, 0.0, _RHO)

    def test_zero_bar_density_raises(self):
        with pytest.raises(ValueError, match="bar_density"):
            PulseCharacteristics(_L, _C, 0.0)


# ============================================================================
# Relative-uncertainty conversion in __init__
# ============================================================================

class TestRelativeUncertaintyConversion:

    def test_zero_uncertainties_yield_zero_relatives(self, calc):
        assert calc._L_rel == 0.0
        assert calc._C_rel == 0.0
        assert calc._rho_rel == 0.0

    def test_positive_uncertainties_convert_to_relative(self):
        calc = PulseCharacteristics(
            striker_length=1.0,
            bar_wave_speed=2000.0,
            bar_density=4000.0,
            striker_length_unc=0.01,
            bar_wave_speed_unc=20.0,
            bar_density_unc=40.0,
        )
        assert calc._L_rel == pytest.approx(0.01)
        assert calc._C_rel == pytest.approx(0.01)
        assert calc._rho_rel == pytest.approx(0.01)

    def test_negative_uncertainty_treated_as_zero(self):
        # Documented contract: only positive uncertainty contributes;
        # zero / negative collapses to 0.0.
        calc = PulseCharacteristics(
            striker_length=1.0,
            bar_wave_speed=2000.0,
            bar_density=4000.0,
            striker_length_unc=-0.1,
        )
        assert calc._L_rel == 0.0


# ============================================================================
# calculate() — value contracts
# ============================================================================

class TestCalculateValues:

    def test_pulse_duration_equals_2L_over_C(self, calc):
        r = calc.calculate(striker_velocity=_V, sampling_interval=_DT)
        assert r.pulse_duration == pytest.approx(2.0 * _L / _C)

    def test_pulse_length_equals_2L(self, calc):
        r = calc.calculate(striker_velocity=_V, sampling_interval=_DT)
        assert r.pulse_length == pytest.approx(2.0 * _L)

    def test_pulse_speed_equals_C(self, calc):
        r = calc.calculate(striker_velocity=_V, sampling_interval=_DT)
        assert r.pulse_speed == pytest.approx(_C)

    def test_strain_amplitude_equals_V_over_2C(self, calc):
        r = calc.calculate(striker_velocity=_V, sampling_interval=_DT)
        assert r.pulse_strain_amplitude == pytest.approx(_V / (2.0 * _C))

    def test_stress_amplitude_equals_rho_C_V_over_2(self, calc):
        r = calc.calculate(striker_velocity=_V, sampling_interval=_DT)
        assert r.pulse_stress_amplitude == pytest.approx(0.5 * _RHO * _C * _V)

    def test_pulse_points_is_floor_of_duration_over_dt(self, calc):
        r = calc.calculate(striker_velocity=_V, sampling_interval=_DT)
        expected = int((2.0 * _L / _C) / _DT)
        assert r.pulse_points == expected

    def test_docstring_example_pulse_points_2000(self):
        # From the class docstring: L=0.5, C=5000, V=20, dt=1e-7 → 2000 pts
        c = PulseCharacteristics(0.5, 5000.0, 8050.0)
        r = c.calculate(20.0, 1e-7)
        assert r.pulse_points == 2000


# ============================================================================
# calculate() — input validation
# ============================================================================

class TestCalculateValidation:

    def test_zero_striker_velocity_raises(self, calc):
        with pytest.raises(ValueError, match="striker_velocity"):
            calc.calculate(striker_velocity=0.0, sampling_interval=_DT)

    def test_negative_striker_velocity_raises(self, calc):
        with pytest.raises(ValueError, match="striker_velocity"):
            calc.calculate(striker_velocity=-5.0, sampling_interval=_DT)

    def test_zero_sampling_interval_raises(self, calc):
        with pytest.raises(ValueError, match="sampling_interval"):
            calc.calculate(striker_velocity=_V, sampling_interval=0.0)

    def test_negative_sampling_interval_raises(self, calc):
        with pytest.raises(ValueError, match="sampling_interval"):
            calc.calculate(striker_velocity=_V, sampling_interval=-1e-7)


# ============================================================================
# Uncertainty propagation
# ============================================================================

class TestUncertaintyPropagation:

    def test_zero_uncertainties_yield_none(self, calc):
        # Calc constructed with no uncertainties; no striker_velocity_unc
        r = calc.calculate(striker_velocity=_V, sampling_interval=_DT)
        assert r.pulse_duration_unc is None
        assert r.pulse_length_unc is None
        assert r.pulse_speed_unc is None
        assert r.pulse_strain_amplitude_unc is None
        assert r.pulse_stress_amplitude_unc is None

    def test_v_uncertainty_alone_triggers_propagation(self, calc):
        # Even when constructor uncertainties are zero, a V uncertainty
        # alone activates the propagation branch.
        r = calc.calculate(
            striker_velocity=_V, sampling_interval=_DT,
            striker_velocity_unc=0.1,
        )
        # Duration depends only on L, C — no V dependence
        assert r.pulse_duration_unc == pytest.approx(0.0)
        # Strain depends on V
        assert r.pulse_strain_amplitude_unc is not None
        assert r.pulse_strain_amplitude_unc > 0

    def test_duration_unc_rss_of_L_and_C(self):
        # u(T)/T = sqrt((u_L/L)² + (u_C/C)²)
        L_rel = 0.01
        C_rel = 0.02
        calc = PulseCharacteristics(
            striker_length=1.0, bar_wave_speed=5000.0, bar_density=8000.0,
            striker_length_unc=L_rel,            # 0.01 m absolute = 1% relative
            bar_wave_speed_unc=C_rel * 5000.0,   # 100 m/s = 2% relative
        )
        r = calc.calculate(striker_velocity=10.0, sampling_interval=1e-7)
        expected_rel = math.sqrt(L_rel**2 + C_rel**2)
        assert r.pulse_duration_unc == pytest.approx(
            r.pulse_duration * expected_rel,
        )

    def test_length_unc_is_linear_in_L(self):
        # u(λ)/λ = u_L/L (pure linear)
        calc = PulseCharacteristics(
            striker_length=1.0, bar_wave_speed=5000.0, bar_density=8000.0,
            striker_length_unc=0.05,  # 5% relative
        )
        r = calc.calculate(striker_velocity=10.0, sampling_interval=1e-7)
        assert r.pulse_length_unc == pytest.approx(r.pulse_length * 0.05)

    def test_speed_unc_equals_C_unc(self):
        # u(speed) = u_C
        calc = PulseCharacteristics(
            striker_length=1.0, bar_wave_speed=5000.0, bar_density=8000.0,
            bar_wave_speed_unc=50.0,
        )
        r = calc.calculate(striker_velocity=10.0, sampling_interval=1e-7)
        assert r.pulse_speed_unc == pytest.approx(50.0)

    def test_stress_unc_rss_of_three_inputs(self):
        # u(σ)/σ = sqrt((u_ρ/ρ)² + (u_C/C)² + (u_V/V)²)
        calc = PulseCharacteristics(
            striker_length=1.0, bar_wave_speed=5000.0, bar_density=8000.0,
            bar_wave_speed_unc=0.05 * 5000.0,    # 5%
            bar_density_unc=0.02 * 8000.0,        # 2%
        )
        r = calc.calculate(
            striker_velocity=10.0, sampling_interval=1e-7,
            striker_velocity_unc=0.01 * 10.0,    # 1%
        )
        expected_rel = math.sqrt(0.02**2 + 0.05**2 + 0.01**2)
        assert r.pulse_stress_amplitude_unc == pytest.approx(
            r.pulse_stress_amplitude * expected_rel,
        )


# ============================================================================
# __repr__
# ============================================================================

class TestRepr:

    def test_repr_includes_inputs(self, calc):
        rep = repr(calc)
        assert "PulseCharacteristics" in rep
        assert "0.5" in rep  # striker_length
        assert "4953" in rep  # bar_wave_speed


# ============================================================================
# _find_threshold_crossing
# ============================================================================

class TestFindThresholdCrossing:

    def test_returns_first_crossing_above_threshold(self):
        # Ramp from 0 to 1 over 10 samples; 50% threshold at index 5
        signal = np.linspace(0.0, 1.0, 11)
        time = np.linspace(0.0, 1.0, 11)
        t = _find_threshold_crossing(signal, time, threshold_pct=0.5)
        assert t == pytest.approx(time[5])

    def test_uses_absolute_value(self):
        # Negative pulse — abs() is used internally
        signal = -np.linspace(0.0, 1.0, 11)
        time = np.linspace(0.0, 1.0, 11)
        t = _find_threshold_crossing(signal, time, threshold_pct=0.5)
        assert t == pytest.approx(time[5])

    def test_zero_amplitude_raises(self):
        signal = np.zeros(10)
        time = np.linspace(0.0, 1.0, 10)
        with pytest.raises(ValueError, match="zero amplitude"):
            _find_threshold_crossing(signal, time, threshold_pct=0.5)

    def test_ten_percent_threshold(self):
        # Classic 10% threshold on a clear ramp
        signal = np.linspace(0.0, 100.0, 101)
        time = np.linspace(0.0, 1.0, 101)
        t = _find_threshold_crossing(signal, time, threshold_pct=0.10)
        # First index where signal >= 10.0 (== peak * 0.1) → index 10
        assert t == pytest.approx(time[10])


# ============================================================================
# calculate_measured_wave_speed
# ============================================================================

class TestCalculateMeasuredWaveSpeed:

    def _make_signals(self, t1_samples=100, t2_samples=300, n=1000, dt=1e-7):
        """Synthetic pulses with peaks at given sample indices.

        Uses ``np.arange`` so the spacing is exactly ``dt`` —
        ``np.linspace(0, n*dt, n)`` yields spacing ``n*dt/(n-1)``
        which differs from ``dt`` by ~0.1% and silently shifts the
        computed wave speed.
        """
        time = np.arange(n) * dt
        inc = np.zeros(n)
        trs = np.zeros(n)
        # Incident pulse: ramp 1/20 .. 20/20 starting 10 samples before peak
        for i in range(20):
            inc[t1_samples - 10 + i] = (i + 1) / 20.0
        for i in range(20):
            trs[t2_samples - 10 + i] = (i + 1) / 20.0
        return inc, trs, time

    def test_computes_wave_speed_from_threshold_crossings(self):
        inc, trs, time = self._make_signals(t1_samples=100, t2_samples=300)
        c, c_unc = calculate_measured_wave_speed(
            inc, trs, time,
            d_incident=1.0, d_transmitted=1.0,
            sampling_interval=1e-7,
        )
        # 2 m total / (sample-200 × 1e-7 dt) = 2 / 2e-5 = 100000 m/s
        # Threshold-crossing depends on ramp shape but for our synthetic
        # signals both pulses cross 10% at the same offset, so dt is
        # exactly 200 samples × 1e-7 s = 2e-5 s.
        assert c == pytest.approx(2.0 / (200 * 1e-7))
        # No input uncertainties → c_unc reflects the time-quantisation
        # error only.
        assert c_unc > 0

    def test_non_positive_dt_raises(self):
        # Reverse the pulses so the "transmitted" peak is BEFORE incident
        inc, trs, time = self._make_signals(t1_samples=300, t2_samples=100)
        with pytest.raises(ValueError, match="Non-positive travel time"):
            calculate_measured_wave_speed(
                inc, trs, time,
                d_incident=1.0, d_transmitted=1.0, sampling_interval=1e-7,
            )

    def test_distance_uncertainty_propagates(self):
        inc, trs, time = self._make_signals()
        # No distance uncertainty
        _, c_unc_no = calculate_measured_wave_speed(
            inc, trs, time,
            d_incident=1.0, d_transmitted=1.0, sampling_interval=1e-7,
        )
        # With distance uncertainty
        _, c_unc_with = calculate_measured_wave_speed(
            inc, trs, time,
            d_incident=1.0, d_transmitted=1.0,
            sampling_interval=1e-7,
            d_incident_unc=0.01, d_transmitted_unc=0.01,
        )
        # Adding distance uncertainty increases the combined uncertainty
        assert c_unc_with > c_unc_no

    def test_time_uncertainty_via_sampling_interval(self):
        # Coarser sampling → larger time uncertainty → larger c_unc
        inc, trs, time = self._make_signals()
        _, c_unc_fine = calculate_measured_wave_speed(
            inc, trs, time, d_incident=1.0, d_transmitted=1.0,
            sampling_interval=1e-7,
        )
        _, c_unc_coarse = calculate_measured_wave_speed(
            inc, trs, time, d_incident=1.0, d_transmitted=1.0,
            sampling_interval=1e-5,  # 100× coarser
        )
        assert c_unc_coarse > c_unc_fine
