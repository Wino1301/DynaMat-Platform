"""Unit tests for dynamat.gui.dependencies.calculation_engine.

CalculationEngine is a registry of pure-math functions (area + SHPB
pulse characteristics) plus their uncertainty-propagation companions.
Tests are pure-Python — no Qt, no ontology — and pin both correctness
and the kwarg-shape contract (URI local names + snake_case both work).

Validates that:
- ``calculate`` dispatches to the right function by name, returns None
  for unknown names + on exception (logged not raised).
- Each area calculation produces the textbook result with both
  URI-style and snake_case kwarg keys.
- Each pulse calculation produces the documented SI formula.
- ``calculate_with_uncertainty`` propagates absolute uncertainty per
  the registered formula and returns ``(result, None)`` for
  un-registered functions.
- The area propagators (circular_area, rectangular_area, square_area)
  implement standard error propagation correctly.
- All five pulse formulas propagate every input that carries an
  uncertainty (striker length, bar wave speed and density, striker
  velocity) through ``PulseCharacteristics``, and give None when no
  input the formula uses carries one.
- Uncertainty propagation returns None when no propagator is registered
  for the function (the k-file mesh-count estimates).
- ``get_available_calculations`` returns the registered function names.
"""

import math

import pytest

from dynamat.gui.dependencies.calculation_engine import CalculationEngine


@pytest.fixture
def engine() -> CalculationEngine:
    return CalculationEngine()


# ============================================================================
# Registry contract
# ============================================================================

class TestRegistry:

    def test_get_available_calculations_includes_all(self, engine):
        names = set(engine.get_available_calculations())
        assert names == {
            "circular_area_from_diameter",
            "rectangular_area",
            "square_area",
            "pulse_duration",
            "pulse_length",
            "pulse_speed",
            "pulse_strain_amplitude",
            "pulse_stress_amplitude",
            "estimate_kfile_element_count",
            "estimate_kfile_node_count",
        }


# ============================================================================
# Dispatch — calculate()
# ============================================================================

class TestCalculateDispatch:

    def test_unknown_function_returns_none(self, engine):
        assert engine.calculate("nonexistent_calc") is None

    def test_calculation_with_bad_inputs_returns_none(self, engine):
        """Negative diameter raises inside the calc; caught + logged →
        None."""
        result = engine.calculate("circular_area_from_diameter", hasDiameter=-5.0)
        assert result is None

    def test_calculation_with_missing_inputs_returns_none(self, engine):
        """Missing required input raises inside the calc; caught + None."""
        assert engine.calculate("circular_area_from_diameter") is None


# ============================================================================
# Area calculations
# ============================================================================

class TestCircularAreaFromDiameter:

    def test_basic_with_uri_kwarg(self, engine):
        # A = π·(d/2)² with d=10 → 25π
        result = engine.calculate("circular_area_from_diameter",
                                  hasOriginalDiameter=10.0)
        assert result == pytest.approx(math.pi * 25.0)

    def test_basic_with_snake_case_kwarg(self, engine):
        result = engine.calculate("circular_area_from_diameter",
                                  bar_diameter=10.0)
        assert result == pytest.approx(math.pi * 25.0)

    def test_zero_diameter_raises_returns_none(self, engine):
        """d=0 fails the `<= 0` guard."""
        assert engine.calculate("circular_area_from_diameter",
                                hasDiameter=0.0) is None


class TestRectangularArea:

    def test_basic(self, engine):
        result = engine.calculate("rectangular_area",
                                  hasWidth=4.0, hasThickness=3.0)
        assert result == pytest.approx(12.0)

    def test_length_fallback_for_thickness(self, engine):
        """When `hasThickness` is missing, `hasLength` is the fallback."""
        result = engine.calculate("rectangular_area",
                                  hasWidth=4.0, hasLength=3.0)
        assert result == pytest.approx(12.0)

    def test_missing_width_returns_none(self, engine):
        assert engine.calculate("rectangular_area", hasThickness=3.0) is None


class TestSquareArea:

    def test_basic(self, engine):
        result = engine.calculate("square_area", hasLength=5.0)
        assert result == pytest.approx(25.0)


# ============================================================================
# Pulse calculations
# ============================================================================

class TestPulseDuration:

    def test_basic_formula(self, engine):
        """T = 2L/C; L=0.5 m, C=4953 m/s → ≈ 2.019e-4 s"""
        result = engine.calculate("pulse_duration",
                                  hasStrikerLength=0.5, hasWaveSpeed=4953.0)
        expected = 2.0 * 0.5 / 4953.0
        assert result == pytest.approx(expected)


class TestPulseLength:

    def test_basic_formula(self, engine):
        """Pulse spatial length = 2L; L=0.5 m → 1.0 m"""
        result = engine.calculate("pulse_length", hasStrikerLength=0.5)
        assert result == pytest.approx(1.0)


class TestPulseSpeed:

    def test_equals_bar_wave_speed(self, engine):
        result = engine.calculate("pulse_speed", hasWaveSpeed=4953.0)
        assert result == pytest.approx(4953.0)


class TestPulseStrainAmplitude:

    def test_basic_formula(self, engine):
        """V/(2C); V=15 m/s, C=4953 m/s → ≈ 0.001514"""
        result = engine.calculate("pulse_strain_amplitude",
                                  hasWaveSpeed=4953.0,
                                  hasStrikerVelocity=15.0)
        expected = 15.0 / (2.0 * 4953.0)
        assert result == pytest.approx(expected)

    def test_velocity_kwarg_alias(self, engine):
        """`Velocity` is the documented alias for `StrikerVelocity`."""
        result = engine.calculate("pulse_strain_amplitude",
                                  hasWaveSpeed=4953.0,
                                  velocity=15.0)
        expected = 15.0 / (2.0 * 4953.0)
        assert result == pytest.approx(expected)


class TestPulseStressAmplitude:

    def test_basic_formula(self, engine):
        """ρCV/2; ρ=8080 kg/m³, C=4953 m/s, V=15 m/s → 8080·4953·15/2 Pa"""
        result = engine.calculate("pulse_stress_amplitude",
                                  hasWaveSpeed=4953.0,
                                  hasDensity=8080.0,
                                  hasStrikerVelocity=15.0)
        expected = 8080.0 * 4953.0 * 15.0 / 2.0
        assert result == pytest.approx(expected)


# ============================================================================
# Uncertainty propagation
# ============================================================================

class TestCalculateWithUncertainty:

    def test_circular_area_propagation(self, engine):
        """δA = |A| · 2 · δd/|d|."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "circular_area_from_diameter",
            {"hasDiameter": 10.0},
            {"hasDiameter": 0.01},
        )
        expected_area = math.pi * 25.0
        expected_unc = expected_area * 2.0 * (0.01 / 10.0)
        assert result == pytest.approx(expected_area)
        assert abs_unc == pytest.approx(expected_unc)

    def test_rectangular_area_propagation(self, engine):
        """δA/A = sqrt((δw/w)² + (δt/t)²)."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "rectangular_area",
            {"hasWidth": 4.0, "hasThickness": 3.0},
            {"hasWidth": 0.01, "hasThickness": 0.02},
        )
        rel = math.sqrt((0.01 / 4.0) ** 2 + (0.02 / 3.0) ** 2)
        expected_unc = 12.0 * rel
        assert result == pytest.approx(12.0)
        assert abs_unc == pytest.approx(expected_unc)

    def test_square_area_propagation(self, engine):
        """δA = |A| · 2 · δs/|s|."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "square_area",
            {"hasLength": 5.0},
            {"hasLength": 0.01},
        )
        assert result == pytest.approx(25.0)
        assert abs_unc == pytest.approx(25.0 * 2.0 * (0.01 / 5.0))

    def test_pulse_strain_amplitude_propagation(self, engine):
        """δR/R = δV/V when only V carries an uncertainty (the live form's case)."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "pulse_strain_amplitude",
            {"hasWaveSpeed": 4953.0, "hasStrikerVelocity": 15.0},
            {"hasStrikerVelocity": 0.5},
        )
        expected_result = 15.0 / (2.0 * 4953.0)
        expected_unc = expected_result * (0.5 / 15.0)
        assert result == pytest.approx(expected_result)
        assert abs_unc == pytest.approx(expected_unc)

    def test_pulse_stress_amplitude_propagation(self, engine):
        result, abs_unc = engine.calculate_with_uncertainty(
            "pulse_stress_amplitude",
            {"hasWaveSpeed": 4953.0, "hasDensity": 8080.0,
             "hasStrikerVelocity": 15.0},
            {"hasStrikerVelocity": 0.5},
        )
        expected_result = 8080.0 * 4953.0 * 15.0 / 2.0
        expected_unc = expected_result * (0.5 / 15.0)
        assert result == pytest.approx(expected_result)
        assert abs_unc == pytest.approx(expected_unc)

    def test_no_propagator_returns_result_and_none_unc(self, engine):
        """The k-file element-count estimate is an exact count with no
        registered propagator — returns the value and None for uncertainty.

        (Until 2026-10-09 this case used ``pulse_duration``; every pulse
        formula now has a propagator, see :class:`TestPulseUncertainty`.)"""
        result, abs_unc = engine.calculate_with_uncertainty(
            "estimate_kfile_element_count",
            {"hasModelSizeX": 0.01, "hasModelSizeY": 0.01, "hasModelSizeZ": 0.01,
             "hasVoxelSize": 0.001},
            {"hasModelSizeX": 0.0001},
        )
        assert result == 1000.0
        assert abs_unc is None

    def test_empty_uncertainties_returns_value_and_none(self, engine):
        """No input uncertainties → no propagation."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "circular_area_from_diameter",
            {"hasDiameter": 10.0},
            {},
        )
        assert result == pytest.approx(math.pi * 25.0)
        assert abs_unc is None

    def test_zero_uncertainty_returns_none_unc(self, engine):
        """Zero uncertainty → propagator returns None (no contribution)."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "circular_area_from_diameter",
            {"hasDiameter": 10.0},
            {"hasDiameter": 0.0},
        )
        assert result == pytest.approx(math.pi * 25.0)
        assert abs_unc is None

    def test_failed_calculation_returns_double_none(self, engine):
        """Calc failure short-circuits uncertainty too."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "circular_area_from_diameter",
            {"hasDiameter": -1.0},  # invalid
            {"hasDiameter": 0.01},
        )
        assert result is None
        assert abs_unc is None


class TestPulseUncertainty:
    """Every pulse formula propagates every input's uncertainty.

    The five pulse propagators delegate to ``PulseCharacteristics`` with
    the striker length, bar wave speed and density uncertainties a rule's
    nested inputs carry (``RuleEvaluator`` forwards them) as well as the
    striker velocity's.  These are the values the SHPB equipment page
    stores, so the save gate's rule check accepts its records.  Inputs
    use the param names the rules declare (``striker_length``,
    ``bar_wave_speed``, ``bar_density``) and the flat
    ``hasStrikerVelocity``.
    """

    _VALUES = {"striker_length": 0.4572, "bar_wave_speed": 4953.321,
               "bar_density": 8100.0, "hasStrikerVelocity": 25.22}
    _UNC = {"striker_length": 0.0005, "bar_wave_speed": 49.53321,
            "bar_density": 81.0, "hasStrikerVelocity": 0.01}

    def _rel(self, *keys):
        return math.sqrt(sum((self._UNC[k] / self._VALUES[k]) ** 2 for k in keys))

    def test_duration_combines_length_and_wave_speed(self, engine):
        result, abs_unc = engine.calculate_with_uncertainty(
            "pulse_duration", self._VALUES, self._UNC,
        )
        assert result == pytest.approx(2 * 0.4572 / 4953.321)
        assert abs_unc == pytest.approx(
            result * self._rel("striker_length", "bar_wave_speed"))

    def test_length_takes_striker_length_only(self, engine):
        result, abs_unc = engine.calculate_with_uncertainty(
            "pulse_length", self._VALUES, self._UNC,
        )
        assert result == pytest.approx(0.9144)
        assert abs_unc == pytest.approx(0.001)

    def test_speed_is_the_wave_speed_uncertainty(self, engine):
        _, abs_unc = engine.calculate_with_uncertainty(
            "pulse_speed", self._VALUES, self._UNC,
        )
        assert abs_unc == pytest.approx(49.53321)

    def test_strain_amplitude_adds_wave_speed(self, engine):
        result, abs_unc = engine.calculate_with_uncertainty(
            "pulse_strain_amplitude", self._VALUES, self._UNC,
        )
        assert abs_unc == pytest.approx(
            result * self._rel("hasStrikerVelocity", "bar_wave_speed"))

    def test_stress_amplitude_adds_wave_speed_and_density(self, engine):
        result, abs_unc = engine.calculate_with_uncertainty(
            "pulse_stress_amplitude", self._VALUES, self._UNC,
        )
        assert abs_unc == pytest.approx(
            result * self._rel("hasStrikerVelocity", "bar_wave_speed", "bar_density"))

    def test_unused_input_uncertainty_gives_none(self, engine):
        """Only V carries one, and pulse_duration does not use V."""
        result, abs_unc = engine.calculate_with_uncertainty(
            "pulse_duration", self._VALUES, {"hasStrikerVelocity": 0.01},
        )
        assert result is not None
        assert abs_unc is None


# ============================================================================
# K-file mesh-size estimates (bbox upper bounds)
# ============================================================================


class TestEstimateKFileMesh:
    """Bbox upper bound on element + node count for the k-file output.

    Inputs are SI lengths in metres (the dependency-manager pre-resolves
    QV widget values into SI before dispatch).  Outputs are
    dimensionless integer counts wrapped in floats (the calc-engine
    contract).
    """

    def _kwargs(self, size_mm: float, voxel_mm: float) -> dict[str, float]:
        m_per_mm = 1e-3
        return {
            "hasModelSizeX": size_mm * m_per_mm,
            "hasModelSizeY": size_mm * m_per_mm,
            "hasModelSizeZ": size_mm * m_per_mm,
            "hasVoxelSize": voxel_mm * m_per_mm,
        }

    def test_element_count_5mm_at_0p05_pitch(self, engine):
        """5³ mm cube at 0.05 mm pitch → 100³ = 1,000,000 elements."""
        result = engine.calculate(
            "estimate_kfile_element_count", **self._kwargs(5.0, 0.05),
        )
        assert result == 100 * 100 * 100

    def test_node_count_5mm_at_0p05_pitch(self, engine):
        """5³ mm cube at 0.05 mm pitch → 101³ = 1,030,301 nodes."""
        result = engine.calculate(
            "estimate_kfile_node_count", **self._kwargs(5.0, 0.05),
        )
        assert result == 101 * 101 * 101

    def test_rounds_up_on_non_integer_division(self, engine):
        """6.34 mm at 0.05 mm pitch → 127 voxels (ceil(126.8)), per axis."""
        result = engine.calculate(
            "estimate_kfile_element_count", **self._kwargs(6.34, 0.05),
        )
        assert result == 127 * 127 * 127

    def test_returns_none_on_missing_input(self, engine):
        """Missing voxel size → calc returns None (no partial estimate)."""
        kwargs = self._kwargs(5.0, 0.05)
        del kwargs["hasVoxelSize"]
        result = engine.calculate("estimate_kfile_element_count", **kwargs)
        assert result is None

    def test_returns_none_on_zero_voxel(self, engine):
        """Zero / negative voxel size → calc returns None."""
        kwargs = self._kwargs(5.0, 0.0)
        result = engine.calculate("estimate_kfile_element_count", **kwargs)
        assert result is None

    def test_estimate_is_upper_bound_on_realised_count(self, engine):
        """For a 5³ mm cube at 0.05 mm pitch, the realised k-file
        count on a gyroid (~50% relative density) is ~500k elements;
        the bbox estimate is 1,000,000 — must always be >=.
        """
        est = engine.calculate(
            "estimate_kfile_element_count", **self._kwargs(5.0, 0.05),
        )
        realised_typical = 500_000  # gyroid ~50% density
        assert est >= realised_typical
