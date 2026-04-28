"""
DynaMat Platform - Calculation Engine

Performs mathematical calculations for form dependencies. Provides a centralized
registry of calculation functions for area, volume, density, stress calculations,
and unit conversions.

Calculations accept property URIs as kwargs keys, extracting values by matching
known patterns (e.g., 'Diameter', 'Width', 'Length').

Example:
    >>> from dynamat.gui.dependencies import CalculationEngine
    >>> engine = CalculationEngine()
    >>> area = engine.calculate("circular_area_from_diameter",
    ...                         **{"dyn:hasOriginalDiameter": 10.0})
"""

import logging
import math
from typing import Dict, Any, Optional, List, Tuple
from enum import Enum

from dynamat.mechanical.shpb.core.pulse_characteristics import PulseCharacteristics

logger = logging.getLogger(__name__)

# Placeholder fed to PulseCharacteristics fields a given calculation does
# not exercise (each pulse formula reads only its required subset).
_PULSE_DUMMY = 1.0


def _extract_kwarg(
    kwargs: Dict[str, Any], *patterns: str, default: Any = None
) -> Any:
    """Return the first kwarg value whose key contains any of *patterns* (case-insensitive).

    Calculations and uncertainty propagators accept property-URI local names
    as kwarg keys (e.g., ``hasOriginalDiameter``) and identify the relevant
    field by a semantic pattern (e.g., ``"Diameter"``).  This helper
    centralises the lookup and replaces the per-method ``for key, value in
    kwargs.items(): if 'X' in key or 'x' in key`` boilerplate.

    Parameters
    ----------
    kwargs : dict
        Mapping of kwarg key (URI local name) to value.
    *patterns : str
        Substrings to match against keys; comparison is case-insensitive.
    default : Any
        Value returned when no key matches.

    Returns
    -------
    Any
        First matching value, or *default* if none found.
    """
    for key, value in kwargs.items():
        key_lower = key.lower()
        if any(p.lower() in key_lower for p in patterns):
            return value
    return default


class CalculationType(Enum):
    """
    Categories of calculations supported by the engine.

    Used for categorizing and filtering available calculation functions.

    Attributes:
        AREA: Area calculations (circular, rectangular, square)
        VOLUME: Volume calculations (cylinder, cube, rectangular, sphere)
        DENSITY: Density from mass and volume
        MASS: Mass from density and volume
        STRAIN_RATE: Strain rate from velocity and length
        STRESS: Stress from force and area
        CUSTOM: User-defined calculations
    """
    AREA = "area"
    VOLUME = "volume"
    DENSITY = "density"
    MASS = "mass"
    STRAIN_RATE = "strain_rate"
    STRESS = "stress"
    CUSTOM = "custom"


class CalculationEngine:
    """
    Handles mathematical calculations for form dependencies.
    
    Provides a centralized location for all calculation logic,
    making it easier to maintain and test.
    """
    
    def __init__(self):
        """
        Initialize the calculation engine with built-in functions.

        Registers all standard calculation functions and unit conversion factors.
        Custom functions can be added by extending the calculation_functions dict.
        """
        self.logger = logging.getLogger(__name__)
        
        # Registry of calculation functions
        self.calculation_functions = {
            # Area calculations
            'circular_area_from_diameter': self._calc_circular_area_from_diameter,
            'circular_area_from_radius': self._calc_circular_area_from_radius,
            'rectangular_area': self._calc_rectangular_area,
            'square_area': self._calc_square_area,
            
            # Volume calculations
            'volume_cube': self._calc_volume_cube,
            'volume_cylinder': self._calc_volume_cylinder,
            'volume_rectangular': self._calc_volume_rectangular,
            'volume_sphere': self._calc_volume_sphere,
            
            # Density and mass calculations
            'density_from_mass_volume': self._calc_density_from_mass_volume,
            'mass_from_density_volume': self._calc_mass_from_density_volume,
            'volume_from_mass_density': self._calc_volume_from_mass_density,
            
            # Engineering calculations
            'strain_rate_from_velocity_length': self._calc_strain_rate_from_velocity_length,
            'stress_from_force_area': self._calc_stress_from_force_area,
            'force_from_stress_area': self._calc_force_from_stress_area,
            
            # Pulse characteristics (SI inputs → SI outputs)
            'pulse_duration': self._calc_pulse_duration,
            'pulse_length': self._calc_pulse_length,
            'pulse_speed': self._calc_pulse_speed,
            'pulse_strain_amplitude': self._calc_pulse_strain_amplitude,
            'pulse_stress_amplitude': self._calc_pulse_stress_amplitude,
        }
        
        # Uncertainty propagation rules (function_name -> propagation method)
        self._uncertainty_propagation = {
            'circular_area_from_diameter': self._unc_circular_area,
            'rectangular_area': self._unc_rectangular_area,
            'square_area': self._unc_square_area,
            'pulse_strain_amplitude': self._unc_pulse_from_velocity,
            'pulse_stress_amplitude': self._unc_pulse_from_velocity,
        }

    def calculate(self, function_name: str, **kwargs) -> Optional[float]:
        """
        Perform a calculation.
        
        Args:
            function_name: Name of the calculation function
            **kwargs: Arguments for the calculation
            
        Returns:
            Calculation result or None if failed
        """
        try:
            if function_name not in self.calculation_functions:
                self.logger.error(f"Unknown calculation function: {function_name}")
                return None
            
            calc_func = self.calculation_functions[function_name]
            result = calc_func(**kwargs)
            
            self.logger.debug(f"Calculation {function_name} with {kwargs} = {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Calculation failed for {function_name}: {e}")
            return None
    
    def get_available_calculations(self) -> List[str]:
        """Get list of available calculation functions."""
        return list(self.calculation_functions.keys())

    def calculate_with_uncertainty(
        self, function_name: str,
        input_values: Dict[str, float],
        input_uncertainties: Dict[str, float]
    ) -> Tuple[Optional[float], Optional[float]]:
        """Calculate a value and propagate absolute uncertainty.

        Uses the same calculation function as ``calculate()`` for the value,
        then delegates to a registered propagation function to compute the
        absolute uncertainty of the result via standard error propagation.

        Args:
            function_name: Registered calculation function name.
            input_values: Dict mapping param names to float values
                          (same kwargs used by ``calculate``).
            input_uncertainties: Dict mapping param names to absolute
                                 uncertainties (same keys as *input_values*).

        Returns:
            ``(result, absolute_uncertainty)`` or ``(result, None)`` when
            no uncertainty can be propagated.
        """
        result = self.calculate(function_name, **input_values)
        if result is None:
            return None, None

        if not input_uncertainties:
            return result, None

        prop_fn = self._uncertainty_propagation.get(function_name)
        if prop_fn is None:
            return result, None

        try:
            abs_unc = prop_fn(result, input_values, input_uncertainties)
            return result, abs_unc
        except Exception as e:
            self.logger.warning(f"Uncertainty propagation failed for {function_name}: {e}")
            return result, None

    # -- Uncertainty propagation helpers (return absolute uncertainty) ---------

    def _unc_circular_area(self, result: float, values: Dict[str, float],
                           uncertainties: Dict[str, float]) -> Optional[float]:
        """A = pi*(d/2)^2 => delta_A = |A| * 2 * (delta_d / |d|)"""
        d = _extract_kwarg(values, 'Diameter')
        d_unc = _extract_kwarg(uncertainties, 'Diameter')
        if d and d_unc and d_unc > 0 and d != 0:
            return abs(result) * 2.0 * (d_unc / abs(d))
        return None

    def _unc_rectangular_area(self, result: float, values: Dict[str, float],
                              uncertainties: Dict[str, float]) -> Optional[float]:
        """A = w*t => delta_A = |A| * sqrt((delta_w/w)^2 + (delta_t/t)^2)"""
        w = _extract_kwarg(values, 'Width')
        w_unc = _extract_kwarg(uncertainties, 'Width')
        t = _extract_kwarg(values, 'Thickness')
        t_unc = _extract_kwarg(uncertainties, 'Thickness')

        rel_sq = 0.0
        if w and w_unc and w_unc > 0 and w != 0:
            rel_sq += (w_unc / abs(w)) ** 2
        if t and t_unc and t_unc > 0 and t != 0:
            rel_sq += (t_unc / abs(t)) ** 2

        if rel_sq == 0:
            return None
        return abs(result) * math.sqrt(rel_sq)

    def _unc_square_area(self, result: float, values: Dict[str, float],
                         uncertainties: Dict[str, float]) -> Optional[float]:
        """A = s^2 => delta_A = |A| * 2 * (delta_s / |s|)"""
        s = _extract_kwarg(values, 'Length')
        s_unc = _extract_kwarg(uncertainties, 'Length')
        if s and s_unc and s_unc > 0 and s != 0:
            return abs(result) * 2.0 * (s_unc / abs(s))
        return None

    def _unc_pulse_from_velocity(self, result: float, values: Dict[str, float],
                                 uncertainties: Dict[str, float]) -> Optional[float]:
        """Pulse strain/stress amplitude: result ~ V => delta_R/R = delta_V/V.

        Both pulse_strain_amplitude (V/2C) and pulse_stress_amplitude (rhoCV/2)
        are linearly proportional to striker velocity V.  The other terms
        (wave speed C, density rho) come from equipment individuals with no
        widget-level uncertainty, so only V contributes.
        """
        v = _extract_kwarg(values, 'Velocity')
        v_unc = _extract_kwarg(uncertainties, 'Velocity')
        if v and v_unc and v_unc > 0 and v != 0:
            return abs(result) * (v_unc / abs(v))
        return None

    # ============================================================================
    # AREA CALCULATION METHODS
    # ============================================================================
    
    def _calc_circular_area_from_diameter(self, **kwargs) -> float:
        """Calculate circular area from diameter: A = π × (d/2)².

        Accepts diameter from any property URI whose local name contains
        ``Diameter`` (case-insensitive).
        """
        diameter = _extract_kwarg(kwargs, 'Diameter')
        if diameter is None:
            raise ValueError("No diameter value provided in inputs")
        if diameter <= 0:
            raise ValueError("Diameter must be positive")
        radius = diameter / 2.0
        return math.pi * radius * radius

    def _calc_circular_area_from_radius(self, radius: float, **kwargs) -> float:
        """Calculate circular area from radius: A = π × r²"""
        if radius <= 0:
            raise ValueError("Radius must be positive")
        return math.pi * radius * radius

    def _calc_rectangular_area(self, **kwargs) -> float:
        """Calculate rectangular area: A = width × thickness (or length × width).

        Accepts dimensions from property URIs whose local names contain
        ``Width`` and ``Thickness`` (case-insensitive).  ``Length`` is
        accepted as a fallback for the second dimension.
        """
        width = _extract_kwarg(kwargs, 'Width')
        thickness = _extract_kwarg(kwargs, 'Thickness')
        if thickness is None:
            thickness = _extract_kwarg(kwargs, 'Length')

        if width is None or thickness is None:
            raise ValueError("Need both width and thickness (or length) values for rectangular area calculation")
        if width <= 0 or thickness <= 0:
            raise ValueError("Width and thickness must be positive")
        return width * thickness

    def _calc_square_area(self, **kwargs) -> float:
        """Calculate square area: A = side².

        Accepts side length from any property URI whose local name contains
        ``Length`` (case-insensitive).
        """
        side = _extract_kwarg(kwargs, 'Length')
        if side is None:
            raise ValueError("No side/length value provided in inputs")
        if side <= 0:
            raise ValueError("Side length must be positive")
        return side * side
    
    # ============================================================================
    # VOLUME CALCULATION METHODS
    # ============================================================================
    
    def _calc_volume_cylinder(self, diameter: float, length: float, **kwargs) -> float:
        """Calculate cylinder volume: V = π × (d/2)² × L"""
        if diameter <= 0 or length <= 0:
            raise ValueError("Diameter and length must be positive")
        radius = diameter / 2.0
        return math.pi * radius * radius * length
    
    def _calc_volume_cube(self, side: float, **kwargs) -> float:
        """Calculate cube volume: V = side³"""
        if side <= 0:
            raise ValueError("Side length must be positive")
        return side * side * side
    
    def _calc_volume_rectangular(self, length: float, width: float, height: float, **kwargs) -> float:
        """Calculate rectangular volume: V = L × W × H"""
        if length <= 0 or width <= 0 or height <= 0:
            raise ValueError("All dimensions must be positive")
        return length * width * height
    
    def _calc_volume_sphere(self, radius: float, **kwargs) -> float:
        """Calculate sphere volume: V = (4/3) × π × r³"""
        if radius <= 0:
            raise ValueError("Radius must be positive")
        return (4.0 / 3.0) * math.pi * radius * radius * radius
    
    # ============================================================================
    # DENSITY AND MASS CALCULATION METHODS
    # ============================================================================
    
    def _calc_density_from_mass_volume(self, mass: float, volume: float, **kwargs) -> float:
        """Calculate density: ρ = m / V"""
        if mass <= 0 or volume <= 0:
            raise ValueError("Mass and volume must be positive")
        return mass / volume
    
    def _calc_mass_from_density_volume(self, density: float, volume: float, **kwargs) -> float:
        """Calculate mass: m = ρ × V"""
        if density <= 0 or volume <= 0:
            raise ValueError("Density and volume must be positive")
        return density * volume
    
    def _calc_volume_from_mass_density(self, mass: float, density: float, **kwargs) -> float:
        """Calculate volume: V = m / ρ"""
        if mass <= 0 or density <= 0:
            raise ValueError("Mass and density must be positive")
        return mass / density
    
    # ============================================================================
    # ENGINEERING CALCULATION METHODS
    # ============================================================================
    
    def _calc_strain_rate_from_velocity_length(self, velocity: float, length: float, **kwargs) -> float:
        """Calculate strain rate: ε̇ = v / L"""
        if length <= 0:
            raise ValueError("Length must be positive")
        return velocity / length
    
    def _calc_stress_from_force_area(self, force: float, area: float, **kwargs) -> float:
        """Calculate stress: σ = F / A"""
        if area <= 0:
            raise ValueError("Area must be positive")
        return force / area
    
    def _calc_force_from_stress_area(self, stress: float, area: float, **kwargs) -> float:
        """Calculate force: F = σ × A"""
        if area <= 0:
            raise ValueError("Area must be positive")
        return stress * area
    
    # ============================================================================
    # PULSE CHARACTERISTICS METHODS (SI in → SI out)
    # ============================================================================
    # These methods delegate to PulseCharacteristics for consistent formulas.

    def _compute_pulse(self, *,
                       striker_length: Optional[float] = None,
                       bar_wave_speed: Optional[float] = None,
                       bar_density: Optional[float] = None,
                       striker_velocity: Optional[float] = None):
        """Build a :class:`PulseCharacteristics` and run ``.calculate()``.

        Each public ``_calc_pulse_*`` method extracts the subset of inputs
        its formula needs and asks for one attribute on the returned result.
        Fields not exercised by a given formula receive ``_PULSE_DUMMY``.
        """
        return PulseCharacteristics(
            striker_length=striker_length if striker_length is not None else _PULSE_DUMMY,
            bar_wave_speed=bar_wave_speed if bar_wave_speed is not None else _PULSE_DUMMY,
            bar_density=bar_density if bar_density is not None else _PULSE_DUMMY,
        ).calculate(
            striker_velocity=striker_velocity if striker_velocity is not None else _PULSE_DUMMY,
            sampling_interval=_PULSE_DUMMY,
        )

    def _calc_pulse_duration(self, **kwargs) -> float:
        """Pulse duration T = 2L / C (SI: metres, m/s → seconds)."""
        striker_length = kwargs.get('striker_length')
        bar_wave_speed = kwargs.get('bar_wave_speed')
        if striker_length is None or bar_wave_speed is None:
            raise ValueError("striker_length and bar_wave_speed required")
        return self._compute_pulse(
            striker_length=striker_length, bar_wave_speed=bar_wave_speed,
        ).pulse_duration

    def _calc_pulse_length(self, **kwargs) -> float:
        """Pulse spatial length = 2L (SI: metres → metres)."""
        striker_length = kwargs.get('striker_length')
        if striker_length is None:
            raise ValueError("striker_length required")
        return self._compute_pulse(striker_length=striker_length).pulse_length

    def _calc_pulse_speed(self, **kwargs) -> float:
        """Pulse speed = bar wave speed C (SI: m/s → m/s)."""
        bar_wave_speed = kwargs.get('bar_wave_speed')
        if bar_wave_speed is None:
            raise ValueError("bar_wave_speed required")
        return self._compute_pulse(bar_wave_speed=bar_wave_speed).pulse_speed

    def _calc_pulse_strain_amplitude(self, **kwargs) -> float:
        """Strain amplitude = V / (2C) (SI: m/s, m/s → unitless)."""
        bar_wave_speed = kwargs.get('bar_wave_speed')
        striker_velocity = kwargs.get('hasStrikerVelocity')
        if bar_wave_speed is None or striker_velocity is None:
            raise ValueError("bar_wave_speed and hasStrikerVelocity required")
        return self._compute_pulse(
            bar_wave_speed=bar_wave_speed, striker_velocity=striker_velocity,
        ).pulse_strain_amplitude

    def _calc_pulse_stress_amplitude(self, **kwargs) -> float:
        """Stress amplitude = ρCV/2 (SI: kg/m³, m/s, m/s → Pa)."""
        bar_wave_speed = kwargs.get('bar_wave_speed')
        bar_density = kwargs.get('bar_density')
        striker_velocity = kwargs.get('hasStrikerVelocity')
        if None in (bar_wave_speed, bar_density, striker_velocity):
            raise ValueError("bar_wave_speed, bar_density, and hasStrikerVelocity required")
        return self._compute_pulse(
            bar_wave_speed=bar_wave_speed,
            bar_density=bar_density,
            striker_velocity=striker_velocity,
        ).pulse_stress_amplitude

