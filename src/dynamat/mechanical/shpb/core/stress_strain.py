"""Stress-strain calculation for SHPB analysis.

This module provides tools for converting aligned SHPB pulses into
engineering stress-strain curves using 1-wave and 3-wave analysis methods.
All results include bar displacement, bar force, engineering quantities,
and true stress-strain calculations.

Classes
-------
StressStrainCalculator : Configurable stress-strain computation engine

References
----------
Gray, G. T. (2000). Classic Split-Hopkinson Pressure Bar Testing.
ASM Handbook, Vol. 8: Mechanical Testing and Evaluation.

Kolsky, H. (1949). An Investigation of the Mechanical Properties of
Materials at very High Rates of Loading. Proceedings of the Physical
Society. Section B, 62(11), 676.

Chen, W. W., & Song, B. (2011). Split Hopkinson (Kolsky) Bar: Design,
Testing and Applications. Springer.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Optional

import numpy as np
from scipy.integrate import cumulative_trapezoid
logger = logging.getLogger(__name__)


class StressStrainCalculator:
    """Calculate stress-strain curves from aligned SHPB pulses.

    Computes engineering stress, strain, and strain rate from incident,
    transmitted, and reflected pulses using standard SHPB equations.
    Calculates two analysis methods (1-wave and 2/3-wave) simultaneously
    along with derived quantities (bar displacement, bar force, true stress,
    true strain, and true strain rate).

    Results include both engineering and true quantities following the
    compressive loading convention.

    Parameters
    ----------
    bar_area : float
        Bar cross-sectional area in SI units (m²).
    bar_wave_speed : float
        Elastic wave speed in bar material in SI units (m/s).
    bar_elastic_modulus : float
        Elastic / Young's modulus of bar material in SI units (Pa).
    specimen_area : float
        Specimen cross-sectional area in SI units (m²).
    specimen_height : float
        Initial specimen height in SI units (m).
    strain_scale_factor : float, default 1e4
        Scale factor to convert input strain signals to dimensionless strain.
        Default 1e4 assumes input strains are in units where 10000 = 1.0 strain
        (common for SHPB gauge data). Set to 1.0 if inputs are already dimensionless.
    use_voltage_input : bool, default False
        If True, input arrays are treated as voltages and converted to strain
        using gauge parameters before analysis.
    incident_reflected_gauge_params : dict, optional
        Gauge parameters for incident/reflected bars. Required if use_voltage_input=True.
        Must contain keys: 'gauge_res', 'gauge_factor', 'cal_voltage', 'cal_resistance'.
    transmitted_gauge_params : dict, optional
        Gauge parameters for transmitted bar. Required if use_voltage_input=True.
        Must contain keys: 'gauge_res', 'gauge_factor', 'cal_voltage', 'cal_resistance'.
    bar_area_uncertainty : float, default 0.0
        Absolute standard uncertainty of bar cross-sectional area (m²).
    bar_elastic_modulus_uncertainty : float, default 0.0
        Absolute standard uncertainty of bar elastic modulus (Pa).
    bar_wave_speed_uncertainty : float, default 0.0
        Absolute standard uncertainty of bar wave speed (m/s).
    specimen_area_uncertainty : float, default 0.0
        Absolute standard uncertainty of specimen cross-sectional area (m²).
    specimen_height_uncertainty : float, default 0.0
        Absolute standard uncertainty of specimen height (m).
    specimen_density : float, optional
        Specimen material density (kg/m³). Required for specific energy absorption
        and adiabatic temperature rise calculations.
    specimen_specific_heat : float, optional
        Specimen specific heat capacity at constant pressure (J/(kg·K)).
        Required for adiabatic temperature rise calculations.
    taylor_quinney_coefficient : float, default 0.9
        Fraction of plastic work converted to heat (dimensionless, 0–1).
        Used for adiabatic temperature rise. Commonly ~0.9 for metals
        (Taylor & Quinney, 1934; Rittel et al., 2017).
    specimen_density_uncertainty : float, default 0.0
        Absolute standard uncertainty of specimen density (kg/m³).
    specimen_specific_heat_uncertainty : float, default 0.0
        Absolute standard uncertainty of specific heat capacity (J/(kg·K)).

    Examples
    --------
    >>> # Example 1: Using strain inputs
    >>> calculator = StressStrainCalculator(
    ...     bar_area=283.53,
    ...     bar_wave_speed=4953.3,
    ...     bar_elastic_modulus=199.99,
    ...     specimen_area=126.68,
    ...     specimen_height=6.5,
    ...     strain_scale_factor=1e4
    ... )
    >>> results = calculator.calculate(inc_aligned, trs_aligned, ref_aligned, time)
    >>> stress_1w = results['stress_1w']
    >>> force_1w = results['bar_force_1w']
    >>> true_strain_3w = results['true_strain_3w']
    >>>
    >>> # Example 2: Using voltage inputs
    >>> calculator = StressStrainCalculator(
    ...     bar_area=283.53,
    ...     bar_wave_speed=4953.3,
    ...     bar_elastic_modulus=199.99,
    ...     specimen_area=126.68,
    ...     specimen_height=6.5,
    ...     use_voltage_input=True,
    ...     incident_reflected_gauge_params={
    ...         'gauge_res': 350, 'gauge_factor': 2.1,
    ...         'cal_voltage': 5.0, 'cal_resistance': 100000
    ...     },
    ...     transmitted_gauge_params={
    ...         'gauge_res': 350, 'gauge_factor': 2.1,
    ...         'cal_voltage': 5.0, 'cal_resistance': 100000
    ...     }
    ... )
    >>> results = calculator.calculate(inc_voltage, trs_voltage, ref_voltage, time)
    >>> stress_3w = results['stress_3w']
    >>> displacement_3w = results['bar_displacement_3w']
    """

    def __init__(
        self,
        bar_area: float,
        bar_wave_speed: float,
        bar_elastic_modulus: float,
        specimen_area: float,
        specimen_height: float,
        strain_scale_factor: float = 1e4,
        use_voltage_input: bool = False,
        incident_reflected_gauge_params: dict = None,
        transmitted_gauge_params: dict = None,
        incident_reflected_gauge_uncertainties: Optional[dict] = None,
        transmitted_gauge_uncertainties: Optional[dict] = None,
        bar_area_uncertainty: float = 0.0,
        bar_elastic_modulus_uncertainty: float = 0.0,
        bar_wave_speed_uncertainty: float = 0.0,
        specimen_area_uncertainty: float = 0.0,
        specimen_height_uncertainty: float = 0.0,
        specimen_density: Optional[float] = None,
        specimen_specific_heat: Optional[float] = None,
        taylor_quinney_coefficient: float = 0.9,
        specimen_density_uncertainty: float = 0.0,
        specimen_specific_heat_uncertainty: float = 0.0,
    ):

        self.bar_wave_speed = bar_wave_speed
        self.bar_elastic_modulus = bar_elastic_modulus
        self.specimen_height = specimen_height
        self.strain_scale_factor = strain_scale_factor
        self.use_voltage_input = use_voltage_input

        # Derived quantities
        self.bar_area = bar_area
        self.specimen_area = specimen_area
        self.area_ratio = self.bar_area / self.specimen_area

        # Convert absolute uncertainties to relative (dimensionless).
        # All uncertainty propagation is done inside this calculator — no
        # caller should perform uncertainty math.
        self._bar_area_rel = bar_area_uncertainty / bar_area if bar_area else 0.0
        self._bar_E_rel = bar_elastic_modulus_uncertainty / bar_elastic_modulus if bar_elastic_modulus else 0.0
        self._bar_c_rel = bar_wave_speed_uncertainty / bar_wave_speed if bar_wave_speed else 0.0
        self._spec_area_rel = specimen_area_uncertainty / specimen_area if specimen_area else 0.0
        self._spec_height_rel = specimen_height_uncertainty / specimen_height if specimen_height else 0.0

        # Material properties for derived quantities (Tier 2)
        self.specimen_density = specimen_density  # kg/m³
        self.specimen_specific_heat = specimen_specific_heat  # J/(kg·K)
        self.taylor_quinney_coefficient = taylor_quinney_coefficient
        self._density_rel = (
            specimen_density_uncertainty / specimen_density
            if specimen_density and specimen_density > 0 else 0.0
        )
        self._cp_rel = (
            specimen_specific_heat_uncertainty / specimen_specific_heat
            if specimen_specific_heat and specimen_specific_heat > 0 else 0.0
        )

        # Voltage-to-strain conversion parameters
        self.incident_reflected_gauge_params = incident_reflected_gauge_params
        self.transmitted_gauge_params = transmitted_gauge_params

        # Gauge conversion uncertainty (relative, dimensionless)
        self._inc_gauge_rel_unc = self._compute_gauge_conversion_rel_uncertainty(
            incident_reflected_gauge_params, incident_reflected_gauge_uncertainties
        )
        self._trs_gauge_rel_unc = self._compute_gauge_conversion_rel_uncertainty(
            transmitted_gauge_params, transmitted_gauge_uncertainties
        )

        # Validate gauge parameters if voltage input is enabled
        if use_voltage_input:
            required_keys = ['gauge_res', 'gauge_factor', 'cal_voltage', 'cal_resistance']

            if incident_reflected_gauge_params is None:
                msg = "incident_reflected_gauge_params must be provided when use_voltage_input=True"
                logger.error(msg)
                raise ValueError(msg)
            if transmitted_gauge_params is None:
                msg = "transmitted_gauge_params must be provided when use_voltage_input=True"
                logger.error(msg)
                raise ValueError(msg)

            # Check incident/reflected parameters
            missing_ir = [k for k in required_keys if k not in incident_reflected_gauge_params]
            if missing_ir:
                msg = f"incident_reflected_gauge_params missing required keys: {missing_ir}"
                logger.error(msg)
                raise ValueError(msg)

            # Check transmitted parameters
            missing_t = [k for k in required_keys if k not in transmitted_gauge_params]
            if missing_t:
                msg = f"transmitted_gauge_params missing required keys: {missing_t}"
                logger.error(msg)
                raise ValueError(msg)

    @staticmethod
    def _compute_gauge_conversion_rel_uncertainty(
        params: Optional[dict],
        uncertainties: Optional[dict],
    ) -> float:
        """Compute relative uncertainty of the voltage-to-strain conversion factor.

        The conversion factor is::

            C = Rg / (Vcal * GF * (Rg + Rcal))

        By logarithmic differentiation (RSS of independent terms)::

            (dC/C)^2 = (dGF/GF)^2 + (dVcal/Vcal)^2
                      + [Rcal/(Rg+Rcal)]^2 * (dRg/Rg)^2
                      + [Rg/(Rg+Rcal)]^2 * (dRcal/Rcal)^2

        Parameters
        ----------
        params : dict or None
            Gauge parameters with keys 'gauge_factor', 'gauge_res',
            'cal_voltage', 'cal_resistance'.
        uncertainties : dict or None
            Matching standard uncertainties with keys
            'gauge_factor_unc', 'gauge_resistance_unc',
            'cal_voltage_unc', 'cal_resistance_unc'.

        Returns
        -------
        float
            Relative uncertainty of the conversion factor (dimensionless).
            Returns 0.0 if params or uncertainties are not available.
        """
        if not params or not uncertainties:
            return 0.0

        GF = params.get('gauge_factor', 0)
        Rg = params.get('gauge_res', 0)
        Vcal = params.get('cal_voltage', 0)
        Rcal = params.get('cal_resistance', 0)

        dGF = uncertainties.get('gauge_factor_unc', 0) or 0
        dRg = uncertainties.get('gauge_resistance_unc', 0) or 0
        dVcal = uncertainties.get('cal_voltage_unc', 0) or 0
        dRcal = uncertainties.get('cal_resistance_unc', 0) or 0

        terms = 0.0

        if GF and dGF:
            terms += (dGF / GF) ** 2

        if Vcal and dVcal:
            terms += (dVcal / Vcal) ** 2

        if Rg and Rcal and (Rg + Rcal) > 0:
            ratio_sum = Rg + Rcal
            if dRg and Rg:
                terms += (Rcal / ratio_sum) ** 2 * (dRg / Rg) ** 2
            if dRcal and Rcal:
                terms += (Rg / ratio_sum) ** 2 * (dRcal / Rcal) ** 2

        return math.sqrt(terms)

    def calculate(
        self,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray,
        time_vector: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Calculate stress-strain curves from aligned pulses using two methods.

        Computes 1-wave and 3-wave analysis simultaneously with all derived
        quantities including bar displacements, forces, and true stress-strain.
        All results are returned in a single flat dictionary with suffixes
        _1w (1-wave) and _3w (3-wave).

        Input strains/voltages are automatically converted to dimensionless strain
        using the strain_scale_factor (and voltage_to_strain if enabled).

        Parameters
        ----------
        incident : np.ndarray
            Incident pulse (voltage if use_voltage_input=True, else strain).
        transmitted : np.ndarray
            Transmitted pulse (voltage if use_voltage_input=True, else strain).
        reflected : np.ndarray
            Reflected pulse (voltage if use_voltage_input=True, else strain).
        time_vector : np.ndarray
            Time axis (ms), same height as pulses.

        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary containing all calculated series with suffixes:
            - 'time' : Time vector (ms)
            - 'incident' : Incident pulse (dimensionless strain)
            - 'transmitted' : Transmitted pulse (dimensionless strain)
            - 'reflected' : Reflected pulse (dimensionless strain)
            - 'bar_displacement_1w' : Bar displacement (mm) - 1-wave
            - 'bar_force_1w' : Bar force (N) - 1-wave
            - 'strain_rate_1w' : Engineering strain rate (1/ms) - 1-wave
            - 'strain_1w' : Engineering strain (unitless) - 1-wave
            - 'stress_1w' : Engineering stress (MPa) - 1-wave
            - 'true_strain_rate_1w' : True strain rate (1/ms) - 1-wave
            - 'true_strain_1w' : True strain (unitless) - 1-wave
            - 'true_stress_1w' : True stress (MPa) - 1-wave
            - 'bar_displacement_3w' : Bar displacement (mm) - 3-wave
            - 'bar_force_3w' : Bar force (N) - 3-wave
            - 'strain_rate_3w' : Engineering strain rate (1/ms) - 3-wave
            - 'strain_3w' : Engineering strain (unitless) - 3-wave
            - 'stress_3w' : Engineering stress (MPa) - 3-wave
            - 'true_strain_rate_3w' : True strain rate (1/ms) - 3-wave
            - 'true_strain_3w' : True strain (unitless) - 3-wave
            - 'true_stress_3w' : True stress (MPa) - 3-wave
            - 'input_face_velocity' : Input face velocity (m/s)
            - 'output_face_velocity' : Output face velocity (m/s)
            - 'deformation_velocity' : Specimen deformation velocity (m/s)
            - 'strain_energy_density_1w' : Strain energy density (Pa) - 1-wave
            - 'strain_energy_density_3w' : Strain energy density (Pa) - 3-wave
            - 'power_density_1w' : Power density (W/m³) - 1-wave
            - 'power_density_3w' : Power density (W/m³) - 3-wave
            - 'work_hardening_rate_1w' : Work hardening rate (Pa) - 1-wave
            - 'work_hardening_rate_3w' : Work hardening rate (Pa) - 3-wave
            - 'instantaneous_length_1w' : Instantaneous specimen length (m) - 1-wave
            - 'instantaneous_length_3w' : Instantaneous specimen length (m) - 3-wave
            - 'instantaneous_area_1w' : Instantaneous cross-section area (m²) - 1-wave
            - 'instantaneous_area_3w' : Instantaneous cross-section area (m²) - 3-wave
            - 'total_absorbed_energy_1w' : Total absorbed energy (J) - 1-wave
            - 'total_absorbed_energy_3w' : Total absorbed energy (J) - 3-wave
            - 'specific_energy_absorption_1w' : Specific energy (J/kg) - 1-wave [if density set]
            - 'specific_energy_absorption_3w' : Specific energy (J/kg) - 3-wave [if density set]
            - 'adiabatic_temp_rise_1w' : Temperature rise (K) - 1-wave [if density+Cp set]
            - 'adiabatic_temp_rise_3w' : Temperature rise (K) - 3-wave [if density+Cp set]

        Raises
        ------
        ValueError
            If input arrays have different heights.

        Examples
        --------
        >>> calculator = StressStrainCalculator(...)
        >>> results = calculator.calculate(inc, trs, ref, time)
        >>> stress_1w = results['stress_1w']
        >>> true_strain_3w = results['true_strain_3w']
        >>> force_1w = results['bar_force_1w']
        """
        # Validate inputs
        N = len(time_vector)
        if not (len(incident) == len(transmitted) == len(reflected) == N):
            msg = (
                f"All inputs must have same length. Got: "
                f"time={N}, incident={len(incident)}, "
                f"transmitted={len(transmitted)}, reflected={len(reflected)}"
            )
            logger.error(msg)
            raise ValueError(msg)

        # Convert voltage to strain if needed
        if self.use_voltage_input:
            incident = self.voltage_to_strain(incident, self.incident_reflected_gauge_params)
            transmitted = self.voltage_to_strain(transmitted, self.transmitted_gauge_params)
            reflected = self.voltage_to_strain(reflected, self.incident_reflected_gauge_params)

        # Convert to dimensionless strain
        incident_norm = incident / self.strain_scale_factor
        transmitted_norm = transmitted / self.strain_scale_factor
        reflected_norm = reflected / self.strain_scale_factor

        # Common parameters
        c = self.bar_wave_speed
        L = self.specimen_height
        E_bar = self.bar_elastic_modulus
        A_bar = self.bar_area
        A_spec = self.specimen_area

        # ===== 1-WAVE ANALYSIS =====
        # All inputs in SI (m², m/s, Pa, m); outputs in SI (m, N, Pa, 1/s)
        # Bar displacement (m)
        bar_displacement_1w = c * transmitted_norm

        # Bar force (N)
        bar_force_1w = A_bar * E_bar * transmitted_norm

        # Engineering strain rate (1/s) — negative for compression
        # Standard: ε̇ = −2c_b × ε_R / L_s  (Gray 2000, Chen & Song 2011)
        strain_rate_1w = -(2 * c * reflected_norm) / L

        # Engineering strain (integrate strain rate) — negative for compression
        strain_1w = -((2 * c) / L) * cumulative_trapezoid(reflected_norm, time_vector, initial=0)

        # Engineering stress (Pa)
        stress_1w = E_bar * (A_bar / A_spec) * transmitted_norm

        # True strain rate (1/s): dε_true/dt = ε̇_eng / (1 + ε_eng)
        true_strain_rate_1w = strain_rate_1w / (1 + strain_1w)

        # True strain
        true_strain_1w = np.log(1 + strain_1w)

        # True stress (Pa) — compressive area correction via sign of strain_1w
        true_stress_1w = stress_1w * (1 + strain_1w)

        # ===== 3-WAVE ANALYSIS =====
        # Bar displacement (m)
        bar_displacement_3w = c * (incident_norm + reflected_norm)

        # Bar force (N)
        bar_force_3w = A_bar * E_bar * (incident_norm + reflected_norm)

        # Engineering strain rate (1/s)
        strain_rate_3w = (c / L) * (incident_norm - reflected_norm - transmitted_norm)

        # Engineering strain (integrate strain rate)
        strain_3w = (c / L) * cumulative_trapezoid(
            (incident_norm - reflected_norm - transmitted_norm),
            time_vector,
            initial=0
        )

        # Engineering stress (Pa)
        stress_3w = E_bar * (A_bar / A_spec) * (incident_norm + reflected_norm)

        # True strain rate (1/s): dε_true/dt = ε̇_eng / (1 + ε_eng)
        true_strain_rate_3w = strain_rate_3w / (1 + strain_3w)

        # True strain
        true_strain_3w = np.log(1 + strain_3w)

        # True stress (Pa) — compressive area correction via sign of strain_3w
        true_stress_3w = stress_3w * (1 + strain_3w)

        # ===== FACE VELOCITIES (m/s) =====
        # Gray 2000, Chen & Song 2011: v₁ = c(ε_i − ε_r), v₂ = c·ε_t
        input_face_vel = c * (incident_norm - reflected_norm)
        output_face_vel = c * transmitted_norm
        deformation_vel = c * (incident_norm - reflected_norm - transmitted_norm)

        # ===== STRAIN ENERGY DENSITY (Pa = J/m³) =====
        # Area under true stress–strain curve: ∫σ_true dε_true
        # Meyers 1994, Chen & Song 2011
        sed_1w = cumulative_trapezoid(
            np.abs(true_stress_1w), np.abs(true_strain_1w), initial=0
        )
        sed_3w = cumulative_trapezoid(
            np.abs(true_stress_3w), np.abs(true_strain_3w), initial=0
        )

        # ===== POWER DENSITY (W/m³) =====
        # σ_true × ε̇_true  (Wright 2002)
        power_density_1w = np.abs(true_stress_1w) * np.abs(true_strain_rate_1w)
        power_density_3w = np.abs(true_stress_3w) * np.abs(true_strain_rate_3w)

        # ===== WORK HARDENING RATE (Pa) =====
        # θ = dσ_true/dε_true  (Kocks & Mecking 2003)
        whr_1w = np.gradient(np.abs(true_stress_1w), np.abs(true_strain_1w))
        whr_1w = np.where(np.isfinite(whr_1w), whr_1w, 0.0)
        whr_3w = np.gradient(np.abs(true_stress_3w), np.abs(true_strain_3w))
        whr_3w = np.where(np.isfinite(whr_3w), whr_3w, 0.0)

        # ===== SPECIMEN GEOMETRY EVOLUTION =====
        # Assumes uniform deformation and volume conservation
        inst_length_1w = L * (1 - np.abs(strain_1w))
        inst_length_3w = L * (1 - np.abs(strain_3w))
        inst_area_1w = A_spec / np.maximum(1 - np.abs(strain_1w), 1e-10)
        inst_area_3w = A_spec / np.maximum(1 - np.abs(strain_3w), 1e-10)

        # ===== TOTAL ABSORBED ENERGY (J) =====
        # SED (Pa = J/m³) × Volume (m³)  (Song & Chen 2005)
        specimen_volume = A_spec * L
        total_energy_1w = sed_1w * specimen_volume
        total_energy_3w = sed_3w * specimen_volume

        # Return all results in a single flat dictionary with absolute values
        # First four columns: time, incident, transmitted, reflected (pulse windows)
        # Then all processed quantities for 1-wave and 3-wave analyses
        results = {
            'time': time_vector,
            'incident': incident_norm,
            'transmitted': transmitted_norm,
            'reflected': reflected_norm,
            'bar_displacement_1w': np.abs(bar_displacement_1w),
            'bar_force_1w': np.abs(bar_force_1w),
            'strain_rate_1w': np.abs(strain_rate_1w),
            'strain_1w': np.abs(strain_1w),
            'stress_1w': np.abs(stress_1w),
            'true_strain_rate_1w': np.abs(true_strain_rate_1w),
            'true_strain_1w': np.abs(true_strain_1w),
            'true_stress_1w': np.abs(true_stress_1w),
            'bar_displacement_3w': np.abs(bar_displacement_3w),
            'bar_force_3w': np.abs(bar_force_3w),
            'strain_rate_3w': np.abs(strain_rate_3w),
            'strain_3w': np.abs(strain_3w),
            'stress_3w': np.abs(stress_3w),
            'true_strain_rate_3w': np.abs(true_strain_rate_3w),
            'true_strain_3w': np.abs(true_strain_3w),
            'true_stress_3w': np.abs(true_stress_3w),
            # Face velocities (analysis-independent)
            'input_face_velocity': np.abs(input_face_vel),
            'output_face_velocity': np.abs(output_face_vel),
            'deformation_velocity': np.abs(deformation_vel),
            # Strain energy density
            'strain_energy_density_1w': sed_1w,
            'strain_energy_density_3w': sed_3w,
            # Power density
            'power_density_1w': power_density_1w,
            'power_density_3w': power_density_3w,
            # Work hardening rate
            'work_hardening_rate_1w': whr_1w,
            'work_hardening_rate_3w': whr_3w,
            # Specimen geometry evolution
            'instantaneous_length_1w': inst_length_1w,
            'instantaneous_length_3w': inst_length_3w,
            'instantaneous_area_1w': inst_area_1w,
            'instantaneous_area_3w': inst_area_3w,
            # Total absorbed energy
            'total_absorbed_energy_1w': total_energy_1w,
            'total_absorbed_energy_3w': total_energy_3w,
        }

        # Tier 2: conditional on material properties
        if self.specimen_density is not None:
            rho = self.specimen_density
            # Specific energy absorption (J/kg) = SED (J/m³) / ρ (kg/m³)
            results['specific_energy_absorption_1w'] = sed_1w / rho
            results['specific_energy_absorption_3w'] = sed_3w / rho

            if self.specimen_specific_heat is not None:
                # Adiabatic temperature rise (K)
                # ΔT = β × SED / (ρ × Cp)  (Taylor & Quinney 1934)
                beta = self.taylor_quinney_coefficient
                Cp = self.specimen_specific_heat
                results['adiabatic_temp_rise_1w'] = beta * sed_1w / (rho * Cp)
                results['adiabatic_temp_rise_3w'] = beta * sed_3w / (rho * Cp)

        # ===================================================================
        # Propagated uncertainty scalars (dimensionless relative std unc)
        # ===================================================================
        # All absolute uncertainties were converted to relative in __init__.
        # Gauge conversion uncertainty enters via voltage-to-strain.
        gauge_rel = max(self._inc_gauge_rel_unc, self._trs_gauge_rel_unc)
        E_rel = self._bar_E_rel
        Abar_rel = self._bar_area_rel
        Aspec_rel = self._spec_area_rel
        c_rel = self._bar_c_rel
        L_rel = self._spec_height_rel

        # --- Engineering stress: σ = E_bar × (A_bar / A_spec) × ε_t ---
        u_stress = math.sqrt(E_rel**2 + Abar_rel**2 + Aspec_rel**2 + gauge_rel**2)

        # --- Engineering strain: ε = (2c/L) ∫ε_r dt ---
        u_strain = math.sqrt(c_rel**2 + L_rel**2 + gauge_rel**2)

        # --- Engineering strain rate: ε̇ = 2c × ε_r / L ---
        u_strain_rate = math.sqrt(c_rel**2 + L_rel**2 + gauge_rel**2)

        results['relative_uncertainty_stress'] = u_stress
        results['relative_uncertainty_strain'] = u_strain
        results['relative_uncertainty_strain_rate'] = u_strain_rate
        results['gauge_conversion_rel_uncertainty'] = gauge_rel

        # --- True stress: σ_true = σ_eng × (1 − |ε_eng|)  (compression) ---
        # u(σ_true)/σ_true = sqrt( (u_σ/σ)² + [|ε|/(1−|ε|)]² × (u_ε/ε)² )
        # Evaluated at peak engineering strain for worst-case scalar.
        peak_eng_1w = float(np.max(np.abs(strain_1w))) if np.any(strain_1w) else 0.0
        peak_eng_3w = float(np.max(np.abs(strain_3w))) if np.any(strain_3w) else 0.0
        peak_eng = max(peak_eng_1w, peak_eng_3w)
        if peak_eng > 0 and peak_eng < 1:
            strain_correction = (peak_eng / (1 - peak_eng)) ** 2 * u_strain ** 2
        else:
            strain_correction = 0.0
        u_true_stress = math.sqrt(u_stress**2 + strain_correction)
        results['relative_uncertainty_true_stress'] = u_true_stress

        # --- True strain: ε_true = −ln(1 − |ε_eng|)  (compression) ---
        # u(ε_true) = u(ε_eng) / (1 − |ε_eng|)
        # relative: u(ε_true)/ε_true = [|ε_eng| × (u_ε/ε)] / [(1−|ε_eng|) × |ε_true|]
        peak_true_1w = float(np.max(np.abs(true_strain_1w))) if np.any(true_strain_1w) else 0.0
        peak_true_3w = float(np.max(np.abs(true_strain_3w))) if np.any(true_strain_3w) else 0.0
        peak_true = max(peak_true_1w, peak_true_3w)
        if peak_eng > 0 and peak_eng < 1 and peak_true > 0:
            u_true_strain = (peak_eng * u_strain) / ((1 - peak_eng) * peak_true)
        else:
            u_true_strain = u_strain
        results['relative_uncertainty_true_strain'] = u_true_strain

        # --- True strain rate: ε̇_true = ε̇_eng / (1 − |ε_eng|) ---
        # Same amplification factor as true strain
        if peak_eng > 0 and peak_eng < 1:
            u_true_strain_rate = math.sqrt(
                u_strain_rate**2 + (peak_eng / (1 - peak_eng))**2 * u_strain**2
            )
        else:
            u_true_strain_rate = u_strain_rate
        results['relative_uncertainty_true_strain_rate'] = u_true_strain_rate

        # --- Face velocities: v = c_b × f(ε_bar) ---
        results['relative_uncertainty_velocity'] = math.sqrt(c_rel**2 + gauge_rel**2)

        # --- SED: ∫σ_true dε_true ---
        u_sed = math.sqrt(u_true_stress**2 + u_true_strain**2)
        results['relative_uncertainty_sed'] = u_sed

        # --- Power density: σ_true × ε̇_true ---
        results['relative_uncertainty_power_density'] = math.sqrt(
            u_true_stress**2 + u_true_strain_rate**2
        )

        # --- Work hardening rate: dσ_true/dε_true ---
        results['relative_uncertainty_whr'] = math.sqrt(u_true_stress**2 + u_true_strain**2)

        # --- Instantaneous length: L₀(1 − |ε|) ---
        results['relative_uncertainty_length'] = math.sqrt(L_rel**2 + u_strain**2)

        # --- Instantaneous area: A₀/(1 − |ε|) ---
        results['relative_uncertainty_area'] = math.sqrt(Aspec_rel**2 + u_strain**2)

        # --- Total absorbed energy: SED × V = SED × A_spec × L ---
        results['relative_uncertainty_total_energy'] = math.sqrt(
            u_sed**2 + Aspec_rel**2 + L_rel**2
        )

        # --- Tier 2 uncertainties (conditional on material properties) ---
        if self.specimen_density is not None:
            u_density = self._density_rel
            # SEA = SED / ρ
            results['relative_uncertainty_sea'] = math.sqrt(u_sed**2 + u_density**2)

            if self.specimen_specific_heat is not None:
                u_cp = self._cp_rel
                # ΔT = β × SED / (ρ × Cp) — β treated as exact
                results['relative_uncertainty_temp_rise'] = math.sqrt(
                    u_sed**2 + u_density**2 + u_cp**2
                )

        return results

    def _normalize_inputs(
        self,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray
    ):
        """Convert voltage to strain if needed, then normalize by scale factor.

        Returns
        -------
        tuple of np.ndarray
            (incident_norm, transmitted_norm, reflected_norm) as dimensionless strain.
        """
        if self.use_voltage_input:
            incident = self.voltage_to_strain(incident, self.incident_reflected_gauge_params)
            transmitted = self.voltage_to_strain(transmitted, self.transmitted_gauge_params)
            reflected = self.voltage_to_strain(reflected, self.incident_reflected_gauge_params)

        return (
            incident / self.strain_scale_factor,
            transmitted / self.strain_scale_factor,
            reflected / self.strain_scale_factor,
        )

    # ==================== INDIVIDUAL 1-WAVE METHODS ====================

    def bar_displacement_1w(self, transmitted_norm: np.ndarray) -> np.ndarray:
        """Bar displacement from transmitted pulse. SI unit: m."""
        return np.abs(self.bar_wave_speed * transmitted_norm)

    def bar_force_1w(self, transmitted_norm: np.ndarray) -> np.ndarray:
        """Bar force from transmitted pulse. Unit: N."""
        return np.abs(self.bar_area * self.bar_elastic_modulus * transmitted_norm)

    def strain_rate_1w(self, reflected_norm: np.ndarray) -> np.ndarray:
        """Engineering strain rate (1-wave). SI unit: 1/s."""
        return np.abs((2 * self.bar_wave_speed * reflected_norm) / self.specimen_height)

    def strain_1w(self, reflected_norm: np.ndarray, time: np.ndarray) -> np.ndarray:
        """Engineering strain (1-wave). Unit: unitless."""
        return np.abs(
            (2 * self.bar_wave_speed / self.specimen_height)
            * cumulative_trapezoid(reflected_norm, time, initial=0)
        )

    def stress_1w(self, transmitted_norm: np.ndarray) -> np.ndarray:
        """Engineering stress (1-wave). SI unit: Pa."""
        return np.abs(self.bar_elastic_modulus * self.area_ratio * transmitted_norm)

    def true_strain_1w(self, strain_1w_arr: np.ndarray) -> np.ndarray:
        """True strain from engineering strain magnitude (compression). Unit: unitless.

        Input is positive abs'd compressive strain magnitude.
        Uses -ln(1 - ε) for compression (specimen shortens, area increases).
        """
        return -np.log(1 - strain_1w_arr)

    def true_stress_1w(self, stress_1w_arr: np.ndarray, strain_1w_arr: np.ndarray) -> np.ndarray:
        """True stress from engineering stress and strain magnitude (compression). SI unit: Pa.

        Input strain is positive abs'd compressive strain magnitude.
        Uses σ(1 - ε) for compression (cross-section increases with shortening).
        """
        return stress_1w_arr * (1 - strain_1w_arr)

    def true_strain_rate_1w(self, strain_rate_1w_arr: np.ndarray, strain_1w_arr: np.ndarray) -> np.ndarray:
        """True strain rate (1-wave, compression). Unit: 1/s.

        Parameters
        ----------
        strain_rate_1w_arr : np.ndarray
            Engineering strain rate magnitude (1/s, positive).
        strain_1w_arr : np.ndarray
            Engineering strain magnitude (dimensionless, positive).
        """
        return strain_rate_1w_arr / (1 - strain_1w_arr)

    # ==================== INDIVIDUAL 3-WAVE METHODS ====================

    def bar_displacement_3w(self, incident_norm: np.ndarray, reflected_norm: np.ndarray) -> np.ndarray:
        """Bar displacement (3-wave). SI unit: m."""
        return np.abs(self.bar_wave_speed * (incident_norm + reflected_norm))

    def bar_force_3w(self, incident_norm: np.ndarray, reflected_norm: np.ndarray) -> np.ndarray:
        """Bar force (3-wave). Unit: N."""
        return np.abs(self.bar_area * self.bar_elastic_modulus * (incident_norm + reflected_norm))

    def strain_rate_3w(self, incident_norm: np.ndarray, reflected_norm: np.ndarray, transmitted_norm: np.ndarray) -> np.ndarray:
        """Engineering strain rate (3-wave). SI unit: 1/s."""
        return np.abs(
            (self.bar_wave_speed / self.specimen_height)
            * (incident_norm - reflected_norm - transmitted_norm)
        )

    def strain_3w(self, incident_norm: np.ndarray, reflected_norm: np.ndarray, transmitted_norm: np.ndarray, time: np.ndarray) -> np.ndarray:
        """Engineering strain (3-wave). Unit: unitless."""
        return np.abs(
            (self.bar_wave_speed / self.specimen_height)
            * cumulative_trapezoid(
                incident_norm - reflected_norm - transmitted_norm,
                time, initial=0
            )
        )

    def stress_3w(self, incident_norm: np.ndarray, reflected_norm: np.ndarray) -> np.ndarray:
        """Engineering stress (3-wave). Unit: MPa."""
        return np.abs(self.bar_elastic_modulus * self.area_ratio * (incident_norm + reflected_norm))

    def true_strain_3w(self, strain_3w_arr: np.ndarray) -> np.ndarray:
        """True strain from engineering strain magnitude (3-wave, compression). Unit: unitless."""
        return -np.log(1 - strain_3w_arr)

    def true_stress_3w(self, stress_3w_arr: np.ndarray, strain_3w_arr: np.ndarray) -> np.ndarray:
        """True stress from engineering stress and strain magnitude (3-wave, compression). Unit: MPa."""
        return stress_3w_arr * (1 - strain_3w_arr)

    def true_strain_rate_3w(self, strain_rate_3w_arr: np.ndarray, strain_3w_arr: np.ndarray) -> np.ndarray:
        """True strain rate (3-wave, compression). Unit: 1/s.

        Parameters
        ----------
        strain_rate_3w_arr : np.ndarray
            Engineering strain rate magnitude (1/s, positive).
        strain_3w_arr : np.ndarray
            Engineering strain magnitude (dimensionless, positive).
        """
        return strain_rate_3w_arr / (1 - strain_3w_arr)

    # ==================== FACE VELOCITY METHODS ====================

    def input_face_velocity(self, incident_norm: np.ndarray, reflected_norm: np.ndarray) -> np.ndarray:
        """Input face velocity v₁ = c_b(ε_i − ε_r). Unit: m/s."""
        return np.abs(self.bar_wave_speed * (incident_norm - reflected_norm))

    def output_face_velocity(self, transmitted_norm: np.ndarray) -> np.ndarray:
        """Output face velocity v₂ = c_b·ε_t. Unit: m/s."""
        return np.abs(self.bar_wave_speed * transmitted_norm)

    def deformation_velocity(
        self, incident_norm: np.ndarray, reflected_norm: np.ndarray, transmitted_norm: np.ndarray
    ) -> np.ndarray:
        """Specimen deformation velocity v_def = v₁ − v₂. Unit: m/s."""
        return np.abs(self.bar_wave_speed * (incident_norm - reflected_norm - transmitted_norm))

    # ==================== ENERGY METHODS ====================

    def strain_energy_density(self, true_stress_arr: np.ndarray, true_strain_arr: np.ndarray) -> np.ndarray:
        """Strain energy density (area under true σ–ε curve). Unit: Pa (= J/m³).

        References: Meyers (1994), Chen & Song (2011).
        """
        return cumulative_trapezoid(true_stress_arr, true_strain_arr, initial=0)

    def total_absorbed_energy(self, sed_arr: np.ndarray) -> np.ndarray:
        """Total absorbed energy = SED × specimen volume. Unit: J.

        References: Song & Chen (2005).
        """
        return sed_arr * self.specimen_area * self.specimen_height

    def specific_energy_absorption(self, sed_arr: np.ndarray) -> np.ndarray:
        """Specific energy absorption = SED / density. Unit: J/kg.

        Requires specimen_density to be set.

        References: Sun & Li (2018).
        """
        if self.specimen_density is None:
            raise ValueError("specimen_density required for SEA calculation")
        return sed_arr / self.specimen_density

    def adiabatic_temp_rise(self, sed_arr: np.ndarray) -> np.ndarray:
        """Adiabatic temperature rise from plastic work. Unit: K.

        ΔT = β × SED / (ρ × C_p)

        Requires specimen_density and specimen_specific_heat.
        Uses taylor_quinney_coefficient (default 0.9).

        References: Taylor & Quinney (1934), Rittel et al. (2017).
        """
        if self.specimen_density is None or self.specimen_specific_heat is None:
            raise ValueError("specimen_density and specimen_specific_heat required")
        return (self.taylor_quinney_coefficient * sed_arr
                / (self.specimen_density * self.specimen_specific_heat))

    # ==================== RATE AND HARDENING METHODS ====================

    def power_density(self, true_stress_arr: np.ndarray, true_strain_rate_arr: np.ndarray) -> np.ndarray:
        """Power density σ_true × ε̇_true. Unit: W/m³.

        References: Wright (2002).

        Parameters
        ----------
        true_stress_arr : np.ndarray
            True stress magnitude (Pa, positive).
        true_strain_rate_arr : np.ndarray
            True strain rate magnitude (1/s, positive).
        """
        return true_stress_arr * true_strain_rate_arr

    def work_hardening_rate(self, true_stress_arr: np.ndarray, true_strain_arr: np.ndarray) -> np.ndarray:
        """Work hardening rate θ = dσ_true/dε_true. Unit: Pa.

        Non-finite values (from zero-strain regions) are replaced with zero.

        References: Kocks & Mecking (2003).
        """
        theta = np.gradient(true_stress_arr, true_strain_arr)
        return np.where(np.isfinite(theta), theta, 0.0)

    # ==================== GEOMETRY METHODS ====================

    def instantaneous_length(self, strain_arr: np.ndarray) -> np.ndarray:
        """Instantaneous specimen length from engineering strain. Unit: m."""
        return self.specimen_height * (1 - strain_arr)

    def instantaneous_area(self, strain_arr: np.ndarray) -> np.ndarray:
        """Instantaneous cross-sectional area (volume conservation). Unit: m²."""
        return self.specimen_area / np.maximum(1 - strain_arr, 1e-10)

    # ==================== ENRICHED CALCULATION ====================

    def calculate_enriched(
        self,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray,
        time_vector: np.ndarray,
        incident_uri: str = None,
        transmitted_uri: str = None,
        reflected_uri: str = None,
        time_uri: str = None,
        test_id: str = None,
    ) -> Dict[str, Dict]:
        """Calculate all series with provenance metadata per series.

        Provenance is inherent from function signatures - each ``enrich()`` call
        explicitly passes the URIs of its inputs. No external derivation map needed.

        Parameters
        ----------
        incident, transmitted, reflected : np.ndarray
            Input pulse arrays.
        time_vector : np.ndarray
            Time axis (ms).
        incident_uri, transmitted_uri, reflected_uri, time_uri : str, optional
            URIs of windowed input series for provenance tracking.
        test_id : str, optional
            Test ID for generating intermediate series URIs.

        Returns
        -------
        Dict[str, Dict]
            Enriched results: ``{key: {'data': array, 'series_type': uri,
            'unit': uri, 'derived_from': [uris], ...}}``.
        """
        from ..io.series_config import SERIES_METADATA

        N = len(time_vector)
        if not (len(incident) == len(transmitted) == len(reflected) == N):
            raise ValueError(
                f"All inputs must have same length. Got: time={N}, "
                f"incident={len(incident)}, transmitted={len(transmitted)}, "
                f"reflected={len(reflected)}"
            )

        inc_n, trs_n, ref_n = self._normalize_inputs(incident, transmitted, reflected)

        results = {}

        def enrich(key, data, derived_from_uris):
            meta = SERIES_METADATA.get(key, {})
            results[key] = {
                'data': data,
                'series_type': meta.get('series_type'),
                'unit': meta.get('unit'),
                'quantity_kind': meta.get('quantity_kind'),
                'analysis_method': meta.get('analysis_method'),
                'legend_name': meta.get('legend_name'),
                'derived_from': [u for u in derived_from_uris if u],
                'class_uri': meta.get('class_uri', 'https://dynamat.utep.edu/ontology#ProcessedData'),
            }

        # Windowed pulses (direct from inputs)
        enrich('time', time_vector, [time_uri])
        enrich('incident', inc_n, [incident_uri])
        enrich('transmitted', trs_n, [transmitted_uri])
        enrich('reflected', ref_n, [reflected_uri])

        # 1-wave: provenance from function arguments
        _bd1 = self.bar_displacement_1w(trs_n)
        enrich('bar_displacement_1w', _bd1, [transmitted_uri])

        _bf1 = self.bar_force_1w(trs_n)
        enrich('bar_force_1w', _bf1, [transmitted_uri])

        _sr1 = self.strain_rate_1w(ref_n)
        enrich('strain_rate_1w', _sr1, [reflected_uri])

        _s1 = self.strain_1w(ref_n, time_vector)
        enrich('strain_1w', _s1, [reflected_uri])

        _sig1 = self.stress_1w(trs_n)
        enrich('stress_1w', _sig1, [transmitted_uri])

        # True quantities derive from intermediate series
        _ts1 = self.true_strain_1w(_s1)
        enrich('true_strain_1w', _ts1, [f"dyn:{test_id}_strain_1w"] if test_id else [])

        _tsig1 = self.true_stress_1w(_sig1, _s1)
        enrich('true_stress_1w', _tsig1,
               [f"dyn:{test_id}_stress_1w", f"dyn:{test_id}_strain_1w"] if test_id else [])

        _tsr1 = self.true_strain_rate_1w(_sr1, _s1)
        enrich('true_strain_rate_1w', _tsr1, [f"dyn:{test_id}_strain_rate_1w"] if test_id else [])

        # 3-wave: multi-input provenance
        _bd3 = self.bar_displacement_3w(inc_n, ref_n)
        enrich('bar_displacement_3w', _bd3, [incident_uri, reflected_uri])

        _bf3 = self.bar_force_3w(inc_n, ref_n)
        enrich('bar_force_3w', _bf3, [incident_uri, reflected_uri])

        _sr3 = self.strain_rate_3w(inc_n, ref_n, trs_n)
        enrich('strain_rate_3w', _sr3, [incident_uri, reflected_uri, transmitted_uri])

        _s3 = self.strain_3w(inc_n, ref_n, trs_n, time_vector)
        enrich('strain_3w', _s3, [incident_uri, reflected_uri, transmitted_uri])

        _sig3 = self.stress_3w(inc_n, ref_n)
        enrich('stress_3w', _sig3, [incident_uri, reflected_uri])

        _ts3 = self.true_strain_3w(_s3)
        enrich('true_strain_3w', _ts3, [f"dyn:{test_id}_strain_3w"] if test_id else [])

        _tsig3 = self.true_stress_3w(_sig3, _s3)
        enrich('true_stress_3w', _tsig3,
               [f"dyn:{test_id}_stress_3w", f"dyn:{test_id}_strain_3w"] if test_id else [])

        _tsr3 = self.true_strain_rate_3w(_sr3, _s3)
        enrich('true_strain_rate_3w', _tsr3, [f"dyn:{test_id}_strain_rate_3w"] if test_id else [])

        # ===== Face velocities (analysis-independent) =====
        _ifv = self.input_face_velocity(inc_n, ref_n)
        enrich('input_face_velocity', _ifv, [incident_uri, reflected_uri])

        _ofv = self.output_face_velocity(trs_n)
        enrich('output_face_velocity', _ofv, [transmitted_uri])

        _dv = self.deformation_velocity(inc_n, ref_n, trs_n)
        enrich('deformation_velocity', _dv, [incident_uri, reflected_uri, transmitted_uri])

        # ===== Strain energy density =====
        _sed1 = self.strain_energy_density(_tsig1, _ts1)
        enrich('strain_energy_density_1w', _sed1,
               [f"dyn:{test_id}_true_stress_1w", f"dyn:{test_id}_true_strain_1w"] if test_id else [])

        _sed3 = self.strain_energy_density(_tsig3, _ts3)
        enrich('strain_energy_density_3w', _sed3,
               [f"dyn:{test_id}_true_stress_3w", f"dyn:{test_id}_true_strain_3w"] if test_id else [])

        # ===== Power density =====
        _pd1 = self.power_density(_tsig1, _tsr1)
        enrich('power_density_1w', _pd1,
               [f"dyn:{test_id}_true_stress_1w", f"dyn:{test_id}_true_strain_rate_1w"] if test_id else [])

        _pd3 = self.power_density(_tsig3, _tsr3)
        enrich('power_density_3w', _pd3,
               [f"dyn:{test_id}_true_stress_3w", f"dyn:{test_id}_true_strain_rate_3w"] if test_id else [])

        # ===== Work hardening rate =====
        _whr1 = self.work_hardening_rate(_tsig1, _ts1)
        enrich('work_hardening_rate_1w', _whr1,
               [f"dyn:{test_id}_true_stress_1w", f"dyn:{test_id}_true_strain_1w"] if test_id else [])

        _whr3 = self.work_hardening_rate(_tsig3, _ts3)
        enrich('work_hardening_rate_3w', _whr3,
               [f"dyn:{test_id}_true_stress_3w", f"dyn:{test_id}_true_strain_3w"] if test_id else [])

        # ===== Specimen geometry =====
        _il1 = self.instantaneous_length(_s1)
        enrich('instantaneous_length_1w', _il1,
               [f"dyn:{test_id}_strain_1w"] if test_id else [])

        _il3 = self.instantaneous_length(_s3)
        enrich('instantaneous_length_3w', _il3,
               [f"dyn:{test_id}_strain_3w"] if test_id else [])

        _ia1 = self.instantaneous_area(_s1)
        enrich('instantaneous_area_1w', _ia1,
               [f"dyn:{test_id}_strain_1w"] if test_id else [])

        _ia3 = self.instantaneous_area(_s3)
        enrich('instantaneous_area_3w', _ia3,
               [f"dyn:{test_id}_strain_3w"] if test_id else [])

        # ===== Total absorbed energy =====
        _tae1 = self.total_absorbed_energy(_sed1)
        enrich('total_absorbed_energy_1w', _tae1,
               [f"dyn:{test_id}_strain_energy_density_1w"] if test_id else [])

        _tae3 = self.total_absorbed_energy(_sed3)
        enrich('total_absorbed_energy_3w', _tae3,
               [f"dyn:{test_id}_strain_energy_density_3w"] if test_id else [])

        # ===== Tier 2: conditional on material properties =====
        if self.specimen_density is not None:
            _sea1 = self.specific_energy_absorption(_sed1)
            enrich('specific_energy_absorption_1w', _sea1,
                   [f"dyn:{test_id}_strain_energy_density_1w"] if test_id else [])

            _sea3 = self.specific_energy_absorption(_sed3)
            enrich('specific_energy_absorption_3w', _sea3,
                   [f"dyn:{test_id}_strain_energy_density_3w"] if test_id else [])

            if self.specimen_specific_heat is not None:
                _atr1 = self.adiabatic_temp_rise(_sed1)
                enrich('adiabatic_temp_rise_1w', _atr1,
                       [f"dyn:{test_id}_strain_energy_density_1w"] if test_id else [])

                _atr3 = self.adiabatic_temp_rise(_sed3)
                enrich('adiabatic_temp_rise_3w', _atr3,
                       [f"dyn:{test_id}_strain_energy_density_3w"] if test_id else [])

        return results

    def voltage_to_strain(self, voltage_array: np.ndarray, gauge_params: dict) -> np.ndarray:
        """
        Converts measured voltage from a strain gauge into strain.

        Parameters
        ----------
        voltage_array : np.ndarray
            Voltage measurements from the strain gauge (in volts).
        gauge_params : dict
            Dictionary containing gauge parameters with keys:
            - 'gauge_res' : float - Gauge resistance (ohms)
            - 'gauge_factor' : float - Gauge sensitivity coefficient (unitless)
            - 'cal_voltage' : float - Calibration voltage (volts)
            - 'cal_resistance' : float - Calibration resistor resistance (ohms)

        Returns
        -------
        np.ndarray
            Calculated strain values (unitless, dimensionless).

        Notes
        -----
        The conversion uses the formula:
        strain = voltage * (gauge_res / (cal_voltage * gauge_factor * (gauge_res + cal_resistance)))
        """
        gauge_res = gauge_params['gauge_res']
        gauge_factor = gauge_params['gauge_factor']
        cal_voltage = gauge_params['cal_voltage']
        cal_resistance = gauge_params['cal_resistance']

        conversion_factor = gauge_res / (cal_voltage * gauge_factor * (gauge_res + cal_resistance))
        strain = voltage_array * conversion_factor

        return strain

