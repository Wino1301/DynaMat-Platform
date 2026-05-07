"""Stress-strain calculation for SHPB analysis.

Role
----
Converts aligned SHPB pulses into engineering and true stress /
strain / strain-rate curves using both 1-wave and 3-wave Kolsky
relations.  Two entry points:

- :meth:`StressStrainCalculator.calculate` — the analytical core.
  Returns a flat ``dict[str, np.ndarray]`` of every derived series
  (bar displacement, bar force, particle velocity, engineering and
  true stress / strain / strain rate, strain energy density, power
  density, work-hardening rate, instantaneous geometry, plus
  Tier-2 thermal quantities when material props are supplied).
  Notebook-friendly path — no ontology coupling.
- :meth:`StressStrainCalculator.calculate_enriched` — RDF-aware
  wrapper.  Calls :meth:`calculate` for the formulas, then walks
  the result dict to attach ``series_type`` / ``unit`` /
  ``quantity_kind`` / ``derived_from`` metadata pulled from
  :attr:`SERIES_METADATA` and resolved through the class-level
  :attr:`_PROVENANCE_RULES` table.  Suitable for callers that need
  to write the calculator output back to RDF (the wizard's results
  page consumes :meth:`calculate` directly today; the enriched form
  is available for any consumer that wants the per-series
  annotations).

Both entry points share the same per-method analytical helpers
(``particle_velocity_1w``, ``stress_3w``, ``power_density``, etc.)
so the formulas live in one place — :meth:`calculate` orchestrates
them; :meth:`calculate_enriched` wraps :meth:`calculate`.  Any sign
/ unit fix to a helper propagates to both paths automatically.

SI-in / SI-out: every numeric input must be in SI base units (m,
m/s, Pa, kg/m³, J/(kg·K)).  Outputs are likewise SI.  Callers that
operate in display units (mm, MPa, …) convert at the boundary via
:meth:`DomainQueries.convert_property_to_si` /
``convert_property_array_from_si`` — see
:mod:`dynamat.mechanical.shpb.io.calculator_builder` for the
reference round-trip pattern.

Uncertainty propagation is internalised: callers pass absolute
standard uncertainties at construction (or gauge-conversion
parameter uncertainties as separate dicts), the calculator stores
their relative form once and propagates via standard RSS through
every output formula.  Propagated relative uncertainties surface as
scalar ``relative_uncertainty_*`` keys in the result dict.

Sign convention: every output array is ``np.abs``-applied — the
calculator surfaces magnitudes regardless of compressive vs.
tensile input convention.  True quantities use the compressive
formulas (``-ln(1 - ε)`` / ``σ * (1 - ε)``) on the magnitude.

Pure analytical computation — no RDF / ontology coupling, no Qt,
no I/O.

Ontology Terms
--------------
None directly read or written.  Every output series corresponds to
a ``dyn:SeriesType`` individual in the ontology and is annotated
through :attr:`dynamat.mechanical.shpb.io.series_config.SERIES_METADATA`
when the wizard's results page consumes the calculator output —
this module never resolves those URIs itself.  Relevant series
types include ``dyn:Stress`` / ``dyn:TrueStress`` / ``dyn:Strain``
/ ``dyn:TrueStrain`` / ``dyn:StrainRate`` / ``dyn:BarForce`` /
``dyn:BarDisplacement`` / ``dyn:ParticleVelocity`` /
``dyn:StrainEnergyDensity`` / ``dyn:PowerDensity`` /
``dyn:WorkHardeningRate`` / ``dyn:InstantaneousLength`` /
``dyn:InstantaneousArea`` / ``dyn:TotalAbsorbedEnergy`` /
``dyn:SpecificEnergyAbsorption`` / ``dyn:AdiabaticTempRise`` /
``dyn:OutputFaceVelocity`` / ``dyn:DeformationVelocity``.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` — supplies
  aligned input pulses.
- :mod:`dynamat.mechanical.shpb.io.calculator_builder` — bridges
  the wizard's analysis state to a configured
  :class:`StressStrainCalculator` (handles the SI round-trip and
  uncertainty plumbing).
- :mod:`dynamat.mechanical.shpb.io.series_config` —
  ``SERIES_METADATA`` consumed by :meth:`calculate_enriched` for
  per-series ontology annotations.
- :mod:`dynamat.mechanical.shpb.io.results_graph_builder` —
  consumes ``calculate_enriched`` output to build the
  ``dyn:DataSeries`` RDF graph.
- :mod:`dynamat.mechanical.shpb.metrics.bridge` — consumes the
  result dict (including the propagated ``relative_uncertainty_*``
  scalars) to seed ``evaluate_all`` for DQV trust-card scoring.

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

import numpy as np
from scipy.integrate import cumulative_trapezoid

# Single source of truth for the Taylor-Quinney plastic-work-to-heat
# fraction.  Lives in `metrics.thresholds` because the metrics layer
# also references it (see stage_6_sanity.calculate_adiabatic_temperature_rise);
# importing here keeps the calculator default and the metric default in
# lockstep.  thresholds.py is pure-constants with no imports, so the
# import direction here (core -> metrics) does not introduce a cycle.
from ..metrics.thresholds import TAYLOR_QUINNEY_BETA

logger = logging.getLogger(__name__)


class StressStrainCalculator:
    """Calculate stress-strain curves from aligned SHPB pulses.

    Computes engineering stress, strain, and strain rate from
    incident, transmitted, and reflected pulses using standard
    Kolsky-bar relations.  Both 1-wave (transmitted-only stress,
    reflected-only strain) and 3-wave (incident + reflected +
    transmitted) analyses are produced simultaneously, plus every
    derived quantity (bar displacement, bar force, true stress /
    strain / strain rate, strain energy density, power density,
    work-hardening rate, instantaneous geometry, plus optional
    Tier-2 thermal quantities when material density / specific heat
    are supplied).

    Results follow the compressive loading convention with
    magnitude semantics — every output array is ``np.abs``-applied
    so the curves surface positive regardless of input sign
    convention; the true-quantity formulas are the compressive
    forms (``-ln(1 - ε)`` / ``σ * (1 - ε)``) on the magnitude.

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

    Attributes
    ----------
    bar_area, bar_wave_speed, bar_elastic_modulus : float
        Bar elastic properties as supplied (SI base units).
    specimen_area, specimen_height : float or None
        Specimen geometry (None for elastic bar-on-bar tests).
    area_ratio : float or None
        ``bar_area / specimen_area``; None when no specimen.
    strain_scale_factor : float
        Pre-normalisation divisor applied to incoming strain
        signals.
    use_voltage_input : bool
        Switches the input pipeline through :meth:`voltage_to_strain`.
    incident_reflected_gauge_params, transmitted_gauge_params : dict or None
        Gauge calibration params (only consulted when
        ``use_voltage_input`` is True).
    specimen_density, specimen_specific_heat : float or None
        Optional Tier-2 thermal inputs.
    taylor_quinney_coefficient : float
        Plastic-work-to-heat fraction (default 0.9).

    See Also
    --------
    StressStrainCalculator.calculate :
        Notebook-friendly entry — flat dict of arrays in SI.
    StressStrainCalculator.calculate_enriched :
        Production entry — same arrays plus per-series ontology
        annotations and provenance.
    dynamat.mechanical.shpb.io.calculator_builder.build_calculator :
        Constructs an instance from the wizard's analysis state
        with the SI / display-unit round-trip already plumbed.
    dynamat.mechanical.shpb.io.series_config.SERIES_METADATA :
        Per-series ontology metadata consumed by
        :meth:`calculate_enriched`.

    Notes
    -----
    **SI-in / SI-out contract.**  Every numeric input must be in SI
    base units (m, m/s, Pa, kg/m³, J/(kg·K)).  Outputs are likewise
    SI.  Callers operating in display units (mm, MPa, MicroSEC, …)
    convert at the boundary — see ``calculator_builder`` for the
    canonical round-trip pattern.

    **Uncertainty propagation is internalised.**  Constructor
    converts every absolute uncertainty to relative form once and
    propagates via standard RSS through every output formula.  The
    propagated relative uncertainties surface as scalar
    ``relative_uncertainty_*`` keys on the result dict — callers
    feed them straight into the metrics layer (no double
    propagation).

    **Voltage-input mode** (``use_voltage_input=True``) requires
    both ``incident_reflected_gauge_params`` and
    ``transmitted_gauge_params`` with all four keys
    ``gauge_res`` / ``gauge_factor`` / ``cal_voltage`` /
    ``cal_resistance``.  Constructor raises ``ValueError`` if
    either dict is absent or partial.  When uncertainty dicts are
    also supplied, the gauge-conversion-factor relative uncertainty
    is included in every downstream RSS chain.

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
        specimen_area: float | None = None,
        specimen_height: float | None = None,
        strain_scale_factor: float = 1e4,
        use_voltage_input: bool = False,
        incident_reflected_gauge_params: dict | None = None,
        transmitted_gauge_params: dict | None = None,
        incident_reflected_gauge_uncertainties: dict | None = None,
        transmitted_gauge_uncertainties: dict | None = None,
        bar_area_uncertainty: float = 0.0,
        bar_elastic_modulus_uncertainty: float = 0.0,
        bar_wave_speed_uncertainty: float = 0.0,
        specimen_area_uncertainty: float = 0.0,
        specimen_height_uncertainty: float = 0.0,
        specimen_density: float | None = None,
        specimen_specific_heat: float | None = None,
        taylor_quinney_coefficient: float = TAYLOR_QUINNEY_BETA,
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
        self.area_ratio = (self.bar_area / self.specimen_area) if specimen_area else None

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
        params: dict | None,
        uncertainties: dict | None,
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
        reflected: np.ndarray | None,
        time_vector: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Calculate stress-strain curves from aligned pulses.

        For standard specimen tests (reflected is not None), computes 1-wave
        and 3-wave analysis simultaneously with all derived quantities.

        For elastic bar-to-bar tests (reflected is None), computes only
        bar-level quantities: bar force, bar displacement, output face
        velocity, and transmission coefficient.

        Parameters
        ----------
        incident : np.ndarray
            Incident pulse (voltage if use_voltage_input=True, else strain).
        transmitted : np.ndarray
            Transmitted pulse (voltage if use_voltage_input=True, else strain).
        reflected : np.ndarray or None
            Reflected pulse. Pass None for elastic bar-to-bar tests.
        time_vector : np.ndarray
            Time axis (ms), same length as pulses.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing calculated series.  Keys present
            depend on whether the reflected pulse and specimen
            dimensions are available — see Notes for the conditional
            output groups.

        Raises
        ------
        ValueError
            When the inputs do not all share ``len(time_vector)``,
            or when ``use_voltage_input=True`` but a required gauge
            parameter dict is missing.

        Notes
        -----
        **Output groups.**  Bar-level quantities
        (``bar_displacement_1w``, ``bar_force_1w``,
        ``particle_velocity_1w``, ``output_face_velocity``,
        ``gauge_conversion_rel_uncertainty``,
        ``relative_uncertainty_velocity``) are always produced.
        When ``reflected`` is None and no specimen dimensions were
        supplied, the result contains only those fields plus the
        normalised input pulses — and, for elastic bar-on-bar
        calibration tests, the scalar ``transmission_coefficient``
        (broadcast to a constant-valued array for plotting).
        Specimen-dependent quantities (1-wave + 3-wave stress /
        strain / strain rate / true-* variants, face velocities,
        SED, power density, work-hardening rate, instantaneous
        geometry, total absorbed energy) plus the
        ``relative_uncertainty_{stress, strain, strain_rate,
        true_stress, true_strain, true_strain_rate, sed,
        power_density, whr, length, area, total_energy}`` scalars
        require both the reflected pulse and specimen dimensions.
        Tier-2 thermal quantities (``specific_energy_absorption_*``,
        ``adiabatic_temp_rise_*``) additionally require
        ``specimen_density`` and (for the temperature rise)
        ``specimen_specific_heat``.

        **Sign convention.**  Every output array is wrapped in
        ``np.abs`` — the calculator surfaces magnitudes regardless
        of the input compressive vs. tensile sign.  True quantities
        use the compressive forms (``-ln(1 - ε)`` / ``σ * (1 - ε)``)
        on the magnitude.

        **Time integration.**  The first sample of every cumulative
        integral (``bar_displacement_*``, ``strain_*``, ``sed_*``,
        ``total_absorbed_energy_*``) is anchored at zero via
        ``cumulative_trapezoid(..., initial=0)``.

        **Uncertainty.**  Relative uncertainties propagate through
        the RSS chains documented per scalar in the Returns dict
        (``relative_uncertainty_stress`` includes
        ``E_bar / A_bar / A_spec / gauge`` terms;
        ``relative_uncertainty_strain`` includes ``c / L / gauge``
        terms; true-quantity scalars add an extra term scaling
        with ``ε / (1 - ε)`` to capture the engineering→true
        Jacobian's amplification near large strains).
        """
        has_reflected = reflected is not None
        has_specimen = (self.specimen_area is not None
                        and self.specimen_height is not None)

        # Validate inputs
        N = len(time_vector)
        if has_reflected:
            if not (len(incident) == len(transmitted) == len(reflected) == N):
                msg = (
                    f"All inputs must have same length. Got: "
                    f"time={N}, incident={len(incident)}, "
                    f"transmitted={len(transmitted)}, reflected={len(reflected)}"
                )
                logger.error(msg)
                raise ValueError(msg)
        else:
            if not (len(incident) == len(transmitted) == N):
                msg = (
                    f"All inputs must have same length. Got: "
                    f"time={N}, incident={len(incident)}, "
                    f"transmitted={len(transmitted)}"
                )
                logger.error(msg)
                raise ValueError(msg)

        # Convert voltage to strain if needed
        if self.use_voltage_input:
            incident = self.voltage_to_strain(incident, self.incident_reflected_gauge_params)
            transmitted = self.voltage_to_strain(transmitted, self.transmitted_gauge_params)
            if has_reflected:
                reflected = self.voltage_to_strain(reflected, self.incident_reflected_gauge_params)

        # Convert to dimensionless strain
        incident_norm = incident / self.strain_scale_factor
        transmitted_norm = transmitted / self.strain_scale_factor
        reflected_norm = (reflected / self.strain_scale_factor) if has_reflected else None

        # Common parameters
        c = self.bar_wave_speed
        E_bar = self.bar_elastic_modulus
        A_bar = self.bar_area

        # ===== BAR-LEVEL QUANTITIES (always computable) =====
        # Every formula is delegated to a per-method helper so calculate()
        # and calculate_enriched() share a single source of truth.  Helpers
        # internalise np.abs / sign convention; this method just orchestrates
        # the call sequence and assembles the result dict.
        dt = time_vector[1] - time_vector[0] if len(time_vector) > 1 else 1e-6

        results = {
            'time': time_vector,
            'incident': incident_norm,
            'transmitted': transmitted_norm,
            'particle_velocity_1w': self.particle_velocity_1w(transmitted_norm),
            'bar_displacement_1w': self.bar_displacement_1w(transmitted_norm, dt=dt),
            'bar_force_1w': self.bar_force_1w(transmitted_norm),
            'output_face_velocity': self.output_face_velocity(transmitted_norm),
        }

        # Elastic-specific: transmission coefficient (scalar stored as array)
        if not has_reflected:
            peak_inc = np.max(np.abs(incident_norm))
            peak_trs = np.max(np.abs(transmitted_norm))
            tc = peak_trs / peak_inc if peak_inc > 0 else 0.0
            results['transmission_coefficient'] = np.full_like(time_vector, tc)

        # Bar-level uncertainty (always available)
        gauge_rel = max(self._inc_gauge_rel_unc, self._trs_gauge_rel_unc)
        E_rel = self._bar_E_rel
        Abar_rel = self._bar_area_rel
        c_rel = self._bar_c_rel
        results['gauge_conversion_rel_uncertainty'] = gauge_rel
        results['relative_uncertainty_velocity'] = math.sqrt(c_rel**2 + gauge_rel**2)

        # ===== SPECIMEN + REFLECTED DEPENDENT QUANTITIES =====
        if not has_reflected or not has_specimen:
            return results

        # From here on: full specimen test with all 3 pulses
        L = self.specimen_height
        A_spec = self.specimen_area

        results['reflected'] = reflected_norm

        # ===== 1-WAVE ANALYSIS (engineering then true) =====
        strain_rate_1w = self.strain_rate_1w(reflected_norm)
        strain_1w = self.strain_1w(reflected_norm, time_vector)
        stress_1w = self.stress_1w(transmitted_norm)
        true_strain_1w = self.true_strain_1w(strain_1w)
        true_stress_1w = self.true_stress_1w(stress_1w, strain_1w)
        true_strain_rate_1w = self.true_strain_rate_1w(strain_rate_1w, strain_1w)

        # ===== 3-WAVE ANALYSIS =====
        particle_velocity_3w = self.particle_velocity_3w(incident_norm, reflected_norm)
        bar_displacement_3w = self.bar_displacement_3w(incident_norm, reflected_norm, dt=dt)
        bar_force_3w = self.bar_force_3w(incident_norm, reflected_norm)
        strain_rate_3w = self.strain_rate_3w(incident_norm, reflected_norm, transmitted_norm)
        strain_3w = self.strain_3w(incident_norm, reflected_norm, transmitted_norm, time_vector)
        stress_3w = self.stress_3w(incident_norm, reflected_norm)
        true_strain_3w = self.true_strain_3w(strain_3w)
        true_stress_3w = self.true_stress_3w(stress_3w, strain_3w)
        true_strain_rate_3w = self.true_strain_rate_3w(strain_rate_3w, strain_3w)

        # ===== FACE VELOCITIES (m/s) =====
        input_face_vel = self.input_face_velocity(incident_norm, reflected_norm)
        deformation_vel = self.deformation_velocity(incident_norm, reflected_norm, transmitted_norm)

        # ===== DERIVED QUANTITIES =====
        sed_1w = self.strain_energy_density(true_stress_1w, true_strain_1w)
        sed_3w = self.strain_energy_density(true_stress_3w, true_strain_3w)
        power_density_1w = self.power_density(true_stress_1w, true_strain_rate_1w)
        power_density_3w = self.power_density(true_stress_3w, true_strain_rate_3w)
        whr_1w = self.work_hardening_rate(true_stress_1w, true_strain_1w)
        whr_3w = self.work_hardening_rate(true_stress_3w, true_strain_3w)
        inst_length_1w = self.instantaneous_length(strain_1w)
        inst_length_3w = self.instantaneous_length(strain_3w)
        inst_area_1w = self.instantaneous_area(strain_1w)
        inst_area_3w = self.instantaneous_area(strain_3w)
        total_energy_1w = self.total_absorbed_energy(sed_1w)
        total_energy_3w = self.total_absorbed_energy(sed_3w)

        # Add all specimen-test results.  Helpers already returned magnitudes
        # (np.abs applied internally), so no further wrapping is required here.
        results.update({
            'strain_rate_1w': strain_rate_1w,
            'strain_1w': strain_1w,
            'stress_1w': stress_1w,
            'true_strain_rate_1w': true_strain_rate_1w,
            'true_strain_1w': true_strain_1w,
            'true_stress_1w': true_stress_1w,
            'particle_velocity_3w': particle_velocity_3w,
            'bar_displacement_3w': bar_displacement_3w,
            'bar_force_3w': bar_force_3w,
            'strain_rate_3w': strain_rate_3w,
            'strain_3w': strain_3w,
            'stress_3w': stress_3w,
            'true_strain_rate_3w': true_strain_rate_3w,
            'true_strain_3w': true_strain_3w,
            'true_stress_3w': true_stress_3w,
            'input_face_velocity': input_face_vel,
            'deformation_velocity': deformation_vel,
            'strain_energy_density_1w': sed_1w,
            'strain_energy_density_3w': sed_3w,
            'power_density_1w': power_density_1w,
            'power_density_3w': power_density_3w,
            'work_hardening_rate_1w': whr_1w,
            'work_hardening_rate_3w': whr_3w,
            'instantaneous_length_1w': inst_length_1w,
            'instantaneous_length_3w': inst_length_3w,
            'instantaneous_area_1w': inst_area_1w,
            'instantaneous_area_3w': inst_area_3w,
            'total_absorbed_energy_1w': total_energy_1w,
            'total_absorbed_energy_3w': total_energy_3w,
        })

        # Tier 2: conditional on material properties (helpers raise on missing)
        if self.specimen_density is not None:
            results['specific_energy_absorption_1w'] = self.specific_energy_absorption(sed_1w)
            results['specific_energy_absorption_3w'] = self.specific_energy_absorption(sed_3w)
            if self.specimen_specific_heat is not None:
                results['adiabatic_temp_rise_1w'] = self.adiabatic_temp_rise(sed_1w)
                results['adiabatic_temp_rise_3w'] = self.adiabatic_temp_rise(sed_3w)

        # ===================================================================
        # Propagated uncertainty scalars (dimensionless relative std unc)
        # ===================================================================
        Aspec_rel = self._spec_area_rel
        L_rel = self._spec_height_rel

        u_stress = math.sqrt(E_rel**2 + Abar_rel**2 + Aspec_rel**2 + gauge_rel**2)
        u_strain = math.sqrt(c_rel**2 + L_rel**2 + gauge_rel**2)
        u_strain_rate = math.sqrt(c_rel**2 + L_rel**2 + gauge_rel**2)

        results['relative_uncertainty_stress'] = u_stress
        results['relative_uncertainty_strain'] = u_strain
        results['relative_uncertainty_strain_rate'] = u_strain_rate

        peak_eng_1w = float(np.max(np.abs(strain_1w))) if np.any(strain_1w) else 0.0
        peak_eng_3w = float(np.max(np.abs(strain_3w))) if np.any(strain_3w) else 0.0
        peak_eng = max(peak_eng_1w, peak_eng_3w)
        if peak_eng > 0 and peak_eng < 1:
            strain_correction = (peak_eng / (1 - peak_eng)) ** 2 * u_strain ** 2
        else:
            strain_correction = 0.0
        u_true_stress = math.sqrt(u_stress**2 + strain_correction)
        results['relative_uncertainty_true_stress'] = u_true_stress

        peak_true_1w = float(np.max(np.abs(true_strain_1w))) if np.any(true_strain_1w) else 0.0
        peak_true_3w = float(np.max(np.abs(true_strain_3w))) if np.any(true_strain_3w) else 0.0
        peak_true = max(peak_true_1w, peak_true_3w)
        if peak_eng > 0 and peak_eng < 1 and peak_true > 0:
            u_true_strain = (peak_eng * u_strain) / ((1 - peak_eng) * peak_true)
        else:
            u_true_strain = u_strain
        results['relative_uncertainty_true_strain'] = u_true_strain

        if peak_eng > 0 and peak_eng < 1:
            u_true_strain_rate = math.sqrt(
                u_strain_rate**2 + (peak_eng / (1 - peak_eng))**2 * u_strain**2
            )
        else:
            u_true_strain_rate = u_strain_rate
        results['relative_uncertainty_true_strain_rate'] = u_true_strain_rate

        u_sed = math.sqrt(u_true_stress**2 + u_true_strain**2)
        results['relative_uncertainty_sed'] = u_sed
        results['relative_uncertainty_power_density'] = math.sqrt(
            u_true_stress**2 + u_true_strain_rate**2
        )
        results['relative_uncertainty_whr'] = math.sqrt(u_true_stress**2 + u_true_strain**2)
        results['relative_uncertainty_length'] = math.sqrt(L_rel**2 + u_strain**2)
        results['relative_uncertainty_area'] = math.sqrt(Aspec_rel**2 + u_strain**2)
        results['relative_uncertainty_total_energy'] = math.sqrt(
            u_sed**2 + Aspec_rel**2 + L_rel**2
        )

        if self.specimen_density is not None:
            u_density = self._density_rel
            results['relative_uncertainty_sea'] = math.sqrt(u_sed**2 + u_density**2)
            if self.specimen_specific_heat is not None:
                u_cp = self._cp_rel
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

    def particle_velocity_1w(self, transmitted_norm: np.ndarray) -> np.ndarray:
        """Particle velocity at output bar face (1-wave). SI unit: m/s."""
        return np.abs(self.bar_wave_speed * transmitted_norm)

    def bar_displacement_1w(self, transmitted_norm: np.ndarray, dt: float = 1e-6) -> np.ndarray:
        """Bar displacement at output face via time integration (1-wave). SI unit: m."""
        return np.abs(self.bar_wave_speed * cumulative_trapezoid(transmitted_norm, dx=dt, initial=0))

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

    def particle_velocity_3w(self, incident_norm: np.ndarray, reflected_norm: np.ndarray) -> np.ndarray:
        """Particle velocity at input bar face (3-wave). SI unit: m/s."""
        return np.abs(self.bar_wave_speed * (incident_norm + reflected_norm))

    def bar_displacement_3w(self, incident_norm: np.ndarray, reflected_norm: np.ndarray, dt: float = 1e-6) -> np.ndarray:
        """Bar displacement at input face via time integration (3-wave). SI unit: m."""
        return np.abs(self.bar_wave_speed * cumulative_trapezoid(
            incident_norm + reflected_norm, dx=dt, initial=0
        ))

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

    # Per-key provenance rules consumed by :meth:`calculate_enriched`.
    # Each entry is ``(kind, sources)``:
    #   ``kind == 'pulse'``       — sources are raw windowed-pulse names
    #                               ('time' / 'incident' / 'transmitted' /
    #                               'reflected') resolved to the
    #                               ``*_uri`` arguments.
    #   ``kind == 'intermediate'`` — sources are sibling output keys whose
    #                               URIs are constructed from ``test_id``
    #                               (``f'dyn:{test_id}_{source}'``).
    # Scalar outputs (relative_uncertainty_*, gauge_conversion_rel_uncertainty)
    # are skipped — the enrichment pass produces one entry per array series.
    _PROVENANCE_RULES: dict[str, tuple[str, list[str]]] = {
        # Raw windowed pulses (passthroughs)
        'time':                   ('pulse', ['time']),
        'incident':               ('pulse', ['incident']),
        'transmitted':            ('pulse', ['transmitted']),
        'reflected':              ('pulse', ['reflected']),
        # Bar-level (always computable)
        'particle_velocity_1w':   ('pulse', ['transmitted']),
        'bar_displacement_1w':    ('pulse', ['transmitted']),
        'bar_force_1w':           ('pulse', ['transmitted']),
        'output_face_velocity':   ('pulse', ['transmitted']),
        # Elastic-only
        'transmission_coefficient': ('pulse', ['incident', 'transmitted']),
        # 1-wave engineering
        'strain_rate_1w':         ('pulse', ['reflected']),
        'strain_1w':              ('pulse', ['reflected']),
        'stress_1w':              ('pulse', ['transmitted']),
        # 3-wave engineering
        'particle_velocity_3w':   ('pulse', ['incident', 'reflected']),
        'bar_displacement_3w':    ('pulse', ['incident', 'reflected']),
        'bar_force_3w':           ('pulse', ['incident', 'reflected']),
        'strain_rate_3w':         ('pulse', ['incident', 'reflected', 'transmitted']),
        'strain_3w':              ('pulse', ['incident', 'reflected', 'transmitted']),
        'stress_3w':              ('pulse', ['incident', 'reflected']),
        # Face velocities
        'input_face_velocity':    ('pulse', ['incident', 'reflected']),
        'deformation_velocity':   ('pulse', ['incident', 'reflected', 'transmitted']),
        # True quantities (depend on engineering counterparts)
        'true_strain_1w':         ('intermediate', ['strain_1w']),
        'true_stress_1w':         ('intermediate', ['stress_1w', 'strain_1w']),
        'true_strain_rate_1w':    ('intermediate', ['strain_rate_1w']),
        'true_strain_3w':         ('intermediate', ['strain_3w']),
        'true_stress_3w':         ('intermediate', ['stress_3w', 'strain_3w']),
        'true_strain_rate_3w':    ('intermediate', ['strain_rate_3w']),
        # Strain energy density (true σ × true ε integral)
        'strain_energy_density_1w': ('intermediate', ['true_stress_1w', 'true_strain_1w']),
        'strain_energy_density_3w': ('intermediate', ['true_stress_3w', 'true_strain_3w']),
        # Power density (true σ × true rate)
        'power_density_1w':       ('intermediate', ['true_stress_1w', 'true_strain_rate_1w']),
        'power_density_3w':       ('intermediate', ['true_stress_3w', 'true_strain_rate_3w']),
        # Work-hardening rate (∂σ_true / ∂ε_true)
        'work_hardening_rate_1w': ('intermediate', ['true_stress_1w', 'true_strain_1w']),
        'work_hardening_rate_3w': ('intermediate', ['true_stress_3w', 'true_strain_3w']),
        # Geometry (depend on engineering strain magnitude)
        'instantaneous_length_1w':('intermediate', ['strain_1w']),
        'instantaneous_length_3w':('intermediate', ['strain_3w']),
        'instantaneous_area_1w':  ('intermediate', ['strain_1w']),
        'instantaneous_area_3w':  ('intermediate', ['strain_3w']),
        # Total absorbed energy (SED × specimen volume)
        'total_absorbed_energy_1w':('intermediate', ['strain_energy_density_1w']),
        'total_absorbed_energy_3w':('intermediate', ['strain_energy_density_3w']),
        # Tier-2 thermal
        'specific_energy_absorption_1w': ('intermediate', ['strain_energy_density_1w']),
        'specific_energy_absorption_3w': ('intermediate', ['strain_energy_density_3w']),
        'adiabatic_temp_rise_1w':        ('intermediate', ['strain_energy_density_1w']),
        'adiabatic_temp_rise_3w':        ('intermediate', ['strain_energy_density_3w']),
    }

    def calculate_enriched(
        self,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray | None,
        time_vector: np.ndarray,
        incident_uri: str = None,
        transmitted_uri: str = None,
        reflected_uri: str = None,
        time_uri: str = None,
        test_id: str = None,
    ) -> dict[str, dict]:
        """Calculate all series with per-series ontology metadata + provenance.

        Wraps :meth:`calculate` (so the formulas come from the
        per-method helpers — single source of truth shared with the
        notebook-friendly path) and walks the result dict to add
        ``series_type`` / ``unit`` / ``quantity_kind`` /
        ``analysis_method`` / ``legend_name`` / ``class_uri`` from
        :attr:`SERIES_METADATA` plus a ``derived_from`` list resolved
        through :attr:`_PROVENANCE_RULES`.

        Scalar entries from :meth:`calculate` (``relative_uncertainty_*``,
        ``gauge_conversion_rel_uncertainty``) are skipped — enrichment
        is a per-series concern, and those scalars surface separately
        on the calculator's primary result if the caller needs them
        (typically by also calling :meth:`calculate` directly).

        Parameters
        ----------
        incident, transmitted : np.ndarray
            Input pulse arrays (voltage if ``use_voltage_input=True``,
            else strain).
        reflected : np.ndarray or None
            Reflected pulse.  Pass ``None`` for elastic bar-on-bar
            tests; only bar-level quantities are produced.
        time_vector : np.ndarray
            Time axis (SI seconds).
        incident_uri, transmitted_uri, reflected_uri, time_uri : str, optional
            URIs of windowed input series for ``derived_from``
            provenance.  When omitted, those entries' ``derived_from``
            lists drop the missing source.
        test_id : str, optional
            Test ID prefix for intermediate-series URI construction
            (``f'dyn:{test_id}_{source}'``).  When omitted,
            intermediate-source ``derived_from`` lists are empty.

        Returns
        -------
        dict[str, dict]
            Per-series metadata dicts:
            ``{key: {'data': np.ndarray, 'series_type': str,
            'unit': str, 'quantity_kind': str, 'analysis_method': str,
            'legend_name': str, 'derived_from': list[str],
            'class_uri': str}}``.

        Notes
        -----
        Provenance comes from :attr:`_PROVENANCE_RULES`, a class-level
        dict mapping every output key to its source kind
        (``'pulse'`` for raw windowed inputs; ``'intermediate'`` for
        sibling output series).  Adding a new derived series requires
        appending one line to that dict in addition to the helper
        method itself — no orchestration changes needed here.

        Series types (``series_type``, ``unit``, etc.) come from
        :attr:`dynamat.mechanical.shpb.io.series_config.SERIES_METADATA`,
        which itself is loaded lazily from the ontology.  Keys present
        in the calculator output but absent from ``SERIES_METADATA``
        are still emitted with metadata fields set to ``None`` —
        downstream consumers must handle missing annotations.
        """
        from ..io.series_config import SERIES_METADATA

        # Single source of truth for formulas — every numeric output
        # comes from calculate() which orchestrates the per-method helpers.
        base_results = self.calculate(incident, transmitted, reflected, time_vector)

        # Lookup tables for derived_from URI resolution.
        pulse_uris: dict[str, str | None] = {
            'time': time_uri,
            'incident': incident_uri,
            'transmitted': transmitted_uri,
            'reflected': reflected_uri,
        }
        intermediate_uri = (
            (lambda name: f"dyn:{test_id}_{name}") if test_id else (lambda name: None)
        )

        enriched: dict[str, dict] = {}
        for key, data in base_results.items():
            # Skip scalar fields (relative_uncertainty_*, gauge_conversion_rel_uncertainty).
            if not hasattr(data, '__len__'):
                continue

            rule = self._PROVENANCE_RULES.get(key)
            if rule is None:
                # Unknown output key — skip silently rather than crash.
                # Adding it to _PROVENANCE_RULES is the explicit fix.
                continue

            kind, sources = rule
            if kind == 'pulse':
                derived_from = [pulse_uris.get(s) for s in sources]
            else:  # 'intermediate'
                derived_from = [intermediate_uri(s) for s in sources]
            derived_from = [u for u in derived_from if u]

            meta = SERIES_METADATA.get(key, {})
            enriched[key] = {
                'data': data,
                'series_type': meta.get('series_type'),
                'unit': meta.get('unit'),
                'quantity_kind': meta.get('quantity_kind'),
                'analysis_method': meta.get('analysis_method'),
                'legend_name': meta.get('legend_name'),
                'derived_from': derived_from,
                'class_uri': meta.get(
                    'class_uri', 'https://dynamat.utep.edu/ontology#ProcessedData'
                ),
            }

        return enriched

    def voltage_to_strain(
        self, voltage_array: np.ndarray, gauge_params: dict
    ) -> np.ndarray:
        """Convert strain-gauge voltage measurements to dimensionless strain.

        Parameters
        ----------
        voltage_array : np.ndarray
            Voltage measurements from the strain gauge, in volts.
        gauge_params : dict
            Gauge calibration parameters with the four keys
            ``'gauge_res'`` (ohms), ``'gauge_factor'`` (dimensionless),
            ``'cal_voltage'`` (volts), and ``'cal_resistance'`` (ohms).

        Returns
        -------
        np.ndarray
            Strain values (dimensionless), same shape as
            ``voltage_array``.

        Raises
        ------
        KeyError
            When ``gauge_params`` is missing one of the four
            required keys.  Constructor pre-validates the dicts
            it receives, so callers entering through
            :meth:`calculate` (with ``use_voltage_input=True``)
            never trigger this branch.

        Notes
        -----
        Conversion factor::

            C = Rg / (Vcal * GF * (Rg + Rcal))
            strain = voltage * C

        where ``Rg`` is gauge resistance, ``Vcal`` calibration
        voltage, ``GF`` gauge factor, and ``Rcal`` calibration-
        resistor resistance.  The conversion-factor relative
        uncertainty (when uncertainty inputs are supplied at
        construction) is computed once in
        :meth:`_compute_gauge_conversion_rel_uncertainty` and
        forwarded into the ``relative_uncertainty_*`` propagation
        chains in :meth:`calculate`.
        """
        gauge_res = gauge_params['gauge_res']
        gauge_factor = gauge_params['gauge_factor']
        cal_voltage = gauge_params['cal_voltage']
        cal_resistance = gauge_params['cal_resistance']

        conversion_factor = gauge_res / (cal_voltage * gauge_factor * (gauge_res + cal_resistance))
        strain = voltage_array * conversion_factor

        return strain

