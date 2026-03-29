"""MetricsBridge: Translates between MetricsResult and DQV form data for InstanceWriter.

Also provides extract_metrics_inputs() to gather evaluate_all() kwargs from analysis state.
"""

import logging
from typing import Any

from .dataclasses import MetricsResult

logger = logging.getLogger(__name__)

DQV = "http://www.w3.org/ns/dqv#"
DYN = "https://dynamat.utep.edu/ontology#"


def _identity(value, *_args, **_kwargs):
    """Passthrough fallback when no converter is available."""
    return value


def metrics_result_to_form_data(result: MetricsResult, test_uri: str) -> dict[str, Any]:
    """Convert MetricsResult to DQV form_data dict for InstanceWriter.

    Returns a dict keyed by full URI strings, with DQV BNode pattern dicts
    as values for hasQualityMeasurement and hasQualityAnnotation.
    """
    form_data = {}

    # Card-level flat metadata
    form_data[f"{DYN}hasCriticalFailure"] = result.critical_failure
    form_data[f"{DYN}hasStagesCompleted"] = result.evaluation_stages_completed
    if result.science_window:
        form_data[f"{DYN}hasScienceWindowStart"] = result.science_window.start_idx
        form_data[f"{DYN}hasScienceWindowEnd"] = result.science_window.end_idx

    # DQV QualityMeasurement BNodes — one per non-skipped metric
    measurements = []
    for name, metric in result.metrics.items():
        if metric.skipped:
            continue
        m = {
            'pattern': 'quality_measurement',
            'metric': f"dyn:Metric_{name}",
            'value': metric.value,
            'computed_on': test_uri,
        }
        if metric.unit:
            m['unit'] = metric.unit
        if metric.uncertainty is not None:
            m['uncertainty'] = metric.uncertainty
        # Add window context for science-window metrics (Stage 4)
        if metric.stage == 4:
            m['window'] = "15-85% pulse duration"
        measurements.append(m)
    form_data[f"{DQV}hasQualityMeasurement"] = measurements

    # DQV QualityAnnotation BNodes — one per fitness/diagnostic annotation
    annotations = []
    for ann in result.fitness_annotations + result.diagnostic_annotations:
        annotations.append({
            'pattern': 'quality_annotation',
            'target': test_uri,
            'body': f"dyn:{ann}",
            'motivation': 'dqv:qualityAssessment',
        })
    form_data[f"{DQV}hasQualityAnnotation"] = annotations

    return form_data


def extract_metrics_inputs(state, ontology_manager=None) -> dict:
    """Extract all inputs needed by evaluate_all() from SHPBAnalysisState.

    Uses: state.equipment_properties, state.specimen_data,
          state.calculation_results, state.pulse_windows,
          state.aligned_pulses, state.tapered_pulses, etc.

    All scalar values are converted to SI at this boundary using
    QUDTConverter + PropertyUnitResolver. Calculator results are
    already in SI (Pa, m, 1/s, N) from StressStrainCalculator.

    Returns:
        kwargs dict for evaluate_all() — all values in SI units.
    """
    from dynamat.ontology.query.quantity_helpers import extract_numeric_value

    # Set up SI converter from ontology-defined property units
    _to_si = _identity  # fallback: pass through unchanged
    _arr_to_si = _identity
    if ontology_manager:
        try:
            from dynamat.ontology.qudt import QUDTConverter, PropertyUnitResolver
            _converter = QUDTConverter(ontology_manager.qudt_manager)
            _resolver = PropertyUnitResolver(ontology_manager.graph, _converter)
            _to_si = _resolver.property_value_to_si
            _arr_to_si = _resolver.property_array_to_si
        except Exception:
            pass  # graceful fallback if QUDT not loaded

    equipment = state.equipment_properties or {}
    specimen = state.specimen_data or {}

    # Bar properties (from incident bar — primary bar for calculations)
    # Converted to SI via PropertyUnitResolver reading dyn:hasUnit from ontology
    inc_bar = equipment.get('incident_bar', {})
    striker = equipment.get('striker_bar', {})
    inc_gauge = equipment.get('incident_gauge', {})

    bar_wave_speed = _to_si(inc_bar.get('wave_speed', 0.0) or 0.0, 'dyn:hasWaveSpeed')
    bar_elastic_modulus = _to_si(inc_bar.get('elastic_modulus', 0.0) or 0.0, 'dyn:hasElasticModulus')
    bar_diameter = _to_si(inc_bar.get('diameter', 0.0) or 0.0, 'dyn:hasOriginalDiameter')
    bar_area = _to_si(inc_bar.get('cross_section', 0.0) or 0.0, 'dyn:hasOriginalCrossSection')
    striker_length = _to_si(striker.get('length', 0.0) or 0.0, 'dyn:hasOriginalLength')
    gauge_to_specimen = _to_si(
        inc_gauge.get('distance_from_specimen', 0.0) or 0.0,
        'dyn:hasDistanceFromSpecimen'
    )

    # DAQ metadata from runtime user input (not stored on gauge individual)
    daq = getattr(state, 'daq_config', None) or {}
    inc_daq = daq.get('incident', {})
    adc_full_scale = extract_numeric_value(inc_daq.get('adc_full_scale'))
    adc_bits_raw = inc_daq.get('adc_bits')
    adc_bits = int(adc_bits_raw) if adc_bits_raw is not None else None

    # Bar density: SPARQL lookup via bar material_uri → SI (kg/m³)
    bar_density_raw = _lookup_bar_density(inc_bar.get('material_uri'), ontology_manager)
    bar_density = _to_si(bar_density_raw, 'dyn:hasDensity')

    # Gauge-to-free-end: derived from incident bar length - gauge distance (both already SI)
    inc_bar_length = _to_si(inc_bar.get('length') or 0.0, 'dyn:hasOriginalLength')
    gauge_to_free_end = None
    if inc_bar_length and gauge_to_specimen:
        gauge_to_free_end = inc_bar_length - gauge_to_specimen

    # Specimen properties → SI
    specimen_length = _to_si(
        extract_numeric_value(specimen.get(f'{DYN}hasOriginalHeight')) or 0.0,
        'dyn:hasOriginalHeight'
    )
    specimen_diameter = _to_si(
        extract_numeric_value(specimen.get(f'{DYN}hasOriginalDiameter')) or 0.0,
        'dyn:hasOriginalDiameter'
    )
    specimen_area = _to_si(
        extract_numeric_value(specimen.get(f'{DYN}hasOriginalCrossSection')) or 0.0,
        'dyn:hasOriginalCrossSection'
    )

    # Specimen material properties via SPARQL lookup → convert to SI
    material_uri = specimen.get(f'{DYN}hasMaterial')
    mat_props = _lookup_material_properties(material_uri, ontology_manager)
    specimen_density = _to_si(mat_props['density'], 'dyn:hasDensity')
    specimen_wave_speed = _to_si(mat_props['wave_speed'], 'dyn:hasWaveSpeed')
    specimen_elastic_modulus = _to_si(mat_props['elastic_modulus'], 'dyn:hasElasticModulus')
    specimen_poissons_ratio = mat_props['poissons_ratio']  # dimensionless
    specimen_specific_heat = _to_si(mat_props['specific_heat'], 'dyn:hasSpecificHeatCapacity')

    # Calculation results are stored in series display units (MegaPA, MilliM, etc.)
    # Convert array results to SI for metrics computations
    results_raw = state.calculation_results or {}

    def _result_to_si(key):
        """Convert a result array from its series display unit to SI."""
        arr = results_raw.get(key)
        if arr is None:
            return None
        try:
            from dynamat.mechanical.shpb.io.series_config import get_series_metadata
            meta = get_series_metadata().get(key)
            if meta and meta.get('unit') and hasattr(arr, '__len__') and _arr_to_si is not _identity:
                from dynamat.ontology.qudt import QUDTConverter
                return _converter.array_to_si(arr, meta['unit'])
        except Exception:
            pass
        return arr

    # Pulse strains (dimensionless — no conversion needed)
    aligned_incident = results_raw.get('incident_windowed')
    aligned_reflected = results_raw.get('reflected_windowed')
    aligned_transmitted = results_raw.get('transmitted_windowed')
    # Stress, strain, strain rate, force → convert to SI for metrics
    stress_1w = _result_to_si('stress_1w')
    stress_3w = _result_to_si('stress_3w')
    strain_1w = results_raw.get('strain_1w')   # dimensionless
    strain_3w = results_raw.get('strain_3w')   # dimensionless
    strain_rate_1w = results_raw.get('strain_rate_1w')  # already 1/s
    strain_rate_3w = results_raw.get('strain_rate_3w')  # already 1/s
    bar_force_1w = results_raw.get('bar_force_1w')  # already N
    bar_force_3w = results_raw.get('bar_force_3w')  # already N
    time = _result_to_si('time_windowed')
    if time is None:
        time = state.time_vector

    # Raw signals for Stage 0-1
    raw_signals = {}
    if state.raw_df is not None:
        for sig_type in ['incident', 'transmitted', 'reflected']:
            arr = state.get_raw_signal(sig_type)
            if arr is not None:
                raw_signals[sig_type] = arr
        # Reflected pulse shares the incident bar gauge channel — if no
        # separate reflected column exists, reuse the incident raw signal
        # so FSR_ref / SCD can assess the same physical channel.
        if 'reflected' not in raw_signals and 'incident' in raw_signals:
            raw_signals['reflected'] = raw_signals['incident']

    # Pulse boundaries: front index (t=0) + pulse duration from equipment
    pulse_start_idx = 0
    pulse_end_idx = len(stress_1w) if stress_1w is not None else 0

    alignment_data = getattr(state, 'alignment_form_data', None) or {}
    front_idx = alignment_data.get(f'{DYN}hasFrontIndex')
    pulse_chars = getattr(state, 'pulse_characteristics', None) or {}
    pulse_points = pulse_chars.get('pulse_points')

    if front_idx is not None and pulse_points is not None:
        pulse_start_idx = int(front_idx)
        pulse_end_idx = pulse_start_idx + int(pulse_points)
        if stress_1w is not None:
            pulse_end_idx = min(pulse_end_idx, len(stress_1w))

    # Post-test dimensions → SI (may be None)
    final_length_raw = extract_numeric_value(specimen.get(f'{DYN}hasFinalHeight'))
    final_diameter_raw = extract_numeric_value(specimen.get(f'{DYN}hasFinalDiameter'))
    final_length = _to_si(final_length_raw, 'dyn:hasFinalHeight') if final_length_raw else None
    final_diameter = _to_si(final_diameter_raw, 'dyn:hasFinalDiameter') if final_diameter_raw else None

    # Uncertainty extraction
    def _get_unc(key):
        val = specimen.get(key)
        if isinstance(val, dict):
            return val.get('uncertainty')
        return None

    # Propagated relative uncertainties from StressStrainCalculator.
    # These scalars already include bar E, bar c, bar A, specimen A/L,
    # and gauge conversion terms — no RSS derivation needed downstream.
    stress_rel_unc = results_raw.get('relative_uncertainty_stress', 0.0) or 0.0
    strain_rel_unc = results_raw.get('relative_uncertainty_strain', 0.0) or 0.0
    strain_rate_rel_unc = results_raw.get('relative_uncertainty_strain_rate', 0.0) or 0.0
    velocity_rel_unc = results_raw.get('relative_uncertainty_velocity', 0.0) or 0.0
    sed_rel_unc = results_raw.get('relative_uncertainty_sed', 0.0) or 0.0
    power_density_rel_unc = results_raw.get('relative_uncertainty_power_density', 0.0) or 0.0
    whr_rel_unc = results_raw.get('relative_uncertainty_whr', 0.0) or 0.0
    temp_rise_rel_unc = results_raw.get('relative_uncertainty_temp_rise', 0.0) or 0.0

    import numpy as np

    # Convert sampling interval to SI (seconds) — stored in µs
    sampling_interval_si = _to_si(
        state.sampling_interval or 0.001, 'dyn:hasSamplingInterval'
    )

    # Convert absolute uncertainties to SI (same conversion as their values)
    specimen_length_unc = _get_unc(f'{DYN}hasOriginalHeight')
    if specimen_length_unc:
        specimen_length_unc = _to_si(specimen_length_unc, 'dyn:hasOriginalHeight')
    specimen_diameter_unc = _get_unc(f'{DYN}hasOriginalDiameter')
    if specimen_diameter_unc:
        specimen_diameter_unc = _to_si(specimen_diameter_unc, 'dyn:hasOriginalDiameter')
    final_length_unc = _get_unc(f'{DYN}hasFinalHeight')
    if final_length_unc:
        final_length_unc = _to_si(final_length_unc, 'dyn:hasFinalHeight')
    final_diameter_unc = _get_unc(f'{DYN}hasFinalDiameter')
    if final_diameter_unc:
        final_diameter_unc = _to_si(final_diameter_unc, 'dyn:hasFinalDiameter')

    return {
        'raw_signals': raw_signals,
        'time': time if time is not None else np.array([]),
        'sampling_interval': sampling_interval_si,
        'specimen_length': specimen_length,
        'specimen_diameter': specimen_diameter,
        'specimen_density': specimen_density,
        'specimen_wave_speed': specimen_wave_speed,
        'specimen_elastic_modulus': specimen_elastic_modulus,
        'specimen_poissons_ratio': specimen_poissons_ratio,
        'specimen_specific_heat': specimen_specific_heat,
        'bar_diameter': bar_diameter,
        'bar_wave_speed': bar_wave_speed,
        'bar_elastic_modulus': bar_elastic_modulus,
        'bar_density': bar_density,
        'bar_area': bar_area,
        'specimen_area': specimen_area,
        'striker_length': striker_length,
        'gauge_to_specimen': gauge_to_specimen,
        'gauge_to_free_end': gauge_to_free_end,
        'aligned_incident': aligned_incident if aligned_incident is not None else np.array([]),
        'aligned_reflected': aligned_reflected if aligned_reflected is not None else np.array([]),
        'aligned_transmitted': aligned_transmitted if aligned_transmitted is not None else np.array([]),
        'stress_1w': stress_1w if stress_1w is not None else np.array([]),
        'stress_3w': stress_3w if stress_3w is not None else np.array([]),
        'strain_1w': strain_1w if strain_1w is not None else np.array([]),
        'strain_3w': strain_3w if strain_3w is not None else np.array([]),
        'strain_rate_1w': strain_rate_1w if strain_rate_1w is not None else np.array([]),
        'strain_rate_3w': strain_rate_3w if strain_rate_3w is not None else np.array([]),
        'bar_force_1w': bar_force_1w if bar_force_1w is not None else np.array([]),
        'bar_force_3w': bar_force_3w if bar_force_3w is not None else np.array([]),
        'pulse_start_idx': pulse_start_idx,
        'pulse_end_idx': pulse_end_idx,
        'final_length': final_length,
        'final_diameter': final_diameter,
        'adc_full_scale': adc_full_scale,
        'adc_bits': adc_bits,
        'specimen_length_unc': specimen_length_unc,
        'specimen_diameter_unc': specimen_diameter_unc,
        'final_length_unc': final_length_unc,
        'final_diameter_unc': final_diameter_unc,
        'stress_rel_unc': stress_rel_unc,
        'strain_rel_unc': strain_rel_unc,
        'strain_rate_rel_unc': strain_rate_rel_unc,
        'velocity_rel_unc': velocity_rel_unc,
        'sed_rel_unc': sed_rel_unc,
        'power_density_rel_unc': power_density_rel_unc,
        'whr_rel_unc': whr_rel_unc,
        'temp_rise_rel_unc': temp_rise_rel_unc,
        # Derived-series arrays (from StressStrainCalculator)
        'sed_1w': _result_to_si('strain_energy_density_1w'),
        'sed_3w': _result_to_si('strain_energy_density_3w'),
        'power_density_1w': _result_to_si('power_density_1w'),
        'power_density_3w': _result_to_si('power_density_3w'),
        'whr_1w': _result_to_si('work_hardening_rate_1w'),
        'whr_3w': _result_to_si('work_hardening_rate_3w'),
        'output_face_velocity': results_raw.get('output_face_velocity'),
        'deformation_velocity': results_raw.get('deformation_velocity'),
        'striker_velocity': _extract_striker_velocity(state),
        'striker_velocity_unc': _extract_striker_velocity_unc(state),
    }


def _extract_striker_velocity(state) -> float | None:
    """Extract striker velocity (m/s) from equipment form data."""
    form = getattr(state, 'equipment_form_data', None) or {}
    val = form.get(f'{DYN}hasStrikerVelocity')
    if val is None:
        return None
    from dynamat.ontology.query.quantity_helpers import extract_numeric_value
    return extract_numeric_value(val)


def _extract_striker_velocity_unc(state) -> float | None:
    """Extract striker velocity uncertainty (m/s) from equipment form data."""
    form = getattr(state, 'equipment_form_data', None) or {}
    val = form.get(f'{DYN}hasStrikerVelocity')
    if val is None or not isinstance(val, dict):
        return None
    return val.get('uncertainty')


def _lookup_bar_density(material_uri: str | None, ontology_manager) -> float:
    """Look up bar density from material individual via SPARQL."""
    if not material_uri or not ontology_manager:
        # Fallback: C350 Maraging Steel (most common SHPB bar material)
        return 8.0825

    try:
        from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader
        loader = SpecimenLoader(ontology_manager)
        density = loader.get_individual_property(material_uri, 'hasDensity', float)
        if density is not None:
            return density
    except Exception as e:
        logger.debug(f"Could not look up bar density: {e}")

    return 8.0825  # Default C350


def _lookup_material_properties(material_uri: str | None, ontology_manager) -> dict:
    """Look up specimen material properties from material individual via SPARQL."""
    props = {
        'density': None,
        'wave_speed': None,
        'elastic_modulus': None,
        'poissons_ratio': None,
        'specific_heat': None,
    }
    if not material_uri or not ontology_manager:
        return props

    try:
        from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader
        loader = SpecimenLoader(ontology_manager)
        prop_map = {
            'density': 'hasDensity',
            'wave_speed': 'hasWaveSpeed',
            'elastic_modulus': 'hasElasticModulus',
            'poissons_ratio': 'hasPoissonsRatio',
            'specific_heat': 'hasSpecificHeat',
        }
        for key, prop_name in prop_map.items():
            val = loader.get_individual_property(material_uri, prop_name)
            if val is not None:
                props[key] = float(val) if not isinstance(val, float) else val
    except Exception as e:
        logger.debug(f"Could not look up material properties: {e}")

    return props
