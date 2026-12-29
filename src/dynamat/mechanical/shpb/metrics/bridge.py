"""Adapter layer between SHPBAnalysisState and the metrics pipeline.

Role
----
Two-direction adapter sitting on the boundary of the contextual-validity
metrics layer:

1. :func:`extract_metrics_inputs` — pulls every kwarg
   :func:`evaluator.evaluate_all` needs out of an
   :class:`SHPBAnalysisState`.  Scalar properties (specimen / bar
   geometry, gauge distances, sampling interval, post-test dims) flow
   through ``OntologyManager.domain_queries.convert_property_to_si`` so
   the property's ``dyn:hasUnit`` annotation drives the conversion.
   Array results (stress, strain, time, derived series) come straight
   from ``state.calculation_results_si`` — the SI-valued parallel of
   the display-units dict, populated by the results page so this
   function does not have to undo the SI→display roundtrip.

2. :func:`metrics_result_to_form_data` — converts the
   :class:`MetricsResult` produced by ``evaluate_all`` into a flat
   form-data dict the :class:`InstanceWriter` knows how to serialise:
   card-level scalars (``dyn:hasStagesCompleted`` /
   ``dyn:hasScienceWindowStart`` / ``dyn:hasScienceWindowEnd``) plus the
   BNode-pattern list ``dqv:hasQualityMeasurement``, one per non-skipped
   metric.  No label or flag that judges the test is written
   (since 2026-12-28).

Also hosts one private helper — :func:`_extract_striker_velocity_pair`,
which pulls both the velocity and its uncertainty out of the same
``dyn:hasStrikerVelocity`` form-data slot in a single traversal.  The
bar / specimen-material SPARQL lookups previously inlined here as
``_lookup_*`` helpers were migrated into ``om.shpb_queries`` in commit
``a76bd82`` and the local helpers deleted.

Ontology Terms
--------------
Read (state-side):
- ``dyn:hasMaterial`` — specimen → material URI
- ``dyn:hasOriginalHeight`` / ``dyn:hasOriginalDiameter`` /
  ``dyn:hasOriginalCrossSection`` — specimen geometry (with optional
  uncertainties via QuantityValue ``qudt:standardUncertainty`` BNodes)
- ``dyn:hasFinalHeight`` / ``dyn:hasFinalDiameter`` — post-test dims
- ``dyn:hasStrikerVelocity`` — equipment form
- ``dyn:hasFrontIndex`` / ``dyn:hasTransmittedShift`` — the alignment's
  results (``state.shift_search``, :mod:`dynamat.mechanical.shpb.io.shift_search`)
- ``dyn:hasWaveSpeed`` / ``dyn:hasElasticModulus`` /
  ``dyn:hasOriginalLength`` / ``dyn:hasOriginalDiameter`` /
  ``dyn:hasOriginalCrossSection`` / ``dyn:hasDistanceFromSpecimen``
  / ``dyn:hasDensity`` / ``dyn:hasPoissonsRatio`` /
  ``dyn:hasSpecificHeat`` — bar / material individual properties
  (via ``om.shpb_queries.get_bar_density`` /
  ``om.shpb_queries.get_specimen_material_properties``)
- ``dyn:hasSamplingInterval`` — DAQ sampling interval (μs → s SI conv.)

Written (form-data side, consumed by ``InstanceWriter`` later):
- ``dyn:hasStagesCompleted``
- ``dyn:hasScienceWindowStart`` / ``dyn:hasScienceWindowEnd``
- ``dqv:hasQualityMeasurement`` (BNode list, one per metric;
  carries ``dyn:Metric_<name>`` URIs and the per-metric ``value``,
  ``unit``, ``uncertainty``, and ``start_index`` / ``end_index``, the
  samples it was computed from: ``dyn:hasStartIndex`` /
  ``dyn:hasEndIndex``)
- not ``dyn:windowSpec``: deprecated 2026-12-28, the indices replace it

Related Modules
---------------
- :mod:`metrics.evaluator` — consumer of the kwargs dict produced
  here; produces the :class:`MetricsResult` consumed back here.
- :mod:`mechanical.shpb.pipeline` — ``evaluate_metrics``, the one live
  caller (the wizard's results page and the headless service both run
  it); ``pipeline.calculate`` populates ``state.calculation_results_si``
  first.
- :mod:`ontology.query.shpb_domain_queries` — direct consumer for
  bar density (:meth:`SHPBDomainQueries.get_bar_density`) and specimen
  material properties
  (:meth:`SHPBDomainQueries.get_specimen_material_properties`).
  Migrated from the prior ``SpecimenLoader``-routed path in commit
  ``a76bd82``.
- :mod:`ontology.qudt.PropertyUnitResolver` — the unit-resolution
  facade behind ``DomainQueries.convert_property_to_si``; logs a
  one-shot warning per property whose ``dyn:hasUnit`` is missing.

Public API
----------
- :func:`extract_metrics_inputs`
- :func:`extract_elastic_metrics_inputs` -- the elastic (bar-on-bar)
  counterpart, kwargs of :func:`evaluator.evaluate_elastic`
- :func:`metrics_result_to_form_data`
"""

import logging
from typing import Any

from .dataclasses import MetricsResult

logger = logging.getLogger(__name__)


def metrics_result_to_form_data(
    result: MetricsResult,
    test_uri: str,
    ontology_manager,
) -> dict[str, Any]:
    """Convert :class:`MetricsResult` into the InstanceWriter's form-data shape.

    The returned dict is keyed by **full URI strings** (not prefixed
    forms) — that is the InstanceWriter's expected input shape for
    ``form_data`` arguments.  One BNode-pattern list carries the bulk of
    the payload (``dqv:hasQualityMeasurement`` per metric) and up to
    three scalar slots carry the card-level metadata.

    Parameters
    ----------
    result : MetricsResult
        Output of :func:`evaluator.evaluate_all` or
        :func:`evaluator.evaluate_elastic`.
    test_uri : str
        Prefixed URI of the test individual (e.g.
        ``"dyn:DYNML_A356_0001_SHPBTest"``); embedded as
        ``dqv:computedOn`` on every measurement BNode.
    ontology_manager : OntologyManager
        Required for namespace resolution (``DYN`` / ``DQV`` URIs come
        from ``ontology_manager.namespace_manager``).

    Returns
    -------
    dict[str, Any]
        Form-data dict ready to feed to
        :meth:`InstanceWriter.write_instance` under the trust-card
        individual.

    Notes
    -----
    Skipped metrics (those whose ``MetricValue.skipped`` is ``True``)
    are not emitted as ``dqv:QualityMeasurement`` BNodes — the
    serialiser produces no triple for them.  This keeps the trust card
    free of NaN-valued artefacts.

    Each measurement of a metric computed from signal samples carries
    them, ``MetricValue.window``, as ``start_index`` / ``end_index``
    (half-open; the index space is the one its ``dyn:Metric_<name>``
    declares).  Until 2026-12-28 only the Stage 4 measurements carried a
    window, as the string ``dyn:windowSpec`` ("15%-85% pulse duration"),
    which is no longer written.
    """
    ns = ontology_manager.namespace_manager
    DYN, DQV = str(ns.DYN), str(ns.DQV)
    form_data = {}

    # Card-level flat metadata
    form_data[f"{DYN}hasStagesCompleted"] = result.evaluation_stages_completed
    science_window = result.science_window
    if science_window:
        form_data[f"{DYN}hasScienceWindowStart"] = science_window.start_idx
        form_data[f"{DYN}hasScienceWindowEnd"] = science_window.end_idx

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
        if metric.window is not None:
            m['start_index'], m['end_index'] = metric.window
        measurements.append(m)
    form_data[f"{DQV}hasQualityMeasurement"] = measurements

    return form_data


def extract_metrics_inputs(state, ontology_manager) -> dict:
    """Build the kwargs dict consumed by :func:`evaluator.evaluate_all`.

    Reads from across the analysis-state graph (equipment / specimen /
    calculation / alignment / DAQ form data) and assembles a single flat
    dict in SI units — the canonical entry point that decouples the
    metrics layer from the GUI state shape.

    Parameters
    ----------
    state : SHPBAnalysisState
        Wizard-state instance.  Required attributes:
        ``equipment_properties``, ``specimen_data``,
        ``calculation_results_si``, ``raw_df``, ``time_vector``,
        ``sampling_interval``, ``alignment_form_data``,
        ``pulse_characteristics`` / ``detection_form_data`` (the incident
        pulse points in effect end the pulse:
        :func:`~dynamat.mechanical.shpb.pipeline.effective_pulse_points`),
        ``equipment_form_data``,
        ``daq_config`` (optional).
    ontology_manager : OntologyManager
        Required (raises :class:`ValueError` if ``None``).  Used for
        scalar-input SI conversion via
        ``ontology_manager.domain_queries.convert_property_to_si`` and
        for bar / specimen-material SPARQL lookups via
        ``ontology_manager.shpb_queries.get_bar_density`` /
        ``get_specimen_material_properties``.

    Returns
    -------
    dict
        Kwargs dict for :func:`evaluator.evaluate_all` — every value in
        SI (Pa, m, s, 1/s, K, N) regardless of the ontology's display
        unit annotation.  Empty arrays substitute for missing array
        inputs so the evaluator's per-stage skip guards fire predictably
        instead of raising on ``None``.

    Raises
    ------
    ValueError
        When ``ontology_manager`` is ``None`` — the function cannot
        convert scalar inputs without the property-unit resolution
        facade.

    Notes
    -----
    Array inputs are read straight from ``state.calculation_results_si``
    in the SI units produced by :class:`StressStrainCalculator`.  The
    fallback to ``state.calculation_results`` exists only as a safety
    net for the (currently empty) set of fields the calculator does not
    produce in SI; if reached today, downstream metrics would silently
    consume display-unit arrays.  This is the same broken roundtrip
    that motivated commit ``05b0f70`` — keep
    ``state.calculation_results_si`` populated.

    The arrays are the whole segment; ``response_end_idx`` is the
    operator's end of the response
    (:func:`~dynamat.mechanical.shpb.pipeline.response_end`), and the
    evaluator cuts them there (keeping the whole transmitted trace for
    ``TailTruncation``).
    """
    from dynamat.ontology.query import extract_numeric_value

    if ontology_manager is None:
        raise ValueError(
            "extract_metrics_inputs requires an ontology_manager for "
            "property-unit conversion of scalar inputs"
        )
    _to_si = ontology_manager.domain_queries.convert_property_to_si
    DYN = str(ontology_manager.namespace_manager.DYN)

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

    # Bar density: SPARQL lookup via bar material_uri → SI (kg/m³).
    # Returns None when the material URI is missing or the material
    # individual lacks dyn:hasDensity — downstream stage guards then
    # skip the density-dependent metrics gracefully.
    bar_material_uri = inc_bar.get('material_uri')
    bar_density_raw = (
        ontology_manager.shpb_queries.get_bar_density(bar_material_uri)
        if bar_material_uri
        else None
    )
    if bar_density_raw is None:
        logger.warning(
            "bar density unavailable (material_uri=%r) — IMR + KEI + MCI "
            "+ residual-KE metrics will skip",
            bar_material_uri,
        )
        # Stage 2/5 skip on `bar_density <= 0`; coerce missing to 0.0 to
        # keep the float-only signatures of evaluate_all happy without
        # widening the contract everywhere.
        bar_density = 0.0
    else:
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

    # Specimen material properties via SPARQL lookup → convert to SI.
    # Missing properties pass through as None; the unit-resolution
    # facade is None-safe and downstream stage guards skip on None.
    material_uri = specimen.get(f'{DYN}hasMaterial')
    if material_uri:
        mat_props = ontology_manager.shpb_queries.get_specimen_material_properties(
            material_uri
        )
    else:
        logger.warning(
            "specimen material URI missing — IMR / inertia / temperature "
            "metrics will skip"
        )
        mat_props = {}
    specimen_density = _to_si(mat_props.get('hasDensity'), 'dyn:hasDensity')
    specimen_wave_speed = _to_si(mat_props.get('hasWaveSpeed'), 'dyn:hasWaveSpeed')
    specimen_elastic_modulus = _to_si(
        mat_props.get('hasElasticModulus'), 'dyn:hasElasticModulus'
    )
    specimen_poissons_ratio = mat_props.get('hasPoissonsRatio')  # dimensionless
    specimen_specific_heat = _to_si(
        mat_props.get('hasSpecificHeat'), 'dyn:hasSpecificHeat'
    )

    # Array results read directly in SI from the parallel SI dict
    # populated by the results page (see _calculate_results in
    # gui/widgets/analysis/shpb/pages/results_page.py).  Falls back to
    # the display-unit dict for fields the calculator doesn't produce
    # in SI (none today, but the lookup is preserved for safety).
    results_raw = state.calculation_results_si or state.calculation_results or {}

    # Pulse strains (dimensionless — same in display and SI)
    aligned_incident = results_raw.get('incident_windowed')
    aligned_reflected = results_raw.get('reflected_windowed')
    aligned_transmitted = results_raw.get('transmitted_windowed')
    # Stress, strain, strain rate, force, time — all SI from the source dict
    stress_1w = results_raw.get('stress_1w')        # Pa
    stress_3w = results_raw.get('stress_3w')        # Pa
    strain_1w = results_raw.get('strain_1w')        # dimensionless
    strain_3w = results_raw.get('strain_3w')        # dimensionless
    strain_rate_1w = results_raw.get('strain_rate_1w')  # 1/s
    strain_rate_3w = results_raw.get('strain_rate_3w')  # 1/s
    bar_force_1w = results_raw.get('bar_force_1w')  # N
    bar_force_3w = results_raw.get('bar_force_3w')  # N
    time = results_raw.get('time_windowed')         # s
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

    # Pulse boundaries: front index (t=0) + the incident pulse points in
    # effect (the operator's when set, else the computed 2L/C; 2026-10-19).
    from ..pipeline import effective_pulse_points, response_end

    pulse_start_idx = 0
    pulse_end_idx = len(stress_1w) if stress_1w is not None else 0

    search = getattr(state, 'shift_search', None)
    front_idx = search.front_index if search is not None else None
    pulse_points = effective_pulse_points(state, 'incident')

    if front_idx is not None and pulse_points is not None:
        pulse_start_idx = int(front_idx)
        pulse_end_idx = pulse_start_idx + int(pulse_points)
        if stress_1w is not None:
            pulse_end_idx = min(pulse_end_idx, len(stress_1w))

    # Last aligned-transmitted sample holding signal: a negative shift
    # moves the trace left and zero-fills its end (TailTruncation).
    transmitted_end_idx = None
    if aligned_transmitted is not None and len(aligned_transmitted):
        shift_t = search.applied[0] if search is not None else None   # the operator's, else the computed
        fill = -int(shift_t) if shift_t is not None and int(shift_t) < 0 else 0
        transmitted_end_idx = max(0, len(aligned_transmitted) - 1 - fill)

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

    striker_velocity, striker_velocity_unc = _extract_striker_velocity_pair(
        state, DYN
    )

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
        # Derived-series arrays (from StressStrainCalculator) — all SI
        'sed_1w': results_raw.get('strain_energy_density_1w'),
        'sed_3w': results_raw.get('strain_energy_density_3w'),
        'power_density_1w': results_raw.get('power_density_1w'),
        'power_density_3w': results_raw.get('power_density_3w'),
        'whr_1w': results_raw.get('work_hardening_rate_1w'),
        'whr_3w': results_raw.get('work_hardening_rate_3w'),
        'output_face_velocity': results_raw.get('output_face_velocity'),
        'deformation_velocity': results_raw.get('deformation_velocity'),
        'striker_velocity': striker_velocity,
        'striker_velocity_unc': striker_velocity_unc,
        'transmitted_end_idx': transmitted_end_idx,
        'response_end_idx': response_end(state),
    }


def extract_elastic_metrics_inputs(state, ontology_manager) -> dict:
    """Build the kwargs dict consumed by :func:`evaluator.evaluate_elastic`.

    The elastic (bar-on-bar) counterpart of :func:`extract_metrics_inputs`:
    the raw incident and transmitted channels, the aligned pulses, the
    incident bar's diameter and wave speed, the striker length, the
    incident gauge's distance from the bar interface, the incident
    pulse window and the incident channel's ADC metadata, every scalar
    in SI.

    Parameters
    ----------
    state : SHPBAnalysisState
        Wizard or headless state after the calculation:
        ``equipment_properties``, ``aligned_pulses`` (``incident`` /
        ``transmitted``), ``calculation_results_si`` (or
        ``time_vector``), ``pulse_windows``, ``shift_search`` (the
        front), ``raw_df``, ``daq_config`` (optional).
    ontology_manager : OntologyManager
        Scalar SI conversion through ``dyn:hasUnit``.

    Returns
    -------
    dict
        Kwargs for :func:`evaluator.evaluate_elastic`.

    Raises
    ------
    ValueError
        When ``ontology_manager`` is ``None``.

    Notes
    -----
    **Time is in seconds**: ``time_windowed`` of
    ``state.calculation_results_si`` (the aligned axis), else
    ``state.time_vector`` (ms) converted.  Until 2026-10-14 the results
    page passed ``state.time_vector`` in ms where seconds are expected,
    so on every elastic test the dispersion metrics (``DSI``,
    ``DSI_trs``) came out 1000x low and ``dyn:hasPulseRiseTime`` (the
    DSI rise time the writer stores) 1000x high.

    **Two pulse ranges, one per array** (2026-12-28).  Stage 1's baseline
    ends at the incident window on the raw record (``pulse_start_idx``);
    SNR_trs reads the aligned transmitted segment over the incident pulse
    on it, ``[front, front + N_p)`` (``segment_pulse_start_idx`` /
    ``segment_pulse_end_idx``; ``None`` without a front).  Until then
    SNR_trs was given the raw window too: its range lay past the end of
    the segment, and the metric was skipped on every elastic test.

    The aligned pulses are ``state.aligned_pulses`` (gauge voltages), as
    the wizard always passed them, so the transmission coefficient
    ``TC`` (and the calibration certificate carrying it) is a ratio of
    the two gauges' voltages.
    """
    import numpy as np

    from dynamat.ontology.query import extract_numeric_value

    if ontology_manager is None:
        raise ValueError(
            "extract_elastic_metrics_inputs requires an ontology_manager for "
            "property-unit conversion of scalar inputs"
        )
    _to_si = ontology_manager.domain_queries.convert_property_to_si

    equipment = state.equipment_properties or {}
    inc_bar = equipment.get('incident_bar', {})
    inc_gauge = equipment.get('incident_gauge', {})
    striker = equipment.get('striker_bar', {})

    raw_signals = {}
    for channel in ('incident', 'transmitted'):
        signal = state.get_raw_signal(channel)
        if signal is not None:
            raw_signals[channel] = signal

    daq = getattr(state, 'daq_config', None) or {}
    inc_daq = daq.get('incident', {})
    adc_bits_raw = inc_daq.get('adc_bits')

    time = (state.calculation_results_si or {}).get('time_windowed')
    if time is None and state.time_vector is not None:
        time = np.asarray(state.time_vector, dtype=float) * 1e-3   # ms -> s
    inc_window = (state.pulse_windows or {}).get('incident', (0, 0))

    # The incident pulse on the aligned segment, where SNR_trs reads its
    # signal: the same [front, front + N_p) as a specimen test's.
    from ..pipeline import effective_pulse_points

    search = getattr(state, 'shift_search', None)
    front_idx = search.front_index if search is not None else None
    pulse_points = effective_pulse_points(state, 'incident')
    segment_start = segment_end = None
    transmitted = state.aligned_pulses['transmitted']
    if front_idx is not None and pulse_points is not None and transmitted is not None:
        segment_start = int(front_idx)
        segment_end = min(segment_start + int(pulse_points), len(transmitted))

    return {
        'raw_signals': raw_signals,
        'time': time if time is not None else np.array([]),
        'aligned_incident': state.aligned_pulses['incident'],
        'aligned_transmitted': state.aligned_pulses['transmitted'],
        'bar_diameter': _to_si(inc_bar.get('diameter', 0.0) or 0.0, 'dyn:hasOriginalDiameter'),
        'bar_wave_speed': _to_si(inc_bar.get('wave_speed', 0.0) or 0.0, 'dyn:hasWaveSpeed'),
        'striker_length': _to_si(striker.get('length', 0.0) or 0.0, 'dyn:hasOriginalLength'),
        'gauge_to_specimen': _to_si(
            inc_gauge.get('distance_from_specimen', 0.0) or 0.0, 'dyn:hasDistanceFromSpecimen'),
        'pulse_start_idx': int(inc_window[0]),
        'pulse_end_idx': int(inc_window[1]),
        'adc_full_scale': extract_numeric_value(inc_daq.get('adc_full_scale')),
        'adc_bits': int(adc_bits_raw) if adc_bits_raw is not None else None,
        'segment_pulse_start_idx': segment_start,
        'segment_pulse_end_idx': segment_end,
    }


def _extract_striker_velocity_pair(
    state, dyn_ns: str
) -> tuple[float | None, float | None]:
    """Extract the gate's striker velocity + its uncertainty from equipment form data.

    The form data holds the reading alone (the loaders leave out the
    velocity the analysis took from the incident pulse), so ``VCI_vel``
    compares the pulse with the gate and not with itself.

    Both fields live on the same ``dyn:hasStrikerVelocity`` slot — the
    value is either a bare numeric or a QuantityValue dict carrying
    ``qudt:numericValue`` + ``qudt:standardUncertainty``.

    Parameters
    ----------
    state : SHPBAnalysisState
        Source state — only ``state.equipment_form_data`` is read.
    dyn_ns : str
        Resolved dyn namespace URI (the prefix of ``hasStrikerVelocity``).

    Returns
    -------
    tuple of (float or None, float or None)
        ``(value, uncertainty)`` in m/s.  Either may be ``None`` when
        the form-data slot is empty or carries no uncertainty.
    """
    form = state.equipment_form_data or {}
    val = form.get(f'{dyn_ns}hasStrikerVelocity')
    if val is None:
        return None, None
    from dynamat.ontology.query import extract_numeric_value
    velocity = extract_numeric_value(val)
    unc = val.get('uncertainty') if isinstance(val, dict) else None
    return velocity, unc
