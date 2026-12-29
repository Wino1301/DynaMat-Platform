"""evaluate_all / evaluate_elastic — the per-stage orchestration body.

Role
----
Owns the multi-stage ordering of the metrics pipeline: which evaluator
runs in which stage, the early-abort decision on Stage 0 critical
failure, and the science-window computation between Stages 3 and 4.
Imports every stage's evaluators + the threshold module + the
science-window builder + the dataclasses, and assembles the per-test
:class:`MetricsResult`.

Extracted from ``metrics/__init__.py`` in commit ``87a7753`` so the
package init can be a thin public-API re-export façade per the
convention used across all prior module passes.

Ontology Terms
--------------
None directly read or written.  Every URI flows through
:mod:`metrics.bridge` at the boundary; this module receives
pre-extracted SI scalars + numpy arrays and emits a pure-Python
:class:`MetricsResult`.

Related Modules
---------------
- :mod:`metrics.bridge.extract_metrics_inputs` — canonical caller;
  builds the kwargs dict consumed by :func:`evaluate_all`.
- :mod:`metrics.science_window` — produces the
  :class:`ScienceWindow` slicer between Stages 3 and 4.
- :mod:`metrics.stage_0_critical` … :mod:`metrics.stage_7_posttest`
  — the eight per-stage evaluator modules orchestrated here.
- :mod:`metrics.dataclasses` — :class:`MetricValue` /
  :class:`MetricsResult` carriers.

Public API
----------
- :func:`evaluate_all` — full pipeline, Stages 0-7 (specimen tests);
  emits 40 of the 41 ``dqv:Metric`` individuals (all but ``TC``).
- :func:`evaluate_elastic` — reduced pipeline (elastic bar-to-bar
  tests): Stages 0, 1, 2 (partial), 6 (partial); emits 11 metrics.
  Counts are stated once, in
  ``ontology/class_individuals/metrics_individuals.ttl``.

Notes
-----
**The response end** (2026-12-10).  ``response_end_idx`` is the
operator's end of the specimen response (``dyn:hasResponseEndIndex``, an
exclusive index on the aligned segment).  :func:`evaluate_all` cuts every
array of the aligned frame there before any stage reads it (the pulses,
the time vector, the curves and every derived series; the pulse window's
end too), so each metric judges the response the operator kept.  Two
exceptions, by design: ``TailTruncation`` reads the whole transmitted
trace (it asks whether the *segment* cut the pulse), and the science
window keeps its fractions of the whole pulse, ending at the response end
when that comes first (``compute_science_window(end_cap=...)``).  The raw
signals of Stages 0-1 are the recording, never cut.

``MetricsResult.evaluation_stages_completed`` reaches 8 unconditionally
(the eight stages 0-7) because Stage 7 (always-runnable) sets it
inside an unconditional block.  On the critical-failure path Stages 1 / 3 / 4 / 5 / 6 are
skipped but the counter still ends at 8.  Treat the field as
"stages attempted" rather than "all stages produced data" —
the trust card UI keys on ``critical_failure`` instead.

**The window of each measurement** (2026-12-28).  Every metric computed
from signal samples gets ``MetricValue.window``: the half-open range
``(start, end)`` of the samples it read, set here from the range each call
passes, so the slice and the stated range are the same numbers.  The
indices count on the metric's index space, which its ``dyn:Metric_<name>``
individual declares (``dyn:hasIndexSpace``): the raw record for SCD, FSR
and BQI, the aligned segment for the rest.  A value built from other
measurements (EYR, REI, EAE) takes the range of those.  A metric that
picks a sub-range of what it reads (TC's plateau, the residual velocity of
MCI and KEI, the tail of TailTruncation, the noise of SNR_trs) states the
range it reads.  Metrics computed from dimensions or catalog values (PSC,
GDI, IMR, SRI, VCI, BI) have none.

**No verdict on the test** (2026-12-28).  The evaluation ends with the
metrics: until then a Stage 8 turned metric limits into fitness and
diagnostic labels.  Whether a test is good enough belongs to its use; a
calibration selects tests with numeric criteria
(``CalibrationExperimentLoader.load(quality_measurement_criteria=...)``).
"""

import logging

import numpy as np

from .dataclasses import MetricValue, MetricsResult, ScienceWindow
from .science_window import compute_science_window
from .stage_0_critical import detect_clipping, check_pulse_separation
from .stage_1_signal import assess_baseline_quality, assess_range_utilization
from .stage_2_preconditions import (
    calculate_geometry_deviation, calculate_impedance_ratio,
    calculate_secondary_reflection, calculate_dispersion_severity,
    calculate_transmission_coefficient,
)
from .stage_3_equilibrium import (
    calculate_time_to_equilibrium, calculate_inelastic_onset,
    calculate_equilibrium_yield_ratio, calculate_reverberation_index,
    calculate_velocity_consistency,
)
from .stage_4_science import (
    calculate_plateau_fbc, calculate_strain_rate_cv,
    calculate_reflected_flatness, calculate_concordance,
    calculate_inertia_contribution,
    calculate_energy_concordance, calculate_power_density_concordance,
    calculate_whr_concordance, calculate_velocity_deformation_crosscheck,
)
from .stage_5_conservation import (
    calculate_energy_balance, calculate_momentum_conservation,
    calculate_energy_absorption, calculate_kinetic_energy_index,
)
from .stage_6_sanity import (
    calculate_transmitted_snr, check_tail_truncation,
    calculate_adiabatic_temperature_rise,
    calculate_contact_persistence, calculate_whr_snr,
)
from .stage_7_posttest import (
    calculate_volume_conservation, calculate_barreling_index,
    calculate_strain_verification,
)

logger = logging.getLogger(__name__)

#: The raw channel each range-utilisation metric reads.
_FSR_CHANNELS = {"FSR_inc": "incident", "FSR_ref": "reflected", "FSR_trs": "transmitted"}

#: The shortest baseline Stage 1 reads (``assess_baseline_quality``), and
#: the shortest noise region of SNR_trs (``calculate_transmitted_snr``).
_MIN_BASELINE_SAMPLES = 100
_MIN_NOISE_SAMPLES = 10

Window = tuple[int, int]


def _span(start, end) -> Window | None:
    """``(start, end)`` as ints; ``None`` when the range holds no sample."""
    start, end = int(start), int(end)
    return (start, end) if end > start else None


def _whole(values) -> Window | None:
    """Every sample of *values*: ``(0, len)``; ``None`` for no array."""
    if values is None or len(values) == 0:
        return None
    return (0, len(values))


def _prefix(*arrays) -> Window | None:
    """The samples every one of *arrays* holds: ``(0, shortest length)``."""
    if any(a is None for a in arrays):
        return None
    return _span(0, min(len(a) for a in arrays))


def _within(values, start, end) -> Window | None:
    """``values[start:end]`` as a range: *end* stops at the array's length."""
    if values is None:
        return None
    return _span(start, min(int(end), len(values)))


def _joint(*windows: Window | None) -> Window | None:
    """The range covering *windows*: a value built from several measurements."""
    spans = [w for w in windows if w is not None]
    if not spans:
        return None
    return (min(s for s, _ in spans), max(e for _, e in spans))


def _raw_windows(raw_signals: dict, pulse_start_idx: int) -> dict[str, Window | None]:
    """The raw-record ranges of Stages 0-1, by metric name.

    SCD reads every raw channel whole and each FSR its own channel; the
    two BQI read the baseline ``signal[:max(pulse_start_idx, 100)]`` of
    every channel (the channels of one recording have one length).
    """
    lengths = [len(s) for s in raw_signals.values() if s is not None and len(s)]
    raw_len = max(lengths, default=0)
    baseline = _span(0, min(max(int(pulse_start_idx), _MIN_BASELINE_SAMPLES), raw_len))
    windows: dict[str, Window | None] = {
        "SCD": _span(0, raw_len), "BQI_offset": baseline, "BQI_drift": baseline,
    }
    for name, channel in _FSR_CHANNELS.items():
        windows[name] = _whole(raw_signals.get(channel))
    return windows


def _snr_window(transmitted, pulse_start_idx: int, pulse_end_idx: int) -> Window | None:
    """What SNR_trs reads of *transmitted*: its noise before the pulse, then the pulse."""
    if transmitted is None:
        return None
    end = max(int(pulse_start_idx), int(pulse_end_idx), _MIN_NOISE_SAMPLES)
    return _span(0, min(end, len(transmitted)))


def _collect(metrics: dict, m, window: Window | dict | None = None) -> None:
    """Add a MetricValue, or a list of them, to *metrics* with its window.

    *window* is the samples the values were computed from: one range for
    every item, or a dict by metric name.  A skipped metric keeps none.
    """
    for item in (m if isinstance(m, list) else [m]):
        span = window.get(item.name) if isinstance(window, dict) else window
        if span is not None and not item.skipped:
            item.window = span
        metrics[item.name] = item


def evaluate_all(
    # Stage 0-1: Raw signals (full arrays before windowing)
    raw_signals: dict[str, np.ndarray],
    time: np.ndarray,
    sampling_interval: float,
    # Stage 2: Geometry/setup (pre-extracted scalars)
    specimen_length: float,
    specimen_diameter: float,
    specimen_density: float | None,
    specimen_wave_speed: float | None,
    specimen_elastic_modulus: float | None,
    specimen_poissons_ratio: float | None,
    specimen_specific_heat: float | None,
    bar_diameter: float,
    bar_wave_speed: float,
    bar_elastic_modulus: float,
    bar_density: float,
    bar_area: float,
    specimen_area: float,
    striker_length: float,
    gauge_to_specimen: float,
    gauge_to_free_end: float | None,
    # Stage 3-6: Aligned individual pulse strains
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    # Combined results (from StressStrainCalculator)
    stress_1w: np.ndarray,
    stress_3w: np.ndarray,
    strain_1w: np.ndarray,
    strain_3w: np.ndarray,
    strain_rate_1w: np.ndarray,
    strain_rate_3w: np.ndarray,
    bar_force_1w: np.ndarray,
    bar_force_3w: np.ndarray,
    # Pulse boundaries from PulseDetector
    pulse_start_idx: int,
    pulse_end_idx: int,
    # Stage 7: Post-test dimensions (may be None)
    final_length: float | None = None,
    final_diameter: float | None = None,
    # Optional: ADC metadata
    adc_full_scale: float | None = None,
    adc_bits: int | None = None,
    # Uncertainty inputs
    specimen_length_unc: float | None = None,
    specimen_diameter_unc: float | None = None,
    final_length_unc: float | None = None,
    final_diameter_unc: float | None = None,
    # Propagated relative uncertainties from StressStrainCalculator.
    # These already include bar E, bar c, bar A, specimen A/L, and gauge terms.
    stress_rel_unc: float = 0.0,
    strain_rel_unc: float = 0.0,
    strain_rate_rel_unc: float = 0.0,
    velocity_rel_unc: float = 0.0,
    sed_rel_unc: float = 0.0,
    power_density_rel_unc: float = 0.0,
    whr_rel_unc: float = 0.0,
    temp_rise_rel_unc: float = 0.0,
    # Derived-series arrays (from StressStrainCalculator, optional)
    sed_1w: np.ndarray | None = None,
    sed_3w: np.ndarray | None = None,
    power_density_1w: np.ndarray | None = None,
    power_density_3w: np.ndarray | None = None,
    whr_1w: np.ndarray | None = None,
    whr_3w: np.ndarray | None = None,
    output_face_velocity: np.ndarray | None = None,
    deformation_velocity: np.ndarray | None = None,
    # Striker velocity (independently measured, e.g., timing gates)
    striker_velocity: float | None = None,
    striker_velocity_unc: float | None = None,
    # Last aligned-transmitted sample that holds signal (TailTruncation)
    transmitted_end_idx: int | None = None,
    # The operator's end of the response (exclusive, aligned frame)
    response_end_idx: int | None = None,
) -> MetricsResult:
    """Evaluate the full SHPB contextual-validity pipeline, Stages 0-7.

    Stages run in order with early-skip behaviour on Stage 0 critical
    failure: when SCD > 0 (any clipped channel) or PSC < 1.0 (pulse
    overlap), ``critical_failure`` is set and Stages 1 / 3 / 4 / 5 / 6
    are skipped.  Stages 2 (pre-conditions) and 7 (post-test) always
    run when their inputs are present.  Stage 4's metrics evaluate
    inside the science window computed between Stages 3 and 4.

    Parameters
    ----------
    raw_signals : dict of str → np.ndarray
        Per-channel raw voltage traces keyed by ``'incident'`` /
        ``'reflected'`` / ``'transmitted'``.  Used by Stages 0, 1, 6.
    time : np.ndarray
        Time vector (s, SI).
    sampling_interval : float
        DAQ sampling interval (s, SI).
    specimen_length, specimen_diameter : float
        Specimen geometry (m, SI).
    specimen_density, specimen_wave_speed, specimen_elastic_modulus,
    specimen_poissons_ratio, specimen_specific_heat : float or None
        Specimen material properties (kg/m³, m/s, Pa, dimensionless,
        J/(kg·K)).  Missing values cascade into stage-specific skips.
    bar_diameter, bar_wave_speed, bar_elastic_modulus, bar_density,
    bar_area : float
        Bar properties (m, m/s, Pa, kg/m³, m²).  ``bar_density=0.0``
        sentinels a missing material URI; downstream stages skip
        density-dependent metrics.
    specimen_area : float
        Specimen cross-section (m², SI).
    striker_length, gauge_to_specimen : float
        Striker / gauge geometry (m, SI).
    gauge_to_free_end : float or None
        Distance from incident-bar gauge to bar's free end (m).
    aligned_incident, aligned_reflected, aligned_transmitted : np.ndarray
        Aligned pulse strain arrays (dimensionless).
    stress_1w, stress_3w : np.ndarray
        1-wave / 3-wave stress (Pa, SI).
    strain_1w, strain_3w : np.ndarray
        1-wave / 3-wave strain (dimensionless).
    strain_rate_1w, strain_rate_3w : np.ndarray
        Strain rate (1/s).
    bar_force_1w, bar_force_3w : np.ndarray
        Bar force (N, SI).  Currently unused but reserved.
    pulse_start_idx, pulse_end_idx : int
        Active-pulse index window into the aligned arrays.
    final_length, final_diameter : float or None, optional
        Post-test specimen dimensions (m, SI).  Required by Stage 7.
    adc_full_scale : float or None, optional
        ADC half-range (V).  Required by Stages 0, 1.
    adc_bits : int or None, optional
        ADC resolution.  Required by Stage 0's strict clipping path.
    specimen_length_unc, specimen_diameter_unc, final_length_unc,
    final_diameter_unc : float or None, optional
        Caliper uncertainties (m, SI).  Propagated into Stage 7.
    stress_rel_unc, strain_rel_unc, strain_rate_rel_unc,
    velocity_rel_unc, sed_rel_unc, power_density_rel_unc, whr_rel_unc,
    temp_rise_rel_unc : float, optional
        Relative uncertainties from
        :class:`StressStrainCalculator`.
    sed_1w, sed_3w, power_density_1w, power_density_3w, whr_1w, whr_3w,
    output_face_velocity, deformation_velocity : np.ndarray or None,
        optional
        Calculator-derived series for Stage 4 / 6 derived-series
        metrics.  ``None`` skips the dependent metrics.
    striker_velocity, striker_velocity_unc : float or None, optional
        Independently measured striker velocity + uncertainty (m/s)
        — typically from timing gates.
    transmitted_end_idx : int or None, optional
        Index of the last sample of ``aligned_transmitted`` that holds
        signal rather than the zero fill of its alignment shift (a
        negative shift pads the end).  ``TailTruncation`` reads the
        residual there.  ``None``: the array's last sample.
    response_end_idx : int or None, optional
        The operator's end of the response (``dyn:hasResponseEndIndex``):
        an exclusive index on the aligned segment.  Every aligned-frame
        array is cut there and ``pulse_end_idx`` with it; the whole
        transmitted trace still feeds ``TailTruncation``, and the science
        window keeps its fractions of the uncut pulse, its end capped
        here (see the module Notes).  ``None``: the whole segment.

    Returns
    -------
    MetricsResult
        Aggregate covering 40 named metrics (every individual but
        ``TC``) + the science-window descriptor (when no critical
        failure) + the stages-attempted counter.
    """
    metrics: dict[str, MetricValue] = {}
    stages_completed = 0
    critical_failure = False

    def add(m, window=None):
        _collect(metrics, m, window)

    # The response the operator kept: the whole transmitted trace stays for
    # TailTruncation, the uncut pulse and stress for the science window's
    # fractions; every other read of the aligned frame stops at the end.
    tail_trace = aligned_transmitted
    window_stress, window_pulse_end = stress_1w, pulse_end_idx
    if response_end_idx is not None:
        end = int(response_end_idx)

        def _cut(values):
            return values[:end] if values is not None else None

        aligned_incident, aligned_reflected, aligned_transmitted = (
            _cut(aligned_incident), _cut(aligned_reflected), _cut(aligned_transmitted))
        stress_1w, stress_3w, strain_1w, strain_3w = (
            _cut(stress_1w), _cut(stress_3w), _cut(strain_1w), _cut(strain_3w))
        strain_rate_1w, strain_rate_3w, bar_force_1w, bar_force_3w = (
            _cut(strain_rate_1w), _cut(strain_rate_3w), _cut(bar_force_1w), _cut(bar_force_3w))
        sed_1w, sed_3w, power_density_1w, power_density_3w = (
            _cut(sed_1w), _cut(sed_3w), _cut(power_density_1w), _cut(power_density_3w))
        whr_1w, whr_3w = _cut(whr_1w), _cut(whr_3w)
        output_face_velocity, deformation_velocity = _cut(output_face_velocity), _cut(deformation_velocity)
        time = _cut(time)
        pulse_end_idx = min(int(pulse_end_idx), end)

    # =========================================================================
    # Stage 0 — Critical Pre-Check
    # =========================================================================
    logger.debug("Stage 0: Critical pre-check")
    raw_windows = _raw_windows(raw_signals, pulse_start_idx)
    add(detect_clipping(raw_signals, adc_full_scale, adc_bits), raw_windows)
    add(check_pulse_separation(gauge_to_specimen, bar_wave_speed, striker_length))
    stages_completed = 1

    scd = metrics.get("SCD")
    psc = metrics.get("PSC")
    if (scd and scd.value > 0) or (psc and not psc.skipped and psc.value < 1.0):
        critical_failure = True
        logger.warning("Stage 0 CRITICAL FAILURE — skipping signal-derived stages")

    # =========================================================================
    # Stage 1 — Signal Quality (skip if critical failure)
    # =========================================================================
    if not critical_failure:
        logger.debug("Stage 1: Signal quality")
        add(assess_baseline_quality(raw_signals, pulse_start_idx, adc_full_scale), raw_windows)
        add(assess_range_utilization(raw_signals, adc_full_scale), raw_windows)
        stages_completed = 2

    # =========================================================================
    # Stage 2 — Pre-Conditions (always computable)
    # =========================================================================
    logger.debug("Stage 2: Pre-conditions")
    add(calculate_geometry_deviation(specimen_length, specimen_diameter, specimen_poissons_ratio))
    add(calculate_impedance_ratio(
        specimen_density, specimen_wave_speed, specimen_area,
        specimen_elastic_modulus, bar_density, bar_wave_speed, bar_area,
    ))
    add(calculate_secondary_reflection(gauge_to_free_end, bar_wave_speed, striker_length))
    add(calculate_dispersion_severity(
        aligned_incident, time, bar_diameter, bar_wave_speed, metric_name="DSI",
    ), _whole(aligned_incident))
    add(calculate_dispersion_severity(
        aligned_transmitted, time, bar_diameter, bar_wave_speed, metric_name="DSI_trs",
    ), _whole(aligned_transmitted))
    stages_completed = max(stages_completed, 3)

    # =========================================================================
    # Stage 3 — Equilibrium & Timing (skip if critical failure)
    # =========================================================================
    if not critical_failure:
        logger.debug("Stage 3: Equilibrium & timing")
        t_eq_metric = calculate_time_to_equilibrium(stress_1w, stress_3w, time)
        add(t_eq_metric, _prefix(stress_1w, stress_3w, time))

        t_eq_val = t_eq_metric.value if not t_eq_metric.skipped else float('nan')

        # IOD: EPR-based inelastic onset detection (provides yield time for EYR)
        iod_metric = calculate_inelastic_onset(
            aligned_incident, aligned_reflected, aligned_transmitted,
            strain_1w, bar_area, bar_wave_speed, bar_elastic_modulus, time,
            strain_rel_unc,
        )
        add(iod_metric, _prefix(aligned_incident, aligned_reflected, aligned_transmitted, strain_1w))

        add(calculate_equilibrium_yield_ratio(t_eq_val, iod_metric),
            _joint(t_eq_metric.window, iod_metric.window))
        add(calculate_reverberation_index(
            t_eq_val, specimen_length, specimen_wave_speed,
            specimen_elastic_modulus, specimen_density,
        ), t_eq_metric.window)
        add(calculate_velocity_consistency(
            aligned_incident, bar_wave_speed,
            striker_velocity, striker_velocity_unc,
            velocity_rel_unc,
        ), _whole(aligned_incident))
        stages_completed = 4

    # =========================================================================
    # Stage 4 — Compute Science Window, then Science Window Metrics
    # =========================================================================
    science_window = None
    sw = None   # the science window as a range: every Stage 4 metric and WHR_SNR
    if not critical_failure:
        logger.debug("Stage 4: Science window metrics")
        science_window = compute_science_window(
            window_stress, pulse_start_idx, window_pulse_end, end_cap=response_end_idx,
        )
        if science_window is not None:
            sw = _span(science_window.start_idx, science_window.end_idx)

        add(calculate_plateau_fbc(stress_1w, stress_3w, science_window), sw)
        add(calculate_strain_rate_cv(strain_rate_1w, science_window), sw)
        add(calculate_reflected_flatness(aligned_reflected, science_window), sw)
        add(calculate_concordance(stress_1w, stress_3w, science_window), sw)
        add(calculate_inertia_contribution(
            strain_rate_1w, stress_1w, time, science_window,
            specimen_density, specimen_diameter, specimen_length,
            stress_rel_unc, strain_rate_rel_unc,
        ), sw)

        # Derived-series concordance metrics (Stage 4)
        add(calculate_energy_concordance(
            sed_1w, sed_3w, science_window,
            sed_rel_unc,
        ), sw)
        add(calculate_power_density_concordance(
            power_density_1w, power_density_3w, science_window,
            power_density_rel_unc,
        ), sw)
        add(calculate_whr_concordance(
            whr_1w, whr_3w, science_window,
            whr_rel_unc,
        ), sw)
        add(calculate_velocity_deformation_crosscheck(
            deformation_velocity, strain_rate_1w, specimen_length,
            science_window, velocity_rel_unc,
        ), sw)
        stages_completed = 5

    # =========================================================================
    # Stage 5 — Conservation & Energy (skip if critical failure)
    # =========================================================================
    if not critical_failure:
        logger.debug("Stage 5: Conservation")

        # Window aligned pulses and derived arrays to active pulse region
        # (front_index → front_index + pulse_points) to exclude baseline noise
        p0, p1 = pulse_start_idx, pulse_end_idx
        pulse_window = _within(aligned_incident, p0, p1)
        inc_pulse = aligned_incident[p0:p1]
        ref_pulse = aligned_reflected[p0:p1]
        trs_pulse = aligned_transmitted[p0:p1]
        stress_1w_pulse = stress_1w[p0:p1] if stress_1w is not None else stress_1w
        strain_1w_pulse = strain_1w[p0:p1] if strain_1w is not None else strain_1w
        time_pulse = time[p0:p1] if time is not None else time

        e_bal_metric = calculate_energy_balance(
            inc_pulse, ref_pulse, trs_pulse,
            stress_1w_pulse, strain_1w_pulse, specimen_area, specimen_length,
            bar_area, bar_wave_speed, bar_elastic_modulus, time_pulse,
            sed_rel_unc,
        )
        add(e_bal_metric, pulse_window)

        add(calculate_momentum_conservation(
            inc_pulse, ref_pulse, trs_pulse,
            bar_elastic_modulus, bar_area,
            specimen_density, specimen_area, specimen_length,
            bar_wave_speed, time_pulse,
        ), pulse_window)

        # Extract energy values for dependent metrics
        e_ctx = e_bal_metric.context or {}
        e_inc = e_ctx.get('E_inc', 0.0)
        e_ref = e_ctx.get('E_ref', 0.0)
        e_trs = e_ctx.get('E_trs', 0.0)
        w_spec = e_ctx.get('W_spec', 0.0)

        add(calculate_energy_absorption(e_inc, w_spec, sed_rel_unc), e_bal_metric.window)

        kei_metric = calculate_kinetic_energy_index(
            inc_pulse, ref_pulse, trs_pulse,
            bar_wave_speed, specimen_density, specimen_area, specimen_length, w_spec,
            sed_rel_unc,
        )
        add(kei_metric, pulse_window)

        stages_completed = 6

    # =========================================================================
    # Stage 6 — Global Sanity (skip signal-derived if critical)
    # =========================================================================
    if not critical_failure:
        logger.debug("Stage 6: Global sanity")
        add(calculate_transmitted_snr(raw_signals, aligned_transmitted, pulse_start_idx, pulse_end_idx),
            _snr_window(aligned_transmitted, pulse_start_idx, pulse_end_idx))
        # The residual where the analysed transmitted trace ends, i.e. where
        # every time integral stops; not at front + 2L/C, which ends the
        # nominal pulse while a shaped pulse is still loading (that frame
        # failed 145 of the 145 aligned tests of the 2026-10-13 corpus).
        # The whole trace, never the response end: the metric judges the segment.
        tail_end = (
            len(tail_trace) - 1 if transmitted_end_idx is None
            else transmitted_end_idx
        )
        add(check_tail_truncation(tail_trace, tail_end), _whole(tail_trace))
        add(calculate_adiabatic_temperature_rise(
            stress_1w[pulse_start_idx:pulse_end_idx] if stress_1w is not None else None,
            strain_1w[pulse_start_idx:pulse_end_idx] if strain_1w is not None else None,
            specimen_density, specimen_specific_heat,
            temp_rise_rel_unc=temp_rise_rel_unc,
        ), _within(stress_1w, pulse_start_idx, pulse_end_idx))

        # Derived-series sanity metrics (Stage 6)
        add(calculate_contact_persistence(
            output_face_velocity, pulse_start_idx, pulse_end_idx,
            velocity_rel_unc,
        ), _within(output_face_velocity, pulse_start_idx, pulse_end_idx))
        add(calculate_whr_snr(whr_1w, science_window), sw)
        stages_completed = 7

    # =========================================================================
    # Stage 7 — Post-Test Validation (always computable if dims provided)
    # =========================================================================
    logger.debug("Stage 7: Post-test validation")
    add(calculate_volume_conservation(
        specimen_length, specimen_diameter, final_length, final_diameter,
        specimen_length_unc, specimen_diameter_unc,
        final_length_unc, final_diameter_unc,
    ))
    add(calculate_barreling_index(
        specimen_length, specimen_diameter, final_length, final_diameter,
        final_diameter_unc, final_length_unc,
    ))
    if not critical_failure:
        add(calculate_strain_verification(
            strain_1w, specimen_length, final_length,
            final_length_unc, specimen_length_unc,
            strain_rel_unc,
        ), _span(len(strain_1w) - 1, len(strain_1w)) if strain_1w is not None else None)
    stages_completed = 8

    return MetricsResult(
        metrics=metrics,
        critical_failure=critical_failure,
        science_window=science_window,
        evaluation_stages_completed=stages_completed,
    )


def evaluate_elastic(
    # Raw signals (full arrays before windowing)
    raw_signals: dict[str, np.ndarray],
    time: np.ndarray,
    # Aligned pulses (incident + transmitted only)
    aligned_incident: np.ndarray,
    aligned_transmitted: np.ndarray,
    # Equipment properties
    bar_diameter: float,
    bar_wave_speed: float,
    striker_length: float,
    gauge_to_specimen: float,
    # Pulse boundaries
    pulse_start_idx: int,
    pulse_end_idx: int,
    # Optional ADC metadata
    adc_full_scale: float | None = None,
    adc_bits: int | None = None,
    # The incident pulse on the aligned segment
    segment_pulse_start_idx: int | None = None,
    segment_pulse_end_idx: int | None = None,
) -> MetricsResult:
    """Evaluate reduced signal-quality metrics for elastic bar-to-bar tests.

    Runs only the subset of stages that make sense without a specimen
    or a reflected pulse:

    * **Stage 0** — clipping detection (SCD), pulse separation (PSC).
    * **Stage 1** — baseline quality (BQI_offset / BQI_drift), range
      utilisation (FSR_inc / FSR_ref / FSR_trs).  Skipped on critical
      failure.
    * **Stage 2 (partial)** — dispersion severity (DSI / DSI_trs)
      and transmission coefficient (TC).
    * **Stage 6 (partial)** — transmitted SNR (SNR_trs).  Skipped on
      critical failure.

    Parameters
    ----------
    raw_signals : dict of str → np.ndarray
        Per-channel raw voltage traces.
    time : np.ndarray
        Time vector (s, SI).
    aligned_incident, aligned_transmitted : np.ndarray
        Aligned pulse strain arrays (dimensionless) — no reflected
        pulse in elastic tests.
    bar_diameter, bar_wave_speed : float
        Bar properties (m, m/s).
    striker_length, gauge_to_specimen : float
        Striker / gauge geometry (m, SI).
    pulse_start_idx, pulse_end_idx : int
        The incident pulse window on the raw record: Stage 1's baseline
        ends at its start.
    adc_full_scale : float or None, optional
        ADC half-range (V).
    adc_bits : int or None, optional
        ADC resolution.
    segment_pulse_start_idx, segment_pulse_end_idx : int or None, optional
        The incident pulse on the aligned segment, ``[front, front + N_p)``:
        SNR_trs reads its signal there and its noise before it.  ``None``:
        the whole segment.  Before 2026-12-28 SNR_trs was given the raw
        window, an index on another array, and was skipped on every
        elastic test.

    Returns
    -------
    MetricsResult
        Aggregate carrying the elastic metric subset.  ``science_window`` is always ``None`` (the
        elastic path skips Stage 4) and
        ``evaluation_stages_completed`` is fixed at 3.
    """
    metrics: dict[str, MetricValue] = {}
    critical_failure = False

    def add(m, window=None):
        _collect(metrics, m, window)

    if segment_pulse_start_idx is None or segment_pulse_end_idx is None:
        segment_pulse_start_idx = 0
        segment_pulse_end_idx = len(aligned_transmitted) if aligned_transmitted is not None else 0

    # Stage 0 — Critical Pre-Check
    logger.debug("Elastic Stage 0: Critical pre-check")
    raw_windows = _raw_windows(raw_signals, pulse_start_idx)
    add(detect_clipping(raw_signals, adc_full_scale, adc_bits), raw_windows)
    add(check_pulse_separation(gauge_to_specimen, bar_wave_speed, striker_length))

    scd = metrics.get("SCD")
    if scd and scd.value > 0:
        critical_failure = True

    # Stage 1 — Signal Quality
    if not critical_failure:
        logger.debug("Elastic Stage 1: Signal quality")
        add(assess_baseline_quality(raw_signals, pulse_start_idx, adc_full_scale), raw_windows)
        add(assess_range_utilization(raw_signals, adc_full_scale), raw_windows)

    # Stage 2 — Dispersion (incident + transmitted)
    logger.debug("Elastic Stage 2: Dispersion severity")
    add(calculate_dispersion_severity(
        aligned_incident, time, bar_diameter, bar_wave_speed, metric_name="DSI",
    ), _whole(aligned_incident))
    add(calculate_dispersion_severity(
        aligned_transmitted, time, bar_diameter, bar_wave_speed, metric_name="DSI_trs",
    ), _whole(aligned_transmitted))

    # Stage 2 — Transmission Coefficient (elastic-specific)
    logger.debug("Elastic Stage 2: Transmission coefficient")
    add(calculate_transmission_coefficient(aligned_incident, aligned_transmitted),
        _joint(_whole(aligned_incident), _whole(aligned_transmitted)))

    # Stage 6 — Transmitted SNR
    if not critical_failure:
        logger.debug("Elastic Stage 6: Transmitted SNR")
        add(calculate_transmitted_snr(
            raw_signals, aligned_transmitted, segment_pulse_start_idx, segment_pulse_end_idx,
        ), _snr_window(aligned_transmitted, segment_pulse_start_idx, segment_pulse_end_idx))

    return MetricsResult(
        metrics=metrics,
        critical_failure=critical_failure,
        science_window=None,
        evaluation_stages_completed=3,  # Stages 0, 1, 2 (partial), 6 (partial)
    )
