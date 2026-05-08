"""Stage 0 — Critical Pre-Check: SCD (Signal Clipping) + PSC (Pulse Separation).

Role
----
The two metrics evaluated here gate the rest of the pipeline.  When
either trips the critical threshold (``SCD > 0`` for any clipped
channel, ``PSC < 1.0`` for incident/reflected pulse overlap), the
evaluator sets ``critical_failure=True`` and skips every signal-derived
stage downstream.  Stage 7 (post-test validation) and Stage 8
(annotation generation) still run because they depend on physical
measurements / annotation rules that are independent of signal
quality.

Ontology Terms
--------------
None directly.  ``SCD`` carries no unit (channel-count integer);
``PSC`` is dimensionless.  Bridge writes them as
``dyn:Metric_SCD`` / ``dyn:Metric_PSC`` BNode measurements at DQV
serialisation time.

Related Modules
---------------
- :mod:`metrics.evaluator` — sole caller; routes the early-abort
  decision based on the returned ``MetricValue.value``.
- :mod:`metrics.thresholds` — ``SCD_CRITICAL`` / ``PSC_CRITICAL``
  constants + :func:`assess_psc`.

Public API
----------
- :func:`detect_clipping`
- :func:`check_pulse_separation`
"""

import numpy as np

from .dataclasses import MetricValue
from . import thresholds as T


def detect_clipping(
    raw_signals: dict[str, np.ndarray],
    adc_full_scale: float | None = None,
    adc_bits: int | None = None,
    consecutive_threshold: int = 4,
) -> MetricValue:
    """Detect ADC clipping in raw signals.

    Two detection paths:

    * **With ADC metadata** — counts a channel as clipped when at least
      ``consecutive_threshold`` samples sit within one quantisation step
      of either ADC rail (``±adc_full_scale``).
    * **Without ADC metadata** — heuristic fallback: a channel is
      clipped when at least ``consecutive_threshold`` samples sit within
      0.1 % of the channel's signal range from its peak (top or bottom).

    Parameters
    ----------
    raw_signals : dict of str → np.ndarray
        Per-channel raw voltage traces keyed by channel name
        (``'incident'``, ``'reflected'``, ``'transmitted'``).
    adc_full_scale : float or None, optional
        Half-range of the ADC (e.g. 10.0 V for a ±10 V converter).
    adc_bits : int or None, optional
        ADC resolution in bits.  Combined with ``adc_full_scale`` to
        derive the rail-tolerance step.
    consecutive_threshold : int, optional
        Minimum run length (in samples) of rail-adjacent values that
        triggers a clipping flag.  Default 4.

    Returns
    -------
    MetricValue
        ``SCD`` — number of clipped channels.  ``CriticalFail`` /
        ``Critical`` tier when any channel clips, ``NoClipping`` /
        ``Pass`` otherwise.  ``context['clipped_channels']`` lists the
        offending channel names when present.
    """
    if adc_full_scale is None or adc_bits is None:
        # Without ADC metadata, use heuristic: check for runs of identical
        # values at the extremes (top/bottom 0.1% of signal range)
        clipped_channels = 0
        clipped_names = []
        for name, signal in raw_signals.items():
            if signal is None or len(signal) == 0:
                continue
            sig_range = np.ptp(signal)
            if sig_range == 0:
                continue
            threshold = 0.001 * sig_range
            # Check top rail
            top_val = np.max(signal)
            top_mask = np.abs(signal - top_val) < threshold
            if _has_consecutive_run(top_mask, consecutive_threshold):
                clipped_channels += 1
                clipped_names.append(name)
                continue
            # Check bottom rail
            bot_val = np.min(signal)
            bot_mask = np.abs(signal - bot_val) < threshold
            if _has_consecutive_run(bot_mask, consecutive_threshold):
                clipped_channels += 1
                clipped_names.append(name)

        return MetricValue(
            name="SCD",
            value=float(clipped_channels),
            unit=None,
            assessment="CriticalFail" if clipped_channels > 0 else "NoClipping",
            stage=0,
            category="SignalQuality",
            tier="Critical" if clipped_channels > 0 else "Pass",
            context={"clipped_channels": clipped_names} if clipped_names else None,
            skipped=False,
        )

    # With ADC metadata, check against rails
    # adc_full_scale is the ± bound (e.g. 10 V for a ±10 V ADC)
    adc_max = adc_full_scale
    adc_min = -adc_full_scale
    rail_tolerance = (2 * adc_full_scale) / (2 ** adc_bits)

    clipped_channels = 0
    clipped_names = []
    for name, signal in raw_signals.items():
        if signal is None or len(signal) == 0:
            continue
        near_max = np.abs(signal - adc_max) < rail_tolerance
        near_min = np.abs(signal - adc_min) < rail_tolerance
        if (_has_consecutive_run(near_max, consecutive_threshold) or
                _has_consecutive_run(near_min, consecutive_threshold)):
            clipped_channels += 1
            clipped_names.append(name)

    return MetricValue(
        name="SCD",
        value=float(clipped_channels),
        unit=None,
        assessment="CriticalFail" if clipped_channels > 0 else "NoClipping",
        stage=0,
        category="SignalQuality",
        tier="Critical" if clipped_channels > 0 else "Pass",
        context={"clipped_channels": clipped_names} if clipped_names else None,
    )


def check_pulse_separation(
    gauge_to_specimen: float,
    bar_wave_speed: float,
    striker_length: float,
) -> MetricValue:
    """Check that incident and reflected pulses are temporally separable.

    Both round-trip times share the same ``c_bar`` denominator, so the
    ratio simplifies to a length ratio:

        PSC = t_separation / t_pulse = (2 d_gauge / c) / (2 L_striker / c)
            = d_gauge / L_striker

    Values ``≥ 1.0`` mean the gauge sees the incident pulse fully end
    before the reflected pulse begins; below 1.0 the pulses overlap and
    the calculator's strain decomposition is invalid (Stage 0 critical
    failure).

    Parameters
    ----------
    gauge_to_specimen : float
        Distance from incident-bar strain gauge to specimen (m, SI).
    bar_wave_speed : float
        Bar longitudinal wave speed (m/s).  Used only for input
        validation — cancels out of the ratio.
    striker_length : float
        Striker bar length (m, SI).

    Returns
    -------
    MetricValue
        ``PSC`` — separation ratio.  Skipped when ``bar_wave_speed`` or
        ``striker_length`` are non-positive.
    """
    if bar_wave_speed <= 0 or striker_length <= 0:
        return MetricValue(
            name="PSC", value=float('nan'), unit=None,
            assessment="Skipped", stage=0, category="SetupValidation",
            tier="Skipped",
            skipped=True, skip_reason="Invalid bar_wave_speed or striker_length",
        )

    # Both lengths SI, wave speed cancels out: PSC = d_gauge / L_striker
    psc = gauge_to_specimen / striker_length
    assessment, tier = T.assess_psc(psc)

    return MetricValue(
        name="PSC",
        value=psc,
        unit=None,
        assessment=assessment,
        stage=0,
        category="SetupValidation",
        tier=tier,
    )


def _has_consecutive_run(mask: np.ndarray, threshold: int) -> bool:
    """Return ``True`` when ``mask`` has any contiguous run of length ≥ ``threshold``."""
    if not np.any(mask):
        return False
    # Find runs using diff
    changes = np.diff(mask.astype(int))
    starts = np.where(changes == 1)[0] + 1
    ends = np.where(changes == -1)[0] + 1
    # Handle edge cases
    if mask[0]:
        starts = np.concatenate(([0], starts))
    if mask[-1]:
        ends = np.concatenate((ends, [len(mask)]))
    if len(starts) == 0 or len(ends) == 0:
        return False
    run_lengths = ends[:len(starts)] - starts[:len(ends)]
    return np.any(run_lengths >= threshold)
