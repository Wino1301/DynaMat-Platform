"""Stage 1 — Signal Quality: BQI (Baseline) + FSR (Full-Scale Range).

Role
----
Pre-pulse signal-quality metrics that gate the validity of the
calculator's per-pulse computations.  ``BQI`` reads the baseline
quality (offset + drift) from the pre-trigger samples; ``FSR`` reads
how much of the ADC's full-scale range the pulse actually occupies.

Both produce **lists** of :class:`MetricValue` because they fan out
per channel: BQI emits ``BQI_offset`` + ``BQI_drift``, FSR emits one
``FSR_<suffix>`` per channel (``inc`` / ``ref`` / ``trs``).

Ontology Terms
--------------
None directly — values flow through DQV BNodes named
``dyn:Metric_BQI_*`` and ``dyn:Metric_FSR_*``.

Related Modules
---------------
- :mod:`metrics.evaluator` — sole caller; runs only when Stage 0 did
  not flag a critical failure.
- :mod:`metrics.thresholds` — ``BQI_GOOD`` / ``BQI_ACCEPTABLE``
  cutoffs.

Public API
----------
- :func:`assess_baseline_quality`
- :func:`assess_range_utilization`
"""

import numpy as np

from .dataclasses import MetricValue
from . import thresholds as T


def assess_baseline_quality(
    raw_signals: dict[str, np.ndarray],
    pulse_start_idx: int,
    adc_full_scale: float | None = None,
) -> list[MetricValue]:
    """Compute BQI_offset + BQI_drift from the pre-trigger region.

    The pre-trigger region is samples ``[0:pulse_start_idx]`` (with a
    100-sample minimum to provide statistical leverage even on short
    files).  Values are aggregated across channels — the worst (largest)
    offset and worst drift wins.

    Parameters
    ----------
    raw_signals : dict of str → np.ndarray
        Per-channel raw voltage traces.
    pulse_start_idx : int
        Detected pulse-start index — everything before this is baseline.
    adc_full_scale : float or None, optional
        ADC half-range for normalisation.  When ``None`` the per-channel
        peak amplitude is used as the normalisation denominator instead.

    Returns
    -------
    list of MetricValue
        ``[BQI_offset, BQI_drift]``.  Both metrics share the same
        ``Good`` / ``Acceptable`` / ``BaselineProblem``-or-``DriftProblem``
        tier mapping driven by ``BQI_GOOD`` / ``BQI_ACCEPTABLE`` from
        :mod:`thresholds`.
    """
    if adc_full_scale is None:
        # Skip if no ADC metadata — but try using signal range as proxy
        # Use max peak across all channels as normalization
        max_peak = 0.0
        for signal in raw_signals.values():
            if signal is not None and len(signal) > 0:
                max_peak = max(max_peak, np.max(np.abs(signal)))
        if max_peak <= 0:
            return [
                MetricValue(name="BQI_offset", value=float('nan'), unit=None,
                            assessment="Skipped", stage=1, category="SignalQuality",
                            tier="Skipped",
                            skipped=True, skip_reason="No valid signals"),
                MetricValue(name="BQI_drift", value=float('nan'), unit=None,
                            assessment="Skipped", stage=1, category="SignalQuality",
                            tier="Skipped",
                            skipped=True, skip_reason="No valid signals"),
            ]
        normalization = max_peak
    else:
        normalization = adc_full_scale

    # Aggregate across all channels (worst case)
    max_offset = 0.0
    max_drift = 0.0

    for name, signal in raw_signals.items():
        if signal is None or len(signal) == 0:
            continue

        pre_trigger = signal[:max(pulse_start_idx, 100)]
        if len(pre_trigger) < 10:
            continue

        # Offset: |mean(pre-trigger)| / normalization
        offset = abs(np.mean(pre_trigger)) / normalization
        max_offset = max(max_offset, offset)

        # Drift: |slope * T_pulse| / normalization
        x = np.arange(len(pre_trigger))
        if len(x) > 1:
            slope = np.polyfit(x, pre_trigger, 1)[0]
            # Extrapolate drift over estimated pulse duration
            pulse_duration_samples = max(10000, pulse_start_idx)
            drift = abs(slope * pulse_duration_samples) / normalization
            max_drift = max(max_drift, drift)

    # Assess
    offset_assessment = "Good" if max_offset < T.BQI_GOOD else (
        "Acceptable" if max_offset < T.BQI_ACCEPTABLE else "BaselineProblem")
    drift_assessment = "Good" if max_drift < T.BQI_GOOD else (
        "Acceptable" if max_drift < T.BQI_ACCEPTABLE else "DriftProblem")

    def _bqi_tier(a: str) -> str:
        return "Pass" if a == "Good" else ("Acceptable" if a == "Acceptable" else "Failed")

    return [
        MetricValue(name="BQI_offset", value=max_offset, unit=None,
                    assessment=offset_assessment, stage=1, category="SignalQuality",
                    tier=_bqi_tier(offset_assessment)),
        MetricValue(name="BQI_drift", value=max_drift, unit=None,
                    assessment=drift_assessment, stage=1, category="SignalQuality",
                    tier=_bqi_tier(drift_assessment)),
    ]


def assess_range_utilization(
    raw_signals: dict[str, np.ndarray],
    adc_full_scale: float | None = None,
) -> list[MetricValue]:
    """Compute FSR (Full-Scale Range utilisation) per channel.

    For each of the three SHPB channels:

        FSR_i = max(|V_i|) / V_full_scale

    Banding (per-channel):

    * ``> 0.95`` — ``NearClipping`` / Failed
    * ``0.50 – 0.95`` — ``GoodUtilization`` / Pass
    * ``0.20 – 0.50`` — ``LowUtilization`` / Acceptable
    * ``< 0.20`` — ``VeryLowUtilization`` / Failed

    Parameters
    ----------
    raw_signals : dict of str → np.ndarray
        Per-channel raw voltage traces; missing channels yield a
        skipped FSR slot.
    adc_full_scale : float or None, optional
        ADC half-range.  Without this metadata FSR cannot be computed —
        all three slots are skipped.

    Returns
    -------
    list of MetricValue
        ``[FSR_inc, FSR_ref, FSR_trs]`` in fixed channel order.
    """
    if adc_full_scale is None:
        # Cannot compute FSR without ADC metadata
        results = []
        for suffix in ['inc', 'ref', 'trs']:
            results.append(MetricValue(
                name=f"FSR_{suffix}", value=float('nan'), unit=None,
                assessment="Skipped", stage=1, category="SignalQuality",
                tier="Skipped",
                skipped=True, skip_reason="ADC full-scale range unavailable",
            ))
        return results

    channel_map = {'incident': 'inc', 'reflected': 'ref', 'transmitted': 'trs'}
    results = []

    for channel_name, suffix in channel_map.items():
        signal = raw_signals.get(channel_name)
        if signal is None or len(signal) == 0:
            results.append(MetricValue(
                name=f"FSR_{suffix}", value=float('nan'), unit=None,
                assessment="Skipped", stage=1, category="SignalQuality",
                tier="Skipped",
                skipped=True, skip_reason=f"No {channel_name} signal",
            ))
            continue

        # adc_full_scale is the ± bound (e.g. 10 V for a ±10 V ADC)
        fsr = np.max(np.abs(signal)) / adc_full_scale

        if fsr > 0.95:
            assessment, tier = "NearClipping", "Failed"
        elif fsr > 0.5:
            assessment, tier = "GoodUtilization", "Pass"
        elif fsr > 0.2:
            assessment, tier = "LowUtilization", "Acceptable"
        else:
            assessment, tier = "VeryLowUtilization", "Failed"

        results.append(MetricValue(
            name=f"FSR_{suffix}", value=fsr, unit=None,
            assessment=assessment, stage=1, category="SignalQuality",
            tier=tier,
        ))

    return results
