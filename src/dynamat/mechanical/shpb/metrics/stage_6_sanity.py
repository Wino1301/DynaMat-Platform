"""Stage 6 — Global Sanity: SNR_trs / TailTruncation / ATR / CPI / WHR_SNR.

Role
----
Broad post-pulse sanity checks ranging from transmitted-signal SNR,
through signal-truncation detection and adiabatic-temperature-rise
estimation, to specimen-bar contact persistence and the work-
hardening-rate noise diagnostic.  All five metrics run in the
post-critical-failure path of :func:`evaluator.evaluate_all`.

* ``SNR_trs`` — transmitted-pulse signal-to-noise ratio (dB).
* ``TailTruncation`` — fraction of peak amplitude remaining where the
  analysed (aligned) transmitted trace ends: non-zero means the
  segment cut the pulse before it unloaded.
* ``ATR`` — adiabatic temperature rise estimate (K, Informational).
* ``CPI`` — contact persistence index (fraction of pulse window
  with non-negative output-face velocity).
* ``WHR_SNR`` — work-hardening-rate signal-to-noise ratio (dB,
  derived-series quality).

Ontology Terms
--------------
- ``SNR_trs`` and ``WHR_SNR`` carry ``unit:DeciB``.
- ``ATR`` carries ``unit:K``.
- Others dimensionless.

Related Modules
---------------
- :mod:`metrics.evaluator` — sole caller.
- :mod:`metrics.thresholds` — ``SNR_TRS_*`` / ``ATR_*`` /
  ``TAIL_TRUNCATION_THRESHOLD`` / ``CPI_*`` / ``WHR_SNR_*`` thresholds
  + ``T.TAYLOR_QUINNEY_BETA`` (the calculator's β default).

Public API
----------
- :func:`calculate_transmitted_snr`
- :func:`check_tail_truncation`
- :func:`calculate_adiabatic_temperature_rise`
- :func:`calculate_contact_persistence`
- :func:`calculate_whr_snr`
"""

import math

import numpy as np

from .dataclasses import MetricValue, ScienceWindow
from . import thresholds as T


def calculate_transmitted_snr(
    raw_signals: dict[str, np.ndarray],
    transmitted_strain: np.ndarray | None,
    pulse_start_idx: int,
    pulse_end_idx: int,
) -> MetricValue:
    """Compute SNR_trs: Transmitted signal-to-noise ratio in dB.

    SNR = 10 * log10(signal_power / noise_power)

    Uses the calculator-output transmitted strain array (not raw voltages)
    so that pulse_start_idx/pulse_end_idx indices are consistent.
    Noise is measured from the pre-pulse baseline region.
    """
    # Prefer calculator-output strain (indices match pulse boundaries)
    signal = transmitted_strain
    if signal is None or len(signal) == 0:
        # Fall back to raw signal
        signal = raw_signals.get('transmitted')
    if signal is None or len(signal) == 0:
        return MetricValue(
            name="SNR_trs", value=float('nan'), unit="unit:DeciB",
            assessment="Skipped", stage=6, category="GlobalSanity",
            tier="Skipped",
            skipped=True, skip_reason="No transmitted signal",
        )

    # Pre-trigger noise: baseline before pulse start
    noise_end = max(pulse_start_idx, 10)
    pre_trigger = signal[:noise_end]

    if len(pre_trigger) < 10:
        return MetricValue(
            name="SNR_trs", value=float('nan'), unit="unit:DeciB",
            assessment="Skipped", stage=6, category="GlobalSanity",
            tier="Skipped",
            skipped=True, skip_reason="Insufficient pre-trigger data",
        )

    # Use variance (mean-subtracted) for noise to handle DC offset
    noise_var = np.var(pre_trigger)
    if noise_var <= 0:
        return MetricValue(
            name="SNR_trs", value=100.0, unit="unit:DeciB",
            assessment="GoodSNR", stage=6, category="GlobalSanity",
            tier="Pass",
        )

    # Signal power in pulse region
    pulse_signal = signal[pulse_start_idx:pulse_end_idx]
    if len(pulse_signal) < 10:
        return MetricValue(
            name="SNR_trs", value=float('nan'), unit="unit:DeciB",
            assessment="Skipped", stage=6, category="GlobalSanity",
            tier="Skipped",
            skipped=True, skip_reason="Insufficient pulse data",
        )

    signal_power = np.mean(pulse_signal**2)

    if signal_power <= 0:
        snr_db = 0.0
    else:
        snr_db = 10.0 * math.log10(signal_power / noise_var)

    assessment, tier = T.assess_snr(snr_db)
    return MetricValue(
        name="SNR_trs", value=snr_db, unit="unit:DeciB",
        assessment=assessment, stage=6, category="GlobalSanity",
        tier=tier,
    )


def check_tail_truncation(
    aligned_transmitted: np.ndarray,
    pulse_end_idx: int,
) -> MetricValue:
    """Check for incomplete strain integration due to signal truncation.

    Measures the residual amplitude at *pulse_end_idx* (the mean of
    ``|pulse|`` over the 21 samples ending there) as a fraction of the
    peak amplitude.

    Parameters
    ----------
    aligned_transmitted : np.ndarray
        The aligned transmitted pulse, the whole analysed trace.
    pulse_end_idx : int
        Where the analysed trace ends: the last sample holding signal
        (the evaluator passes the trace's end, minus the zero fill a
        negative alignment shift adds).

    Returns
    -------
    MetricValue
        ``TailTruncation``; ``TailTruncated`` / ``Failed`` at or above
        ``TAIL_TRUNCATION_THRESHOLD`` (2 % of peak).

    Notes
    -----
    Until 2026-10-13 the evaluator passed the slice
    ``[front_idx, front_idx + pulse_points]``, i.e. the incident's front
    plus the nominal duration ``2L/C``.  A shaped pulse lasts longer
    than ``2L/C`` (it adds the rise), so that end fell mid-pulse and the
    metric failed every aligned test of the 2026-10-13 corpus (145 of
    145; 98.6 % of stored cards).  Read at the analysed trace's end it
    fails 40 of 145: on 27 the transmitted pulse never falls below 5 %
    of its peak inside the 25 000-sample segment (a real cut), on 13 a
    later wave reaches the segment end.
    """
    if aligned_transmitted is None or len(aligned_transmitted) == 0:
        return MetricValue(
            name="TailTruncation", value=float('nan'), unit=None,
            assessment="Skipped", stage=6, category="GlobalSanity",
            tier="Skipped",
            skipped=True, skip_reason="No transmitted pulse data",
        )

    peak = np.max(np.abs(aligned_transmitted))
    if peak <= 0:
        return MetricValue(
            name="TailTruncation", value=0.0, unit=None,
            assessment="NoResidual", stage=6, category="GlobalSanity",
            tier="Pass",
        )

    # Check amplitude at end of pulse window
    end_idx = min(pulse_end_idx, len(aligned_transmitted) - 1)
    # Average over last few points for robustness
    tail_region = aligned_transmitted[max(0, end_idx - 20):end_idx + 1]
    residual = np.mean(np.abs(tail_region)) / peak

    if residual < T.TAIL_TRUNCATION_THRESHOLD:
        assessment = "NoResidual"
        tier = "Pass"
    else:
        assessment = "TailTruncated"
        tier = "Failed"

    return MetricValue(
        name="TailTruncation", value=residual, unit=None,
        assessment=assessment, stage=6, category="GlobalSanity",
        tier=tier,
    )


def calculate_adiabatic_temperature_rise(
    stress_1w: np.ndarray,
    strain_1w: np.ndarray,
    specimen_density: float | None,
    specimen_specific_heat: float | None,
    taylor_quinney_beta: float = T.TAYLOR_QUINNEY_BETA,
    temp_rise_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute ATR: estimated adiabatic temperature rise (K).

    dT = beta / (rho * Cp) * integral(sigma * d_epsilon)

    Args:
        stress_1w: 1-wave stress (Pa).
        strain_1w: 1-wave strain (dimensionless).
        specimen_density: Density (kg/m³).
        specimen_specific_heat: Specific heat capacity (J/(kg·K)).
        taylor_quinney_beta: Taylor-Quinney coefficient (default 0.9).
    """
    if specimen_density is None or specimen_specific_heat is None:
        return MetricValue(
            name="ATR", value=float('nan'), unit="unit:K",
            assessment="Skipped", stage=6, category="DeformationMode",
            tier="Skipped",
            skipped=True, skip_reason="Specimen density or specific heat unavailable",
        )

    if specimen_density <= 0 or specimen_specific_heat <= 0:
        return MetricValue(
            name="ATR", value=float('nan'), unit="unit:K",
            assessment="Skipped", stage=6, category="DeformationMode",
            tier="Skipped",
            skipped=True, skip_reason="Invalid density or specific heat",
        )

    if stress_1w is None or strain_1w is None or len(stress_1w) < 10:
        return MetricValue(
            name="ATR", value=float('nan'), unit="unit:K",
            assessment="Skipped", stage=6, category="DeformationMode",
            tier="Skipped",
            skipped=True, skip_reason="Insufficient stress-strain data",
        )

    # All inputs in SI: stress in Pa, rho in kg/m³, Cp in J/(kg·K)
    # dT = beta * integral(sigma_Pa * d_eps) / (rho_kg_m3 * Cp)
    plastic_work = np.trapezoid(np.abs(stress_1w), strain_1w)  # Pa * dimensionless = Pa
    plastic_work_pa = plastic_work  # already in Pa

    rho_kg_m3 = specimen_density  # already in kg/m³
    delta_t = taylor_quinney_beta * plastic_work_pa / (rho_kg_m3 * specimen_specific_heat)

    # temp_rise_rel_unc from calculator already includes SED + density + Cp terms.
    # It does NOT include Taylor-Quinney β uncertainty — β is treated as exact
    # (model assumption) in the calculator, consistent with standard practice.
    uncertainty = delta_t * temp_rise_rel_unc if temp_rise_rel_unc > 0 else None

    return MetricValue(
        name="ATR", value=delta_t, unit="unit:K",
        assessment="Informational", stage=6, category="DeformationMode",
        tier="Informational",
        uncertainty=uncertainty,
    )


def calculate_contact_persistence(
    output_face_velocity: np.ndarray | None,
    pulse_start_idx: int,
    pulse_end_idx: int,
    velocity_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute CPI: fraction of pulse window where output face velocity ≥ 0.

    In compression, the specimen must maintain contact with the transmission
    bar. Negative output face velocity indicates specimen-bar separation,
    which invalidates the transmitted pulse and all stress calculations.

    Uncertainty is reported as the fraction of points where |v₂| falls
    within measurement noise of zero (ambiguous contact).

    References:
        Lifshitz & Leber (1994), Int. J. Impact Eng. 15(6).
        Song & Chen (2004), Exp. Mechanics 44(3).
        Frew, Forrestal & Chen (2002), J. Appl. Mechanics 69(4).
    """
    if output_face_velocity is None or len(output_face_velocity) == 0:
        return MetricValue(
            name="CPI", value=float('nan'), unit=None,
            assessment="Skipped", stage=6, category="DerivedSeriesQuality",
            tier="Skipped",
            skipped=True, skip_reason="No output face velocity data",
        )

    v2 = output_face_velocity[pulse_start_idx:pulse_end_idx]
    n = len(v2)
    if n < 10:
        return MetricValue(
            name="CPI", value=float('nan'), unit=None,
            assessment="Skipped", stage=6, category="DerivedSeriesQuality",
            tier="Skipped",
            skipped=True, skip_reason="Insufficient pulse data",
        )

    cpi = float(np.sum(v2 >= 0) / n)

    # Uncertainty: fraction of ambiguous points (|v₂| within noise of zero)
    uncertainty = None
    if velocity_rel_unc > 0:
        peak_v2 = np.max(np.abs(v2))
        if peak_v2 > 0:
            noise_threshold = velocity_rel_unc * peak_v2
            ambiguous = np.sum(np.abs(v2) < noise_threshold)
            uncertainty = float(ambiguous / n)

    assessment, tier = T.assess_cpi(cpi)
    return MetricValue(
        name="CPI", value=cpi, unit=None,
        assessment=assessment, stage=6, category="DerivedSeriesQuality",
        tier=tier,
        uncertainty=uncertainty,
        context={"n_points": n},
    )


def calculate_whr_snr(
    whr_1w: np.ndarray | None,
    science_window: ScienceWindow | None,
) -> MetricValue:
    """Compute WHR_SNR: signal-to-noise ratio of work hardening rate (dB).

    θ = dσ/dε is a derivative that amplifies noise invisible in stress-strain.
    Low WHR_SNR flags base-data quality issues that reveal themselves only
    in the derivative — critical for Kocks-Mecking analysis and PINN
    hardening parameter extraction.

    Method: Low-pass filter θ at 1/10 of science window length, compute
    SNR = 20 × log₁₀(RMS_filtered / RMS_residual).

    Uncertainty: standard SNR estimator variance ≈ 4.34/√N dB.

    References:
        Follansbee & Kocks (1988), Acta Metallurgica 36(1).
        Rusinek & Klepaczko (2001), J. Mech. Phys. Solids 49(7).
    """
    if science_window is None or whr_1w is None:
        return MetricValue(
            name="WHR_SNR", value=float('nan'), unit="unit:DeciB",
            assessment="Skipped", stage=6, category="DerivedSeriesQuality",
            tier="Skipped",
            skipped=True, skip_reason="Missing WHR data or science window",
        )

    theta = whr_1w[science_window.start_idx:science_window.end_idx]
    n = len(theta)
    if n < 20:
        return MetricValue(
            name="WHR_SNR", value=float('nan'), unit="unit:DeciB",
            assessment="Skipped", stage=6, category="DerivedSeriesQuality",
            tier="Skipped",
            skipped=True, skip_reason="Insufficient data in window",
        )

    # Low-pass filter: moving average with window = N/10
    kernel_size = max(3, n // 10)
    kernel = np.ones(kernel_size) / kernel_size
    # Pad to preserve length (reflect mode avoids edge artifacts)
    padded = np.pad(theta, (kernel_size // 2, kernel_size // 2), mode='reflect')
    filtered = np.convolve(padded, kernel, mode='valid')[:n]

    residual = theta - filtered

    rms_signal = math.sqrt(np.mean(filtered**2))
    rms_noise = math.sqrt(np.mean(residual**2))

    if rms_noise <= 0:
        # Perfect signal — cap at 100 dB
        snr_db = 100.0
    elif rms_signal <= 0:
        snr_db = 0.0
    else:
        snr_db = 20.0 * math.log10(rms_signal / rms_noise)

    # Statistical estimator uncertainty: 4.34/sqrt(N) dB
    uncertainty = 4.34 / math.sqrt(n)

    assessment, tier = T.assess_whr_snr(snr_db)
    return MetricValue(
        name="WHR_SNR", value=snr_db, unit="unit:DeciB",
        assessment=assessment, stage=6, category="DerivedSeriesQuality",
        tier=tier,
        uncertainty=uncertainty,
        context={"n_points": n, "kernel_size": kernel_size},
    )
