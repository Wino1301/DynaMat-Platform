"""Stage 2 — Pre-Conditions: GDI / IMR / SRI / DSI / TC.

Role
----
Setup-derived checks that flow purely from test metadata (specimen
geometry, bar properties, gauge geometry) and the aligned pulses.
**Always computable** regardless of Stage 0 status — these metrics
diagnose problems baked into the setup before any signal-derived
gating applies.

* ``GDI`` — Davies-Hunter L/D inertia minimum.
* ``IMR`` — specimen / bar impedance ratio.
* ``SRI`` — secondary-reflection separation.
* ``DSI`` — Pochhammer-Chree dispersion severity (called once per
  pulse; emits ``DSI`` on incident, ``DSI_trs`` on transmitted).
* ``TC`` — bar-to-bar transmission coefficient (elastic-only).

Ontology Terms
--------------
None directly.  Bridge maps to ``dyn:Metric_GDI`` / ``Metric_IMR`` /
``Metric_SRI`` / ``Metric_DSI`` / ``Metric_DSI_trs`` / ``Metric_TC``
BNodes at DQV serialisation time.

Related Modules
---------------
- :mod:`metrics.evaluator` — calls all five (TC only on the elastic
  path).
- :mod:`metrics.thresholds` — ``GDI_OPTIMAL_*`` / ``DSI_*`` / ``SRI_*``
  / ``TC_*`` thresholds + corresponding ``assess_*`` functions.

Public API
----------
- :func:`calculate_geometry_deviation`
- :func:`calculate_impedance_ratio`
- :func:`calculate_secondary_reflection`
- :func:`calculate_dispersion_severity`
- :func:`calculate_transmission_coefficient`
"""

import math

import numpy as np

from .dataclasses import MetricValue
from . import thresholds as T

# TC plateau: the incident's span above this fraction of its peak ...
_TC_SPAN_LEVEL = 0.5
# ... trimmed by this fraction at each end (the central half), clear of the rise and the unload.
_TC_SPAN_TRIM = 0.25


def calculate_geometry_deviation(
    specimen_length: float,
    specimen_diameter: float,
    specimen_poissons_ratio: float | None,
) -> MetricValue:
    """Compute Geometry Deviation Index (GDI).

    Pass/fail check: L/D ≥ sqrt(3·ν/4) (Davies & Hunter, 1963).  The
    reported ``value`` is the actual L/D ratio; the assessment is Pass
    when it meets or exceeds the Davies-Hunter minimum for the
    specimen's Poisson's ratio, Failed otherwise.

    Parameters
    ----------
    specimen_length : float
        Specimen length (m).
    specimen_diameter : float
        Specimen diameter (m).
    specimen_poissons_ratio : float or None
        Poisson's ratio (dimensionless).  Defaults to 0.33 when ``None``
        (typical metal value, used as a fallback for materials missing
        the property).

    Returns
    -------
    MetricValue
        ``GDI`` — actual L/D ratio.  ``context`` carries the
        ``poissons_ratio_used`` and ``ld_minimum_davies_hunter`` so
        consumers can reconstruct the threshold.
    """
    if specimen_diameter <= 0 or specimen_length <= 0:
        return MetricValue(
            name="GDI", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Invalid specimen dimensions",
        )

    nu = specimen_poissons_ratio if specimen_poissons_ratio is not None else 0.33
    ld_actual = specimen_length / specimen_diameter
    ld_minimum = math.sqrt(3.0 * nu / 4.0)

    if ld_actual >= ld_minimum:
        assessment = "NearOptimalGeometry"
        tier = "Pass"
    else:
        assessment = "InertiaRisk"
        tier = "Failed"

    return MetricValue(
        name="GDI", value=ld_actual, unit=None,
        assessment=assessment, stage=2, category="SetupValidation",
        tier=tier, context={"poissons_ratio_used": nu, "ld_minimum_davies_hunter": ld_minimum},
    )


def calculate_impedance_ratio(
    specimen_density: float | None,
    specimen_wave_speed: float | None,
    specimen_area: float,
    specimen_elastic_modulus: float | None,
    bar_density: float,
    bar_wave_speed: float,
    bar_area: float,
) -> MetricValue:
    """Compute Impedance Mismatch Ratio (IMR).

    Acoustic-impedance ratio between specimen and bar, computed in SI:

        β = (ρ_s · c_s · A_s) / (ρ_b · c_b · A_b)

    When ``specimen_wave_speed`` is missing, derives it from
    ``c_s = sqrt(E_s / ρ_s)`` (1-D wave speed).  Returns a skipped
    metric when neither path yields a positive c_s or any bar property
    is non-positive.

    Parameters
    ----------
    specimen_density : float or None
        Specimen density (kg/m³).
    specimen_wave_speed : float or None
        Specimen 1-D wave speed (m/s); derived from E/ρ when ``None``.
    specimen_area : float
        Specimen cross-section (m²).
    specimen_elastic_modulus : float or None
        Specimen Young's modulus (Pa); used only for the c_s derivation.
    bar_density : float
        Bar density (kg/m³).
    bar_wave_speed : float
        Bar 1-D wave speed (m/s).
    bar_area : float
        Bar cross-section (m²).

    Returns
    -------
    MetricValue
        ``IMR`` — dimensionless.  Tier from ``T.assess_imr``: ``< 0.1``
        ``HighlyMismatched`` Failed; ``0.1–0.5`` ``ModeratelyMismatched``
        Acceptable; ``0.5–2.0`` ``WellMatched`` Pass; ``≥ 2.0``
        ``SpecimenDominant`` Failed.
    """
    # Derive specimen wave speed if not directly available
    c_s = specimen_wave_speed
    rho_s = specimen_density

    if c_s is None and specimen_elastic_modulus is not None and rho_s is not None and rho_s > 0:
        # c (m/s) = sqrt(E_Pa / rho_kg_m3) — inputs already in SI
        e_pa = specimen_elastic_modulus
        rho_kg_m3 = rho_s
        c_s = math.sqrt(e_pa / rho_kg_m3)

    if c_s is None or rho_s is None or rho_s <= 0 or c_s <= 0:
        return MetricValue(
            name="IMR", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Specimen density or wave speed unavailable",
        )

    if bar_density <= 0 or bar_wave_speed <= 0 or bar_area <= 0:
        return MetricValue(
            name="IMR", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Invalid bar properties",
        )

    z_specimen = rho_s * c_s * specimen_area
    z_bar = bar_density * bar_wave_speed * bar_area

    # Unit reconciliation: all SI (rho in kg/m³, c in m/s, A in m²)
    # Z = rho * c * A -> the units cancel in the ratio
    imr = z_specimen / z_bar

    assessment, tier = T.assess_imr(imr)
    return MetricValue(
        name="IMR", value=imr, unit=None,
        assessment=assessment, stage=2, category="SetupValidation",
        tier=tier,
    )


def calculate_secondary_reflection(
    gauge_to_free_end: float | None,
    bar_wave_speed: float,
    striker_length: float,
) -> MetricValue:
    """Compute Secondary Reflection Index (SRI).

    Same length-ratio simplification as ``PSC`` (Stage 0): both round-
    trip times share ``c_bar`` so ``SRI = d_free / L_striker``.  The
    metric flags whether the gauge sees a secondary free-end reflection
    overlap with the primary pulse.

    Parameters
    ----------
    gauge_to_free_end : float or None
        Distance from incident-bar gauge to the bar's free end (m).
        Skipped when ``None``.
    bar_wave_speed : float
        Bar wave speed (m/s) — used only for input validation.
    striker_length : float
        Striker length (m).

    Returns
    -------
    MetricValue
        ``SRI`` — dimensionless.  Tier from ``T.assess_sri``: ``> 1.5``
        Pass; ``1.0–1.5`` Acceptable; ``≤ 1.0`` Failed (overlap).
    """
    if gauge_to_free_end is None:
        return MetricValue(
            name="SRI", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Gauge-to-free-end distance unavailable",
        )

    if striker_length <= 0:
        return MetricValue(
            name="SRI", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Invalid striker length",
        )

    sri = gauge_to_free_end / striker_length

    assessment, tier = T.assess_sri(sri)
    return MetricValue(
        name="SRI", value=sri, unit=None,
        assessment=assessment, stage=2, category="SetupValidation",
        tier=tier,
    )


def calculate_dispersion_severity(
    pulse: np.ndarray,
    time: np.ndarray,
    bar_diameter: float,
    bar_wave_speed: float,
    metric_name: str = "DSI",
) -> MetricValue:
    """Compute Dispersion Severity Index (DSI) from measured rise time.

    Pochhammer-Chree wave-dispersion proxy:

        DSI = d_bar / λ_dominant
        λ_dominant = c_bar · t_rise

    where ``t_rise`` is the 10 %–85 % rise time of the pulse (matches
    the convention used by :class:`PulseDetector`).  Call once per
    pulse of interest — the evaluator runs it on the incident pulse
    (``metric_name="DSI"``) and on the transmitted pulse
    (``metric_name="DSI_trs"``).

    Parameters
    ----------
    pulse : np.ndarray
        Aligned pulse strain trace (dimensionless).
    time : np.ndarray
        Time vector (s, SI).
    bar_diameter : float
        Bar diameter (m, SI).
    bar_wave_speed : float
        Bar longitudinal wave speed (m/s).
    metric_name : str, optional
        Metric name — typically ``"DSI"`` or ``"DSI_trs"``.

    Returns
    -------
    MetricValue
        DSI — dimensionless.  Tier from ``T.assess_dsi``.  ``context``
        carries ``rise_time_s`` + ``lambda_dominant_m`` for downstream
        introspection.
    """
    if bar_diameter <= 0 or bar_wave_speed <= 0:
        return MetricValue(
            name=metric_name, value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Invalid bar diameter or wave speed",
        )

    if pulse is None or len(pulse) < 10:
        return MetricValue(
            name=metric_name, value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="No pulse data",
        )

    abs_pulse = np.abs(pulse)
    peak = np.max(abs_pulse)
    if peak <= 0:
        return MetricValue(
            name=metric_name, value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Zero pulse amplitude",
        )

    # Rise time: 10% to 85% of peak (matches PulseDetector convention)
    threshold_low = 0.10 * peak
    threshold_high = 0.85 * peak

    idx_low = np.argmax(abs_pulse >= threshold_low)
    idx_high = np.argmax(abs_pulse >= threshold_high)

    if idx_high <= idx_low or idx_high >= len(time):
        return MetricValue(
            name=metric_name, value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Cannot determine pulse rise time",
        )

    # Rise time in seconds (time vector is in s)
    t_rise_sec = time[idx_high] - time[idx_low]

    if t_rise_sec <= 0:
        return MetricValue(
            name=metric_name, value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Zero rise time",
        )

    # lambda_dominant = c_bar (m/s) * t_rise (s) -> meters
    lambda_dom = bar_wave_speed * t_rise_sec
    # bar_diameter already in meters
    d_bar_m = bar_diameter
    dsi = d_bar_m / lambda_dom

    assessment, tier = T.assess_dsi(dsi)
    return MetricValue(
        name=metric_name, value=dsi, unit=None,
        assessment=assessment, stage=2, category="SetupValidation",
        tier=tier, context={"rise_time_s": float(t_rise_sec), "lambda_dominant_m": lambda_dom},
    )


def calculate_transmission_coefficient(
    aligned_incident: np.ndarray,
    aligned_transmitted: np.ndarray,
) -> MetricValue:
    """Compute Transmission Coefficient (TC) for elastic bar-to-bar tests.

        TC = mean(|transmitted|) / mean(|incident|)  over the plateau

    The plateau is the central half of the incident's span above 50 %
    of its peak, taken at the same samples on both aligned pulses.
    For identical bars in perfect contact TC ≈ 1.0.  Values below 1.0
    indicate energy loss at the interface (misalignment, surface
    finish, impedance mismatch); values above 1.0 suggest measurement
    error or gauge gain mismatch.

    A plateau ratio, not a peak ratio (since 2026-11-23): an unshaped
    incident pulse rings on its plateau (peak / plateau up to 1.15 on
    the 0.25 in DCS bars at 12-14 m/s) while the transmitted pulse
    arrives smooth, so the peak ratio read 0.85-0.94 on shots whose
    plateaus transmit 0.96-0.97 (``ELASTIC_SHPB_20261120_*``).

    Parameters
    ----------
    aligned_incident : np.ndarray
        Aligned incident pulse (dimensionless strain).
    aligned_transmitted : np.ndarray
        Aligned transmitted pulse (dimensionless strain).

    Returns
    -------
    MetricValue
        ``TC`` — dimensionless.  Tier from ``T.assess_tc``: ``0.95–1.05``
        Pass; ``0.90–1.10`` Acceptable; outside Failed.  ``context``
        carries the plateau means, the plateau's sample range and the
        per-pulse peak amplitudes.
    """
    if aligned_incident is None or len(aligned_incident) < 10:
        return MetricValue(
            name="TC", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Insufficient incident data",
        )

    if aligned_transmitted is None or len(aligned_transmitted) < 10:
        return MetricValue(
            name="TC", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Insufficient transmitted data",
        )

    abs_inc = np.abs(np.asarray(aligned_incident, dtype=float))
    abs_trs = np.abs(np.asarray(aligned_transmitted, dtype=float))
    peak_inc = float(np.max(abs_inc))
    peak_trs = float(np.max(abs_trs))

    if peak_inc <= 0:
        return MetricValue(
            name="TC", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Zero incident amplitude",
        )

    above = np.flatnonzero(abs_inc >= _TC_SPAN_LEVEL * peak_inc)
    span = int(above[-1] - above[0])
    start = int(above[0]) + int(_TC_SPAN_TRIM * span)
    end = min(int(above[-1]) - int(_TC_SPAN_TRIM * span) + 1, len(abs_trs))
    plateau_inc = float(np.mean(abs_inc[start:end]))
    plateau_trs = float(np.mean(abs_trs[start:end]))

    tc = plateau_trs / plateau_inc

    assessment, tier = T.assess_tc(tc)
    return MetricValue(
        name="TC", value=tc, unit=None,
        assessment=assessment, stage=2, category="SetupValidation",
        tier=tier,
        context={
            "plateau_incident": plateau_inc, "plateau_transmitted": plateau_trs,
            "plateau_start_idx": start, "plateau_end_idx": end,
            "peak_incident": peak_inc, "peak_transmitted": peak_trs,
        },
    )
