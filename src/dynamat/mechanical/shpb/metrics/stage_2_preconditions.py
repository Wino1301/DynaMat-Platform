"""Stage 2 — Pre-Conditions: GDI, IMR, SRI, DSI, TC.

Geometric, impedance, and dispersion checks derived from test setup metadata.
Always computable regardless of Stage 0 status.
"""

import math

import numpy as np

from .dataclasses import MetricValue
from . import thresholds as T


def calculate_geometry_deviation(
    specimen_length: float,
    specimen_diameter: float,
    specimen_poissons_ratio: float | None,
) -> MetricValue:
    """Compute Geometry Deviation Index (GDI).

    Pass/fail check: L/D >= sqrt(3*nu/4)  (Davies & Hunter, 1963).

    The reported value is the actual L/D ratio. The assessment is Pass
    if L/D meets or exceeds the Davies-Hunter minimum for the specimen's
    Poisson's ratio, Fail otherwise.

    Args:
        specimen_length: Specimen length (m).
        specimen_diameter: Specimen diameter (m).
        specimen_poissons_ratio: Poisson's ratio (dimensionless). Defaults to 0.33 if None.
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

    beta = (rho_s * c_s * A_s) / (rho_b * c_b * A_b)

    If specimen_wave_speed is not provided, derives from E/rho.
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

    SRI = t_secondary / t_pulse
    where t_secondary = 2 * d_free / c_bar, t_pulse = 2 * L_striker / c_bar

    Simplifies to: SRI = d_free / L_striker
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

    DSI = d_bar / lambda_dominant
    where lambda_dominant = c_bar * t_rise
    t_rise = time from 10% to 85% of peak pulse amplitude.

    Call once per pulse of interest (incident, transmitted).

    Args:
        pulse: Aligned pulse array.
        time: Time vector (s).
        bar_diameter: Bar diameter (m).
        bar_wave_speed: Bar longitudinal wave speed (m/s).
        metric_name: Metric name for the result (e.g. "DSI", "DSI_trs").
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

    TC = peak(|transmitted|) / peak(|incident|)

    For identical bars in perfect contact TC ≈ 1.0.  Values below 1.0
    indicate energy loss at the interface (misalignment, surface finish,
    impedance mismatch).  Values above 1.0 suggest measurement error or
    gauge gain mismatch.

    Args:
        aligned_incident: Aligned incident pulse (dimensionless strain).
        aligned_transmitted: Aligned transmitted pulse (dimensionless strain).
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

    peak_inc = float(np.max(np.abs(aligned_incident)))
    peak_trs = float(np.max(np.abs(aligned_transmitted)))

    if peak_inc <= 0:
        return MetricValue(
            name="TC", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            tier="Skipped", skipped=True, skip_reason="Zero incident amplitude",
        )

    tc = peak_trs / peak_inc

    assessment, tier = T.assess_tc(tc)
    return MetricValue(
        name="TC", value=tc, unit=None,
        assessment=assessment, stage=2, category="SetupValidation",
        tier=tier,
        context={"peak_incident": peak_inc, "peak_transmitted": peak_trs},
    )
