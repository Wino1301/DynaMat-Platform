"""Stage 2 — Pre-Conditions: GDI, IMR, SRI.

Geometric and impedance checks derived from test setup metadata.
Always computable regardless of Stage 0 status.
"""

import math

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
        specimen_length: Specimen length (mm).
        specimen_diameter: Specimen diameter (mm).
        specimen_poissons_ratio: Poisson's ratio (dimensionless). Defaults to 0.33 if None.
    """
    if specimen_diameter <= 0 or specimen_length <= 0:
        return MetricValue(
            name="GDI", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            skipped=True, skip_reason="Invalid specimen dimensions",
        )

    nu = specimen_poissons_ratio if specimen_poissons_ratio is not None else 0.33
    ld_actual = specimen_length / specimen_diameter
    ld_minimum = math.sqrt(3.0 * nu / 4.0)

    if ld_actual >= ld_minimum:
        assessment = "NearOptimalGeometry"
    else:
        assessment = "InertiaRisk"

    return MetricValue(
        name="GDI", value=ld_actual, unit=None,
        assessment=assessment, stage=2, category="SetupValidation",
        context={"poissons_ratio_used": nu, "ld_minimum_davies_hunter": ld_minimum},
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
        # c = sqrt(E / rho), E in MPa, rho in g/cm³
        # Convert: E (MPa) = E (N/mm²), rho (g/cm³) = rho * 1e-3 (kg/mm³)...
        # Actually: c (m/s) = sqrt(E_Pa / rho_kg_m3)
        # E_Pa = E_MPa * 1e6, rho_kg_m3 = rho_g_cm3 * 1000
        e_pa = specimen_elastic_modulus * 1e6
        rho_kg_m3 = rho_s * 1000
        c_s = math.sqrt(e_pa / rho_kg_m3)

    if c_s is None or rho_s is None or rho_s <= 0 or c_s <= 0:
        return MetricValue(
            name="IMR", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            skipped=True, skip_reason="Specimen density or wave speed unavailable",
        )

    if bar_density <= 0 or bar_wave_speed <= 0 or bar_area <= 0:
        return MetricValue(
            name="IMR", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            skipped=True, skip_reason="Invalid bar properties",
        )

    z_specimen = rho_s * c_s * specimen_area
    z_bar = bar_density * bar_wave_speed * bar_area

    # Unit reconciliation: rho in g/cm³, c in m/s, A in mm²
    # Z = rho * c * A -> the units don't matter for the ratio since both use same units
    imr = z_specimen / z_bar

    return MetricValue(
        name="IMR", value=imr, unit=None,
        assessment=T.assess_imr(imr), stage=2, category="SetupValidation",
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
            skipped=True, skip_reason="Gauge-to-free-end distance unavailable",
        )

    if striker_length <= 0:
        return MetricValue(
            name="SRI", value=float('nan'), unit=None,
            assessment="Skipped", stage=2, category="SetupValidation",
            skipped=True, skip_reason="Invalid striker length",
        )

    sri = gauge_to_free_end / striker_length

    return MetricValue(
        name="SRI", value=sri, unit=None,
        assessment=T.assess_sri(sri), stage=2, category="SetupValidation",
    )
