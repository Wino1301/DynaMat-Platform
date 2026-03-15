"""Stage 5 — Conservation: E_bal, MCI, EAE, KEI.

Full-pulse integration metrics for energy and momentum conservation.
"""

import math

import numpy as np

from .dataclasses import MetricValue
from . import thresholds as T


def _wave_energy(strain: np.ndarray, bar_area: float, bar_wave_speed: float,
                 bar_elastic_modulus: float, dt_sec: float) -> float:
    """Compute wave energy: E = A_b * c_b * E_b * integral(eps²) * dt.

    Args:
        strain: Strain array (dimensionless).
        bar_area: Bar cross-section (mm²).
        bar_wave_speed: Bar wave speed (m/s).
        bar_elastic_modulus: Bar elastic modulus (MPa).
        dt_sec: Time step (seconds).

    Returns:
        Energy in N·mm (= 1e-3 J).
    """
    # A_b(mm²) × c_b(mm/s) × E_b(N/mm²) × Σ(ε²) × dt(s) = N·mm
    c_b_mm = bar_wave_speed * 1000.0  # m/s -> mm/s
    return bar_area * c_b_mm * bar_elastic_modulus * np.sum(strain**2) * dt_sec


def _residual_kinetic_energy(
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    bar_wave_speed: float,
    specimen_density: float,
    specimen_area: float,
    specimen_length: float,
) -> float:
    """Compute residual KE of specimen at end of loading, in N·mm.

    Uses output face velocity v₂ = c_b × ε_t at peak cumulative strain
    (end of active loading). At this point both faces have approximately
    the same velocity, so v₂ represents the specimen rigid-body velocity.

    Returns:
        KE in N·mm (consistent with _wave_energy units).
    """
    n = min(len(aligned_incident), len(aligned_reflected), len(aligned_transmitted))
    if n < 2:
        return 0.0

    # Output face velocity: v₂(t) = c_b × ε_t (signed)
    v_output = bar_wave_speed * aligned_transmitted[:n]

    # Peak cumulative strain marks end of active loading
    cum_ref = np.cumsum(aligned_reflected[:n])
    peak_idx = np.argmax(np.abs(cum_ref))

    # Average over ±2.5% window for noise robustness
    hw = max(1, n // 40)
    v_residual = np.mean(
        v_output[max(0, peak_idx - hw):min(n, peak_idx + hw + 1)]
    )  # m/s

    mass = specimen_density * specimen_area * specimen_length * 1e-6  # kg
    ke_j = 0.5 * mass * v_residual**2  # J
    return ke_j * 1e3  # J → N·mm


def calculate_energy_balance(
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    stress_1w: np.ndarray,
    strain_1w: np.ndarray,
    specimen_area: float,
    specimen_length: float,
    bar_area: float,
    bar_wave_speed: float,
    bar_elastic_modulus: float,
    time: np.ndarray,
    stress_rel_unc: float = 0.0,
    strain_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute E_bal: (E_ref + E_trs + W_spec) / E_inc.

    Should be ~1.0 ± 0.1.
    """
    if (aligned_incident is None or aligned_reflected is None or
            aligned_transmitted is None):
        return MetricValue(
            name="E_bal", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            skipped=True, skip_reason="Missing pulse data",
        )

    dt = (time[1] - time[0]) * 1e-3 if len(time) > 1 else 1e-6  # ms -> s

    e_inc = _wave_energy(aligned_incident, bar_area, bar_wave_speed, bar_elastic_modulus, dt)
    e_ref = _wave_energy(aligned_reflected, bar_area, bar_wave_speed, bar_elastic_modulus, dt)
    e_trs = _wave_energy(aligned_transmitted, bar_area, bar_wave_speed, bar_elastic_modulus, dt)

    # Specimen work: W = V_s × ∫|σ| dε
    # V_s(mm³) × σ(N/mm²) × ε(dimensionless) = N·mm
    # Same units as _wave_energy output — no conversion needed.
    v_s = specimen_area * specimen_length  # mm³
    if stress_1w is not None and strain_1w is not None and len(stress_1w) > 1:
        w_spec = v_s * np.trapezoid(np.abs(stress_1w), strain_1w)  # N·mm
    else:
        w_spec = 0.0

    if e_inc <= 0:
        return MetricValue(
            name="E_bal", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            skipped=True, skip_reason="Zero incident energy",
        )

    e_bal = (e_ref + e_trs + w_spec) / e_inc

    # Only W_spec carries calculator uncertainty; wave energies from raw pulses
    uncertainty = None
    if stress_rel_unc > 0 or strain_rel_unc > 0:
        work_rel = math.sqrt(stress_rel_unc**2 + strain_rel_unc**2)
        uncertainty = (w_spec * work_rel) / e_inc if e_inc > 0 else None

    return MetricValue(
        name="E_bal", value=e_bal, unit=None,
        assessment=T.assess_e_bal(e_bal), stage=5, category="Conservation",
        context={"E_inc": e_inc, "E_ref": e_ref, "E_trs": e_trs, "W_spec": w_spec},
        uncertainty=uncertainty,
    )


def calculate_momentum_conservation(
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    bar_elastic_modulus: float,
    bar_area: float,
    specimen_density: float | None,
    specimen_area: float,
    specimen_length: float,
    bar_wave_speed: float,
    time: np.ndarray,
) -> MetricValue:
    """Compute MCI: J_out / (J_in - p_s).

    J_in = E_b * A_b * integral(eps_inc + eps_ref) dt
    J_out = E_b * A_b * integral(eps_trs) dt
    """
    if (aligned_incident is None or aligned_reflected is None or
            aligned_transmitted is None):
        return MetricValue(
            name="MCI", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            skipped=True, skip_reason="Missing pulse data",
        )

    dt = (time[1] - time[0]) * 1e-3 if len(time) > 1 else 1e-6

    # J = E_b (MPa=N/mm²) * A_b (mm²) * integral(eps) * dt (s)
    # = N * integral(eps) * dt -> N*s
    j_in_integrand = aligned_incident + aligned_reflected
    j_in = bar_elastic_modulus * bar_area * np.sum(j_in_integrand) * dt
    j_out = bar_elastic_modulus * bar_area * np.sum(aligned_transmitted) * dt

    # Residual specimen momentum at end of active loading
    # Uses output face velocity v₂ = c_b × ε_t at peak cumulative strain
    n = min(len(aligned_incident), len(aligned_reflected), len(aligned_transmitted))
    v_output = bar_wave_speed * aligned_transmitted[:n]
    cum_ref = np.cumsum(aligned_reflected[:n])
    peak_idx = np.argmax(np.abs(cum_ref))
    hw = max(1, n // 40)
    v_residual = np.mean(
        v_output[max(0, peak_idx - hw):min(n, peak_idx + hw + 1)]
    )
    if specimen_density is not None and specimen_density > 0:
        # mass = rho (g/cm³) * A (mm²) * L (mm) * 1e-3 (cm³/mm³) * 1e-3 (kg/g) = kg
        mass = specimen_density * specimen_area * specimen_length * 1e-6
        p_s = mass * v_residual
    else:
        p_s = 0.0

    denominator = j_in - p_s
    if abs(denominator) < 1e-20:
        return MetricValue(
            name="MCI", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            skipped=True, skip_reason="Zero input impulse",
        )

    mci = j_out / denominator

    return MetricValue(
        name="MCI", value=mci, unit=None,
        assessment=T.assess_mci(mci), stage=5, category="Conservation",
    )


def calculate_energy_absorption(
    e_inc: float,
    w_spec: float,
    stress_rel_unc: float = 0.0,
    strain_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute EAE: W_specimen / E_incident.

    Informational metric — no pass/fail threshold. The ratio depends on
    test conditions (striker velocity, material regime) and is reported
    for user interpretation.
    """
    if e_inc <= 0:
        return MetricValue(
            name="EAE", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            skipped=True, skip_reason="Zero incident energy",
        )

    eae = w_spec / e_inc

    # EAE = W_spec/E_inc — only numerator (W_spec) has calculator uncertainty
    uncertainty = None
    if stress_rel_unc > 0 or strain_rel_unc > 0:
        work_rel = math.sqrt(stress_rel_unc**2 + strain_rel_unc**2)
        uncertainty = eae * work_rel

    return MetricValue(
        name="EAE", value=eae, unit=None,
        assessment="Informational", stage=5, category="Conservation",
        uncertainty=uncertainty,
    )


def calculate_kinetic_energy_index(
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    bar_wave_speed: float,
    specimen_density: float | None,
    specimen_area: float,
    specimen_length: float,
    w_spec: float,
    stress_rel_unc: float = 0.0,
    strain_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute KEI: KE_residual / W_specimen.

    KE = 0.5 * m_s * v₂(t_end)²
    v₂ = c_b * eps_trs  (output face velocity)
    """
    if (aligned_incident is None or aligned_reflected is None or
            aligned_transmitted is None or specimen_density is None):
        return MetricValue(
            name="KEI", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            skipped=True, skip_reason="Missing data",
        )

    if w_spec <= 0:
        return MetricValue(
            name="KEI", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            skipped=True, skip_reason="Zero specimen work",
        )

    ke = _residual_kinetic_energy(
        aligned_incident, aligned_reflected, aligned_transmitted,
        bar_wave_speed, specimen_density, specimen_area, specimen_length,
    )  # N·mm (same units as w_spec)

    kei = abs(ke / w_spec) if w_spec != 0 else float('nan')

    # KEI = KE/W_spec — only denominator (W_spec) has calculator uncertainty
    uncertainty = None
    if stress_rel_unc > 0 or strain_rel_unc > 0:
        work_rel = math.sqrt(stress_rel_unc**2 + strain_rel_unc**2)
        uncertainty = kei * work_rel

    return MetricValue(
        name="KEI", value=kei, unit=None,
        assessment=T.assess_kei(kei), stage=5, category="Conservation",
        uncertainty=uncertainty,
    )
