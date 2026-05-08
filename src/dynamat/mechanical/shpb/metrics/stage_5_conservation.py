"""Stage 5 — Conservation: E_bal / MCI / EAE / KEI.

Role
----
Full-pulse integration metrics for energy + momentum conservation.
Each evaluator integrates over the **active pulse region**
(``pulse_start_idx:pulse_end_idx``) — the evaluator slices its inputs
to that window before calling the helpers here.

* ``E_bal`` — global energy balance ``(E_ref + E_trs + W_spec) / E_inc``.
* ``MCI`` — momentum conservation index ``J_out / (J_in − p_s)``.
* ``EAE`` — energy absorption efficiency ``W_spec / E_inc``
  (Informational).
* ``KEI`` — kinetic-energy index (residual specimen KE / specimen
  work).

Ontology Terms
--------------
DQV BNodes ``dyn:Metric_E_bal`` / ``Metric_MCI`` / ``Metric_EAE`` /
``Metric_KEI``.  All dimensionless.

Related Modules
---------------
- :mod:`metrics.evaluator` — sole caller; runs only when no critical
  failure.  Slices pulse windows + extracts E_bal context for the
  EAE / KEI dependency chain.
- :mod:`metrics.thresholds` — ``E_BAL_*`` / ``MCI_*`` / ``KEI_*``
  thresholds + ``assess_*``.

Public API
----------
- :func:`calculate_energy_balance`
- :func:`calculate_momentum_conservation`
- :func:`calculate_energy_absorption`
- :func:`calculate_kinetic_energy_index`
"""

import math

import numpy as np

from .dataclasses import MetricValue
from . import thresholds as T


def _wave_energy(strain: np.ndarray, bar_area: float, bar_wave_speed: float,
                 bar_elastic_modulus: float, dt_sec: float) -> float:
    """Compute wave energy ``A_b · c_b · E_b · Σ(ε²) · dt`` (J).

    All inputs SI; the dimensional analysis is
    ``m² · m/s · Pa · 1 · s = N · m = J``.
    """
    return bar_area * bar_wave_speed * bar_elastic_modulus * np.sum(strain**2) * dt_sec


def _residual_velocity(
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    bar_wave_speed: float,
) -> float:
    """Estimate specimen rigid-body velocity at the end of active loading.

    Uses the output-face velocity ``v₂(t) = c_b · ε_t`` at the peak of
    the cumulative reflected strain — at that instant both faces have
    approximately the same velocity, so ``v₂`` represents the
    rigid-body translation.  Averages over a ±2.5 %-window-width slice
    around the peak for noise robustness.

    Parameters
    ----------
    aligned_incident, aligned_reflected, aligned_transmitted : np.ndarray
        Aligned pulse strain arrays (dimensionless).
    bar_wave_speed : float
        Bar 1-D wave speed (m/s).

    Returns
    -------
    float
        Residual velocity (m/s).  ``0.0`` when fewer than 2 samples are
        available.
    """
    n = min(len(aligned_incident), len(aligned_reflected), len(aligned_transmitted))
    if n < 2:
        return 0.0

    v_output = bar_wave_speed * aligned_transmitted[:n]
    cum_ref = np.cumsum(aligned_reflected[:n])
    peak_idx = np.argmax(np.abs(cum_ref))
    hw = max(1, n // 40)
    return float(np.mean(v_output[max(0, peak_idx - hw):min(n, peak_idx + hw + 1)]))


def _residual_kinetic_energy(
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    bar_wave_speed: float,
    specimen_density: float,
    specimen_area: float,
    specimen_length: float,
) -> float:
    """Compute residual specimen KE at end of loading (J).

    Wraps :func:`_residual_velocity` + the ``½ m v²`` formula.  All
    inputs SI; result has the same J units as :func:`_wave_energy`.
    """
    v_residual = _residual_velocity(
        aligned_incident, aligned_reflected, aligned_transmitted, bar_wave_speed
    )
    mass = specimen_density * specimen_area * specimen_length  # kg
    return 0.5 * mass * v_residual**2  # J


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
    sed_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute E_bal: (E_ref + E_trs + W_spec) / E_inc.

    Should be ~1.0 ± 0.1.
    """
    if (aligned_incident is None or aligned_reflected is None or
            aligned_transmitted is None):
        return MetricValue(
            name="E_bal", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            tier="Skipped",
            skipped=True, skip_reason="Missing pulse data",
        )

    dt = (time[1] - time[0]) if len(time) > 1 else 1e-6  # already in seconds

    e_inc = _wave_energy(aligned_incident, bar_area, bar_wave_speed, bar_elastic_modulus, dt)
    e_ref = _wave_energy(aligned_reflected, bar_area, bar_wave_speed, bar_elastic_modulus, dt)
    e_trs = _wave_energy(aligned_transmitted, bar_area, bar_wave_speed, bar_elastic_modulus, dt)

    # Specimen work: W = V_s × ∫|σ| dε
    # V_s(m³) × σ(Pa=N/m²) × ε(dimensionless) = N·m = J
    # Same units as _wave_energy output — no conversion needed.
    v_s = specimen_area * specimen_length  # m³
    if stress_1w is not None and strain_1w is not None and len(stress_1w) > 1:
        w_spec = v_s * np.trapezoid(np.abs(stress_1w), strain_1w)  # J
    else:
        w_spec = 0.0

    if e_inc <= 0:
        return MetricValue(
            name="E_bal", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            tier="Skipped",
            skipped=True, skip_reason="Zero incident energy",
        )

    e_bal = (e_ref + e_trs + w_spec) / e_inc

    # Only W_spec carries calculator uncertainty; wave energies from raw pulses.
    # sed_rel_unc already includes true stress + true strain + bar terms.
    uncertainty = None
    if sed_rel_unc > 0:
        uncertainty = (w_spec * sed_rel_unc) / e_inc if e_inc > 0 else None

    assessment, tier = T.assess_e_bal(e_bal)
    return MetricValue(
        name="E_bal", value=e_bal, unit=None,
        assessment=assessment, stage=5, category="Conservation",
        tier=tier,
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
            tier="Skipped",
            skipped=True, skip_reason="Missing pulse data",
        )

    dt = (time[1] - time[0]) if len(time) > 1 else 1e-6  # already in seconds

    # J = E_b (Pa=N/m²) * A_b (m²) * integral(eps) * dt (s)
    # = N * integral(eps) * dt -> N·s
    j_in_integrand = aligned_incident + aligned_reflected
    j_in = bar_elastic_modulus * bar_area * np.sum(j_in_integrand) * dt
    j_out = bar_elastic_modulus * bar_area * np.sum(aligned_transmitted) * dt

    # Residual specimen momentum at end of active loading — same v₂ at
    # peak cumulative strain as KEI; shared via _residual_velocity helper.
    if specimen_density is not None and specimen_density > 0:
        v_residual = _residual_velocity(
            aligned_incident, aligned_reflected, aligned_transmitted, bar_wave_speed
        )
        mass = specimen_density * specimen_area * specimen_length  # kg
        p_s = mass * v_residual
    else:
        p_s = 0.0

    denominator = j_in - p_s
    if abs(denominator) < 1e-20:
        return MetricValue(
            name="MCI", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            tier="Skipped",
            skipped=True, skip_reason="Zero input impulse",
        )

    mci = j_out / denominator

    assessment, tier = T.assess_mci(mci)
    return MetricValue(
        name="MCI", value=mci, unit=None,
        assessment=assessment, stage=5, category="Conservation",
        tier=tier,
    )


def calculate_energy_absorption(
    e_inc: float,
    w_spec: float,
    sed_rel_unc: float = 0.0,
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
            tier="Skipped",
            skipped=True, skip_reason="Zero incident energy",
        )

    eae = w_spec / e_inc

    # EAE = W_spec/E_inc — only numerator (W_spec) has calculator uncertainty.
    # sed_rel_unc already includes true stress + true strain + bar terms.
    uncertainty = None
    if sed_rel_unc > 0:
        uncertainty = eae * sed_rel_unc

    return MetricValue(
        name="EAE", value=eae, unit=None,
        assessment="Informational", stage=5, category="Conservation",
        tier="Informational",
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
    sed_rel_unc: float = 0.0,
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
            tier="Skipped",
            skipped=True, skip_reason="Missing data",
        )

    if w_spec <= 0:
        return MetricValue(
            name="KEI", value=float('nan'), unit=None,
            assessment="Skipped", stage=5, category="Conservation",
            tier="Skipped",
            skipped=True, skip_reason="Zero specimen work",
        )

    ke = _residual_kinetic_energy(
        aligned_incident, aligned_reflected, aligned_transmitted,
        bar_wave_speed, specimen_density, specimen_area, specimen_length,
    )  # J (same units as w_spec)

    kei = abs(ke / w_spec) if w_spec != 0 else float('nan')

    # KEI = KE/W_spec — only denominator (W_spec) has calculator uncertainty.
    # sed_rel_unc already includes true stress + true strain + bar terms.
    uncertainty = None
    if sed_rel_unc > 0:
        uncertainty = kei * sed_rel_unc

    assessment, tier = T.assess_kei(kei)
    return MetricValue(
        name="KEI", value=kei, unit=None,
        assessment=assessment, stage=5, category="Conservation",
        tier=tier,
        uncertainty=uncertainty,
    )
