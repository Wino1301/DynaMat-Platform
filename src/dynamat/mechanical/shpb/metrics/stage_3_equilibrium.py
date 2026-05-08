"""Stage 3 — Equilibrium & Timing: T_eq / IOD / EYR / REI / VCI_vel.

Role
----
Time-domain metrics quantifying when (and whether) the specimen reaches
force-balance equilibrium during loading, plus the related yield-vs-
equilibrium timing and reverberation-count consistency checks.  All
values come from the calculator's 1-wave / 3-wave stress series + the
aligned pulses + the time vector.

* ``T_eq`` — first time the FBC ratio sustains ≥ 0.90 for 50 samples.
* ``IOD`` — inelastic-onset detection via cumulative energy partition
  (informational; produces ``onset_strain`` + ``onset_time_s`` in
  context).
* ``EYR`` — yield-vs-equilibrium ratio, consumes ``IOD``'s
  ``onset_time_s``.
* ``REI`` — actual reverberations / required (3 by convention).
* ``VCI_vel`` — bar particle-velocity vs striker velocity / 2
  (1-D wave theory cross-check).

Ontology Terms
--------------
- ``T_eq`` carries ``unit:SEC`` (seconds, SI).
- All others dimensionless (no QUDT unit).
- DQV BNodes: ``dyn:Metric_T_eq`` / ``Metric_IOD`` / ``Metric_EYR`` /
  ``Metric_REI`` / ``Metric_VCI_vel``.

Related Modules
---------------
- :mod:`metrics.evaluator` — runs the five evaluators in dependency
  order: ``T_eq`` first, then ``IOD`` (independent), then ``EYR`` (reads
  IOD's context dict), ``REI``, ``VCI_vel``.
- :mod:`metrics.thresholds` — ``REI_*``, ``VCI_VEL_*`` constants +
  ``assess_rei`` / ``assess_vci_vel``.

Public API
----------
- :func:`calculate_time_to_equilibrium`
- :func:`calculate_inelastic_onset`
- :func:`calculate_equilibrium_yield_ratio`
- :func:`calculate_reverberation_index`
- :func:`calculate_velocity_consistency`

Notes
-----
The IOD → EYR coupling is the only intra-stage data dependency:
``calculate_inelastic_onset`` writes ``onset_time_s`` (seconds, SI)
into its returned ``MetricValue.context`` dict, and
``calculate_equilibrium_yield_ratio`` reads that same key.  See commit
``05b0f70`` for the unit rename history (``onset_time_ms`` →
``onset_time_s``) — the value is now genuinely seconds because the
upstream ``time`` vector flows through ``state.calculation_results_si``.
"""

import math

import numpy as np

from .dataclasses import MetricValue
from . import thresholds as T


def calculate_time_to_equilibrium(
    stress_1w: np.ndarray,
    stress_3w: np.ndarray,
    time: np.ndarray,
    fbc_threshold: float = 0.90,
    consecutive_samples: int = 50,
) -> MetricValue:
    """Compute T_eq: time from pulse start until FBC stays above threshold.

    Walks the 1-wave / 3-wave stress arrays computing the instantaneous
    FBC ratio:

        FBC(t) = 1 − |σ_1w(t) − σ_3w(t)| / max(|σ_1w(t)|, |σ_3w(t)|)

    and reports the time of the first sample where FBC has just
    sustained the ``fbc_threshold`` for ``consecutive_samples`` in a
    row.  Samples where ``max_stress ≤ 0.01·peak`` are excluded from
    the run-length count to avoid noise during the loading ramp.

    Parameters
    ----------
    stress_1w : np.ndarray
        1-wave stress (Pa, SI).
    stress_3w : np.ndarray
        3-wave stress (Pa, SI).
    time : np.ndarray
        Time vector (s, SI).
    fbc_threshold : float, optional
        FBC value that must be sustained.  Default 0.90.
    consecutive_samples : int, optional
        Minimum sustained-run length in samples.  Default 50.

    Returns
    -------
    MetricValue
        ``T_eq`` — sustained-equilibrium-onset time (s).  Reports
        ``EquilibriumNotAchieved`` (Failed tier) with the full pulse
        duration as the value when the threshold is never sustained.
    """
    if stress_1w is None or stress_3w is None or len(stress_1w) < 10:
        return MetricValue(
            name="T_eq", value=float('nan'), unit="unit:SEC",
            assessment="Skipped", stage=3, category="StructuralEquilibrium",
            tier="Skipped",
            skipped=True, skip_reason="Insufficient stress data",
        )

    n = min(len(stress_1w), len(stress_3w), len(time))
    s1 = np.abs(stress_1w[:n])
    s3 = np.abs(stress_3w[:n])

    # Compute instantaneous FBC
    max_stress = np.maximum(s1, s3)
    # Avoid division by zero — only compute where stress is significant
    peak = max(np.max(s1), np.max(s3))
    if peak <= 0:
        return MetricValue(
            name="T_eq", value=float('nan'), unit="unit:SEC",
            assessment="Skipped", stage=3, category="StructuralEquilibrium",
            tier="Skipped",
            skipped=True, skip_reason="Zero stress",
        )

    valid = max_stress > 0.01 * peak
    fbc_inst = np.zeros(n)
    fbc_inst[valid] = 1.0 - np.abs(s1[valid] - s3[valid]) / max_stress[valid]

    # Find first index where FBC stays above threshold for consecutive_samples
    above = fbc_inst >= fbc_threshold
    t_eq_idx = None
    count = 0
    for i in range(n):
        if above[i] and valid[i]:
            count += 1
            if count >= consecutive_samples:
                t_eq_idx = i - consecutive_samples + 1
                break
        else:
            count = 0

    if t_eq_idx is None:
        # Equilibrium never achieved
        t_eq_s = float(time[-1] - time[0]) if len(time) > 1 else float('nan')
        return MetricValue(
            name="T_eq", value=t_eq_s, unit="unit:SEC",
            assessment="EquilibriumNotAchieved", stage=3, category="StructuralEquilibrium",
            tier="Failed",
        )

    t_eq_s = float(time[t_eq_idx] - time[0])

    return MetricValue(
        name="T_eq", value=t_eq_s, unit="unit:SEC",
        assessment="EquilibriumAchieved", stage=3, category="StructuralEquilibrium",
        tier="Pass",
    )


def calculate_inelastic_onset(
    aligned_incident: np.ndarray,
    aligned_reflected: np.ndarray,
    aligned_transmitted: np.ndarray,
    strain_1w: np.ndarray,
    bar_area: float,
    bar_wave_speed: float,
    bar_elastic_modulus: float,
    time: np.ndarray,
    strain_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute IOD: Inelastic Onset Detection via EPR analysis.

    Tracks the cumulative Energy Partition Ratio:

        r_abs(t) = (E_inc(t) − E_ref(t) − E_trs(t)) / E_inc(t)

    (cumulative wave energies via ``ε² · A_b · c_b · E_b · dt``) and
    locates the strain index where ``d(r_abs)/dε`` first deviates by
    > 2σ from its running mean — the elastic→plastic transition.

    Informational metric (no Pass/Fail tier).  Reports the onset strain
    as ``MetricValue.value``; the onset time and onset index live in
    the ``context`` dict for downstream use by EYR.

    Parameters
    ----------
    aligned_incident, aligned_reflected, aligned_transmitted : np.ndarray
        Aligned pulse strain arrays (dimensionless).
    strain_1w : np.ndarray
        1-wave strain (dimensionless).
    bar_area, bar_wave_speed, bar_elastic_modulus : float
        Bar properties (m², m/s, Pa).
    time : np.ndarray
        Time vector (s, SI).
    strain_rel_unc : float, optional
        Propagated relative uncertainty on strain — applied to the
        reported onset strain.

    Returns
    -------
    MetricValue
        ``IOD`` — onset strain (dimensionless), Informational tier.
        ``context`` carries ``onset_time_s`` (seconds, SI — see module
        Notes) and ``onset_idx`` (sample index into the strain array)
        when an onset was detected.
    """
    if (aligned_incident is None or aligned_reflected is None or
            aligned_transmitted is None or strain_1w is None):
        return MetricValue(
            name="IOD", value=float('nan'), unit=None,
            assessment="Informational", stage=3, category="StructuralEquilibrium",
            tier="Informational",
            skipped=True, skip_reason="Missing data",
        )

    n = min(len(aligned_incident), len(aligned_reflected),
            len(aligned_transmitted), len(strain_1w))
    if n < 100:
        return MetricValue(
            name="IOD", value=float('nan'), unit=None,
            assessment="Informational", stage=3, category="StructuralEquilibrium",
            tier="Informational",
            skipped=True, skip_reason="Insufficient data",
        )

    dt = (time[1] - time[0]) if len(time) > 1 else 1e-6  # already in seconds

    # Cumulative energy fractions
    inc2 = np.cumsum(aligned_incident[:n]**2) * dt
    ref2 = np.cumsum(aligned_reflected[:n]**2) * dt
    trs2 = np.cumsum(aligned_transmitted[:n]**2) * dt

    # All inputs in SI: bar_area (m²), bar_wave_speed (m/s), bar_elastic_modulus (Pa)
    e_inc_cum = inc2 * bar_area * bar_wave_speed * bar_elastic_modulus
    e_ref_cum = ref2 * bar_area * bar_wave_speed * bar_elastic_modulus
    e_trs_cum = trs2 * bar_area * bar_wave_speed * bar_elastic_modulus

    # Absorption ratio
    valid = e_inc_cum > 0
    if not np.any(valid):
        return MetricValue(
            name="IOD", value=float('nan'), unit=None,
            assessment="Informational", stage=3, category="StructuralEquilibrium",
            tier="Informational",
        )

    r_abs = np.zeros(n)
    r_abs[valid] = (e_inc_cum[valid] - e_ref_cum[valid] - e_trs_cum[valid]) / e_inc_cum[valid]

    # Compute d(r_abs)/d(strain) and look for 2-sigma deviation
    strain = strain_1w[:n]
    dr = np.gradient(r_abs)
    ds = np.gradient(strain)
    ds[ds == 0] = 1e-20
    dr_ds = dr / ds

    # Running mean and std (window of 200 points)
    window = min(200, n // 5)
    if window < 20:
        return MetricValue(
            name="IOD", value=float('nan'), unit=None,
            assessment="Informational", stage=3, category="StructuralEquilibrium",
            tier="Informational",
        )

    running_mean = np.convolve(dr_ds, np.ones(window)/window, mode='valid')
    running_std = np.array([np.std(dr_ds[max(0,i-window):i+1])
                           for i in range(window-1, n)])

    if len(running_std) < 10:
        return MetricValue(
            name="IOD", value=float('nan'), unit=None,
            assessment="Informational", stage=3, category="StructuralEquilibrium",
            tier="Informational",
        )

    # Find deviation point
    for i in range(len(running_mean)):
        if running_std[i] > 0 and abs(dr_ds[i + window - 1] - running_mean[i]) > 2 * running_std[i]:
            onset_idx = i + window - 1
            onset_strain = float(strain[onset_idx])
            onset_time_s = float(time[onset_idx] - time[0])
            uncertainty = onset_strain * strain_rel_unc if strain_rel_unc > 0 else None
            return MetricValue(
                name="IOD", value=onset_strain, unit=None,
                assessment="Informational", stage=3, category="StructuralEquilibrium",
                tier="Informational",
                uncertainty=uncertainty,
                context={"onset_time_s": onset_time_s, "onset_idx": onset_idx},
            )

    return MetricValue(
        name="IOD", value=float('nan'), unit=None,
        assessment="Informational", stage=3, category="StructuralEquilibrium",
        tier="Informational",
    )


def calculate_equilibrium_yield_ratio(
    t_eq: float,
    iod_metric: MetricValue,
) -> MetricValue:
    """Compute EYR: T_yield / T_eq.

    Uses ``IOD``'s inelastic-onset time as ``T_yield`` (both seconds).
    ``EYR > 1.0`` means yield occurs *after* equilibrium — the elastic
    portion of the stress-strain curve is valid for modulus extraction.

    Parameters
    ----------
    t_eq : float
        Time to equilibrium (s) from
        :func:`calculate_time_to_equilibrium`.
    iod_metric : MetricValue
        IOD :class:`MetricValue`; reads ``context['onset_time_s']``.

    Returns
    -------
    MetricValue
        ``EYR`` — dimensionless ratio.  Tier banding:
        ``> 1.0`` ``ElasticDataValid`` Pass; ``≥ 0.8``
        ``YieldNearEquilibrium`` Acceptable; otherwise
        ``YieldBeforeEquilibrium`` Failed.
    """
    if t_eq <= 0 or math.isnan(t_eq):
        return MetricValue(
            name="EYR", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="StructuralEquilibrium",
            tier="Skipped",
            skipped=True, skip_reason="T_eq unavailable or zero",
        )

    if iod_metric is None or iod_metric.skipped or math.isnan(iod_metric.value):
        return MetricValue(
            name="EYR", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="StructuralEquilibrium",
            tier="Skipped",
            skipped=True, skip_reason="Inelastic onset not detected",
        )

    ctx = iod_metric.context or {}
    t_yield_s = ctx.get('onset_time_s')
    if t_yield_s is None or t_yield_s <= 0:
        return MetricValue(
            name="EYR", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="StructuralEquilibrium",
            tier="Skipped",
            skipped=True, skip_reason="No onset time available",
        )

    eyr = t_yield_s / t_eq

    if eyr > 1.0:
        assessment, tier = "ElasticDataValid", "Pass"
    elif eyr >= 0.8:
        assessment, tier = "YieldNearEquilibrium", "Acceptable"
    else:
        assessment, tier = "YieldBeforeEquilibrium", "Failed"

    return MetricValue(
        name="EYR", value=eyr, unit=None,
        assessment=assessment, stage=3, category="StructuralEquilibrium",
        tier=tier,
    )


def calculate_reverberation_index(
    t_eq: float,
    specimen_length: float,
    specimen_wave_speed: float | None,
    specimen_elastic_modulus: float | None,
    specimen_density: float | None,
    n_required: int = 3,
) -> MetricValue:
    """Compute REI: n_actual / n_required.

    Number of round-trip wave reverberations the specimen experienced
    during the time-to-equilibrium window:

        n_actual = c_s · T_eq / (2 · L_s)
        REI      = n_actual / n_required

    Parameters
    ----------
    t_eq : float
        Time to equilibrium (s).
    specimen_length : float
        Specimen length (m, SI).
    specimen_wave_speed : float or None
        Specimen 1-D wave speed (m/s); derived from E/ρ when ``None``.
    specimen_elastic_modulus : float or None
        Specimen Young's modulus (Pa); used only for c_s derivation.
    specimen_density : float or None
        Specimen density (kg/m³); used only for c_s derivation.
    n_required : int, optional
        Minimum number of reverberations conventionally required for
        equilibrium (default 3, the Ravichandran-Subhash convention).

    Returns
    -------
    MetricValue
        ``REI`` — dimensionless ratio.  Tier from ``T.assess_rei``:
        ``> 1.0`` Pass; ``≥ 0.8`` Acceptable; below Failed.  ``context``
        carries ``n_actual`` and ``n_required`` for introspection.
    """
    if t_eq <= 0 or math.isnan(t_eq) or specimen_length <= 0:
        return MetricValue(
            name="REI", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="StructuralEquilibrium",
            tier="Skipped",
            skipped=True, skip_reason="T_eq or specimen length unavailable",
        )

    c_s = specimen_wave_speed
    if c_s is None and specimen_elastic_modulus is not None and specimen_density is not None:
        if specimen_density > 0:
            # c (m/s) = sqrt(E_Pa / rho_kg_m3) — inputs already in SI
            e_pa = specimen_elastic_modulus
            rho_kg_m3 = specimen_density
            c_s = math.sqrt(e_pa / rho_kg_m3)

    if c_s is None or c_s <= 0:
        return MetricValue(
            name="REI", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="StructuralEquilibrium",
            tier="Skipped",
            skipped=True, skip_reason="Specimen wave speed unavailable",
        )

    # All SI: c_s (m/s), T_eq (s), L_s (m)
    # n_actual = c_s * T_eq / (2 * L_s)
    t_eq_sec = t_eq
    l_s_m = specimen_length
    n_actual = c_s * t_eq_sec / (2.0 * l_s_m)

    rei = n_actual / n_required

    assessment, tier = T.assess_rei(rei)
    return MetricValue(
        name="REI", value=rei, unit=None,
        assessment=assessment, stage=3, category="StructuralEquilibrium",
        tier=tier,
        context={"n_actual": n_actual, "n_required": n_required},
    )


def calculate_velocity_consistency(
    aligned_incident: np.ndarray,
    bar_wave_speed: float,
    striker_velocity: float | None,
    striker_velocity_unc: float | None = None,
    velocity_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute VCI_vel: velocity consistency between incident pulse and striker.

    Compares the estimated bar particle velocity (from 90% of peak incident
    strain × bar wave speed) against the expected particle velocity from
    1D wave theory (v_striker / 2 for symmetric impact).

        VCI_vel = (c_b × 0.9 × max(ε_i)) / (v_striker / 2)

    The 0.9 factor compensates for the typical overshoot at the pulse leading
    edge, giving a better estimate of the steady-state particle velocity.
    The v_striker / 2 denominator reflects 1D elastic wave theory: when a
    striker impacts a bar of equal impedance, conservation of momentum
    requires both to move at half the striker velocity.

    Parameters
    ----------
    aligned_incident : np.ndarray
        Aligned incident pulse (dimensionless strain).
    bar_wave_speed : float
        Bar elastic wave speed (m/s).
    striker_velocity : float or None
        Gate-measured striker velocity (m/s).  Skipped when ``None``
        or non-positive.
    striker_velocity_unc : float or None, optional
        Absolute uncertainty of striker velocity (m/s).
    velocity_rel_unc : float, optional
        Relative uncertainty on bar particle velocity (already includes
        bar c + gauge terms from the calculator).

    Returns
    -------
    MetricValue
        ``VCI_vel`` — dimensionless ratio.  Tier from
        ``T.assess_vci_vel``.  ``context`` carries the estimated and
        striker velocities for introspection.

    References
    ----------
    Gray (2000) "Classic Split-Hopkinson Pressure Bar Testing", ASM Vol. 8.
    Ramesh (2008), Springer Handbook of Experimental Solid Mechanics, Ch. 33.
    """
    if striker_velocity is None or striker_velocity <= 0:
        return MetricValue(
            name="VCI_vel", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="VelocityConsistency",
            tier="Skipped",
            skipped=True, skip_reason="Striker velocity not provided",
        )

    if aligned_incident is None or len(aligned_incident) < 10:
        return MetricValue(
            name="VCI_vel", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="VelocityConsistency",
            tier="Skipped",
            skipped=True, skip_reason="Insufficient incident data",
        )

    peak_strain = float(np.max(np.abs(aligned_incident)))
    if peak_strain <= 0:
        return MetricValue(
            name="VCI_vel", value=float('nan'), unit=None,
            assessment="Skipped", stage=3, category="VelocityConsistency",
            tier="Skipped",
            skipped=True, skip_reason="Zero incident amplitude",
        )

    # Estimated particle velocity from 90% of peak incident strain
    # compared to expected particle velocity (v_striker / 2) from 1D theory
    v_estimated = bar_wave_speed * 0.9 * peak_strain
    vci_vel = v_estimated / (striker_velocity / 2.0)

    # Uncertainty: δVCI/VCI = sqrt(velocity_rel² + (δv_s/v_s)²)
    # velocity_rel_unc already includes bar c + gauge terms from calculator
    uncertainty = None
    terms = 0.0
    if velocity_rel_unc > 0:
        terms += velocity_rel_unc ** 2
    if striker_velocity_unc is not None and striker_velocity_unc > 0:
        terms += (striker_velocity_unc / striker_velocity) ** 2
    if terms > 0:
        uncertainty = vci_vel * math.sqrt(terms)

    assessment, tier = T.assess_vci_vel(vci_vel)
    return MetricValue(
        name="VCI_vel", value=vci_vel, unit=None,
        assessment=assessment, stage=3, category="VelocityConsistency",
        tier=tier,
        uncertainty=uncertainty,
        context={"v_estimated_m_s": v_estimated, "v_striker_m_s": striker_velocity},
    )
