"""Stage 4 — Science-Window Metrics.

Role
----
Every metric in this module evaluates only inside the science window
(default 15 % – 85 % of pulse duration; computed by
:func:`metrics.science_window.compute_science_window`).  The window
excludes the loading ramp and rapid-unloading tail so the metrics
report on steady-state plastic-flow behaviour rather than wave
mechanics.

Two metric families:

* **Original** — FBC plateau, SRCV, RPFI (trend + noise), CCC, NRMSE,
  ISC.  These operate on stress / strain / strain-rate / reflected-
  pulse arrays directly.
* **Derived-series** — ECC, PDC, WHR_CCC, VDC.  These cross-check
  Stage 0 (raw signals) → calculator-derived series (energy density,
  power density, work-hardening rate, deformation velocity) using
  Lin's CCC or NRMSE.

Ontology Terms
--------------
DQV BNodes named ``dyn:Metric_FBC_Plateau`` / ``Metric_SRCV`` /
``Metric_RPFI_trend`` / ``Metric_RPFI_noise`` / ``Metric_CCC`` /
``Metric_NRMSE`` / ``Metric_ISC`` / ``Metric_ECC`` / ``Metric_PDC`` /
``Metric_WHR_CCC`` / ``Metric_VDC``.  All dimensionless (no QUDT unit
on the ``MetricValue``).

Related Modules
---------------
- :mod:`metrics.evaluator` — sole caller; runs only when no critical
  failure and a science window was successfully computed.
- :mod:`metrics.science_window` — produces the
  :class:`ScienceWindow` slicer.
- :mod:`metrics.thresholds` — ``FBC_*`` / ``SRCV_*`` / ``RPFI_*`` /
  ``CCC_*`` / ``NRMSE_*`` / ``ISC_*`` / ``ECC_*`` / ``PDC_*`` /
  ``WHR_CCC_*`` / ``VDC_*`` thresholds + corresponding ``assess_*``.

Public API
----------
- :func:`calculate_plateau_fbc`
- :func:`calculate_strain_rate_cv`
- :func:`calculate_reflected_flatness`
- :func:`calculate_concordance`
- :func:`calculate_inertia_contribution`
- :func:`calculate_energy_concordance`
- :func:`calculate_power_density_concordance`
- :func:`calculate_whr_concordance`
- :func:`calculate_velocity_deformation_crosscheck`

Notes
-----
``calculate_reflected_flatness`` reports a *normalised* trend
(``trend = |slope| · N / mean_ref``) — the multiplicative ``N`` factor
converts the per-sample slope into a fractional change over the full
window length, so the metric is sample-rate-independent.  The
class-internal docstring's terse formula ``RPFI_trend = |m_linear| /
mean(eps_r)`` was missing this normalisation factor; corrected inline
in ``calculate_reflected_flatness``'s docstring (A17 in the pre-pass
audit).
"""

import math

import numpy as np

from .dataclasses import MetricValue, ScienceWindow
from . import thresholds as T


def calculate_plateau_fbc(
    stress_1w: np.ndarray,
    stress_3w: np.ndarray,
    science_window: ScienceWindow,
) -> MetricValue:
    """Compute FBC within the 15%-85% pulse duration window.

    Point-by-point force balance ratio averaged over the science window:

        R(t) = |σ_front(t) - σ_back(t)| / max(σ_front(t), σ_back(t))
        FBC  = 1 - mean(R(t))

    where σ_back = stress_1w (transmitted) and σ_front = stress_3w
    (incident + reflected).  Both arrays are already absolute-valued
    by StressStrainCalculator.

    References:
        Ravichandran & Subhash (1994), Chen & Song (2011).
    """
    if science_window is None:
        return MetricValue(
            name="FBC_Plateau", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="StructuralEquilibrium",
            tier="Skipped", skipped=True, skip_reason="No science window",
        )

    s_back = stress_1w[science_window.start_idx:science_window.end_idx]
    s_front = stress_3w[science_window.start_idx:science_window.end_idx]

    if len(s_back) == 0 or len(s_front) == 0:
        return MetricValue(
            name="FBC_Plateau", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="StructuralEquilibrium",
            tier="Skipped", skipped=True, skip_reason="Empty science window",
        )

    denom = np.maximum(s_back, s_front)
    valid = denom > 0
    if not np.any(valid):
        return MetricValue(
            name="FBC_Plateau", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="StructuralEquilibrium",
            tier="Skipped", skipped=True, skip_reason="Zero stress in window",
        )

    R = np.abs(s_front[valid] - s_back[valid]) / denom[valid]
    fbc = float(1.0 - np.mean(R))
    fbc = max(0.0, min(1.0, fbc))

    assessment, tier = T.assess_fbc(fbc)
    return MetricValue(
        name="FBC_Plateau", value=fbc, unit=None,
        assessment=assessment, stage=4, category="StructuralEquilibrium",
        tier=tier,
    )


def calculate_strain_rate_cv(
    strain_rate_1w: np.ndarray,
    science_window: ScienceWindow,
) -> MetricValue:
    """Compute SRCV: Strain Rate Coefficient of Variation within science window."""
    if science_window is None or strain_rate_1w is None:
        return MetricValue(
            name="SRCV", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="ProcessStability",
            tier="Skipped", skipped=True, skip_reason="No science window or strain rate data",
        )

    sr = strain_rate_1w[science_window.start_idx:science_window.end_idx]
    if len(sr) < 10:
        return MetricValue(
            name="SRCV", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="ProcessStability",
            tier="Skipped", skipped=True, skip_reason="Insufficient data in window",
        )

    mean_sr = np.mean(np.abs(sr))
    if mean_sr <= 0:
        return MetricValue(
            name="SRCV", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="ProcessStability",
            tier="Skipped", skipped=True, skip_reason="Zero mean strain rate",
        )

    srcv = np.std(sr) / mean_sr

    assessment, tier = T.assess_srcv(srcv)
    return MetricValue(
        name="SRCV", value=srcv, unit=None,
        assessment=assessment, stage=4, category="ProcessStability",
        tier=tier,
    )


def calculate_reflected_flatness(
    aligned_reflected: np.ndarray,
    science_window: ScienceWindow,
) -> list[MetricValue]:
    """Compute RPFI_trend + RPFI_noise within the science window.

    Linear regression of the reflected pulse over the science window
    decomposes its variation into a trend (slope) and a residual
    (noise) component, both normalised by the window-mean amplitude:

        RPFI_trend = |slope| · N / mean(|ε_r|)
        RPFI_noise = std(ε_r − fit) / mean(|ε_r|)

    The ``N`` factor on the trend converts the per-sample slope to the
    fractional change *over the full window* — this normalisation
    makes the metric sample-rate-independent.  The terse class-internal
    formula previously written as ``|m_linear| / mean(eps_r)`` was
    missing this factor (A17 audit).

    Parameters
    ----------
    aligned_reflected : np.ndarray
        Aligned reflected pulse (dimensionless strain).
    science_window : ScienceWindow
        Window slicer.

    Returns
    -------
    list of MetricValue
        ``[RPFI_trend, RPFI_noise]`` — both dimensionless.  Tier
        bandings from ``T.assess_rpfi_trend`` / ``assess_rpfi_noise``.
    """
    if science_window is None or aligned_reflected is None:
        return [
            MetricValue(name="RPFI_trend", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="No data"),
            MetricValue(name="RPFI_noise", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="No data"),
        ]

    ref = aligned_reflected[science_window.start_idx:science_window.end_idx]
    if len(ref) < 10:
        return [
            MetricValue(name="RPFI_trend", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="Insufficient data"),
            MetricValue(name="RPFI_noise", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="Insufficient data"),
        ]

    mean_ref = np.mean(np.abs(ref))
    if mean_ref <= 0:
        return [
            MetricValue(name="RPFI_trend", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="Zero mean reflected strain"),
            MetricValue(name="RPFI_noise", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="Zero mean reflected strain"),
        ]

    x = np.arange(len(ref))
    coeffs = np.polyfit(x, ref, 1)
    slope = coeffs[0]
    trend = abs(slope) * len(ref) / mean_ref  # normalized trend over window
    residuals = ref - np.polyval(coeffs, x)
    noise = np.std(residuals) / mean_ref

    assessment_trend, tier_trend = T.assess_rpfi_trend(trend)
    assessment_noise, tier_noise = T.assess_rpfi_noise(noise)
    return [
        MetricValue(name="RPFI_trend", value=trend, unit=None,
                    assessment=assessment_trend, stage=4, category="ProcessStability",
                    tier=tier_trend),
        MetricValue(name="RPFI_noise", value=noise, unit=None,
                    assessment=assessment_noise, stage=4, category="ProcessStability",
                    tier=tier_noise),
    ]


def calculate_concordance(
    stress_1w: np.ndarray,
    stress_3w: np.ndarray,
    science_window: ScienceWindow,
) -> list[MetricValue]:
    """Compute CCC (Lin's Concordance) and NRMSE within science window.

    CCC = 2*r*s1*s3 / (s1² + s3² + (mu1 - mu3)²)
    NRMSE = sqrt(mean((s1 - s3)²)) / mean(s3)
    """
    if science_window is None:
        return [
            MetricValue(name="CCC", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="No science window"),
            MetricValue(name="NRMSE", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="No science window"),
        ]

    s1 = stress_1w[science_window.start_idx:science_window.end_idx]
    s3 = stress_3w[science_window.start_idx:science_window.end_idx]

    if len(s1) < 10 or len(s3) < 10:
        return [
            MetricValue(name="CCC", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="Insufficient data"),
            MetricValue(name="NRMSE", value=float('nan'), unit=None,
                        assessment="Skipped", stage=4, category="ProcessStability",
                        tier="Skipped", skipped=True, skip_reason="Insufficient data"),
        ]

    mu1, mu3 = np.mean(s1), np.mean(s3)
    sd1, sd3 = np.std(s1), np.std(s3)

    if sd1 <= 0 or sd3 <= 0:
        ccc_val = 0.0
    else:
        r = np.corrcoef(s1, s3)[0, 1]
        if math.isnan(r):
            r = 0.0
        ccc_val = (2.0 * r * sd1 * sd3) / (sd1**2 + sd3**2 + (mu1 - mu3)**2)

    mean_s3 = np.mean(np.abs(s3))
    if mean_s3 > 0:
        nrmse_val = math.sqrt(np.mean((s1 - s3)**2)) / mean_s3
    else:
        nrmse_val = float('nan')

    assessment_ccc, tier_ccc = T.assess_ccc(ccc_val)
    assessment_nrmse, tier_nrmse = T.assess_nrmse(nrmse_val)
    return [
        MetricValue(name="CCC", value=ccc_val, unit=None,
                    assessment=assessment_ccc, stage=4, category="ProcessStability",
                    tier=tier_ccc),
        MetricValue(name="NRMSE", value=nrmse_val, unit=None,
                    assessment=assessment_nrmse, stage=4, category="ProcessStability",
                    tier=tier_nrmse),
    ]



def calculate_inertia_contribution(
    strain_rate_1w: np.ndarray,
    stress_1w: np.ndarray,
    time: np.ndarray,
    science_window: ScienceWindow,
    specimen_density: float | None,
    specimen_diameter: float,
    specimen_length: float,
    stress_rel_unc: float = 0.0,
    strain_rate_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute ISC: max inertia-stress contribution within the science window.

    Davies-Hunter inertia correction split into radial + axial terms:

        σ_inertia(t) = ρ_s · a² · ε̈ / 8 + ρ_s · L² · ε̈ / 6

    where ``a = D/2`` is the specimen radius, ``L`` is its length, and
    ``ε̈ = d(strain_rate)/dt``.  ISC reports the maximum ratio
    ``σ_inertia / σ_measured`` over samples where the measured stress
    is at least 10 % of its peak (avoids noise inflation during ramp).

    Parameters
    ----------
    strain_rate_1w, stress_1w : np.ndarray
        SI: 1/s and Pa respectively.
    time : np.ndarray
        Time vector (s, SI).
    science_window : ScienceWindow
        Window slicer.
    specimen_density : float or None
        Density (kg/m³); skipped when ``None``.
    specimen_diameter, specimen_length : float
        Geometry (m, SI).
    stress_rel_unc, strain_rate_rel_unc : float, optional
        Relative uncertainties — RSS-combined into the ISC uncertainty.

    Returns
    -------
    MetricValue
        ``ISC`` — dimensionless ratio.  Tier from ``T.assess_isc``.
    """
    if (science_window is None or specimen_density is None or
            strain_rate_1w is None or stress_1w is None):
        return MetricValue(
            name="ISC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="Conservation",
            tier="Skipped", skipped=True, skip_reason="Missing required data",
        )

    if specimen_density <= 0 or specimen_diameter <= 0 or specimen_length <= 0:
        return MetricValue(
            name="ISC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="Conservation",
            tier="Skipped", skipped=True, skip_reason="Invalid specimen geometry",
        )

    sr = strain_rate_1w[science_window.start_idx:science_window.end_idx]
    stress = np.abs(stress_1w[science_window.start_idx:science_window.end_idx])

    if len(sr) < 10:
        return MetricValue(
            name="ISC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="Conservation",
            tier="Skipped", skipped=True, skip_reason="Insufficient data in window",
        )

    # Compute strain acceleration (d(strain_rate)/dt)
    dt = time[1] - time[0] if len(time) > 1 else 1.0
    dt_sec = dt  # already in seconds
    eps_ddot = np.gradient(sr, dt_sec)  # 1/s²

    # All inputs in SI: rho (kg/m³), diameter (m), length (m)
    rho_kg_m3 = specimen_density
    a_m = specimen_diameter / 2.0
    l_m = specimen_length

    # sigma_inertia in Pa, stress is in Pa — both SI
    sigma_inertia_pa = rho_kg_m3 * a_m**2 * eps_ddot / 8.0 + rho_kg_m3 * l_m**2 * eps_ddot / 6.0
    sigma_inertia_mpa = np.abs(sigma_inertia_pa)

    # ISC = max ratio where stress is significant
    peak_stress = np.max(stress)
    if peak_stress <= 0:
        return MetricValue(
            name="ISC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="Conservation",
            tier="Skipped", skipped=True, skip_reason="Zero stress in window",
        )

    valid = stress > 0.1 * peak_stress
    if not np.any(valid):
        return MetricValue(
            name="ISC", value=0.0, unit=None,
            assessment="NegligibleInertia", stage=4, category="Conservation",
            tier="Pass",
        )

    isc_ratio = sigma_inertia_mpa[valid] / stress[valid]
    isc_max = float(np.max(isc_ratio))

    # Propagate uncertainty: σ_inertia ∝ ε̈ (strain_rate_rel_unc), σ_measured (stress_rel_unc)
    uncertainty = None
    if stress_rel_unc > 0 or strain_rate_rel_unc > 0:
        uncertainty = isc_max * math.sqrt(strain_rate_rel_unc**2 + stress_rel_unc**2)

    assessment, tier = T.assess_isc(isc_max)
    return MetricValue(
        name="ISC", value=isc_max, unit=None,
        assessment=assessment, stage=4, category="Conservation",
        tier=tier, uncertainty=uncertainty,
    )


# =============================================================================
# Shared helper: Lin's Concordance Correlation Coefficient
# =============================================================================

def _compute_ccc(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Lin's Concordance Correlation Coefficient between two arrays.

    CCC = 2*r*sd_a*sd_b / (sd_a² + sd_b² + (mu_a - mu_b)²)

    Returns 0.0 when either array has zero variance or NaN correlation.
    """
    mu_a, mu_b = np.mean(a), np.mean(b)
    sd_a, sd_b = np.std(a), np.std(b)

    if sd_a <= 0 or sd_b <= 0:
        return 0.0

    r = np.corrcoef(a, b)[0, 1]
    if math.isnan(r):
        return 0.0

    return (2.0 * r * sd_a * sd_b) / (sd_a**2 + sd_b**2 + (mu_a - mu_b)**2)


def _fisher_se(ccc: float, n: int) -> float | None:
    """Approximate standard error of CCC via Fisher z-transform.

    SE(CCC) ≈ (1 - CCC²) / sqrt(N - 2)

    Returns None if N < 4 (insufficient for estimation).
    """
    if n < 4:
        return None
    return (1.0 - ccc**2) / math.sqrt(n - 2)


# =============================================================================
# Derived-series concordance metrics
# =============================================================================

def calculate_energy_concordance(
    sed_1w: np.ndarray | None,
    sed_3w: np.ndarray | None,
    science_window: ScienceWindow,
    sed_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute ECC: Lin's CCC between SED_1w and SED_3w in science window.

    Validates strain_energy_density, total_absorbed_energy, and
    specific_energy_absorption series.  Integration smooths noise,
    so bounds match stress CCC.

    References:
        Song & Chen (2005), Exp. Mechanics 45(4) — energy balance.
        Chen & Song (2011), §4.3 — energy partition analysis.
    """
    if science_window is None or sed_1w is None or sed_3w is None:
        return MetricValue(
            name="ECC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Missing SED data or science window",
        )

    s1 = sed_1w[science_window.start_idx:science_window.end_idx]
    s3 = sed_3w[science_window.start_idx:science_window.end_idx]

    if len(s1) < 10 or len(s3) < 10:
        return MetricValue(
            name="ECC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Insufficient data in window",
        )

    ecc = _compute_ccc(s1, s3)
    n = len(s1)

    # Statistical uncertainty via Fisher z-transform
    uncertainty = _fisher_se(ecc, n)

    assessment, tier = T.assess_ecc(ecc)
    return MetricValue(
        name="ECC", value=ecc, unit=None,
        assessment=assessment, stage=4, category="DerivedSeriesQuality",
        tier=tier, uncertainty=uncertainty,
        context={"n_points": n, "input_sed_rel_unc": sed_rel_unc},
    )


def calculate_power_density_concordance(
    power_density_1w: np.ndarray | None,
    power_density_3w: np.ndarray | None,
    science_window: ScienceWindow,
    power_density_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute PDC: Lin's CCC between P_1w and P_3w in science window.

    Validates power_density series.  P = σ × ε̇ amplifies disagreements
    in both stress and strain rate multiplicatively, so bounds are
    relaxed relative to stress CCC.

    References:
        Wright (2002), The Mechanics of Adiabatic Shear Bands, Ch. 2.
        Zerilli & Armstrong (1987), J. Appl. Phys. 61(5).
    """
    if science_window is None or power_density_1w is None or power_density_3w is None:
        return MetricValue(
            name="PDC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Missing power density data or science window",
        )

    p1 = power_density_1w[science_window.start_idx:science_window.end_idx]
    p3 = power_density_3w[science_window.start_idx:science_window.end_idx]

    if len(p1) < 10 or len(p3) < 10:
        return MetricValue(
            name="PDC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Insufficient data in window",
        )

    pdc = _compute_ccc(p1, p3)
    n = len(p1)

    uncertainty = _fisher_se(pdc, n)

    assessment, tier = T.assess_pdc(pdc)
    return MetricValue(
        name="PDC", value=pdc, unit=None,
        assessment=assessment, stage=4, category="DerivedSeriesQuality",
        tier=tier, uncertainty=uncertainty,
        context={"n_points": n, "input_power_rel_unc": power_density_rel_unc},
    )


def calculate_whr_concordance(
    whr_1w: np.ndarray | None,
    whr_3w: np.ndarray | None,
    science_window: ScienceWindow,
    whr_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute WHR_CCC: Lin's CCC between θ_1w and θ_3w in science window.

    Validates work_hardening_rate series.  θ = dσ/dε is a derivative
    that amplifies 1w/3w differences invisible in stress, so bounds
    are the most relaxed of the concordance family.

    References:
        Kocks & Mecking (2003), Prog. Mater. Sci. 48(3), pp. 171–273.
        Follansbee & Kocks (1988), Acta Metallurgica 36(1).
    """
    if science_window is None or whr_1w is None or whr_3w is None:
        return MetricValue(
            name="WHR_CCC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Missing WHR data or science window",
        )

    w1 = whr_1w[science_window.start_idx:science_window.end_idx]
    w3 = whr_3w[science_window.start_idx:science_window.end_idx]

    if len(w1) < 10 or len(w3) < 10:
        return MetricValue(
            name="WHR_CCC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Insufficient data in window",
        )

    whr_ccc = _compute_ccc(w1, w3)
    n = len(w1)

    uncertainty = _fisher_se(whr_ccc, n)

    assessment, tier = T.assess_whr_ccc(whr_ccc)
    return MetricValue(
        name="WHR_CCC", value=whr_ccc, unit=None,
        assessment=assessment, stage=4, category="DerivedSeriesQuality",
        tier=tier, uncertainty=uncertainty,
        context={"n_points": n, "input_whr_rel_unc": whr_rel_unc},
    )


def calculate_velocity_deformation_crosscheck(
    deformation_velocity: np.ndarray | None,
    strain_rate_1w: np.ndarray | None,
    specimen_length: float,
    science_window: ScienceWindow,
    velocity_rel_unc: float = 0.0,
) -> MetricValue:
    """Compute VDC: NRMSE between v_def and ε̇_1w × L₀ in science window.

    Cross-validates deformation_velocity (all 3 pulses: c(ε_i − ε_r − ε_t))
    against 1-wave strain rate × specimen length (reflected only: −2cε_r/L × L).
    These use independent pulse combinations, so agreement is a genuine
    cross-check.

    References:
        Gray (2000), ASM Vol. 8 — independent velocity and strain rate derivations.
        Chen & Song (2011), Eq. 2.15–2.17.
    """
    if (science_window is None or deformation_velocity is None or
            strain_rate_1w is None):
        return MetricValue(
            name="VDC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Missing velocity or strain rate data",
        )

    if specimen_length <= 0:
        return MetricValue(
            name="VDC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Invalid specimen length",
        )

    v_def = deformation_velocity[science_window.start_idx:science_window.end_idx]
    sr = strain_rate_1w[science_window.start_idx:science_window.end_idx]

    if len(v_def) < 10 or len(sr) < 10:
        return MetricValue(
            name="VDC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Insufficient data in window",
        )

    # ε̇_1w × L₀ gives velocity from strain-rate domain (m/s)
    v_from_sr = np.abs(sr) * specimen_length

    mean_ref = np.mean(v_from_sr)
    if mean_ref <= 0:
        return MetricValue(
            name="VDC", value=float('nan'), unit=None,
            assessment="Skipped", stage=4, category="DerivedSeriesQuality",
            tier="Skipped", skipped=True, skip_reason="Zero reference velocity",
        )

    vdc = float(math.sqrt(np.mean((np.abs(v_def) - v_from_sr)**2)) / mean_ref)

    # Uncertainty: both velocity terms carry independent velocity_rel_unc
    uncertainty = None
    if velocity_rel_unc > 0:
        uncertainty = vdc * math.sqrt(2) * velocity_rel_unc

    assessment, tier = T.assess_vdc(vdc)
    return MetricValue(
        name="VDC", value=vdc, unit=None,
        assessment=assessment, stage=4, category="DerivedSeriesQuality",
        tier=tier, uncertainty=uncertainty,
    )
