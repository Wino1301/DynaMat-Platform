"""SHPB metric thresholds + assessment-string mapping.

Role
----
Single source of truth for every numeric cutoff that decides whether a
contextual-validity metric is in the Pass / Acceptable / Failed band,
plus the small ``assess_*`` family that maps a metric's numeric value
onto an :class:`Assessment` (label + tier) for downstream rendering.
Stage modules import this as ``from . import thresholds as T`` and
reach in via ``T.<CONSTANT>`` / ``T.assess_<metric>(value)`` — keeping
all decision boundaries reviewable in one file.

Ontology Terms
--------------
None directly read or written.  The ``Assessment.label`` strings flow
into ``dyn:Metric_<name>`` annotations + ``dqv:QualityMeasurement``
BNodes via :mod:`metrics.bridge`; the ``Assessment.tier`` strings are
purely display-side (trust card colour-coding).  The numeric thresholds
themselves are not represented in the ontology — they are
implementation choices documented inline by per-block comments.

Related Modules
---------------
- :mod:`metrics.dataclasses` — :class:`MetricValue.assessment` and
  ``.tier`` carry the strings produced here.
- :mod:`metrics.stage_0_critical` … :mod:`metrics.stage_8_annotations`
  — every stage imports this module as ``T``; the assessors are
  paired one-to-one with metrics defined in those files.
- :mod:`mechanical.shpb.core.stress_strain` — re-imports
  :data:`TAYLOR_QUINNEY_BETA` as the calculator's default Taylor-Quinney
  coefficient; this file is the canonical home of the constant.

Public API
----------
- :class:`Assessment` — ``(label, tier)`` NamedTuple, return type of
  every ``assess_*`` function.
- :data:`TAYLOR_QUINNEY_BETA` — Taylor-Quinney coefficient (0.9).
- 25 ``assess_<metric>`` functions — each takes a metric's numeric value
  and returns an :class:`Assessment`.  One per non-Informational metric
  with a Pass/Acceptable/Failed banding; Informational metrics (ATR,
  BI, EAE, IOD, VCI) emit their tier inline because they carry no
  pass/fail decision.  Stage 2 GDI is the lone metric with a Pass /
  Failed (no Acceptable) inline assessor — the Davies-Hunter L/D
  minimum is hard / soft only.
- ~50 named threshold constants grouped by stage.

Notes
-----
- Threshold comparison conventions: ``>=`` / ``<=`` is used at the
  Pass/Acceptable boundary so that boundary values land in the better
  band.  The Acceptable/Failed boundary uses strict ``<`` / ``>`` so a
  value at exactly the cutoff lands in Failed.
- Several stages have a "Pass" branch and a "Critical" branch (Stage 0)
  or an "Informational" branch (Stages 5/6/7) — see the per-function
  bodies for the full mapping.
- Section banners are duplicated where a stage gained derived-series
  metrics later (e.g. Stage 4 has both the original FBC/SRCV/RPFI/CCC
  block and a Derived-Series Concordance block).  The duplication is
  load-bearing for grep navigation; do not consolidate without also
  updating per-block comments.
"""

from typing import NamedTuple


class Assessment(NamedTuple):
    """Return value of every ``assess_*`` function.

    Tuple-compatible (``label, tier = T.assess_X(value)`` still works), but
    type-annotates the two-string contract that consumers across all 9 stage
    files rely on.  ``label`` is the semantic outcome string written into
    ``MetricValue.assessment`` (e.g. ``"HighTrust"``, ``"BarrelingDetected"``)
    and ``tier`` is the display tier (``"Pass"`` / ``"Acceptable"`` /
    ``"Failed"`` / ``"Critical"`` / ``"Informational"``) written into
    ``MetricValue.tier``.
    """
    label: str
    tier: str


# =============================================================================
# Stage 0: Critical Pre-Check
# =============================================================================
SCD_CRITICAL = 0          # Any clipping = critical fail
PSC_CRITICAL = 1.0        # PSC < 1.0 = pulse overlap = critical fail

# =============================================================================
# Stage 1: Signal Quality
# =============================================================================
BQI_GOOD = 0.001          # Both offset and drift should be < 0.1% of full scale
BQI_ACCEPTABLE = 0.005

# =============================================================================
# Stage 2: Pre-Conditions
# =============================================================================
GDI_OPTIMAL_LOW = 0.5     # L/D below = friction risk (kept for annotations)
GDI_OPTIMAL_HIGH = 2.0    # L/D above = inertia risk (kept for annotations)
# Impedance match ratio bands.  Non-monotonic: a specimen far softer than
# the bars transmits nothing, one far stiffer dominates the response, so
# only the middle band passes.
IMR_HIGHLY_MISMATCHED = 0.1
IMR_MATCHED_LOW = 0.5
IMR_MATCHED_HIGH = 2.0
DSI_PASS = 0.10
DSI_ACCEPTABLE = 0.15
SRI_SAFE = 1.5
SRI_OVERLAP = 1.0

# =============================================================================
# Stage 3: Equilibrium & Timing
# =============================================================================
REI_ADEQUATE = 1.0
REI_BORDERLINE = 0.8      # shelf below REI_ADEQUATE that still reads Acceptable
REI_REVERBERATIONS_REQUIRED = 3  # conservative minimum

# =============================================================================
# Stage 4: Science Window Metrics
# =============================================================================
FBC_PASS = 0.90
FBC_ACCEPTABLE = 0.85

SRCV_PASS = 0.20
SRCV_ACCEPTABLE = 0.35

RPFI_PASS = 0.20
RPFI_ACCEPTABLE = 0.35

CCC_PASS = 0.95
CCC_ACCEPTABLE = 0.90

NRMSE_PASS = 0.15
NRMSE_ACCEPTABLE = 0.25

ISC_NEGLIGIBLE = 0.03
ISC_SIGNIFICANT = 0.05

# =============================================================================
# Stage 5: Conservation
# =============================================================================
E_BAL_LOW = 0.9
E_BAL_HIGH = 1.1
E_BAL_ACCEPTABLE_LOW = 0.85
E_BAL_ACCEPTABLE_HIGH = 1.15
MCI_LOW = 0.95
MCI_HIGH = 1.05
MCI_ACCEPTABLE_LOW = 0.85
MCI_ACCEPTABLE_HIGH = 1.15
KEI_COMPLETE = 0.01
KEI_MINOR = 0.05
KEI_INCOMPLETE = 0.10

# =============================================================================
# Stage 6: Global Sanity
# =============================================================================
SNR_TRS_GOOD = 30.0       # dB
SNR_TRS_ACCEPTABLE = 20.0
TAIL_TRUNCATION_THRESHOLD = 0.02  # fraction of peak
ATR_NEGLIGIBLE = 20.0     # K
ATR_MODERATE = 50.0       # K (triggers SignificantThermalSoftening above this)
ATR_SIGNIFICANT = 80.0

# =============================================================================
# Stage 7: Post-Test Validation
# =============================================================================
VCI_TOLERANCE = 0.05      # |VCI - 1.0| < 0.05 for metals
BI_UNIFORM = 1.05         # BI < 1.05 = uniform deformation
SVC_LOW = 0.90
SVC_HIGH = 1.10

# =============================================================================
# Stage 3: Velocity Consistency (new — derived-series metrics)
# =============================================================================
VCI_VEL_GOOD_LOW = 0.90
VCI_VEL_GOOD_HIGH = 1.10
VCI_VEL_ACCEPTABLE_LOW = 0.85
VCI_VEL_ACCEPTABLE_HIGH = 1.20

# =============================================================================
# Stage 4: Derived-Series Concordance (new)
# =============================================================================
# Energy Concordance — integration smooths noise, same bounds as stress CCC
ECC_PASS = 0.95
ECC_ACCEPTABLE = 0.90

# Power Density Concordance — multiplicative noise amplification, relaxed
PDC_PASS = 0.90
PDC_ACCEPTABLE = 0.80

# Work Hardening Rate Concordance — derivative amplifies noise, most relaxed
WHR_CCC_PASS = 0.85
WHR_CCC_ACCEPTABLE = 0.70

# Velocity-Deformation Cross-check — NRMSE, same as stress NRMSE
VDC_PASS = 0.15
VDC_ACCEPTABLE = 0.25

# =============================================================================
# Stage 6: Derived-Series Sanity (new)
# =============================================================================
CPI_MAINTAINED = 1.0
CPI_BRIEF_SEPARATION = 0.95

WHR_SNR_GOOD = 10.0       # dB
WHR_SNR_ACCEPTABLE = 5.0  # dB

# =============================================================================
# Stage 2: Transmission Coefficient (elastic bar-to-bar tests)
# =============================================================================
TC_PASS_LOW = 0.95
TC_PASS_HIGH = 1.05
TC_ACCEPTABLE_LOW = 0.90
TC_ACCEPTABLE_HIGH = 1.10

# =============================================================================
# Taylor-Quinney coefficient
# =============================================================================
TAYLOR_QUINNEY_BETA = 0.9


def assess_fbc(value: float) -> Assessment:
    """Band force balance — higher is better, cut at ``FBC_PASS`` / ``FBC_ACCEPTABLE``."""
    if value >= FBC_PASS:
        return Assessment("HighTrust", "Pass")
    elif value >= FBC_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("Poor", "Failed")


def assess_srcv(value: float) -> Assessment:
    """Band strain-rate scatter — lower is better, cut at ``SRCV_PASS`` / ``SRCV_ACCEPTABLE``."""
    if value <= SRCV_PASS:
        return Assessment("Excellent", "Pass")
    elif value <= SRCV_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("Poor", "Failed")


def assess_rpfi_trend(value: float) -> Assessment:
    """Band reflected-pulse drift — lower is better; failing label is ``SignificantTrend``."""
    if value < RPFI_PASS:
        return Assessment("Good", "Pass")
    elif value < RPFI_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("SignificantTrend", "Failed")


def assess_rpfi_noise(value: float) -> Assessment:
    """Band reflected-pulse noise — lower is better; failing label is ``SignificantNoise``."""
    if value < RPFI_PASS:
        return Assessment("Good", "Pass")
    elif value < RPFI_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("SignificantNoise", "Failed")


def assess_ccc(value: float) -> Assessment:
    """Band stress concordance — higher is better, cut at ``CCC_PASS`` / ``CCC_ACCEPTABLE``."""
    if value >= CCC_PASS:
        return Assessment("HighTrust", "Pass")
    elif value >= CCC_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("Poor", "Failed")


def assess_nrmse(value: float) -> Assessment:
    """Band normalised RMS disagreement — lower is better."""
    if value < NRMSE_PASS:
        return Assessment("Good", "Pass")
    elif value < NRMSE_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("SignificantDisagreement", "Failed")


def assess_isc(value: float) -> Assessment:
    """Band the inertial stress share — lower is better; labels name the inertia level."""
    if value <= ISC_NEGLIGIBLE:
        return Assessment("NegligibleInertia", "Pass")
    elif value <= ISC_SIGNIFICANT:
        return Assessment("ModerateInertia", "Acceptable")
    else:
        return Assessment("SignificantInertia", "Failed")


def assess_e_bal(value: float) -> Assessment:
    """Band energy balance two-sided about 1.0 — both directions fail alike."""
    if E_BAL_LOW <= value <= E_BAL_HIGH:
        return Assessment("EnergyConserved", "Pass")
    elif E_BAL_ACCEPTABLE_LOW <= value <= E_BAL_ACCEPTABLE_HIGH:
        return Assessment("AcceptableEnergyBalance", "Acceptable")
    else:
        return Assessment("EnergyImbalance", "Failed")


def assess_mci(value: float) -> Assessment:
    """Band momentum balance two-sided about 1.0 — both directions fail alike."""
    if MCI_LOW <= value <= MCI_HIGH:
        return Assessment("MomentumConserved", "Pass")
    elif MCI_ACCEPTABLE_LOW <= value <= MCI_ACCEPTABLE_HIGH:
        return Assessment("AcceptableMomentumBalance", "Acceptable")
    else:
        return Assessment("MomentumImbalance", "Failed")


def assess_kei(value: float) -> Assessment:
    """Band residual kinetic energy — lower is better; the top two bands both fail."""
    if value <= KEI_COMPLETE:
        return Assessment("TestComplete", "Pass")
    elif value <= KEI_MINOR:
        return Assessment("MinorResidualMotion", "Acceptable")
    elif value <= KEI_INCOMPLETE:
        return Assessment("IncompleteDeformation", "Failed")
    else:
        return Assessment("SignificantResidualMotion", "Failed")


def assess_svc(value: float) -> Assessment:
    """Band strain agreement two-sided about 1.0; the failing label names the direction."""
    if SVC_LOW <= value <= SVC_HIGH:
        return Assessment("AcceptableStrainAgreement", "Pass")
    elif value > SVC_HIGH:
        return Assessment("SignalOverestimates", "Failed")
    else:
        return Assessment("SignalUnderestimates", "Failed")


def assess_psc(value: float) -> Assessment:
    """Gate pulse separation — below ``PSC_CRITICAL`` is a critical fail, not a Failed tier."""
    if value >= PSC_CRITICAL:
        return Assessment("PulsesSeparated", "Pass")
    else:
        return Assessment("CriticalFail", "Critical")


def assess_rei(value: float) -> Assessment:
    """Band reverberation adequacy — higher is better, with a borderline shelf at ``REI_BORDERLINE``."""
    if value > REI_ADEQUATE:
        return Assessment("AdequateReverberations", "Pass")
    elif value >= REI_BORDERLINE:
        return Assessment("Borderline", "Acceptable")
    else:
        return Assessment("InsufficientReverberations", "Failed")


def assess_snr(value: float) -> Assessment:
    """Band transmitted-signal SNR in dB — higher is better."""
    if value >= SNR_TRS_GOOD:
        return Assessment("GoodSNR", "Pass")
    elif value >= SNR_TRS_ACCEPTABLE:
        return Assessment("AcceptableSNR", "Acceptable")
    else:
        return Assessment("LowSNR", "Failed")


def assess_imr(value: float) -> Assessment:
    """Band impedance match — non-monotonic: only ``[IMR_MATCHED_LOW, IMR_MATCHED_HIGH)`` passes."""
    if value < IMR_HIGHLY_MISMATCHED:
        return Assessment("HighlyMismatched", "Failed")
    elif value < IMR_MATCHED_LOW:
        return Assessment("ModeratelyMismatched", "Acceptable")
    elif value < IMR_MATCHED_HIGH:
        return Assessment("WellMatched", "Pass")
    else:
        return Assessment("SpecimenDominant", "Failed")


def assess_dsi(value: float) -> Assessment:
    """Band dispersion severity — lower is better; labels escalate the correction advice."""
    if value < DSI_PASS:
        return Assessment("DispersionNegligible", "Pass")
    elif value < DSI_ACCEPTABLE:
        return Assessment("DispersionCorrectionRecommended", "Acceptable")
    else:
        return Assessment("DispersionCorrectionRequired", "Failed")


def assess_sri(value: float) -> Assessment:
    """Band secondary-reflection margin — higher is better."""
    if value > SRI_SAFE:
        return Assessment("NoSecondaryReflectionRisk", "Pass")
    elif value > SRI_OVERLAP:
        return Assessment("LatePulseContaminationRisk", "Acceptable")
    else:
        return Assessment("SecondaryReflectionOverlap", "Failed")


# =============================================================================
# Derived-Series Metric Assessors
# =============================================================================

def assess_vci_vel(value: float) -> Assessment:
    """Band velocity consistency two-sided about 1.0."""
    if VCI_VEL_GOOD_LOW <= value <= VCI_VEL_GOOD_HIGH:
        return Assessment("Good", "Pass")
    elif VCI_VEL_ACCEPTABLE_LOW <= value <= VCI_VEL_ACCEPTABLE_HIGH:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("VelocityMismatch", "Failed")


def assess_ecc(value: float) -> Assessment:
    """Band energy concordance — higher is better; same bounds as stress CCC."""
    if value >= ECC_PASS:
        return Assessment("HighTrust", "Pass")
    elif value >= ECC_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("Poor", "Failed")


def assess_pdc(value: float) -> Assessment:
    """Band power-density concordance — higher is better; relaxed for multiplicative noise."""
    if value >= PDC_PASS:
        return Assessment("Good", "Pass")
    elif value >= PDC_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("Poor", "Failed")


def assess_whr_ccc(value: float) -> Assessment:
    """Band work-hardening-rate concordance — higher is better; most relaxed of the concordances."""
    if value >= WHR_CCC_PASS:
        return Assessment("Good", "Pass")
    elif value >= WHR_CCC_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("Poor", "Failed")


def assess_vdc(value: float) -> Assessment:
    """Band the velocity-deformation cross-check (an NRMSE) — lower is better."""
    if value < VDC_PASS:
        return Assessment("Good", "Pass")
    elif value < VDC_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("SignificantDisagreement", "Failed")


def assess_cpi(value: float) -> Assessment:
    """Band contact persistence — higher is better; below ``CPI_BRIEF_SEPARATION`` is loss of contact."""
    if value >= CPI_MAINTAINED:
        return Assessment("ContactMaintained", "Pass")
    elif value >= CPI_BRIEF_SEPARATION:
        return Assessment("BriefSeparation", "Acceptable")
    else:
        return Assessment("LossOfContact", "Failed")


def assess_whr_snr(value: float) -> Assessment:
    """Band work-hardening-rate SNR in dB — higher is better."""
    if value >= WHR_SNR_GOOD:
        return Assessment("Good", "Pass")
    elif value >= WHR_SNR_ACCEPTABLE:
        return Assessment("Acceptable", "Acceptable")
    else:
        return Assessment("Noisy", "Failed")


def assess_tc(value: float) -> Assessment:
    """Band bar-to-bar transmission two-sided about 1.0."""
    if TC_PASS_LOW <= value <= TC_PASS_HIGH:
        return Assessment("ExcellentTransmission", "Pass")
    elif TC_ACCEPTABLE_LOW <= value <= TC_ACCEPTABLE_HIGH:
        return Assessment("MinorTransmissionLoss", "Acceptable")
    else:
        return Assessment("SignificantTransmissionLoss", "Failed")
