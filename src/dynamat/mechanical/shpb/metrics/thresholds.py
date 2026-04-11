"""All threshold constants and assessment string mappings for SHPB metrics.

Centralizes the decision logic from Section 7.3 of the refactoring spec.
"""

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
DSI_PASS = 0.10
DSI_ACCEPTABLE = 0.15
SRI_SAFE = 1.5
SRI_OVERLAP = 1.0

# =============================================================================
# Stage 3: Equilibrium & Timing
# =============================================================================
REI_ADEQUATE = 1.0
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


def assess_fbc(value: float) -> tuple[str, str]:
    if value >= FBC_PASS:
        return "HighTrust", "Pass"
    elif value >= FBC_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "Poor", "Failed"


def assess_srcv(value: float) -> tuple[str, str]:
    if value <= SRCV_PASS:
        return "Excellent", "Pass"
    elif value <= SRCV_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "Poor", "Failed"


def assess_rpfi_trend(value: float) -> tuple[str, str]:
    if value < RPFI_PASS:
        return "Good", "Pass"
    elif value < RPFI_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "SignificantTrend", "Failed"


def assess_rpfi_noise(value: float) -> tuple[str, str]:
    if value < RPFI_PASS:
        return "Good", "Pass"
    elif value < RPFI_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "SignificantNoise", "Failed"


def assess_ccc(value: float) -> tuple[str, str]:
    if value >= CCC_PASS:
        return "HighTrust", "Pass"
    elif value >= CCC_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "Poor", "Failed"


def assess_nrmse(value: float) -> tuple[str, str]:
    if value < NRMSE_PASS:
        return "Good", "Pass"
    elif value < NRMSE_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "SignificantDisagreement", "Failed"


def assess_gdi(value: float) -> tuple[str, str]:
    if value < GDI_OPTIMAL_LOW:
        return "FrictionRisk", "Failed"
    elif value > GDI_OPTIMAL_HIGH:
        return "InertiaRisk", "Failed"
    else:
        return "NearOptimalGeometry", "Pass"


def assess_isc(value: float) -> tuple[str, str]:
    if value <= ISC_NEGLIGIBLE:
        return "NegligibleInertia", "Pass"
    elif value <= ISC_SIGNIFICANT:
        return "ModerateInertia", "Acceptable"
    else:
        return "SignificantInertia", "Failed"


def assess_e_bal(value: float) -> tuple[str, str]:
    if E_BAL_LOW <= value <= E_BAL_HIGH:
        return "EnergyConserved", "Pass"
    elif E_BAL_ACCEPTABLE_LOW <= value <= E_BAL_ACCEPTABLE_HIGH:
        return "AcceptableEnergyBalance", "Acceptable"
    else:
        return "EnergyImbalance", "Failed"


def assess_mci(value: float) -> tuple[str, str]:
    if MCI_LOW <= value <= MCI_HIGH:
        return "MomentumConserved", "Pass"
    elif MCI_ACCEPTABLE_LOW <= value <= MCI_ACCEPTABLE_HIGH:
        return "AcceptableMomentumBalance", "Acceptable"
    else:
        return "MomentumImbalance", "Failed"


def assess_kei(value: float) -> tuple[str, str]:
    if value <= KEI_COMPLETE:
        return "TestComplete", "Pass"
    elif value <= KEI_MINOR:
        return "MinorResidualMotion", "Acceptable"
    elif value <= KEI_INCOMPLETE:
        return "IncompleteDeformation", "Failed"
    else:
        return "SignificantResidualMotion", "Failed"


def assess_bi(value: float) -> tuple[str, str]:
    if abs(value - 1.0) < 0.02:
        return "UniformDeformation", "Pass"
    elif value > BI_UNIFORM:
        return "BarrelingDetected", "Failed"
    elif value < 0.95:
        return "AnomalousContraction", "Failed"
    else:
        return "MinorNonUniformity", "Acceptable"


def assess_svc(value: float) -> tuple[str, str]:
    if SVC_LOW <= value <= SVC_HIGH:
        return "AcceptableStrainAgreement", "Pass"
    elif value > SVC_HIGH:
        return "SignalOverestimates", "Failed"
    else:
        return "SignalUnderestimates", "Failed"


def assess_vci(value: float) -> tuple[str, str]:
    if abs(value - 1.0) <= VCI_TOLERANCE:
        return "VolumeConserved", "Pass"
    else:
        return "VolumeDeviation", "Failed"


def assess_psc(value: float) -> tuple[str, str]:
    if value >= 1.0:
        return "PulsesSeparated", "Pass"
    else:
        return "CriticalFail", "Critical"


def assess_rei(value: float) -> tuple[str, str]:
    if value > REI_ADEQUATE:
        return "AdequateReverberations", "Pass"
    elif value >= 0.8:
        return "Borderline", "Acceptable"
    else:
        return "InsufficientReverberations", "Failed"


def assess_snr(value: float) -> tuple[str, str]:
    if value >= SNR_TRS_GOOD:
        return "GoodSNR", "Pass"
    elif value >= SNR_TRS_ACCEPTABLE:
        return "AcceptableSNR", "Acceptable"
    else:
        return "LowSNR", "Failed"


def assess_atr(value: float) -> tuple[str, str]:
    if value < ATR_NEGLIGIBLE:
        return "NegligibleThermalEffect", "Pass"
    elif value < ATR_MODERATE:
        return "ModerateThermalSoftening", "Acceptable"
    else:
        return "SignificantThermalSoftening", "Failed"


def assess_imr(value: float) -> tuple[str, str]:
    if value < 0.1:
        return "HighlyMismatched", "Failed"
    elif value < 0.5:
        return "ModeratelyMismatched", "Acceptable"
    elif value < 2.0:
        return "WellMatched", "Pass"
    else:
        return "SpecimenDominant", "Failed"


def assess_dsi(value: float) -> tuple[str, str]:
    if value < DSI_PASS:
        return "DispersionNegligible", "Pass"
    elif value < DSI_ACCEPTABLE:
        return "DispersionCorrectionRecommended", "Acceptable"
    else:
        return "DispersionCorrectionRequired", "Failed"


def assess_sri(value: float) -> tuple[str, str]:
    if value > SRI_SAFE:
        return "NoSecondaryReflectionRisk", "Pass"
    elif value > SRI_OVERLAP:
        return "LatePulseContaminationRisk", "Acceptable"
    else:
        return "SecondaryReflectionOverlap", "Failed"


# =============================================================================
# Derived-Series Metric Assessors
# =============================================================================

def assess_vci_vel(value: float) -> tuple[str, str]:
    if VCI_VEL_GOOD_LOW <= value <= VCI_VEL_GOOD_HIGH:
        return "Good", "Pass"
    elif VCI_VEL_ACCEPTABLE_LOW <= value <= VCI_VEL_ACCEPTABLE_HIGH:
        return "Acceptable", "Acceptable"
    else:
        return "VelocityMismatch", "Failed"


def assess_ecc(value: float) -> tuple[str, str]:
    if value >= ECC_PASS:
        return "HighTrust", "Pass"
    elif value >= ECC_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "Poor", "Failed"


def assess_pdc(value: float) -> tuple[str, str]:
    if value >= PDC_PASS:
        return "Good", "Pass"
    elif value >= PDC_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "Poor", "Failed"


def assess_whr_ccc(value: float) -> tuple[str, str]:
    if value >= WHR_CCC_PASS:
        return "Good", "Pass"
    elif value >= WHR_CCC_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "Poor", "Failed"


def assess_vdc(value: float) -> tuple[str, str]:
    if value < VDC_PASS:
        return "Good", "Pass"
    elif value < VDC_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "SignificantDisagreement", "Failed"


def assess_cpi(value: float) -> tuple[str, str]:
    if value >= CPI_MAINTAINED:
        return "ContactMaintained", "Pass"
    elif value >= CPI_BRIEF_SEPARATION:
        return "BriefSeparation", "Acceptable"
    else:
        return "LossOfContact", "Failed"


def assess_whr_snr(value: float) -> tuple[str, str]:
    if value >= WHR_SNR_GOOD:
        return "Good", "Pass"
    elif value >= WHR_SNR_ACCEPTABLE:
        return "Acceptable", "Acceptable"
    else:
        return "Noisy", "Failed"


def assess_tc(value: float) -> tuple[str, str]:
    if TC_PASS_LOW <= value <= TC_PASS_HIGH:
        return "ExcellentTransmission", "Pass"
    elif TC_ACCEPTABLE_LOW <= value <= TC_ACCEPTABLE_HIGH:
        return "MinorTransmissionLoss", "Acceptable"
    else:
        return "SignificantTransmissionLoss", "Failed"
