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
VCI_VEL_GOOD_LOW = 0.95
VCI_VEL_GOOD_HIGH = 1.05
VCI_VEL_ACCEPTABLE_LOW = 0.90
VCI_VEL_ACCEPTABLE_HIGH = 1.10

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
# Taylor-Quinney coefficient
# =============================================================================
TAYLOR_QUINNEY_BETA = 0.9


def assess_fbc(value: float) -> str:
    if value >= FBC_PASS:
        return "HighTrust"
    elif value >= FBC_ACCEPTABLE:
        return "Acceptable"
    else:
        return "Poor"


def assess_srcv(value: float) -> str:
    if value <= SRCV_PASS:
        return "Excellent"
    elif value <= SRCV_ACCEPTABLE:
        return "Acceptable"
    else:
        return "Poor"


def assess_rpfi_trend(value: float) -> str:
    if value < RPFI_PASS:
        return "Good"
    elif value < RPFI_ACCEPTABLE:
        return "Acceptable"
    else:
        return "SignificantTrend"


def assess_rpfi_noise(value: float) -> str:
    if value < RPFI_PASS:
        return "Good"
    elif value < RPFI_ACCEPTABLE:
        return "Acceptable"
    else:
        return "SignificantNoise"


def assess_ccc(value: float) -> str:
    if value >= CCC_PASS:
        return "HighTrust"
    elif value >= CCC_ACCEPTABLE:
        return "Acceptable"
    else:
        return "Poor"


def assess_nrmse(value: float) -> str:
    if value < NRMSE_PASS:
        return "Good"
    elif value < NRMSE_ACCEPTABLE:
        return "Acceptable"
    else:
        return "SignificantDisagreement"


def assess_gdi(value: float) -> str:
    if value < GDI_OPTIMAL_LOW:
        return "FrictionRisk"
    elif value > GDI_OPTIMAL_HIGH:
        return "InertiaRisk"
    else:
        return "NearOptimalGeometry"


def assess_isc(value: float) -> str:
    if value <= ISC_NEGLIGIBLE:
        return "NegligibleInertia"
    elif value <= ISC_SIGNIFICANT:
        return "ModerateInertia"
    else:
        return "SignificantInertia"


def assess_e_bal(value: float) -> str:
    if E_BAL_LOW <= value <= E_BAL_HIGH:
        return "EnergyConserved"
    elif E_BAL_ACCEPTABLE_LOW <= value <= E_BAL_ACCEPTABLE_HIGH:
        return "AcceptableEnergyBalance"
    else:
        return "EnergyImbalance"


def assess_mci(value: float) -> str:
    if MCI_LOW <= value <= MCI_HIGH:
        return "MomentumConserved"
    elif MCI_ACCEPTABLE_LOW <= value <= MCI_ACCEPTABLE_HIGH:
        return "AcceptableMomentumBalance"
    else:
        return "MomentumImbalance"


def assess_kei(value: float) -> str:
    if value <= KEI_COMPLETE:
        return "TestComplete"
    elif value <= KEI_MINOR:
        return "MinorResidualMotion"
    elif value <= KEI_INCOMPLETE:
        return "IncompleteDeformation"
    else:
        return "SignificantResidualMotion"


def assess_bi(value: float) -> str:
    if abs(value - 1.0) < 0.02:
        return "UniformDeformation"
    elif value > BI_UNIFORM:
        return "BarrelingDetected"
    elif value < 0.95:
        return "AnomalousContraction"
    else:
        return "MinorNonUniformity"


def assess_svc(value: float) -> str:
    if SVC_LOW <= value <= SVC_HIGH:
        return "AcceptableStrainAgreement"
    elif value > SVC_HIGH:
        return "SignalOverestimates"
    else:
        return "SignalUnderestimates"


def assess_vci(value: float) -> str:
    if abs(value - 1.0) <= VCI_TOLERANCE:
        return "VolumeConserved"
    else:
        return "VolumeDeviation"


def assess_psc(value: float) -> str:
    if value >= 1.0:
        return "PulsesSeparated"
    else:
        return "CriticalFail"


def assess_rei(value: float) -> str:
    if value > REI_ADEQUATE:
        return "AdequateReverberations"
    elif value >= 0.8:
        return "Borderline"
    else:
        return "InsufficientReverberations"


def assess_snr(value: float) -> str:
    if value >= SNR_TRS_GOOD:
        return "GoodSNR"
    elif value >= SNR_TRS_ACCEPTABLE:
        return "AcceptableSNR"
    else:
        return "LowSNR"


def assess_atr(value: float) -> str:
    if value < ATR_NEGLIGIBLE:
        return "NegligibleThermalEffect"
    elif value < ATR_MODERATE:
        return "ModerateThermalSoftening"
    else:
        return "SignificantThermalSoftening"


def assess_imr(value: float) -> str:
    if value < 0.1:
        return "HighlyMismatched"
    elif value < 0.5:
        return "ModeratelyMismatched"
    elif value < 2.0:
        return "WellMatched"
    else:
        return "SpecimenDominant"


def assess_dsi(value: float) -> str:
    if value < DSI_PASS:
        return "DispersionNegligible"
    elif value < DSI_ACCEPTABLE:
        return "DispersionCorrectionRecommended"
    else:
        return "DispersionCorrectionRequired"


def assess_sri(value: float) -> str:
    if value > SRI_SAFE:
        return "NoSecondaryReflectionRisk"
    elif value > SRI_OVERLAP:
        return "LatePulseContaminationRisk"
    else:
        return "SecondaryReflectionOverlap"


# =============================================================================
# Derived-Series Metric Assessors
# =============================================================================

def assess_vci_vel(value: float) -> str:
    if VCI_VEL_GOOD_LOW <= value <= VCI_VEL_GOOD_HIGH:
        return "Good"
    elif VCI_VEL_ACCEPTABLE_LOW <= value <= VCI_VEL_ACCEPTABLE_HIGH:
        return "Acceptable"
    else:
        return "VelocityMismatch"


def assess_ecc(value: float) -> str:
    if value >= ECC_PASS:
        return "HighTrust"
    elif value >= ECC_ACCEPTABLE:
        return "Acceptable"
    else:
        return "Poor"


def assess_pdc(value: float) -> str:
    if value >= PDC_PASS:
        return "Good"
    elif value >= PDC_ACCEPTABLE:
        return "Acceptable"
    else:
        return "Poor"


def assess_whr_ccc(value: float) -> str:
    if value >= WHR_CCC_PASS:
        return "Good"
    elif value >= WHR_CCC_ACCEPTABLE:
        return "Acceptable"
    else:
        return "Poor"


def assess_vdc(value: float) -> str:
    if value < VDC_PASS:
        return "Good"
    elif value < VDC_ACCEPTABLE:
        return "Acceptable"
    else:
        return "SignificantDisagreement"


def assess_cpi(value: float) -> str:
    if value >= CPI_MAINTAINED:
        return "ContactMaintained"
    elif value >= CPI_BRIEF_SEPARATION:
        return "BriefSeparation"
    else:
        return "LossOfContact"


def assess_whr_snr(value: float) -> str:
    if value >= WHR_SNR_GOOD:
        return "Good"
    elif value >= WHR_SNR_ACCEPTABLE:
        return "Acceptable"
    else:
        return "Noisy"
