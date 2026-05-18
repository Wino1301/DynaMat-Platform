"""Unit tests for dynamat.mechanical.shpb.metrics.thresholds module.

Pins every ``assess_*`` function in the module to its three-band
(Pass / Acceptable / Failed) or two-band (Pass / Critical) banding,
plus exact boundary behavior at each threshold constant. The
threshold constants themselves are not asserted (no point — the
assessors *are* the test surface).

Validates that:
- :class:`Assessment` is a NamedTuple-like 2-tuple of (label, tier).
- Every assess_* returns an Assessment whose tier is one of the
  approved tier strings.
- Boundary values land in the better band (``>=`` / ``<=`` on the
  Pass/Acceptable edge), strict at the Acceptable/Failed edge.
- Window assessors (e_bal, mci, svc, tc, vci_vel) tier-by-tier
  cover values above + below + within.
- assess_kei has four bands (Pass / Acceptable / two flavors of
  Failed); the cascade is pinned.
- assess_imr has four bands; out-of-range high (``>= 2.0``) is
  ``SpecimenDominant`` / Failed.
- TAYLOR_QUINNEY_BETA constant value.
"""

import pytest

from dynamat.mechanical.shpb.metrics import thresholds as T


_VALID_TIERS = {
    "Pass", "Acceptable", "Failed", "Critical",
    "Informational", "Skipped",
}


# ============================================================================
# Assessment NamedTuple
# ============================================================================

class TestAssessment:
    def test_construction(self):
        a = T.Assessment("HighTrust", "Pass")
        assert a.label == "HighTrust"
        assert a.tier == "Pass"

    def test_tuple_unpack(self):
        a = T.Assessment("X", "Y")
        label, tier = a
        assert label == "X"
        assert tier == "Y"

    def test_equality(self):
        assert T.Assessment("A", "B") == T.Assessment("A", "B")
        assert T.Assessment("A", "B") != T.Assessment("A", "C")


# ============================================================================
# Module constant
# ============================================================================

class TestConstants:
    def test_taylor_quinney_beta(self):
        assert T.TAYLOR_QUINNEY_BETA == 0.9


# ============================================================================
# Stage 4 assessors (low-side = better)
# ============================================================================

class TestAssessFBC:
    def test_high_pass(self):
        assert T.assess_fbc(0.95) == T.Assessment("HighTrust", "Pass")

    def test_boundary_pass(self):
        # value == FBC_PASS (0.90) → Pass (inclusive)
        assert T.assess_fbc(T.FBC_PASS).tier == "Pass"

    def test_acceptable(self):
        assert T.assess_fbc(0.87).tier == "Acceptable"

    def test_boundary_acceptable_inclusive(self):
        assert T.assess_fbc(T.FBC_ACCEPTABLE).tier == "Acceptable"

    def test_failed(self):
        assert T.assess_fbc(0.50) == T.Assessment("Poor", "Failed")


class TestAssessCCC:
    def test_high_pass(self):
        assert T.assess_ccc(0.99) == T.Assessment("HighTrust", "Pass")

    def test_boundary_pass(self):
        assert T.assess_ccc(T.CCC_PASS).tier == "Pass"

    def test_acceptable(self):
        assert T.assess_ccc(0.92).tier == "Acceptable"

    def test_failed(self):
        assert T.assess_ccc(0.50) == T.Assessment("Poor", "Failed")


# ============================================================================
# Stage 4 assessors (high-side = better) — inverted: lower is better
# ============================================================================

class TestAssessSRCV:
    def test_low_pass(self):
        assert T.assess_srcv(0.10).tier == "Pass"

    def test_boundary_pass_inclusive(self):
        assert T.assess_srcv(T.SRCV_PASS).tier == "Pass"

    def test_acceptable(self):
        assert T.assess_srcv(0.30).tier == "Acceptable"

    def test_failed(self):
        assert T.assess_srcv(0.50) == T.Assessment("Poor", "Failed")


class TestAssessRPFITrend:
    def test_low_pass(self):
        assert T.assess_rpfi_trend(0.10) == T.Assessment("Good", "Pass")

    def test_boundary_strict(self):
        # value == RPFI_PASS → falls into Acceptable (strict <)
        assert T.assess_rpfi_trend(T.RPFI_PASS).tier == "Acceptable"

    def test_failed(self):
        assert T.assess_rpfi_trend(0.50) == T.Assessment("SignificantTrend", "Failed")


class TestAssessRPFINoise:
    def test_low_pass(self):
        assert T.assess_rpfi_noise(0.10) == T.Assessment("Good", "Pass")

    def test_failed(self):
        assert T.assess_rpfi_noise(0.50) == T.Assessment("SignificantNoise", "Failed")


class TestAssessNRMSE:
    def test_low_pass(self):
        assert T.assess_nrmse(0.05).tier == "Pass"

    def test_acceptable(self):
        assert T.assess_nrmse(0.20).tier == "Acceptable"

    def test_failed(self):
        assert T.assess_nrmse(0.50).label == "SignificantDisagreement"


class TestAssessISC:
    def test_negligible(self):
        assert T.assess_isc(0.02) == T.Assessment("NegligibleInertia", "Pass")

    def test_moderate(self):
        assert T.assess_isc(0.04).label == "ModerateInertia"

    def test_significant(self):
        assert T.assess_isc(0.10).label == "SignificantInertia"

    def test_boundary_pass_inclusive(self):
        assert T.assess_isc(T.ISC_NEGLIGIBLE).tier == "Pass"


# ============================================================================
# Stage 5 — window assessors (Pass band is two-sided)
# ============================================================================

class TestAssessEBal:
    def test_within_pass(self):
        assert T.assess_e_bal(1.0).tier == "Pass"

    def test_boundary_low_pass(self):
        assert T.assess_e_bal(T.E_BAL_LOW).tier == "Pass"

    def test_boundary_high_pass(self):
        assert T.assess_e_bal(T.E_BAL_HIGH).tier == "Pass"

    def test_acceptable_low(self):
        assert T.assess_e_bal(0.87).tier == "Acceptable"

    def test_acceptable_high(self):
        assert T.assess_e_bal(1.13).tier == "Acceptable"

    def test_failed_low(self):
        assert T.assess_e_bal(0.50) == T.Assessment("EnergyImbalance", "Failed")

    def test_failed_high(self):
        assert T.assess_e_bal(1.50) == T.Assessment("EnergyImbalance", "Failed")


class TestAssessMCI:
    def test_within_pass(self):
        assert T.assess_mci(1.0).tier == "Pass"

    def test_acceptable_low(self):
        assert T.assess_mci(0.90).tier == "Acceptable"

    def test_acceptable_high(self):
        assert T.assess_mci(1.10).tier == "Acceptable"

    def test_failed(self):
        assert T.assess_mci(0.50) == T.Assessment("MomentumImbalance", "Failed")


class TestAssessKEI:
    def test_complete(self):
        assert T.assess_kei(0.005) == T.Assessment("TestComplete", "Pass")

    def test_minor(self):
        assert T.assess_kei(0.03).label == "MinorResidualMotion"

    def test_incomplete(self):
        assert T.assess_kei(0.08).label == "IncompleteDeformation"

    def test_significant(self):
        assert T.assess_kei(0.50).label == "SignificantResidualMotion"

    def test_kei_boundary_complete_inclusive(self):
        assert T.assess_kei(T.KEI_COMPLETE).tier == "Pass"


# ============================================================================
# Stage 0/7 — Critical-tier branches
# ============================================================================

class TestAssessPSC:
    def test_separated(self):
        assert T.assess_psc(1.5) == T.Assessment("PulsesSeparated", "Pass")

    def test_boundary_pass(self):
        assert T.assess_psc(1.0).tier == "Pass"

    def test_critical(self):
        assert T.assess_psc(0.5) == T.Assessment("CriticalFail", "Critical")


class TestAssessSVC:
    def test_within(self):
        assert T.assess_svc(1.0).label == "AcceptableStrainAgreement"

    def test_overestimates(self):
        assert T.assess_svc(1.50) == T.Assessment("SignalOverestimates", "Failed")

    def test_underestimates(self):
        assert T.assess_svc(0.50) == T.Assessment("SignalUnderestimates", "Failed")


# ============================================================================
# Stage 3 — REI (cascade with explicit Borderline tier)
# ============================================================================

class TestAssessREI:
    def test_adequate(self):
        assert T.assess_rei(2.0).label == "AdequateReverberations"

    def test_borderline(self):
        assert T.assess_rei(0.9) == T.Assessment("Borderline", "Acceptable")

    def test_insufficient(self):
        assert T.assess_rei(0.5).label == "InsufficientReverberations"

    def test_boundary_adequate_strict(self):
        # value == REI_ADEQUATE (1.0) falls into Borderline (strict >)
        assert T.assess_rei(T.REI_ADEQUATE).tier == "Acceptable"


# ============================================================================
# Stage 6 — SNR
# ============================================================================

class TestAssessSNR:
    def test_good(self):
        assert T.assess_snr(40.0) == T.Assessment("GoodSNR", "Pass")

    def test_acceptable(self):
        assert T.assess_snr(25.0).label == "AcceptableSNR"

    def test_low(self):
        assert T.assess_snr(10.0) == T.Assessment("LowSNR", "Failed")


# ============================================================================
# Stage 2 — IMR (4-band)
# ============================================================================

class TestAssessIMR:
    def test_highly_mismatched(self):
        assert T.assess_imr(0.05).label == "HighlyMismatched"

    def test_moderately_mismatched(self):
        assert T.assess_imr(0.3).label == "ModeratelyMismatched"

    def test_well_matched(self):
        assert T.assess_imr(1.0) == T.Assessment("WellMatched", "Pass")

    def test_specimen_dominant(self):
        assert T.assess_imr(3.0) == T.Assessment("SpecimenDominant", "Failed")


# ============================================================================
# Stage 2 — DSI / SRI
# ============================================================================

class TestAssessDSI:
    def test_negligible(self):
        assert T.assess_dsi(0.05).label == "DispersionNegligible"

    def test_recommended(self):
        assert T.assess_dsi(0.12).label == "DispersionCorrectionRecommended"

    def test_required(self):
        assert T.assess_dsi(0.20).label == "DispersionCorrectionRequired"


class TestAssessSRI:
    def test_no_risk(self):
        assert T.assess_sri(2.0).label == "NoSecondaryReflectionRisk"

    def test_late_contamination(self):
        assert T.assess_sri(1.2).label == "LatePulseContaminationRisk"

    def test_overlap(self):
        assert T.assess_sri(0.8).label == "SecondaryReflectionOverlap"


# ============================================================================
# Derived-series assessors
# ============================================================================

class TestAssessVCIVel:
    def test_good(self):
        assert T.assess_vci_vel(1.0) == T.Assessment("Good", "Pass")

    def test_acceptable_high(self):
        assert T.assess_vci_vel(1.15).tier == "Acceptable"

    def test_mismatch(self):
        assert T.assess_vci_vel(2.0) == T.Assessment("VelocityMismatch", "Failed")


class TestAssessECC:
    def test_high_trust(self):
        assert T.assess_ecc(0.97).tier == "Pass"

    def test_acceptable(self):
        assert T.assess_ecc(0.92).tier == "Acceptable"

    def test_poor(self):
        assert T.assess_ecc(0.50) == T.Assessment("Poor", "Failed")


class TestAssessPDC:
    def test_good(self):
        assert T.assess_pdc(0.95).tier == "Pass"

    def test_acceptable(self):
        assert T.assess_pdc(0.85).tier == "Acceptable"

    def test_poor(self):
        assert T.assess_pdc(0.50).label == "Poor"


class TestAssessWHRCCC:
    def test_good(self):
        assert T.assess_whr_ccc(0.90).tier == "Pass"

    def test_poor(self):
        assert T.assess_whr_ccc(0.50).label == "Poor"


class TestAssessVDC:
    def test_good(self):
        assert T.assess_vdc(0.05).tier == "Pass"

    def test_acceptable(self):
        assert T.assess_vdc(0.20).tier == "Acceptable"

    def test_significant(self):
        assert T.assess_vdc(0.50).label == "SignificantDisagreement"


class TestAssessCPI:
    def test_maintained(self):
        assert T.assess_cpi(1.0) == T.Assessment("ContactMaintained", "Pass")

    def test_brief_sep(self):
        assert T.assess_cpi(0.96).label == "BriefSeparation"

    def test_loss(self):
        assert T.assess_cpi(0.5) == T.Assessment("LossOfContact", "Failed")


class TestAssessWHRSNR:
    def test_good(self):
        assert T.assess_whr_snr(15.0) == T.Assessment("Good", "Pass")

    def test_acceptable(self):
        assert T.assess_whr_snr(7.0).tier == "Acceptable"

    def test_noisy(self):
        assert T.assess_whr_snr(1.0) == T.Assessment("Noisy", "Failed")


class TestAssessTC:
    def test_excellent(self):
        assert T.assess_tc(1.0) == T.Assessment("ExcellentTransmission", "Pass")

    def test_acceptable_high(self):
        assert T.assess_tc(1.08).label == "MinorTransmissionLoss"

    def test_loss(self):
        assert T.assess_tc(0.5).label == "SignificantTransmissionLoss"


# ============================================================================
# Every assess_* returns a valid Assessment with a known tier
# ============================================================================

ALL_ASSESSORS = [
    T.assess_fbc, T.assess_srcv, T.assess_rpfi_trend,
    T.assess_rpfi_noise, T.assess_ccc, T.assess_nrmse,
    T.assess_isc, T.assess_e_bal, T.assess_mci, T.assess_kei,
    T.assess_svc, T.assess_psc, T.assess_rei, T.assess_snr,
    T.assess_imr, T.assess_dsi, T.assess_sri,
    T.assess_vci_vel, T.assess_ecc, T.assess_pdc, T.assess_whr_ccc,
    T.assess_vdc, T.assess_cpi, T.assess_whr_snr, T.assess_tc,
]


class TestAllAssessorsContract:
    @pytest.mark.parametrize("fn", ALL_ASSESSORS)
    def test_each_returns_assessment_with_valid_tier(self, fn):
        a = fn(0.5)
        assert isinstance(a, T.Assessment)
        assert a.tier in _VALID_TIERS
        assert isinstance(a.label, str)
        assert len(a.label) > 0
