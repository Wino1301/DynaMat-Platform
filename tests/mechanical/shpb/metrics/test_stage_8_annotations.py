"""Unit tests for dynamat.mechanical.shpb.metrics.stage_8_annotations module.

Stage-8 multi-metric decision-rule evaluator: produces two parallel
string lists (fitness + diagnostic) from the upstream MetricValue
dict.

Validates that:
- Each diagnostic predicate fires when its threshold is crossed.
- Missing / skipped metrics short-circuit via NaN guard.
- Fitness composites compose correctly (HighConfidenceForJC requires
  ValidForPlasticFlow + ValidForRateSensitivity + GDI/SVC/E_bal
  windows; Enhanced additionally requires hardening + energy).
- ContactLoss, NoisyHardeningRate, ECC/PDC/WHR_CCC disagreement
  diagnostics all fire on the right thresholds.
"""

import math

import pytest

from dynamat.mechanical.shpb.metrics.dataclasses import MetricValue
from dynamat.mechanical.shpb.metrics.stage_8_annotations import generate_annotations


def _m(name, value, skipped=False):
    return MetricValue(
        name=name, value=value, unit=None,
        assessment="X", stage=0, category="C",
        tier="Pass", skipped=skipped,
        skip_reason="" if not skipped else "x",
    )


# ============================================================================
# Diagnostic rules
# ============================================================================

class TestDiagnostics:
    def test_signal_clipped(self):
        fit, diag = generate_annotations({"SCD": _m("SCD", 1.0)})
        assert "SignalClipped" in diag

    def test_no_signal_clipped_when_scd_zero(self):
        _, diag = generate_annotations({"SCD": _m("SCD", 0.0)})
        assert "SignalClipped" not in diag

    def test_pulse_overlap(self):
        _, diag = generate_annotations({"PSC": _m("PSC", 0.5)})
        assert "PulseOverlap" in diag

    def test_low_snr_expected_from_impedance(self):
        _, diag = generate_annotations({
            "IMR": _m("IMR", 0.05), "SNR_trs": _m("SNR_trs", 10.0)
        })
        assert "LowSNR_ExpectedFromImpedance" in diag

    def test_dispersion_uncorrected(self):
        _, diag = generate_annotations({"DSI": _m("DSI", 0.2)})
        assert "DispersionUncorrected" in diag

    def test_secondary_reflection_risk(self):
        _, diag = generate_annotations({"SRI": _m("SRI", 1.0)})
        assert "SecondaryReflectionRisk" in diag

    def test_inertia_risk(self):
        _, diag = generate_annotations({"GDI": _m("GDI", 2.5)})
        assert "InertiaRisk" in diag

    def test_friction_risk(self):
        _, diag = generate_annotations({"GDI": _m("GDI", 0.3)})
        assert "FrictionRisk" in diag

    def test_inertia_contaminated(self):
        _, diag = generate_annotations({"ISC": _m("ISC", 0.1)})
        assert "InertiaContaminated" in diag

    def test_barreling_detected(self):
        _, diag = generate_annotations({"BI": _m("BI", 1.10)})
        assert "BarrelingDetected" in diag

    def test_incomplete_deformation(self):
        _, diag = generate_annotations({"KEI": _m("KEI", 0.15)})
        assert "IncompleteDeformation" in diag

    def test_energy_drift_detected(self):
        _, diag = generate_annotations({
            "E_bal": _m("E_bal", 1.0), "MCI": _m("MCI", 0.5),
        })
        assert "EnergyDriftDetected" in diag

    def test_inelastic_onset_detected(self):
        _, diag = generate_annotations({"IOD": _m("IOD", 0.01)})
        assert "InelasticOnsetDetected" in diag

    def test_significant_thermal_softening(self):
        _, diag = generate_annotations({"ATR": _m("ATR", 60.0)})
        assert "SignificantThermalSoftening" in diag

    def test_velocity_mismatch(self):
        _, diag = generate_annotations({"VCI_vel": _m("VCI_vel", 0.5)})
        assert "VelocityMismatch" in diag

    def test_contact_loss(self):
        _, diag = generate_annotations({"CPI": _m("CPI", 0.5)})
        assert "ContactLoss" in diag

    def test_noisy_hardening_rate(self):
        _, diag = generate_annotations({"WHR_SNR": _m("WHR_SNR", 1.0)})
        assert "NoisyHardeningRate" in diag

    def test_energy_method_disagreement(self):
        _, diag = generate_annotations({"ECC": _m("ECC", 0.5)})
        assert "EnergyMethodDisagreement" in diag

    def test_power_density_disagreement(self):
        _, diag = generate_annotations({"PDC": _m("PDC", 0.5)})
        assert "PowerDensityDisagreement" in diag

    def test_hardening_rate_disagreement(self):
        _, diag = generate_annotations({"WHR_CCC": _m("WHR_CCC", 0.5)})
        assert "HardeningRateDisagreement" in diag

    def test_velocity_strain_rate_inconsistency(self):
        _, diag = generate_annotations({"VDC": _m("VDC", 0.30)})
        assert "VelocityStrainRateInconsistency" in diag

    def test_skipped_metric_short_circuits(self):
        # Skipped → NaN → not(<...) → no annotation
        _, diag = generate_annotations({
            "GDI": _m("GDI", float('nan'), skipped=True),
        })
        assert "InertiaRisk" not in diag
        assert "FrictionRisk" not in diag

    def test_missing_metric_short_circuits(self):
        # Empty dict → no annotations at all (other than SCD=NaN gate)
        fit, diag = generate_annotations({})
        # SCD has NaN > 0 short-circuits — actually `v("SCD")` is NaN so
        # `NaN > 0` is False → no SignalClipped; ok
        assert "InertiaRisk" not in diag


# ============================================================================
# Fitness annotations
# ============================================================================

class TestFitness:
    def test_valid_for_plastic_flow(self):
        metrics = {
            "FBC_Plateau": _m("FBC_Plateau", 0.95),
            "CCC": _m("CCC", 0.92),
        }
        fit, _ = generate_annotations(metrics)
        assert "ValidForPlasticFlow" in fit

    def test_valid_for_rate_sensitivity(self):
        metrics = {
            "SRCV": _m("SRCV", 0.05),
            "RPFI_trend": _m("RPFI_trend", 0.05),
            "RPFI_noise": _m("RPFI_noise", 0.05),
        }
        fit, _ = generate_annotations(metrics)
        assert "ValidForRateSensitivity" in fit

    def test_valid_for_yield_stress(self):
        metrics = {
            "EYR": _m("EYR", 1.5),
            "FBC_Plateau": _m("FBC_Plateau", 0.9),
        }
        fit, _ = generate_annotations(metrics)
        assert "ValidForYieldStress" in fit

    def test_consistent_conservation(self):
        metrics = {
            "E_bal": _m("E_bal", 1.0),
            "MCI": _m("MCI", 1.0),
        }
        fit, _ = generate_annotations(metrics)
        assert "ConsistentConservation" in fit

    def test_valid_for_energy_analysis(self):
        metrics = {"ECC": _m("ECC", 0.95)}
        fit, _ = generate_annotations(metrics)
        assert "ValidForEnergyAnalysis" in fit

    def test_valid_for_hardening_analysis(self):
        metrics = {
            "WHR_CCC": _m("WHR_CCC", 0.85),
            "WHR_SNR": _m("WHR_SNR", 10.0),
        }
        fit, _ = generate_annotations(metrics)
        assert "ValidForHardeningAnalysis" in fit

    def test_high_confidence_for_jc_requires_composite(self):
        # All conditions for HighConfidenceForJC
        metrics = {
            "FBC_Plateau": _m("FBC_Plateau", 0.95),
            "CCC": _m("CCC", 0.95),
            "SRCV": _m("SRCV", 0.05),
            "RPFI_trend": _m("RPFI_trend", 0.05),
            "RPFI_noise": _m("RPFI_noise", 0.05),
            "GDI": _m("GDI", 1.0),
            "SVC": _m("SVC", 1.0),
            "E_bal": _m("E_bal", 1.0),
        }
        fit, _ = generate_annotations(metrics)
        assert "HighConfidenceForJC" in fit
        assert "HighConfidenceForJC_Enhanced" not in fit

    def test_high_confidence_enhanced_requires_hardening_plus_energy(self):
        metrics = {
            "FBC_Plateau": _m("FBC_Plateau", 0.95),
            "CCC": _m("CCC", 0.95),
            "SRCV": _m("SRCV", 0.05),
            "RPFI_trend": _m("RPFI_trend", 0.05),
            "RPFI_noise": _m("RPFI_noise", 0.05),
            "GDI": _m("GDI", 1.0),
            "SVC": _m("SVC", 1.0),
            "E_bal": _m("E_bal", 1.0),
            "WHR_CCC": _m("WHR_CCC", 0.85),
            "WHR_SNR": _m("WHR_SNR", 10.0),
            "ECC": _m("ECC", 0.95),
        }
        fit, _ = generate_annotations(metrics)
        assert "HighConfidenceForJC" in fit
        assert "HighConfidenceForJC_Enhanced" in fit


# ============================================================================
# Return shape
# ============================================================================

class TestReturnShape:
    def test_returns_two_lists(self):
        fit, diag = generate_annotations({})
        assert isinstance(fit, list)
        assert isinstance(diag, list)

    def test_empty_input_returns_empty_lists(self):
        fit, diag = generate_annotations({})
        assert fit == []
        assert diag == []
