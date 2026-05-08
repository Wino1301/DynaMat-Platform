"""Stage 8 — Annotation Generation: fitness + diagnostic labels.

Role
----
Multi-metric decision-rule evaluator that emits two parallel string
lists carried on :class:`MetricsResult`:

* **Fitness annotations** — positive labels (``ValidForPlasticFlow``,
  ``ValidForRateSensitivity``, ``ValidForElasticModulus``,
  ``ValidForYieldStress``, ``ValidForFailureStrain``,
  ``ConsistentConservation``, ``ValidForEnergyAnalysis``,
  ``ValidForHardeningAnalysis``, ``HighConfidenceForJC``,
  ``HighConfidenceForJC_Enhanced``).
* **Diagnostic annotations** — issue flags (``SignalClipped``,
  ``PulseOverlap``, ``LowSNR_ExpectedFromImpedance``,
  ``DispersionUncorrected``, ``SecondaryReflectionRisk``,
  ``InertiaRisk``, ``FrictionRisk``, ``InertiaContaminated``,
  ``BarrelingDetected``, ``IncompleteDeformation``,
  ``EnergyDriftDetected``, ``InelasticOnsetDetected``,
  ``SignificantThermalSoftening``, ``VelocityMismatch``,
  ``ContactLoss``, ``NoisyHardeningRate``,
  ``EnergyMethodDisagreement``, ``PowerDensityDisagreement``,
  ``HardeningRateDisagreement``,
  ``VelocityStrainRateInconsistency``).

Each rule is a small predicate over previously-evaluated
``MetricValue`` instances; the helper :func:`v` returns the metric's
numeric value or NaN when missing/skipped, so every rule's
``not math.isnan(...)`` guard short-circuits cleanly when the input
metric did not run.

Ontology Terms
--------------
The string labels emitted here become the ``dqv:hasQualityAnnotation``
``oa:hasBody`` URIs at DQV serialisation time, namespaced under
``dyn:`` (e.g. ``dyn:ValidForPlasticFlow``).

Related Modules
---------------
- :mod:`metrics.evaluator` — sole caller; runs as the final stage of
  both ``evaluate_all`` and ``evaluate_elastic``.
- :mod:`metrics.bridge.metrics_result_to_form_data` — serialises the
  two lists as ``dqv:QualityAnnotation`` BNodes.
- :mod:`metrics.thresholds` — every numeric cutoff used by the rules
  is sourced from ``T.``.

Public API
----------
- :func:`generate_annotations`
"""

import math

from .dataclasses import MetricValue, MetricsResult
from . import thresholds as T


def generate_annotations(metrics: dict[str, MetricValue]) -> tuple[list[str], list[str]]:
    """Apply multi-metric threshold rules to generate annotations.

    Args:
        metrics: Dict of name -> MetricValue from stages 0-7.

    Returns:
        Tuple of (fitness_annotations, diagnostic_annotations).
    """
    fitness = []
    diagnostic = []

    # Helper to safely get a metric value (returns NaN if missing/skipped)
    def v(name: str) -> float:
        m = metrics.get(name)
        if m is None or m.skipped:
            return float('nan')
        return m.value

    # =========================================================================
    # Diagnostic Annotations (flags/warnings)
    # =========================================================================

    # SignalClipped: SCD > 0
    if v("SCD") > 0:
        diagnostic.append("SignalClipped")

    # PulseOverlap: PSC < 1.0
    if v("PSC") < T.PSC_CRITICAL:
        diagnostic.append("PulseOverlap")

    # LowSNR_ExpectedFromImpedance: IMR < 0.1 AND SNR_trs < 20 dB
    imr = v("IMR")
    snr = v("SNR_trs")
    if not math.isnan(imr) and not math.isnan(snr):
        if imr < 0.1 and snr < T.SNR_TRS_ACCEPTABLE:
            diagnostic.append("LowSNR_ExpectedFromImpedance")

    # DispersionUncorrected: DSI > 0.10
    dsi = v("DSI")
    if not math.isnan(dsi) and dsi > T.DSI_ACCEPTABLE:
        diagnostic.append("DispersionUncorrected")

    # SecondaryReflectionRisk: SRI < 1.5
    sri = v("SRI")
    if not math.isnan(sri) and sri < T.SRI_SAFE:
        diagnostic.append("SecondaryReflectionRisk")

    # InertiaRisk: GDI > 1.5
    gdi = v("GDI")
    if not math.isnan(gdi) and gdi > T.GDI_OPTIMAL_HIGH:
        diagnostic.append("InertiaRisk")

    # FrictionRisk: GDI < 0.5
    if not math.isnan(gdi) and gdi < T.GDI_OPTIMAL_LOW:
        diagnostic.append("FrictionRisk")

    # InertiaContaminated: ISC > 0.05 in science window
    isc = v("ISC")
    if not math.isnan(isc) and isc > T.ISC_SIGNIFICANT:
        diagnostic.append("InertiaContaminated")

    # BarrelingDetected: BI > 1.05
    bi = v("BI")
    if not math.isnan(bi) and bi > T.BI_UNIFORM:
        diagnostic.append("BarrelingDetected")

    # IncompleteDeformation: KEI > 0.10
    kei = v("KEI")
    if not math.isnan(kei) and kei > T.KEI_INCOMPLETE:
        diagnostic.append("IncompleteDeformation")

    # EnergyDriftDetected: E_bal OK but MCI off — energy conserved but momentum imbalance
    e_bal = v("E_bal")
    mci = v("MCI")
    if not math.isnan(e_bal) and not math.isnan(mci):
        if T.E_BAL_LOW <= e_bal <= T.E_BAL_HIGH and not (T.MCI_LOW <= mci <= T.MCI_HIGH):
            diagnostic.append("EnergyDriftDetected")

    # InelasticOnsetDetected: IOD is finite (yielding detected)
    iod = v("IOD")
    if not math.isnan(iod):
        diagnostic.append("InelasticOnsetDetected")

    # SignificantThermalSoftening: ATR > 50 K
    atr = v("ATR")
    if not math.isnan(atr) and atr > T.ATR_MODERATE:
        diagnostic.append("SignificantThermalSoftening")

    # VelocityMismatch: VCI_vel outside acceptable band
    vci_vel = v("VCI_vel")
    if not math.isnan(vci_vel):
        if not (T.VCI_VEL_ACCEPTABLE_LOW <= vci_vel <= T.VCI_VEL_ACCEPTABLE_HIGH):
            diagnostic.append("VelocityMismatch")

    # ContactLoss: CPI < 0.95 (specimen separated from transmission bar)
    cpi = v("CPI")
    if not math.isnan(cpi) and cpi < T.CPI_BRIEF_SEPARATION:
        diagnostic.append("ContactLoss")

    # NoisyHardeningRate: WHR_SNR < 5 dB
    whr_snr = v("WHR_SNR")
    if not math.isnan(whr_snr) and whr_snr < T.WHR_SNR_ACCEPTABLE:
        diagnostic.append("NoisyHardeningRate")

    # EnergyMethodDisagreement: ECC < 0.90
    ecc = v("ECC")
    if not math.isnan(ecc) and ecc < T.ECC_ACCEPTABLE:
        diagnostic.append("EnergyMethodDisagreement")

    # PowerDensityDisagreement: PDC < 0.80
    pdc = v("PDC")
    if not math.isnan(pdc) and pdc < T.PDC_ACCEPTABLE:
        diagnostic.append("PowerDensityDisagreement")

    # HardeningRateDisagreement: WHR_CCC < 0.70
    whr_ccc = v("WHR_CCC")
    if not math.isnan(whr_ccc) and whr_ccc < T.WHR_CCC_ACCEPTABLE:
        diagnostic.append("HardeningRateDisagreement")

    # VelocityStrainRateInconsistency: VDC ≥ 0.25
    vdc = v("VDC")
    if not math.isnan(vdc) and vdc >= T.VDC_ACCEPTABLE:
        diagnostic.append("VelocityStrainRateInconsistency")

    # =========================================================================
    # Fitness Annotations (positive labels)
    # =========================================================================

    fbc_p = v("FBC_Plateau")
    ccc = v("CCC")
    srcv = v("SRCV")
    rpfi_t = v("RPFI_trend")
    rpfi_n = v("RPFI_noise")
    eyr = v("EYR")
    svc = v("SVC")
    tail = v("TailTruncation")

    # ValidForPlasticFlow: FBC_30-85 > 0.95, CCC > 0.93
    if not math.isnan(fbc_p) and not math.isnan(ccc):
        if fbc_p > T.FBC_PASS and ccc > T.CCC_ACCEPTABLE:
            fitness.append("ValidForPlasticFlow")

    # ValidForRateSensitivity: SRCV < 0.10, RPFI_trend < 0.08, RPFI_noise < 0.08
    if not math.isnan(srcv) and not math.isnan(rpfi_t) and not math.isnan(rpfi_n):
        if srcv < T.SRCV_ACCEPTABLE and rpfi_t < T.RPFI_ACCEPTABLE and rpfi_n < T.RPFI_ACCEPTABLE:
            fitness.append("ValidForRateSensitivity")

    # ValidForElasticModulus: EYR > 1.0, FBC > 0.90 at yield, ISC_max < 0.05
    if not math.isnan(eyr) and not math.isnan(fbc_p) and not math.isnan(isc):
        if eyr > 1.0 and fbc_p > T.FBC_ACCEPTABLE and isc < T.ISC_SIGNIFICANT:
            fitness.append("ValidForElasticModulus")

    # ValidForYieldStress: EYR >= 0.8, FBC > 0.90
    if not math.isnan(eyr) and not math.isnan(fbc_p):
        if eyr >= 0.8 and fbc_p > T.FBC_ACCEPTABLE:
            fitness.append("ValidForYieldStress")

    # ValidForFailureStrain: Tail Truncation PASS, SVC in [0.90, 1.10], KEI < 0.05
    if not math.isnan(tail) and not math.isnan(svc) and not math.isnan(kei):
        if (tail < T.TAIL_TRUNCATION_THRESHOLD and
                T.SVC_LOW <= svc <= T.SVC_HIGH and
                kei < T.KEI_MINOR):
            fitness.append("ValidForFailureStrain")

    # ConsistentConservation: E_bal in [0.9, 1.1] AND MCI in [0.95, 1.05]
    if not math.isnan(e_bal) and not math.isnan(mci):
        if T.E_BAL_LOW <= e_bal <= T.E_BAL_HIGH and T.MCI_LOW <= mci <= T.MCI_HIGH:
            fitness.append("ConsistentConservation")

    # ValidForEnergyAnalysis: ECC ≥ 0.90, CPI = 1.0
    ecc_val = v("ECC")
    cpi_val = v("CPI")
    if not math.isnan(ecc_val) and ecc_val >= T.ECC_ACCEPTABLE:
        if math.isnan(cpi_val) or cpi_val >= T.CPI_MAINTAINED:
            fitness.append("ValidForEnergyAnalysis")

    # ValidForHardeningAnalysis: WHR_CCC ≥ 0.70, WHR_SNR ≥ 5 dB
    whr_ccc_val = v("WHR_CCC")
    whr_snr_val = v("WHR_SNR")
    if (not math.isnan(whr_ccc_val) and whr_ccc_val >= T.WHR_CCC_ACCEPTABLE and
            not math.isnan(whr_snr_val) and whr_snr_val >= T.WHR_SNR_ACCEPTABLE):
        fitness.append("ValidForHardeningAnalysis")

    # HighConfidenceForJC: composite of multiple conditions
    has_plastic_flow = "ValidForPlasticFlow" in fitness
    has_rate = "ValidForRateSensitivity" in fitness
    has_hardening = "ValidForHardeningAnalysis" in fitness
    gdi_ok = not math.isnan(gdi) and T.GDI_OPTIMAL_LOW <= gdi <= T.GDI_OPTIMAL_HIGH
    svc_ok = not math.isnan(svc) and T.SVC_LOW <= svc <= T.SVC_HIGH
    e_bal_ok = not math.isnan(e_bal) and T.E_BAL_LOW <= e_bal <= T.E_BAL_HIGH

    if has_plastic_flow and has_rate and gdi_ok and svc_ok and e_bal_ok:
        fitness.append("HighConfidenceForJC")
        # Enhanced confidence: also validate derived-series quality
        if has_hardening and "ValidForEnergyAnalysis" in fitness:
            fitness.append("HighConfidenceForJC_Enhanced")

    return fitness, diagnostic
