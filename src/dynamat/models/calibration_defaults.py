"""Default thresholds and weighting parameters for JC-PINN calibration."""

# ---------------------------------------------------------------------------
# DQV Quality Measurement Criteria (numeric metric gates)
#
# Keys are ontology metric URIs (dyn:Metric_*).  Values are
# (operator, threshold) tuples — the test metric value must satisfy
# ``value  <op>  threshold`` to pass.  Supported operators: >=, <=, >, <, ==.
# ---------------------------------------------------------------------------
MEASUREMENT_CRITERIA_DEFAULTS = {
    "dyn:Metric_FBC_Plateau": (">=", 0.90),
    "dyn:Metric_SCD": ("<=", 0),
    "dyn:Metric_PSC": (">=", 1.0),
    "dyn:Metric_CCC": (">=", 0.93),
    "dyn:Metric_BI": ("<=", 1.05),
    "dyn:Metric_KEI": ("<=", 0.10),
    "dyn:Metric_ISC": ("<=", 0.05),
}

# ---------------------------------------------------------------------------
# DQV Quality Assessment Criteria (annotation-based gates)
#
# Keys are ontology annotation body URIs (fitness labels or diagnostic flags).
# True  = test MUST have this annotation to be included.
# False = test must NOT have this annotation (presence → exclude).
# ---------------------------------------------------------------------------
ASSESSMENT_CRITERIA_DEFAULTS = {
    "dyn:ValidForPlasticFlow": True,
}
