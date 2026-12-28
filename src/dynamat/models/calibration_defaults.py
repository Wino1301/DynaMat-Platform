"""Default thresholds and weighting parameters for PINN calibration."""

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
