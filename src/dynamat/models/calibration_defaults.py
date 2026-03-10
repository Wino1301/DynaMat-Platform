"""Default thresholds and weighting parameters for JC-PINN calibration."""

# Quality gating thresholds — tests below these are excluded from training.
# Currently unused (all tests included) until DQV metrics infrastructure exists.
EXCLUSION_DEFAULTS = {
    "FBC_Plateau_min": 0.90,
    "SCD_max": 0,
    "PSC_min": 1.0,
    "CCC_min": 0.93,
    "BI_max": 1.05,
    "KEI_max": 0.10,
    "ISC_max": 0.05,
}

# Weighting parameters for science window and FBC sigmoid.
WEIGHTING_DEFAULTS = {
    "fbc_sigmoid_center": 0.875,
    "fbc_sigmoid_width": 0.025,
    "science_window_lower": 0.30,
    "science_window_upper": 0.85,
}
