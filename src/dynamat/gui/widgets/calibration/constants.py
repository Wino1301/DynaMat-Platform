"""Constants for the JC-PINN Calibration Wizard."""

DYN_NS = "https://dynamat.utep.edu/ontology#"

# Ontology class URIs used for form building
CALIBRATION_CONFIG_URI = f"{DYN_NS}CalibrationConfig"
PINN_HYPERPARAMETER_URI = f"{DYN_NS}PINNHyperparameterConfig"
SIMPLIFIED_FIT_HYPERPARAMETER_URI = f"{DYN_NS}SimplifiedFitHyperparameterConfig"
CALIBRATION_METHOD_URI = f"{DYN_NS}CalibrationMethod"
MATERIAL_URI = f"{DYN_NS}Material"

# CalibrationMethod individual URIs
METHOD_PINN = f"{DYN_NS}PINN"
METHOD_SIMPLIFIED_FIT = f"{DYN_NS}SimplifiedFit"

# Page IDs
PAGE_DATA_SELECTION = 0
PAGE_TRAINING_CONFIG = 1
PAGE_RESULTS = 2
