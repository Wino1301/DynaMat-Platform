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

# Page IDs (4-page wizard: DQV setup → dataset exploration → training → evaluation)
PAGE_DQV_SETUP = 0
PAGE_DATASET_EXPLORATION = 1
PAGE_TRAINING_CONFIG = 2
PAGE_EVALUATION = 3
