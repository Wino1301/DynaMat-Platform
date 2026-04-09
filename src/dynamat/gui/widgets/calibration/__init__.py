"""JC-PINN Calibration Wizard — GUI for constitutive model calibration.

Main Components:
    CalibrationWizard: Main wizard container (QWizard)
    CalibrationState: Shared state dataclass

Pages (in order):
    1. DataSelectionPage: Material, quality gates, experiment loading
    2. TrainingConfigPage: Method, hyperparameters, training execution
    3. ResultsPage: Parameters, metrics, visualizations, export
"""

from .calibration_wizard import CalibrationWizard
from .state.calibration_state import CalibrationState

__all__ = [
    "CalibrationWizard",
    "CalibrationState",
]
