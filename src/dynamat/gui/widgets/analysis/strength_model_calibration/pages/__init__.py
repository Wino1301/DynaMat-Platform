"""Wizard pages for the JC-PINN Calibration Wizard (4-page workflow).

Role
----
One page per wizard stage:

- :mod:`.dqv_setup_page` — Page 1: material + manufacturing filter,
  DQV gates, JC bounds preview, CalibrationConfig form.
- :mod:`.dataset_exploration_page` — Page 2: split layout — Load Data
  + manifest table on the left, three preview tabs on the right
  (Stress-Strain by Strain Rate, Adiabatic Heating Coverage, Loading
  Windows), each accompanied by a colormap-legend strip.
- :mod:`.training_config_page` — Page 3: method selector,
  hyperparameter form (PINN or SimplifiedFit), ensemble toggle,
  live training progress.
- :mod:`.evaluation_page` — Page 4: parameter card, per-test
  metrics, visualizations, export through the unified writer
  helper.

Public API
----------
- :class:`DQVSetupPage`
- :class:`DatasetExplorationPage`
- :class:`TrainingConfigPage`
- :class:`EvaluationPage`
"""

from .dqv_setup_page import DQVSetupPage
from .dataset_exploration_page import DatasetExplorationPage
from .training_config_page import TrainingConfigPage
from .evaluation_page import EvaluationPage

__all__ = [
    "DQVSetupPage",
    "DatasetExplorationPage",
    "TrainingConfigPage",
    "EvaluationPage",
]
