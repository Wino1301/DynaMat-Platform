"""Wizard pages for the JC-PINN Calibration Wizard.

Role
----
One page per wizard stage.  The wizard is mid-expansion from its
original 4-page core to a longer evaluation workflow mirroring
``notebooks/JC-PINN/JC_PINN_Evaluation.ipynb``; the 2026-05-22
launcher insertion shifted every downstream ID by +1.

- :mod:`.calibration_launcher_page` — Page 0: Model Browser launcher.
  Material combo + :class:`CalibrationBrowsePanel` + four workflow
  actions (New / Load / Fork / Continue Training).
- :mod:`.dqv_setup_page` — Page 1: material + manufacturing filter,
  DQV gates, JC bounds preview, CalibrationConfig form.
- :mod:`.dataset_exploration_page` — Page 2: split layout — Load Data
  + manifest table on the left, three preview tabs on the right
  (Stress-Strain by Strain Rate, Adiabatic Heating Coverage, Loading
  Windows), each accompanied by a colormap-legend strip.
- :mod:`.training_config_page` — Page 3: method selector,
  hyperparameter form (PINN or SimplifiedFit), ensemble toggle,
  live training progress.
- :mod:`.evaluation_page` — Page 4: parameter card + Assessment
  Summary medians + four training-diagnostic figures (Loss curves,
  JC trajectories, RMSE tracking, Parameter position) + Save button.
- :mod:`.model_assessor_page` — Page 5: per-test metrics table +
  three fit-quality figures (RMSE vs rate, CCC vs rate, adequacy
  distribution).  Owns the per-test data downstream pages will
  reuse.
- :mod:`.residual_overlay_page` — Page 6: per-test metrics table
  on the left drives a single observed/NN/JC overlay plot on the
  right; row click switches tests.
- :mod:`.model_browser_page` — Page 7: per-model summary table (one
  row for single-run, one per seed for ensembles) linked to three
  fit-quality plots that re-scope to the selected model on row click.
  Top / bottom CCC seeds tinted green / red for visual triage.
- :mod:`.ood_surfaces_page` — Page 9: out-of-distribution
  constitutive surfaces — three tabs covering σ vs ε (rate-coded,
  plasma), σ vs ε̇ (strain-coded, viridis, log-x), and the NN − JC
  residual heatmap (pcolormesh).  Mirrors notebook cells ``20`` /
  ``22`` / ``24``.
- :mod:`.forward_predictions_page` — Page 10: synthetic-rate forward
  predictions across the dataset rate envelope plus MAT_224 export.
  Mirrors notebook cells ``28`` / ``29``.
- :mod:`.forward_validation_page` — Page 11: per-test forward-solver
  predictions along each test's measured strain-rate profile; row
  click runs the solver and refreshes σ-ε + T* tabs.  Mirrors
  notebook cell ``31``.
- :mod:`.export_page` — Page 12: read-only summary card + write-time
  artefact gate.  Single source of truth for the calibration write:
  TTL + JSON via :func:`export_calibration_session`, trainer-tree
  copy, MAT_224 emission (when Page 10's predictions are cached),
  and SHACL validation against every freshly written graph.
- :mod:`.jcfit_summary_page` — Page 13 (SimplifiedFit branch only):
  fitted JC parameters + bounds position + scipy convergence +
  parameter correlation for the least-squares fit.
- :mod:`.jcfit_assessment_page` — Page 14 (SimplifiedFit branch only):
  per-test fit-quality table driving RMSE/CCC-vs-rate plots and a
  row-linked observed-vs-JC residual overlay.

Public API
----------
- :class:`CalibrationLauncherPage`
- :class:`DQVSetupPage`
- :class:`DatasetExplorationPage`
- :class:`TrainingConfigPage`
- :class:`EvaluationPage`
- :class:`ModelAssessorPage`
- :class:`ResidualOverlayPage`
- :class:`ModelBrowserPage`
- :class:`OODSurfacesPage`
- :class:`ForwardPredictionsPage`
- :class:`ForwardValidationPage`
- :class:`ExportPage`
"""

from .calibration_launcher_page import CalibrationLauncherPage
from .dqv_setup_page import DQVSetupPage
from .dataset_exploration_page import DatasetExplorationPage
from .training_config_page import TrainingConfigPage
from .evaluation_page import EvaluationPage
from .model_assessor_page import ModelAssessorPage
from .residual_overlay_page import ResidualOverlayPage
from .model_browser_page import ModelBrowserPage
from .ood_surfaces_page import OODSurfacesPage
from .forward_predictions_page import ForwardPredictionsPage
from .forward_validation_page import ForwardValidationPage
from .export_page import ExportPage
from .jcfit_summary_page import JCFitSummaryPage
from .jcfit_assessment_page import JCFitAssessmentPage

__all__ = [
    "CalibrationLauncherPage",
    "DQVSetupPage",
    "DatasetExplorationPage",
    "TrainingConfigPage",
    "EvaluationPage",
    "ModelAssessorPage",
    "ResidualOverlayPage",
    "ModelBrowserPage",
    "OODSurfacesPage",
    "ForwardPredictionsPage",
    "ForwardValidationPage",
    "ExportPage",
    "JCFitSummaryPage",
    "JCFitAssessmentPage",
]
