"""
Strength-model (JC-PINN) calibration wizard.

Role
----
Three-page QWizard for constitutive-model calibration: filter
specimens and configure quality gates, choose method and
hyperparameters, then review fitted JC parameters / metrics / plots
and export TTL. Sister wizard to the SHPB analysis wizard; both share
``analysis/shared/`` (state, page base, components, gates, the SHACL
input contract). Relocated from ``widgets/calibration/`` to
``widgets/analysis/strength_model_calibration/`` in Phase 6 of the
widgets refactor.

Main Components
---------------
- :class:`CalibrationWizard` — main wizard container (``QWizard``)
- :class:`CalibrationState` — shared state dataclass

Pages (in order)
----------------
1. :class:`DataSelectionPage` — material, quality gates, experiment loading
2. :class:`TrainingConfigPage` — method, hyperparameters, training execution
3. :class:`ResultsPage` — parameters, metrics, visualizations, export

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared` — foundation primitives
  (state, page base, SHACL input contract; shared pages, components,
  gates)
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  consumer of :class:`MetricGateWidget` / :class:`AssessmentGateWidget`
  criteria
- :mod:`dynamat.models.calibration.pinn` — backing model trained by this wizard
"""

from .calibration_wizard import CalibrationWizard
from .state.calibration_state import CalibrationState

__all__ = [
    "CalibrationWizard",
    "CalibrationState",
]
