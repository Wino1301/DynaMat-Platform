"""
Top-level GUI widgets package — chrome, forms, base primitives, and analysis pathways.

Role
----
Aggregates every PyQt6 widget the DynaMat platform ships, organised into
five subareas:

* root-level **chrome**: :class:`ActionPanelWidget`,
  :class:`TerminalWidget`, :class:`ValidationResultsDialog`, plus the
  legacy quality-gate editors :class:`AssessmentGateWidget` and
  :class:`MetricGateWidget`
* :mod:`~dynamat.gui.widgets.base` — universal GUI primitives
  (``QuantityValueWidget``, entity selectors, …)
* :mod:`~dynamat.gui.widgets.plotting` — backend-agnostic plotting
  widgets (Matplotlib + Plotly behind a shared :class:`BasePlotWidget`)
* :mod:`~dynamat.gui.widgets.forms` — ontology-driven instance forms
  for specimens and catalog individuals
* :mod:`~dynamat.gui.widgets.analysis.shpb` — SHPB analysis wizard
  (relocated under ``analysis/`` in Phase 5a; wizard composer +
  state-aware integration land in subsequent Phase 5 sub-phases)
* :mod:`~dynamat.gui.widgets.calibration` — strength-model calibration
  wizard (will move under ``analysis/strength_model_calibration`` in
  Phase 6)
* :mod:`~dynamat.gui.widgets.analysis` — Phase 0 foundation for
  shape-driven analysis wizards (state, page base, SHACL gate)

Every widget here is presentational; ontology operations are delegated
to :class:`~dynamat.ontology.OntologyManager`. See the per-module
READMEs and the widgets refactor plan for the planned reorganisation.

Related Modules
---------------
- :mod:`dynamat.ontology` — ontology load + query layer consumed by
  widgets that read or display ontology state
- :mod:`dynamat.gui.builders` — ontology-driven form builder used by
  the forms package
- :mod:`dynamat.gui.parsers` — RDF writer pipeline consumed at save
  time by both forms and wizards
"""

# Form widgets
from .forms import IndividualManagerWidget, SpecimenFormWidget

# Base widgets
from .base.quantity_value_widget import QuantityValueWidget
from .base.entity_selector import (
    EntitySelectorConfig,
    EntitySelectorDialog,
    EntitySelectorWidget,
)

# Root-level chrome
from .action_panel import ActionPanelWidget
from .assessment_gate_widget import AssessmentGateWidget
from .metric_gate_widget import MetricGateWidget
from .terminal_widget import TerminalWidget
from .validation_results_dialog import ValidationResultsDialog

# SHPB analysis wizard (relocated under analysis/ in Phase 5a)
from .analysis.shpb import SHPBAnalysisWizard

# Submodules for organised access
from . import analysis, base, forms, plotting

__all__ = [
    # Form widgets
    "SpecimenFormWidget",
    "IndividualManagerWidget",

    # Base widgets
    "QuantityValueWidget",
    "EntitySelectorConfig",
    "EntitySelectorWidget",
    "EntitySelectorDialog",

    # Chrome
    "ActionPanelWidget",
    "AssessmentGateWidget",
    "MetricGateWidget",
    "TerminalWidget",
    "ValidationResultsDialog",

    # Analysis wizard
    "SHPBAnalysisWizard",

    # Submodules
    "analysis",
    "base",
    "forms",
    "plotting",
]
