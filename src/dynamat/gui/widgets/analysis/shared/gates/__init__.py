"""
Quality-gate editors shared across analysis pathways.

Role
----
Reusable editors for the two pathway-agnostic gate flavours used by
analysis wizards:

* :class:`MetricGateWidget` — operator + threshold editor for
  ``dqv:Metric`` instances (numeric quality measures)
* :class:`AssessmentGateWidget` — multi-select editor for
  ``skos:Concept`` fitness / diagnostic labels

Both consume an :class:`OntologyManager` for class lookup and emit
plain-dict criteria via ``get_criteria()``. Relocated under
``analysis/shared/gates`` in Phase 5h of the widgets refactor — they
were always pathway-shared infrastructure rather than top-level
chrome.

Public API
----------
- :class:`MetricGateWidget`
- :class:`AssessmentGateWidget`
"""

from .assessment_gate_widget import AssessmentGateWidget
from .metric_gate_widget import MetricGateWidget

__all__ = [
    "AssessmentGateWidget",
    "MetricGateWidget",
]
