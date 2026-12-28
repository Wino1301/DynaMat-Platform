"""
Quality-gate editor shared across analysis pathways.

Role
----
:class:`MetricGateWidget` is the operator + threshold editor for
``dqv:Metric`` instances (numeric quality measures) that analysis
wizards select tests with.  It consumes an :class:`OntologyManager` for
class lookup and emits plain-dict criteria via ``get_criteria()``.
Relocated under ``analysis/shared/gates`` in Phase 5h of the widgets
refactor — it was always pathway-shared infrastructure rather than
top-level chrome.

Public API
----------
- :class:`MetricGateWidget`
"""

from .metric_gate_widget import MetricGateWidget

__all__ = [
    "MetricGateWidget",
]
