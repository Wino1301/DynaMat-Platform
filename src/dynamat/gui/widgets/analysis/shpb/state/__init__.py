"""
SHPB analysis state — wizard-shared state plus TTL-load helper.

Role
----
Houses :class:`SHPBAnalysisState` (the dataclass shared across every
SHPB wizard page) and :class:`TestTTLLoader` (re-load existing test
TTL files into an :class:`SHPBAnalysisState` instance for
re-analysis). Phase 5d will refactor :class:`SHPBAnalysisState` to
inherit from :class:`AnalysisStateBase` so the URI-keyed ``_slots``
accessors are available alongside the existing per-stage form-data
fields.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared.analysis_state` — Phase 0
  base class with URI-keyed slot accessors
- :mod:`dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard` —
  wizard that owns the state instance
"""

from .analysis_state import SHPBAnalysisState

__all__ = ["SHPBAnalysisState"]
