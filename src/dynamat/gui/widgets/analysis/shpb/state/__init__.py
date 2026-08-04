"""
SHPB analysis state — wizard-shared state plus TTL-load helper.

Role
----
Houses :class:`SHPBAnalysisState`, the dataclass shared across every
SHPB wizard page. Phase 5d will refactor it to inherit from
:class:`AnalysisStateBase` so the URI-keyed ``_slots`` accessors are
available alongside the existing per-stage form-data fields.

:class:`TestTTLLoader` — which populates this state from an existing test
TTL — now lives in the Qt-free ``mechanical`` layer
(:mod:`dynamat.mechanical.shpb.io.ttl_loader`), so the wizard's re-analysis
path and headless callers share one parser. ``test_ttl_loader`` here is a
compatibility re-export.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` — the TTL→params parser and
  its :class:`SHPBStateLike` protocol
- :mod:`dynamat.gui.widgets.analysis.shared.analysis_state` — Phase 0
  base class with URI-keyed slot accessors
- :mod:`dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard` —
  wizard that owns the state instance
"""

from .analysis_state import SHPBAnalysisState

__all__ = ["SHPBAnalysisState"]
