"""Shared widgets used by multiple calibration-wizard pages.

Role
----
Houses standalone QWidgets that pages compose but that don't carry
wizard-page lifecycle (no ``BaseWizardPage`` inheritance, no
``CalibrationState`` coupling).

- :class:`ModelBrowserWidget` — model selection table used by Pages
  4, 5, 7, 9, 10, 11 to pick between per-seed and ensemble-aggregate
  rendering on ensemble runs.
- :class:`CalibrationBrowsePanel` — Page 0 launcher's cross-run
  comparison table + per-run detail pane; testable without a running
  ontology manager (consumes an injected ``query_fn``).  Its columns
  are model-agnostic (six DQV fit metrics + a Basis qualifier); the
  selected run's own parameters render in the detail pane.
- :class:`CalibrationRunSummary` — dataclass shape the panel consumes.

Single-seed runs do NOT use ``ModelBrowserWidget``; consumer pages
gate on :meth:`CalibrationState.is_ensemble` and instantiate it only
when the state carries an ensemble training result.

Related Modules
---------------
- :mod:`..pages` — the wizard pages that compose these widgets
- :mod:`dynamat.ontology.query.calibration_browse_queries` — supplies the
  ``query_fn`` the browse panel consumes
"""

from __future__ import annotations

from .calibration_browse_panel import (
    CalibrationBrowsePanel,
    CalibrationRunSummary,
)
from .model_browser_widget import ModelBrowserWidget

__all__ = [
    "CalibrationBrowsePanel",
    "CalibrationRunSummary",
    "ModelBrowserWidget",
]
