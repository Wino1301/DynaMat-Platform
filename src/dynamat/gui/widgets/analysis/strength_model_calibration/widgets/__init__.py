"""Shared widgets used by multiple calibration-wizard pages.

Currently houses:

- :class:`ModelBrowserWidget` — model selection table used by Pages
  4, 5, 7, 9, 10, 11 to pick between per-seed and ensemble-aggregate
  rendering on ensemble runs.

Single-seed runs do NOT use this widget; consumer pages gate on
:meth:`CalibrationState.is_ensemble` and instantiate it only when
the state carries an ensemble training result.
"""

from .model_browser_widget import ModelBrowserWidget

__all__ = ["ModelBrowserWidget"]
