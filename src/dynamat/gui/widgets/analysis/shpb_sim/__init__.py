"""
FEA Batch Runner — GUI for assembling + solving SHPB LS-DYNA simulations.

Picks specimens (all, or a manufacturing batch's members), verdicts each
one's sim-readiness (mesh boundary sets / active calibration card /
incident-velocity parquet), and assembles + solves the selected ones
through :mod:`dynamat.mechanical.shpb.sim` off the UI thread.

Public API
----------
- :class:`FEABatchRunnerWidget` — the activity widget.
- :class:`ReadinessRow`, :func:`build_readiness_rows`,
  :func:`list_specimen_ids` — the Qt-free data layer.
"""
from __future__ import annotations

from .comparison_curves import ComparisonCurves, load_comparison_curves
from .readiness_rows import ReadinessRow, build_readiness_rows, list_specimen_ids

__all__ = [
    "FEABatchRunnerWidget",
    "ReadinessRow",
    "build_readiness_rows",
    "list_specimen_ids",
    "ComparisonCurves",
    "load_comparison_curves",
]


def __getattr__(name: str):
    # Lazy-import the Qt widget so importing the data layer doesn't pull PyQt6.
    if name == "FEABatchRunnerWidget":
        from .fea_batch_runner_widget import FEABatchRunnerWidget
        return FEABatchRunnerWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
