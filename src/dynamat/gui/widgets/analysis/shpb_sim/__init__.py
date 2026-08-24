"""
FEA Batch Runner — GUI for assembling + solving SHPB LS-DYNA simulations.

Role
----
Picks specimens (all, or a manufacturing batch's members), verdicts each
one's sim-readiness (mesh boundary sets / active calibration card /
incident-velocity parquet), and assembles + solves the selected ones
through :mod:`dynamat.mechanical.shpb.sim` off the UI thread.

Ontology Terms
--------------
- ``dyn:hasSpecimenBatchID`` — resolves a batch to its member specimens
- ``dyn:hasSimulation`` — the specimen → activity back-link a solved run
  appends
- ``dyn:TrueStress`` / ``dyn:TrueStrain`` — the series plotted against
  the measured curve

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim` — the resolver / deck builder /
  runner this drives
- :mod:`dynamat.gui.parsers.simulation_writer` — writes the SimRun
  bundle each solve produces
- :mod:`dynamat.ontology.query.bounds_card_index` — the active
  calibration card the readiness check requires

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
