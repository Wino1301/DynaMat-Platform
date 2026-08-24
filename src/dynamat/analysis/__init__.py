"""
Material-agnostic analysis reductions shared across the platform.

Role
----
Currently hosts :mod:`dynamat.analysis.aggregate`, the ragged-curve
population reducer (trimmed median/mean + spread band over a common grid)
used by the Visualize tab's aggregate overlay and by analysis notebooks.
The package is intentionally free of Qt and ontology dependencies so the
reductions stay reusable from any context.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.visualization` — the aggregate overlay that
  consumes these reductions
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages`
  — the cross-model overlay page, same reducer
"""
from .aggregate import (
    AggregateResult,
    aggregate_by_interp,
    gating_mask,
    interp_runs_onto_grid,
)

__all__ = [
    "AggregateResult",
    "aggregate_by_interp",
    "gating_mask",
    "interp_runs_onto_grid",
]
