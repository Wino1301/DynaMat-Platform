"""
Material-agnostic analysis reductions shared across the platform.

Currently hosts :mod:`dynamat.analysis.aggregate`, the ragged-curve
population reducer (trimmed median/mean + spread band over a common grid)
used by the Visualize tab's aggregate overlay and by analysis notebooks.
The package is intentionally free of Qt and ontology dependencies so the
reductions stay reusable from any context.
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
