"""SHPB Forward Solver activity — standalone Level-2 forward prediction.

Role
----
Top-level ribbon activity (sibling of Calibration / FEA Batch Runner /
Visualize / Inspect) that drives the JC-PINN **Level-2** SHPB forward
solver — :func:`dynamat.models.calibration.pinn.forward.solver.shpb_predict` —
against a saved calibration run.  Mirrors notebook
``JC_PINN_Evaluation.ipynb`` Section 8.2.

- :mod:`.shpb_forward_widget` — :class:`ShpbForwardSolverWidget`, the
  activity widget: run picker (reusing the calibration wizard's browse
  panel + ``CalibrationState.from_run_folder``), editable bar / striker /
  specimen parameters seeded from the ontology, planning + measured
  pulse modes, and four output plots (σ-ε, incident pulse, strain-rate,
  reflected / transmitted).
- :mod:`.shpb_forward_worker` — :class:`SHPBForwardWorker`, the
  off-GUI-thread wrapper around the two heavy ``shpb_predict`` solves.

Public API
----------
- :class:`ShpbForwardSolverWidget`
- :class:`SHPBForwardWorker`
"""

from .shpb_forward_widget import ShpbForwardSolverWidget
from .shpb_forward_worker import SHPBForwardWorker

__all__ = [
    "ShpbForwardSolverWidget",
    "SHPBForwardWorker",
]
