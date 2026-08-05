"""Background Qt workers for the calibration wizard.

Role
----
Two :class:`QThread` subclasses keep the GUI responsive during the
two long-running operations of the calibration workflow:

- :mod:`.data_loader_worker` — wraps
  :class:`CalibrationExperimentLoader.load` so SPARQL discovery + CSV
  loading don't block the wizard's event loop on Page 2.
- :mod:`.training_worker` — wraps :class:`PINNTrainer` (single-seed)
  or :class:`EnsembleRunner` (multi-seed) for Page 3; exposes
  ``stop_requested`` for cooperative cancellation between epochs and
  ``active_csv_path`` so the page can poll training progress live.
- :mod:`.validation_worker` — wraps per-file SHACL validation for
  Page 12 (Export) so the GUI stays responsive during validation.
- :mod:`.forward_predictions_worker` — wraps per-rate
  :func:`constitutive_predict` ODE solves with a thread pool so the
  multi-rate MAT_224 sweep on Page 10 runs in parallel without
  freezing the wizard.

Public API
----------
- :class:`DataLoaderWorker`
- :class:`TrainingWorker`
- :class:`ValidationWorker`
- :class:`ForwardPredictionsWorker`
- :class:`SnapshotRebuildWorker`
"""

from .data_loader_worker import DataLoaderWorker
from .forward_predictions_worker import ForwardPredictionsWorker
from .snapshot_rebuild_worker import SnapshotRebuildWorker
from .training_worker import TrainingWorker
from .validation_worker import ValidationWorker

__all__ = [
    "DataLoaderWorker",
    "ForwardPredictionsWorker",
    "SnapshotRebuildWorker",
    "TrainingWorker",
    "ValidationWorker",
]
