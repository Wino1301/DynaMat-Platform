"""Background Qt workers for the calibration wizard.

Role
----
Two :class:`QThread` subclasses keep the GUI responsive during the
two long-running operations of the calibration workflow:

- :mod:`.data_loader_worker` — wraps
  :class:`CalibrationExperimentLoader.load` so SPARQL discovery + CSV
  loading don't block the wizard's event loop on Page 2.
- :mod:`.training_worker` — wraps :class:`JCPINNTrainer` (single-seed)
  or :class:`EnsembleRunner` (multi-seed) for Page 3; exposes
  ``stop_requested`` for cooperative cancellation between epochs and
  ``active_csv_path`` so the page can poll training progress live.

Public API
----------
- :class:`DataLoaderWorker`
- :class:`TrainingWorker`
"""

from .data_loader_worker import DataLoaderWorker
from .training_worker import TrainingWorker

__all__ = ["DataLoaderWorker", "TrainingWorker"]
