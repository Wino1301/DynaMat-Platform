"""Background worker for Export-page snapshot rebuilds.

Role
----
Wraps :func:`dynamat.models.calibration.pinn.assessment.snapshot.rederive_snapshot`
in a :class:`QThread` so the Export page stays responsive while the
assessors re-run against the selected checkpoint (seconds of torch
forward passes + a Hessian solve — short, but never on the GUI
thread).  On success the *page* folds the bundle into
``CalibrationState``; the worker only computes.

The worker exists for the export-snapshot selector: the parameter
card's derived numbers (head, SE, identifiability, assessment,
surfaces) historically always described the final epoch, while the
tabulated MAT_224 surrogate followed ``dyn:hasForwardCheckpoint`` —
runs JCPINN_SS316_058/059 shipped a ``best_clean`` surrogate beside
a final-epoch card.  Rebuilding re-derives every number from one
chosen stage so the export describes one network.  This is also the
retrofit path for already-exported runs: Load the run, pick the
stage, Rebuild, Re-export.

Ontology Terms
--------------
None directly.  The Export page records the chosen stage as
``dyn:hasExportSnapshot`` on the CalibrationConfig BNode after a
successful rebuild.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.assessment.snapshot` — the
  re-derivation this worker runs.
- :mod:`..pages.export_page` — consumer; wires signals to the
  snapshot-selector UI and folds the bundle into state.
- :mod:`.validation_worker` — the signal idiom this worker mirrors
  (``finished_ok`` / ``finished_error``).

Public API
----------
- :class:`SnapshotRebuildWorker`
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QThread, pyqtSignal

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dynamat.models.calibration.pinn.assessment.snapshot import (
        SnapshotBundle,
    )

logger = logging.getLogger(__name__)


class SnapshotRebuildWorker(QThread):
    """Re-derive a run's assessment bundle from a stage checkpoint.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run folder holding the stage checkpoints (a fresh run's temp
        tree or a loaded run's exported folder).
    stage : str
        Stage tag to rebuild from (one of
        :data:`~dynamat.models.calibration.pinn.assessment.snapshot.SNAPSHOT_STAGES`).
    dataset : CalibrationDataset
        The run's dataset (fresh or reloaded by the run-folder
        loader with the run's own window settings).
    training_config : TrainingConfig or None
        Architecture fallback + ``sigmoid_corridor`` source.
    model : ConstitutiveModel or None
        The run's constitutive model; ``None`` falls back to
        ``dataset.model``.
    ctx : ModelContext or None
        Scalar context for the stress backend of a reloaded run.
    tstar_ref : float or None
        Constant T* the regenerated surface CSVs are sliced at
        (``dyn:hasSurfaceTstarRef``); ``None`` keeps the generator's
        defaults.
    device : str, default "cpu"
        Torch device.  CPU is deliberate even when CUDA exists — the
        rebuild is a one-shot assessor pass, not a training loop, and
        CPU sidesteps device-mismatch risk against the loader's
        CPU-reconstructed tensors.

    Signals
    -------
    finished_ok : SnapshotBundle
        Rebuild completed; carries the bundle for the page to fold
        into state.
    finished_error : str
        Formatted traceback for display + logging.
    """

    finished_ok = pyqtSignal(object)
    finished_error = pyqtSignal(str)

    def __init__(
        self,
        run_dir: Path,
        stage: str,
        dataset: Any,
        training_config: Any = None,
        model: Any = None,
        ctx: Any = None,
        device: str = "cpu",
        tstar_ref: float | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._run_dir = Path(run_dir)
        self._stage = stage
        self._dataset = dataset
        self._training_config = training_config
        self._model = model
        self._ctx = ctx
        self._device = device
        self._tstar_ref = tstar_ref

    def run(self) -> None:  # noqa: D102 - QThread contract
        try:
            from dynamat.models.calibration.pinn.assessment.snapshot import (
                rederive_snapshot,
            )

            bundle: "SnapshotBundle" = rederive_snapshot(
                self._run_dir,
                self._stage,
                self._dataset,
                config=self._training_config,
                device=self._device,
                model=self._model,
                ctx=self._ctx,
                tstar_ref=self._tstar_ref,
            )
        except Exception:
            tb = traceback.format_exc()
            logger.error(
                "Snapshot rebuild (%s) failed for %s:\n%s",
                self._stage, self._run_dir, tb,
            )
            self.finished_error.emit(tb)
            return
        self.finished_ok.emit(bundle)
