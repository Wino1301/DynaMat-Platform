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

Ensemble runs take the same worker: passing ``seed_dirs`` switches
it to
:func:`dynamat.models.calibration.pinn.ensemble.snapshot.rederive_ensemble_snapshot`,
which fans the per-seed re-derivation across every member folder and
re-aggregates the consensus.  ``finished_ok`` then carries an
:class:`EnsembleSnapshotBundle` instead of a
:class:`SnapshotBundle`; the page dispatches on
``state.is_ensemble()``.  Ensembles are the slower case — N seeds ×
(assessor + Hessian + four surface CSVs) — which is exactly why the
work belongs off the GUI thread, and why the worker emits
:attr:`progress` per seed.

Ontology Terms
--------------
None directly.  The Export page records the chosen stage as
``dyn:hasExportSnapshot`` on the CalibrationConfig BNode after a
successful rebuild.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.assessment.snapshot` — the
  single-seed re-derivation this worker runs.
- :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` — the
  N-seed fan-out plus consensus re-aggregation.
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
    seed_dirs : sequence of path or None, default None
        Per-seed run folders.  ``None`` (the default) runs the
        single-seed re-derivation against ``run_dir``; a non-empty
        sequence switches to the ensemble fan-out and ``run_dir`` is
        used only for logging.  The page builds it from
        ``EnsembleResult.seed_results``, which resolves correctly for
        both a staged ``seed_NN/`` tree and a finalized ensemble whose
        members live in the sibling ``single_seed/`` slots.

    Signals
    -------
    finished_ok : SnapshotBundle or EnsembleSnapshotBundle
        Rebuild completed; carries the bundle for the page to fold
        into state.  Which type depends on ``seed_dirs``.
    finished_error : str
        Formatted traceback for display + logging.
    progress : int, int, str
        ``(completed, total, label)`` after each seed of an ensemble
        rebuild.  Never emitted on the single-seed path, which is one
        indivisible step.
    """

    finished_ok = pyqtSignal(object)
    finished_error = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)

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
        seed_dirs: Any = None,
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
        self._seed_dirs = (
            [Path(d) for d in seed_dirs] if seed_dirs else None
        )

    def run(self) -> None:
        """Rebuild the snapshot bundle, ensemble or single-seed by construction.

        See Also
        --------
        PyQt6.QtCore.QThread.run : Base contract.
        """
        try:
            bundle = (
                self._run_ensemble() if self._seed_dirs
                else self._run_single_seed()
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

    def _run_single_seed(self) -> "SnapshotBundle":
        """Re-derive one run folder at the selected stage."""
        from dynamat.models.calibration.pinn.assessment.snapshot import (
            rederive_snapshot,
        )

        return rederive_snapshot(
            self._run_dir,
            self._stage,
            self._dataset,
            config=self._training_config,
            device=self._device,
            model=self._model,
            ctx=self._ctx,
            tstar_ref=self._tstar_ref,
        )

    def _run_ensemble(self):
        """Re-derive every seed at the selected stage, then re-aggregate."""
        from dynamat.models.calibration.pinn.ensemble.snapshot import (
            rederive_ensemble_snapshot,
        )

        def _report(index: int, total: int, seed_dir: Path) -> None:
            # Emitted *before* each seed starts, so index is 1-based
            # and `index - 1` seeds are actually complete.
            self.progress.emit(index - 1, total, seed_dir.name)

        bundle = rederive_ensemble_snapshot(
            self._seed_dirs,
            self._stage,
            self._dataset,
            config=self._training_config,
            device=self._device,
            model=self._model,
            ctx=self._ctx,
            tstar_ref=self._tstar_ref,
            on_seed=_report,
        )
        self.progress.emit(len(self._seed_dirs), len(self._seed_dirs), "")
        return bundle
