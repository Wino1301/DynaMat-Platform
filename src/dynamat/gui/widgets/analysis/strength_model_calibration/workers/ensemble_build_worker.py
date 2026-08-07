"""Background worker for the launcher's Build Ensemble action.

Role
----
Wraps :func:`..state._ensemble_builder.build_posthoc_ensemble_state`
in a :class:`QThread` so the launcher stays responsive while the
members are re-derived (N seeds × checkpoint load + assessor +
Hessian + surface CSVs — the same per-seed cost that put the
snapshot rebuild off the GUI thread).  On success the launcher
installs the returned :class:`CalibrationState` as the wizard state
and navigates to the evaluation page; the worker only computes.

Ontology Terms
--------------
None directly — the builder reads member TTLs, the export step
writes.

Related Modules
---------------
- :mod:`..state._ensemble_builder` — the assembly this worker runs.
- :mod:`..pages.calibration_launcher_page` — consumer.
- :mod:`.snapshot_rebuild_worker` — the signal idiom mirrored here
  (``finished_ok`` / ``finished_error`` / per-seed ``progress``).

Public API
----------
- :class:`EnsembleBuildWorker`
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class EnsembleBuildWorker(QThread):
    """Assemble a post-hoc ensemble state off the GUI thread.

    Parameters
    ----------
    member_dirs : sequence of pathlib.Path
        Vetted member run folders, in selection order.
    ontology_manager : OntologyManager
        Forwarded to the builder for label resolution + dataset
        reload.
    stage : str or None, default None
        Snapshot stage to re-derive at; ``None`` = the ensemble
        default (``best_clean``) with the per-seed ``final``
        fallback.
    device : str, default "cpu"
        Torch device.  CPU deliberately — one assessor pass per
        member, not a training loop (same rationale as
        :class:`.snapshot_rebuild_worker.SnapshotRebuildWorker`).

    Signals
    -------
    finished_ok : CalibrationState
        The assembled ensemble-shaped state, ready to install on the
        wizard.
    finished_error : str
        Formatted traceback for display + logging.
    progress : int, int, str
        ``(completed, total, label)`` per member re-derivation.
    """

    finished_ok = pyqtSignal(object)
    finished_error = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)

    def __init__(
        self,
        member_dirs: Any,
        ontology_manager: Any,
        stage: str | None = None,
        device: str = "cpu",
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._member_dirs = [Path(d) for d in member_dirs]
        self._ontology_manager = ontology_manager
        self._stage = stage
        self._device = device

    def run(self) -> None:  # noqa: D102 - QThread contract
        from ..state._ensemble_builder import build_posthoc_ensemble_state

        def _report(index: int, total: int, seed_dir: Path) -> None:
            # Fires before each member starts: index is 1-based, so
            # index - 1 members are complete.
            self.progress.emit(index - 1, total, seed_dir.name)

        try:
            state = build_posthoc_ensemble_state(
                self._member_dirs,
                self._ontology_manager,
                stage=self._stage,
                device=self._device,
                on_seed=_report,
            )
        except Exception:
            tb = traceback.format_exc()
            logger.error(
                "Post-hoc ensemble build failed for %s:\n%s",
                [d.name for d in self._member_dirs], tb,
            )
            self.finished_error.emit(tb)
            return
        self.progress.emit(
            len(self._member_dirs), len(self._member_dirs), "",
        )
        self.finished_ok.emit(state)
