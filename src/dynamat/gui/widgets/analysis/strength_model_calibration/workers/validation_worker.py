"""Background worker for per-file SHACL validation (calibration export gate).

Role
----
Wraps the calibration export's SHACL gate in a :class:`QThread` so the
wizard stays responsive during the validation pass that gates every
export.  The pipeline is merge-then-validate on the partial graph:
every staged TTL is merged into one graph (so cross-file references
resolve to fully-populated subjects — the fix for the ensemble
phantom-violation storm, fcf7adbd), then validated once with the
``merge_ontology=False`` + ``scope_subjects`` fast path (so SHACL never
walks the loaded ontology's catalog individuals as focus nodes — the
same fix the SHPB export got in ac25b7f1; without it a 2-file export
took 587 s).  Even sub-second pyshacl calls should not run on the GUI
thread, hence the worker.

The worker operates on the staged destination directory produced by
:func:`prepare_calibration_artefacts`, before
:func:`finalize_calibration_export` promotes the tree to the user-facing
path.  It emits one of three signals:

- ``finished_ok`` — validation completed; carries the per-file result
  dict in the same shape :meth:`ExportPage._run_shacl_validation`
  returns.
- ``finished_error`` — an unhandled exception was raised; carries a
  formatted traceback string for display and logging.
- ``progress`` — ``(completed: int, total: int)``, emitted at the start
  ``(0, N)`` and end ``(N, N)`` of the merged validation pass.

Ontology Terms
--------------
None directly — SHACL shapes are loaded via
:mod:`dynamat.gui.widgets.analysis.shared.input_contract`.

Related Modules
---------------
- :mod:`..pages.export_page` — consumer; wires signals to the Export
  page's validation UI.
- :mod:`..state._export_validation` — :func:`validate_export_tree`, the
  shared merge-then-validate fast path this worker wraps in a thread.

Public API
----------
- :class:`ValidationWorker`
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class ValidationWorker(QThread):
    """Run per-file SHACL validation in a background thread.

    The worker replicates the logic of
    :meth:`ExportPage._run_shacl_validation` without holding the Qt
    lock, so the wizard remains interactive while pyshacl processes
    each TTL.

    Signals
    -------
    finished_ok : dict[Path, Any]
        Per-file :class:`ValidationResult` dict; same shape as
        :meth:`ExportPage._run_shacl_validation`'s return value.
    finished_error : str
        Formatted traceback on any unhandled exception.
    progress : (int, int)
        ``(completed_count, total_count)`` emitted after each file is
        validated.  Useful for a progress bar on the Export page.
    """

    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(
        self,
        destination: Path,
        ontology_manager: Any,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._destination = Path(destination)
        self._ontology_manager = ontology_manager

    def run(self) -> None:
        """Validate the destination, emitting results or the traceback.

        See Also
        --------
        PyQt6.QtCore.QThread.run : Base contract.
        """
        try:
            results = self._validate(self._destination, self._ontology_manager)
            self.finished_ok.emit(results)
        except Exception:
            msg = traceback.format_exc()
            logger.error("ValidationWorker failed: %s", msg)
            self.finished_error.emit(msg)

    def _validate(
        self,
        destination: Path,
        ontology_manager: Any,
    ) -> dict[Path, Any]:
        """Delegate to the shared fast-path tree validation.

        The merge-then-validate partial-graph algorithm moved to
        ``state._export_validation.validate_export_tree`` (2026-08-10)
        when the seed campaign's unattended export needed the identical
        gate — one implementation now serves the page, this worker, and
        the campaign.  The worker contributes only threading and the
        ``progress`` signal (start ``(0, N)`` / end ``(N, N)``; per-file
        progress is not meaningful with merged validation).
        """
        from ..state._export_validation import validate_export_tree

        return validate_export_tree(
            destination, ontology_manager, on_progress=self.progress.emit,
        )
