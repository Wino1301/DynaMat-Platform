"""
``SimRunWorker`` — background thread for the FEA Batch Runner.

Role
----
Runs :func:`...mechanical.shpb.sim.run_batch` over the selected specimens
in a :class:`QThread` so the LS-DYNA solves (minutes each) don't block the
GUI. ``run_batch`` takes a ``progress(i, n, outcome)`` callback, which this
worker bridges to the :attr:`progress` Qt signal (queued to the GUI
thread). ``run_batch`` already isolates per-specimen failures, so the
worker only fails on an unexpected error in the batch loop itself.

Signals
-------
- :attr:`progress` (int, int, object) — ``(index, total, SimRunOutcome)``
  after each specimen finishes.
- :attr:`finished_ok` (object) — the full ``list[SimRunOutcome]``.
- :attr:`failed` (str) — unexpected batch-loop error message.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.runner` — the wrapped ``run_batch``
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget` —
  the consumer
"""
from __future__ import annotations

import logging
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class SimRunWorker(QThread):
    """
    Run ``run_batch`` over *specimen_ids* in a background thread.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Passed through to ``run_batch``.
    specimen_ids : list of str
        Specimen folder ids to run, in order.
    solve : bool
        Run LS-DYNA + post-process (``True``) or assemble-and-write only
        (``False`` — the deck-inspect / Planned-bundle path).
    mesh_bundles : list of pathlib.Path or None
        Selected batch-variant mesh bundles; forwarded to ``run_batch`` so
        each specimen runs against every selected mesh + its own overrides.
        ``None`` runs one auto-resolved mesh per specimen.
    operator_uri, app_version : str or None
        Provenance stamps for the written bundles.
    """

    progress = pyqtSignal(int, int, object)   # (i, n, SimRunOutcome)
    finished_ok = pyqtSignal(object)          # list[SimRunOutcome]
    failed = pyqtSignal(str)

    def __init__(
        self,
        ontology_manager: Any,
        specimen_ids: list[str],
        *,
        solve: bool,
        mesh_bundles: Any = None,
        operator_uri: str | None = None,
        app_version: str | None = None,
        parent: Any = None,
    ):
        super().__init__(parent)
        self._om = ontology_manager
        self._ids = list(specimen_ids)
        self._solve = solve
        self._mesh_bundles = mesh_bundles
        self._operator_uri = operator_uri
        self._app_version = app_version

    def run(self) -> None:  # noqa: D401 — QThread API
        """Invoke ``run_batch``; emit per-specimen progress then the list."""
        from .....mechanical.shpb.sim import run_batch

        def _progress(i: int, n: int, outcome: Any) -> None:
            self.progress.emit(i, n, outcome)

        try:
            outcomes = run_batch(
                self._om, self._ids,
                mesh_bundles=self._mesh_bundles,
                solve=self._solve,
                operator_uri=self._operator_uri,
                app_version=self._app_version,
                progress=_progress,
            )
        except Exception as exc:  # noqa: BLE001 - surface to the GUI
            logger.error("SimRunWorker batch loop failed: %s", exc, exc_info=True)
            self.failed.emit(str(exc))
            return
        self.finished_ok.emit(outcomes)
