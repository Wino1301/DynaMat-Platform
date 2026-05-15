"""
``GenerationWorker`` — background thread for lattice / monolithic generation.

Role
----
Wraps any of the :class:`ManufacturingModelWriter` /
:class:`FEAModelWriter` ``write_*`` calls in a :class:`QThread` so
the long-running pipeline (voxelize → porosity → shape → crop →
export → TTL serialization) does not block the GUI event loop.

The writer call accepts an optional ``progress_callback``; the
worker passes :meth:`_on_progress` as that callback, which in turn
emits the :attr:`progress` Qt signal. Because the worker runs in its
own thread, signal emissions reach the GUI thread via Qt's default
``QueuedConnection`` semantics — no manual marshaling needed.

Signals
-------
- :attr:`started_run` — fired right before the writer is invoked.
- :attr:`progress` (str) — emitted from inside the pipeline at every
  stage boundary plus a final ``"Writing TTL bundle..."`` from the
  writer layer.
- :attr:`succeeded` (object) — emitted with the writer's artifact
  dict (``{"ttl": Path, "kfile": Path, ...}``) on a clean run.
- :attr:`failed` (str) — emitted with the exception message when
  the writer raises.

Ontology Terms
--------------
None — pure threading infrastructure. The writers this worker wraps
(:class:`ManufacturingModelWriter`, :class:`FEAModelWriter`) own every
ontology touch; the worker is fully ontology-agnostic.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.lattice.fea_model_dialog` — primary
  consumer (per-specimen FEA generations)
- :mod:`dynamat.gui.widgets.lattice.manufacturing_form_widget` —
  per-batch manufacturing generations
- :mod:`dynamat.gui.parsers.model_writer` — the writer surface
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class GenerationWorker(QThread):
    """
    Run a single writer call in a background thread.

    Parameters
    ----------
    target : callable
        The writer method to invoke (typically
        :meth:`ManufacturingModelWriter.write_lattice_model` or one of
        its three siblings). Must accept a keyword-only
        ``progress_callback`` parameter.
    kwargs : dict
        Keyword arguments to pass to *target*. The worker injects
        ``progress_callback`` automatically; passing one explicitly
        overrides the worker's emit-the-signal default.
    parent : QObject or None
        Standard Qt parent; the worker should outlive its parent
        widget for the duration of the run, so prefer leaving this
        ``None`` and managing the worker's lifetime explicitly.

    Notes
    -----
    A worker can only run once — :meth:`start` triggers :meth:`run`,
    which calls *target* and emits the result. To run a second
    generation, construct a fresh worker.
    """

    started_run = pyqtSignal()
    progress = pyqtSignal(str)
    succeeded = pyqtSignal(object)  # writer's artifact dict
    failed = pyqtSignal(str)

    def __init__(
        self,
        target: Callable[..., dict[str, Any]],
        kwargs: dict[str, Any],
        parent: Any = None,
    ):
        super().__init__(parent)
        self._target = target
        self._kwargs = dict(kwargs)
        # Honour an explicit progress_callback if the caller really
        # wants one; otherwise route through our signal.
        self._kwargs.setdefault("progress_callback", self._emit_progress)

    # ------------------------------------------------------------------

    def _emit_progress(self, msg: str) -> None:
        """Bridge the writer's callback to the Qt signal."""
        try:
            self.progress.emit(str(msg))
        except Exception:
            # Defensive: never let progress reporting crash the run.
            logger.warning("progress signal emit failed", exc_info=True)

    def run(self) -> None:  # noqa: D401 — QThread API
        """Invoke the writer; emit ``succeeded`` or ``failed``."""
        self.started_run.emit()
        try:
            result = self._target(**self._kwargs)
        except Exception as exc:
            logger.error("Generation worker failed: %s", exc, exc_info=True)
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(result)
