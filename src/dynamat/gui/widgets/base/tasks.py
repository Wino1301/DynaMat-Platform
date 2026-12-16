"""Run a page's slow calls off the GUI thread, one at a time.

Role
----
Reading records and solving take from a fraction of a second to a minute.
:class:`TaskRunner` runs such calls on a worker thread in the order they
were asked for and hands each result back on the GUI thread.  The shot
predictor and the Visualize tab each own one.

Ontology Terms
--------------
None.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shot_predictor.shot_predictor_widget` —
  one runner for all its pages.
- :mod:`dynamat.gui.widgets.visualization.visualization_widget` — reads the
  checked tests.

Notes
-----
**One worker at a time**, so two tasks never share what they read or solve
with.  A waiting task is replaced by a newer one of the same name: after
three quick changes only the last one is read.

**Stopping** is cooperative: a task that loops checks
:meth:`TaskWorker.isInterruptionRequested` between items.  One solve cannot
be interrupted.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QCoreApplication, QObject, QThread, pyqtSignal

logger = logging.getLogger(__name__)

#: A task gets its worker, to report progress and to see a stop request.
Task = Callable[["TaskWorker"], Any]


class TaskWorker(QThread):
    """One task on its own thread.

    Signals
    -------
    progress : pyqtSignal[object]
        Whatever the task reports on its way (``worker.progress.emit``).
    """

    progress = pyqtSignal(object)

    def __init__(self, task: Task, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._task = task
        self.result: Any = None
        self.error: Exception | None = None

    def run(self) -> None:
        """Thread entry point: keep the task's result or its exception."""
        try:
            self.result = self._task(self)
        except Exception as exc:  # noqa: BLE001 - reported on the GUI thread
            self.error = exc


class TaskRunner(QObject):
    """Runs named tasks one after the other.

    Signals
    -------
    requested : pyqtSignal
        A task was asked for.
    busy : pyqtSignal[str]
        What is running, for the user; ``""`` when all tasks are done.
    failed : pyqtSignal[object]
        The exception of a task that failed.
    """

    requested = pyqtSignal()
    busy = pyqtSignal(str)
    failed = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._waiting: dict[str, tuple] = {}
        self._worker: TaskWorker | None = None
        QCoreApplication.instance().aboutToQuit.connect(self.shutdown)

    @property
    def is_busy(self) -> bool:
        """Whether a task is running."""
        return self._worker is not None

    def run(
        self, name: str, message: str, task: Task,
        on_done: Callable[[Any], None],
        on_progress: Callable[[Any], None] | None = None,
    ) -> None:
        """Run *task* when the ones before it are done.

        Parameters
        ----------
        name : str
            Replaces a waiting task of the same name.
        message : str
            What to tell the user meanwhile.
        task : Task
            Called on the worker thread; must not touch widgets.
        on_done : Callable
            Gets the result on the GUI thread; not called if the task fails.
        on_progress : Callable or None, optional
            Gets what the task reports, on the GUI thread.
        """
        self.requested.emit()
        self._waiting.pop(name, None)
        self._waiting[name] = (message, task, on_done, on_progress)
        if self._worker is None:
            self._start_next()

    def stop(self) -> None:
        """Ask the running task to stop after its current item."""
        if self._worker is not None:
            self._worker.requestInterruption()

    def shutdown(self) -> None:
        """Drop what waits and wait for what runs.

        Qt aborts the process when a running thread's object is destroyed.
        """
        self._waiting.clear()
        if self._worker is not None:
            self._worker.requestInterruption()
            self._worker.wait()

    def _start_next(self) -> None:
        if not self._waiting:
            self.busy.emit("")
            return
        message, task, on_done, on_progress = self._waiting.pop(next(iter(self._waiting)))
        worker = TaskWorker(task, self)
        self._worker = worker
        if on_progress is not None:
            worker.progress.connect(on_progress)
        worker.finished.connect(lambda: self._finish(worker, on_done))
        self.busy.emit(message)
        worker.start()

    def _finish(self, worker: TaskWorker, on_done: Callable[[Any], None]) -> None:
        self._worker = None
        worker.deleteLater()
        if worker.error is not None:
            logger.debug("Background task failed", exc_info=worker.error)
            self.failed.emit(worker.error)
        else:
            on_done(worker.result)
        if self._worker is None:        # on_done may have started the next one
            self._start_next()
