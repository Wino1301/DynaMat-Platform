"""
Qt adapter for :class:`dynamat.sync.SyncManager`.

Role
----
Bridges the Qt-free, fail-soft sync core to the GUI:

- :class:`SyncStatusIndicator` — a compact, colour-coded toolbar label
  that tells the user, at a glance, whether the local data is in step
  with the hub.
- :func:`start_background_sync` — run a sync operation off the UI thread
  and deliver its report back on the UI thread.  Used for both the launch
  pull (so startup never blocks on the network) and the exit push (via
  the main window's async-close pattern: the close is deferred, the push
  runs in the background with a "syncing…" indicator, and the window
  closes when it finishes — no nested event loop, no UI freeze).

All git/network work happens inside :class:`SyncManager`; this module
only marshals it on and off the Qt event loop and renders the resulting
:class:`SyncReport`.  Nothing here raises on a sync failure — an offline
hub renders as an amber "saved locally" state, not an error dialog.

Related Modules
---------------
- :mod:`dynamat.sync.manager` — the orchestration core
- :mod:`dynamat.gui.main_window` — owns the indicator and wires launch /
  exit sync into the window lifecycle
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import QLabel, QWidget

if TYPE_CHECKING:
    # Every form imports this module for ``push_saved_paths``; hub sync is
    # opt-in, so the sync package loads only when a task actually runs.
    from ..sync import SyncReport, SyncStatus

logger = logging.getLogger(__name__)

# Indicator palette (hex, emoji-free — colour carries the state).
_COLOUR_OK = "#2e7d32"       # green
_COLOUR_OFFLINE = "#e65100"  # amber
_COLOUR_CONFLICT = "#c62828"  # red
_COLOUR_IDLE = "#777777"     # grey


class SyncStatusIndicator(QLabel):
    """
    Toolbar label reflecting the hub-sync posture.

    A passive read-out — it never triggers sync itself.  The window
    drives it via the ``set_*`` methods as launch / exit sync runs.  The
    text is short (fits the toolbar) and the colour encodes severity:
    green = in step, amber = offline (work saved locally), red =
    reconciliation needed, grey = idle / not a synced folder.  The window
    creates it only when hub sync is on; with sync off (the default) the
    toolbar carries no hub read-out at all.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText("Hub: —")
        self._apply(_COLOUR_IDLE)

    def _apply(self, colour: str) -> None:
        self.setStyleSheet(f"color: {colour}; padding: 0 8px;")

    def set_checking(self) -> None:
        """Show the idle-coloured "checking" state while a pull runs."""
        self.setText("Hub: checking…")
        self.setToolTip("Checking the data hub for updates")
        self._apply(_COLOUR_IDLE)

    def set_syncing(self) -> None:
        """Show the idle-coloured "syncing" state while a push runs."""
        self.setText("Hub: syncing…")
        self.setToolTip("Sending your changes to the data hub")
        self._apply(_COLOUR_IDLE)

    def set_report(self, report: SyncReport) -> None:
        """Render the outcome of a pull / sync_out."""
        if report.ok:
            if report.new_specimen_count:
                self.setText(f"Hub: up to date ({report.new_specimen_count} new)")
            else:
                self.setText("Hub: up to date")
            self.setToolTip(report.message)
            self._apply(_COLOUR_OK)
        elif report.conflict:
            self.setText("Hub: reconcile needed")
            self.setToolTip(report.message)
            self._apply(_COLOUR_CONFLICT)
        else:
            self.setText("Hub: offline (saved locally)")
            self.setToolTip(report.message)
            self._apply(_COLOUR_OFFLINE)

    def set_disabled(self, status: SyncStatus) -> None:
        """Render a non-syncable state (no git, not a repo, no remote)."""
        if not status.git_available:
            text, tip = "Hub: git not found", "git is not installed; data is local only"
        elif not status.is_repo:
            text, tip = "Hub: local only", "This data folder is not linked to a hub"
        else:  # repo but no remote
            text, tip = "Hub: no remote", "No data hub is configured for this folder"
        self.setText(text)
        self.setToolTip(tip)
        self._apply(_COLOUR_IDLE)


class _SyncTask(QObject):
    """Runs one sync callable on a worker thread and emits its report."""

    finished = pyqtSignal(object)  # SyncReport

    def __init__(self, fn: Callable[[], SyncReport]) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            report = self._fn()
        except Exception as exc:  # defensive: the core is fail-soft, but never crash the UI
            logger.error("Background sync task failed: %s", exc, exc_info=True)
            from ..sync import SyncReport

            report = SyncReport(action="error", ok=False, message="Sync failed unexpectedly.")
        self.finished.emit(report)


def start_background_sync(
    owner: QObject,
    fn: Callable[[], SyncReport],
    on_done: Callable[[SyncReport], None],
) -> None:
    """
    Run ``fn`` on a worker thread; call ``on_done`` with its report on the
    UI thread when finished.  Non-blocking — returns immediately.

    ``on_done`` MUST be a bound method of a main-thread :class:`QObject`
    (e.g. a ``MainWindow`` method) so PyQt delivers the
    ``finished`` signal as a queued connection on the UI thread — a plain
    closure would instead run on the worker thread and crash on any GUI
    access.  The thread and task are parked on ``owner._sync_threads`` so
    they are not garbage-collected mid-run; finished entries are pruned on
    the next call.

    Parameters
    ----------
    owner : QObject
        Main-thread object the worker thread is parked on, via its
        ``_sync_threads`` list.
    fn : callable
        Zero-argument sync operation, run on the worker thread. Must be
        fail-soft — it returns a :class:`SyncReport` rather than raising.
    on_done : callable
        Called with the report on the UI thread. MUST be a bound method
        of a main-thread :class:`QObject`; a plain closure would run on
        the worker thread and crash on any GUI access.

    Notes
    -----
    Uses the canonical Qt worker-object pattern: the task is moved to the
    thread, ``finished`` drives both the callback and ``thread.quit``, and
    object teardown is deferred via ``deleteLater``.
    """
    threads = getattr(owner, "_sync_threads", None)
    if threads is None:
        threads = []
        owner._sync_threads = threads
    # Prune references to threads that have already finished.  A finished
    # thread has had its C++ object torn down via ``deleteLater`` while its
    # tuple lingered here; calling ``isRunning()`` on that stale wrapper
    # raises ``RuntimeError`` ("wrapped C/C++ object ... has been deleted").
    # Treat such an entry as finished (drop it) rather than letting the
    # prune crash the save that triggered this sync.
    live: list = []
    for t, k in threads:
        try:
            if t.isRunning():
                live.append((t, k))
        except RuntimeError:
            continue  # already finished and deleted — drop it
    owner._sync_threads = live

    thread = QThread()
    task = _SyncTask(fn)
    task.moveToThread(thread)
    owner._sync_threads.append((thread, task))

    thread.started.connect(task.run)
    task.finished.connect(on_done)        # bound method → queued onto the UI thread
    task.finished.connect(thread.quit)
    task.finished.connect(task.deleteLater)
    thread.finished.connect(thread.deleteLater)
    thread.start()


def push_saved_paths(main_window: object, message: str, paths: list) -> None:
    """
    Forward just-saved or just-deleted data-tree paths to the window's
    hub-sync helper.

    The shared entry point every form save and delete handler calls to
    push the file(s) it just wrote or removed (with any file whose link
    to them it edited) — so the change reaches the hub immediately
    instead of waiting for app exit (see :meth:`MainWindow.push_data_change`,
    which commits + pushes in the background, fail-soft, and drops paths
    outside the synced tree).

    A soft no-op when there is no window, the window predates the helper,
    or ``paths`` is empty: a save must never depend on the hub being
    wired (detached widget in a test, ``--no-sync``, restricted-only
    write).  Centralising the guard here keeps every call site a single
    line and consistent.
    """
    push = getattr(main_window, "push_data_change", None)
    if push is not None and paths:
        push(message, list(paths))
