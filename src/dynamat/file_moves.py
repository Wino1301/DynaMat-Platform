"""
Rename, replace and move files that another program holds open a moment.

Role
----
On Windows a rename, a replace or a move is refused (``PermissionError``)
while another program -- a virus scanner, a backup, an editor, git, a
viewer -- has the file, or a file in the folder, open.  It lets go within a
fraction of a second, so the save that was refused would have worked a
moment later.  Each function here does one of the three operations the
writers use and, when it is refused, tries again every ``_PAUSE`` seconds
for up to ``_PATIENCE`` seconds before it raises the refusal.

Measured on 22 real tests (kept analyses, 2026-12-20): 4 copies of 440 were
lost without waiting, none with it.

The module imports nothing else of the platform, so every writer can use it
without an import cycle and without loading a subpackage it does not need.

Related Modules
---------------
- :mod:`dynamat.ontology.kept_analyses` -- a kept copy's folder
  (:func:`rename_when_free`)
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
  -- the run prefix on a finalized run's files (:func:`rename_when_free`)
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.run_renumber`
  -- the run moved aside and back (:func:`rename_when_free`)
- :mod:`dynamat.sync.reconcile` -- a renumbered bundle's files and folder
  (:func:`rename_when_free`)
- :mod:`dynamat.gui.parsers.model_writer` -- staged model artifacts into
  their slot (:func:`move_when_free`)
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- staged SHPB files into
  the specimen folder (:func:`move_when_free`)
- :mod:`dynamat.mechanical.shpb.report` -- a report file written in place
  (:func:`replace_when_free`)
- :mod:`dynamat.models.calibration.pinn.core.training` -- a checkpoint
  (:func:`replace_when_free`)
- :mod:`dynamat.ontology.consensus.measured_tests` -- the consensus cache
  (:func:`replace_when_free`)

Public API
----------
- :func:`rename_when_free` -- ``Path.rename``
- :func:`replace_when_free` -- ``os.replace``
- :func:`move_when_free` -- ``shutil.move``

Notes
-----
Only ``PermissionError`` is tried again.  Any other ``OSError`` (a missing
source, a target that exists for a rename, a full disk) is raised at once,
as the operation itself raises it.  A refusal that lasts past the patience
is raised as it came, so a caller handles it as before; it only arrives
``_PATIENCE`` seconds later.

A rename gives up at once when the target exists after a refusal: another
process made it meanwhile, and waiting would not change that.  A case-only
rename (``run`` to ``Run``) names its own source on Windows, so it waits.

A replace and a file move keep trying whatever is at the target: a replace
is meant to overwrite it, and a file that ``shutil.move`` copied before the
delete of its source was refused is simply copied again.  A folder move
gives up at once when the target exists after a refusal, as a rename does:
``shutil.move`` copies a folder it cannot rename and then deletes the
source, and a second try after a refused delete would move what is left
*into* the copy.

Each retry is logged at DEBUG.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

# Seconds to keep trying an operation Windows refuses because another
# program has a file open; the refusals measured last a fraction of a second.
_PATIENCE = 5.0
# Seconds between two tries.
_PAUSE = 0.1


def rename_when_free(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """
    Rename *source* to *target*, waiting while another program has it open.

    ``Path.rename``: on Windows an existing *target* is never replaced
    (``FileExistsError``), and a folder is refused while a file in it is
    open.  Other systems replace a file *target*, as ``Path.rename`` does
    there.  Gives up at once when *target* exists after a refusal (see the
    module Notes).

    Parameters
    ----------
    source : str or os.PathLike
        The file or folder to rename.
    target : str or os.PathLike
        Its new path.

    Raises
    ------
    PermissionError
        Still refused after ``_PATIENCE`` seconds, or *target* appeared
        meanwhile.
    OSError
        Any other failure, at once.
    """
    _when_free(lambda: Path(source).rename(target), source, target, gives_way=True)


def replace_when_free(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """
    Replace *target* by the file *source*, waiting while either is open elsewhere.

    ``os.replace``: atomic on one drive, so a reader sees the old file or
    the new one, never half of one.

    Parameters
    ----------
    source : str or os.PathLike
        The new file, usually a temporary sibling of *target*.
    target : str or os.PathLike
        The file it replaces, if there is one.

    Raises
    ------
    PermissionError
        Still refused after ``_PATIENCE`` seconds.
    OSError
        Any other failure, at once.
    """
    _when_free(lambda: os.replace(source, target), source, target, gives_way=False)


def move_when_free(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """
    Move *source* to *target*, on any drive, waiting while it is open elsewhere.

    ``shutil.move``: a rename where one is possible, else a copy and a
    delete of *source*; a *target* that is a folder receives *source*.  A
    folder *source* gives up at once when *target* exists after a refusal
    (see the module Notes).

    Parameters
    ----------
    source : str or os.PathLike
        The file (or folder) to move.
    target : str or os.PathLike
        Its new path, or the folder to move it into.

    Raises
    ------
    PermissionError
        Still refused after ``_PATIENCE`` seconds, or, for a folder,
        *target* exists after a refusal.
    OSError
        Any other failure, at once.
    """
    _when_free(lambda: shutil.move(os.fspath(source), os.fspath(target)), source, target,
               gives_way=os.path.isdir(source))


def _when_free(
    operation: Callable[[], object],
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    gives_way: bool,
) -> None:
    """
    Run *operation*, again after each ``PermissionError`` until the patience ends.

    Parameters
    ----------
    operation : callable
        The rename, replace or move, without arguments.
    source, target : str or os.PathLike
        Its paths, for the log and for *gives_way*.
    gives_way : bool
        Raise at once when *target* exists after a refusal.
    """
    deadline = time.monotonic() + _PATIENCE
    while True:
        try:
            operation()
            return
        except PermissionError as exc:
            if (gives_way and _taken(source, target)) or time.monotonic() >= deadline:
                raise
            logger.debug("%s is in use, trying again: %s", source, exc)
            time.sleep(_PAUSE)


def _taken(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> bool:
    """Whether *target* is something other than *source* (a case-only rename is not)."""
    if not os.path.lexists(target):
        return False
    try:
        return not os.path.samefile(source, target)
    except OSError:
        return True
