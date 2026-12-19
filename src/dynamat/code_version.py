"""
The git commit of the code that is running.

Role
----
:func:`read_code_state` asks git which commit the program's checkout is on,
and whether its files have edits that are not committed.  :mod:`dynamat.config`
reads it once, when the app starts, as ``Config.CODE``.  Every computation
(calibration, bounds derivation, simulation, model generation) records it on
its run with :func:`dynamat.ontology.provenance.add_code_stamps`, so a saved
result names the exact code that made it.  Nobody has to raise a number: a
new commit is a new version.

The release number (``dynamat.__version__``, ``Config.VERSION``) stays a
separate, hand-kept value, stamped on every record as ``dyn:hasAppVersion``.

Ontology Terms
--------------
- ``dyn:hasAppCommit`` -- holds :attr:`CodeState.commit`
- ``dyn:hasUncommittedChanges`` -- ``true`` when :attr:`CodeState.uncommitted`

Related Modules
---------------
- :mod:`dynamat.config` -- the only caller (``Config.CODE``)
- :mod:`dynamat.ontology.provenance` -- writes and reads the two terms
- :mod:`dynamat.gui.main_window` -- shows the commit in the status bar

Notes
-----
**Outside a git checkout** (wheel, ZIP download) the commit is not known:
:func:`read_code_state` returns ``None`` and no run records one.  The same
holds when git is missing or cannot answer, which is logged: reading the
commit never stops a launch.

**Uncommitted edits** are counted only under ``src/dynamat``: an edited
notebook or test does not change the program.  A run made with them cannot
be traced to exact code, because the edits are in no commit.
"""
from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# The program's own files.
_SOURCE = "src/dynamat"
# Characters of the commit shown to people, as GitHub and this project's
# notes do; records keep all of it.
SHORT_LENGTH = 8
# Seconds; the call takes about 0.1 s.
_TIMEOUT = 10
_COMMIT_LINE = "# branch.oid "


@dataclass(frozen=True)
class CodeState:
    """
    The code a computation ran with.

    Attributes
    ----------
    commit : str
        Full git commit id, 40 hexadecimal characters.
    uncommitted : bool
        Whether files under ``src/dynamat`` had edits that are in no commit.
    """

    commit: str
    uncommitted: bool = False

    @property
    def short(self) -> str:
        """The first :data:`SHORT_LENGTH` characters of the commit, for people."""
        return self.commit[:SHORT_LENGTH]


def read_code_state(root: Path) -> CodeState | None:
    """
    Read the commit of the checkout at ``root``, and whether it is edited.

    Parameters
    ----------
    root : Path
        Checkout root, the folder that holds ``.git``.

    Returns
    -------
    CodeState or None
        ``None`` when the commit is not known: no checkout, a repository
        without a commit, or git missing or failing (logged).
    """
    # Without this check a wheel installed inside some other repository would
    # be named by that repository's commit.
    if not (root / ".git").exists():
        return None
    try:
        status = subprocess.run(
            [
                "git",
                # Git refuses a folder another account owns, or one on a drive
                # that records no owner.  The code in it is already running.
                "-c", "safe.directory=*",
                "-c", "core.fsmonitor=false",
                "-C", str(root),
                "status", "--porcelain=v2", "--branch",
                "--untracked-files=normal", "--", _SOURCE,
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=_TIMEOUT, check=True,
            # Read only: never take the lock another git command needs.
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        reason = (getattr(exc, "stderr", None) or str(exc)).strip()
        logger.warning(
            "Runs will not record the code commit: git could not read %s (%s)",
            root, reason,
        )
        return None

    commit = next(
        (line[len(_COMMIT_LINE):] for line in status if line.startswith(_COMMIT_LINE)),
        "",
    )
    if not commit or commit == "(initial)":  # a repository with no commit yet
        return None
    edited = any(not line.startswith("#") for line in status)
    return CodeState(commit=commit, uncommitted=edited)
