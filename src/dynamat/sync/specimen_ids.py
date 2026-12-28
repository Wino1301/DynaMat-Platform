"""
Specimen-ID lifecycle: allocate a free ``DYNML-{code}-{NNNN}``, claim it at the hub.

Role
----
The one place the platform decides which specimen sequence number is
free.  A specimen folder is named after its ID
(``<specimens root>/DYNML-A356-0007/``), so the next sequence for a
material code is ``max(N) + 1`` over the folders of that code in both
specimen roots (the syncable tree and the restricted export-controlled
twin).  No counter is stored: deleting the highest-numbered specimen
frees its number, deleting one mid-sequence leaves a gap that is never
back-filled.

Three callers share it:

- :meth:`dynamat.ontology.rules.generation_engine.GenerationEngine.generate_with_material_code`,
  which suggests the ID on the specimen form (``gui:specimen_c001``,
  template ``DYNML-{materialCode}-{sequence}``);
- the specimen form's contested-ID renumber
  (:meth:`dynamat.gui.widgets.forms.specimen_form.SpecimenFormWidget._resolve_contested_id`),
  which proposes a free ID when the hub already holds the one just
  claimed;
- the headless specimen save service
  (:func:`dynamat.services.specimens.save_specimen`), which allocates
  the ID of a new record.

The ID is local until the hub confirms it: a sequence free here may
already be held at the hub by another workstation.  The **claim** is the
push of the new bundle (:func:`claim_specimen_id`, over
:meth:`SyncManager.sync_out`): accepted means ``"confirmed"``, a rebase
conflict on the folder means ``"contested"`` (the hub holds the ID),
anything else (offline, push failed) ``"provisional"`` (saved locally,
retried at the next sync).  A bundle outside the synced tree (the
export-controlled restricted tree) or a machine with sync off is never
claimed: ``"local"``.  A contested ID is renumbered with
:func:`renumber_specimen` (the reconcile rename engine) and claimed
again.  The specimen form and the headless save service share this
mapping and this renumber path.

Ontology Terms
--------------
- ``dyn:hasSpecimenID`` -- the identifier whose sequence is allocated
- ``dyn:hasMaterialCode`` -- the ``{code}`` part (resolved by the
  caller; this module sees the code only)

Related Modules
---------------
- :mod:`dynamat.config` -- ``config.specimen_roots()``, the two roots
  scanned by default
- :mod:`dynamat.sync.reconcile` -- the rename engine behind
  :func:`renumber_specimen`
- :mod:`dynamat.sync.manager` -- :class:`SyncManager` / :class:`SyncReport`,
  the push a claim is
- :mod:`dynamat.ontology.rules.generation_engine` -- renders the
  generation template around the sequence

Notes
-----
**Folder matching** is case-insensitive and anchored at the start
only: ``DYNML-A356-0007`` and ``DYNML-A356-0007-old`` both count as 7
(the generation engine's long-standing behaviour, which keeps a
renamed-aside copy from having its number reused).  Until 2026-10-13
the form's renumber helper matched whole names only, so it ignored such
folders and could propose an ID whose number a suffixed folder already
used; it now shares this rule.

**I/O errors propagate.**  A root that does not exist contributes
nothing (the first specimen of a fresh tree gets 1); any other
``OSError`` while listing a root (permission denied, network share
unreachable) is raised, since a silent fallback would hand out a number
already in use.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..config import config
from . import reconcile

if TYPE_CHECKING:
    from .manager import SyncManager, SyncReport

logger = logging.getLogger(__name__)

#: Fixed prefix of every specimen ID (the generation template's literal part).
SPECIMEN_ID_PREFIX = "DYNML"

#: Zero-padded sequence width; mirrors ``GenerationEngine._SEQUENCE_FORMAT``.
_SEQUENCE_WIDTH = 4

#: Outcome of an ID claim (see the module Notes).
ClaimStatus = Literal["confirmed", "contested", "provisional", "local"]

# A specimen ID: the material code is everything between the prefix and the sequence.
_SPECIMEN_ID_PATTERN = re.compile(rf"^{SPECIMEN_ID_PREFIX}-(?P<code>.+)-(?P<seq>\d+)$")


def next_specimen_sequence(
    material_code: str, roots: Iterable[Path] | None = None,
) -> int:
    """
    Return the next free sequence number for *material_code*.

    Parameters
    ----------
    material_code : str
        The ``dyn:hasMaterialCode`` value, e.g. ``"A356"``; matched
        against folder names case-insensitively.
    roots : iterable of pathlib.Path or None, optional
        Specimen roots to scan; ``None`` scans ``config.specimen_roots()``
        (read at call time, so a test's config override is honoured).

    Returns
    -------
    int
        ``max(N) + 1`` over the ``DYNML-{code}-{N}`` folders found, or
        ``1`` when there are none or no root exists yet.

    Raises
    ------
    OSError
        Listing an existing root failed (see module Notes).
    """
    pattern = re.compile(
        rf"{SPECIMEN_ID_PREFIX}-{re.escape(material_code)}-(\d+)", re.IGNORECASE,
    )
    highest = 0
    found = 0
    for root in (config.specimen_roots() if roots is None else roots):
        if not root.exists():
            continue
        for folder in root.iterdir():
            if not folder.is_dir():
                continue
            match = pattern.match(folder.name)
            if match:
                highest = max(highest, int(match.group(1)))
                found += 1
    logger.info(
        "Found %d existing specimens for material '%s'. Next sequence: %d",
        found, material_code, highest + 1,
    )
    return highest + 1


def format_specimen_id(material_code: str, sequence: int) -> str:
    """
    Compose ``DYNML-{code}-{NNNN}`` from a material code and a sequence.

    Parameters
    ----------
    material_code : str
        The ``dyn:hasMaterialCode`` value.
    sequence : int
        Sequence number; zero-padded to four digits (wider past 9999).

    Returns
    -------
    str
        The specimen ID, e.g. ``"DYNML-A356-0007"``.
    """
    return f"{SPECIMEN_ID_PREFIX}-{material_code}-{sequence:0{_SEQUENCE_WIDTH}d}"


def next_free_specimen_id(
    material_code: str, roots: Iterable[Path] | None = None,
) -> str:
    """
    Return the next free ``DYNML-{code}-{NNNN}`` for *material_code*.

    Parameters
    ----------
    material_code : str
        The ``dyn:hasMaterialCode`` value.
    roots : iterable of pathlib.Path or None, optional
        As for :func:`next_specimen_sequence`.

    Returns
    -------
    str
        :func:`format_specimen_id` of :func:`next_specimen_sequence`.

    Raises
    ------
    OSError
        As for :func:`next_specimen_sequence`.
    """
    return format_specimen_id(material_code, next_specimen_sequence(material_code, roots))


def material_code_of(specimen_id: str) -> str | None:
    """
    The material code of a ``DYNML-{code}-{NNNN}`` ID.

    Parameters
    ----------
    specimen_id : str
        A specimen ID.

    Returns
    -------
    str or None
        The code, or ``None`` when *specimen_id* is not in that form.
    """
    match = _SPECIMEN_ID_PATTERN.match(specimen_id)
    return match.group("code") if match else None


def claim_status(report: SyncReport | None) -> ClaimStatus:
    """
    Read an ID claim's outcome from the push report.

    Parameters
    ----------
    report : SyncReport or None
        The report of :meth:`SyncManager.sync_out` for the new bundle;
        ``None`` when the push did not run (worker failure).

    Returns
    -------
    {"confirmed", "contested", "provisional"}
        ``"confirmed"`` when the push reached the hub, ``"contested"``
        on a conflict (the hub already holds the ID), else
        ``"provisional"``.
    """
    if report is not None and report.ok and report.pushed:
        return "confirmed"
    if report is not None and report.conflict:
        return "contested"
    return "provisional"


def in_synced_tree(folder: Path, sync_manager: SyncManager) -> bool:
    """
    Whether *folder* lies in the tree *sync_manager* pushes.

    Parameters
    ----------
    folder : pathlib.Path
        A specimen bundle folder.
    sync_manager : SyncManager
        The hub sync manager (its ``repo_dir`` is the synced tree).

    Returns
    -------
    bool
        ``False`` for the restricted tree, which is never synced, and
        when a path cannot be resolved.
    """
    try:
        return folder.resolve().is_relative_to(Path(sync_manager.repo_dir).resolve())
    except (OSError, ValueError):
        return False


def claim_specimen_id(
    sync_manager: SyncManager | None, specimen_id: str, folder: Path,
) -> tuple[ClaimStatus, SyncReport | None]:
    """
    Claim a new specimen's ID at the hub by pushing its bundle.

    Synchronous; the specimen form runs the same push on a worker
    thread and maps the report with :func:`claim_status`.

    Parameters
    ----------
    sync_manager : SyncManager or None
        The hub sync manager; ``None`` when sync is off.
    specimen_id : str
        The ID being claimed (used in the commit message).
    folder : pathlib.Path
        The specimen's bundle folder.

    Returns
    -------
    tuple of (str, SyncReport or None)
        ``("local", None)`` when sync is off or the folder is outside the
        synced tree; otherwise :func:`claim_status` of the push and the
        report.
    """
    if sync_manager is None or not in_synced_tree(folder, sync_manager):
        return "local", None
    report = sync_manager.sync_out(f"Add specimen {specimen_id}", paths=[folder])
    status = claim_status(report)
    logger.info("Claim of %s: %s (%s)", specimen_id, status, report.message if report else "")
    return status, report


def renumber_specimen(folder: Path, old_id: str, new_id: str) -> Path:
    """
    Renumber a specimen bundle in place and retarget its referrers.

    The contested-ID path: :func:`reconcile.rename_specimen` rewrites
    the ID token through the bundle (URIs, literals, file and folder
    names), then :func:`reconcile.rewrite_referrers` retargets the
    records elsewhere that name it, in every root
    (:func:`reconcile.referrer_roots`: specimens, calibration runs,
    batches and the catalog, whose consensus values name the tests they
    were computed from; usually none for a new specimen).  Safe within
    one coherent data tree, where every reference means this specimen.

    Parameters
    ----------
    folder : pathlib.Path
        The bundle folder named after *old_id*.
    old_id, new_id : str
        Hyphen-form IDs.

    Returns
    -------
    pathlib.Path
        The renamed bundle folder.

    Notes
    -----
    Afterwards the renamed bundle and every rewritten record are read
    again: one that still names *old_id* is logged as an error, with its
    path (the rename itself stands).
    """
    new_folder = reconcile.rename_specimen(folder, old_id, new_id)
    referrers = reconcile.rewrite_referrers(
        old_id, new_id, reconcile.referrer_roots(), skip_dir=new_folder,
    )
    if referrers:
        logger.info("Retargeted %d referrer(s) to %s", len(referrers), new_id)
    stale = reconcile.find_referrers(old_id, (new_folder, *referrers))
    if stale:
        logger.error(
            "Renumber %s -> %s: %d record(s) still name %s: %s",
            old_id, new_id, len(stale), old_id, ", ".join(str(p) for p in stale[:5]),
        )
    return new_folder
