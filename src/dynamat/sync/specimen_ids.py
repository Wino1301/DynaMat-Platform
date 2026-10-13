"""
Specimen-ID allocation: the next free ``DYNML-{code}-{NNNN}`` sequence.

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

The ID is local until the hub confirms it (see
:mod:`dynamat.sync.manager`): a sequence free here may already be held
at the hub by another workstation.

Ontology Terms
--------------
- ``dyn:hasSpecimenID`` -- the identifier whose sequence is allocated
- ``dyn:hasMaterialCode`` -- the ``{code}`` part (resolved by the
  caller; this module sees the code only)

Related Modules
---------------
- :mod:`dynamat.config` -- ``config.specimen_roots()``, the two roots
  scanned by default
- :mod:`dynamat.sync.reconcile` -- renames a bundle to the ID allocated
  here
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

from ..config import config

logger = logging.getLogger(__name__)

#: Fixed prefix of every specimen ID (the generation template's literal part).
SPECIMEN_ID_PREFIX = "DYNML"

#: Zero-padded sequence width; mirrors ``GenerationEngine._SEQUENCE_FORMAT``.
_SEQUENCE_WIDTH = 4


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
