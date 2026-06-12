"""
On-disk TTL discovery and graph loading for the Inspect tab.

Role
----
The TTL twin of :mod:`dynamat.gui.widgets.visualization.data_source`.  Where
that module discovers numeric ``raw/`` and ``processed/`` data files, this one
discovers the **metadata** TTL files saved at the top of each specimen folder
(the ``*_specimen.ttl`` plus each test / activity TTL) and parses a selected
set of them into a single merged :class:`rdflib.Graph` for the inspector to
walk.

Discovery walks both specimen roots returned by ``config.specimen_roots()``
(the syncable tree, honouring the machine-local ``paths.json`` relocation, and
the restricted twin), grouping each specimen's TTL files under one
:class:`SpecimenTtls` entry — one entry per specimen, the natural shape for the
left-hand selection tree (specimen -> file leaves).

Related Modules
---------------
- :mod:`dynamat.config` — ``specimen_roots()`` resolves the (possibly
  relocated) specimen directories
- :mod:`dynamat.gui.widgets.inspection.ttl_model` — consumes the loaded graph
- :mod:`dynamat.gui.widgets.visualization.data_source` — the numeric-data twin
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rdflib import Graph

from ....config import config

logger = logging.getLogger(__name__)

# The specimen metadata file carries this stem suffix; surfaced first in the
# per-specimen file list so it heads the selection tree.
_SPECIMEN_SUFFIX = "_specimen"


@dataclass(frozen=True)
class SpecimenTtls:
    """
    All TTL metadata files discovered for one specimen folder.

    Attributes
    ----------
    specimen_id : str
        Folder name, e.g. ``DYNML-A356-0001``.
    ttl_files : tuple[Path, ...]
        The specimen's ``*.ttl`` files (top of the folder, excluding the
        ``raw/`` and ``processed/`` data subtrees).  The ``*_specimen.ttl``
        file, when present, is ordered first; the rest follow sorted by name.
    """

    specimen_id: str
    ttl_files: tuple[Path, ...]

    @property
    def short_id(self) -> str:
        """Specimen id without the ``DYNML-`` prefix, for compact tree labels."""
        return self.specimen_id.removeprefix("DYNML-")


def _ordered_ttls(specimen_dir: Path) -> tuple[Path, ...]:
    """Return the folder's top-level ``*.ttl`` files, specimen file first."""
    files = sorted(specimen_dir.glob("*.ttl"))
    files.sort(key=lambda p: (not p.stem.endswith(_SPECIMEN_SUFFIX), p.name))
    return tuple(files)


def discover_ttls() -> list[SpecimenTtls]:
    """
    Scan both specimen roots for specimens that have saved TTL metadata.

    Walks ``config.specimen_roots()`` (open/syncable root first, then the
    restricted twin), enumerating ``DYNML-*`` folders and collecting the
    ``*.ttl`` files at the top of each.  Folders with no TTL file are skipped.

    Returns
    -------
    list[SpecimenTtls]
        Sorted by ``specimen_id``; one entry per specimen that has at least
        one TTL file.
    """
    by_specimen: dict[str, tuple[Path, ...]] = {}
    for root in config.specimen_roots():
        if not root.exists():
            continue
        for specimen_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            ttls = _ordered_ttls(specimen_dir)
            if ttls:
                # Later roots (restricted twin) extend an existing entry rather
                # than overwrite — a specimen could in principle straddle both.
                merged = by_specimen.get(specimen_dir.name, ()) + ttls
                by_specimen[specimen_dir.name] = merged

    entries = [
        SpecimenTtls(specimen_id=sid, ttl_files=files)
        for sid, files in sorted(by_specimen.items())
    ]
    logger.info("Discovered TTL metadata for %d specimen(s)", len(entries))
    return entries


def load_graph(paths: Iterable[Path]) -> Graph:
    """
    Parse and merge the given TTL files into a single graph.

    Parameters
    ----------
    paths : Iterable[Path]
        The selected ``*.ttl`` files.  Each is parsed into the same graph, so
        the inspector sees the union of their triples (a specimen and its tests
        share subjects, which merge naturally).

    Returns
    -------
    rdflib.Graph
        The merged graph.  Files that fail to parse are logged and skipped, so
        one malformed file does not blank the whole view.
    """
    graph = Graph()
    for path in paths:
        try:
            graph.parse(path, format="turtle")
        except Exception:  # noqa: BLE001 - surface, but keep the rest loadable
            logger.exception("Failed to parse TTL file %s", path)
    return graph
