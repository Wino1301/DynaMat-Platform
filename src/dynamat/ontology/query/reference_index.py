"""
Reverse-reference index over TTL trees, refreshed by file modification time.

Role
----
Answers *who points at this URI?* for a small fixed set of linking
predicates without re-parsing a data tree on every question.  The index
records, per ``*.ttl`` file under its roots, the file's
``(st_mtime_ns, st_size)`` stamp and the indexed triples it holds, plus
a reverse map from each object URI to the subjects (and files) that
reference it.  Every lookup first calls :meth:`ReferenceIndex.refresh`,
which re-stats the roots and re-parses only files that are new or whose
stamp changed, and drops the records of files that vanished.  A lookup
therefore always reflects what is on disk, whoever wrote it: GUI
writers, headless producers that never signal the
:class:`~dynamat.ontology.manager.OntologyManager` (the PINN ensemble
runner, the classical-fit writer), and a data-repo pull from the Gitea
hub, which writes files with no writer at all.  An unchanged tree costs
one stat pass.

The delete guards in :mod:`.reference_check` are the consumers;
:meth:`OntologyManager.get_reference_index` owns one shared index per
root set.

Ontology Terms
--------------
- ``prov:wasInformedBy`` — calibration activity → the SHPB tests it rests
  on, and the analyses that made the files it read.
- ``prov:used`` — calibration activity → those files, and in a run written
  before 2026-12-19 the tests themselves; ``ModelGenerationActivity`` →
  the design it consumed.
- ``prov:hadMember`` — ensemble parameter card → its single-seed member
  cards.
- ``dyn:usedDesign`` — manufacturing / FEA model instance → the
  ``dyn:LatticeDesign`` / ``dyn:MonolithicDesign`` it was built from.

These four are the default indexed predicates
(:data:`DEFAULT_PREDICATES`); a caller may index others.

Related Modules
---------------
- :mod:`dynamat.ontology.query.reference_check` — the delete guards,
  which look referrers up through this index.
- :mod:`dynamat.ontology.manager` — :meth:`OntologyManager.get_reference_index`,
  the shared registry keyed by resolved root tuple.
- :mod:`dynamat.ontology.query.instance_query_builder` — the other
  disk-backed index; it is refreshed by the writer-driven
  ``disk_reload_count`` instead, which this module deliberately does not
  rely on (see :class:`ReferenceIndex` Notes).
"""
from __future__ import annotations

import fnmatch
import logging
import os
import stat
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rdflib import Graph, URIRef

logger = logging.getLogger(__name__)

PROV = "http://www.w3.org/ns/prov#"
DYN = "https://dynamat.utep.edu/ontology#"
PROV_USED = URIRef(f"{PROV}used")
PROV_WAS_INFORMED_BY = URIRef(f"{PROV}wasInformedBy")
PROV_HAD_MEMBER = URIRef(f"{PROV}hadMember")
DYN_USED_DESIGN = URIRef(f"{DYN}usedDesign")

#: Predicates indexed when the caller names none, mapped to the prefixed
#: label reported on :attr:`Referrer.predicate`.
DEFAULT_PREDICATES: Mapping[URIRef, str] = {
    PROV_USED: "prov:used",
    PROV_WAS_INFORMED_BY: "prov:wasInformedBy",
    PROV_HAD_MEMBER: "prov:hadMember",
    DYN_USED_DESIGN: "dyn:usedDesign",
}

# Files indexed under each root (recursive); matched with ``fnmatch``,
# so case-insensitively on Windows, as ``Path.rglob`` would.
_TTL_GLOB = "*.ttl"


def _ttl_files(root: Path) -> Iterator[Path]:
    """
    Yield every ``*.ttl`` file under *root*, recursively.

    Same file set as ``root.rglob("*.ttl")`` but walked with
    :func:`os.scandir`, which halves the listing cost on the real data
    tree (~0.55 s to ~0.28 s over the ~650-file specimen + batch roots,
    whose folders are dominated by CSV data files).  Symlinked
    directories are not followed.  A missing or unreadable directory
    yields nothing (logged at DEBUG).

    Parameters
    ----------
    root : pathlib.Path
        Directory to walk.

    Yields
    ------
    pathlib.Path
        Each matching file path, below *root*.
    """
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError as e:
            logger.debug(f"ReferenceIndex: cannot list {directory}: {e}")
            continue
        for entry in entries:
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                stack.append(Path(entry.path))
            elif fnmatch.fnmatch(entry.name, _TTL_GLOB):
                yield Path(entry.path)


@dataclass(frozen=True)
class Referrer:
    """One artefact that references a to-be-deleted URI.

    Attributes
    ----------
    referrer_uri : str
        Subject that holds the dangling-if-deleted link (e.g. the
        calibration activity or the ensemble parameter card).
    file : pathlib.Path
        TTL file the reference was found in — surfaced to the user so
        they know which run to remove first.
    predicate : str
        The linking predicate's prefixed label (``prov:used`` /
        ``prov:wasInformedBy`` / ``prov:hadMember`` / ``dyn:usedDesign``).
    target_uri : str
        The referenced URI that blocks the delete.
    """

    referrer_uri: str
    file: Path
    predicate: str
    target_uri: str


@dataclass(frozen=True)
class RefreshSummary:
    """What one :meth:`ReferenceIndex.refresh` pass did.

    Attributes
    ----------
    files_seen : int
        ``*.ttl`` files found under the roots.
    files_parsed : int
        Files parsed this pass (new or changed stamp), failures included.
    files_dropped : int
        Records dropped because their file no longer exists.
    parse_failures : int
        Files among ``files_parsed`` that failed to parse.
    elapsed_s : float
        Wall-clock duration of the pass, in seconds.
    """

    files_seen: int
    files_parsed: int
    files_dropped: int
    parse_failures: int
    elapsed_s: float


@dataclass(frozen=True)
class _FileRecord:
    """Stamp and indexed triples of one TTL file (empty when unparseable)."""

    stamp: tuple[int, int]
    triples: tuple[tuple[URIRef, URIRef, URIRef], ...]


class ReferenceIndex:
    """
    Reverse-reference index over the ``*.ttl`` files under a set of roots.

    Parameters
    ----------
    roots : Sequence of pathlib.Path
        Directories to watch, searched recursively.  Missing roots are
        tolerated: they contribute nothing until they appear.
    predicates : Mapping of rdflib.URIRef to str, optional
        Predicates to index, each mapped to the label reported on
        :attr:`Referrer.predicate`.  Defaults to
        :data:`DEFAULT_PREDICATES`.

    Attributes
    ----------
    roots : tuple of pathlib.Path
        The watched roots, in the order given.

    Notes
    -----
    **Refresh rule.**  A file is re-parsed when its
    ``(st_mtime_ns, st_size)`` stamp differs from the recorded one; a
    file that no longer exists loses its links.  Correctness does not
    depend on any writer cooperating.  The residual blind spot is a
    rewrite that keeps both the byte size and the modification time —
    only possible on a filesystem with coarse timestamps (FAT, some
    network shares) or when a tool restores the old mtime.

    **Why not ``disk_reload_count``.**  :class:`OntologyManager` exposes
    a counter that GUI writers bump, and the instance index trusts it.
    This index ignores it: the headless calibration producers never bump
    it and a sync pull has no writer to bump it, so using it even as an
    early-out that skips the stat pass would serve stale answers after
    exactly the events a delete guard must see.  The stat pass is the
    authoritative check and is cheap next to parsing: on the real data
    repo about 0.1 s for the 188 calibration files and 0.3 s for the
    ~650 specimen + batch files, against 1.4 s and 9-44 s (warm / cold
    disk cache) to parse them.

    **Unparseable files** are logged at WARNING once and recorded with
    their stamp and no triples, so they are not re-parsed on every call;
    they are retried when their stamp changes.

    **Thread safety.**  :meth:`refresh` and the lookup that follows it
    run under one :class:`threading.Lock`.  Today every guard runs on the
    GUI thread, so the lock is cheap insurance against a future
    background caller rather than a response to a known race.

    Only URI objects are indexed; a literal object can never be a delete
    target.  Records do not depend on the ontology graph or the
    namespace registry, so :meth:`OntologyManager.reload_ontology` has
    no reason to drop the index.
    """

    def __init__(
        self,
        roots: Sequence[Path],
        predicates: Mapping[URIRef, str] | None = None,
    ):
        self.roots: tuple[Path, ...] = tuple(Path(r) for r in roots)
        self._labels: dict[URIRef, str] = dict(
            DEFAULT_PREDICATES if predicates is None else predicates
        )
        self._files: dict[Path, _FileRecord] = {}
        # (predicate, object) -> {(subject, file)}; kept in step with
        # ``_files`` by ``_link`` / ``_unlink``.
        self._reverse: dict[tuple[URIRef, URIRef], set[tuple[URIRef, Path]]] = {}
        self._lock = threading.Lock()

    @property
    def predicates(self) -> tuple[URIRef, ...]:
        """The indexed predicate URIs."""
        return tuple(self._labels)

    def refresh(self) -> RefreshSummary:
        """
        Bring the index in line with the files currently on disk.

        Stats every ``*.ttl`` under :attr:`roots`, parses those that are
        new or whose ``(st_mtime_ns, st_size)`` changed, and drops the
        records of files that vanished.

        Returns
        -------
        RefreshSummary
            Counts and elapsed time for this pass; logged at DEBUG.
        """
        with self._lock:
            summary = self._refresh_locked()
        logger.debug(
            f"ReferenceIndex refresh: {summary.files_seen} seen, "
            f"{summary.files_parsed} parsed ({summary.parse_failures} failed), "
            f"{summary.files_dropped} dropped in {summary.elapsed_s:.3f}s"
        )
        return summary

    def referrers(
        self, predicate: URIRef, targets: Iterable[URIRef | str],
    ) -> list[Referrer]:
        """
        Return every ``?s <predicate> ?o`` on disk with ``?o`` in *targets*.

        Refreshes first, so the answer reflects the files as they are now.

        Parameters
        ----------
        predicate : rdflib.URIRef
            One of the indexed predicates.
        targets : Iterable of rdflib.URIRef or str
            Full target URIs (callers resolve prefixed forms first).

        Returns
        -------
        list of Referrer
            One entry per (subject, file, target) triple, sorted by file
            then referrer then target.  Empty when *targets* is empty —
            that case returns before the disk is touched.

        Raises
        ------
        KeyError
            If *predicate* is not indexed.
        """
        predicate = URIRef(predicate)
        label = self._labels[predicate]
        wanted = {URIRef(str(t)) for t in targets if t}
        if not wanted:
            return []
        with self._lock:
            self._refresh_locked()
            found = [
                Referrer(
                    referrer_uri=str(subject),
                    file=path,
                    predicate=label,
                    target_uri=str(target),
                )
                for target in wanted
                for subject, path in self._reverse.get((predicate, target), ())
            ]
        found.sort(key=lambda r: (str(r.file), r.referrer_uri, r.target_uri))
        return found

    # ------------------------------------------------------------------
    # internals (caller holds ``_lock``)
    # ------------------------------------------------------------------

    def _refresh_locked(self) -> RefreshSummary:
        """Refresh body; see :meth:`refresh`."""
        start = time.perf_counter()
        seen: set[Path] = set()
        parsed = failures = 0
        for root in self.roots:
            for path in _ttl_files(root):
                if path in seen:
                    continue  # overlapping roots
                try:
                    st = path.stat()
                except OSError as e:
                    # Vanished between listing and stat; the drop pass
                    # below removes any stale record.
                    logger.debug(f"ReferenceIndex: cannot stat {path}: {e}")
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                seen.add(path)
                stamp = (st.st_mtime_ns, st.st_size)
                old = self._files.get(path)
                if old is not None and old.stamp == stamp:
                    continue
                if old is not None:
                    self._unlink(path, old)
                record = self._parse(path, stamp)
                parsed += 1
                if record is None:
                    failures += 1
                    record = _FileRecord(stamp=stamp, triples=())
                self._files[path] = record
                self._link(path, record)

        vanished = [p for p in self._files if p not in seen]
        for path in vanished:
            self._unlink(path, self._files.pop(path))

        return RefreshSummary(
            files_seen=len(seen),
            files_parsed=parsed,
            files_dropped=len(vanished),
            parse_failures=failures,
            elapsed_s=time.perf_counter() - start,
        )

    def _parse(self, path: Path, stamp: tuple[int, int]) -> _FileRecord | None:
        """Parse *path* and keep its indexed triples; ``None`` on failure."""
        graph = Graph()
        try:
            graph.parse(path, format="turtle")
        except Exception as e:
            logger.warning(f"ReferenceIndex: could not parse {path}: {e}")
            return None
        triples = tuple(
            (subject, predicate, obj)
            for predicate in self._labels
            for subject, obj in graph.subject_objects(predicate)
            if isinstance(obj, URIRef)
        )
        return _FileRecord(stamp=stamp, triples=triples)

    def _link(self, path: Path, record: _FileRecord) -> None:
        """Add *record*'s triples to the reverse map."""
        for subject, predicate, obj in record.triples:
            self._reverse.setdefault((predicate, obj), set()).add((subject, path))

    def _unlink(self, path: Path, record: _FileRecord) -> None:
        """Remove *record*'s triples from the reverse map."""
        for subject, predicate, obj in record.triples:
            holders = self._reverse.get((predicate, obj))
            if holders is None:
                continue
            holders.discard((subject, path))
            if not holders:
                del self._reverse[(predicate, obj)]
