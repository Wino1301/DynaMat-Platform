"""
Measured tests — what the consensus reads of each test file, kept per file.

Role
----
Read side of the consensus pipeline.  :class:`MeasuredTestIndex` hands
:class:`~dynamat.ontology.consensus.consensus_runner.ConsensusRunner` the
tests of the elastic and specimen trees as small graphs: each
``dyn:SHPBCompression`` with its bars, shaper, exclusion flags and
measured values (the rise time and the 10 % front speed on the test, the
echo speed the test states on its transmission bar), nothing else.  It
reads a file once and again only when the file changed, because the
consensus runs after every saved test and every test ever saved stays in
the trees.

The shot planner reads the same tests for other facts (launch pressure,
striker), so the predicates kept are the caller's choice; the consensus's
are the default.

Three costs are avoided (measured 2026-12-08 on 650 files, 387 of them
tests; the third 2026-12-10 on 704 files, 422 tests):

- **Parsing whole records.**  A test file is ~1400 triples, of which the
  consensus needs about ten, all in the test's own statement.
  :func:`read_tests` parses that statement alone (16 s -> 4 s for a full
  pass) and falls back to the whole file whenever the layout does not
  guarantee the same answer.
- **Reading unchanged files again.**  A repeated pass only stats the files
  (~0.1 s) and reads the ones whose ``(st_mtime_ns, st_size)`` changed.
- **Reading them again in every process.**  ``dynamat shpb analyze`` is
  a fresh process per test, and its first pass read every file (5.5 s
  with the disk cache warm; 26 s measured cold).  With a cache file
  (``config.CONSENSUS_INDEX_CACHE``) the index keeps each file's facts
  and stamp between sessions, so a fresh process reads only the files
  that changed since.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — the tests kept
- ``dyn:hasPulseRiseTime`` (on the test) / ``dyn:hasEchoSpeed`` (on its
  transmission bar, ``prov:wasGeneratedBy`` the test) — measured values,
  with ``qudt:numericValue`` and ``qudt:standardUncertainty``
- ``dyn:hasMeasuredWaveSpeed`` / ``dyn:hasLubricationCondition`` /
  ``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge`` — an
  elastic test's front speed, whether its joint was greased and its gauges,
  for a bar whose echo is unusable
- ``dyn:hasIncidentBar``, ``dyn:hasTransmissionBar``, ``dyn:hasPulseShaper``
  — links kept for matching a test to a catalog entry
- ``dyn:isExcludedFromEchoSpeedConsensus`` /
  ``dyn:isExcludedFromRiseTimeConsensus`` — the operator's exclusions
- ``dyn:hasMaterial`` — kept when a test file states it itself (normally a
  catalog fact)

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.consensus_runner` — the consumer.
- :mod:`dynamat.mechanical.shpb.planning.history` — reads the launch
  conditions of the same tests.
- :mod:`dynamat.ontology.query.reference_index` — the same refresh rule for
  the delete guards' reverse references.
- :mod:`dynamat.ontology.turtle_text` — ``prefix_map``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF

from dynamat.file_moves import replace_when_free

from ..turtle_text import prefix_map

logger = logging.getLogger(__name__)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
DC = Namespace("http://purl.org/dc/terms/")
PROV = Namespace("http://www.w3.org/ns/prov#")

#: The predicates the consensus reads, followed from each test.
CONSENSUS_PREDICATES = frozenset({
    DYN.hasIncidentBar, DYN.hasTransmissionBar, DYN.hasPulseShaper,
    DYN.hasPulseRiseTime, DYN.hasEchoSpeed, DYN.hasMaterial,
    DYN.hasMeasuredWaveSpeed, DYN.hasLubricationCondition,
    DYN.hasIncidentStrainGauge, DYN.hasTransmissionStrainGauge,
    DYN.isExcludedFromEchoSpeedConsensus, DYN.isExcludedFromRiseTimeConsensus,
    QUDT.numericValue, QUDT.standardUncertainty, DC.source, PROV.wasGeneratedBy,
})

# The cache file's layout; part of its version (_cache_version).
_CACHE_LAYOUT = "1"

# The class name as a word: not dyn:hasSHPBCompressionTest (specimen files).
_TEST_CLASS_RE = re.compile(r"\bSHPBCompression\b")

# A test's own statement in rdflib's layout: the subject at line start, its
# types first, closed by a "." that ends its line before a blank line.
_TEST_STATEMENT_RE = re.compile(
    r"^(?P<subject>[^\s#@]\S*) a [^;]*\bSHPBCompression\b.*?\s\.\n(?=\n|\Z)",
    re.MULTILINE | re.DOTALL,
)

# A test's echo speed, stated on its transmission bar in rdflib's layout:
# the bar at line start with dyn:hasEchoSpeed as its first predicate.
_ECHO_STATEMENT_RE = re.compile(
    r"^(?P<subject>[^\s#@]\S*) \S*\bhasEchoSpeed\b.*?\s\.\n(?=\n|\Z)",
    re.MULTILINE | re.DOTALL,
)
_ECHO_WORD_RE = re.compile(r"\bhasEchoSpeed\b")

# Catalog facts the consensus also reads from a test file that states them:
# they sit in the bar's statement, not the test's.
_CATALOG_FACTS = ("hasMaterial",)

# A read value that is a node described elsewhere (``_:b0``, ``dyn:x``):
# neither an inline [ ... ] nor a literal (records from before the
# QuantityValue pattern, which the consensus does not count).
_VALUE_ELSEWHERE_RE = re.compile(
    r"(?:hasEchoSpeed|hasMeasuredWaveSpeed|hasPulseRiseTime|hasStrikerLaunchPressure)\b"
    r"(?!\s*[\[\"'\d.+-])"
)

# A base IRI the statement may need (``@base`` or SPARQL-style ``BASE``).
_BASE_RE = re.compile(r"^[ \t]*@?(?i:base)[ \t]", re.MULTILINE)


def _graph() -> Graph:
    """An empty graph without rdflib's ~30 default prefixes: none is serialised."""
    return Graph(bind_namespaces="none")


def _cache_version(predicates: frozenset) -> str:
    """What a cache file holds: its layout and the predicates kept.  A change to either discards it."""
    key = "|".join([_CACHE_LAYOUT, *sorted(map(str, predicates))])
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def _test_statements(text: str) -> str | None:
    """
    The tests' own statements of *text* and their echo-speed statements, under its prefixes, as Turtle.

    ``None`` when they might not hold every fact the consensus reads (one
    of :data:`_CATALOG_FACTS` in the file, a measured value described
    elsewhere, a test or a bar described by several statements, a base
    IRI, or a statement not laid out as rdflib does): the caller then
    parses the file.
    """
    if any(name in text for name in _CATALOG_FACTS) or _BASE_RE.search(text):
        return None
    found = list(_TEST_STATEMENT_RE.finditer(text))
    if len(found) != len(_TEST_CLASS_RE.findall(text)):
        return None
    echoes = list(_ECHO_STATEMENT_RE.finditer(text))
    if len(echoes) != len(_ECHO_WORD_RE.findall(text)):
        return None
    found += echoes
    lines = "\n" + text
    for match in found:
        n_statements = sum(lines.count("\n" + match["subject"] + space) for space in " \t\n")
        if n_statements != 1 or _VALUE_ELSEWHERE_RE.search(match.group()):
            return None
    prefixes = (f"@prefix {label}: <{iri}> .\n" for label, iri in prefix_map(text).items())
    return "".join([*prefixes, *(match.group() for match in found)])


def _read_facts(graph: Graph, predicates: frozenset) -> Graph:
    """The triples of *graph* reachable from its tests over *predicates*."""
    facts = _graph()
    for test in graph.subjects(RDF.type, DYN.SHPBCompression):
        facts.add((test, RDF.type, DYN.SHPBCompression))
        pending, seen = [test], {test}
        while pending:
            node = pending.pop()
            for predicate, obj in graph.predicate_objects(node):
                if predicate not in predicates:
                    continue
                facts.add((node, predicate, obj))
                if not isinstance(obj, Literal) and obj not in seen:
                    seen.add(obj)
                    pending.append(obj)
    return facts


def read_tests(path: Path, predicates: frozenset = CONSENSUS_PREDICATES) -> Graph:
    """
    The tests of one TTL file, with only the facts the caller reads.

    Parameters
    ----------
    path : pathlib.Path
        A TTL file of the elastic or specimen trees.
    predicates : frozenset of rdflib.URIRef, optional
        The predicates to keep.  Default: the consensus's.

    Returns
    -------
    rdflib.Graph
        Every ``dyn:SHPBCompression`` of the file and the triples reachable
        from it over *predicates*: the same graph whether the
        tests' statements or the whole file were parsed.  Empty for a file
        without a test (a specimen record).

    Raises
    ------
    Exception
        Whatever reading or parsing the whole file raises.
    """
    text = path.read_text(encoding="utf-8")
    if not _TEST_CLASS_RE.search(text):
        return _graph()
    statements = _test_statements(text)
    if statements is not None:
        try:
            return _read_facts(_graph().parse(data=statements, format="turtle"), predicates)
        except Exception as exc:  # cut inside a multi-line literal or a comment
            logger.debug(f"{path}: test statement not parsed alone ({exc}); parsing the file")
    return _read_facts(_graph().parse(path, format="turtle"), predicates)


class MeasuredTestIndex:
    """
    The measured tests of the data trees, re-read only where files changed.

    Parameters
    ----------
    predicates : frozenset of rdflib.URIRef, optional
        The predicates kept of each test.  Default: the consensus's.
    cache_file : pathlib.Path or None, optional
        Where the facts are kept between sessions; ``None`` (default)
        keeps them in memory only.

    Notes
    -----
    **Refresh rule** (as :class:`~dynamat.ontology.query.ReferenceIndex`):
    every call stats the files, reads those that are new or whose
    ``(st_mtime_ns, st_size)`` changed, and forgets those that vanished.
    Nothing depends on a writer announcing its change, so a sync pull or
    a hand edit is picked up.

    The kept graphs hold what the files say and nothing of the ontology
    graph or of a particular catalog entry, so one index serves every
    runner, property and target.

    A file that cannot be read is logged at DEBUG and kept as empty until
    its stamp changes.

    **Across sessions**: with a *cache_file* the index starts from the
    facts and stamps it holds and writes them back after a pass that read
    or forgot a file, so a fresh process reads only the files that
    changed since (``dynamat shpb analyze`` is one process per test).  The
    file is JSON, one entry per test file: its stamp and its facts as
    N-Triples.  A file written for other *predicates* or that cannot be
    read is ignored (DEBUG) and replaced at the next write; the write goes
    through a temporary file, so a concurrent reader never sees half of one.
    """

    def __init__(
        self, predicates: frozenset = CONSENSUS_PREDICATES, cache_file: Path | None = None,
    ) -> None:
        self._predicates = predicates
        self._files: dict[Path, tuple[tuple[int, int], Graph]] = {}
        self._lock = threading.Lock()
        self._cache_file = Path(cache_file) if cache_file is not None else None
        self._cache_loaded = False

    def tests(self, roots: Iterable[Path]) -> list[Graph]:
        """
        One graph (:func:`read_tests`) per file with a test under *roots*.

        See :meth:`files`, which also says which file each came from.
        """
        return list(self.files(roots).values())

    def files(self, roots: Iterable[Path]) -> dict[Path, Graph]:
        """
        The files with a test under *roots*, each with its graph.

        Parameters
        ----------
        roots : Iterable of pathlib.Path
            Trees laid out as ``<root>/<record folder>/*.ttl``.  A missing
            root contributes nothing.

        Returns
        -------
        dict of pathlib.Path to rdflib.Graph
            In root, then folder order.  The graphs are shared: callers
            must not modify them.
        """
        start = time.perf_counter()
        roots = [Path(root) for root in roots]
        seen: dict[Path, Graph] = {}
        n_read = 0
        with self._lock:
            self._load_cache()
            n_known = len(self._files)
            for root in roots:
                if not root.exists():
                    continue
                for folder in sorted(root.iterdir()):
                    if not folder.is_dir():
                        continue
                    for path in folder.glob("*.ttl"):
                        graph, was_read = self._current(path)
                        n_read += was_read
                        if graph is not None:
                            seen[path] = graph
            for path in [p for p in self._files if p not in seen and p.parent.parent in roots]:
                del self._files[path]
            if n_read or len(self._files) != n_known:
                self._save_cache()
        logger.debug(
            f"MeasuredTestIndex: {len(seen)} files, {n_read} read "
            f"in {time.perf_counter() - start:.3f}s"
        )
        return {path: graph for path, graph in seen.items() if len(graph)}

    def _current(self, path: Path) -> tuple[Graph | None, bool]:
        """*path*'s graph as the file is now, and whether it was read; ``None`` when it vanished."""
        try:
            # Before the read: a file rewritten meanwhile is read again next time.
            st = path.stat()
        except OSError as exc:
            logger.debug(f"MeasuredTestIndex: cannot stat {path}: {exc}")
            return None, False
        stamp = (st.st_mtime_ns, st.st_size)
        known = self._files.get(path)
        if known is not None and known[0] == stamp:
            return known[1], False
        try:
            graph = read_tests(path, self._predicates)
        except Exception as exc:
            logger.debug(f"Skipping {path}: {exc}")
            graph = _graph()
        self._files[path] = (stamp, graph)
        return graph, True

    def _load_cache(self) -> None:
        """Start from the cache file's facts, once (no file, or another version: nothing)."""
        if self._cache_loaded or self._cache_file is None:
            return
        self._cache_loaded = True
        try:
            stored = json.loads(self._cache_file.read_text(encoding="utf-8"))
            if stored.get("version") != _cache_version(self._predicates):
                logger.debug(f"MeasuredTestIndex: {self._cache_file} is for other facts; not used")
                return
            for path, (mtime_ns, size, ntriples) in stored["files"].items():
                graph = _graph()
                if ntriples:
                    graph.parse(data=ntriples, format="nt")
                self._files.setdefault(Path(path), ((mtime_ns, size), graph))
        except FileNotFoundError:
            return
        except Exception as exc:  # unreadable or malformed: the files are read instead
            logger.debug(f"MeasuredTestIndex: cache {self._cache_file} not used: {exc}")

    def _save_cache(self) -> None:
        """Write every known file's stamp and facts to the cache file (atomically)."""
        if self._cache_file is None:
            return
        files = {str(path): [stamp[0], stamp[1], graph.serialize(format="nt") if len(graph) else ""]
                 for path, (stamp, graph) in self._files.items()}
        tmp = None
        try:
            self._cache_file.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._cache_file.parent, prefix=".consensus_tests.", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"version": _cache_version(self._predicates), "files": files}, handle)
            replace_when_free(tmp, self._cache_file)
            tmp = None
        except OSError as exc:  # the cache only saves time: never fail a consensus over it
            logger.debug(f"MeasuredTestIndex: cache {self._cache_file} not written: {exc}")
        finally:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
