"""
Measured tests — what the consensus reads of each test file, kept per file.

Role
----
Read side of the consensus pipeline.  :class:`MeasuredTestIndex` hands
:class:`~dynamat.ontology.consensus.consensus_runner.ConsensusRunner` the
tests of the elastic and specimen trees as small graphs: each
``dyn:SHPBCompression`` with its bar, shaper, gauges and measured values,
nothing else.  It reads a file once and again only when the file changed,
because the consensus runs after every saved test and every test ever
saved stays in the trees.

The shot planner reads the same tests for other facts (launch pressure,
striker), so the predicates kept are the caller's choice; the consensus's
are the default.

Two costs are avoided (measured 2026-12-08 on 650 files, 387 of them tests):

- **Parsing whole records.**  A test file is ~1400 triples, of which the
  consensus needs about ten, all in the test's own statement.
  :func:`read_tests` parses that statement alone (16 s -> 4 s for a full
  pass) and falls back to the whole file whenever the layout does not
  guarantee the same answer.
- **Reading unchanged files again.**  A repeated pass only stats the files
  (~0.1 s) and reads the ones whose ``(st_mtime_ns, st_size)`` changed.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — the tests kept
- ``dyn:hasMeasuredWaveSpeed`` / ``dyn:hasPulseRiseTime`` — measured values,
  with ``qudt:numericValue`` and ``qudt:standardUncertainty``
- ``dyn:hasIncidentBar``, ``dyn:hasPulseShaper``,
  ``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge`` — links
  kept for matching a test to a catalog entry
- ``dyn:hasMaterial``, ``dyn:hasDistanceFromSpecimen`` (``dc:source``) — kept
  when a test file states them itself (normally catalog facts)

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

import logging
import re
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF

from ..turtle_text import prefix_map

logger = logging.getLogger(__name__)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
DC = Namespace("http://purl.org/dc/terms/")

#: The predicates the consensus reads, followed from each test.
CONSENSUS_PREDICATES = frozenset({
    DYN.hasIncidentBar, DYN.hasPulseShaper,
    DYN.hasIncidentStrainGauge, DYN.hasTransmissionStrainGauge,
    DYN.hasMeasuredWaveSpeed, DYN.hasPulseRiseTime,
    DYN.hasMaterial, DYN.hasDistanceFromSpecimen,
    QUDT.numericValue, QUDT.standardUncertainty, DC.source,
})

# The class name as a word: not dyn:hasSHPBCompressionTest (specimen files).
_TEST_CLASS_RE = re.compile(r"\bSHPBCompression\b")

# A test's own statement in rdflib's layout: the subject at line start, its
# types first, closed by a "." that ends its line before a blank line.
_TEST_STATEMENT_RE = re.compile(
    r"^(?P<subject>[^\s#@]\S*) a [^;]*\bSHPBCompression\b.*?\s\.\n(?=\n|\Z)",
    re.MULTILINE | re.DOTALL,
)

# Catalog facts the consensus also reads from a test file that states them:
# they sit in the bar's or gauge's statement, not the test's.
_CATALOG_FACTS = ("hasMaterial", "hasDistanceFromSpecimen")

# A read value that is a node described elsewhere (``_:b0``, ``dyn:x``):
# neither an inline [ ... ] nor a literal (records from before the
# QuantityValue pattern, which the consensus does not count).
_VALUE_ELSEWHERE_RE = re.compile(
    r"(?:hasMeasuredWaveSpeed|hasPulseRiseTime|hasStrikerLaunchPressure)\b"
    r"(?!\s*[\[\"'\d.+-])"
)

# A base IRI the statement may need (``@base`` or SPARQL-style ``BASE``).
_BASE_RE = re.compile(r"^[ \t]*@?(?i:base)[ \t]", re.MULTILINE)


def _graph() -> Graph:
    """An empty graph without rdflib's ~30 default prefixes: none is serialised."""
    return Graph(bind_namespaces="none")


def _test_statements(text: str) -> str | None:
    """
    The tests' own statements of *text* under its prefixes, as Turtle.

    ``None`` when they might not hold every fact the consensus reads (one
    of :data:`_CATALOG_FACTS` in the file, a measured value described
    elsewhere, a test described by several statements, a base IRI, or a
    test not laid out as rdflib does): the caller then parses the file.
    """
    if any(name in text for name in _CATALOG_FACTS) or _BASE_RE.search(text):
        return None
    found = list(_TEST_STATEMENT_RE.finditer(text))
    if len(found) != len(_TEST_CLASS_RE.findall(text)):
        return None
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
    """

    def __init__(self, predicates: frozenset = CONSENSUS_PREDICATES) -> None:
        self._predicates = predicates
        self._files: dict[Path, tuple[tuple[int, int], Graph]] = {}
        self._lock = threading.Lock()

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
