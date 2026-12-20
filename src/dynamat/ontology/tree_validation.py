"""SHACL validation of a data tree on disk, with per-file attribution.

Role
----
Runs the ontology's SHACL shapes over every record (``*.ttl``) under one or
more roots and reports each result against the file(s) it came from.
This is the engine behind ``dynamat --validate``; until it existed, the
shapes only ran on a GUI save or a wizard export, never over the stored
tree.

The pass is cross-file aware, which a per-file run is not:

1. Every file is parsed into its own graph, so a parse failure is
   isolated and reported, never fatal.
2. Files are grouped into **record chunks**: one specimen folder
   (``specimens/<ID>/`` with its test and simulation sub-folders), one
   material's calibration runs (``calibration/<material>/``), one batch,
   one elastic test; flat folders such as ``individuals/`` form one
   chunk each. A chunk is the unit a GUI save or wizard export writes,
   which is the unit the shapes were written against.
3. Each chunk is validated once by
   :class:`~dynamat.ontology.input_contract.InputContract` (selective
   ``rdfs:subClassOf`` closure, ``inference='none'``, results scoped to
   the chunk's own subjects: its blank nodes and the IRIs it types,
   :func:`~dynamat.ontology.input_contract.record_subjects`; a test's
   ``dyn:hasEchoSpeed`` statement about its transmission bar leaves the
   bar to the catalog chunk), after
   :func:`~dynamat.ontology.input_contract.augment_with_external_types`
   has added ``rdf:type`` stubs for every URI the chunk references but
   does not define, looked up in the ontology graph (catalog
   individuals) and in a tree-wide ``rdf:type`` index (records in other
   chunks). A calibration card's ``prov:wasGeneratedBy`` activity in a
   sibling file, or its ``dyn:forMaterial`` material in the lab
   catalog, therefore resolves. ``tools/validate_ttl.py`` (the GUI
   save gate on one file) resolves the catalog material but not the
   sibling-file activity, and reports that one as a false ``sh:class``
   violation.

Why chunks rather than one merged graph: some shapes carry SPARQL
constraints that compare a node against every other node in the graph.
``dyn:EquipmentSamplingIntervalConstraint`` flags two data series
measured by the same equipment with different sampling intervals; over
the merged tree it compares series of *different tests* that share a
bar or oscilloscope (452 false violations on the 2026-09-29 tree).
Chunked, it sees one record at a time, as it does on a save; on that
tree the chunked and merged passes otherwise agree result for result.

Speed: pyshacl hands rdflib the same SPARQL text once per focus node,
and rdflib parses it every time; on the 854-file tree that parsing was
about 80 % of a 5-minute pass. For the duration of the pass
:func:`_sparql_prepared_query_cache` memoises the parsed and translated
query per (text, base, prefixes), which rdflib supports (a prepared
query is reusable with different initial bindings); the pass then takes
about a minute and a half (95 s on that tree: 20 s parsing, 75 s SHACL).
The cache is scoped to the call and removed on exit.

Attribution: a URI focus node maps to the files of its chunk where it
is a subject, narrowed to the files that hold the offending predicate
(or, failing that, its ``rdf:type`` triple) when several files state
it, e.g. a specimen that test files back-link. A blank-node focus node
(a ``qudt:QuantityValue`` or a ``dyn:BoundsQuantityValue`` corridor)
maps exactly to the file it was parsed from, since rdflib gives every
parsed blank node a fresh identifier; its display label names the
property and URI subject it hangs under. A result that maps to no
scanned file is kept in an ``unattributed`` bucket, never dropped.

Records saved at an earlier stage: a writer may save a record that is
complete only up to an earlier stage (an SHPB test's setup record,
written from the lab log before the analysis), validated at write time
against a stage shape instead of the full one
(:mod:`dynamat.ontology.record_stages`).  This pass never activates a
stage shape, so the full shapes still report such a record; each file
holding one is also labelled with its stage
(:attr:`FileValidationResult.stage`), so a setup-only record reads as
"analysis pending" rather than as a broken writer.

Logic lives here; printing lives in :mod:`dynamat.cli`.

Ontology Terms
--------------
- ``sh:Violation``, ``sh:Warning``, ``sh:Info`` — severities reported
  per file; only ``sh:Violation`` (and parse failures) fail the pass
- ``dyn:BoundsQuantityValue`` — corridor blank node a class-targeted
  shape (``dyn:BoundsQuantityValueShape``) reaches; attributed to the
  file it was parsed from
- ``qudt:QuantityValue`` — point-value blank node, attributed likewise
- ``dyn:EquipmentSamplingIntervalConstraint`` — the whole-graph SPARQL
  constraint that motivates per-record chunks
- ``rdf:type`` — tree-wide index for cross-chunk ``sh:class``
  resolution, and the tie-break for multi-file subjects
- ``dyn:replacesShape`` — marks a stage shape; a record that stopped at
  one (``dyn:SHPBCompressionSetupShape``) is labelled incomplete

Related Modules
---------------
- :mod:`dynamat.ontology.input_contract` — the SHACL engine this
  module drives
- :mod:`dynamat.ontology.record_stages` — which records stopped at an
  earlier stage
- :mod:`dynamat.ontology.kept_analyses` — the walk, which leaves out the
  copies kept for saved runs
- :mod:`dynamat.ontology.manager` — supplies the ontology graph (shapes,
  classes, catalog individuals) and its prefix bindings
- :mod:`dynamat.config` — the record-collection folder names
  (``Config.SPECIMENS_DIR`` and siblings) that define chunks and the
  per-material grouping
- :mod:`dynamat.cli` — ``--validate`` resolves the default roots
  (``Config.USER_DATA_DIR`` plus ``Config.RESTRICTED_DATA_DIR``) and
  prints :func:`format_report`
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state._export_validation`
  — the same merged-graph pattern, scoped to one calibration export

Public API
----------
- :func:`validate_data_tree`
- :func:`format_report`
- :class:`TreeValidationReport`
- :class:`FileValidationResult`
- :class:`GroupSummary`
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import BNode, Graph, URIRef
from rdflib.graph import ReadOnlyGraphAggregate
from rdflib.namespace import RDF
from rdflib.namespace import NamespaceManager as RDFNamespaceManager

from dynamat.config import Config
from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.input_contract import (
    InputContract,
    ValidationViolation,
    augment_with_external_types,
    record_subjects,
)
from dynamat.ontology.kept_analyses import record_files
from dynamat.ontology.record_stages import incomplete_records, stage_label

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

# Glob for the files a folder root contributes; a file root is taken as-is.
_TTL_GLOB = "*.ttl"

# Folders whose immediate sub-folders are records (one chunk each); a file
# directly inside one belongs to a chunk for the whole folder.
_RECORD_COLLECTIONS = frozenset(
    p.name for p in (
        Config.SPECIMENS_DIR,
        Config.CALIBRATION_DIR,
        Config.BATCHES_DIR,
        Config.ELASTIC_DIR,
        Config.LATTICE_DESIGNS_DIR,
    )
)

# Collection whose record folders are grouped by material code.
_SPECIMEN_COLLECTION = Config.SPECIMENS_DIR.name

# Specimen folder name, DYNML-{MaterialCode}-{Number}; the code may hold hyphens.
_SPECIMEN_FOLDER_RE = re.compile(r"^DYNML-(?P<code>.+)-(?P<number>\d+)$")

# Print order within a file: blocking results first.
_SEVERITY_RANK = {"Violation": 0, "Warning": 1, "Info": 2}

# Focus nodes printed for a collapsed message before "and N more".
_FOCUS_SAMPLE = 3

# Guard for the blank-node walk-up; real nesting is one or two levels.
_MAX_BNODE_DEPTH = 16

# Label for files that sit directly in a root.
_ROOT_GROUP = "(root)"


# ----------------------------------------------------------------------
# Report types
# ----------------------------------------------------------------------


@dataclass
class FileValidationResult:
    """
    SHACL results attributed to one scanned TTL file.

    Attributes
    ----------
    path : pathlib.Path
        The file, as found under its root.
    root : pathlib.Path
        The root it was collected from (the file itself for a file root).
    parse_error : str or None
        Parser message when the file could not be read as Turtle. Such a
        file contributes no triples and counts as a failure.
    violations : list of ValidationViolation
        Every SHACL result attributed to this file, all severities.
    stage : str or None
        Label of the stage shape a record in this file stopped at (an
        SHPB setup record: ``"SHPB test setup stage"``), or ``None``.
        Informational: the full shapes still apply, so such a record
        keeps its violations.
    """

    path: Path
    root: Path
    parse_error: str | None = None
    violations: list[ValidationViolation] = field(default_factory=list)
    stage: str | None = None

    @property
    def relative_path(self) -> Path:
        """``path`` relative to ``root`` (the file name for a file root)."""
        if self.path == self.root:
            return Path(self.path.name)
        return self.path.relative_to(self.root)

    @property
    def errors(self) -> list[ValidationViolation]:
        """Results with ``sh:Violation`` severity."""
        return [v for v in self.violations if v.severity == "Violation"]

    @property
    def warnings(self) -> list[ValidationViolation]:
        """Results with ``sh:Warning`` severity."""
        return [v for v in self.violations if v.severity == "Warning"]

    @property
    def infos(self) -> list[ValidationViolation]:
        """Results with ``sh:Info`` severity."""
        return [v for v in self.violations if v.severity == "Info"]

    @property
    def failed(self) -> bool:
        """``True`` when the file did not parse or holds a violation."""
        return self.parse_error is not None or bool(self.errors)


@dataclass
class GroupSummary:
    """
    Violation tally for one triage group of files.

    Attributes
    ----------
    kind : str
        ``"folder"`` (top-level folder under a root) or ``"material"``
        (specimen folders sharing a material code).
    label : str
        Folder name, or the material code parsed from
        ``DYNML-{MaterialCode}-{Number}`` (the folder name itself when it
        does not match).
    files : int
        Files in the group.
    files_with_violations : int
        Files that failed to parse or hold a violation.
    violations : int
        ``sh:Violation`` results, each counted once within the group.
    warnings : int
        ``sh:Warning`` results, each counted once within the group.
    top_messages : list of tuple of (str, int)
        Violation messages with their counts, most frequent first.
    """

    kind: str
    label: str
    files: int = 0
    files_with_violations: int = 0
    violations: int = 0
    warnings: int = 0
    top_messages: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class TreeValidationReport:
    """
    Outcome of :func:`validate_data_tree`.

    Totals count each SHACL result once, even when it is listed under
    several files (a subject stated in more than one file).

    Attributes
    ----------
    roots : list of pathlib.Path
        The roots scanned, in the order given.
    files : list of FileValidationResult
        One entry per scanned file, sorted by root then relative path.
    results : list of ValidationViolation
        Every in-scope SHACL result, all severities.
    unattributed : list of ValidationViolation
        Results whose focus node maps to no scanned file.
    labels : dict of str to str
        Display form (prefixed name; blank nodes with their parent
        property and subject) for focus nodes and paths.
    allow_warnings : bool
        Whether warnings were allowed; when ``False`` they also fail
        :attr:`conforms`.
    chunk_count : int
        Number of record chunks validated (one pyshacl pass each).
    parse_seconds, validate_seconds : float
        Wall-clock split between reading the files and the SHACL passes.
    """

    roots: list[Path]
    files: list[FileValidationResult] = field(default_factory=list)
    results: list[ValidationViolation] = field(default_factory=list)
    unattributed: list[ValidationViolation] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)
    allow_warnings: bool = True
    chunk_count: int = 0
    parse_seconds: float = 0.0
    validate_seconds: float = 0.0

    @property
    def elapsed_seconds(self) -> float:
        """Total wall-clock time of the pass."""
        return self.parse_seconds + self.validate_seconds

    @property
    def files_scanned(self) -> int:
        """Number of TTL files found under the roots."""
        return len(self.files)

    @property
    def parse_errors(self) -> list[FileValidationResult]:
        """Files that failed to parse."""
        return [f for f in self.files if f.parse_error is not None]

    @property
    def files_with_violations(self) -> list[FileValidationResult]:
        """Files that failed to parse or hold at least one violation."""
        return [f for f in self.files if f.failed]

    @property
    def incomplete_files(self) -> list[FileValidationResult]:
        """Files holding a record saved at an earlier stage (see :attr:`FileValidationResult.stage`)."""
        return [f for f in self.files if f.stage is not None]

    @property
    def violation_count(self) -> int:
        """``sh:Violation`` results (each counted once)."""
        return sum(1 for v in self.results if v.severity == "Violation")

    @property
    def warning_count(self) -> int:
        """``sh:Warning`` results (each counted once)."""
        return sum(1 for v in self.results if v.severity == "Warning")

    @property
    def info_count(self) -> int:
        """``sh:Info`` results (each counted once)."""
        return sum(1 for v in self.results if v.severity == "Info")

    @property
    def conforms(self) -> bool:
        """``True`` when no violation and no parse failure (and no
        warning, if warnings were not allowed)."""
        if self.violation_count or self.parse_errors:
            return False
        return self.allow_warnings or not self.warning_count

    def group_summary(self) -> list[GroupSummary]:
        """
        Tally files and results per top-level folder and per material.

        Returns
        -------
        list of GroupSummary
            Folder groups (the first path component under each root,
            prefixed with the root's name when more than one root was
            scanned), then material groups (specimen folders by material
            code); each block sorted by violation count, descending,
            then label.
        """
        multi_root = len(self.roots) > 1
        folders: dict[str, list[FileValidationResult]] = {}
        materials: dict[str, list[FileValidationResult]] = {}
        for entry in self.files:
            folders.setdefault(_folder_group(entry, multi_root), []).append(entry)
            code = _material_group(entry.path)
            if code is not None:
                materials.setdefault(code, []).append(entry)
        return _tally("folder", folders) + _tally("material", materials)


# ----------------------------------------------------------------------
# Grouping + collection helpers
# ----------------------------------------------------------------------


def _tally(kind: str, groups: dict[str, list[FileValidationResult]]) -> list[GroupSummary]:
    """One :class:`GroupSummary` per group, most violations first."""
    out: list[GroupSummary] = []
    for label, entries in groups.items():
        errors = _unique(v for e in entries for v in e.errors)
        warnings = _unique(v for e in entries for v in e.warnings)
        out.append(GroupSummary(
            kind=kind,
            label=label,
            files=len(entries),
            files_with_violations=sum(1 for e in entries if e.failed),
            violations=len(errors),
            warnings=len(warnings),
            top_messages=Counter(v.message for v in errors).most_common(),
        ))
    out.sort(key=lambda g: (-g.violations, -g.files_with_violations, g.label))
    return out


def _unique(violations: Iterable[ValidationViolation]) -> list[ValidationViolation]:
    """De-duplicate by identity (a result listed under two files counts once)."""
    seen: set[int] = set()
    out: list[ValidationViolation] = []
    for v in violations:
        if id(v) not in seen:
            seen.add(id(v))
            out.append(v)
    return out


def _folder_group(entry: FileValidationResult, multi_root: bool) -> str:
    """Top-level folder under the entry's root (``(root)`` for a file in the root)."""
    parts = entry.relative_path.parts
    label = parts[0] if len(parts) > 1 else _ROOT_GROUP
    return f"{entry.root.name}/{label}" if multi_root else label


def _collection_record(path: Path) -> tuple[Path, str | None] | None:
    """Nearest record-collection ancestor of ``path`` and the record under it.

    Returns
    -------
    tuple of (pathlib.Path, str or None) or None
        ``(collection_dir, record_name)``; ``record_name`` is ``None``
        for a file sitting directly in the collection. ``None`` when no
        ancestor is a record collection.
    """
    parents = list(path.parents)
    for depth, parent in enumerate(parents):
        if parent.name in _RECORD_COLLECTIONS:
            record = parents[depth - 1].name if depth > 0 else None
            return parent, record
    return None


def _material_group(path: Path) -> str | None:
    """Material code of the specimen folder holding ``path``, if any.

    Falls back to the folder name when it does not match
    ``DYNML-{MaterialCode}-{Number}``; ``None`` outside ``specimens/``.
    """
    found = _collection_record(path)
    if found is None:
        return None
    collection, record = found
    if collection.name != _SPECIMEN_COLLECTION or record is None:
        return None
    match = _SPECIMEN_FOLDER_RE.match(record)
    return match.group("code") if match else record


def _chunk_key(path: Path) -> Path:
    """The record chunk ``path`` belongs to.

    ``<collection>/<record>`` for a file anywhere under a record folder;
    the collection folder for a file directly inside it; otherwise the
    file's own folder.
    """
    found = _collection_record(path)
    if found is None:
        return path.parent
    collection, record = found
    return collection / record if record is not None else collection


def _collect_files(roots: list[Path]) -> list[tuple[Path, Path]]:
    """Return ``(root, file)`` pairs for every TTL file, de-duplicated.

    Kept analyses are left out, unless a root is one: a kept record obeyed
    the rules of its day, and states the same test as the current one.

    Raises
    ------
    FileNotFoundError
        If a root does not exist.
    """
    seen: set[Path] = set()
    pairs: list[tuple[Path, Path]] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"No such file or folder: {root}")
        candidates = [root] if root.is_file() else sorted(record_files(root, _TTL_GLOB))
        for path in candidates:
            key = path.resolve()
            if key in seen:
                continue
            seen.add(key)
            pairs.append((root, path))
    return pairs


# ----------------------------------------------------------------------
# Attribution helpers
# ----------------------------------------------------------------------


class _Attribution:
    """Subject / blank-node indexes mapping focus nodes back to files."""

    def __init__(self) -> None:
        self.subject_files: dict[str, set[Path]] = {}
        self.pred_files: dict[tuple[str, str], set[Path]] = {}
        self.bnode_file: dict[str, Path] = {}

    def add(self, path: Path, graph: Graph) -> None:
        """Index every subject, (subject, predicate) pair and blank node of ``graph``."""
        for s, p, o in graph:
            if isinstance(s, URIRef):
                self.subject_files.setdefault(str(s), set()).add(path)
                self.pred_files.setdefault((str(s), str(p)), set()).add(path)
            elif isinstance(s, BNode):
                self.bnode_file[str(s)] = path
            if isinstance(o, BNode):
                self.bnode_file[str(o)] = path

    def files_for(
        self,
        focus: str,
        path: str | None,
        graph: Graph,
        chunk_files: set[Path],
    ) -> set[Path]:
        """Files of ``chunk_files`` a result belongs to; empty when none."""
        if focus in self.bnode_file:
            owner = self.bnode_file[focus]
            return {owner} if owner in chunk_files else set()
        if focus in self.subject_files:
            return self._narrow(focus, path, chunk_files)
        # A blank node the indexes never saw: walk up to a URI subject.
        anchor = _uri_anchor(BNode(focus), graph) if focus else None
        if anchor is not None:
            return self._narrow(str(anchor[0]), None, chunk_files)
        return set()

    def _narrow(self, subject: str, path: str | None, chunk_files: set[Path]) -> set[Path]:
        """Pick, among the chunk files stating ``subject``, the ones that own the result."""
        files = self.subject_files.get(subject, set()) & chunk_files
        if len(files) <= 1:
            return files
        if path is not None:
            holding = self.pred_files.get((subject, path), set()) & files
            if holding:
                return holding
        typed = self.pred_files.get((subject, str(RDF.type)), set()) & files
        return typed or files


def _uri_anchor(node: BNode, graph: Graph) -> tuple[URIRef, URIRef] | None:
    """Walk ``(s, p, node)`` edges up to the nearest URI subject.

    Returns
    -------
    tuple of (URIRef, URIRef) or None
        ``(subject, predicate)`` of the edge from the URI subject into
        the blank-node chain, or ``None`` for an orphan blank node.
    """
    current: BNode = node
    seen: set[BNode] = {current}
    for _ in range(_MAX_BNODE_DEPTH):
        edge = next(graph.subject_predicates(current), None)
        if edge is None:
            return None
        subject, predicate = edge
        if isinstance(subject, URIRef):
            return subject, predicate
        if not isinstance(subject, BNode) or subject in seen:
            return None
        seen.add(subject)
        current = subject
    return None


def _label(value: str, ns: RDFNamespaceManager, graph: Graph, is_bnode: bool) -> str:
    """Prefixed display form of a focus node or path string."""
    if is_bnode:
        anchor = _uri_anchor(BNode(value), graph)
        if anchor is None:
            return f"_:{value}"
        subject, predicate = anchor
        return (
            f"[] under {ns.normalizeUri(predicate)} of "
            f"{ns.normalizeUri(subject)}"
        )
    try:
        return ns.normalizeUri(URIRef(value))
    except Exception as exc:  # malformed IRI text: show it raw
        logger.debug("Could not prefix %r: %s", value, exc)
        return value


# ----------------------------------------------------------------------
# SPARQL parse cache
# ----------------------------------------------------------------------


@contextmanager
def _sparql_prepared_query_cache() -> Iterator[dict[tuple[Any, ...], Any]]:
    """Memoise rdflib's SPARQL parse + translate for the duration of a block.

    pyshacl evaluates a ``sh:sparql`` constraint by calling
    ``graph.query(text, initBindings=...)`` once per focus node with the
    same ``text``; rdflib re-parses it on every call. Inside this block
    ``SPARQLProcessor.query`` looks the prepared query up by
    ``(text, base, prefixes)`` first. A prepared query is the object
    ``rdflib.plugins.sparql.prepareQuery`` returns for reuse with
    different bindings, so results are unchanged.

    The patch is process-wide while active and is removed on exit, so
    use it only on a single-threaded path (the CLI); the GUI's
    validation workers run beside GUI-thread SPARQL and do not use it.

    Yields
    ------
    dict
        The cache, for inspection by tests.
    """
    from rdflib.plugins.sparql.processor import (
        SPARQLProcessor,
        parseQuery,
        translateQuery,
    )

    original = SPARQLProcessor.query
    cache: dict[tuple[Any, ...], Any] = {}

    def query(self, strOrQuery, initBindings=None, initNs=None, base=None, DEBUG=False):  # noqa: N803 — rdflib's signature
        if isinstance(strOrQuery, str):
            key = (strOrQuery, base, tuple(sorted((initNs or {}).items())))
            prepared = cache.get(key)
            if prepared is None:
                prepared = translateQuery(parseQuery(strOrQuery), base, initNs)
                cache[key] = prepared
            strOrQuery = prepared
        return original(self, strOrQuery, initBindings, initNs, base, DEBUG)

    SPARQLProcessor.query = query
    try:
        yield cache
    finally:
        SPARQLProcessor.query = original


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------


def validate_data_tree(
    roots: Iterable[Path | str],
    ontology_manager: "OntologyManager",
    *,
    allow_warnings: bool = True,
) -> TreeValidationReport:
    """
    Run the SHACL shapes over every TTL file under ``roots``.

    Parameters
    ----------
    roots : iterable of pathlib.Path or str
        Folders (searched recursively for ``*.ttl``) and/or single files.
        A file reached through two roots is scanned once.
    ontology_manager : OntologyManager
        Loaded manager; its graph supplies the shapes, the class
        hierarchy, the catalog individuals the tree references, and the
        prefixes used in display labels.
    allow_warnings : bool, optional
        When ``False``, ``sh:Warning`` results also fail
        :attr:`TreeValidationReport.conforms`. Default ``True``.

    Returns
    -------
    TreeValidationReport
        Per-file results plus totals. An empty tree yields a report
        with no files that conforms.

    Raises
    ------
    FileNotFoundError
        If a root does not exist.

    Notes
    -----
    One pyshacl pass per record chunk; see the module docstring for the
    chunking rule, the cross-chunk ``rdf:type`` index, and the SPARQL
    parse cache that keeps the full-tree pass near a minute and a half.
    """
    root_paths = [Path(r) for r in roots]
    report = TreeValidationReport(roots=root_paths, allow_warnings=allow_warnings)

    t_parse = time.perf_counter()
    pairs = _collect_files(root_paths)
    graphs: dict[Path, Graph] = {}
    by_path: dict[Path, FileValidationResult] = {}
    index = _Attribution()
    tree_types = Graph()
    for root, path in pairs:
        entry = FileValidationResult(path=path, root=root)
        by_path[path] = entry
        report.files.append(entry)
        graph = Graph()
        try:
            graph.parse(str(path), format="turtle")
        except Exception as exc:  # any parser failure is a reportable finding
            entry.parse_error = f"{type(exc).__name__}: {exc}"
            logger.debug("Parse failure in %s: %s", path, exc)
            continue
        graphs[path] = graph
        index.add(path, graph)
        for triple in graph.triples((None, RDF.type, None)):
            tree_types.add(triple)
    report.parse_seconds = time.perf_counter() - t_parse
    report.files.sort(key=lambda f: (root_paths.index(f.root), str(f.relative_path)))
    logger.info(
        "validate_data_tree: parsed %d files (%d failed) in %.2fs",
        len(pairs), len(report.parse_errors), report.parse_seconds,
    )
    if not graphs:
        return report

    chunks: dict[Path, list[Path]] = {}
    for path in graphs:
        chunks.setdefault(_chunk_key(path), []).append(path)
    report.chunk_count = len(chunks)

    t_val = time.perf_counter()
    contract = InputContract.from_ontology_manager(ontology_manager)
    type_source = ReadOnlyGraphAggregate([ontology_manager.graph, tree_types])
    ns = ontology_manager.graph.namespace_manager
    with _sparql_prepared_query_cache():
        for chunk_paths in chunks.values():
            chunk = Graph()
            for path in chunk_paths:
                chunk += graphs[path]
            scope = record_subjects(chunk)
            validation = contract.validate_graph(
                augment_with_external_types(chunk, type_source),
                merge_ontology=False,
                scope_to_data=True,
                scope_subjects=scope,
                allow_warnings=allow_warnings,
            )
            _attribute(
                validation.violations, chunk, set(chunk_paths),
                index, by_path, report, ns,
            )
            for node, stage in incomplete_records(chunk, ontology_manager.graph).items():
                label = stage_label(ontology_manager.graph, stage)
                for owner in index.files_for(node, None, chunk, set(chunk_paths)):
                    by_path[owner].stage = label
    report.validate_seconds = time.perf_counter() - t_val

    for entry in report.files:
        entry.violations.sort(
            key=lambda v: (_SEVERITY_RANK.get(v.severity, 3), v.message, v.focus_node),
        )
    logger.info(
        "validate_data_tree: %d SHACL passes in %.2fs (%d violations, "
        "%d warnings, %d infos, %d unattributed)",
        report.chunk_count, report.validate_seconds, report.violation_count,
        report.warning_count, report.info_count, len(report.unattributed),
    )
    return report


def _attribute(
    violations: list[ValidationViolation],
    chunk: Graph,
    chunk_files: set[Path],
    index: _Attribution,
    by_path: dict[Path, FileValidationResult],
    report: TreeValidationReport,
    ns: RDFNamespaceManager,
) -> None:
    """Record one chunk's results on the report: labels, owners, unattributed.

    Results identical in severity, focus node, path and message are kept
    once: pyshacl reports a failing blank node both on its own
    (``sh:targetClass``) and as the nested detail of the ``sh:node``
    constraint that reached it, which would otherwise count one data
    problem two or three times.
    """
    seen: set[tuple[str, str, str | None, str]] = set()
    for violation in violations:
        key = (violation.severity, violation.focus_node, violation.path, violation.message)
        if key in seen:
            continue
        seen.add(key)
        report.results.append(violation)
        focus = violation.focus_node
        if focus and focus not in report.labels:
            is_bnode = focus in index.bnode_file or not NamespaceManager.looks_like_uri(focus)
            report.labels[focus] = _label(focus, ns, chunk, is_bnode)
        path = violation.path
        if path is not None and path not in report.labels:
            # A complex (sequence / inverse) path arrives as a blank-node id.
            report.labels[path] = (
                _label(path, ns, chunk, False)
                if NamespaceManager.looks_like_uri(path) else path
            )
        owners = index.files_for(focus, path, chunk, chunk_files)
        if not owners:
            report.unattributed.append(violation)
            continue
        for owner in owners:
            by_path[owner].violations.append(violation)


# ----------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------


def _format_results(
    violations: list[ValidationViolation],
    labels: dict[str, str],
) -> list[str]:
    """Lines for a list of results, identical (severity, message) pairs collapsed.

    Each group prints the severity, a count when above one, and the
    message; then its distinct paths and up to ``_FOCUS_SAMPLE`` focus
    nodes.
    """
    groups: dict[tuple[str, str], list[ValidationViolation]] = {}
    for v in violations:
        groups.setdefault((v.severity, v.message), []).append(v)
    lines: list[str] = []
    for (severity, message), members in groups.items():
        count = f" (x{len(members)})" if len(members) > 1 else ""
        lines.append(f"  [{severity}]{count} {message or '(no message)'}")
        paths = sorted({labels.get(v.path, v.path) for v in members if v.path is not None})
        if paths:
            lines.append(f"      path: {', '.join(paths)}")
        focuses: list[str] = []
        for v in members:
            label = labels.get(v.focus_node, v.focus_node)
            if label not in focuses:
                focuses.append(label)
        shown = "; ".join(focuses[:_FOCUS_SAMPLE])
        extra = len(focuses) - _FOCUS_SAMPLE
        lines.append(f"      focus: {shown}" + (f"; and {extra} more" if extra > 0 else ""))
    return lines


def _format_groups(report: TreeValidationReport) -> list[str]:
    """The triage block: per top-level folder, then per specimen material."""
    groups = report.group_summary()
    lines: list[str] = []
    for kind, title in (
        ("folder", "By top-level folder"),
        ("material", "By specimen material (DYNML-{MaterialCode}-{Number})"),
    ):
        block = [g for g in groups if g.kind == kind]
        if not block:
            continue
        lines.append(title)
        lines.append(
            f"  {'group':<24}{'files':>7}{'failing':>9}{'violations':>12}{'warnings':>10}"
        )
        for g in block:
            lines.append(
                f"  {g.label:<24}{g.files:>7}{g.files_with_violations:>9}"
                f"{g.violations:>12}{g.warnings:>10}"
            )
            if g.top_messages:
                message, count = g.top_messages[0]
                lines.append(f"      top: ({count}) {message}")
        lines.append("")
    return lines


def format_report(report: TreeValidationReport) -> str:
    """
    Render a :class:`TreeValidationReport` as CLI text.

    Lists, per root, every file with a finding (parse failure, any
    SHACL result, or a record saved at an earlier stage), its results grouped by (severity, message) with a
    count, the distinct paths and a sample of focus nodes; then any
    unattributed results; then a triage block grouping files by
    top-level folder and by specimen material code, each group with its
    most frequent violation message; then a summary footer and a
    one-line verdict. Files without findings are not listed.

    Parameters
    ----------
    report : TreeValidationReport
        Output of :func:`validate_data_tree`.

    Returns
    -------
    str
        Multi-line text without a trailing newline.
    """
    lines: list[str] = []
    if report.files_scanned == 0:
        roots = ", ".join(str(r) for r in report.roots) or "(no roots)"
        lines.append(f"No TTL files found under: {roots}")
        lines.append("Nothing to validate.")
        return "\n".join(lines)

    for root in report.roots:
        entries = [f for f in report.files if f.root == root]
        noted = [
            f for f in entries
            if f.parse_error is not None or f.violations or f.stage is not None
        ]
        lines.append(f"Root: {root}  ({len(entries)} TTL files, {len(noted)} with findings)")
        for entry in noted:
            lines.append("")
            lines.append(str(entry.relative_path))
            if entry.parse_error is not None:
                lines.append("  [Parse error] file could not be read as Turtle")
                lines.append(f"      {entry.parse_error}")
            if entry.stage is not None:
                lines.append(
                    f"  [Incomplete] saved at the {entry.stage}; the shapes "
                    f"of the later stages report what it still lacks"
                )
            lines.extend(_format_results(entry.violations, report.labels))
        lines.append("")

    if report.unattributed:
        lines.append("Unattributed (focus node not found in any scanned file)")
        lines.extend(_format_results(report.unattributed, report.labels))
        lines.append("")

    lines.extend(_format_groups(report))

    lines.extend([
        "Summary",
        "-------",
        f"Files scanned:          {report.files_scanned}",
        f"Files with violations:  {len(report.files_with_violations)}",
        f"Parse errors:           {len(report.parse_errors)}",
        f"Incomplete records:     {len(report.incomplete_files)} (saved at an earlier stage)",
        f"Violations:             {report.violation_count}",
        f"Warnings:               {report.warning_count}",
        f"Infos:                  {report.info_count}",
        f"Unattributed results:   {len(report.unattributed)}",
        f"SHACL passes (records): {report.chunk_count}",
        (
            f"Elapsed:                {report.elapsed_seconds:.1f} s "
            f"(parse {report.parse_seconds:.1f} s, "
            f"SHACL {report.validate_seconds:.1f} s)"
        ),
        "",
        "Result: PASS" if report.conforms else "Result: FAIL",
    ])
    return "\n".join(lines)
