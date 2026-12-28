"""
SPARQL-backed index and lazy loader for entity TTL files.

Role
----
Maintains a lightweight in-memory **index graph** separate from the
main ontology graph.  On demand (:meth:`InstanceQueryBuilder.scan_and_index`)
it walks a directory of per-instance TTL folders, extracts a minimal
metadata projection from each file, and stamps the index with the
source file path so the full graph can be re-parsed lazily when the
GUI actually needs it (:meth:`load_full_instance_data`).  Queries
against the index are SPARQL strings run directly on that graph —
this module deliberately bypasses :class:`SPARQLExecutor` because the
index is a distinct graph from the ontology graph executed against
elsewhere.

The builder remembers, per indexed file, its ``(st_mtime_ns,
st_size)`` stamp and the instance it gave.
:meth:`InstanceQueryBuilder.refresh` re-stats the directories and
re-parses only files that are new or changed, and drops the instances
of files that vanished, so the index follows the disk whoever wrote it
(the GUI, a ``dynamat`` CLI in another process, a data-repo pull).

Ontology Terms
--------------
- ``dyn:Specimen``, ``dyn:MechanicalTest`` and other classes whose
  instances are indexed — caller supplies the class URI.
- ``dyn:hasFilePath``, ``dyn:hasLastIndexed`` — custom index-only
  predicates stamped on every indexed instance (defined on the
  ``dyn:`` namespace attached to the index graph).
- ``qudt:QuantityValue`` — point-value BNode, and
  ``dyn:BoundsQuantityValue`` (``qudt:lowerBound`` /
  ``qudt:upperBound``) — corridor BNode; both decoded into a
  :class:`QuantityValueDict` (``pattern`` ``'quantity_value'`` /
  ``'bounds'``) by the shared
  :func:`~dynamat.ontology.query.quantity_helpers.extract_measurement_dict`,
  which also reads the ``dc:source`` / ``prov:wasGeneratedBy`` /
  catalog provenance on a point value.

SPARQL Bindings
---------------
Every query method below routes caller-supplied URIs and literal
values through :mod:`dynamat.ontology.query.binding_helpers` and hands
the resulting dict to :func:`rdflib.plugins.sparql.prepareQuery` via
``initBindings``.  Per-method ``SPARQL Bindings`` sections enumerate
which interpolations are *structural* (decide which clauses appear; no
injection surface) and which are *value bindings*.  Platform-controlled
internal predicates (``self.FILE_PATH``, ``self.LAST_INDEXED``) stay
interpolated as text because they are construction-time constants from
the platform namespace, not caller-supplied.  Storage convention from
:meth:`_add_to_index` matters: strings are stored as plain
``rdflib.Literal`` (no datatype) — string-valued filter bindings must
match that, so they go through :func:`binding_helpers.bind_literal`
with no datatype (rdflib treats plain literals and ``xsd:string``
literals as non-equal under SPARQL term equality).

Related Modules
---------------
- :mod:`dynamat.ontology.types` — defines :class:`QuantityValueDict`,
  the shape of every decoded measurement BNode.
- :mod:`dynamat.ontology.query.quantity_helpers` — the shared
  measurement-BNode reader this module delegates to, and the
  ``pattern`` tags the index formatter dispatches on.
- :mod:`dynamat.ontology.core` — supplies
  :class:`NamespaceManager` when an ontology manager is injected.
- :mod:`dynamat.ontology.kept_analyses` — the recursive walk, which
  leaves out the copies kept for saved runs.
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by every query method.
- :mod:`dynamat.ontology.manager` — primary owner of this builder.
- :mod:`dynamat.ontology.query.reference_index` — the other disk-backed
  index, refreshed by the same stamp rule.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

from rdflib import Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import XSD
from rdflib.plugins.sparql import prepareQuery

from ..kept_analyses import record_files
from .binding_helpers import bind_literal, bind_uri, finalize
from .quantity_helpers import (
    BOUNDS_PATTERN,
    QUANTITY_VALUE_PATTERN,
    extract_measurement_dict,
    preferred_measurement,
)

if TYPE_CHECKING:
    from ..manager import OntologyManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _IndexedFile:
    """Stamp of one TTL file and the instance it gave (``None``: none)."""

    stamp: tuple[int, int]
    subject: URIRef | None


class InstanceQueryBuilder:
    """
    Index, query, and lazy-load entity TTL files via SPARQL.

    Hybrid indexing: scans each per-instance TTL folder (e.g.
    ``user_data/specimens/DYNML-A356-0001/``), extracts a minimal
    metadata projection per file, and stores it in an internal
    ``rdflib.Graph`` with a synthetic ``dyn:hasFilePath`` triple per
    instance.  Queries against this lightweight index are cheap; full
    instance data is re-parsed from disk only when
    :meth:`load_full_instance_data` is called.

    Parameters
    ----------
    ontology_manager : OntologyManager, optional
        Supplies a :class:`NamespaceManager` for platform-consistent
        prefix resolution when constructing the index graph's
        ``dyn:`` / ``gui:`` namespaces.  When omitted, hardcoded
        defaults are used — this keeps the class usable in lightweight
        tests that do not need a full ontology load.

    Attributes
    ----------
    ontology_manager : OntologyManager or None
        The injected manager (or ``None``).
    index_graph : rdflib.Graph
        The in-memory index.
    DYN, GUI : rdflib.Namespace
        Namespaces bound onto the index graph.  Resolved via
        ``ontology_manager.namespace_manager`` when available,
        otherwise hardcoded.
    FILE_PATH : rdflib.URIRef
        Predicate URI for the synthetic ``dyn:hasFilePath`` triple.
    LAST_INDEXED : rdflib.URIRef
        Predicate URI for the synthetic ``dyn:hasLastIndexed`` triple.
    indexed_classes : dict
        Class URI → ``{'dir', 'pattern', 'count', 'last_scan'}``.
        ``count`` is the number of instances of the class in the index,
        over every directory scanned into it; ``dir`` is the last one.

    Notes
    -----
    **Re-indexing replaces.**  Each indexed file's instance is recorded
    with the file, so indexing the file again (:meth:`scan_and_index`
    on the same directory, or :meth:`refresh` after a change) first
    removes what the file gave before.  An edited record therefore
    shows its new values only, and a deleted one disappears on the next
    :meth:`refresh`.  When two files give the same instance (two copies
    of one record), the copy left behind is indexed again.

    **Refresh rule.**  As in :class:`~dynamat.ontology.query.reference_index.ReferenceIndex`:
    a file is re-parsed when its ``(st_mtime_ns, st_size)`` stamp
    differs from the recorded one.  The blind spot is a rewrite that
    keeps both; :meth:`OntologyManager.get_instance_index` covers it for
    the platform's own writers by forcing a re-parse when
    ``disk_reload_count`` has moved.  A file that has no instance of the
    class, or does not parse, is recorded with its stamp and no instance,
    so it is not parsed again until it changes.

    **Thread safety.**  :meth:`scan_and_index` and :meth:`refresh` run
    under one lock; queries do not take it.

    Examples
    --------
    >>> query_builder = InstanceQueryBuilder(ontology_manager)
    >>> query_builder.scan_and_index(
    ...     Path("specimens"),
    ...     "https://dynamat.utep.edu/ontology#Specimen",
    ...     "*_specimen.ttl",
    ... )
    >>> specimens = query_builder.find_all_instances(
    ...     "https://dynamat.utep.edu/ontology#Specimen"
    ... )
    """

    def __init__(self, ontology_manager: OntologyManager | None = None):
        self.logger = logging.getLogger(__name__)
        self.ontology_manager = ontology_manager

        # Index graph for fast queries
        self.index_graph = Graph()

        # Platform namespaces — delegated to NamespaceManager when available.
        if ontology_manager is not None and hasattr(ontology_manager, "namespace_manager"):
            ns = ontology_manager.namespace_manager
            self.DYN = ns.DYN
            self.GUI = ns.GUI
        else:
            self.DYN = Namespace("https://dynamat.utep.edu/ontology#")
            # Matches NamespaceManager's gui: prefix — the canonical platform
            # namespace covering both form-annotation and constraint terms.
            self.GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")

        self.index_graph.bind("dyn", self.DYN)
        self.index_graph.bind("gui", self.GUI)
        self.index_graph.bind("xsd", XSD)

        # Custom index-only predicates (live on the dyn: namespace)
        self.FILE_PATH = self.DYN.hasFilePath
        self.LAST_INDEXED = self.DYN.hasLastIndexed

        # Index metadata
        self.indexed_classes: dict[str, dict[str, Any]] = {}

        # Class URI -> {file: stamp + instance it gave}; what refresh
        # compares the disk against and what re-indexing removes first.
        self._files: dict[str, dict[Path, _IndexedFile]] = {}
        self._lock = threading.Lock()

        self.logger.info("InstanceQueryBuilder initialized")

    # ============================================================================
    # INDEXING METHODS
    # ============================================================================

    def scan_and_index(
        self,
        entity_dir: Path,
        class_uri: str,
        file_pattern: str = "*.ttl",
        recursive: bool = False,
    ) -> int:
        """
        Walk *entity_dir* and index every TTL file whose instance matches *class_uri*.

        Extracts a minimal projection per file (instance URI, display
        properties, inline ``qudt:QuantityValue`` / bounds BNodes) and
        stamps the index with ``dyn:hasFilePath`` and
        ``dyn:hasLastIndexed``.

        Parameters
        ----------
        entity_dir : Path
            Directory to scan.  Accepts either a flat folder of TTLs
            (e.g. ``user_data/lattice_designs``) or one with per-entity
            subfolders (e.g. ``user_data/specimens``).
        class_uri : str
            Full URI of the target ontology class.
        file_pattern : str, optional
            Glob pattern for TTL files.  Defaults to ``"*.ttl"``.
        recursive : bool, optional
            When ``True``, walks the full tree under *entity_dir*
            (:func:`~dynamat.ontology.kept_analyses.record_files`) — needed for nested-bundle layouts like
            ``batches/{BatchID}/{BatchID}_ModelGen_{NNN}/*.ttl``.
            Defaults to ``False`` for back-compat with specimens / batches /
            designs which only need flat or one-level-nested walks.

        Returns
        -------
        int
            Number of instances indexed by this scan.  Returns ``0``
            if *entity_dir* does not exist or on top-level error.

        Notes
        -----
        Additive across directories: scanning a second directory adds
        its instances to the ones already indexed (the export-control
        read-union of :meth:`OntologyManager.get_instance_index`).  A
        file indexed before is replaced, not added twice.  Files that
        vanished since an earlier scan are dropped only by
        :meth:`refresh`.
        """
        try:
            self.logger.info(f"Scanning {entity_dir} for {class_uri} instances with pattern {file_pattern}")

            if not entity_dir.exists():
                self.logger.warning(f"Directory does not exist: {entity_dir}")
                return 0

            with self._lock:
                stamped = self._stamped_files(entity_dir, file_pattern, recursive)
                known = self._files.get(class_uri, {})
                self._forget(class_uri, [p for p in stamped if p in known])
                indexed_count = sum(
                    self._index_file(path, class_uri, stamp)
                    for path, stamp in stamped.items()
                )
                self._note_scan(class_uri, entity_dir, file_pattern)

            self.logger.info(f"Indexed {indexed_count} instances of {class_uri}")
            return indexed_count

        except Exception as e:
            self.logger.error(f"Failed to scan and index {entity_dir}: {e}")
            return 0

    def refresh(
        self,
        directories: Sequence[Path],
        class_uri: str,
        file_pattern: str = "*.ttl",
        recursive: bool = False,
        *,
        force: bool = False,
    ) -> bool:
        """
        Bring the index of *class_uri* in line with the files on disk.

        Stats every file :meth:`scan_and_index` would read under
        *directories*, re-indexes those that are new or whose
        ``(st_mtime_ns, st_size)`` changed, and drops the instances of
        files that vanished.

        Parameters
        ----------
        directories : sequence of pathlib.Path
            Every directory indexed for the class: a tracked file found
            under none of them counts as vanished.  Missing directories
            are tolerated.
        class_uri : str
            Full URI of the indexed class.
        file_pattern : str, optional
            Glob pattern for TTL files.  Defaults to ``"*.ttl"``.
        recursive : bool, optional
            Walk as :meth:`scan_and_index` does.  Defaults to ``False``.
        force : bool, optional
            Re-index every file found, changed or not: the cover for a
            rewrite that kept size and mtime.  Defaults to ``False``.

        Returns
        -------
        bool
            ``True`` when the index changed (a file was re-indexed or
            dropped).
        """
        start = time.perf_counter()
        with self._lock:
            current: dict[Path, tuple[int, int]] = {}
            for directory in directories:
                if directory.exists():
                    current.update(self._stamped_files(directory, file_pattern, recursive))
            known = self._files.get(class_uri, {})
            stale = [p for p, record in known.items()
                     if force or current.get(p) != record.stamp]
            new = [p for p in current if p not in known]
            if not stale and not new:
                changed = False
            else:
                self._forget(class_uri, stale)
                for path in [p for p in stale if p in current] + new:
                    self._index_file(path, class_uri, current[path])
                info = self.indexed_classes.get(class_uri)
                last_dir = info['dir'] if info else directories[-1]
                self._note_scan(class_uri, last_dir, file_pattern)
                changed = True
        dropped = sum(1 for p in stale if p not in current)
        self.logger.debug(
            f"Instance index refresh ({class_uri}): {len(current)} seen, "
            f"{len(stale) - dropped + len(new)} parsed, {dropped} dropped "
            f"in {time.perf_counter() - start:.3f}s"
        )
        return changed

    def _candidate_files(
        self, entity_dir: Path, file_pattern: str, recursive: bool,
    ) -> Iterator[Path]:
        """Yield the files :meth:`scan_and_index` reads under *entity_dir*."""
        if recursive:
            # Full-tree walk — needed for nested bundle layouts like
            # batches/{BatchID}/{BatchID}_ModelGen_{NNN}/*.ttl.  Kept analyses
            # are left out: a copied test record is not a second test.
            yield from record_files(entity_dir, file_pattern)
            return
        # Accept both layouts:
        #   * flat — TTLs directly under entity_dir (e.g. lattice_designs/)
        #   * one-level nested — one folder per entity (e.g. specimens/{ID}/{ID}_specimen.ttl)
        for entry in entity_dir.iterdir():
            if entry.is_file() and entry.match(file_pattern):
                yield entry
            elif entry.is_dir():
                yield from entry.glob(file_pattern)

    def _stamped_files(
        self, entity_dir: Path, file_pattern: str, recursive: bool,
    ) -> dict[Path, tuple[int, int]]:
        """Map each candidate file to its ``(st_mtime_ns, st_size)`` stamp.

        The stamp is taken before the file is parsed, so a write that
        lands during the parse shows as a change on the next refresh.
        """
        stamped: dict[Path, tuple[int, int]] = {}
        for path in self._candidate_files(entity_dir, file_pattern, recursive):
            try:
                st = path.stat()
            except OSError as e:
                # Vanished between listing and stat: refresh drops it.
                self.logger.debug(f"Cannot stat {path}: {e}")
                continue
            stamped[path] = (st.st_mtime_ns, st.st_size)
        return stamped

    def _index_file(self, ttl_file: Path, class_uri: str, stamp: tuple[int, int]) -> bool:
        """Index *ttl_file* and record it; ``True`` when it gave an instance."""
        class_uri_ref = URIRef(class_uri)
        subject = None
        try:
            metadata = self._extract_index_metadata(ttl_file, class_uri_ref)
            if metadata:
                self._add_to_index(metadata, ttl_file, class_uri_ref)
                subject = metadata['uri']
                self.logger.debug(f"Indexed: {ttl_file.name}")
        except Exception as e:
            self.logger.error(f"Failed to index {ttl_file}: {e}")
        self._files.setdefault(class_uri, {})[ttl_file] = _IndexedFile(stamp, subject)
        return subject is not None

    def _forget(self, class_uri: str, paths: Sequence[Path]) -> None:
        """Remove what *paths* gave to the index of *class_uri*.

        Every index triple has the instance as its subject, so removing
        ``(instance, *, *)`` removes the file's entry.  A file left
        behind that gave the same instance (under any class) is indexed
        again from its recorded stamp.
        """
        records = self._files.get(class_uri, {})
        affected: set[URIRef] = set()
        for path in paths:
            record = records.pop(path, None)
            if record is not None and record.subject is not None:
                affected.add(record.subject)
        if not affected:
            return
        for subject in affected:
            self.index_graph.remove((subject, None, None))
        survivors = [
            (cls, path, record.stamp)
            for cls, recs in self._files.items()
            for path, record in recs.items()
            if record.subject in affected
        ]
        for cls, path, stamp in survivors:
            self._index_file(path, cls, stamp)

    def _note_scan(self, class_uri: str, entity_dir: Path, file_pattern: str) -> None:
        """Record the scan in :attr:`indexed_classes`."""
        subjects = {r.subject for r in self._files.get(class_uri, {}).values()
                    if r.subject is not None}
        self.indexed_classes[class_uri] = {
            'dir': entity_dir,
            'pattern': file_pattern,
            'count': len(subjects),
            'last_scan': datetime.now(),
        }

    def _extract_index_metadata(self, ttl_file: Path, class_uri: URIRef) -> dict[str, Any] | None:
        """Parse *ttl_file* and return a flat metadata dict, or ``None`` on invalid file."""
        try:
            # Load TTL file
            graph = Graph()
            graph.parse(ttl_file, format="turtle")

            # Find instance of the specified class
            instance_uri = None
            for s in graph.subjects(RDF.type, class_uri):
                instance_uri = s
                break

            if not instance_uri:
                self.logger.debug(f"No instance of {class_uri} found in {ttl_file.name}")
                return None

            # Extract common display properties
            metadata: dict[str, Any] = {
                'uri': instance_uri,
                'type': class_uri,
            }

            # Extract all properties for this instance; of several point
            # values (a striker velocity from the gate and from the
            # pulse), the one every reader takes.
            ontology_graph = None if self.ontology_manager is None else self.ontology_manager.graph
            for pred, obj in graph.predicate_objects(instance_uri):
                pred_str = str(pred)
                if pred_str in metadata and (preferred := preferred_measurement(
                        graph, list(graph.objects(instance_uri, pred)), pred, ontology_graph)) is not None:
                    obj = preferred

                # Convert RDF value to Python value
                if isinstance(obj, Literal):
                    metadata[pred_str] = obj.toPython()
                elif isinstance(obj, URIRef):
                    metadata[pred_str] = str(obj)
                elif (measurement := extract_measurement_dict(graph, obj)) is not None:
                    metadata[pred_str] = measurement

            return metadata

        except Exception as e:
            self.logger.error(f"Failed to extract metadata from {ttl_file}: {e}")
            return None

    def _add_to_index(self, metadata: dict[str, Any], ttl_file: Path, class_uri: URIRef) -> None:
        """Project *metadata* onto the index graph with file-path + timestamp stamps."""
        instance_uri = metadata['uri']

        # Add instance type
        self.index_graph.add((instance_uri, RDF.type, class_uri))

        # Add file path for lazy loading
        self.index_graph.add((
            instance_uri,
            self.FILE_PATH,
            Literal(str(ttl_file.absolute())),
        ))

        # Add last indexed timestamp
        self.index_graph.add((
            instance_uri,
            self.LAST_INDEXED,
            Literal(datetime.now().isoformat(), datatype=XSD.dateTime),
        ))

        # Add all other properties from metadata
        for prop_uri, value in metadata.items():
            if prop_uri in ['uri', 'type']:
                continue

            try:
                prop_ref = URIRef(prop_uri)

                # Add as literal or URI reference
                if isinstance(value, str) and (value.startswith('http://') or value.startswith('https://')):
                    self.index_graph.add((instance_uri, prop_ref, URIRef(value)))
                elif isinstance(value, dict):
                    # QuantityValue / bounds dicts produced by the BNode
                    # decoders above arrive here.  Format to a display
                    # string before storing so downstream SPARQL reads
                    # ("SELECT ?value") project a presentable literal
                    # instead of the raw dict ``repr`` — the entity
                    # selector reads values as ``str(value)`` and would
                    # otherwise surface ``{'pattern': ..., 'value': ...}``.
                    display = self._format_quantity_value_dict(value)
                    if display is not None:
                        self.index_graph.add(
                            (instance_uri, prop_ref, Literal(display)),
                        )
                    # Drop unrecognised dict shapes silently — they
                    # were never useful to index as literals anyway.
                else:
                    # Infer datatype
                    if isinstance(value, bool):
                        lit = Literal(value, datatype=XSD.boolean)
                    elif isinstance(value, int):
                        lit = Literal(value, datatype=XSD.integer)
                    elif isinstance(value, float):
                        lit = Literal(value, datatype=XSD.double)
                    else:
                        lit = Literal(str(value))

                    self.index_graph.add((instance_uri, prop_ref, lit))

            except Exception as e:
                self.logger.debug(f"Could not add property {prop_uri}: {e}")

    def _format_quantity_value_dict(self, value: dict[str, Any]) -> str | None:
        """
        Format a QuantityValue / bounds dict for index-cell display.

        ``quantity_value`` pattern → ``"<numeric> <unit-symbol>"``;
        ``bounds`` pattern → ``"[<lower>, <upper>] <unit-symbol>"``.  Unit symbol comes from the injected
        :class:`QUDTManager` when available, falling back to the unit
        URI's local name.  Returns ``None`` for dicts the formatter
        does not understand — the caller skips the triple, leaving the
        property absent from the index rather than indexing garbage.
        """
        pattern = value.get('pattern')
        unit_uri = value.get('unit')
        unit_label = self._unit_label(unit_uri) if unit_uri else ''

        def _render_number(x: Any) -> str:
            if isinstance(x, float):
                # Drop trailing zeros where possible but keep readability.
                return f"{x:g}"
            return str(x)

        if pattern == QUANTITY_VALUE_PATTERN:
            numeric = value.get('value')
            if numeric is None:
                return None
            return (
                f"{_render_number(numeric)} {unit_label}".rstrip()
                if unit_label
                else _render_number(numeric)
            )

        if pattern == BOUNDS_PATTERN:
            lower = value.get('lower_bound')
            upper = value.get('upper_bound')
            if lower is None and upper is None:
                return None
            body = (
                f"[{_render_number(lower)}, {_render_number(upper)}]"
                if lower is not None and upper is not None
                else f"[>= {_render_number(lower)}]"
                if lower is not None
                else f"[<= {_render_number(upper)}]"
            )
            return f"{body} {unit_label}".rstrip() if unit_label else body

        return None

    def _unit_label(self, unit_uri: str) -> str:
        """
        Resolve a unit URI to a short display symbol.

        Prefers ``QUDTUnit.symbol`` from the manager's cache; falls
        back to the URI's local name when no manager is attached or
        the unit is unknown (e.g. a custom unit not in QUDT).
        """
        try:
            qm = getattr(self.ontology_manager, 'qudt_manager', None)
            if qm is not None:
                unit = qm.get_unit_by_uri(qm.normalize_unit_uri(unit_uri))
                if unit is not None and unit.symbol:
                    return unit.symbol
        except Exception:
            logger.debug(
                "QUDT symbol lookup failed for %s; falling back to local name",
                unit_uri, exc_info=True,
            )
        # NamespaceManager.extract_local_name handles the # / path /
        # bare-form URI shapes consistently.
        try:
            from ..core.namespace_manager import NamespaceManager
            return NamespaceManager.extract_local_name(unit_uri)
        except Exception:
            return str(unit_uri)

    # ============================================================================
    # QUERY METHODS
    # ============================================================================

    def find_all_instances(
        self,
        class_uri: str,
        display_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return every indexed instance of *class_uri*.

        Parameters
        ----------
        class_uri : str
            Full URI of the target class.
        display_properties : list of str, optional
            When supplied, the returned dicts contain only these
            property URIs (plus ``uri`` and ``file_path``).  When
            ``None``, every property stamped on the index is returned.

        Returns
        -------
        list of dict
            One dict per instance with at least ``uri`` and
            ``file_path`` keys.  Returns an empty list on error.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``prop_vars`` / ``optional_clauses`` — list of ``?propN``
          projections and matching ``OPTIONAL`` clauses; one per
          element of *display_properties*.
        - ``self.FILE_PATH`` — platform-controlled internal predicate
          URI, interpolated as ``<uri>``.

        Value bindings (via ``initBindings``):
        - ``class_uri`` → ``URIRef`` in the ``rdf:type`` object
          position.
        - each entry of ``display_properties`` → ``URIRef`` in the
          predicate position of its matching ``OPTIONAL`` clause.
        """
        try:
            bindings: dict = {}
            class_ref = bind_uri(bindings, class_uri)

            # Build SPARQL query
            if display_properties:
                # Include specific properties
                prop_vars = []
                optional_clauses = []

                for i, prop_uri in enumerate(display_properties):
                    var_name = f"prop{i}"
                    prop_vars.append(f"?{var_name}")
                    prop_ref = bind_uri(bindings, prop_uri)
                    optional_clauses.append(f"OPTIONAL {{ ?instance {prop_ref} ?{var_name} }}")

                query = f"""
                    SELECT ?instance ?filePath {' '.join(prop_vars)}
                    WHERE {{
                        ?instance a {class_ref} .
                        ?instance <{self.FILE_PATH}> ?filePath .
                        {' '.join(optional_clauses)}
                    }}
                    ORDER BY ?instance
                """
            else:
                # Get all properties
                query = f"""
                    SELECT ?instance ?filePath ?property ?value
                    WHERE {{
                        ?instance a {class_ref} .
                        ?instance <{self.FILE_PATH}> ?filePath .
                        OPTIONAL {{ ?instance ?property ?value }}
                    }}
                    ORDER BY ?instance
                """

            # Execute query
            results = self.index_graph.query(
                prepareQuery(query), initBindings=finalize(bindings)
            )

            # Process results
            if display_properties:
                # Structured results with specific properties
                instances = []
                for row in results:
                    instance_data = {
                        'uri': str(row.instance),
                        'file_path': str(row.filePath),
                    }

                    # Add display properties
                    for i, prop_uri in enumerate(display_properties):
                        var_name = f"prop{i}"
                        value = getattr(row, var_name, None)
                        if value is not None:
                            instance_data[prop_uri] = str(value)

                    instances.append(instance_data)

                return instances
            else:
                # Group by instance URI
                instances_dict: dict[str, dict[str, Any]] = {}
                for row in results:
                    uri = str(row.instance)

                    if uri not in instances_dict:
                        instances_dict[uri] = {
                            'uri': uri,
                            'file_path': str(row.filePath),
                        }

                    # Add property if present
                    if row.property and row.value:
                        prop_uri = str(row.property)
                        if prop_uri != str(self.FILE_PATH) and prop_uri != str(self.LAST_INDEXED):
                            instances_dict[uri][prop_uri] = str(row.value)

                return list(instances_dict.values())

        except Exception as e:
            self.logger.error(f"Failed to find instances of {class_uri}: {e}")
            return []

    def filter_instances(self, class_uri: str, filters: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Return instances of *class_uri* whose property values match *filters*.

        Parameters
        ----------
        class_uri : str
            Full URI of the target class.
        filters : dict
            Property URI (prefixed or full) → value.  Value type
            decides the binding form:

            - ``URIRef`` or HTTP(S) string → ``URIRef`` binding.
            - ``bool`` → ``Literal(value, datatype=xsd:boolean)``.
            - ``int`` (not bool) → ``Literal(value, datatype=xsd:integer)``.
            - ``float`` → ``Literal(value, datatype=xsd:double)`` —
              matches the storage convention in :meth:`_add_to_index`.
            - other ``str`` → **plain** ``Literal(value)`` (no
              datatype) — also matches storage; binding as
              ``xsd:string`` would silently miss every row because
              rdflib treats the two as non-equal terms.

            Bare property names (no ``http`` prefix) are prepended with
            the platform ``dyn:`` namespace before binding.

        Returns
        -------
        list of dict
            Matching instances with every indexed property.  Empty on
            error.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``filter_clause`` — concatenated triple patterns, one per
          entry of *filters*.
        - ``self.FILE_PATH`` — platform-controlled internal predicate.

        Value bindings (via ``initBindings``):
        - ``class_uri`` → ``URIRef``.
        - each *filters* key → ``URIRef`` (after ``dyn:`` prepend if
          bare) in the predicate position.
        - each *filters* value → ``URIRef`` or ``Literal`` per the
          type-dispatch table above.
        """
        try:
            clauses: list = []
            bindings: dict = {}
            class_ref = bind_uri(bindings, class_uri)

            for prop_uri, value in filters.items():
                # Handle short property names
                if not prop_uri.startswith('http'):
                    prop_uri = f"{self.DYN}{prop_uri}"

                pred_ref = bind_uri(bindings, prop_uri)

                # IMPORTANT: bool before int (bool is an int subclass);
                # URI-shaped strings before generic strings (URIs are strings).
                if isinstance(value, URIRef) or (
                    isinstance(value, str) and value.startswith(('http://', 'https://'))
                ):
                    val_ref = bind_uri(bindings, value)
                elif isinstance(value, bool):
                    val_ref = bind_literal(bindings, value, datatype=XSD.boolean)
                elif isinstance(value, int):
                    val_ref = bind_literal(bindings, value, datatype=XSD.integer)
                elif isinstance(value, float):
                    val_ref = bind_literal(bindings, value, datatype=XSD.double)
                elif isinstance(value, str):
                    # Plain literal — matches the storage convention in
                    # _add_to_index, which writes Literal(str(value)) with
                    # no datatype.
                    val_ref = bind_literal(bindings, value)
                else:
                    self.logger.debug(
                        f"Unsupported filter value type {type(value).__name__} for {prop_uri}; skipping"
                    )
                    continue

                clauses.append(f"?instance {pred_ref} {val_ref}")

            filter_clause = ' . '.join(clauses)
            sep = ' . ' if filter_clause else ''

            query = f"""
                SELECT ?instance ?filePath ?property ?value
                WHERE {{
                    ?instance a {class_ref} .
                    {filter_clause}{sep}
                    ?instance <{self.FILE_PATH}> ?filePath .
                    OPTIONAL {{ ?instance ?property ?value }}
                }}
                ORDER BY ?instance
            """

            self.logger.debug(f"Filter query: {query}")
            results = self.index_graph.query(
                prepareQuery(query), initBindings=finalize(bindings)
            )

            # Group by instance
            instances_dict: dict[str, dict[str, Any]] = {}
            for row in results:
                uri = str(row.instance)

                if uri not in instances_dict:
                    instances_dict[uri] = {
                        'uri': uri,
                        'file_path': str(row.filePath),
                    }

                # Add property
                if row.property and row.value:
                    prop_uri = str(row.property)
                    if prop_uri != str(self.FILE_PATH) and prop_uri != str(self.LAST_INDEXED):
                        instances_dict[uri][prop_uri] = str(row.value)

            return list(instances_dict.values())

        except Exception as e:
            self.logger.error(f"Failed to filter instances: {e}")
            return []

    # ============================================================================
    # LAZY LOADING METHODS
    # ============================================================================

    def get_instance_file_path(self, instance_uri: str) -> Path | None:
        """
        Return the ``dyn:hasFilePath`` for *instance_uri*, or ``None``.

        Parameters
        ----------
        instance_uri : str
            Full URI of the instance.

        Returns
        -------
        pathlib.Path or None
            Path to the TTL file, or ``None`` if the instance is not
            indexed or on query error.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``self.FILE_PATH`` — platform-controlled internal predicate.

        Value bindings (via ``initBindings``):
        - ``instance_uri`` → ``URIRef`` in subject position.
        """
        try:
            bindings: dict = {}
            subj_ref = bind_uri(bindings, instance_uri)
            query = f"""
                SELECT ?filePath
                WHERE {{
                    {subj_ref} <{self.FILE_PATH}> ?filePath
                }}
            """

            results = self.index_graph.query(
                prepareQuery(query), initBindings=finalize(bindings)
            )

            for row in results:
                return Path(str(row.filePath))

            return None

        except Exception as e:
            self.logger.error(f"Failed to get file path for {instance_uri}: {e}")
            return None

    def load_full_instance_data(self, instance_uri: str) -> dict[str, Any]:
        """
        Re-parse the source TTL file and return every property for *instance_uri*.

        The index stores only a projection; this call walks the full
        graph and returns each property in the format expected by form
        widgets — literals as Python values, URIs as strings,
        ``qudt:QuantityValue`` and bounds BNodes as
        :class:`QuantityValueDict` (``pattern`` ``'quantity_value'`` /
        ``'bounds'``, read by
        :func:`~dynamat.ontology.query.quantity_helpers.extract_measurement_dict`).

        Repeated predicates (multi-valued object properties such as
        ``dyn:hasManufacturingMethod`` or ``dyn:hasSHPBCompressionTest``
        on a Specimen, ``dyn:hasModel`` for FEA sweeps) are collected
        into a list; arity-1 predicates are unwrapped to scalars to
        preserve the historical scalar shape consumed by form widgets
        and downstream code.  The writer's ``add_value_to_graph``
        accepts both shapes.

        Parameters
        ----------
        instance_uri : str
            Full URI of the instance.

        Returns
        -------
        dict
            Property URI → value (scalar for arity 1, list for arity ≥ 2).
            Empty dict if the file is missing, unreadable, or the
            instance is not in the index.
        """
        from collections import defaultdict

        try:
            # Get file path from index
            file_path = self.get_instance_file_path(instance_uri)

            if not file_path or not file_path.exists():
                self.logger.error(f"File not found for instance {instance_uri}")
                return {}

            # Parse full TTL file
            graph = Graph()
            graph.parse(file_path, format="turtle")

            # Extract all properties, collecting repeated predicates
            # into lists so multi-valued links survive.  Single-value
            # predicates are unwrapped to scalars below.
            instance_ref = URIRef(instance_uri)
            raw: dict[str, list[Any]] = defaultdict(list)

            for pred, obj in graph.predicate_objects(instance_ref):
                pred_str = str(pred)

                if isinstance(obj, Literal):
                    raw[pred_str].append(obj.toPython())
                elif isinstance(obj, URIRef):
                    raw[pred_str].append(str(obj))
                elif (measurement := extract_measurement_dict(graph, obj)) is not None:
                    raw[pred_str].append(measurement)

            data: dict[str, Any] = {
                pred: values[0] if len(values) == 1 else values
                for pred, values in raw.items()
            }

            # Specimens that link a SpecimenBatchID inherit a fixed set
            # of batch-owned predicates -- the values live on the batch
            # individual (separate file) and are stripped from the
            # specimen TTL on save.  Merge them in here so wizard pages
            # see a complete payload.  No-op for non-specimens or
            # specimens with no batch link.  Pre-strip specimens that
            # still carry the duplicated triples keep their direct
            # values (merge only fills missing keys).
            if self.ontology_manager is not None:
                from .batch_inheritance import merge_batch_inherited

                merge_batch_inherited(data, self.ontology_manager.graph)

            self.logger.info(f"Loaded {len(data)} properties for {instance_uri}")
            return data

        except Exception as e:
            self.logger.error(f"Failed to load full instance data: {e}")
            return {}
