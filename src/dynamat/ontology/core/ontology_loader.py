"""
TTL file loader — builds an :class:`rdflib.Graph` from the ontology directory.

Role
----
Extracted from :mod:`dynamat.ontology.manager` for separation of
concerns.  Walks a fixed load order over the ontology tree (core
vocabulary → class properties → SHACL shapes → individuals) and,
optionally, ``user_data/individuals/`` for user-contributed instances.
Tracks per-file triple counts, load times, and failures as always-on
statistics so callers can expose a health/performance report.
Tolerant of per-file parse errors: a bad file is recorded and skipped,
the load continues, and a consolidated :class:`ValueError` is raised
at the end listing every failure.  The partially populated graph
stays on ``self.graph`` so callers can still inspect or work with
what loaded successfully.

Ontology Terms
--------------
None — this module is RDF-triple-agnostic.  It knows TTL file paths
(``core/DynaMat_core.ttl``, ``class_properties/*.ttl``, ``shapes/*.ttl``,
``class_individuals/*.ttl``, plus ``user_data/individuals/*.ttl``) but
does not reference any prefixed URI.  The semantic layer lives in
:mod:`dynamat.ontology.manager` and its schema/query sub-packages.

Related Modules
---------------
- :mod:`dynamat.config` — supplies ``USER_INDIVIDUALS_DIR`` for the
  optional user-individuals pass.
- :mod:`dynamat.ontology.manager` — primary consumer; owns the loader
  instance and exposes the resulting graph to queries and form-building.
"""

import logging
import time
from pathlib import Path
from typing import List, TypedDict

from rdflib import Graph

logger = logging.getLogger(__name__)


class LoadedFileEntry(TypedDict):
    """One successfully loaded TTL file entry in the statistics payload."""
    filename: str
    triples_added: int
    load_time_ms: float


class FailedFileEntry(TypedDict):
    """One failed TTL file entry in the statistics payload."""
    filename: str
    error: str


class LoaderConfiguration(TypedDict):
    """Static loader configuration under ``LoaderStatistics['configuration']``."""
    ontology_directory: str
    directory_exists: bool


class LoaderExecution(TypedDict):
    """Per-run load counters and file lists under ``LoaderStatistics['execution']``."""
    files_loaded: int
    is_loaded: bool
    graph_size: int
    loaded_files: List[LoadedFileEntry]
    failed_files: List[FailedFileEntry]


class LoaderHealth(TypedDict):
    """Success-rate summary under ``LoaderStatistics['health']``."""
    total_failures: int
    success_rate: float


class LoaderPerformance(TypedDict):
    """Timing summary under ``LoaderStatistics['performance']``."""
    total_load_time_ms: float
    average_load_time_ms: float


class LoaderStatistics(TypedDict):
    """Full statistics payload returned by :meth:`OntologyLoader.get_statistics`."""
    configuration: LoaderConfiguration
    execution: LoaderExecution
    health: LoaderHealth
    performance: LoaderPerformance

# Import config for user data paths
try:
    from ...config import config
except ImportError:
    # Fallback if import fails
    config = None


class OntologyLoader:
    """
    Load TTL files into an ``rdflib.Graph`` following the DynaMat layout.

    Resolves the ontology directory's fixed load order (core vocabulary,
    class properties, shapes, individuals) and, when ``config`` is
    available, appends user-contributed individuals from
    ``user_data/individuals/``.  Maintains always-on statistics — per-file
    triple counts, load durations, and a failed-files list — that callers
    can read via :meth:`get_statistics`.

    Parameters
    ----------
    ontology_dir : Path
        Root directory containing the ontology TTL files (expects
        ``core/``, ``class_properties/``, ``shapes/``, and
        ``class_individuals/`` subdirectories).

    Attributes
    ----------
    ontology_dir : Path
        The root directory passed at construction.
    graph : rdflib.Graph
        The graph being populated.  Replaced fresh on
        :meth:`reload_ontology`.

    Notes
    -----
    Per-file parse errors do **not** abort the load.
    :meth:`_load_ttl_file` tracks every failure in ``_failed_files`` and
    continues, so the resulting graph always reflects every file that
    parsed cleanly.  At the end of :meth:`load_ontology_files` — after
    every file has been attempted — the loader raises a consolidated
    :class:`ValueError` listing the bad files if any were recorded.
    Callers that want to inspect the partial graph before the raise can
    catch the error and read ``self.graph`` / ``get_statistics()``.
    """

    def __init__(self, ontology_dir: Path):
        self.ontology_dir = ontology_dir
        self.graph = Graph()
        self._files_loaded = 0

        # Statistics tracking (always-on)
        self._loaded_files = []  # List of (filename, triples_added, load_time_seconds)
        self._failed_files = []  # List of (filename, error_message)
        self._total_load_time = 0.0

        logger.info(f"Ontology loader initialized with directory: {ontology_dir}")

    def load_ontology_files(self) -> Graph:
        """
        Load every TTL file under the ontology directory in dependency order.

        Walks a fixed sequence — ``core/annotation_vocabulary.ttl``,
        ``core/DynaMat_core.ttl``, ``class_properties/*.ttl``,
        ``shapes/*.ttl``, ``class_individuals/*.ttl`` — so classes are
        defined before properties reference them and shapes before
        individuals are validated.  After the ontology tree is loaded,
        appends user-contributed individuals from
        ``config.USER_INDIVIDUALS_DIR`` and the restricted twin
        ``config.RESTRICTED_INDIVIDUALS_DIR`` when available.

        Returns
        -------
        rdflib.Graph
            The populated graph (same instance as ``self.graph``).

        Raises
        ------
        FileNotFoundError
            If ``ontology_dir`` does not exist.
        ValueError
            If no TTL files were found anywhere in the tree, or if one
            or more files failed to parse.  In the latter case the
            error message lists every bad file; the partial graph is
            still accessible via ``self.graph``.
        """
        if not self.ontology_dir.exists():
            raise FileNotFoundError(f"Ontology directory not found: {self.ontology_dir}")

        # Load files in specific order for dependencies
        load_order = [
            "core/annotation_vocabulary.ttl",
            "core/DynaMat_core.ttl",
            "class_properties/*.ttl",
            "shapes/*.ttl",
            "class_individuals/*.ttl"  # System-provided individuals
        ]

        self._files_loaded = 0

        for pattern in load_order:
            if "*" in pattern:
                # Handle wildcards
                base_path = self.ontology_dir / pattern.replace("*.ttl", "")
                if base_path.exists():
                    for ttl_file in sorted(base_path.glob("*.ttl")):
                        self._load_ttl_file(ttl_file)
            else:
                # Handle specific files
                ttl_file = self.ontology_dir / pattern
                if ttl_file.exists():
                    self._load_ttl_file(ttl_file)

        # Load user-created individuals from user_data/individuals/ and
        # the restricted twin (export-controlled materials live there;
        # they must still enter the graph so dropdowns, routing, and
        # validation see them — the restriction is a sync boundary, not
        # a visibility boundary on the local machine).
        if config and hasattr(config, 'USER_INDIVIDUALS_DIR'):
            user_individual_dirs = [config.USER_INDIVIDUALS_DIR]
            if hasattr(config, 'RESTRICTED_INDIVIDUALS_DIR'):
                user_individual_dirs.append(config.RESTRICTED_INDIVIDUALS_DIR)
            loaded_before_user = self._files_loaded
            for user_individuals_dir in user_individual_dirs:
                if not user_individuals_dir.exists():
                    continue
                for ttl_file in sorted(user_individuals_dir.glob("*.ttl")):
                    # Skip .gitkeep files
                    if ttl_file.name != ".gitkeep":
                        self._load_ttl_file(ttl_file)

            user_files_loaded = self._files_loaded - loaded_before_user
            if user_files_loaded > 0:
                logger.info(f"Loaded {user_files_loaded} user-created individual files")

        if self._files_loaded == 0 and not self._failed_files:
            raise ValueError("No TTL files found in ontology directory")

        logger.info(f"Loaded {self._files_loaded} TTL files successfully")

        if self._failed_files:
            failures = "\n".join(
                f"  - {filename}: {error}"
                for filename, error in self._failed_files
            )
            raise ValueError(
                f"Failed to parse {len(self._failed_files)} TTL file(s):\n"
                f"{failures}"
            )

        return self.graph

    def _load_ttl_file(self, file_path: Path):
        """Parse one TTL file into the graph; track stats; record failures without raising."""
        try:
            triples_before = len(self.graph)
            start_time = time.time()

            self.graph.parse(file_path, format="turtle")

            load_time = time.time() - start_time
            triples_added = len(self.graph) - triples_before

            self._loaded_files.append((str(file_path), triples_added, load_time))
            self._total_load_time += load_time
            self._files_loaded += 1

            logger.debug(f"Loaded TTL file: {file_path} (+{triples_added} triples in {load_time:.3f}s)")

        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            self._failed_files.append((str(file_path), str(e)))

    def reload_ontology(self) -> Graph:
        """
        Discard the current graph and reload every file from scratch.

        Replaces ``self.graph`` with a fresh :class:`rdflib.Graph` and
        resets every statistics counter — ``_files_loaded``,
        ``_loaded_files``, ``_failed_files``, and ``_total_load_time``
        — so :meth:`get_statistics` reports the new load in isolation.

        All or nothing: when the load raises (a file that does not parse,
        an emptied tree), the previous graph and counters are restored
        before the error propagates, so :attr:`graph` never holds a
        partial load that the components wired to the previous graph
        disagree with.  Unlike the first :meth:`load_ontology_files`,
        whose partial graph stays inspectable, a failed reload keeps
        serving the last good one.

        Returns
        -------
        rdflib.Graph
            The reloaded graph.

        Raises
        ------
        FileNotFoundError, ValueError
            As :meth:`load_ontology_files`; the previous state is restored first.
        """
        logger.info("Reloading ontology files...")
        previous = (
            self.graph, self._files_loaded, self._loaded_files,
            self._failed_files, self._total_load_time,
        )
        self.graph = Graph()
        self._files_loaded = 0
        self._loaded_files = []
        self._failed_files = []
        self._total_load_time = 0.0
        try:
            return self.load_ontology_files()
        except Exception:
            (
                self.graph, self._files_loaded, self._loaded_files,
                self._failed_files, self._total_load_time,
            ) = previous
            logger.error("Reload failed; keeping the previously loaded graph")
            raise

    def get_graph(self) -> Graph:
        """Return the current RDF graph."""
        return self.graph

    def get_files_loaded_count(self) -> int:
        """Return the number of files successfully loaded so far."""
        return self._files_loaded

    def is_loaded(self) -> bool:
        """Return ``True`` if at least one TTL file has been loaded."""
        return self._files_loaded > 0

    def get_statistics(self) -> LoaderStatistics:
        """
        Return a nested TypedDict of loader configuration, execution, health, and perf stats.

        Intended for tests and diagnostics.  The shape is always-on and
        stable across loads; see :class:`LoaderStatistics` and the
        nested TypedDict classes for the exact key layout.

        Returns
        -------
        LoaderStatistics
            TypedDict with four top-level keys:

            - ``configuration`` → :class:`LoaderConfiguration`
              (``ontology_directory``, ``directory_exists``)
            - ``execution`` → :class:`LoaderExecution`
              (``files_loaded``, ``is_loaded``, ``graph_size``,
              ``loaded_files`` as a list of :class:`LoadedFileEntry`,
              ``failed_files`` as a list of :class:`FailedFileEntry`)
            - ``health`` → :class:`LoaderHealth`
              (``total_failures``, ``success_rate`` in ``[0, 1]``)
            - ``performance`` → :class:`LoaderPerformance`
              (``total_load_time_ms``, ``average_load_time_ms``)

        Notes
        -----
        Every counter is reset at the start of :meth:`reload_ontology`,
        so a statistics snapshot always reflects the most recent load
        in isolation.
        """
        return {
            'configuration': {
                'ontology_directory': str(self.ontology_dir),
                'directory_exists': self.ontology_dir.exists()
            },
            'execution': {
                'files_loaded': self._files_loaded,
                'is_loaded': self.is_loaded(),
                'graph_size': len(self.graph) if self.graph else 0,
                'loaded_files': [
                    {
                        'filename': filename,
                        'triples_added': triples,
                        'load_time_ms': load_time * 1000
                    }
                    for filename, triples, load_time in self._loaded_files
                ],
                'failed_files': [
                    {
                        'filename': filename,
                        'error': error
                    }
                    for filename, error in self._failed_files
                ]
            },
            'health': {
                'total_failures': len(self._failed_files),
                'success_rate': (
                    self._files_loaded / (self._files_loaded + len(self._failed_files))
                    if (self._files_loaded + len(self._failed_files)) > 0
                    else 0.0
                )
            },
            'performance': {
                'total_load_time_ms': self._total_load_time * 1000,
                'average_load_time_ms': (
                    (self._total_load_time / self._files_loaded * 1000)
                    if self._files_loaded > 0
                    else 0
                )
            }
        }

    def get_load_order(self) -> List[str]:
        """
        Return filenames in the order they were successfully loaded.

        Returns
        -------
        list of str
            Filenames (as stored by :meth:`_load_ttl_file`) in load
            order.  Failed files are **not** included.
        """
        return [filename for filename, _, _ in self._loaded_files]
