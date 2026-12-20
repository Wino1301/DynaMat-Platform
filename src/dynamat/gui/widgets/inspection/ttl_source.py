"""
On-disk TTL discovery and graph loading for the Inspect tab.

Role
----
The TTL twin of :mod:`dynamat.gui.widgets.visualization.data_source`.  Where
that module discovers numeric ``raw/`` and ``processed/`` data files, this one
discovers the **metadata** TTL files saved across each specimen folder — the
top-level ``*_specimen.ttl`` plus every test / activity TTL, *including those
nested in per-activity subfolders* (``*_ModelGen_*/``, ``*_SimRun_*/``) — and
parses a selected set of them into a single merged :class:`rdflib.Graph` for
the inspector to walk.

Discovery walks both specimen roots returned by ``config.specimen_roots()``
(the syncable tree, honouring the machine-local ``paths.json`` relocation, and
the restricted twin), grouping each specimen's TTL files under one
:class:`SpecimenTtls` entry — one entry per specimen, the natural shape for the
left-hand selection tree (specimen -> category -> file leaves).

Cross-tree traversal
--------------------
The simulation / model activities reference entities that live in *other* data
trees — a Johnson-Cook calibration card under ``calibration/``, a lattice
design under ``lattice_designs/``.  :func:`build_subject_index` maps every
subject URI across all data roots to the file that defines it, so the inspector
can resolve a ``prov:used dyn:JCPINN_SS316_001_CalibCard`` link to its file and
load it on demand.

Ontology Terms
--------------
- ``prov:used`` — the cross-file link this module resolves to a file on
  disk, so the Inspect tab can navigate from an activity to the
  calibration card it consumed

Referenced individuals (calibration cards, models) are resolved by URI
local-name rather than by class, so no class URI is looked up here.

Related Modules
---------------
- :mod:`dynamat.config` — ``specimen_roots()`` + the calibration / lattice /
  batch / individual roots used to build the cross-tree subject index
- :mod:`dynamat.ontology.kept_analyses` — the walk, which leaves out the
  copies kept for saved runs
- :mod:`dynamat.gui.widgets.inspection.ttl_model` — consumes the loaded graph
- :mod:`dynamat.gui.widgets.visualization.data_source` — the numeric-data twin
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from ....config import config
from ....ontology.kept_analyses import record_files

logger = logging.getLogger(__name__)

# The specimen metadata file carries this stem suffix; surfaced first in the
# per-specimen file list so it heads the selection tree.
_SPECIMEN_SUFFIX = "_specimen"

# Folder names whose contents are numeric data, never metadata TTLs.  A TTL
# found under any of these path segments is skipped during discovery.
_DATA_SUBDIRS = frozenset({"raw", "processed"})

# Display categories for the grouped left tree, in presentation order.  The
# classification is a filename heuristic (cheap — discovery parses nothing);
# the authoritative rdf:type-driven structure lives in the activity view.
CATEGORY_SPECIMEN = "Specimen"
CATEGORY_TESTS = "Mechanical Tests"
CATEGORY_MODELS = "Models"
CATEGORY_SIMULATIONS = "Simulations"
CATEGORY_OTHER = "Other"
CATEGORY_ORDER = (
    CATEGORY_SPECIMEN,
    CATEGORY_TESTS,
    CATEGORY_MODELS,
    CATEGORY_SIMULATIONS,
    CATEGORY_OTHER,
)


def categorize(path: Path) -> str:
    """
    Bucket a metadata TTL into a left-tree display category by filename.

    A heuristic over the project's stable naming conventions (``_specimen``,
    ``*Test*``, ``*Model*``, ``*Sim*``); used only to group the selection tree.
    The activity view derives structure from ``rdf:type`` instead.

    Parameters
    ----------
    path : Path
        A metadata ``*.ttl`` file.

    Returns
    -------
    str
        One of the ``CATEGORY_*`` constants.
    """
    stem = path.stem
    lower = stem.lower()
    if stem.endswith(_SPECIMEN_SUFFIX):
        return CATEGORY_SPECIMEN
    if "test" in lower or "_shpb" in lower or "elastic" in lower:
        return CATEGORY_TESTS
    if "model" in lower:  # ModelGen + Model both belong with the models
        return CATEGORY_MODELS
    if "sim" in lower:  # SimRun + Sim
        return CATEGORY_SIMULATIONS
    return CATEGORY_OTHER


@dataclass(frozen=True)
class SpecimenTtls:
    """
    All TTL metadata files discovered for one specimen folder.

    Attributes
    ----------
    specimen_id : str
        Folder name, e.g. ``DYNML-A356-0001``.
    ttl_files : tuple[Path, ...]
        The specimen's metadata ``*.ttl`` files, gathered recursively (the
        top-level specimen + test files plus the activity TTLs nested in
        ``*_ModelGen_*/`` and ``*_SimRun_*/`` subfolders), excluding the
        ``raw/`` and ``processed/`` data subtrees.  The ``*_specimen.ttl``
        file, when present, is ordered first; the rest follow by category
        order then name.
    """

    specimen_id: str
    ttl_files: tuple[Path, ...]

    @property
    def short_id(self) -> str:
        """Specimen id without the ``DYNML-`` prefix, for compact tree labels."""
        return self.specimen_id.removeprefix("DYNML-")

    def by_category(self) -> list[tuple[str, tuple[Path, ...]]]:
        """Group ``ttl_files`` into ``(category, files)`` pairs in display order.

        Empty categories are omitted, so a specimen with no simulations simply
        has no Simulations group.
        """
        buckets: dict[str, list[Path]] = {}
        for path in self.ttl_files:
            buckets.setdefault(categorize(path), []).append(path)
        return [
            (cat, tuple(buckets[cat]))
            for cat in CATEGORY_ORDER
            if cat in buckets
        ]


def _is_data_path(path: Path, root: Path) -> bool:
    """True if *path* sits under a ``raw/`` or ``processed/`` segment below *root*."""
    rel = path.relative_to(root)
    return any(part in _DATA_SUBDIRS for part in rel.parts)


def _ordered_ttls(specimen_dir: Path) -> tuple[Path, ...]:
    """Return the folder's metadata ``*.ttl`` files (recursive), specimen first.

    Recurses into per-activity subfolders so model-generation and simulation
    TTLs are discovered, but skips anything under a ``raw/`` or ``processed/``
    data subtree, and the analyses kept for saved runs.  Sorted by (specimen-first, category order, name).
    """
    files = [
        p
        for p in record_files(specimen_dir)
        if not _is_data_path(p, specimen_dir)
    ]

    def _sort_key(p: Path) -> tuple[int, int, str]:
        is_specimen = 0 if p.stem.endswith(_SPECIMEN_SUFFIX) else 1
        try:
            cat_rank = CATEGORY_ORDER.index(categorize(p))
        except ValueError:  # pragma: no cover - categorize always returns a known cat
            cat_rank = len(CATEGORY_ORDER)
        return (is_specimen, cat_rank, p.name)

    return tuple(sorted(files, key=_sort_key))


def discover_ttls() -> list[SpecimenTtls]:
    """
    Scan both specimen roots for specimens that have saved TTL metadata.

    Walks ``config.specimen_roots()`` (open/syncable root first, then the
    restricted twin), enumerating ``DYNML-*`` folders and collecting their
    metadata ``*.ttl`` files *recursively* (top-level plus activity subfolders).
    Folders with no TTL file are skipped.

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


def _index_roots() -> list[Path]:
    """All data roots whose TTLs the cross-tree subject index should cover.

    Specimen trees (so a model/sim in another specimen folder resolves) plus
    the calibration, lattice-design, batch and user-individual trees that hold
    the entities specimen activities reference (cards, designs, batches).
    """
    roots = list(config.specimen_roots())
    roots += [
        config.CALIBRATION_DIR,
        config.RESTRICTED_CALIBRATION_DIR,
        config.LATTICE_DESIGNS_DIR,
        config.RESTRICTED_LATTICE_DESIGNS_DIR,
        config.BATCHES_DIR,
        config.RESTRICTED_BATCHES_DIR,
        config.USER_INDIVIDUALS_DIR,
        config.RESTRICTED_INDIVIDUALS_DIR,
    ]
    return roots


def build_subject_index(roots: Iterable[Path] | None = None) -> dict[str, Path]:
    """
    Map every subject URI across the data trees to the file that defines it.

    Powers cross-file navigation: a ``prov:used`` link to a calibration card or
    a ``usedDesign`` link to a lattice design resolves to the TTL holding it,
    which the inspector then loads on demand.  A subject that carries an
    ``rdf:type`` triple is treated as *defined* in that file and wins over a
    file that merely references it (e.g. a specimen URI is "defined" in its
    ``_specimen.ttl``, not in a ``SimRun`` TTL that adds one predicate to it).

    Parameters
    ----------
    roots : Iterable[Path], optional
        Data roots to scan; defaults to :func:`_index_roots`.  Non-existent
        roots are skipped.  Files that fail to parse are logged and skipped.

    Returns
    -------
    dict[str, Path]
        Full subject-URI string -> defining ``*.ttl`` path.
    """
    if roots is None:
        roots = _index_roots()

    index: dict[str, Path] = {}
    typed: set[str] = set()
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for ttl in sorted(record_files(root)):
            try:
                graph = Graph().parse(ttl, format="turtle")
            except Exception:  # noqa: BLE001 - skip malformed, keep indexing
                logger.exception("Failed to index TTL file %s", ttl)
                continue
            typed_here = {str(s) for s in graph.subjects(RDF.type, None) if isinstance(s, URIRef)}
            for subj in graph.subjects():
                if not isinstance(subj, URIRef):
                    continue
                key = str(subj)
                if key in typed:
                    continue  # already have a definitional file
                if key in typed_here:
                    index[key] = ttl
                    typed.add(key)
                else:
                    index.setdefault(key, ttl)
    logger.info("Indexed %d subject URIs across data trees", len(index))
    return index
