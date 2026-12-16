"""
On-disk experiment discovery and DataFrame loading for the Visualize tab.

Role
----
Bridges the saved specimen data tree (``config.specimen_roots()``) to the
plotting surface.  Discovery walks both specimen roots — the syncable tree
(honouring the machine-local ``paths.json`` relocation, e.g. an external
drive) and the restricted twin — and groups each specimen's ``raw/`` and
``processed/`` files into :class:`TestFiles` entries, each with a stamp of
its files' dates: a test that was analysed again compares unequal to its
earlier entry, so a caller that keeps loaded sources knows to read it
again.  Loading reads a single file (:class:`SourceRequest`) into a pandas
``DataFrame`` and pairs every column with its ontology-resolved series
metadata (label / unit / quantity kind), producing a
:class:`PlotDataSource`.

A processed file is read up to the test's response end
(``dyn:hasResponseEndIndex``, the operator's end of the specimen response,
set on the SHPB alignment page; 2026-12-10): the file keeps the whole
segment, the plots show the response the analysis kept.  Raw files are
the recording and are never cut.

:func:`test_values` reads what the curves of a test can be colored by
(:mod:`dynamat.ontology.query.comparison_fields`): the values of its test
and specimen records and of its processed curve.

The data model is deliberately a *single* loaded source per call, but the
Visualize widget keeps a ``list[PlotDataSource]``: the multi-file step
(overlaying several experiments) is then purely additive — it loads more
sources and iterates the same list.

Ontology Terms
--------------
Consumes the ``dyn:SeriesType`` enumeration indirectly through
:func:`dynamat.mechanical.shpb.io.series_config.get_series_metadata`,
which resolves each CSV/parquet column name (``dyn:hasDefaultColumnName``,
with ``{analysis_method}`` expanded to ``_1w`` / ``_3w`` variants) to its
``series_type`` URI, ``unit`` URI, ``quantity_kind`` URI, and
``legend_name``.  Reads ``dyn:hasResponseEndIndex`` from the test TTL
(:mod:`dynamat.mechanical.shpb.io.response_end`) and the file's
``dyn:hasChecksum`` (:mod:`dynamat.ontology.payload_checksum`),
``dyn:hasMaterial`` and ``dyn:hasSpecimenBatchID`` from the specimen TTL;
for a test's values, whatever its records hold.

Related Modules
---------------
- :mod:`dynamat.config` — ``specimen_roots()`` resolves the (possibly
  relocated) specimen directories
- :mod:`dynamat.mechanical.shpb.io.series_config` — column -> metadata map
- :mod:`dynamat.gui.widgets.visualization.visualization_widget` — the sole
  consumer
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from rdflib import Graph, URIRef

from ....config import config
from ....mechanical.shpb.io import response_end as RE
from ....mechanical.shpb.io.series_config import (
    get_series_metadata,
    get_simulation_series_metadata,
)
from ....ontology.query.calibration_experiment_loader import CalibrationExperimentLoader
from ....ontology.payload_checksum import NOT_RECORDED, FileStatus, check_file
from ....ontology.query.comparison_fields import Record, curve_values, record_values

if TYPE_CHECKING:
    from ....ontology import OntologyManager

logger = logging.getLogger(__name__)

# Filename-stem suffixes the SHPB export writes under raw/ and processed/.
_RAW_SUFFIX = "_raw"
_PROCESSED_SUFFIX = "_processed"
# Simulation stress-strain CSVs live one level deeper, under each completed
# SimRun's own processed/ folder: ``{id}_SimRun_NNN/processed/*_stress_strain.csv``.
_SIM_GLOB = "*_SimRun_*/processed/*_stress_strain.csv"

# Per-series relative uncertainty lives on each DataSeries in the saved test
# TTL, keyed by its column name — read once per source to draw the ribbon.
_DYN_NS = "https://dynamat.utep.edu/ontology#"
_PRED_COLUMN_NAME = URIRef(_DYN_NS + "hasColumnName")
_PRED_REL_UNCERTAINTY = URIRef("http://qudt.org/schema/qudt/relativeStandardUncertainty")
# Parsed records kept: those of one test, which are read for its
# uncertainty, its response end and its values.
_CACHED_RECORDS = 4
# What the test list says of a specimen, read from its ``*_specimen.ttl``.
_PRED_SPECIMEN_MATERIAL = URIRef(_DYN_NS + "hasMaterial")
_PRED_SPECIMEN_BATCH = URIRef(_DYN_NS + "hasSpecimenBatchID")
# Specimens whose material and batch are kept (two names each), so that a new
# scan parses only the records that changed.
_CACHED_SPECIMENS = 4096


@dataclass(frozen=True)
class TestFiles:
    """
    Available raw/processed files for one test within a specimen folder.

    A specimen folder may in principle hold several tests; files are
    grouped by ``test_id`` (the filename stem minus the ``_raw`` /
    ``_processed`` suffix).  Any of the three file slots may be ``None``
    when that artefact was not written.

    Attributes
    ----------
    specimen_id : str
        Folder name, e.g. ``DYNML-A356-0001``.
    test_id : str
        Shared filename stem, e.g. ``DYNML_A356_0001_SHPBTest``.
    raw_csv : Path or None
        ``raw/{test_id}_raw.csv`` if present.
    processed_csv, processed_parquet : Path or None
        ``processed/{test_id}_processed.{csv,parquet}`` if present.
    sim_csvs : tuple[Path, ...]
        The specimen's SimRun stress-strain CSVs (all completed runs).
    batch_id : str or None
        Local name of the specimen's ``dyn:hasSpecimenBatchID`` (e.g.
        ``BATCH_SS316_2025_02``), for the batch filter; ``None`` when the
        specimen TTL declares no batch.
    material : str or None
        Local name of the specimen's ``dyn:hasMaterial``; ``None`` when the
        specimen TTL declares none.
    stamp : tuple of int
        Modification times of the records and data files when they were
        discovered.
    """

    specimen_id: str
    test_id: str
    raw_csv: Path | None = None
    processed_csv: Path | None = None
    processed_parquet: Path | None = None
    sim_csvs: tuple[Path, ...] = ()
    batch_id: str | None = None
    material: str | None = None
    stamp: tuple[int, ...] = ()

    @property
    def folder(self) -> Path:
        """The specimen folder the files lie in."""
        any_file = self.processed_parquet or self.processed_csv or self.raw_csv
        # A specimen known from its simulations only: .../{run}/processed/file.csv
        return any_file.parents[1] if any_file else self.sim_csvs[0].parents[2]

    @property
    def has_raw(self) -> bool:
        """True when a ``raw/`` CSV was discovered for this test."""
        return self.raw_csv is not None

    @property
    def has_processed(self) -> bool:
        """True when a ``processed/`` CSV or parquet was discovered."""
        return self.processed_csv is not None or self.processed_parquet is not None

    @property
    def has_sim(self) -> bool:
        """True when at least one simulation result CSV was discovered."""
        return bool(self.sim_csvs)


@dataclass(eq=False)
class PlotDataSource:
    """
    One loaded experiment file ready for axis selection and plotting.

    Compared by identity: two reads of a file are two sources.

    Attributes
    ----------
    specimen_id, test_id : str
        Identity carried from the originating :class:`TestFiles`.
    kind : str
        ``"raw"``, ``"processed"`` or ``"simulation"``.
    path : Path
        The file actually read (parquet preferred over CSV for processed; the
        run's stress-strain CSV for simulation).
    dataframe : pandas.DataFrame
        Full column set as stored on disk (display units).
    column_meta : dict[str, dict]
        ``column_name -> series metadata`` for every column that the
        ontology recognises.  Columns absent from the ontology simply have
        no entry; callers fall back to the bare column name.
    run_name : str or None
        For ``kind == "simulation"``, the SimRun tag (e.g. ``"SimRun_001"``)
        the curve came from; ``None`` for experiment sources.
    values : dict
        What its curves can be colored by; see :func:`test_values`.  The
        same for every source of a test, simulations included, and empty
        for an opened file, which has no record.
    file_status : {"same", "differs", "not recorded", "missing"}
        The file against the checksum on the test's record; only reported.
    """

    specimen_id: str
    test_id: str
    kind: str
    path: Path
    dataframe: pd.DataFrame
    column_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    run_name: str | None = None
    rel_uncertainty: dict[str, float] = field(default_factory=dict)
    values: Record = field(default_factory=dict)
    file_status: FileStatus = NOT_RECORDED

    @property
    def label(self) -> str:
        """Short human tag for legends / titles, e.g. ``A356-0001 (processed)``.

        Simulation sources are tagged by run instead of kind
        (``A356-0001 SimRun_001``) so several runs of one specimen stay
        distinguishable in the legend.
        """
        short = self.specimen_id.removeprefix("DYNML-")
        if self.kind == "simulation" and self.run_name:
            return f"{short} {self.run_name}"
        return f"{short} ({self.kind})"

    def series_key(self, column: str) -> tuple[str | None, str | None]:
        """``(series_type_uri, analysis_method)`` for *column*, for cross-source alignment.

        Two columns sharing a ``series_type`` (e.g. experiment ``true_stress_1w``
        and simulation ``true_stress``, both ``dyn:TrueStress``) plot on the
        same axis; the second element distinguishes wave variants when present.
        Falls back to ``(column, None)`` for columns the ontology doesn't know.
        """
        meta = self.column_meta.get(column)
        if not meta:
            return (column, None)
        return (meta.get("series_type"), meta.get("analysis_method"))

    def uncertainty_of(self, column: str) -> float | None:
        """Relative standard uncertainty (a fraction) for *column*, or ``None``.

        Sourced from the saved test TTL's per-series
        ``qudt:relativeStandardUncertainty``; absent for raw signals, windowed
        intermediates, and simulation columns.
        """
        return self.rel_uncertainty.get(column)

    @property
    def material(self) -> str:
        """
        Material code grouping key, e.g. ``A356`` from ``DYNML-A356-0001``.

        The middle token of a ``DYNML-<material>-<NNNN>`` specimen id;
        composites keep their single combined code (``SS316A356``).  Opened
        files that don't follow the scheme fall back to the whole id so each
        forms its own group.
        """
        parts = self.specimen_id.split("-")
        if len(parts) >= 3 and parts[0] == "DYNML":
            return parts[1]
        return self.specimen_id

    @property
    def columns(self) -> list[str]:
        """Column names of the loaded frame, in file order."""
        return list(self.dataframe.columns)


class SourceRequest(NamedTuple):
    """
    One file of a test to load; see :func:`load_request`.

    Attributes
    ----------
    test : TestFiles
        The discovered entry.
    kind : str
        ``"raw"``, ``"processed"`` or ``"simulation"``.
    sim_csv : Path or None
        The run's stress-strain CSV, for ``"simulation"``.
    """

    test: TestFiles
    kind: str
    sim_csv: Path | None = None


def discover_tests() -> list[TestFiles]:
    """
    Scan both specimen roots for specimens with raw and/or processed files.

    Walks ``config.specimen_roots()`` (open/syncable root first, then the
    restricted twin), enumerating ``DYNML-*`` folders and grouping their
    ``raw/`` and ``processed/`` files by test id.  Specimens whose folders
    hold no readable raw or processed file are skipped.

    Returns
    -------
    list[TestFiles]
        Sorted by ``specimen_id`` then ``test_id``.  Only entries with at
        least one available file are returned.
    """
    by_key: dict[tuple[str, str], dict[str, Path]] = {}
    sims_by_specimen: dict[str, tuple[Path, ...]] = {}
    facts_by_specimen: dict[str, tuple[str | None, str | None]] = {}
    for root in config.specimen_roots():
        if not root.exists():
            continue
        for specimen_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            specimen_id = specimen_dir.name
            raw_dir = specimen_dir / "raw"
            proc_dir = specimen_dir / "processed"
            facts_by_specimen.setdefault(specimen_id, _read_specimen_facts(specimen_dir))

            for csv_path in sorted(raw_dir.glob(f"*{_RAW_SUFFIX}.csv")) if raw_dir.is_dir() else []:
                test_id = csv_path.stem[: -len(_RAW_SUFFIX)]
                by_key.setdefault((specimen_id, test_id), {})["raw_csv"] = csv_path

            if proc_dir.is_dir():
                for parq in sorted(proc_dir.glob(f"*{_PROCESSED_SUFFIX}.parquet")):
                    test_id = parq.stem[: -len(_PROCESSED_SUFFIX)]
                    by_key.setdefault((specimen_id, test_id), {})["processed_parquet"] = parq
                for csv_path in sorted(proc_dir.glob(f"*{_PROCESSED_SUFFIX}.csv")):
                    test_id = csv_path.stem[: -len(_PROCESSED_SUFFIX)]
                    by_key.setdefault((specimen_id, test_id), {})["processed_csv"] = csv_path

            # Simulation curves live in each SimRun's own processed/ subfolder.
            sims = tuple(sorted(specimen_dir.glob(_SIM_GLOB)))
            if sims:
                sims_by_specimen[specimen_id] = sims_by_specimen.get(specimen_id, ()) + sims

    tests = [
        TestFiles(
            specimen_id=specimen_id,
            test_id=test_id,
            sim_csvs=sims_by_specimen.get(specimen_id, ()),
            **slots,
        )
        for (specimen_id, test_id), slots in by_key.items()
    ]
    # A specimen may have simulation curves but no raw/processed experiment
    # file yet — still surface it so the sim is reachable.
    specimens_with_entries = {t.specimen_id for t in tests}
    for specimen_id, sims in sims_by_specimen.items():
        if specimen_id not in specimens_with_entries:
            tests.append(
                TestFiles(
                    specimen_id=specimen_id,
                    test_id=specimen_id,
                    sim_csvs=sims,
                )
            )
    for i, test in enumerate(tests):
        material, batch_id = facts_by_specimen[test.specimen_id]
        tests[i] = replace(test, material=material, batch_id=batch_id, stamp=_stamp(test))
    tests.sort(key=lambda t: (t.specimen_id, t.test_id))
    logger.info("Discovered %d test(s) with plottable data", len(tests))
    return tests


def _stamp(test: TestFiles) -> tuple[int, ...]:
    """Modification times of the files *test* is shown from; 0 for a missing one."""
    def mtime(path: Path | None) -> int:
        try:
            return path.stat().st_mtime_ns if path else 0
        except OSError:
            return 0

    return tuple(mtime(path) for path in (
        test.folder / f"{test.test_id}.ttl",
        test.folder / f"{test.specimen_id}_specimen.ttl",
        test.raw_csv, test.processed_csv, test.processed_parquet, *test.sim_csvs,
    ))


def _read_specimen_facts(specimen_dir: Path) -> tuple[str | None, str | None]:
    """Material and batch of the specimen, from its ``*_specimen.ttl``."""
    ttl = next(specimen_dir.glob("*_specimen.ttl"), None)
    if ttl is None:
        return None, None
    stat = ttl.stat()
    return _parse_specimen_facts(ttl, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=_CACHED_SPECIMENS)
def _parse_specimen_facts(
    ttl: Path, _mtime_ns: int, _size: int,
) -> tuple[str | None, str | None]:
    """Local names of ``dyn:hasMaterial`` and ``dyn:hasSpecimenBatchID``, or ``None``."""
    try:
        graph = Graph().parse(ttl, format="turtle")
    except Exception:  # noqa: BLE001 - the test is listed without them
        logger.exception("Failed to read the material and batch from %s", ttl)
        return None, None

    def local_name(predicate: URIRef) -> str | None:
        for obj in graph.objects(None, predicate):
            if isinstance(obj, URIRef):
                return str(obj).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        return None

    return local_name(_PRED_SPECIMEN_MATERIAL), local_name(_PRED_SPECIMEN_BATCH)


def load_request(request: SourceRequest, ontology_manager: OntologyManager) -> PlotDataSource:
    """
    Read the file *request* names.

    Parameters
    ----------
    request : SourceRequest
        What to load.
    ontology_manager : OntologyManager
        Shared manager used to resolve column -> series metadata.

    Returns
    -------
    PlotDataSource

    Raises
    ------
    ValueError, OSError
        If the file is absent or cannot be read.

    See Also
    --------
    load_source, load_sim_source
    """
    if request.kind == "simulation":
        return load_sim_source(request.test.specimen_id, request.sim_csv, ontology_manager)
    return load_source(request.test, request.kind, ontology_manager)


def load_sim_source(
    specimen_id: str,
    csv_path: Path,
    ontology_manager: OntologyManager,
) -> PlotDataSource:
    """
    Read one SimRun's stress-strain CSV into a :class:`PlotDataSource`.

    Parameters
    ----------
    specimen_id : str
        The owning specimen folder id (used for the legend tag + run name).
    csv_path : Path
        ``{id}_SimRun_NNN/processed/{id}_Sim_NNN_stress_strain.csv``.
    ontology_manager : OntologyManager
        Resolves the sim CSV's base column names to their series metadata via
        :func:`get_simulation_series_metadata` — the same ``series_type`` URIs
        the experiment columns carry, so the curves share an axis.

    Returns
    -------
    PlotDataSource
        ``kind == "simulation"``; ``run_name`` is the ``SimRun_NNN`` tag.

    Raises
    ------
    OSError
        If the CSV cannot be read.
    """
    df = pd.read_csv(csv_path)
    sim_meta = get_simulation_series_metadata(ontology_manager)
    column_meta = {col: sim_meta[col] for col in df.columns if col in sim_meta}
    # csv -> .../{id}_SimRun_NNN/processed/file.csv ; run folder is parents[1].
    run_name = csv_path.parents[1].name.removeprefix(f"{specimen_id}_")
    return PlotDataSource(
        specimen_id=specimen_id,
        test_id=run_name,
        kind="simulation",
        path=csv_path,
        dataframe=df,
        column_meta=column_meta,
        run_name=run_name,
    )


def load_source(
    test: TestFiles,
    kind: str,
    ontology_manager: OntologyManager,
) -> PlotDataSource:
    """
    Read one file of *test* into a :class:`PlotDataSource`.

    Parameters
    ----------
    test : TestFiles
        The discovered entry to load from.
    kind : str
        ``"raw"`` or ``"processed"``.  For ``"processed"`` the parquet file
        is preferred (faster, typed); CSV is the fallback; its rows stop
        at the test's response end when the test TTL records one.
    ontology_manager : OntologyManager
        Shared manager used to resolve column -> series metadata.

    Returns
    -------
    PlotDataSource

    Raises
    ------
    ValueError
        If *kind* is unknown or the requested artefact is absent.
    """
    if kind == "raw":
        path = test.raw_csv
    elif kind == "processed":
        path = test.processed_parquet or test.processed_csv
    else:
        raise ValueError(f"Unknown source kind: {kind!r}")

    if path is None:
        raise ValueError(f"No {kind} file available for {test.test_id}")

    df = _read_frame(path)

    series_meta = get_series_metadata(ontology_manager)
    column_meta = {col: series_meta[col] for col in df.columns if col in series_meta}

    # Per-series relative uncertainty from the saved test TTL (specimen-folder
    # top level, named after the test id), keyed by column name.
    test_ttl = path.parents[1] / f"{test.test_id}.ttl"
    record = _read_record(test_ttl)
    rel_unc = load_series_uncertainty(test_ttl)
    if kind == "processed":
        # The response the analysis kept (the file holds the whole segment).
        df = RE.cut_frame(df, RE.read_response_end(record))

    return PlotDataSource(
        specimen_id=test.specimen_id,
        test_id=test.test_id,
        kind=kind,
        path=path,
        dataframe=df,
        column_meta=column_meta,
        rel_uncertainty=rel_unc,
        file_status=check_file(path, record),
    )


def test_values(test: TestFiles, ontology_manager: OntologyManager) -> Record:
    """
    What the curves of *test* can be colored by.

    The values of its test and specimen records, and the strain rate, peak
    stress and maximum strain of its processed curve: the columns and the
    loading window a calibration uses when it sets no limits of its own.

    Parameters
    ----------
    test : TestFiles
        The discovered entry.
    ontology_manager : OntologyManager
        Says which properties count, and holds the catalog entries.

    Returns
    -------
    dict
        See :mod:`dynamat.ontology.query.comparison_fields`.  Without the
        values of a file that is missing or cannot be read.
    """
    path = test.processed_parquet or test.processed_csv
    record = _read_record(test.folder / f"{test.test_id}.ttl")
    specimen = _read_record(test.folder / f"{test.specimen_id}_specimen.ttl")
    values = record_values(ontology_manager, record, _DYN_NS + test.test_id, None)
    values |= record_values(
        ontology_manager, specimen, None, _DYN_NS + test.specimen_id.replace("-", "_"))
    if path is None:
        return values

    try:
        frame = RE.cut_frame(_read_frame(path), RE.read_response_end(record))
    except (ValueError, OSError) as exc:
        logger.warning("Cannot read the curve values of %s: %s", path, exc)
        return values
    loader = CalibrationExperimentLoader
    time = loader.TIME_COL if loader.TIME_COL in frame else loader.TIME_COL_FALLBACK
    curve = (loader.STRESS_COL, loader.STRAIN_COL, loader.STRAIN_RATE_COL)
    if len(frame) and frame.columns.isin([time, *curve]).sum() == 1 + len(curve):
        stress, strain, rate = (frame[c].to_numpy() for c in curve)
        start, end = loader.detect_loading_window(stress, frame[time].to_numpy())
        rows = np.arange(len(frame))
        values |= curve_values(stress, strain, rate, (rows >= start) & (rows <= end))
    return values


def _read_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _read_record(path: Path) -> Graph:
    """The record at *path*; an empty graph when it is missing or unreadable."""
    if not path.exists():
        return Graph()
    stat = path.stat()
    return _parse_record(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=_CACHED_RECORDS)
def _parse_record(path: Path, _mtime_ns: int, _size: int) -> Graph:
    """Parse *path* once per version of the file."""
    try:
        return Graph().parse(path, format="turtle")
    except Exception as exc:  # the curve is still shown, without what its record adds
        logger.warning("Cannot read %s: %s", path, exc)
        return Graph()


def load_series_uncertainty(ttl_path: Path) -> dict[str, float]:
    """
    Read per-series relative uncertainty from a saved test TTL.

    Each ``dyn:DataSeries`` carries a scalar ``qudt:relativeStandardUncertainty``
    (a fraction, e.g. ``0.0305`` for 3.05%) and a ``dyn:hasColumnName``; this
    maps the latter to the former so the Visualize tab can draw a proportional
    ``y ± |y|·u`` ribbon around a plotted series.

    Parameters
    ----------
    ttl_path : Path
        The specimen's test TTL (e.g. ``…/DYNML_SS316_0009_SHPBTest.ttl``).

    Returns
    -------
    dict[str, float]
        ``column_name -> relative_uncertainty``.  Empty when the file is
        absent or unparseable, or for columns without an uncertainty (raw
        signals, windowed intermediates) — those simply have no entry.
    """
    graph = _read_record(ttl_path)
    out: dict[str, float] = {}
    for subject, column in graph.subject_objects(_PRED_COLUMN_NAME):
        unc = next(graph.objects(subject, _PRED_REL_UNCERTAINTY), None)
        if unc is None:
            continue
        try:
            out[str(column)] = float(unc)
        except (TypeError, ValueError):
            logger.debug("Non-numeric uncertainty on %s: %r", column, unc)
    return out
