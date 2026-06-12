"""
On-disk experiment discovery and DataFrame loading for the Visualize tab.

Role
----
Bridges the saved specimen data tree (``config.specimen_roots()``) to the
plotting surface.  Discovery walks both specimen roots — the syncable tree
(honouring the machine-local ``paths.json`` relocation, e.g. an external
drive) and the restricted twin — and groups each specimen's ``raw/`` and
``processed/`` files into :class:`TestFiles` entries.  Loading reads a
single file into a pandas ``DataFrame`` and pairs every column with its
ontology-resolved series metadata (label / unit / quantity kind), producing
a :class:`PlotDataSource`.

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
``legend_name``.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from ....config import config
from ....mechanical.shpb.io.series_config import get_series_metadata

if TYPE_CHECKING:
    from ....ontology import OntologyManager

logger = logging.getLogger(__name__)

# Filename-stem suffixes the SHPB export writes under raw/ and processed/.
_RAW_SUFFIX = "_raw"
_PROCESSED_SUFFIX = "_processed"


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
    """

    specimen_id: str
    test_id: str
    raw_csv: Path | None = None
    processed_csv: Path | None = None
    processed_parquet: Path | None = None

    @property
    def has_raw(self) -> bool:
        return self.raw_csv is not None

    @property
    def has_processed(self) -> bool:
        return self.processed_csv is not None or self.processed_parquet is not None


@dataclass
class PlotDataSource:
    """
    One loaded experiment file ready for axis selection and plotting.

    Attributes
    ----------
    specimen_id, test_id : str
        Identity carried from the originating :class:`TestFiles`.
    kind : str
        ``"raw"`` or ``"processed"``.
    path : Path
        The file actually read (parquet preferred over CSV for processed).
    dataframe : pandas.DataFrame
        Full column set as stored on disk (display units).
    column_meta : dict[str, dict]
        ``column_name -> series metadata`` for every column that the
        ontology recognises.  Columns absent from the ontology simply have
        no entry; callers fall back to the bare column name.
    """

    specimen_id: str
    test_id: str
    kind: str
    path: Path
    dataframe: pd.DataFrame
    column_meta: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Short human tag for legends / titles, e.g. ``A356-0001 (processed)``."""
        short = self.specimen_id.removeprefix("DYNML-")
        return f"{short} ({self.kind})"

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
        return list(self.dataframe.columns)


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
    for root in config.specimen_roots():
        if not root.exists():
            continue
        for specimen_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            specimen_id = specimen_dir.name
            raw_dir = specimen_dir / "raw"
            proc_dir = specimen_dir / "processed"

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

    tests = [
        TestFiles(specimen_id=specimen_id, test_id=test_id, **slots)
        for (specimen_id, test_id), slots in by_key.items()
    ]
    tests.sort(key=lambda t: (t.specimen_id, t.test_id))
    logger.info("Discovered %d test(s) with plottable data", len(tests))
    return tests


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
        is preferred (faster, typed); CSV is the fallback.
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

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    series_meta = get_series_metadata(ontology_manager)
    column_meta = {col: series_meta[col] for col in df.columns if col in series_meta}

    return PlotDataSource(
        specimen_id=test.specimen_id,
        test_id=test.test_id,
        kind=kind,
        path=path,
        dataframe=df,
        column_meta=column_meta,
    )
