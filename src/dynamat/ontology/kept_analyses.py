"""
Kept analyses: the exact test files a saved run was computed from.

Role
----
A test keeps one current analysis: analysing it again overwrites its
record and its processed files.  A calibration, a bounds card or a
simulation depends on the version it read, so saving one keeps a copy of
that version (:func:`keep_run_inputs`) inside the specimen's folder::

    <specimen>/analyses/<YYYYMMDD>_<first 8 of the CSV's checksum>/
        <test>.ttl                      the whole test record
        processed/<test>_processed.csv  the file the run read

The date is the day of the analysis.  There is one copy per version,
however many runs read it, and none of a version no saved run read.  The
layout is the specimen folder's own, so the readers of a processed file
(its record, its response end) work on a copy too.

A copy is history: it is never analysed again, never counted by the
consensus and never listed as a test.  :func:`record_files` is the walk
every recursive search of the data tree uses, and it does not enter
``analyses/``.

The test's own record describes the copies (:func:`add_kept_versions`,
called when the test is analysed again), so a run's link to a file that
has been replaced still leads to a checksum, a path and an analysis run.

Ontology Terms
--------------
- ``prov:qualifiedUsage`` -- run -> the file it read and its checksum then
- ``dyn:hasAnalysis`` / ``prov:endedAtTime`` -- test -> the analysis that
  made the version, and its day
- ``dyn:AnalysisFile`` / ``dyn:hasFilePath`` / ``prov:wasGeneratedBy`` --
  the kept version, as the test's current record describes it

Related Modules
---------------
- :mod:`dynamat.ontology.payload_checksum` -- checksums and file names
- :mod:`dynamat.ontology.run_inputs` -- the links a run writes
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- carries the kept
  versions into a new record
- ``tools/gitea/data-repo/.gitattributes.template`` -- the copied CSVs go
  to Git LFS

Notes
-----
Three tools read the copies on purpose: renumbering a specimen
(``sync.reconcile``) renames them with it, merging two data trees carries
them over, and ``tools/validate_export_boundary.py`` checks them, because
a copy in the synced tree is published like any other file.

Public API
----------
- :data:`KEPT_DIR` / :func:`record_files`
- :class:`KeptInputs` / :func:`keep_run_inputs` / :func:`kept_copies`
- :func:`add_kept_versions`
"""

from __future__ import annotations

import fnmatch
import logging
import os
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import PROV, RDF, XSD

from .payload_checksum import (
    DYN,
    digest_bytes,
    digest_file,
    name_of_test,
    processed_file_name,
    read_used_files,
    recorded_checksums,
    shorten_names,
    version_of,
)

logger = logging.getLogger(__name__)

#: The folder of a specimen that holds its kept analyses.
KEPT_DIR = "analyses"

_PROCESSED_DIR = "processed"


# ----------------------------------------------------------------------
# The shared walk
# ----------------------------------------------------------------------

def record_files(root: Path, pattern: str = "*.ttl") -> Iterator[Path]:
    """
    Yield the files under *root* that match *pattern*, kept analyses left out.

    The file set of ``root.rglob(pattern)`` without the ``analyses/``
    folders, walked with :func:`os.scandir`, which halves the listing cost
    on the real data tree (its folders are dominated by CSV data files).
    Symlinked directories are not followed.  A missing or unreadable
    directory yields nothing (logged at DEBUG).

    Parameters
    ----------
    root : pathlib.Path
        Directory to walk.  One inside a kept analysis is walked like any
        other: only the ``analyses/`` folders below *root* are left out.
    pattern : str, optional
        File name pattern (:mod:`fnmatch`: case-insensitive on Windows, as
        ``Path.rglob`` is).

    Yields
    ------
    pathlib.Path
        In no particular order.
    """
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError as exc:
            logger.debug("Cannot list %s: %s", directory, exc)
            continue
        for entry in entries:
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                if entry.name != KEPT_DIR:
                    stack.append(Path(entry.path))
            elif fnmatch.fnmatch(entry.name, pattern):
                yield Path(entry.path)


# ----------------------------------------------------------------------
# Keeping what a run read
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class KeptInputs:
    """
    The kept copies behind one run.

    Attributes
    ----------
    folders : tuple of pathlib.Path
        The copy of each file the run read, made now or before.
    missing : tuple of str
        File nodes the run read that have no copy and cannot get one: the
        file changed since, or its record does not describe it.
    """

    folders: tuple[Path, ...] = ()
    missing: tuple[str, ...] = ()


def keep_run_inputs(run_folder: Path) -> KeptInputs:
    """
    Keep a copy of every test file a saved run read.

    Call it once the run is saved, so a run that was refused leaves no
    copy.  A version that has its copy is left alone.  Never raises for a
    version that cannot be kept: the run is saved, and the caller may say
    so.

    Parameters
    ----------
    run_folder : pathlib.Path
        The folder of the run; its records name the files and their
        checksums (``prov:qualifiedUsage``).

    Returns
    -------
    KeptInputs
    """
    folders, missing = [], []
    for file_uri, digest in sorted(_files_read_by(run_folder).items()):
        try:
            folder = _find_copy(file_uri, digest) or _make_copy(file_uri, digest)
        except Exception as exc:  # the run is saved: a copy never undoes that
            logger.error("Keeping %s failed: %s", file_uri, exc, exc_info=True)
            folder = None
        if folder is None:
            missing.append(file_uri)
        else:
            folders.append(folder)
    if missing:
        logger.warning("%s: no copy of the version it read could be kept for %s", Path(run_folder).name,
                       shorten_names([name_of_test(uri) for uri in missing]))
    return KeptInputs(tuple(folders), tuple(missing))


def kept_copies(run_folder: Path) -> list[Path]:
    """
    Return the kept copies of the files a saved run read.

    What a push of the run takes along.  Nothing is made or verified.

    Parameters
    ----------
    run_folder : pathlib.Path
        The folder of the run.

    Returns
    -------
    list of pathlib.Path
        The copies' folders; empty for a run that recorded no files.
    """
    return [folder for uri, digest in sorted(_files_read_by(run_folder).items())
            for folder in _copies_named(uri, digest)]


def _files_read_by(run_folder: Path) -> dict[str, str]:
    """The files a run's records name, by node -> checksum as read."""
    used: dict[str, str] = {}
    for path in sorted(Path(run_folder).glob("*.ttl")):
        record = Graph().parse(path, format="turtle")
        for activity in set(record.subjects(PROV.qualifiedUsage)):
            used.update(read_used_files(record, activity))
    return used


def _specimen_dir(test_name: str) -> Path:
    """The specimen folder of a test (``DYNML_SS316_0040_SHPBTest`` -> ``DYNML-SS316-0040``)."""
    from dynamat.config import config

    return config.resolve_specimen_dir(test_name.removesuffix("_SHPBTest").replace("_", "-"))


def _processed_csv(folder: Path, test_name: str) -> Path:
    """Where a test's processed CSV is, in its specimen's folder and in a kept copy alike."""
    return folder / _PROCESSED_DIR / f"{test_name}_processed.csv"


def _copies_named(file_uri: str, digest: str) -> list[Path]:
    """The kept folders named after *digest* that hold the file's test."""
    test_name = name_of_test(file_uri)
    pattern = f"{KEPT_DIR}/*_{version_of(digest)}"
    return [folder for folder in sorted(_specimen_dir(test_name).glob(pattern))
            if _processed_csv(folder, test_name).is_file()]


def _find_copy(file_uri: str, digest: str) -> Path | None:
    """The kept copy that holds exactly the bytes of *digest*, if there is one."""
    test_name = name_of_test(file_uri)
    for folder in _copies_named(file_uri, digest):
        if digest_file(_processed_csv(folder, test_name)) == digest:
            return folder
    return None


def _make_copy(file_uri: str, digest: str) -> Path | None:
    """
    Copy a test's current CSV and record, if they are the version the run read.

    Returns
    -------
    pathlib.Path or None
        ``None`` when the CSV has other bytes now, or when the record does
        not describe these bytes: what it says about the analysis would be
        about another version.
    """
    test_name = name_of_test(file_uri)
    specimen_dir = _specimen_dir(test_name)
    csv_path = _processed_csv(specimen_dir, test_name)
    record_path = specimen_dir / f"{test_name}.ttl"
    if not (csv_path.is_file() and record_path.is_file()):
        return None
    # Both are read once and written from memory, so a copy never mixes
    # two versions, whatever is saved meanwhile.
    csv, text = csv_path.read_bytes(), record_path.read_bytes()
    record = Graph().parse(data=text, format="turtle")
    if digest_bytes(csv) != digest or digest not in recorded_checksums(csv_path, record):
        return None
    analysis = record.value(DYN[test_name], DYN.hasAnalysis)
    ended = record.value(analysis, PROV.endedAtTime) if analysis is not None else None
    if ended is None:
        return None
    day = str(ended)[:10].replace("-", "")
    target = specimen_dir / KEPT_DIR / f"{day}_{version_of(digest)}"
    _write_copy(target, {record_path.relative_to(specimen_dir): text,
                         csv_path.relative_to(specimen_dir): csv})
    kept = _find_copy(file_uri, digest)
    if kept is not None:
        logger.info("Kept the analysis of %s that a run read: %s", test_name, kept)
    return kept


def _write_copy(target: Path, files: dict[Path, bytes]) -> None:
    """
    Write *files* into a new folder *target*, which appears complete or not at all.

    A *target* that exists by then (another run saved at the same moment)
    is left as it is.
    """
    staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}")
    try:
        for relative, content in files.items():
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        staging.rename(target)
    except OSError:
        if not target.is_dir():
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# ----------------------------------------------------------------------
# Kept versions in the test's current record
# ----------------------------------------------------------------------

def add_kept_versions(record: Graph, test_node: URIRef, specimen_dir: Path) -> int:
    """
    Describe a test's kept analyses in its new record.

    Each kept version gives its file node, at its path under
    ``analyses/``, and the analysis run that made it.  They are not linked
    from the test, whose ``dyn:hasAnalysis`` and ``dyn:hasAnalysisFile``
    name the current analysis.

    The file node carries no ``dyn:hasFileName``: the current file has the
    same name, and is found by it.

    Parameters
    ----------
    record : rdflib.Graph
        The test's new record, complete; mutated.
    test_node : URIRef
        The test.
    specimen_dir : pathlib.Path
        The specimen's folder.

    Returns
    -------
    int
        How many kept versions were described.
    """
    test_name = str(test_node).rsplit("#", 1)[-1]
    described = 0
    for path in sorted(Path(specimen_dir).glob(f"{KEPT_DIR}/*/{test_name}.ttl")):
        csv_path = _processed_csv(path.parent, test_name)
        try:
            kept = Graph().parse(path, format="turtle")
        except Exception as exc:  # a damaged copy must not stop a new analysis
            logger.error("Kept record %s cannot be read: %s", path, exc)
            continue
        analysis = kept.value(test_node, DYN.hasAnalysis)
        if analysis is not None and (analysis, RDF.type, None) not in record:
            for triple in kept.cbd(analysis):
                record.add(triple)
        for digest in recorded_checksums(csv_path, kept):
            node = DYN[processed_file_name(test_name, "csv", digest)]
            if (node, RDF.type, None) in record:
                continue  # analysed again with the same result: the current file
            for triple in kept.triples((node, None, None)):
                record.add(triple)
            record.remove((node, DYN.hasFileName, None))
            relative = csv_path.relative_to(specimen_dir).as_posix()
            record.set((node, DYN.hasFilePath, Literal(relative, datatype=XSD.string)))
        described += 1
    return described
