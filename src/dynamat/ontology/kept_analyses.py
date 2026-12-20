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

A test can be analysed again between a run reading it and the run being
saved.  Its version is gone then, and nothing can be kept: the run is
saved without a link to that file, and still lists the test.

A copy can also fail while its version is still the current file (a full
disk, a drive that is not connected): the run is saved with its link, which
breaks when the test is analysed again.  :func:`unkept_note` gives the
sentence that tells the user of either.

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
- :func:`unkept_note`
- :func:`add_kept_versions`
"""

from __future__ import annotations

import fnmatch
import logging
import os
import shutil
import time
import uuid
from collections.abc import Collection, Iterable, Iterator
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
from .run_inputs import run_tests

logger = logging.getLogger(__name__)

#: The folder of a specimen that holds its kept analyses.
KEPT_DIR = "analyses"

_PROCESSED_DIR = "processed"

#: Seconds to keep trying to rename a new copy, and between two tries.  Windows
#: refuses it while another program (a virus scanner, a backup) has one of the
#: files just written open: about 1 copy in 50, for a fraction of a second.
_RENAME_PATIENCE = 5.0
_RENAME_PAUSE = 0.1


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
    replaced : tuple of str
        Those of *missing* whose version exists nowhere any more.
    """

    folders: tuple[Path, ...] = ()
    missing: tuple[str, ...] = ()
    replaced: tuple[str, ...] = ()


def keep_run_inputs(
    run_folder: Path, *, members: Iterable[Path] = (), saved_before: bool = False,
) -> KeptInputs:
    """
    Keep a copy of every test file a saved run read.

    Call it once the run is saved, so a run that was refused leaves no
    copy.  A version that has its copy is left alone.  Never raises for a
    version that cannot be kept: the run is saved.

    A version that no longer exists is taken out of the run's records:
    the file, its checksum and the analysis that made it would name
    something nobody can open.  The test stays.  A version that is still
    the current file keeps its links, whether or not it could be copied,
    and so does one whose specimen folder cannot be seen.

    Parameters
    ----------
    run_folder : pathlib.Path
        The folder of the run; its records name the files and their
        checksums (``prov:qualifiedUsage``).
    members : iterable of pathlib.Path, optional
        The folders of an ensemble's members saved with it, which read the
        same files: their records are corrected too.
    saved_before : bool, optional
        The run was saved earlier and is written again in place.  Its
        records are left as they are: their checksums say what it read.

    Returns
    -------
    KeptInputs
    """
    folders, missing, replaced = [], [], []
    for file_uri, digest in sorted(_files_read_by(run_folder).items()):
        try:
            folder = _find_copy(file_uri, digest) or _make_copy(file_uri, digest)
            if folder is None and _is_replaced(file_uri, digest):
                replaced.append(file_uri)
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
    if replaced and not saved_before:
        for folder in (run_folder, *members):
            try:
                _unlink_files(Path(folder), replaced)
            except Exception as exc:  # as above
                logger.error("%s keeps its links to replaced files: %s", folder, exc, exc_info=True)
    return KeptInputs(tuple(folders), tuple(missing), tuple(replaced))


def unkept_note(run_folder: Path) -> str:
    """
    Say which of the versions a run read have no kept copy.

    For the page that has just saved the run.  Either the file was
    replaced before the save, and the run lists the test without a link to
    it, or the copy failed, and the run's link leads to the current file
    (:func:`keep_run_inputs`).  Not for a run written before files were
    recorded, which links to none.

    Parameters
    ----------
    run_folder : pathlib.Path
        The folder of the run.

    Returns
    -------
    str
        Two sentences per case; empty when every version has its copy.
    """
    unlinked, uncopied = set(), set()
    for record, activity in _run_activities(run_folder):
        files = read_used_files(record, activity)
        linked = {name_of_test(uri) for uri in files}
        unlinked |= {name_of_test(uri) for uri in run_tests(record, activity)} - linked
        uncopied |= {name_of_test(uri) for uri, digest in files.items() if not _copies_named(uri, digest)}
    parts = []
    if unlinked:
        parts.append(f"The processed file of {_count(unlinked)} changed after this run read it: "
                     f"{shorten_names(unlinked)}. The run lists {'them' if len(unlinked) > 1 else 'it'} "
                     "without a link to a file version.")
    if uncopied:
        parts.append(f"No copy of the processed file of {_count(uncopied)} could be kept (the log says why): "
                     f"{shorten_names(uncopied)}. The run's "
                     + ("links to them break when those tests are" if len(uncopied) > 1
                        else "link to it breaks when the test is") + " analysed again.")
    return " ".join(parts)


def _count(tests: Collection[str]) -> str:
    """``1 test``, ``3 tests``."""
    return f"{len(tests)} test" + ("s" if len(tests) > 1 else "")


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


def _run_activities(run_folder: Path) -> Iterator[tuple[Graph, URIRef]]:
    """Each activity in a run's records that is informed by or uses something, with its record."""
    for path in sorted(Path(run_folder).glob("*.ttl")):
        record = Graph().parse(path, format="turtle")
        for activity in {*record.subjects(PROV.qualifiedUsage), *record.subjects(PROV.wasInformedBy)}:
            yield record, activity


def _files_read_by(run_folder: Path) -> dict[str, str]:
    """The files a run's records name, by node -> checksum as read."""
    used: dict[str, str] = {}
    for record, activity in _run_activities(run_folder):
        used.update(read_used_files(record, activity))
    return used


def _unlink_files(run_folder: Path, file_uris: Collection[str]) -> None:
    """Take files, their checksums and their analyses out of a run's records; the tests stay."""
    gone = {URIRef(uri) for uri in file_uris}
    analyses = tuple(f"{DYN[name_of_test(uri)]}_Analysis_" for uri in file_uris)
    for path in sorted(run_folder.glob("*.ttl")):
        record = Graph().parse(path, format="turtle")
        links = [triple for triple in record.triples((None, PROV.used, None)) if triple[2] in gone]
        links += [triple for triple in record.triples((None, PROV.wasInformedBy, None))
                  if str(triple[2]).startswith(analyses)]
        for activity, predicate, usage in record.triples((None, PROV.qualifiedUsage, None)):
            if record.value(usage, PROV.entity) in gone:
                links += [(activity, predicate, usage), *record.triples((usage, None, None))]
        if links:
            for triple in links:
                record.remove(triple)
            record.serialize(destination=str(path), format="turtle")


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


def _is_replaced(file_uri: str, digest: str) -> bool:
    """
    Whether the test's processed CSV has other bytes than *digest* now, or is gone.

    ``False`` when the specimen's folder cannot be seen (a drive that is
    not connected, say): that says nothing about the version.
    """
    test_name = name_of_test(file_uri)
    specimen_dir = _specimen_dir(test_name)
    csv_path = _processed_csv(specimen_dir, test_name)
    if not specimen_dir.is_dir():
        return False
    return not csv_path.is_file() or digest_file(csv_path) != digest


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
        _rename_when_free(staging, target)
    except OSError:
        if not target.is_dir():
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _rename_when_free(source: Path, target: Path) -> None:
    """
    Rename the folder *source*, waiting for a program that still has a file in it open.

    Raises
    ------
    PermissionError
        Still refused after ``_RENAME_PATIENCE`` seconds, or *target*
        appeared meanwhile.
    """
    deadline = time.monotonic() + _RENAME_PATIENCE
    while True:
        try:
            source.rename(target)
            return
        except PermissionError as exc:
            if target.is_dir() or time.monotonic() >= deadline:
                raise
            logger.debug("%s is in use, trying again: %s", source, exc)
            time.sleep(_RENAME_PAUSE)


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
