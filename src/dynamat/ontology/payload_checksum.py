"""Payload checksums: which bytes a record describes, and which ones a run read.

Role
----
A data file (a raw or processed signal CSV, its Parquet twin) lives beside
the record that describes it, and is replaced in place when its test is
analysed again.  Two checksums make a replacement visible:

- on the **file node** (``dyn:AnalysisFile``): the file as its record was
  written.  A difference means the file changed without its record (an
  outside edit, a line-ending conversion, a regeneration).
- on the **run** (a ``prov:Usage`` of a calibration activity): the file as
  the run read it.  A difference means the test was analysed again after
  the run.  The file node cannot show this, because a new analysis
  rewrites the file and describes it on a new node.

A processed file's node is named after its bytes
(:func:`processed_file_name`), so a run's link keeps naming the version it
read when the test is analysed again.

The same usage carries the other inputs a run reads: a mesh file (its
bytes, :data:`FILE_DIGEST`) and a parameter or bounds card (its values,
:data:`VALUE_DIGEST`, from :mod:`dynamat.ontology.card_digest`).  A card
forked or continued from another records the parent the same way, on a
``prov:Derivation`` (:func:`write_derivation`).  :func:`read_used_files`
returns only the test files among them: they are what kept copies and the
run-input check are about.

A comparison only ever reports.  Nothing here raises on a mismatch, and a
record without a checksum compares as :data:`NOT_RECORDED`.  Whoever
opens a data file calls :func:`check_file` (its record is at hand) or
:func:`check_saved_file` (it is not); both log one warning.  Qt-free.

Ontology Terms
--------------
- ``dyn:hasChecksum`` -- SHA-256 of the file's bytes, lowercase hexadecimal
- ``dyn:hasChecksumAlgorithm`` / ``dyn:SHA256_Checksum`` -- the algorithm
  of a file's checksum; ``dyn:SHA256_ValueDigest`` -- of a card's
- ``dyn:AnalysisFile`` -- the file node
- ``prov:used`` -- activity -> the file it read
- ``prov:qualifiedUsage`` / ``prov:Usage`` / ``prov:entity`` -- the same link
  with the checksum the file or card had then
- ``prov:wasDerivedFrom`` / ``prov:qualifiedDerivation`` /
  ``prov:Derivation`` -- card -> the card it was derived from, with that
  card's checksum then
- ``dyn:hasScoredFile`` -- a calibration's ``dyn:ValidationSet`` -> a node
  naming a file its card was scored on (``prov:entity``) and its checksum
  then; the usage's shape, off the activity

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- stamps the SHPB
  test files
- :mod:`dynamat.ontology.query.calibration_experiment_loader` -- hashes
  each processed file it reads
- :mod:`dynamat.ontology.run_inputs` -- writes a run's usages beside its
  links to the tests and their analyses
- :mod:`dynamat.ontology.kept_analyses` -- keeps the version a run read
- :mod:`dynamat.ontology.card_digest` -- the checksum of a card's values
- ``ontology/shapes/information_object_shapes.ttl`` -- ``dyn:ChecksumShape``,
  ``dyn:UsageShape`` and ``dyn:DerivationShape``

Notes
-----
SHA-256 of the raw bytes, not of the parsed numbers: anyone can check it
with ``sha256sum``, and for a Git LFS file it equals the LFS object id.
The cost is that a byte-level change that keeps every number (converted
line endings) also differs.  Parquet is the exception that needs handling:
its footer names the pandas and pyarrow versions, so a file regenerated on
another computer differs although its data do not.  :func:`check_file`
accepts such a file when its CSV twin is the recorded one and holds the
same numbers.

Public API
----------
- :data:`SAME` / :data:`DIFFERS` / :data:`NOT_RECORDED` / :data:`MISSING`
- :data:`FILE_DIGEST` / :data:`VALUE_DIGEST`
- :func:`digest_bytes` / :func:`digest_file`
- :func:`write_checksum` / :func:`read_checksums` / :func:`compare`
- :func:`processed_file_name` / :func:`without_version` / :func:`version_of`
- :func:`name_of_test` / :func:`is_test_file`
- :func:`check_file` / :func:`check_saved_file` / :func:`recorded_checksums`
- :func:`write_used_files` / :func:`write_used_values` / :func:`read_used_inputs`
  / :func:`read_used_files` / :func:`read_used_values`
- :func:`write_derivation` / :func:`read_derivations`
- :func:`write_scored_files` / :func:`read_scored_files`
- :class:`RunInputCheck` / :func:`compare_run_inputs`
- :func:`shorten_names`
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal as TypingLiteral

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import PROV, RDF, XSD

logger = logging.getLogger(__name__)

DYN = Namespace("https://dynamat.utep.edu/ontology#")

#: The algorithm of a file's checksum: SHA-256 of its bytes.
FILE_DIGEST = DYN.SHA256_Checksum
#: The algorithm of a card's checksum: SHA-256 of its values.
VALUE_DIGEST = DYN.SHA256_ValueDigest

FileStatus = TypingLiteral["same", "differs", "not recorded", "missing"]

#: The file has the bytes its checksum was taken from.
SAME: FileStatus = "same"
#: The file has other bytes.
DIFFERS: FileStatus = "differs"
#: There is no checksum to compare with (a record written before they existed).
NOT_RECORDED: FileStatus = "not recorded"
#: There is no file to compare.
MISSING: FileStatus = "missing"

# How many files a one-line summary names before it only counts them.
_MAX_NAMED = 5

# Files whose check is kept, so a file read again is neither hashed nor
# reported again until it or its record changes.
_CACHED_CHECKS = 1024

# A CSV stores 7 significant digits ("%.6e"); its Parquet twin all of them.
_CSV_PRECISION = 1e-6

# How much of its checksum a processed file's name carries: enough to tell
# the versions of one test apart (the node itself holds all 64 characters).
_VERSION_CHARS = 8

# The version at the end of a processed file's name.  Names written before
# 2026-12-19 have none.
_VERSION = re.compile(rf"(_processed_(?:csv|parquet))_[0-9a-f]{{{_VERSION_CHARS}}}$")

# What a file node's local name adds to its test's ID, version aside.
_FILE_NODE_SUFFIXES = ("_processed_parquet", "_processed_csv", "_raw_csv")


def digest_bytes(data: bytes) -> str:
    """Return the SHA-256 of *data* as lowercase hexadecimal."""
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path | str) -> str:
    """Return the SHA-256 of a file's bytes as lowercase hexadecimal."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def processed_file_name(test_name: str, file_format: str, digest: str) -> str:
    """
    Name the node of one version of a test's processed file.

    Parameters
    ----------
    test_name : str
        Local name of the test node (``DYNML_SS316_0040_SHPBTest``).
    file_format : {"csv", "parquet"}
        Which of the two processed files.
    digest : str
        The file's checksum.

    Returns
    -------
    str
        ``DYNML_SS316_0040_SHPBTest_processed_csv_1f0c9a3e``.
    """
    return f"{test_name}_processed_{file_format}_{version_of(digest)}"


def version_of(digest: str) -> str:
    """Return the part of a checksum that names a version (``1f0c9a3e``)."""
    return digest[:_VERSION_CHARS]


def name_of_test(file_uri: str) -> str:
    """
    Name the test a file node belongs to.

    Parameters
    ----------
    file_uri : str
        Full URI or local name of the node, with or without a version.

    Returns
    -------
    str
        Local name of the test node (``DYNML_SS316_0040_SHPBTest``).
    """
    name = without_version(file_uri).rsplit("#", 1)[-1]
    for suffix in _FILE_NODE_SUFFIXES:
        name = name.removesuffix(suffix)
    return name


def without_version(file_uri: str) -> str:
    """
    Name a file node whatever its version.

    Two runs that read two versions of a file compare equal on this name,
    also when one of them was saved before names carried a version.

    Returns
    -------
    str
        *file_uri* without the checksum at its end; unchanged when it has
        none.
    """
    return _VERSION.sub(r"\1", file_uri)


def is_test_file(file_uri: str) -> bool:
    """True for the node of a test's data file, of any version (not a mesh or a card)."""
    return without_version(file_uri).endswith(_FILE_NODE_SUFFIXES)


def write_checksum(
    graph: Graph, node: URIRef | BNode, digest: str, algorithm: URIRef = FILE_DIGEST,
) -> None:
    """Set *digest* as the one checksum of *node*, replacing any other."""
    graph.remove((node, DYN.hasChecksum, None))
    graph.remove((node, DYN.hasChecksumAlgorithm, None))
    graph.add((node, DYN.hasChecksum, Literal(digest, datatype=XSD.string)))
    graph.add((node, DYN.hasChecksumAlgorithm, algorithm))


def read_checksums(
    graph: Graph, node: URIRef | BNode, algorithm: URIRef = FILE_DIGEST,
) -> frozenset[str]:
    """
    Return the checksums of *algorithm* that *node* carries.

    Returns
    -------
    frozenset of str
        Empty when the node has none, or one of another algorithm (it
        cannot be compared).  One in a record; a long-lived graph that
        parsed the record again after an export can hold the old one too.
    """
    if (node, DYN.hasChecksumAlgorithm, algorithm) not in graph:
        return frozenset()
    return frozenset(str(value) for value in graph.objects(node, DYN.hasChecksum))


def compare(digest: str | None, recorded: Collection[str]) -> FileStatus:
    """
    Compare a file's digest with the recorded checksum.

    Parameters
    ----------
    digest : str or None
        The file's digest now; ``None`` when there is no file.
    recorded : collection of str
        What :func:`read_checksums` returned.

    Returns
    -------
    {"same", "differs", "not recorded", "missing"}
    """
    if not recorded:
        return NOT_RECORDED
    if digest is None:
        return MISSING
    return SAME if digest in recorded else DIFFERS


# ----------------------------------------------------------------------
# A file against its own record
# ----------------------------------------------------------------------

def check_file(path: Path, record: Graph) -> FileStatus:
    """
    Compare a data file with the checksum its record holds.

    A difference is logged as a warning; the caller goes on either way.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    record : rdflib.Graph
        The record that describes it, by ``dyn:hasFileName``.

    Returns
    -------
    {"same", "differs", "not recorded", "missing"}
    """
    recorded = recorded_checksums(path, record)
    if not recorded:
        return NOT_RECORDED
    status = compare(digest_file(path) if path.is_file() else None, recorded)
    if status == DIFFERS and _same_numbers_as_csv(path, record):
        status = SAME
    if status == DIFFERS:
        logger.warning("%s is not the file its record describes: it changed after the record "
                       "was written", path.name)
    return status


def check_saved_file(path: Path, record_path: Path) -> FileStatus:
    """
    :func:`check_file` against the record file at *record_path*.

    Checked once per version of the two files, so a file read repeatedly
    is reported once.

    Returns
    -------
    {"same", "differs", "not recorded", "missing"}
        "not recorded" also when there is no readable record.
    """
    return _check_version(path, record_path, _version(path), _version(record_path))


@lru_cache(maxsize=_CACHED_CHECKS)
def _check_version(path: Path, record_path: Path, _file: tuple, _record: tuple) -> FileStatus:
    try:
        record = Graph().parse(record_path, format="turtle")
    except Exception as exc:  # a check never stops a load
        logger.debug("No record to check %s against: %s", path.name, exc)
        return NOT_RECORDED
    return check_file(path, record)


def _version(path: Path) -> tuple[int, int] | tuple[()]:
    """A file's modification time and size; empty when there is no file."""
    try:
        stat = path.stat()
    except OSError:
        return ()
    return stat.st_mtime_ns, stat.st_size


def recorded_checksums(path: Path, record: Graph) -> frozenset[str]:
    """Return the checksums *record* holds for the file named like *path* (``dyn:hasFileName``)."""
    for node, name in record.subject_objects(DYN.hasFileName):
        if str(name) == path.name:
            return read_checksums(record, node)
    return frozenset()


def _same_numbers_as_csv(path: Path, record: Graph) -> bool:
    """Whether a Parquet file holds the numbers of its CSV twin, itself the recorded one."""
    twin = path.with_suffix(".csv")
    if path.suffix != ".parquet" or not twin.is_file():
        return False
    if compare(digest_file(twin), recorded_checksums(twin, record)) != SAME:
        return False
    import numpy as np
    import pandas as pd

    try:
        frame, csv = pd.read_parquet(path), pd.read_csv(twin)
        return (list(frame.columns) == list(csv.columns) and len(frame) == len(csv)
                and np.allclose(frame.to_numpy(float), csv.to_numpy(float),
                                rtol=_CSV_PRECISION, atol=0.0, equal_nan=True))
    except (OSError, ValueError) as exc:
        logger.debug("Cannot compare %s with its CSV: %s", path.name, exc)
        return False


# ----------------------------------------------------------------------
# A run's input files
# ----------------------------------------------------------------------

def write_used_files(
    graph: Graph, activity: URIRef, used_files: Mapping[str, str],
) -> None:
    """
    Record the files *activity* read, each with its checksum at that moment.

    Parameters
    ----------
    graph : rdflib.Graph
        The activity's graph; mutated.
    activity : URIRef
        The activity.
    used_files : mapping of str to str
        File node URI -> digest of the bytes that were read.
    """
    for file_uri, digest in used_files.items():
        graph.add((activity, PROV.used, URIRef(file_uri)))
        _write_usage(graph, activity, file_uri, digest, FILE_DIGEST)


def write_used_values(
    graph: Graph, activity: URIRef, used_cards: Mapping[str, str],
) -> None:
    """
    Record the cards *activity* read, each with the checksum of its values then.

    Only the usage is written: the link itself is the caller's, because it
    is ``prov:used`` for a simulation and for the card a bounds derivation
    started from, and a sub-property of it (``dyn:usedJCBounds`` /
    ``dyn:usedZABounds``) for a calibration run.

    Parameters
    ----------
    graph : rdflib.Graph
        The activity's graph; mutated.
    activity : URIRef
        The activity.
    used_cards : mapping of str to str
        Card URI -> :func:`~dynamat.ontology.card_digest.card_value_digest`
        of the card that was read.
    """
    for card_uri, digest in used_cards.items():
        _write_usage(graph, activity, card_uri, digest, VALUE_DIGEST)


def _write_usage(
    graph: Graph, activity: URIRef, entity: str, digest: str, algorithm: URIRef,
) -> None:
    """Add one ``prov:Usage`` of *entity* with its checksum to *activity*."""
    usage = BNode()
    graph.add((activity, PROV.qualifiedUsage, usage))
    graph.add((usage, RDF.type, PROV.Usage))
    graph.add((usage, PROV.entity, URIRef(entity)))
    write_checksum(graph, usage, digest, algorithm)


def read_used_inputs(
    graph: Graph, activity: URIRef, algorithm: URIRef = FILE_DIGEST,
) -> dict[str, str]:
    """
    Return every input *activity* recorded with a checksum of *algorithm*.

    Returns
    -------
    dict of str to str
        Input URI -> its checksum as read: every file (tests and meshes)
        for :data:`FILE_DIGEST`, every card for :data:`VALUE_DIGEST`.
        Empty for a run written before checksums were recorded.
    """
    used: dict[str, str] = {}
    for usage in graph.objects(activity, PROV.qualifiedUsage):
        entity = graph.value(usage, PROV.entity)
        for digest in read_checksums(graph, usage, algorithm):
            if entity is not None:
                used[str(entity)] = digest
    return used


def read_used_files(graph: Graph, activity: URIRef) -> dict[str, str]:
    """
    Return the test files *activity* recorded, as :func:`write_used_files` took them.

    A mesh file the run recorded beside them is left out
    (:func:`read_used_inputs` returns it).

    Returns
    -------
    dict of str to str
        Empty for a run written before checksums were recorded.
    """
    return {uri: digest for uri, digest in read_used_inputs(graph, activity).items()
            if is_test_file(uri)}


def read_used_values(graph: Graph, activity: URIRef) -> dict[str, str]:
    """
    Return the cards *activity* recorded, as :func:`write_used_values` took them.

    Returns
    -------
    dict of str to str
        Card URI -> the checksum of its values as read; empty for a run
        written before card checksums were recorded.
    """
    return read_used_inputs(graph, activity, VALUE_DIGEST)


def write_scored_files(
    graph: Graph, validation_set: URIRef, scored_files: Mapping[str, str],
) -> None:
    """
    Record the files a calibration's card was scored on, each with its checksum then.

    The validation set's own record of what its tests' scores were
    computed from: the shape of a usage (:func:`write_used_files`), on
    the set rather than the activity, so the run's inputs stay its
    training files.

    Parameters
    ----------
    graph : rdflib.Graph
        The activity's graph; mutated.
    validation_set : URIRef
        The run's ``dyn:ValidationSet`` node.
    scored_files : mapping of str to str
        File node URI -> digest of the bytes that were scored.
    """
    for file_uri, digest in scored_files.items():
        node = BNode()
        graph.add((validation_set, DYN.hasScoredFile, node))
        graph.add((node, PROV.entity, URIRef(file_uri)))
        write_checksum(graph, node, digest, FILE_DIGEST)


def read_scored_files(graph: Graph, validation_set: URIRef) -> dict[str, str]:
    """
    Return the files a validation set was scored on, as :func:`write_scored_files` took them.

    Returns
    -------
    dict of str to str
        File node URI -> its checksum as scored; empty for a set saved
        without them.
    """
    scored: dict[str, str] = {}
    for node in graph.objects(validation_set, DYN.hasScoredFile):
        entity = graph.value(node, PROV.entity)
        for digest in read_checksums(graph, node, FILE_DIGEST):
            if entity is not None:
                scored[str(entity)] = digest
    return scored


def write_derivation(graph: Graph, card: URIRef, source: str, digest: str | None) -> None:
    """
    Record that *card* was derived from *source* (a fork or a continuation).

    Parameters
    ----------
    graph : rdflib.Graph
        The card's graph; mutated.
    card : URIRef
        The new card.
    source : str
        The card it was derived from (``prov:wasDerivedFrom``).
    digest : str or None
        The checksum of *source*'s values when it was read
        (``prov:qualifiedDerivation``); ``None`` writes the link alone.
    """
    graph.add((card, PROV.wasDerivedFrom, URIRef(source)))
    if digest is None:
        return
    derivation = BNode()
    graph.add((card, PROV.qualifiedDerivation, derivation))
    graph.add((derivation, RDF.type, PROV.Derivation))
    graph.add((derivation, PROV.entity, URIRef(source)))
    write_checksum(graph, derivation, digest, VALUE_DIGEST)


def read_derivations(graph: Graph, card: URIRef) -> dict[str, str]:
    """
    Return the cards *card* was derived from, as :func:`write_derivation` took them.

    Returns
    -------
    dict of str to str
        Card URI -> the checksum of its values then; empty for a card
        written before they were recorded.
    """
    derived: dict[str, str] = {}
    for derivation in graph.objects(card, PROV.qualifiedDerivation):
        source = graph.value(derivation, PROV.entity)
        for digest in read_checksums(graph, derivation, VALUE_DIGEST):
            if source is not None:
                derived[str(source)] = digest
    return derived


def _local(uri: str) -> str:
    """The local name of *uri* (``SS316_JCBounds_001``)."""
    return uri.rsplit("#", 1)[-1]


def _test_name(file_uri: str) -> str:
    """Name a file node after its test, for a message: ``DYNML_SS316_0040``."""
    return name_of_test(file_uri).removesuffix("_SHPBTest")


def shorten_names(names: Collection[str]) -> str:
    """List the first few of *names* on one line, then count the rest."""
    names = sorted(names)
    more = len(names) - _MAX_NAMED
    return ", ".join(names[:_MAX_NAMED]) + (f" and {more} more" if more > 0 else "")


@dataclass(frozen=True)
class RunInputCheck:
    """
    A saved run's input files and cards against what they hold now.

    Attributes
    ----------
    recorded : int
        Input files the run recorded; 0 for a run written before that.
    changed : tuple of str
        Files the run read, by the node it recorded, whose bytes differ now.
    missing : tuple of str
        Files the run read that could not be loaded now.
    unlinked : tuple of str
        Tests the run lists without a file, beside others that have one:
        their file was replaced before the run was saved
        (:func:`~dynamat.ontology.kept_analyses.keep_run_inputs`).
    cards : int
        Cards the run recorded the values of (its bounds cards, the card it
        was derived from); 0 for a run written before that.
    cards_changed : tuple of str
        Those cards whose values differ now.
    cards_missing : tuple of str
        Those cards that could not be read now.
    """

    recorded: int = 0
    changed: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unlinked: tuple[str, ...] = ()
    cards: int = 0
    cards_changed: tuple[str, ...] = ()
    cards_missing: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when every file the run recorded is still the one on disk, and every card holds its values."""
        return self.recorded > 0 and not self.differences

    @property
    def differences(self) -> bool:
        """True when something the run recorded is not what it read: a file or a card."""
        return bool(self.changed or self.missing or self.unlinked
                    or self.cards_changed or self.cards_missing)

    def summary(self) -> str:
        """Say in one line what changed since the run."""
        return "; ".join(filter(None, (self._files_summary(), self._cards_summary())))

    def _cards_summary(self) -> str:
        """What the cards part of :meth:`summary` says; ``""`` for a run that recorded none."""
        if not self.cards:
            return ""
        parts = []
        if self.cards_changed:
            parts.append(f"{len(self.cards_changed)} of {self.cards} cards hold other values than "
                         f"the saved run read: {shorten_names([_local(c) for c in self.cards_changed])}")
        if self.cards_missing:
            parts.append(f"{len(self.cards_missing)} of {self.cards} cards not found now: "
                         f"{shorten_names([_local(c) for c in self.cards_missing])}")
        return "; ".join(parts) or f"its {self.cards} cards hold the values it read"

    def _files_summary(self) -> str:
        """What the files part of :meth:`summary` says."""
        if not self.recorded:
            return "The saved run did not record its input files, so changes to them cannot be detected"
        if not (self.changed or self.missing or self.unlinked):
            return f"All {self.recorded} input files are the ones the saved run read"
        parts = []
        if self.changed:
            parts.append(f"{len(self.changed)} of {self.recorded} input files changed since the saved run: "
                         f"{shorten_names([_test_name(uri) for uri in self.changed])}")
        if self.missing:
            parts.append(f"{len(self.missing)} of {self.recorded} input files not loaded now: "
                         f"{shorten_names([_test_name(uri) for uri in self.missing])}")
        if self.unlinked:
            parts.append("input files replaced before the run was saved, so it records no version of them: "
                         f"{shorten_names([_test_name(uri) for uri in self.unlinked])}")
        return "; ".join(parts)


def compare_run_inputs(
    recorded: Mapping[str, str], current: Mapping[str, str], tests: Collection[str] = (),
    *, cards: Mapping[str, str] | None = None, cards_now: Mapping[str, str | None] | None = None,
) -> RunInputCheck:
    """
    Compare the files and cards a run recorded with what they hold now.

    Parameters
    ----------
    recorded : mapping of str to str
        :func:`read_used_files` of the run's activity.
    current : mapping of str to str
        File node URI -> digest of the file as loaded now.  A file the run
        did not record is ignored.
    tests : collection of str, optional
        The tests the run rests on (:func:`~dynamat.ontology.run_inputs.run_tests`).
    cards : mapping of str to str, optional
        Card URI -> the checksum of its values the run recorded
        (:func:`read_used_values`, :func:`read_derivations`).
    cards_now : mapping of str to str or None, optional
        Card URI -> :func:`~dynamat.ontology.card_digest.card_value_digest`
        of the card as it is now; ``None`` or absent when it cannot be read.

    Returns
    -------
    RunInputCheck
    """
    linked = {name_of_test(uri) for uri in recorded}
    now = {without_version(uri): digest for uri, digest in current.items()}
    cards, cards_now = cards or {}, cards_now or {}
    return RunInputCheck(
        recorded=len(recorded),
        changed=tuple(sorted(uri for uri, digest in recorded.items()
                             if now.get(without_version(uri), digest) != digest)),
        missing=tuple(sorted(uri for uri in recorded if without_version(uri) not in now)),
        unlinked=tuple(sorted(uri for uri in tests if recorded and name_of_test(uri) not in linked)),
        cards=len(cards),
        cards_changed=tuple(sorted(uri for uri, digest in cards.items()
                                   if cards_now.get(uri) not in (None, digest))),
        cards_missing=tuple(sorted(uri for uri in cards if cards_now.get(uri) is None)),
    )
