"""Backfill provenance stamps and move activity operators onto ``dyn:hasUser``.

Finding H8 (2026-09-30): the platform is about to require, by SHACL, a
provenance stamp on every record (``dyn:hasCreatedBy``,
``dyn:hasCreatedDate``, ``dyn:hasAppVersion``) and an operator on every
activity, recorded with ONE predicate, ``dyn:hasUser`` (object property,
subproperty of ``prov:wasAssociatedWith``, range ``dyn:User``).  Stored
data predates both rules: lattice and simulation activities name their
operator with ``dyn:hasOperator``, no calibration or bounds-derivation
activity names one at all, and legacy SHPB tests, the first nine SS316
PINN runs, the simulation runs and the hand-made catalogue individuals
lack some or all of the stamps.  This script brings stored data forward.

Targets, per the 2026-09-30 census of the data repository
(``D:\\dynamat-data\\data``, 854 TTL files): 308 SHPB simulation
activities and 1 model-generation activity storing ``dyn:hasOperator``;
92 calibration activities (JC, ZA and both ensemble kinds) and 2 bounds
derivation activities without ``dyn:hasUser``; 105 legacy SHPB tests
without ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` (18 of them also
without ``dyn:hasAppVersion``); the 308 simulation activities without
``dyn:hasAppVersion``; the legacy runs ``JCPINN_SS316_001`` .. ``009``
(card and activity) with no stamp at all; the six parameter-bounds cards
with no stamp at all (the two versioned cards under
``calibration/SS316/bounds/``, each beside the derivation activity that
generated it, and the four legacy cards in
``individuals/{jc,za}_parameter_bounds_individuals.ttl``); and the
catalogue individuals under ``individuals/``.

When to run
-----------
Once, on a data tree written before the H8 shapes landed.  Run it on a
clean data repository so the rewrite lands as its own commit there.

Which records
-------------
Class membership is read from the platform ontology
(``src/dynamat/ontology/core`` and ``class_properties``, ``rdfs:subClassOf``
closed transitively), not from a hardcoded list:

* **Stamp scope** -- every URI-named subject typed with a class that
  descends from ``dyn:Entity``, plus ``dyn:JCParameterCard``,
  ``dyn:ZAParameterCard`` (and their subclasses, the ensemble cards),
  ``dyn:JCParameterBounds``, ``dyn:ZAParameterBounds`` (and subclasses)
  and ``dyn:BoundsDerivationActivity``, which sit outside the
  ``dyn:Entity`` tree.  A versioned bounds card takes its created date
  from the ``dyn:BoundsDerivationActivity`` it ``prov:wasGeneratedBy``
  (stored in a sibling file of the same card folder; the lookup spans the
  whole scan); a legacy card in ``individuals/`` has neither, so it falls
  back to the file mtime.  ``dyn:GaugeCalibrationCertificate`` and the
  undeclared ``dyn:EquilibriumMetrics`` stay out of scope.
* **Exempt** -- a subject typed with ``dyn:User``, ``dyn:Laboratory``,
  ``dyn:DataSeries`` or ``dyn:SHPBSimulationResult`` (or a subclass of
  any), and every blank node.  Exempt subjects are never stamped.
* **Activities** -- subjects typed with a descendant of ``dyn:Activity``,
  plus ``dyn:BoundsDerivationActivity``.

What it changes
---------------
R1  On a subject typed ``dyn:SHPBSimulationActivity`` or
    ``dyn:ModelGenerationActivity`` (or a subclass), the predicate token
    ``dyn:hasOperator`` is rewritten to ``dyn:hasUser`` when its objects
    are IRIs.  ``dyn:hasOperator`` on blank nodes (the comparison-operator
    string of a ``dyn:hasMeasurementCriterion`` node) and with literal
    objects is never touched.
R2  An activity without ``dyn:hasUser`` gains one: a copy of its
    ``dyn:hasCreatedBy`` when it has exactly one, otherwise ``--user``.
R3  A stamp-scope record without ``dyn:hasCreatedBy`` gains one: a copy of
    its ``dyn:hasUser`` when it has exactly one (after R1/R2), otherwise
    ``--user``.
R4  A stamp-scope record without ``dyn:hasCreatedDate`` gains one, copied
    with its datatype (``xsd:date`` or ``xsd:dateTime``) from the first of
    ``_DATE_SOURCES`` the record carries -- ``prov:startedAtTime``,
    ``prov:endedAtTime``, ``dyn:hasAnalysisTimestamp``, ``dyn:hasTestDate``,
    ``dyn:hasDate``, ``dyn:hasModifiedDate`` -- else from the created date of the
    activity that generated it (``prov:wasGeneratedBy`` from the record or
    ``prov:generated`` towards it, in any file), else from the created
    date of the one activity in the same file.  Only when none applies is
    the file's modification date written, as ``xsd:date``; every such
    record is listed in the report for review.  ``--mtime-date-override
    PATH=YYYY-MM-DD`` (repeatable; PATH a file or folder relative to the
    scan root, longest match wins) replaces that last-resort date for
    records in matching files, written as ``xsd:date`` and marked in the
    report; records dated from their own timestamps or an activity are
    unaffected.  A malformed date, or an override matching no scanned file,
    stops the run before anything is planned or written.  The owner's
    ruling of 2026-09-30 dates the four legacy bounds cards in
    ``individuals/`` 2026-08-03 (the hub import) this way, because their
    files' mtime is the 2026-09-29 rewrite by the H5 migration.  The analysis timestamp
    beats the test date because that is what the writers stamp as an SHPB
    test's created date (the record's creation, not the physical test).
R5  A stamp-scope record without ``dyn:hasAppVersion`` gains the version
    that was in force on its created date (stored or planned by R4), from
    ``_VERSION_TIMELINE``.
R6  An existing stamp or operator is never overwritten or duplicated
    (a stamp present on the same subject in another file of the tree
    counts as present), and modification stamps are never touched.

The ``--user`` IRI is required (``dyn:Name`` or a full IRI); nothing is
defaulted.

The version timeline
--------------------
The writers stamp ``Config.VERSION`` and refresh it on every save, so a
stored ``dyn:hasAppVersion`` is the version of the last write.  Its
history, from ``git log -p`` over ``dynamat/__version__.py``,
``dynamat/config.py``, their ``src/`` successors and ``pyproject.toml``,
has exactly three states; see ``_VERSION_TIMELINE``.  ``"2.0.0"`` was a
hard-coded ``Config.VERSION`` between 2025-11-17 and 2026-02-06; before
and after that the package ``__version__`` ``"0.1.0"`` applies, and it has
not changed since (``pyproject.toml`` has said ``0.1.0`` since it was
created on 2026-02-06).  The GUI package's own ``__version__ = "1.0.0"``
(``dynamat/gui/__init__.py``) was never stamped and is ignored.  A created
date before the first entry maps to the first entry's version and is
listed; so is one within ``_BOUNDARY_WINDOW`` of a change, where the
timestamp's time zone decides.  Naive timestamps are read in
``_LAB_UTC_OFFSET``.

Editing and invariants
----------------------
The targets are found with rdflib; the rewrite is a text edit located by
a small Turtle tokenizer (string-, IRI- and comment-aware), so every
untouched byte survives.  New predicate lines go inside the subject's own
statement, before the first predicate that sorts after them by IRI (the
order rdflib's serialiser uses), copying that line's indent and line
ending; if none sorts after, they are appended before the closing ``.``.
A missing ``@prefix dyn:`` / ``@prefix xsd:`` is added in the prefix
block; if the label is bound to another namespace the full IRI is
written.  A file whose layout defeats this (the subject has no statement
of its own, the tokenizer fails) is reported and left alone.

Each file is re-parsed after the edit and written only when:

* the new graph equals the old graph minus exactly the R1 triples plus
  exactly the planned triples (IRI-only triples compared as sets, the
  blank-node part compared up to isomorphism), and
* planning the new graph again finds nothing to do.

A file that fails a check is reported, counted as failed and left
untouched, and the run exits 1.  With ``--apply`` each written file is
re-read from disk and checked again, and restored on failure.

Usage
-----
    # dry run over Config.USER_DATA_DIR (+ Config.RESTRICTED_DATA_DIR
    # when it exists)
    python tools/migrations/migrate_provenance_stamps.py \\
        --user dyn:User_ErwinCazares

    # an explicit tree (positional, repeatable; --dir / --data-dir are
    # aliases), per-file detail
    python tools/migrations/migrate_provenance_stamps.py <data tree> \\
        --user dyn:User_ErwinCazares --verbose

    # leave a subtree out (path prefix relative to the root, repeatable)
    python tools/migrations/migrate_provenance_stamps.py <data tree> \\
        --user dyn:User_ErwinCazares --exclude .crash_recovery

    # date the mtime-fallback records of one file (or folder) explicitly
    python tools/migrations/migrate_provenance_stamps.py <data tree> \\
        --user dyn:User_ErwinCazares \\
        --mtime-date-override individuals/jc_parameter_bounds_individuals.ttl=2026-08-03

    # write the changes
    python tools/migrations/migrate_provenance_stamps.py <data tree> \\
        --user dyn:User_ErwinCazares --apply
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from rdflib import RDF, RDFS, BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic
from rdflib.term import Node

logger = logging.getLogger("migrate_provenance_stamps")

# Namespaces frozen at the time of the migration; a later rename must not
# change what this historical script matches.
_DYN_NS = "https://dynamat.utep.edu/ontology#"
_PROV_NS = "http://www.w3.org/ns/prov#"
_XSD_NS = "http://www.w3.org/2001/XMLSchema#"


def _dyn(local: str) -> URIRef:
    return URIRef(_DYN_NS + local)


def _prov(local: str) -> URIRef:
    return URIRef(_PROV_NS + local)


_CREATED_BY = _dyn("hasCreatedBy")
_CREATED_DATE = _dyn("hasCreatedDate")
_APP_VERSION = _dyn("hasAppVersion")
_USER = _dyn("hasUser")
_OPERATOR = _dyn("hasOperator")
_MODIFIED_DATE = _dyn("hasModifiedDate")
_WAS_GENERATED_BY = _prov("wasGeneratedBy")
_GENERATED = _prov("generated")
_XSD_DATE = URIRef(_XSD_NS + "date")
_XSD_DATETIME = URIRef(_XSD_NS + "dateTime")
_XSD_STRING = URIRef(_XSD_NS + "string")

# The predicates a record is looked up for anywhere in the tree (R6).
_STAMP_PREDICATES = (_CREATED_BY, _CREATED_DATE, _APP_VERSION, _USER)

# Class roots; membership is closed over rdfs:subClassOf from the ontology.
_ENTITY = _dyn("Entity")
_ACTIVITY = _dyn("Activity")
_EXEMPT_ROOTS = (
    _dyn("User"), _dyn("Laboratory"), _dyn("DataSeries"),
    _dyn("SHPBSimulationResult"),
)
# Stamp-scope classes outside the dyn:Entity tree (bounds cards added by
# owner ruling 2026-09-30).
_EXTRA_SCOPE_ROOTS = (
    _dyn("JCParameterCard"), _dyn("ZAParameterCard"),
    _dyn("JCParameterBounds"), _dyn("ZAParameterBounds"),
    _dyn("BoundsDerivationActivity"),
)
_EXTRA_ACTIVITY_ROOTS = (_dyn("BoundsDerivationActivity"),)
_RENAME_ROOTS = (_dyn("SHPBSimulationActivity"), _dyn("ModelGenerationActivity"))

# R4: a record's own timestamps, in the order they are tried.  The analysis
# timestamp comes before the test date (owner ruling 2026-09-30): the
# writers' own dyn:hasCreatedDate on an SHPB test is the analysis (record)
# time -- it matched dyn:hasAnalysisTimestamp in 43 of the 54 stamped tests
# on the 2026-09-30 tree, and the physical test date only when both fell on
# the same day.  The test date stays as the fallback for tests without one.
_DATE_SOURCES = (
    _prov("startedAtTime"),
    _prov("endedAtTime"),
    _dyn("hasAnalysisTimestamp"),
    _dyn("hasTestDate"),
    _dyn("hasDate"),
    _MODIFIED_DATE,
)
# Datatypes a created date may carry (the Entity shape accepts both).
_DATE_TYPES = (_XSD_DATE, _XSD_DATETIME)

# Naive timestamps in the tree are lab wall-clock time (El Paso, UTC-7 in
# winter, UTC-6 in summer); only the version-boundary comparison needs a
# zone, and a record that close to a boundary is listed anyway.
_LAB_UTC_OFFSET = timezone(timedelta(hours=-7))
# A created date this close to a version change is listed for review.
_BOUNDARY_WINDOW = timedelta(days=1)

# (in force from, version, evidence).  Reconstructed 2026-09-30 with
# ``git log -p`` over dynamat/__version__.py, dynamat/config.py, their
# src/dynamat/ successors and pyproject.toml; the writers stamp
# Config.VERSION:
#   8a5f0306 2025-07-06 12:47:08 -0600  dynamat/__version__.py created,
#            __version__ = '0.1.0' (no Config.VERSION yet)
#   e4fe3935 2025-11-17 22:02:02 +0000  "Add TTL instance writer module":
#            Config.VERSION = "2.0.0" hard-coded
#   02875ccc 2026-02-06 18:35:25 -0700  "Implement platformdirs for user
#            data": Config.VERSION = DYNAMAT_APP_VERSION ('0.1.0'); no
#            change since (pyproject.toml version "0.1.0" since f462cc51,
#            2026-02-06, never changed)
_VERSION_TIMELINE: tuple[tuple[datetime, str, str], ...] = (
    (datetime(2025, 7, 6, 12, 47, 8, tzinfo=timezone(timedelta(hours=-6))),
     "0.1.0", "8a5f0306"),
    (datetime(2025, 11, 17, 22, 2, 2, tzinfo=timezone.utc), "2.0.0", "e4fe3935"),
    (datetime(2026, 2, 6, 18, 35, 25, tzinfo=timezone(timedelta(hours=-7))),
     "0.1.0", "02875ccc"),
)

# Report group depth: ``calibration/SS316``, ``individuals``.
_GROUP_DEPTH = 2

# A local name safe to write as ``prefix:local`` without escaping.
_SIMPLE_LOCAL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")

# ``@prefix p: <iri> .`` or SPARQL-style ``PREFIX p: <iri>``, at line start.
_PREFIX_RE = re.compile(
    r"^[ \t]*(?:@prefix|PREFIX)[ \t]+([A-Za-z][\w.-]*)?:[ \t]*<([^>]*)>",
    re.MULTILINE | re.IGNORECASE,
)

# Minimal Turtle lexer (same rules as migrate_type_bounds_nodes.py): enough
# to find statements, brackets and predicates without being fooled by
# strings, IRIs or comments.  Long strings come before short ones.
_TOKEN_RE = re.compile(
    r"""
      (?P<ws>\s+)
    | (?P<comment>\#[^\r\n]*)
    | (?P<lstring>\"\"\"(?:[^"\\]|\\.|"(?!""))*\"\"\"
                 |'''(?:[^'\\]|\\.|'(?!''))*''')
    | (?P<string>"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*')
    | (?P<iri><[^<>"{}|^`\\\s]*>)
    | (?P<punct>[\[\]();,])
    | (?P<word>[^\s\[\]();,"'<\#]+)
    """,
    re.VERBOSE | re.DOTALL,
)


# ---------------------------------------------------------------------------
# Ontology class index
# ---------------------------------------------------------------------------


@dataclass
class ClassIndex:
    """``rdfs:subClassOf`` closure of the platform ontology.

    Attributes
    ----------
    ancestors : dict
        Class IRI to the set of its ancestors, the class itself included.
    """

    ancestors: dict[URIRef, frozenset[URIRef]]

    def closure(self, cls: URIRef) -> frozenset[URIRef]:
        """The class and every ancestor; an unknown class is its own set."""
        return self.ancestors.get(cls, frozenset({cls}))

    def known(self, cls: URIRef) -> bool:
        """True when the ontology declares the class."""
        return cls in self.ancestors

    def any_under(self, types: frozenset[URIRef], roots: tuple[URIRef, ...]) -> bool:
        """True when any of ``types`` descends from (or is) any root."""
        return any(root in self.closure(t) for t in types for root in roots)


def default_ontology_dir() -> Path:
    """``src/dynamat/ontology`` of the repository holding this script."""
    return Path(__file__).resolve().parents[2] / "src" / "dynamat" / "ontology"


def load_class_index(ontology_dir: Path) -> ClassIndex:
    """Parse the ontology's T-Box files and close ``rdfs:subClassOf``.

    Parameters
    ----------
    ontology_dir : Path
        The ontology package folder; its ``core/*.ttl`` and
        ``class_properties/*.ttl`` are read.

    Returns
    -------
    ClassIndex

    Raises
    ------
    FileNotFoundError
        When neither folder holds a TTL file.
    """
    files = sorted((ontology_dir / "core").glob("*.ttl")) + sorted(
        (ontology_dir / "class_properties").glob("*.ttl")
    )
    if not files:
        raise FileNotFoundError(f"no ontology TTL under {ontology_dir}")
    graph = Graph()
    for path in files:
        graph.parse(path, format="turtle")
    parents: dict[URIRef, set[URIRef]] = defaultdict(set)
    classes: set[URIRef] = set()
    for cls in graph.subjects(RDF.type, URIRef("http://www.w3.org/2002/07/owl#Class")):
        if isinstance(cls, URIRef):
            classes.add(cls)
    for child, parent in graph.subject_objects(RDFS.subClassOf):
        if isinstance(child, URIRef) and isinstance(parent, URIRef):
            parents[child].add(parent)
            classes.update((child, parent))
    ancestors: dict[URIRef, frozenset[URIRef]] = {}
    for cls in classes:
        seen = {cls}
        stack = [cls]
        while stack:
            for parent in parents.get(stack.pop(), ()):
                if parent not in seen:
                    seen.add(parent)
                    stack.append(parent)
        ancestors[cls] = frozenset(seen)
    return ClassIndex(ancestors)


# ---------------------------------------------------------------------------
# Version timeline and dates
# ---------------------------------------------------------------------------


def _as_datetime(value: Literal) -> datetime | None:
    """An aware datetime for an ``xsd:date`` / ``xsd:dateTime`` literal."""
    py = value.toPython()
    if isinstance(py, datetime):
        return py if py.tzinfo else py.replace(tzinfo=_LAB_UTC_OFFSET)
    if isinstance(py, date):
        return datetime(py.year, py.month, py.day, tzinfo=_LAB_UTC_OFFSET)
    return None


def version_for(value: Literal) -> tuple[str | None, str]:
    """The platform version in force on a created date.

    Parameters
    ----------
    value : Literal
        An ``xsd:date`` or ``xsd:dateTime`` literal.

    Returns
    -------
    tuple of (str or None, str)
        The version (None when the literal is not a date), and a flag:
        ``""``, ``"predates"`` (before the first entry; the first entry's
        version is returned) or ``"boundary"`` (within
        ``_BOUNDARY_WINDOW`` of a change).
    """
    when = _as_datetime(value)
    if when is None:
        return None, ""
    if when < _VERSION_TIMELINE[0][0]:
        return _VERSION_TIMELINE[0][1], "predates"
    version = _VERSION_TIMELINE[0][1]
    for start, name, _ in _VERSION_TIMELINE:
        if when >= start:
            version = name
    near = any(abs(when - start) <= _BOUNDARY_WINDOW for start, _, _ in _VERSION_TIMELINE[1:])
    return version, "boundary" if near else ""


def _usable_date(values: list[Node]) -> Literal | None:
    """The first (sorted) value that is an ``xsd:date``/``dateTime`` literal."""
    for value in sorted(values):
        if isinstance(value, Literal) and value.datatype in _DATE_TYPES:
            return value
    return None


def _short(iri: Node) -> str:
    text = str(iri)
    for ns, label in ((_DYN_NS, "dyn:"), (_PROV_NS, "prov:")):
        if text.startswith(ns):
            return label + text[len(ns):]
    return text


# ---------------------------------------------------------------------------
# Pass 1: per-file scan
# ---------------------------------------------------------------------------


@dataclass
class _Record:
    """One typed, URI-named subject of one file, as rdflib sees it."""

    subject: URIRef
    types: frozenset[URIRef]
    in_scope: bool
    is_activity: bool
    rename: bool
    created_by: list[Node]
    created_date: list[Node]
    app_version: list[Node]
    users: list[Node]
    operators: list[Node]
    date_sources: list[tuple[URIRef, Literal]]
    generated_by: list[URIRef]


@dataclass
class _Scan:
    """What one file contributes to the tree-wide context."""

    records: dict[URIRef, _Record] = field(default_factory=dict)
    present: list[tuple[URIRef, URIRef]] = field(default_factory=list)
    created_dates: dict[URIRef, Literal] = field(default_factory=dict)
    generated: list[tuple[URIRef, URIRef]] = field(default_factory=list)
    unknown_types: Counter = field(default_factory=Counter)
    users_declared: set[URIRef] = field(default_factory=set)

    def needs_work(self) -> bool:
        """True when some record may gain or lose a triple."""
        for rec in self.records.values():
            if rec.rename and rec.operators:
                return True
            if rec.is_activity and not rec.users:
                return True
            if rec.in_scope and not (rec.created_by and rec.created_date and rec.app_version):
                return True
        return False


def _scan_graph(graph: Graph, classes: ClassIndex) -> _Scan:
    scan = _Scan()
    for pred in _STAMP_PREDICATES:
        for subj in set(graph.subjects(pred, None)):
            if isinstance(subj, URIRef):
                scan.present.append((subj, pred))
    for subj, value in graph.subject_objects(_CREATED_DATE):
        if isinstance(subj, URIRef) and isinstance(value, Literal):
            scan.created_dates.setdefault(subj, value)
    for act, ent in graph.subject_objects(_GENERATED):
        if isinstance(act, URIRef) and isinstance(ent, URIRef):
            scan.generated.append((ent, act))
    typed: dict[URIRef, set[URIRef]] = defaultdict(set)
    for subj, cls in graph.subject_objects(RDF.type):
        if isinstance(subj, URIRef) and isinstance(cls, URIRef):
            typed[subj].add(cls)
    for subj, cls_set in typed.items():
        types = frozenset(cls_set)
        dyn_types = [t for t in types if str(t).startswith(_DYN_NS)]
        if dyn_types and not any(classes.known(t) for t in dyn_types):
            scan.unknown_types.update(_short(t) for t in dyn_types)
        if classes.any_under(types, (_dyn("User"),)):
            scan.users_declared.add(subj)
        exempt = classes.any_under(types, _EXEMPT_ROOTS)
        in_scope = not exempt and classes.any_under(types, (_ENTITY,) + _EXTRA_SCOPE_ROOTS)
        is_activity = classes.any_under(types, (_ACTIVITY,) + _EXTRA_ACTIVITY_ROOTS)
        rename = classes.any_under(types, _RENAME_ROOTS)
        if not (in_scope or is_activity or rename):
            continue
        sources = []
        for pred in _DATE_SOURCES:
            value = _usable_date(list(graph.objects(subj, pred)))
            if value is not None:
                sources.append((pred, value))
        scan.records[subj] = _Record(
            subject=subj,
            types=types,
            in_scope=in_scope,
            is_activity=is_activity,
            rename=rename,
            created_by=sorted(graph.objects(subj, _CREATED_BY)),
            created_date=sorted(graph.objects(subj, _CREATED_DATE)),
            app_version=sorted(graph.objects(subj, _APP_VERSION)),
            users=sorted(graph.objects(subj, _USER)),
            operators=sorted(graph.objects(subj, _OPERATOR)),
            date_sources=sources,
            generated_by=sorted(
                o for o in graph.objects(subj, _WAS_GENERATED_BY) if isinstance(o, URIRef)
            ),
        )
    return scan


@dataclass(frozen=True)
class MtimeOverride:
    """A ``--mtime-date-override PATH=YYYY-MM-DD`` entry.

    Attributes
    ----------
    prefix : str
        File path or folder prefix, relative to the scan root, ``/``
        separated.
    value : date
        The date written instead of the file mtime.
    """

    prefix: str
    value: date

    def matches(self, rel: str) -> bool:
        """True when ``rel`` is the prefix itself or lies under it."""
        return rel == self.prefix or rel.startswith(self.prefix + "/")

    @property
    def label(self) -> str:
        return f"{self.prefix}={self.value.isoformat()}"


def parse_mtime_override(value: str) -> MtimeOverride:
    """Parse ``PATH=YYYY-MM-DD``.

    Parameters
    ----------
    value : str
        The option value.

    Returns
    -------
    MtimeOverride

    Raises
    ------
    ValueError
        When there is no ``=``, the path is empty, or the date is not a
        valid ``YYYY-MM-DD`` calendar date.
    """
    path, sep, raw_date = value.rpartition("=")
    prefix = _normalise_prefix(path)
    if not sep or not prefix:
        raise ValueError(f"expected PATH=YYYY-MM-DD, got {value!r}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_date.strip()):
        raise ValueError(f"date must be YYYY-MM-DD, got {raw_date!r} in {value!r}")
    try:
        parsed = date.fromisoformat(raw_date.strip())
    except ValueError as exc:
        raise ValueError(f"invalid date {raw_date!r} in {value!r}: {exc}") from None
    return MtimeOverride(prefix, parsed)


@dataclass
class Context:
    """Tree-wide lookups the per-file plan needs.

    Attributes
    ----------
    classes : ClassIndex
        Ontology class closure.
    user : URIRef
        The ``--user`` IRI.
    present : dict
        ``(subject, predicate)`` to the files where that stamp exists.
    created_dates : dict
        Subject to a stored ``dyn:hasCreatedDate`` found anywhere.
    activity_dates : dict
        Activity to ``(date literal, source label)``: its stored created
        date, else the first of its own ``_DATE_SOURCES``.
    generators : dict
        Entity to the activities that ``prov:generated`` it.
    home : dict
        Record subject to the one file that plans its stamps (the first
        file, in scan order, that types it).
    mtime_overrides : list of MtimeOverride
        ``--mtime-date-override`` entries replacing the R4 file-mtime
        fallback.
    rel_paths : dict
        Scanned file to its path relative to its scan root.
    """

    classes: ClassIndex
    user: URIRef
    present: dict[tuple[URIRef, URIRef], set[Path]] = field(default_factory=dict)
    created_dates: dict[URIRef, Literal] = field(default_factory=dict)
    activity_dates: dict[URIRef, tuple[Literal, str]] = field(default_factory=dict)
    generators: dict[URIRef, list[URIRef]] = field(default_factory=dict)
    home: dict[URIRef, Path] = field(default_factory=dict)
    users_declared: set[URIRef] = field(default_factory=set)
    unknown_types: Counter = field(default_factory=Counter)
    multi_typed: dict[URIRef, list[Path]] = field(default_factory=dict)
    mtime_overrides: list[MtimeOverride] = field(default_factory=list)
    rel_paths: dict[Path, str] = field(default_factory=dict)

    def fallback_date(self, path: Path) -> tuple[date, MtimeOverride | None]:
        """The R4 last-resort date for ``path`` and the override that set it.

        The longest ``--mtime-date-override`` prefix matching the file's
        path relative to its scan root wins; with none, the file's
        modification date is used and the override is None.
        """
        rel = self.rel_paths.get(path)
        if rel is not None:
            matching = [o for o in self.mtime_overrides if o.matches(rel)]
            if matching:
                best = max(matching, key=lambda o: len(o.prefix))
                return best.value, best
        return datetime.fromtimestamp(path.stat().st_mtime).date(), None

    def add_scan(self, path: Path, scan: _Scan) -> None:
        """Fold one file's scan into the context."""
        for key in scan.present:
            self.present.setdefault(key, set()).add(path)
        for subj, value in scan.created_dates.items():
            self.created_dates.setdefault(subj, value)
        for ent, act in scan.generated:
            self.generators.setdefault(ent, []).append(act)
        self.users_declared |= scan.users_declared
        self.unknown_types.update(scan.unknown_types)
        for subj, rec in scan.records.items():
            if subj in self.home and self.home[subj] != path:
                self.multi_typed.setdefault(subj, [self.home[subj]]).append(path)
            else:
                self.home.setdefault(subj, path)
            if rec.is_activity and subj not in self.activity_dates:
                stored = _usable_date(rec.created_date)
                if stored is not None:
                    self.activity_dates[subj] = (stored, "stored")
                elif rec.date_sources:
                    pred, value = rec.date_sources[0]
                    self.activity_dates[subj] = (value, _short(pred))

    def finish(self) -> None:
        """Prefer a stored created date found in a later file."""
        for subj, (_, source) in list(self.activity_dates.items()):
            if source != "stored" and subj in self.created_dates:
                stored = self.created_dates[subj]
                if stored.datatype in _DATE_TYPES:
                    self.activity_dates[subj] = (stored, "stored")

    def has_elsewhere(self, subj: URIRef, pred: URIRef, path: Path) -> bool:
        """True when ``(subj, pred, _)`` exists in a file other than ``path``."""
        return bool(self.present.get((subj, pred), set()) - {path})


# ---------------------------------------------------------------------------
# Per-file plan
# ---------------------------------------------------------------------------


@dataclass
class Change:
    """One planned triple.

    Attributes
    ----------
    rule : str
        ``"R1"`` .. ``"R5"``.
    subject, predicate : URIRef
    obj : Node
        The object written.
    source : str
        Where the value came from (report label).
    cls : str
        The record's most specific class (report label).
    """

    rule: str
    subject: URIRef
    predicate: URIRef
    obj: Node
    source: str
    cls: str


@dataclass
class FileResult:
    """Outcome of planning (and optionally applying) one TTL file.

    Attributes
    ----------
    path : Path
    group : str
        Report group: the file's folder relative to its root, truncated to
        ``_GROUP_DEPTH`` components.
    changes : list of Change
        Planned additions (and, for R1, the rename's added triple).
    removed : list of tuple
        Triples R1 removes.
    mtime_dates : list of tuple
        ``(subject, date literal, override)`` of records dated by the R4
        last resort: the file mtime (override None) or the
        ``--mtime-date-override`` that replaced it.
    version_flags : list of tuple
        ``(subject, created date, version, flag)`` for R5 values that
        predate the timeline or sit near a version change.
    notes : list of str
        Non-fatal observations (untouched literal operators, ...).
    prefixes_added : list of str
        Prefix labels the rewrite declares.
    problems : list of str
        Reasons the file was not (or would not be) written.  Non-empty
        means the run exits 1.
    new_bytes : bytes or None
        The rewritten content; None when nothing to write or a check failed.
    written : bool
        True once ``--apply`` wrote the file and the post-write check
        passed.
    """

    path: Path
    group: str = "."
    changes: list[Change] = field(default_factory=list)
    removed: list[tuple[Node, Node, Node]] = field(default_factory=list)
    mtime_dates: list[tuple[URIRef, Literal, MtimeOverride | None]] = field(
        default_factory=list
    )
    version_flags: list[tuple[URIRef, Literal, str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    prefixes_added: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    new_bytes: bytes | None = None
    written: bool = False


def _display_class(rec: _Record, classes: ClassIndex) -> str:
    """The record's most specific dyn: class, for the report."""
    dyn_types = sorted(t for t in rec.types if str(t).startswith(_DYN_NS))
    if not dyn_types:
        return "?"
    best = max(dyn_types, key=lambda t: (len(classes.closure(t)), str(t)))
    return str(best)[len(_DYN_NS):]


def _plan_record(
    rec: _Record, path: Path, ctx: Context,
    fallback: tuple[date, MtimeOverride | None], result: FileResult,
    same_file_activities: list[URIRef],
) -> None:
    """Append the changes one record needs to ``result``."""
    subj = rec.subject
    cls = _display_class(rec, ctx.classes)

    def add(rule: str, pred: URIRef, obj: Node, source: str) -> None:
        result.changes.append(Change(rule, subj, pred, obj, source, cls))

    # R1 -- operator rename.
    users: list[tuple[Node, str]] = [(u, "stored") for u in rec.users]
    if rec.rename and rec.operators:
        iris = [o for o in rec.operators if isinstance(o, URIRef)]
        others = [o for o in rec.operators if not isinstance(o, URIRef)]
        if iris and others:
            result.problems.append(
                f"{_short(subj)}: dyn:hasOperator mixes IRI and non-IRI objects"
            )
            return
        if others:
            result.notes.append(
                f"{_short(subj)}: dyn:hasOperator with non-IRI object left untouched"
            )
        conflicting = [u for u in rec.users if u not in iris]
        if iris and conflicting:
            result.problems.append(
                f"{_short(subj)}: dyn:hasOperator {', '.join(map(_short, iris))} "
                f"conflicts with stored dyn:hasUser {', '.join(map(_short, conflicting))}"
            )
            return
        for op in iris:
            result.removed.append((subj, _OPERATOR, op))
            add("R1", _USER, op, "dyn:hasOperator")
            if op not in rec.users:
                users.append((op, "R1"))

    if ctx.home.get(subj, path) != path:
        return  # typed in an earlier file too; that file plans the stamps

    # R2 -- operator on activities.
    if rec.is_activity and not users and not ctx.has_elsewhere(subj, _USER, path):
        by = [b for b in rec.created_by if isinstance(b, URIRef)]
        if len(by) == 1:
            value, source = by[0], "copied dyn:hasCreatedBy"
        else:
            value, source = ctx.user, "--user"
        add("R2", _USER, value, source)
        users.append((value, source))

    if not rec.in_scope:
        return

    # R3 -- creator.
    if not rec.created_by and not ctx.has_elsewhere(subj, _CREATED_BY, path):
        if len(users) == 1 and users[0][1] != "--user":
            add("R3", _CREATED_BY, users[0][0], "copied dyn:hasUser")
        else:
            add("R3", _CREATED_BY, ctx.user, "--user")

    # R4 -- created date.
    created: Literal | None = _usable_date(rec.created_date)
    if not rec.created_date and not ctx.has_elsewhere(subj, _CREATED_DATE, path):
        value, source = _derive_date(rec, ctx, same_file_activities)
        if value is None:
            fallback_day, override = fallback
            value = Literal(fallback_day.isoformat(), datatype=_XSD_DATE)
            source = "file mtime" if override is None else "mtime override"
            result.mtime_dates.append((subj, value, override))
        add("R4", _CREATED_DATE, value, source)
        created = value
    elif created is None:
        stored = ctx.created_dates.get(subj)
        if stored is not None and stored.datatype in _DATE_TYPES:
            created = stored

    # R5 -- app version.
    if not rec.app_version and not ctx.has_elsewhere(subj, _APP_VERSION, path):
        if created is None:
            result.problems.append(
                f"{_short(subj)}: no usable created date to map onto the version timeline"
            )
            return
        version, flag = version_for(created)
        add("R5", _APP_VERSION, Literal(version, datatype=_XSD_STRING), version)
        if flag:
            result.version_flags.append((subj, created, version, flag))


def _derive_date(
    rec: _Record, ctx: Context, same_file_activities: list[URIRef]
) -> tuple[Literal | None, str]:
    """R4 value and source label, or ``(None, "")`` when nothing applies."""
    if rec.date_sources:
        pred, value = rec.date_sources[0]
        return value, _short(pred)
    linked = list(rec.generated_by) + ctx.generators.get(rec.subject, [])
    for act in linked:
        if act in ctx.activity_dates:
            return ctx.activity_dates[act][0], "generating activity"
    beside = {
        ctx.activity_dates[a][0]
        for a in same_file_activities
        if a != rec.subject and a in ctx.activity_dates
    }
    if len(beside) == 1:
        return beside.pop(), "activity in same file"
    return None, ""


def plan_graph(
    graph: Graph, path: Path, ctx: Context,
    fallback: tuple[date, MtimeOverride | None], group: str = ".",
) -> FileResult:
    """Plan every change one parsed file needs (no text work).

    Parameters
    ----------
    graph : Graph
        The file's graph.
    path : Path
        The file (identity for ``Context`` lookups).
    ctx : Context
        Tree-wide context.
    fallback : tuple of (date, MtimeOverride or None)
        The R4 last resort (``Context.fallback_date``).
    group : str
        Report group recorded on the result.

    Returns
    -------
    FileResult
        ``changes`` / ``removed`` filled; no text yet.
    """
    result = FileResult(path=path, group=group)
    scan = _scan_graph(graph, ctx.classes)
    activities = sorted(s for s, r in scan.records.items() if r.is_activity)
    for subj in sorted(scan.records):
        _plan_record(scan.records[subj], path, ctx, fallback, result, activities)
    return result


# ---------------------------------------------------------------------------
# Text editing
# ---------------------------------------------------------------------------


@dataclass
class _Token:
    kind: str
    text: str
    start: int
    end: int


@dataclass
class _Frame:
    """One predicate-object list: a statement, a ``[ ... ]`` or a ``( ... )``.

    Attributes
    ----------
    kind : str
        ``"statement"``, ``"bracket"`` or ``"collection"``.
    subject : str or None
        The statement's subject token (None for a bracket subject).
    predicates : list of _Token
        Predicate tokens at this frame's level.
    last_end : int
        End offset of the last token before the closing ``.``.
    """

    kind: str
    subject: str | None = None
    predicates: list[_Token] = field(default_factory=list)
    expect_predicate: bool = True
    last_end: int = 0


def _tokenize(text: str) -> list[_Token]:
    """Significant tokens of ``text`` (whitespace and comments dropped).

    Raises
    ------
    ValueError
        On a character no token rule matches (e.g. an unterminated string).
    """
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None or match.end() == pos:
            raise ValueError(f"cannot tokenise at offset {pos}: {text[pos:pos + 20]!r}")
        kind = match.lastgroup
        start, end = match.start(), match.end()
        pos = end
        if kind in ("ws", "comment"):
            continue
        word = match.group()
        if kind == "word" and len(word) > 1 and word.endswith("."):
            tokens.append(_Token("word", word[:-1], start, end - 1))
            tokens.append(_Token("punct", ".", end - 1, end))
            continue
        if kind == "word" and word == ".":
            kind = "punct"
        tokens.append(_Token(kind, word, start, end))
    return tokens


def _statements(text: str) -> list[_Frame]:
    """Every top-level statement of ``text`` with its predicate tokens.

    Raises
    ------
    ValueError
        From the tokenizer, or on an unterminated statement.
    """
    statements: list[_Frame] = []
    stack: list[_Frame] = []
    tokens = _tokenize(text)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not stack:
            if tok.text.startswith("@") or tok.text.upper() in ("PREFIX", "BASE"):
                sparql_style = not tok.text.startswith("@")
                i += 1
                while i < len(tokens):
                    if tokens[i].kind == "iri" and sparql_style:
                        break
                    if tokens[i].text == "." and not sparql_style:
                        break
                    i += 1
                i += 1
                continue
            if tok.text in ("[", "("):
                # A blank-node subject: never a record; consume it as a
                # statement with no subject token.
                stack.append(_Frame("statement"))
                stack.append(_Frame("bracket" if tok.text == "[" else "collection"))
            else:
                stack.append(_Frame("statement", subject=tok.text))
            i += 1
            continue

        frame = stack[-1]
        text_ = tok.text
        if frame.kind == "collection":
            if text_ == "[":
                stack.append(_Frame("bracket"))
            elif text_ == "(":
                stack.append(_Frame("collection"))
            elif text_ == ")":
                stack.pop()
                if stack[-1].kind != "collection":
                    stack[-1].expect_predicate = False
        elif frame.expect_predicate:
            if text_ == "]" and frame.kind == "bracket":
                stack.pop()
                if stack[-1].kind != "collection":
                    stack[-1].expect_predicate = False
            elif text_ == "." and frame.kind == "statement":
                frame.last_end = tokens[i - 1].end
                statements.append(stack.pop())
            elif text_ == ";":
                pass
            else:
                frame.predicates.append(tok)
                frame.expect_predicate = False
        else:
            if text_ == "[":
                stack.append(_Frame("bracket"))
            elif text_ == "(":
                stack.append(_Frame("collection"))
            elif text_ == ";":
                frame.expect_predicate = True
            elif text_ == "]" and frame.kind == "bracket":
                stack.pop()
                if stack[-1].kind != "collection":
                    stack[-1].expect_predicate = False
            elif text_ == "." and frame.kind == "statement":
                frame.last_end = tokens[i - 1].end
                statements.append(stack.pop())
        i += 1
    if stack:
        raise ValueError(f"unterminated {stack[-1].kind} at end of file")
    return statements


def _resolve(token: str, prefixes: dict[str, str]) -> str | None:
    """Full IRI of a predicate or subject token, or None."""
    if token == "a":
        return str(RDF.type)
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    if ":" in token and not token.startswith("_:"):
        label, local = token.split(":", 1)
        if label in prefixes:
            return prefixes[label] + local
    return None


def _file_newline(text: str) -> str:
    index = text.find("\n")
    if index > 0 and text[index - 1] == "\r":
        return "\r\n"
    return "\n"


def _line_newline(text: str, pos: int, fallback: str) -> str:
    """The newline sequence ending the line that holds ``pos``."""
    end = text.find("\n", pos)
    if end == -1:
        return fallback
    return "\r\n" if end > 0 and text[end - 1] == "\r" else "\n"


def _line_indent(text: str, pos: int) -> str | None:
    """Whitespace before ``pos`` on its line, or None if text precedes it."""
    line_start = text.rfind("\n", 0, pos) + 1
    indent = text[line_start:pos]
    return indent if indent.strip() == "" else None


class _Spelling:
    """How IRIs and literals are spelled in one file; adds prefixes lazily."""

    def __init__(self, text: str) -> None:
        self.matches = list(_PREFIX_RE.finditer(text))
        self.prefixes = {(m.group(1) or ""): m.group(2) for m in self.matches}
        self.added: dict[str, str] = {}

    def _label(self, ns: str, wanted: str) -> str | None:
        labels = sorted(lbl for lbl, iri in self.prefixes.items() if iri == ns and lbl)
        if wanted in labels:
            return wanted
        if labels:
            return labels[0]
        if wanted in self.prefixes:
            return None  # bound to something else: write the full IRI
        self.prefixes[wanted] = ns
        self.added[wanted] = ns
        return wanted

    def iri(self, iri: URIRef) -> str:
        text = str(iri)
        for ns, wanted in ((_DYN_NS, "dyn"), (_XSD_NS, "xsd"), (_PROV_NS, "prov")):
            if text.startswith(ns) and _SIMPLE_LOCAL_RE.match(text[len(ns):]):
                label = self._label(ns, wanted)
                if label is not None:
                    return f"{label}:{text[len(ns):]}"
        return f"<{text}>"

    def term(self, node: Node) -> str:
        if isinstance(node, URIRef):
            return self.iri(node)
        if isinstance(node, Literal):
            lexical = str(node).replace(chr(92), chr(92) * 2).replace('"', chr(92) + '"')
            if node.datatype is not None:
                return f'"{lexical}"^^{self.iri(node.datatype)}'
            if node.language:
                return f'"{lexical}"@{node.language}'
            return f'"{lexical}"'
        raise ValueError(f"cannot spell {node!r}")


def _prefix_edits(text: str, spelling: _Spelling, nl: str) -> list[tuple[int, int, str]]:
    """Insert each added ``@prefix`` line in alphabetical position.

    Lines landing at the same offset are merged into one edit so they
    keep their alphabetical order.
    """
    at: dict[int, str] = {}
    for label, ns in sorted(spelling.added.items()):
        line = f"@prefix {label}: <{ns}> ."
        for match in spelling.matches:
            if (match.group(1) or "") > label:
                pos = text.rfind("\n", 0, match.start()) + 1
                at[pos] = at.get(pos, "") + line + _line_newline(text, pos, nl)
                break
        else:
            if spelling.matches:
                last = spelling.matches[-1]
                end_nl = text.find("\n", last.end())
                if end_nl == -1:
                    pos = len(text)
                    at[pos] = at.get(pos, nl) + line + nl
                else:
                    pos = end_nl + 1
                    at[pos] = at.get(pos, "") + line + _line_newline(text, last.end(), nl)
            else:
                pos = 1 if text.startswith("\ufeff") else 0
                at[pos] = at.get(pos, "") + line + nl
    if 0 in at and not spelling.matches:
        at[0] += nl
    if 1 in at and not spelling.matches:
        at[1] += nl
    return [(pos, pos, new) for pos, new in at.items()]


def _insert_edits(
    text: str, frame: _Frame, items: list[tuple[URIRef, str]],
    prefixes: dict[str, str], nl: str,
) -> list[tuple[int, int, str]]:
    """Edits placing ``(predicate, 'pred obj')`` lines inside a statement.

    Each line goes before the first predicate of the statement whose IRI
    sorts after it (``a`` always stays first); lines with no such
    predicate are appended before the closing ``.``.
    """
    resolved = [(tok, _resolve(tok.text, prefixes)) for tok in frame.predicates]
    # Continuation indent: the first predicate line that starts a line.
    indent = next(
        (ind for tok, _ in resolved if (ind := _line_indent(text, tok.start))),
        "    ",
    )
    before: dict[int, list[str]] = defaultdict(list)
    tail: list[str] = []
    for pred, line in sorted(items, key=lambda item: str(item[0])):
        anchor = next(
            (
                n for n, (tok, iri) in enumerate(resolved)
                if tok.text != "a" and iri is not None and iri > str(pred)
            ),
            None,
        )
        (tail if anchor is None else before[anchor]).append(line)
    edits = []
    for n, lines in before.items():
        tok = resolved[n][0]
        own_indent = _line_indent(text, tok.start)
        if own_indent is not None:
            line_start = tok.start - len(own_indent)
            line_nl = _line_newline(text, tok.start, nl)
            new = "".join(f"{own_indent}{line} ;{line_nl}" for line in lines)
            edits.append((line_start, line_start, new))
        else:
            line_nl = _line_newline(text, tok.start, nl)
            new = "".join(f"{line} ;{line_nl}{indent}" for line in lines)
            edits.append((tok.start, tok.start, new))
    if tail:
        line_nl = _line_newline(text, frame.last_end, nl)
        new = "".join(f" ;{line_nl}{indent}{line}" for line in tail)
        edits.append((frame.last_end, frame.last_end, new))
    return edits


def _text_edits(text: str, result: FileResult) -> list[tuple[int, int, str]] | None:
    """All text edits for ``result``'s plan; None (with a problem) on failure."""
    try:
        statements = _statements(text)
    except ValueError as exc:
        result.problems.append(f"tokenizer: {exc}")
        return None
    spelling = _Spelling(text)
    prefixes = dict(spelling.prefixes)
    nl = _file_newline(text)
    by_subject: dict[str, list[_Frame]] = defaultdict(list)
    for frame in statements:
        if frame.subject is not None:
            iri = _resolve(frame.subject, prefixes)
            if iri is not None:
                by_subject[iri].append(frame)

    edits: list[tuple[int, int, str]] = []
    renames = {s for s, _, _ in result.removed}
    user_token = spelling.iri(_USER)
    for subj in sorted(renames):
        count = 0
        for frame in by_subject.get(str(subj), []):
            for tok in frame.predicates:
                if _resolve(tok.text, prefixes) == str(_OPERATOR):
                    edits.append((tok.start, tok.end, user_token))
                    count += 1
        if not count:
            result.problems.append(f"{_short(subj)}: dyn:hasOperator token not found in text")
            return None

    inserts: dict[URIRef, list[tuple[URIRef, str]]] = defaultdict(list)
    for change in result.changes:
        if change.rule == "R1":
            continue
        line = f"{spelling.iri(change.predicate)} {spelling.term(change.obj)}"
        inserts[change.subject].append((change.predicate, line))
    for subj, items in sorted(inserts.items()):
        frames = by_subject.get(str(subj))
        if not frames:
            result.problems.append(
                f"unhandled layout: {_short(subj)} has no statement of its own in the text"
            )
            return None
        edits.extend(_insert_edits(text, frames[0], items, prefixes, nl))
    edits.extend(_prefix_edits(text, spelling, nl))
    result.prefixes_added = sorted(spelling.added)
    return edits


# ---------------------------------------------------------------------------
# Verification and per-file driver
# ---------------------------------------------------------------------------


def _parse(text: str, path: Path) -> Graph:
    graph = Graph()
    graph.parse(data=text, format="turtle", publicID=path.resolve().as_uri())
    return graph


def _has_bnode(triple: tuple[Node, Node, Node]) -> bool:
    return isinstance(triple[0], BNode) or isinstance(triple[2], BNode)


def _check_graphs(before: Graph, after: Graph, result: FileResult) -> list[str]:
    """Problems if ``after`` is not ``before`` - removed + added."""
    removed = set(result.removed)
    added = {(c.subject, c.predicate, c.obj) for c in result.changes}
    problems = []
    missing = removed - set(before)
    if missing:
        problems.append(f"{len(missing)} R1 triple(s) to remove are not in the old graph")
    expected_plain = {t for t in before if not _has_bnode(t)} - removed | added
    after_plain = {t for t in after if not _has_bnode(t)}
    if expected_plain != after_plain:
        extra = len(after_plain - expected_plain)
        lost = len(expected_plain - after_plain)
        problems.append(
            f"graph check: {extra} unexpected and {lost} missing IRI-only triple(s)"
        )
    before_b = Graph()
    after_b = Graph()
    for triple in before:
        if _has_bnode(triple):
            before_b.add(triple)
    for triple in after:
        if _has_bnode(triple):
            after_b.add(triple)
    if len(before_b) != len(after_b) or (len(before_b) and not isomorphic(before_b, after_b)):
        problems.append("graph check: blank-node part changed")
    return problems


def plan_file(
    path: Path, ctx: Context, group: str = ".", graph: Graph | None = None,
    text: str | None = None,
) -> FileResult:
    """Compute the rewrite for one TTL file without writing it.

    Parameters
    ----------
    path : Path
        TTL file.
    ctx : Context
        Tree-wide context (built by ``run``).
    group : str
        Report group recorded on the result.
    graph, text : optional
        The already-parsed graph and decoded text, to skip a re-read.

    Returns
    -------
    FileResult
        ``new_bytes`` set only when there is something to change and every
        check passed.
    """
    fallback = ctx.fallback_date(path)
    if text is None:
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            result = FileResult(path=path, group=group)
            result.problems.append(f"not UTF-8: {exc}")
            return result
    if graph is None:
        try:
            graph = _parse(text, path)
        except Exception as exc:  # rdflib raises a variety of parser errors
            result = FileResult(path=path, group=group)
            result.problems.append(f"parse failed: {exc}")
            return result
    result = plan_graph(graph, path, ctx, fallback, group)
    if result.problems or not result.changes:
        return result
    edits = _text_edits(text, result)
    if edits is None:
        return result
    new_text = text
    for start, end, replacement in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        new_text = new_text[:start] + replacement + new_text[end:]
    result.problems.extend(_verify(graph, new_text, path, ctx, fallback, result))
    if not result.problems:
        result.new_bytes = new_text.encode("utf-8")
    return result


def _verify(
    before: Graph, new_text: str, path: Path, ctx: Context,
    fallback: tuple[date, MtimeOverride | None], result: FileResult,
) -> list[str]:
    """Re-parse, compare graphs, and re-plan (must find nothing)."""
    try:
        after = _parse(new_text, path)
    except Exception as exc:  # rdflib raises a variety of parser errors
        return [f"re-parse after edit failed: {exc}"]
    problems = _check_graphs(before, after, result)
    again = plan_graph(after, path, ctx, fallback)
    if again.changes or again.removed:
        problems.append(
            f"second pass still plans {len(again.changes)} change(s): not idempotent"
        )
    return problems


def migrate_file(
    path: Path, ctx: Context, *, apply: bool, group: str = ".",
    graph: Graph | None = None, text: str | None = None,
) -> FileResult:
    """Plan one file and, with ``apply``, write it and re-verify from disk.

    Parameters
    ----------
    path : Path
        TTL file to migrate.
    ctx : Context
        Tree-wide context.
    apply : bool
        Write the rewrite.  A file with any problem is never written.
    group : str
        Report group recorded on the result.
    graph, text : optional
        Already-parsed graph and text from the scan pass.

    Returns
    -------
    FileResult
        ``written`` is True only after a successful post-write check.
    """
    result = plan_file(path, ctx, group, graph, text)
    if not apply or result.new_bytes is None:
        return result
    before_bytes = path.read_bytes()
    before = graph if graph is not None else _parse(before_bytes.decode("utf-8"), path)
    fallback = ctx.fallback_date(path)
    path.write_bytes(result.new_bytes)
    logger.debug("wrote %s", path)
    problems = _verify(before, path.read_bytes().decode("utf-8"), path, ctx, fallback, result)
    if problems:
        # Restore the original bytes rather than leave a half-checked file.
        path.write_bytes(before_bytes)
        result.problems.extend(f"post-write (restored): {p}" for p in problems)
    else:
        result.written = True
    return result


# ---------------------------------------------------------------------------
# Tree walk
# ---------------------------------------------------------------------------


def default_roots() -> list[Path]:
    """``Config.USER_DATA_DIR`` plus the restricted twin when it exists."""
    root = Path(__file__).resolve().parents[2] / "src"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from dynamat.config import config

    roots = [Path(config.USER_DATA_DIR)]
    restricted = Path(config.RESTRICTED_DATA_DIR)
    if restricted.exists():
        roots.append(restricted)
    return roots


def parse_user(value: str) -> URIRef:
    """The ``--user`` argument as an IRI.

    Parameters
    ----------
    value : str
        ``dyn:Name``, ``<iri>`` or a bare ``http(s)://`` IRI.

    Returns
    -------
    URIRef

    Raises
    ------
    ValueError
        For anything else.
    """
    text = value.strip()
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1]
    if text.startswith("dyn:") and _SIMPLE_LOCAL_RE.match(text[4:]):
        return URIRef(_DYN_NS + text[4:])
    if re.match(r"^https?://\S+$", text):
        return URIRef(text)
    raise ValueError(f"--user must be dyn:Name or a full IRI, got {value!r}")


def _normalise_prefix(prefix: str) -> str:
    cleaned = prefix.replace(chr(92), "/").strip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _is_excluded(rel: str, excludes: list[str]) -> bool:
    return any(rel == ex or rel.startswith(ex + "/") for ex in excludes if ex)


def _group_of(rel_path: Path) -> str:
    parts = rel_path.parent.parts[:_GROUP_DEPTH]
    return "/".join(parts) if parts else "."


@dataclass
class RunResult:
    """Everything one run found.

    Attributes
    ----------
    scanned : dict
        Per root, a ``Counter`` of files scanned per group (plus the key
        ``"<excluded>"``).
    results : list of FileResult
        One per file that holds a change, a note or a problem.
    ctx : Context
        The tree-wide context.
    timeline_check : Counter
        ``(mapped version, stored version)`` for every stamp-scope record
        that already stores a version, dated by its modified date when it
        has one (the version is refreshed on each save), else its created
        date.
    """

    scanned: dict[Path, Counter]
    results: list[FileResult]
    ctx: Context
    timeline_check: Counter


def run(
    roots: list[Path], *, user: URIRef, apply: bool,
    excludes: list[str] | None = None, ontology_dir: Path | None = None,
    classes: ClassIndex | None = None,
    mtime_overrides: list[MtimeOverride] | None = None,
) -> RunResult:
    """Scan every ``*.ttl`` under ``roots``, then plan (and apply) each file.

    Parameters
    ----------
    roots : list of Path
        Scan roots, walked recursively.
    user : URIRef
        The ``--user`` IRI.
    apply : bool
        Write the rewrites; otherwise a dry run.
    excludes : list of str, optional
        Path prefixes relative to each root to leave out.
    ontology_dir : Path, optional
        Ontology folder; default ``src/dynamat/ontology`` of this repo.
    classes : ClassIndex, optional
        An already-loaded class index; ``ontology_dir`` is then ignored.
    mtime_overrides : list of MtimeOverride, optional
        Dates replacing the R4 file-mtime fallback in matching files.

    Returns
    -------
    RunResult

    Raises
    ------
    ValueError
        When an override matches no scanned file.  Raised after the scan
        and before any file is planned or written.
    """
    if classes is None:
        classes = load_class_index(ontology_dir or default_ontology_dir())
    ctx = Context(classes=classes, user=user, mtime_overrides=list(mtime_overrides or []))
    prefixes = [_normalise_prefix(ex) for ex in (excludes or [])]
    scanned: dict[Path, Counter] = {}
    results: list[FileResult] = []
    pending: list[tuple[Path, str, Graph, str]] = []
    timeline_check: Counter = Counter()
    for root in roots:
        counts: Counter = Counter()
        scanned[root] = counts
        if not root.exists():
            logger.warning("scan root %s does not exist", root)
            continue
        for path in sorted(root.rglob("*.ttl")):
            rel = path.relative_to(root)
            if _is_excluded(rel.as_posix(), prefixes):
                counts["<excluded>"] += 1
                continue
            group = _group_of(rel)
            counts[group] += 1
            ctx.rel_paths[path] = rel.as_posix()
            try:
                text = path.read_bytes().decode("utf-8")
                graph = _parse(text, path)
            except Exception as exc:  # decode or rdflib parser errors
                failed = FileResult(path=path, group=group)
                failed.problems.append(f"parse failed: {exc}")
                results.append(failed)
                continue
            scan = _scan_graph(graph, classes)
            ctx.add_scan(path, scan)
            for rec in scan.records.values():
                if rec.in_scope and rec.app_version:
                    when = _usable_date(list(graph.objects(rec.subject, _MODIFIED_DATE)))
                    when = when or _usable_date(rec.created_date)
                    if when is not None:
                        mapped, _ = version_for(when)
                        for stored in rec.app_version:
                            timeline_check[(mapped, str(stored))] += 1
            if scan.needs_work():
                pending.append((path, group, graph, text))
    ctx.finish()
    unmatched = [
        o.label for o in ctx.mtime_overrides
        if not any(o.matches(rel) for rel in ctx.rel_paths.values())
    ]
    if unmatched:
        raise ValueError(
            "--mtime-date-override matches no scanned file: " + ", ".join(unmatched)
        )
    for path, group, graph, text in pending:
        result = migrate_file(path, ctx, apply=apply, group=group, graph=graph, text=text)
        if result.changes or result.problems or result.notes:
            results.append(result)
    for subj, paths in ctx.multi_typed.items():
        logger.info("%s is typed in %d files; stamps planned in %s", subj, len(paths), paths[0])
    return RunResult(scanned, results, ctx, timeline_check)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _rel(path: Path, roots: list[Path]) -> str:
    for root in roots:
        if _under(path, root):
            return path.relative_to(root).as_posix()
    return str(path)


_RULE_TITLES = {
    "R1": "R1 dyn:hasOperator -> dyn:hasUser",
    "R2": "R2 dyn:hasUser on activities",
    "R3": "R3 dyn:hasCreatedBy",
    "R4": "R4 dyn:hasCreatedDate",
    "R5": "R5 dyn:hasAppVersion",
}


def print_report(outcome: RunResult, roots: list[Path], *, apply: bool, verbose: bool) -> int:
    """Print the report; return the exit code (1 when any file failed)."""
    ok = [r for r in outcome.results if not r.problems]
    failed = [r for r in outcome.results if r.problems]
    changes = [c for r in ok for c in r.changes]

    for root in roots:
        counts = outcome.scanned.get(root, Counter())
        files = sum(v for k, v in counts.items() if k != "<excluded>")
        excluded = counts.get("<excluded>", 0)
        print(f"Scan root: {root}  ({files} files, {excluded} excluded)")

    if verbose:
        print("\nPer file:")
        for r in outcome.results:
            rules = Counter(c.rule for c in r.changes)
            status = "written" if r.written else ("FAILED" if r.problems else "ok")
            summary = ", ".join(f"{k} {v}" for k, v in sorted(rules.items())) or "-"
            extra = f" +@prefix {','.join(r.prefixes_added)}" if r.prefixes_added else ""
            print(f"  {_rel(r.path, roots)}: {summary}{extra} [{status}]")
            for note in r.notes:
                print(f"    note: {note}")

    print("\nPer rule (triples / files, sub-rows by value source):")
    for rule, title in _RULE_TITLES.items():
        mine = [(r, c) for r in ok for c in r.changes if c.rule == rule]
        nfiles = len({id(r) for r, _ in mine})
        print(f"  {title:<40} {len(mine):>6} {nfiles:>6}")
        by_source = Counter(c.source for _, c in mine)
        for source, n in sorted(by_source.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"      {source:<36} {n:>6}")

    print("\nRecords changed per class (records; triples per rule):")
    per_class: dict[str, dict] = defaultdict(lambda: {"records": set(), "rules": Counter()})
    for c in changes:
        per_class[c.cls]["records"].add(c.subject)
        per_class[c.cls]["rules"][c.rule] += 1
    header = f"  {'class':<34} {'records':>7}" + "".join(f" {k:>5}" for k in _RULE_TITLES)
    print(header)
    for cls in sorted(per_class, key=lambda k: (-len(per_class[k]["records"]), k)):
        row = per_class[cls]
        print(
            f"  {cls:<34} {len(row['records']):>7}"
            + "".join(f" {row['rules'].get(k, 0):>5}" for k in _RULE_TITLES)
        )

    mtime = [(r, s, v, o) for r in ok for s, v, o in r.mtime_dates]
    print(f"\nDate from file mtime -- review these ({len(mtime)} record(s)):")
    overridden = sum(o is not None for _, _, _, o in mtime)
    if outcome.ctx.mtime_overrides:
        print(
            f"  {overridden} dated by --mtime-date-override (marked), "
            f"{len(mtime) - overridden} by the file's modification date"
        )
    for r, subj, value, override in mtime:
        mark = f"  [override {override.label}]" if override is not None else ""
        print(f"  {_rel(r.path, roots)}  {_short(subj)}  {value}{mark}")

    flags = [(r, f) for r in ok for f in r.version_flags]
    if flags:
        print(f"\nVersion-timeline flags ({len(flags)} record(s)):")
        counts = Counter(flag for _, (_, _, _, flag) in flags)
        print(
            f"  predate the first entry (mapped to {_VERSION_TIMELINE[0][1]}): "
            f"{counts.get('predates', 0)};  within {_BOUNDARY_WINDOW.days} day of a "
            f"change: {counts.get('boundary', 0)}"
        )
        shown = flags if verbose else flags[:10]
        for r, (subj, created, version, flag) in shown:
            print(f"  [{flag}] {_short(subj)}  created {created}  -> {version}")
        if len(flags) > len(shown):
            print(f"  ... {len(flags) - len(shown)} more (--verbose)")

    if outcome.timeline_check:
        agree = sum(n for (m, s), n in outcome.timeline_check.items() if m == s)
        total = sum(outcome.timeline_check.values())
        print(
            f"\nTimeline vs stored dyn:hasAppVersion (dated by modified, else created): "
            f"{agree} of {total} agree"
        )
        for (mapped, stored), n in sorted(outcome.timeline_check.items(), key=str):
            if mapped != stored:
                print(f"  timeline {mapped} but stored {stored}: {n}")

    ctx = outcome.ctx
    if ctx.user not in ctx.users_declared:
        print(f"\nWARNING: --user {ctx.user} is not typed dyn:User anywhere in the scan roots")
    if ctx.unknown_types:
        print("\nSubjects typed only with dyn: classes the ontology does not declare "
              "(left alone):")
        for cls, n in ctx.unknown_types.most_common():
            print(f"  {cls}: {n}")
    if ctx.multi_typed:
        print(f"\nRecords typed in more than one file (stamped in the first): {len(ctx.multi_typed)}")
        for subj, paths in sorted(ctx.multi_typed.items()):
            print(f"  {_short(subj)}: " + ", ".join(_rel(p, roots) for p in paths))

    if failed:
        print(f"\nUnhandled / failed files ({len(failed)}), left untouched:")
        for r in failed:
            for problem in r.problems:
                print(f"  {_rel(r.path, roots)}: {problem}")

    removed = sum(len(r.removed) for r in ok)
    files = [r for r in ok if r.changes]
    prefix_files = sum(bool(r.prefixes_added) for r in files)
    print("=" * 60)
    print(f"Records changed:        {len({c.subject for c in changes})}")
    print(f"Triples added:          {len(changes)}  (R1 renames included)")
    print(f"Triples removed (R1):   {removed}")
    print(f"Files changed:          {len(files)}  (+@prefix in {prefix_files})")
    print(f"Files with problems:    {len(failed)}")
    print(f"Graph check + second pass (0 changes) passed in {len(files)} file(s)")
    if apply:
        print(f"Files written + post-write check passed: {sum(r.written for r in outcome.results)}")
    elif files and not failed:
        print("Dry run complete.  Re-run with --apply to write.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill dyn:hasCreatedBy / hasCreatedDate / hasAppVersion and "
            "move activity operators onto dyn:hasUser (dry run unless --apply)."
        ),
    )
    parser.add_argument(
        "roots",
        nargs="*",
        type=Path,
        help=(
            "Scan roots, walked recursively for *.ttl.  Default: "
            "Config.USER_DATA_DIR plus Config.RESTRICTED_DATA_DIR when it exists."
        ),
    )
    parser.add_argument(
        "--dir",
        "--data-dir",
        dest="dirs",
        type=Path,
        action="append",
        default=[],
        help="Alias for a positional root (repeatable).",
    )
    parser.add_argument(
        "--user",
        required=True,
        help="Backfill user IRI: dyn:Name or a full IRI (required, no default).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Path prefix relative to each root to leave out (repeatable).",
    )
    parser.add_argument(
        "--ontology-dir",
        type=Path,
        default=None,
        help="Ontology folder for the class hierarchy (default: src/dynamat/ontology).",
    )
    parser.add_argument(
        "--mtime-date-override",
        dest="mtime_overrides",
        action="append",
        default=[],
        metavar="PATH=YYYY-MM-DD",
        help=(
            "Date to write instead of the file mtime for records in files at "
            "or under PATH (relative to the scan root) that fall back to the "
            "mtime (repeatable; longest match wins).  Must match a scanned file."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the changes.  Without it the tool only reports.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Per-file detail and every version-timeline flag.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        user = parse_user(args.user)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        overrides = [parse_mtime_override(v) for v in args.mtime_overrides]
    except ValueError as exc:
        parser.error(f"--mtime-date-override: {exc}")

    roots = list(args.roots) + list(args.dirs) or default_roots()
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}")
    print(f"Backfill user: {user}")
    for ex in args.exclude:
        print(f"Exclude: {ex}")
    for override in overrides:
        print(f"Mtime-date override: {override.label}")
    try:
        outcome = run(
            roots, user=user, apply=args.apply, excludes=args.exclude,
            ontology_dir=args.ontology_dir, mtime_overrides=overrides,
        )
    except ValueError as exc:
        print(f"error: {exc}; nothing was planned or written", file=sys.stderr)
        return 2
    return print_report(outcome, roots, apply=args.apply, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
