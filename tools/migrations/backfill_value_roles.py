"""Type every stored value with its role: Specified, Measured or Determined.

Value roles (branch ``feat/value-roles``, 2026-12-10): every stored
measurement, a ``qudt:QuantityValue`` point value or a
``dyn:BoundsQuantityValue`` corridor, is also typed with the role it
plays: ``dyn:SpecifiedValue``, ``dyn:MeasuredValue`` or
``dyn:DeterminedValue`` (the PMD Core Ontology's specification,
measurement and calculation datum).  The writers type every new value
(:func:`dynamat.ontology.value_roles.write_role`).  Stored values predate
the types, and the readers fall back to the ``dc:source`` word and the
property's entry role (:func:`dynamat.ontology.value_roles.stored_role`)
until this script types them.

Targets, per the 2026-12-10 census of the data tree, the restricted tree
and the platform's own ``src/dynamat/ontology/class_individuals``:
17,530 values under the 109 properties that carry ``dyn:hasValueRole``.
17,341 are blank nodes (15,477 point values, 1,864 corridors), none typed
yet.  The other 189 are bare numbers (legacy SHPB records), which have no
node to type.

When to run
-----------
Once, on a data tree written before the value roles.  Run it on a clean
data repository so the rewrite lands as its own commit there.  The roles
come from the ontology of the checkout it runs in (``dyn:hasValueRole``,
``dyn:hasValueRoleOrder``), so run it from the commit that introduced
them or a later one.  The platform's ``class_individuals`` are not a data
tree: pass the folder explicitly to type them.

Rules
-----
An untyped value gets the role of the first rule that applies.  Rules 1
and 9 to 11 are the writers' own rule (``write_role``), so a backfilled
value reads as if it were written today.  Rules 2 to 8 correct values
whose ``dc:source`` word says where a value came from but not what it
is:

1. ``dc:source`` "Computed" or "Consensus": Determined.
2. A value on a ``dyn:ShiftSearchRun`` (the shift search's chosen run):
   Determined.  It is the search's output, stored with no source word.
   The writer names this role too (same branch).
3. ``dyn:hasDistanceFromSpecimen`` with ``dc:source`` "Experimental":
   Determined.  These gauge distances were worked out from pulse lags at
   an assumed wave speed (ruled 2026-10-26;
   ``consensus_runner.DERIVED_DISTANCE_SOURCES``).
4. A ``dc:bibliographicCitation`` that starts with "Derived": Determined.
   This covers the sqrt(E/rho) wave speeds entered as "User".
5. A citation that opens with "Measured" or "User measured": Measured.
   These are lab readings: calibration steps, tape distances.  The word
   further into a citation does not count ("factory shunt ...;
   consistent with measured CAL A/B step ratio" is a specification).
6. A citation that names a specification ("spec", "Spec-Sheet",
   "specification": a manufacturer's sheet, "User Spec", "Program
   Spec"), the RelPulse handbook ("RelPulse") or an assumption
   ("Assumed"): Specified.
7. A citation that opens with "Google" or "Web search": Measured.  The
   value was reported by others, with no document named.
8. ``dc:source`` "Experimental": Measured.  A process reading stored
   beside its set point.
9. A corridor on a property that holds Specified: Specified (a search
   box, a tolerance band).
10. ``dc:source`` "Literature" on a property with a
    ``dyn:hasLiteratureValueRole``: that role.  A bar's or a shaper
    disc's size from a document is nominal, so Specified.
11. The property's entry role (``dyn:hasValueRole``).

The report lists every value whose new role differs from the role the
readers give it today (``stored_role``: the source word, else the entry
role), grouped by rule, property and citation; ``--list-corrections``
lists each one with its file.  Uncited ``"Literature"`` values take
rule 10 or 11 and are counted apart, for review.

A role the property does not hold (one outside its
``dyn:hasValueRoleOrder``) is a conflict.  The value is left untyped and
listed.  Never touched: values already typed with a role class, bare
numbers (counted per property), objects that are neither a
``qudt:QuantityValue`` nor a ``dyn:BoundsQuantityValue`` (listed), and
values of properties that carry no role.

Editing and invariants
----------------------
The role class is appended to the node's ``a`` list, giving
``a qudt:QuantityValue, dyn:MeasuredValue``: the writers' order, laid out
the way rdflib lays out a type list.  The text edit goes through
:mod:`dynamat.ontology.turtle_text` (string-, IRI- and comment-aware), so
every untouched byte survives.  A file that does not bind ``dyn:`` gains
``@prefix dyn:`` in its prefix block.

To find each value's block in the text, the script marks a copy of it.
A throwaway triple ``<urn:x-backfill-value-roles:block> N`` goes at the
head of every blank-node block: a ``[ ... ]``, a ``[]`` subject, or a
``_:label`` subject.  The copy is parsed, and each value node's mark
names its block, wherever the node sits: nested in another block, one of
several values under one predicate, or a labelled node that two subjects
reference.  A node whose block has no ``a`` to append to, or that is
marked twice, is an unhandled layout: the file is listed and left alone.

Each file is re-parsed after the edit.  It is written only when both of
these hold:

* the new graph equals the marked graph without its marks, plus exactly
  the planned type triples: IRI-only triples compared as sets, the
  blank-node part compared up to isomorphism; and
* planning the new text again types nothing.

A file that fails a check is reported, counted as failed and left
untouched, and the run exits 1.  With ``--apply``, each written file is
re-read from disk and checked again, and restored if the check fails.

Usage
-----
    # dry run over Config.USER_DATA_DIR (+ Config.RESTRICTED_DATA_DIR
    # when it exists)
    python tools/migrations/backfill_value_roles.py

    # an explicit tree (positional, repeatable; --dir / --data-dir are
    # aliases)
    python tools/migrations/backfill_value_roles.py <data tree>

    # every value whose role differs from today's read, with its file
    # and citation
    python tools/migrations/backfill_value_roles.py <data tree> --list-corrections

    # leave a subtree out (path prefix relative to the root, repeatable)
    python tools/migrations/backfill_value_roles.py <data tree> --exclude .crash_recovery

    # write the changes
    python tools/migrations/backfill_value_roles.py <data tree> --apply
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from rdflib import BNode, Graph, Literal, URIRef  # noqa: E402
from rdflib.compare import isomorphic  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402
from rdflib.term import Node  # noqa: E402

from dynamat.ontology import turtle_text  # noqa: E402
from dynamat.ontology.value_roles import (  # noqa: E402
    DETERMINED,
    LITERATURE_SOURCE,
    MEASURED,
    ROLE_CLASSES,
    ROLES,
    SOURCE_ROLES,
    SPECIFIED,
    entry_role,
    literature_role,
    role_from,
    role_of_node,
    role_order,
)

logger = logging.getLogger("backfill_value_roles")

_DYN_NS = "https://dynamat.utep.edu/ontology#"
_DC_NS = "http://purl.org/dc/terms/"
_QUDT_NS = "http://qudt.org/schema/qudt/"

_QUANTITY_VALUE = URIRef(_QUDT_NS + "QuantityValue")
_BOUNDS = URIRef(_DYN_NS + "BoundsQuantityValue")
_SHIFT_SEARCH_RUN = URIRef(_DYN_NS + "ShiftSearchRun")
_DISTANCE = URIRef(_DYN_NS + "hasDistanceFromSpecimen")
_DC_SOURCE = URIRef(_DC_NS + "source")
_DC_CITATION = URIRef(_DC_NS + "bibliographicCitation")
_HAS_VALUE_ROLE = URIRef(_DYN_NS + "hasValueRole")
_HAS_VALUE_ROLE_ORDER = URIRef(_DYN_NS + "hasValueRoleOrder")

# The throwaway predicate that marks each blank-node block in the parsed copy.
_MARK = URIRef("urn:x-backfill-value-roles:block")

# Cheap pre-filter: a file without this substring holds no value to type
# (it matches qudt:QuantityValue and dyn:BoundsQuantityValue alike).
_PREFILTER = b"QuantityValue"

# Rule names, in the order they are tried (the report's row order).
RULE_SOURCE = "1 source Computed / Consensus"
RULE_SEARCH_RUN = "2 shift search's chosen run"
RULE_PULSE_LAG_DISTANCE = "3 gauge distance from pulse lags"
RULE_DERIVED = "4 citation: derived"
RULE_MEASURED = "5 citation: measured"
RULE_SPECIFICATION = "6 citation: specification / handbook / assumed"
RULE_WEB = "7 citation: web search"
RULE_EXPERIMENTAL = "8 source Experimental: a reading"
RULE_CORRIDOR = "9 corridor"
RULE_LITERATURE = "10 source Literature: a nominal size"
RULE_ENTRY = "11 entry role"
RULES: tuple[str, ...] = (
    RULE_SOURCE, RULE_SEARCH_RUN, RULE_PULSE_LAG_DISTANCE, RULE_DERIVED, RULE_MEASURED,
    RULE_SPECIFICATION, RULE_WEB, RULE_EXPERIMENTAL, RULE_CORRIDOR, RULE_LITERATURE, RULE_ENTRY,
)
_DERIVED_RE = re.compile(r"^\s*derived\b", re.IGNORECASE)
# An opening phrase only: the word later in a citation can describe a check.
_MEASURED_RE = re.compile(r"^\s*(?:user\s+)?measured\b", re.IGNORECASE)
# "spec" as a word (not "specimen"), "Spec-Sheet", "specification", the
# RelPulse handbook, an assumption.
_SPECIFICATION_RE = re.compile(r"\bspec\b|\bspecification\b|\brelpulse\b|^\s*assumed\b", re.IGNORECASE)
_WEB_RE = re.compile(r"^\s*(?:google|web search)\b", re.IGNORECASE)

# Column width of the property name in the report.
_PROP_WIDTH = 34
# Citation characters shown per report line.
_CITATION_CHARS = 90


@dataclass(frozen=True)
class PropertyRoles:
    """
    The roles one property's values may play.

    Attributes
    ----------
    entry : str or None
        ``dyn:hasValueRole``: the role of a value entered for it.
    order : tuple of str
        ``dyn:hasValueRoleOrder``: the roles it holds, in read order.
    literature : str or None
        ``dyn:hasLiteratureValueRole``: the role of its "Literature"
        values, where it is not the entry role.
    """

    entry: str | None
    order: tuple[str, ...]
    literature: str | None = None


def role_table(ontology_graph: Graph) -> dict[URIRef, PropertyRoles]:
    """
    Every property that carries a value role, with its roles.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph holding the property definitions.

    Returns
    -------
    dict of rdflib.URIRef to PropertyRoles
    """
    props = set(ontology_graph.subjects(_HAS_VALUE_ROLE, None))
    props |= set(ontology_graph.subjects(_HAS_VALUE_ROLE_ORDER, None))
    return {
        p: PropertyRoles(entry_role(ontology_graph, p), role_order(ontology_graph, p),
                         literature_role(ontology_graph, p))
        for p in props if isinstance(p, URIRef)
    }


def _text(node: Node | None) -> str | None:
    return None if node is None else str(node)


def decide(
    graph: Graph, subject: Node, prop: URIRef, node: Node, roles: PropertyRoles,
) -> tuple[str | None, str]:
    """
    The role an untyped stored value gets, and the rule that gave it.

    Parameters
    ----------
    graph : rdflib.Graph
        The file's graph.
    subject : rdflib.term.Node
        The subject that holds the value.
    prop : rdflib.URIRef
        The property the value is stored on.
    node : rdflib.term.Node
        The value node.
    roles : PropertyRoles
        The property's roles.

    Returns
    -------
    tuple of (str or None, str)
        The role word (``None`` when the property names no entry role) and
        the rule name (:data:`RULES`).  The role is not checked against
        ``roles.order`` here.
    """
    source = _text(graph.value(node, _DC_SOURCE))
    citation = _text(graph.value(node, _DC_CITATION)) or ""
    if source in SOURCE_ROLES:
        return SOURCE_ROLES[source], RULE_SOURCE
    if (subject, RDF.type, _SHIFT_SEARCH_RUN) in graph:
        return DETERMINED, RULE_SEARCH_RUN
    if prop == _DISTANCE and source == "Experimental":
        return DETERMINED, RULE_PULSE_LAG_DISTANCE
    if _DERIVED_RE.search(citation):
        return DETERMINED, RULE_DERIVED
    if _MEASURED_RE.search(citation):
        return MEASURED, RULE_MEASURED
    if _SPECIFICATION_RE.search(citation):
        return SPECIFIED, RULE_SPECIFICATION
    if _WEB_RE.search(citation):
        return MEASURED, RULE_WEB
    if source == "Experimental":
        return MEASURED, RULE_EXPERIMENTAL
    if (node, RDF.type, _BOUNDS) in graph and SPECIFIED in roles.order:
        return SPECIFIED, RULE_CORRIDOR
    if source == LITERATURE_SOURCE and roles.literature:
        return roles.literature, RULE_LITERATURE
    return roles.entry, RULE_ENTRY


@dataclass
class Decision:
    """
    One value the script types (or, a conflict, would type).

    Attributes
    ----------
    subject, predicate : rdflib.term.Node
        Where the value is stored (the first place, for a node two
        subjects reference).
    role : str or None
        The role the rule gives.
    rule : str
        The rule name (:data:`RULES`).
    source, citation : str or None
        The value's ``dc:source`` and ``dc:bibliographicCitation``.
    corridor : bool
        The value is a ``dyn:BoundsQuantityValue``.
    legacy : str or None
        The role the readers give the untyped value today
        (:func:`~dynamat.ontology.value_roles.role_from`: the source
        word, else the entry role).
    node : rdflib.term.Node
        The value node, in the marked graph of the file (planning only).
    block : int or None
        Index of the node's block in the file's text (planning only).
    """

    subject: Node
    predicate: URIRef
    role: str | None
    rule: str
    source: str | None
    citation: str | None
    corridor: bool
    legacy: str | None = None
    node: Node = field(repr=False, default=None)
    block: int | None = field(repr=False, default=None)

    @property
    def changes_read(self) -> bool:
        """The new role differs from the role the readers give the value today."""
        return self.role != self.legacy


@dataclass
class FileResult:
    """
    The outcome of planning (and with ``--apply`` writing) one TTL file.

    Attributes
    ----------
    path : Path
        The file.
    typed : list of Decision
        Values typed (planned in a dry run).
    conflicts : list of Decision
        Values whose rule gives a role the property does not hold; left
        untyped.
    already : Counter
        Values already typed, per role.
    literals : Counter
        Bare-number values, per property.
    other : list of tuple
        ``(subject, predicate, kind)`` of objects that are not a value
        node (an IRI, an untyped blank node); left alone.
    prefixes_added : list of str
        Prefix labels added to the file.
    problems : list of str
        Why the file was left alone.
    new_bytes : bytes or None
        The rewrite, when there is one and every check passed.
    written : bool
        Written and re-checked from disk.
    """

    path: Path
    typed: list[Decision] = field(default_factory=list)
    conflicts: list[Decision] = field(default_factory=list)
    already: Counter = field(default_factory=Counter)
    literals: Counter = field(default_factory=Counter)
    other: list[tuple[Node, URIRef, str]] = field(default_factory=list)
    prefixes_added: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    new_bytes: bytes | None = None
    written: bool = False

    def has_findings(self) -> bool:
        """Anything to report: a value typed or not, a problem."""
        return bool(self.typed or self.conflicts or self.already or self.literals
                    or self.other or self.problems)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def _parse(text: str) -> Graph:
    graph = Graph()
    graph.parse(data=text, format="turtle")
    return graph


def _blocks(text: str) -> list[tuple[int, turtle_text.Frame]]:
    """
    Every blank-node block of *text*: ``(mark offset, frame of its predicates)``.

    A ``[ ... ]`` object at any depth (the mark goes after the ``[``), a
    ``[]`` statement subject (its predicates are the statement's) and a
    ``_:label`` statement subject (the mark goes after the label).  A
    statement with an IRI subject is no block; its nested brackets are.
    """
    found: list[tuple[int, turtle_text.Frame]] = []

    def walk(frame: turtle_text.Frame) -> None:
        for _, child in frame.brackets:
            found.append((child.start + 1, child))
            walk(child)

    for statement in turtle_text.statements(text):
        if statement.subject is None:
            found.append((statement.start + 1, statement))
        elif statement.subject.startswith("_:"):
            found.append((statement.start + len(statement.subject), statement))
        walk(statement)
    return found


def _marked(text: str, blocks: list[tuple[int, turtle_text.Frame]]) -> str:
    """*text* with ``<mark> N ;`` at the head of block N."""
    return turtle_text.apply_edits(
        text, [(offset, offset, f" <{_MARK}> {n} ;") for n, (offset, _) in enumerate(blocks)])


def _type_index(frame: turtle_text.Frame, prefixes: dict[str, str]) -> int | None:
    """Index of the frame's ``a`` / ``rdf:type`` predicate, or ``None``."""
    for i, token in enumerate(frame.predicates):
        if token.text == "a" or turtle_text.resolve(token.text, prefixes) == str(RDF.type):
            return i
    return None


def plan_graph(graph: Graph, table: dict[URIRef, PropertyRoles], result: FileResult) -> None:
    """
    Decide the role of every untyped value in *graph*; fill *result*.

    Parameters
    ----------
    graph : rdflib.Graph
        The file's graph (the marked copy when planning an edit).
    table : dict
        :func:`role_table`.
    result : FileResult
        Receives the decisions, conflicts and counts.
    """
    seen: dict[Node, Decision] = {}
    for subject, prop, node in graph:
        roles = table.get(prop)
        if roles is None:
            continue
        if isinstance(node, Literal):
            result.literals[prop] += 1
            continue
        types = set(graph.objects(node, RDF.type))
        if _QUANTITY_VALUE not in types and _BOUNDS not in types:
            result.other.append((subject, prop, "untyped blank node" if isinstance(node, BNode) else "IRI"))
            continue
        if not isinstance(node, BNode):
            result.other.append((subject, prop, "named value node"))
            continue
        stored = role_of_node(graph, node)
        if stored is not None:
            result.already[stored] += 1
            continue
        role, rule = decide(graph, subject, prop, node, roles)
        source = _text(graph.value(node, _DC_SOURCE))
        decision = Decision(subject, prop, role, rule, source, _text(graph.value(node, _DC_CITATION)),
                            _BOUNDS in types, role_from(None, source, roles.entry), node)
        if node in seen:
            # A labelled node two subjects reference: one role for both.
            if seen[node].role != role:
                result.problems.append(
                    f"{node} is held by two properties that give it different roles "
                    f"({seen[node].role} by {seen[node].rule}, {role} by {rule})")
            continue
        seen[node] = decision
        if role is None or role not in roles.order:
            result.conflicts.append(decision)
        else:
            result.typed.append(decision)


def _scan(text: str, table: dict[URIRef, PropertyRoles], path: Path) -> tuple[FileResult, list, Graph | None]:
    """Mark, parse and plan one file's text: ``(result, blocks, marked graph)``."""
    result = FileResult(path=path)
    try:
        blocks = _blocks(text)
    except ValueError as exc:
        result.problems.append(f"tokenizer: {exc}")
        return result, [], None
    try:
        graph = _parse(_marked(text, blocks).lstrip("﻿"))
    except Exception as exc:  # rdflib raises a variety of parser errors
        result.problems.append(f"parse failed (marked copy): {exc}")
        return result, blocks, None
    plan_graph(graph, table, result)
    return result, blocks, graph


def _edits(
    text: str, result: FileResult, blocks: list, graph: Graph,
) -> list[tuple[int, int, str]] | None:
    """The text edits for ``result.typed``; ``None`` (a problem recorded) on an unhandled layout."""
    prefixes = turtle_text.prefix_map(text)
    spelling = turtle_text.Spelling(text)
    nl = turtle_text.file_newline(text)
    edits: list[tuple[int, int, str]] = []
    for decision in result.typed:
        marks = [int(m) for m in graph.objects(decision.node, _MARK)]
        if len(marks) != 1:
            result.problems.append(
                f"value of {decision.predicate} on {decision.subject}: "
                f"{'no block found' if not marks else 'marked twice'} in the text")
            return None
        decision.block = marks[0]
        frame = blocks[marks[0]][1]
        index = _type_index(frame, prefixes)
        if index is None or not frame.objects[index]:
            result.problems.append(
                f"value of {decision.predicate} on {decision.subject}: its block has no 'a' to append to")
            return None
        edits.append(turtle_text.append_object_edit(
            text, frame, index, spelling.iri(ROLE_CLASSES[decision.role]), nl))
    if spelling.added:
        result.prefixes_added = sorted(spelling.added)
        edits.extend(turtle_text.prefix_edits(text, spelling, nl))
    return edits


def _has_bnode(triple: tuple[Node, Node, Node]) -> bool:
    return isinstance(triple[0], BNode) or isinstance(triple[2], BNode)


def _check_graphs(marked: Graph, after: Graph, result: FileResult) -> list[str]:
    """Problems if *after* is not *marked* without its marks plus exactly the planned types."""
    expected = Graph()
    for triple in marked:
        if triple[1] != _MARK:
            expected.add(triple)
    for decision in result.typed:
        expected.add((decision.node, RDF.type, ROLE_CLASSES[decision.role]))
    problems = []
    if len(after) != len(expected):
        problems.append(f"graph check: {len(after)} triples, expected {len(expected)}")
    plain_expected = {t for t in expected if not _has_bnode(t)}
    plain_after = {t for t in after if not _has_bnode(t)}
    if plain_expected != plain_after:
        problems.append(
            f"graph check: {len(plain_after - plain_expected)} unexpected and "
            f"{len(plain_expected - plain_after)} missing IRI-only triple(s)")
    blank_expected, blank_after = Graph(), Graph()
    for t in expected:
        if _has_bnode(t):
            blank_expected.add(t)
    for t in after:
        if _has_bnode(t):
            blank_after.add(t)
    if len(blank_after) != len(blank_expected) or (len(blank_after) and not isomorphic(blank_expected, blank_after)):
        problems.append("graph check: blank-node part is not the old one plus the role types")
    return problems


def _verify(
    new_text: str, marked: Graph, table: dict[URIRef, PropertyRoles], result: FileResult,
) -> list[str]:
    """Re-parse, compare graphs, and re-plan (must type nothing)."""
    try:
        after = _parse(new_text.lstrip("﻿"))
    except Exception as exc:  # rdflib raises a variety of parser errors
        return [f"re-parse after edit failed: {exc}"]
    problems = _check_graphs(marked, after, result)
    again, _, _ = _scan(new_text, table, result.path)
    if again.problems:
        problems.extend(f"second pass: {p}" for p in again.problems)
    if again.typed:
        problems.append(f"second pass still types {len(again.typed)} value(s): not idempotent")
    return problems


def plan_file(path: Path, table: dict[URIRef, PropertyRoles], text: str | None = None) -> FileResult:
    """
    Compute the rewrite of one TTL file without writing it.

    Parameters
    ----------
    path : Path
        The TTL file.
    table : dict
        :func:`role_table`.
    text : str, optional
        The decoded text, to skip a re-read.

    Returns
    -------
    FileResult
        ``new_bytes`` is set only when there is something to type and
        every check passed.
    """
    if text is None:
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            result = FileResult(path=path)
            result.problems.append(f"not UTF-8: {exc}")
            return result
    result, blocks, marked = _scan(text, table, path)
    if marked is None or result.problems or not result.typed:
        return result
    edits = _edits(text, result, blocks, marked)
    if edits is None:
        return result
    new_text = turtle_text.apply_edits(text, edits)
    result.problems.extend(_verify(new_text, marked, table, result))
    if not result.problems:
        result.new_bytes = new_text.encode("utf-8")
    return result


def migrate_file(
    path: Path, table: dict[URIRef, PropertyRoles], *, apply: bool, text: str | None = None,
) -> FileResult:
    """
    Plan one file and, with *apply*, write it and re-check it from disk.

    Parameters
    ----------
    path : Path
        The TTL file.
    table : dict
        :func:`role_table`.
    apply : bool
        Write the rewrite.  A file with any problem is never written.
    text : str, optional
        The decoded text from the scan.

    Returns
    -------
    FileResult
        ``written`` is True only after a successful post-write check.
    """
    result = plan_file(path, table, text)
    if not apply or result.new_bytes is None:
        return result
    before_bytes = path.read_bytes()
    # The re-check plans the original again: a fresh parse has new blank
    # nodes, and the expected graph is built on them.
    replanned, _, marked = _scan(before_bytes.decode("utf-8"), table, path)
    path.write_bytes(result.new_bytes)
    logger.debug("wrote %s", path)
    if marked is None or len(replanned.typed) != len(result.typed):
        problems = ["re-planning the original did not reproduce the plan"]
    else:
        problems = _verify(path.read_bytes().decode("utf-8"), marked, table, replanned)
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
    from dynamat.config import config

    roots = [Path(config.USER_DATA_DIR)]
    restricted = Path(config.RESTRICTED_DATA_DIR)
    if restricted.exists():
        roots.append(restricted)
    return roots


def default_ontology_graph() -> Graph:
    """The platform ontology, as the application loads it."""
    from dynamat.ontology import OntologyManager

    return OntologyManager().graph


def _normalise_prefix(prefix: str) -> str:
    cleaned = prefix.replace(chr(92), "/").strip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _is_excluded(rel: str, excludes: list[str]) -> bool:
    return any(rel == ex or rel.startswith(ex + "/") for ex in excludes if ex)


@dataclass
class RunResult:
    """
    Everything one run found.

    Attributes
    ----------
    scanned : dict
        Per root, ``{"files": n, "excluded": n}``.
    results : list of FileResult
        One per file with a value (typed or not) or a problem.
    table : dict
        The role table the run used.
    """

    scanned: dict[Path, Counter]
    results: list[FileResult]
    table: dict[URIRef, PropertyRoles]


def run(
    roots: list[Path], *, apply: bool, excludes: list[str] | None = None,
    ontology_graph: Graph | None = None,
) -> RunResult:
    """
    Plan (and with *apply* write) every ``*.ttl`` under *roots*.

    Parameters
    ----------
    roots : list of Path
        Scan roots, walked recursively.
    apply : bool
        Write the rewrites; otherwise a dry run.
    excludes : list of str, optional
        Path prefixes relative to each root to leave out.
    ontology_graph : rdflib.Graph, optional
        Graph holding the role annotations; default the platform ontology.

    Returns
    -------
    RunResult
    """
    table = role_table(ontology_graph if ontology_graph is not None else default_ontology_graph())
    prefixes = [_normalise_prefix(ex) for ex in (excludes or [])]
    scanned: dict[Path, Counter] = {}
    results: list[FileResult] = []
    for root in roots:
        counts: Counter = Counter()
        scanned[root] = counts
        if not root.exists():
            logger.warning("scan root %s does not exist", root)
            continue
        for path in sorted(root.rglob("*.ttl")):
            rel = path.relative_to(root).as_posix()
            if _is_excluded(rel, prefixes):
                counts["excluded"] += 1
                continue
            counts["files"] += 1
            raw = path.read_bytes()
            if _PREFILTER not in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                failed = FileResult(path=path)
                failed.problems.append(f"not UTF-8: {exc}")
                results.append(failed)
                continue
            result = migrate_file(path, table, apply=apply, text=text)
            if result.has_findings():
                results.append(result)
    return RunResult(scanned, results, table)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _rel(path: Path, roots: list[Path]) -> str:
    for root in roots:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            continue
    return str(path)


def _local(term: Node) -> str:
    text = str(term)
    return text[len(_DYN_NS):] if text.startswith(_DYN_NS) else text


def _short(text: str | None) -> str:
    if not text:
        return "<no citation>"
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= _CITATION_CHARS else one_line[:_CITATION_CHARS - 3] + "..."


def print_report(
    outcome: RunResult, roots: list[Path], *, apply: bool,
    list_corrections: bool = False, verbose: bool = False,
) -> int:
    """
    Print the report; return the exit code (1 when any file failed).

    Parameters
    ----------
    outcome : RunResult
        What :func:`run` found.
    roots : list of Path
        The scan roots (for relative paths).
    apply : bool
        Whether the run wrote.
    list_corrections : bool, optional
        List every value whose role differs from today's read, with its
        file.
    verbose : bool, optional
        One line per file.
    """
    ok = [r for r in outcome.results if not r.problems]
    failed = [r for r in outcome.results if r.problems]
    typed = [d for r in ok for d in r.typed]

    for root in roots:
        counts = outcome.scanned.get(root, Counter())
        print(f"Scan root: {root}  ({counts['files']} files, {counts['excluded']} excluded)")
    print(f"Properties with value roles: {len(outcome.table)}")

    if verbose:
        print("\nPer file (values typed):")
        for r in ok:
            if r.typed:
                by_role = Counter(d.role for d in r.typed)
                summary = ", ".join(f"{role} {by_role[role]}" for role in ROLES if by_role[role])
                extra = f" +@prefix {','.join(r.prefixes_added)}" if r.prefixes_added else ""
                status = "written" if r.written else "ok"
                print(f"  {_rel(r.path, roots)}: {summary}{extra} [{status}]")

    print(f"\nValues typed, by rule:{'':<{_PROP_WIDTH - 20}}{'Specified':>10}{'Measured':>10}{'Determined':>11}")
    by_rule = Counter((d.rule, d.role) for d in typed)
    for rule in RULES:
        row = [by_rule[(rule, role)] for role in ROLES]
        if any(row):
            print(f"  {rule:<{_PROP_WIDTH}}{row[0]:>10}{row[1]:>10}{row[2]:>11}")
    totals = [sum(1 for d in typed if d.role == role) for role in ROLES]
    print(f"  {'total':<{_PROP_WIDTH}}{totals[0]:>10}{totals[1]:>10}{totals[2]:>11}")

    print(f"\nValues typed, by property:{'':<{_PROP_WIDTH - 24}}{'Specified':>10}{'Measured':>10}"
          f"{'Determined':>11}   holds")
    by_prop: dict[URIRef, Counter] = defaultdict(Counter)
    for d in typed:
        by_prop[d.predicate][d.role] += 1
    for prop in sorted(by_prop, key=_local):
        row = [by_prop[prop][role] for role in ROLES]
        holds = " / ".join(outcome.table[prop].order)
        print(f"  {_local(prop):<{_PROP_WIDTH}}{row[0]:>10}{row[1]:>10}{row[2]:>11}   {holds}")

    corrections = [(r, d) for r in ok for d in r.typed if d.changes_read]
    if corrections:
        print(f"\nRoles that differ from today's read (the source word, else the entry role), "
              f"by rule, property and citation ({len(corrections)}):")
        grouped = Counter((d.rule, _local(d.predicate), d.legacy or "-", d.role, d.source or "-",
                           _short(d.citation)) for _, d in corrections)
        for (rule, prop, legacy, role, source, citation), n in sorted(grouped.items(), key=lambda kv: (
                RULES.index(kv[0][0]), kv[0][1:])):
            print(f"  [{rule.split()[0]}] {prop}: {legacy} -> {role} ({n}; source {source}): {citation}")
        if list_corrections:
            print("\nRoles that differ from today's read, every value:")
            for r, d in sorted(corrections, key=lambda rd: (_rel(rd[0].path, roots), str(rd[1].subject))):
                print(f"  {_rel(r.path, roots)}  {_local(d.subject)} {_local(d.predicate)}: {d.legacy} -> "
                      f"{d.role} [{d.rule.split()[0]}]: {_short(d.citation)}")

    uncited = Counter((_local(d.predicate), d.role) for d in typed
                      if d.source == "Literature" and not d.citation)
    if uncited:
        print(f"\n\"Literature\" values without a citation, given their property's role "
              f"({sum(uncited.values())}):")
        print("  " + ", ".join(f"{prop} {role} {n}" for (prop, role), n in sorted(uncited.items())))

    conflicts = [(r, d) for r in outcome.results for d in r.conflicts]
    if conflicts:
        print(f"\nConflicts -- the rule's role is not one the property holds; left untyped ({len(conflicts)}):")
        for r, d in conflicts:
            print(f"  {_rel(r.path, roots)}  {_local(d.subject)} {_local(d.predicate)}: {d.role} by "
                  f"[{d.rule}], holds {' / '.join(outcome.table[d.predicate].order)}; "
                  f"source {d.source or '-'}: {_short(d.citation)}")

    literals: Counter = Counter()
    for r in outcome.results:
        literals.update(r.literals)
    if literals:
        print(f"\nBare numbers, no node to type ({sum(literals.values())}):")
        print("  " + ", ".join(f"{_local(p)} {n}" for p, n in sorted(literals.items(), key=lambda kv: _local(kv[0]))))

    other = [(r, s, p, k) for r in outcome.results for s, p, k in r.other]
    if other:
        print(f"\nNot a value node, left alone ({len(other)}):")
        for r, s, p, kind in other:
            print(f"  {_rel(r.path, roots)}  {_local(s)} {_local(p)} [{kind}]")

    if failed:
        print(f"\nUnhandled / failed files ({len(failed)}), left untouched:")
        for r in failed:
            for problem in r.problems:
                print(f"  {_rel(r.path, roots)}: {problem}")

    already: Counter = Counter()
    for r in outcome.results:
        already.update(r.already)
    touched = [r for r in ok if r.typed]
    prefix_counts = Counter(p for r in touched for p in r.prefixes_added)
    prefix_note = ", ".join(f"{k} in {v}" for k, v in sorted(prefix_counts.items())) or "none"
    print("=" * 72)
    print(f"Values typed:              {len(typed)}")
    print(f"Already typed (left):      {sum(already.values())}")
    print(f"Conflicts (left untyped):  {len(conflicts)}")
    print(f"Bare numbers (left):       {sum(literals.values())}")
    print(f"Files touched:             {len(touched)}  (+@prefix: {prefix_note})")
    print(f"Files with problems:       {len(failed)}")
    print(f"Graph check + second pass (types nothing) passed in {len(touched)} file(s)")
    if apply:
        print(f"Files written + post-write check passed: {sum(r.written for r in outcome.results)}")
    elif touched and not failed:
        print("Dry run complete.  Re-run with --apply to write.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Type every stored value with its role (dyn:SpecifiedValue / dyn:MeasuredValue / "
            "dyn:DeterminedValue); dry run unless --apply."
        ),
    )
    parser.add_argument(
        "roots", nargs="*", type=Path,
        help=("Scan roots, walked recursively for *.ttl.  Default: Config.USER_DATA_DIR plus "
              "Config.RESTRICTED_DATA_DIR when it exists."),
    )
    parser.add_argument("--dir", "--data-dir", dest="dirs", type=Path, action="append", default=[],
                        help="Alias for a positional root (repeatable).")
    parser.add_argument("--exclude", action="append", default=[],
                        help="Path prefix relative to each root to leave out (repeatable).")
    parser.add_argument("--list-corrections", action="store_true",
                        help="List every value whose role differs from today's read, with its file "
                             "and citation.")
    parser.add_argument("-v", "--verbose", action="store_true", help="One line per file.")
    parser.add_argument("--apply", action="store_true",
                        help="Write the changes.  Without it the tool only reports.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    roots = list(args.roots) + list(args.dirs) or default_roots()
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}")
    for ex in args.exclude:
        print(f"Exclude: {ex}")
    outcome = run(roots, apply=args.apply, excludes=args.exclude)
    return print_report(outcome, roots, apply=args.apply,
                        list_corrections=args.list_corrections, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
