"""Backfill ``prov:wasGeneratedBy`` and ``dc:source "Computed"`` on computed SHPB values.

Finding H9 (2026-10-09): the SHPB wizard computes seven pulse values on
every ``dyn:SHPBCompression`` test and the sampling interval of every raw
signal; the operator never types them.  Since commit 65822b29 the wizard
stamps each such ``qudt:QuantityValue`` blank node with
``dc:source "Computed"^^xsd:string`` and ``prov:wasGeneratedBy`` the test,
and a SHACL shape is about to require both.  Stored data predates the
stamp.  This script brings it forward so stored and new records agree.

Targets, per the 2026-10-09 census of a copy of the data repository (942
TTL files, 203 ``dyn:SHPBCompression`` tests, each typed in one file):

* the pulse values under ``dyn:hasPulseDuration``, ``hasPulseLength``,
  ``hasPulseSpeed``, ``hasPulseStrainAmplitude``,
  ``hasPulseStressAmplitude``, ``hasPulseRiseTime`` and
  ``hasMeasuredWaveSpeed``: 146 QuantityValue nodes per predicate for the
  first five (``hasPulseRiseTime`` 144, ``hasMeasuredWaveSpeed`` 0), of
  which the 3 tests written after 65822b29 are already stamped;
* the ``dyn:hasSamplingInterval`` QuantityValue of every ``dyn:RawSignal``
  (486), whose activity is the test that lists the signal under
  ``dyn:hasDataSeries`` (``?test a dyn:SHPBCompression ; dyn:hasDataSeries
  ?signal . ?signal a dyn:RawSignal ; dyn:hasSamplingInterval [ ... ]``;
  every stored signal has exactly one such test, in the same file).

Sixteen legacy SS316 / SS316A356 tests store the five pulse values they
carry as bare ``xsd:double`` literals, not QuantityValue nodes.  There is
no node to stamp; they are listed under "not stamped" and left alone.

When to run
-----------
Once, on a data tree written before the H9 shape landed.  Run it on a
clean data repository so the rewrite lands as its own commit there.

What it changes
---------------
For each subject typed ``dyn:SHPBCompression`` (direct ``rdf:type``,
anywhere in the scan) and each of the seven pulse predicates, and for each
subject typed ``dyn:RawSignal`` and ``dyn:hasSamplingInterval``: every
object that is a blank node typed ``qudt:QuantityValue`` and has no
``prov:wasGeneratedBy`` gains

* ``prov:wasGeneratedBy <activity>`` -- the test itself for a pulse value,
  the owning test for a sampling interval; and
* ``dc:source "Computed"^^xsd:string`` (always the typed literal, as
  ``rdf_core.create_quantity_value`` writes it; the shape checks
  ``sh:hasValue "Computed"^^xsd:string`` and a plain ``"Computed"`` does
  not match), unless it already has a ``dc:source``.  A different stored
  ``dc:source``, a plain ``"Computed"`` included, is kept and listed; such
  a node still fails the shape and needs a hand fix.

A node that already has ``prov:wasGeneratedBy`` is left alone entirely.
A raw signal whose owning test is not exactly one ``dyn:SHPBCompression``
(none, or several, linking it with ``dyn:hasDataSeries`` anywhere in the
scan) is skipped and listed.  A value that is not a QuantityValue blank
node (a literal, an IRI, an untyped blank node) is skipped and listed.

Editing and invariants
----------------------
The targets are found with rdflib; the rewrite is a text edit located by
the same small Turtle tokenizer as ``migrate_provenance_stamps.py``
(string-, IRI- and comment-aware), so every untouched byte survives.  The
two lines go inside the node's own ``[ ... ]`` block, each before the
first predicate of the block whose IRI sorts after it (the order rdflib's
serialiser uses, so the result reads like the writer's output:
``dc:source`` right after ``a qudt:QuantityValue ;``,
``prov:wasGeneratedBy`` last, before the closing ``]``), copying that
line's indent and line ending.  A one-line block stays on one line.  A
missing ``@prefix dc:`` / ``@prefix prov:`` (or ``dyn:`` / ``xsd:``) is
added in alphabetical position in the prefix block, as the H8 script
does; if the label is bound to another namespace the full IRI is written.
A node whose block cannot be found in the text (written as a labelled
``_:b`` node, or one of several blocks under the same predicate) is
reported and its file left alone.

Each file is re-parsed after the edit and written only when:

* the new graph equals the old graph plus exactly the planned triples
  (two per node, one when a ``dc:source`` was already there): IRI-only
  triples compared as sets, the blank-node part up to isomorphism; and
* planning the new graph again finds nothing to do.

A file that fails a check is reported, counted as failed and left
untouched, and the run exits 1.  With ``--apply`` each written file is
re-read from disk and checked again, and restored on failure.

Usage
-----
    # dry run over Config.USER_DATA_DIR (+ Config.RESTRICTED_DATA_DIR
    # when it exists)
    python tools/migrations/backfill_computed_qv_provenance.py

    # an explicit tree (positional, repeatable; --dir / --data-dir are
    # aliases)
    python tools/migrations/backfill_computed_qv_provenance.py <data tree>

    # leave a subtree out (path prefix relative to the root, repeatable)
    python tools/migrations/backfill_computed_qv_provenance.py <data tree> \\
        --exclude .crash_recovery

    # write the changes
    python tools/migrations/backfill_computed_qv_provenance.py <data tree> --apply
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import RDF, BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic
from rdflib.term import Node

logger = logging.getLogger("backfill_computed_qv_provenance")

# Namespaces and the stamp value frozen at the time of the migration; a
# later rename must not change what this historical script writes.
_DYN_NS = "https://dynamat.utep.edu/ontology#"
_PROV_NS = "http://www.w3.org/ns/prov#"
_XSD_NS = "http://www.w3.org/2001/XMLSchema#"
_DC_NS = "http://purl.org/dc/terms/"
_QUDT_NS = "http://qudt.org/schema/qudt/"


def _dyn(local: str) -> URIRef:
    return URIRef(_DYN_NS + local)


_SHPB_TEST = _dyn("SHPBCompression")
_RAW_SIGNAL = _dyn("RawSignal")
_HAS_DATA_SERIES = _dyn("hasDataSeries")
_SAMPLING_INTERVAL = _dyn("hasSamplingInterval")
_QUANTITY_VALUE = URIRef(_QUDT_NS + "QuantityValue")
_WAS_GENERATED_BY = URIRef(_PROV_NS + "wasGeneratedBy")
_DC_SOURCE = URIRef(_DC_NS + "source")
_XSD_STRING = URIRef(_XSD_NS + "string")

# dynamat.ontology.types.COMPUTED_SOURCE as of 65822b29, written as the
# writer writes it (rdf_core.create_quantity_value: xsd:string).
_COMPUTED = Literal("Computed", datatype=_XSD_STRING)

# The seven pulse values the SHPB wizard computes on a test (equipment
# page: the first five; export page: rise time and measured wave speed).
_PULSE_PREDICATES: tuple[URIRef, ...] = tuple(
    _dyn(name) for name in (
        "hasPulseDuration",
        "hasPulseLength",
        "hasPulseSpeed",
        "hasPulseStrainAmplitude",
        "hasPulseStressAmplitude",
        "hasPulseRiseTime",
        "hasMeasuredWaveSpeed",
    )
)
# Report order: the seven pulse predicates, then the sampling interval.
_REPORT_PREDICATES: tuple[URIRef, ...] = _PULSE_PREDICATES + (_SAMPLING_INTERVAL,)

# A local name safe to write as ``prefix:local`` without escaping.
_SIMPLE_LOCAL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")

# ``@prefix p: <iri> .`` or SPARQL-style ``PREFIX p: <iri>``, at line start.
_PREFIX_RE = re.compile(
    r"^[ \t]*(?:@prefix|PREFIX)[ \t]+([A-Za-z][\w.-]*)?:[ \t]*<([^>]*)>",
    re.MULTILINE | re.IGNORECASE,
)

# Minimal Turtle lexer (same rules as migrate_provenance_stamps.py): enough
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


def _short(iri: Node) -> str:
    text = str(iri)
    for ns, label in ((_DYN_NS, "dyn:"), (_PROV_NS, "prov:"), (_DC_NS, "dc:")):
        if text.startswith(ns):
            return label + text[len(ns):]
    return text


# ---------------------------------------------------------------------------
# Pass 1: per-file scan
# ---------------------------------------------------------------------------


@dataclass
class _Scan:
    """What one file contributes to the tree-wide context."""

    tests: set[URIRef] = field(default_factory=set)
    signals: set[URIRef] = field(default_factory=set)
    series_links: list[tuple[URIRef, URIRef]] = field(default_factory=list)
    candidates: bool = False


def _scan_graph(graph: Graph) -> _Scan:
    scan = _Scan()
    for subj in graph.subjects(RDF.type, _SHPB_TEST):
        if isinstance(subj, URIRef):
            scan.tests.add(subj)
    for subj in graph.subjects(RDF.type, _RAW_SIGNAL):
        if isinstance(subj, URIRef):
            scan.signals.add(subj)
    for owner, series in graph.subject_objects(_HAS_DATA_SERIES):
        if isinstance(owner, URIRef) and isinstance(series, URIRef):
            scan.series_links.append((owner, series))
    scan.candidates = any(
        (None, pred, None) in graph for pred in _REPORT_PREDICATES
    )
    return scan


@dataclass
class Context:
    """Tree-wide lookups the per-file plan needs.

    Attributes
    ----------
    tests : set of URIRef
        Every subject typed ``dyn:SHPBCompression`` in the scan.
    signals : set of URIRef
        Every subject typed ``dyn:RawSignal`` in the scan.
    series_owners : dict
        Data series to the subjects listing it under ``dyn:hasDataSeries``.
    """

    tests: set[URIRef] = field(default_factory=set)
    signals: set[URIRef] = field(default_factory=set)
    series_owners: dict[URIRef, set[URIRef]] = field(default_factory=dict)

    def add_scan(self, scan: _Scan) -> None:
        """Fold one file's scan into the context."""
        self.tests |= scan.tests
        self.signals |= scan.signals
        for owner, series in scan.series_links:
            self.series_owners.setdefault(series, set()).add(owner)

    def owning_tests(self, signal: URIRef) -> tuple[list[URIRef], list[URIRef]]:
        """The ``dyn:SHPBCompression`` owners of a signal, and its other owners."""
        owners = self.series_owners.get(signal, set())
        tests = sorted(o for o in owners if o in self.tests)
        others = sorted(o for o in owners if o not in self.tests)
        return tests, others


# ---------------------------------------------------------------------------
# Per-file plan
# ---------------------------------------------------------------------------


@dataclass
class Stamp:
    """One QuantityValue node to stamp.

    Attributes
    ----------
    subject : URIRef
        The test (pulse value) or raw signal (sampling interval).
    predicate : URIRef
        The predicate linking ``subject`` to the node.
    node : BNode
        The QuantityValue blank node.
    activity : URIRef
        The ``prov:wasGeneratedBy`` object written.
    add_source : bool
        True when ``dc:source "Computed"`` is written too.
    """

    subject: URIRef
    predicate: URIRef
    node: BNode
    activity: URIRef
    add_source: bool

    def triples(self) -> list[tuple[Node, Node, Node]]:
        added = [(self.node, _WAS_GENERATED_BY, self.activity)]
        if self.add_source:
            added.append((self.node, _DC_SOURCE, _COMPUTED))
        return added


@dataclass
class FileResult:
    """Outcome of planning (and optionally applying) one TTL file.

    Attributes
    ----------
    path : Path
    stamps : list of Stamp
        Nodes to stamp.
    already : Counter
        Predicate to the number of nodes already carrying
        ``prov:wasGeneratedBy`` (left alone).
    not_qv : list of tuple
        ``(subject, predicate, kind)`` of values that are not
        QuantityValue blank nodes (skipped).
    kept_sources : list of tuple
        ``(subject, predicate, stored dc:source)`` of stamped nodes whose
        different ``dc:source`` was kept.
    unresolved : list of tuple
        ``(signal, reason)`` of raw signals skipped because their owning
        test is not exactly one ``dyn:SHPBCompression``.
    prefixes_added : list of str
        Prefix labels the rewrite declares.
    problems : list of str
        Reasons the file was not (or would not be) written.  Non-empty
        means the run exits 1.
    new_bytes : bytes or None
        The rewritten content; None when nothing to write or a check failed.
    written : bool
        True once ``--apply`` wrote the file and the post-write check passed.
    """

    path: Path
    stamps: list[Stamp] = field(default_factory=list)
    already: Counter = field(default_factory=Counter)
    not_qv: list[tuple[URIRef, URIRef, str]] = field(default_factory=list)
    kept_sources: list[tuple[URIRef, URIRef, Node]] = field(default_factory=list)
    unresolved: list[tuple[URIRef, str]] = field(default_factory=list)
    prefixes_added: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    new_bytes: bytes | None = None
    written: bool = False

    @property
    def triples_added(self) -> int:
        return sum(len(s.triples()) for s in self.stamps)

    def has_findings(self) -> bool:
        return bool(
            self.stamps or self.already or self.not_qv or self.kept_sources
            or self.unresolved or self.problems
        )


def _is_computed(value: Node) -> bool:
    """True only for the typed literal ``"Computed"^^xsd:string``.

    The shape (``dyn:ComputedQuantityValueShape``) checks
    ``sh:hasValue "Computed"^^xsd:string`` and rdflib keeps a plain
    ``"Computed"`` distinct from it, so a plain one is a different value:
    kept and listed, like any other.
    """
    return value == _COMPUTED


def _value_kind(graph: Graph, obj: Node) -> str | None:
    """None for a QuantityValue blank node, else a label for the report."""
    if isinstance(obj, Literal):
        return "literal"
    if isinstance(obj, URIRef):
        return "IRI"
    if (obj, RDF.type, _QUANTITY_VALUE) not in graph:
        return "untyped blank node"
    return None


def _plan_node(
    graph: Graph, subj: URIRef, pred: URIRef, obj: Node,
    activity: URIRef | None, unresolved_reason: str, result: FileResult,
) -> None:
    kind = _value_kind(graph, obj)
    if kind is not None:
        result.not_qv.append((subj, pred, kind))
        return
    if (obj, _WAS_GENERATED_BY, None) in graph:
        result.already[pred] += 1
        return
    if activity is None:
        result.unresolved.append((subj, unresolved_reason))
        return
    sources = sorted(graph.objects(obj, _DC_SOURCE))
    foreign = [s for s in sources if not _is_computed(s)]
    for source in foreign:
        result.kept_sources.append((subj, pred, source))
    result.stamps.append(Stamp(subj, pred, obj, activity, add_source=not sources))


def plan_graph(graph: Graph, path: Path, ctx: Context) -> FileResult:
    """Plan every stamp one parsed file needs (no text work).

    Parameters
    ----------
    graph : Graph
        The file's graph.
    path : Path
        The file (recorded on the result).
    ctx : Context
        Tree-wide context.

    Returns
    -------
    FileResult
        ``stamps`` and the skip lists filled; no text yet.
    """
    result = FileResult(path=path)
    for pred in _PULSE_PREDICATES:
        for subj, obj in sorted(graph.subject_objects(pred)):
            if isinstance(subj, URIRef) and subj in ctx.tests:
                _plan_node(graph, subj, pred, obj, subj, "", result)
    for subj, obj in sorted(graph.subject_objects(_SAMPLING_INTERVAL)):
        if not (isinstance(subj, URIRef) and subj in ctx.signals):
            continue
        tests, others = ctx.owning_tests(subj)
        if len(tests) == 1:
            activity, reason = tests[0], ""
        elif tests:
            activity = None
            reason = "several owning tests: " + ", ".join(map(_short, tests))
        else:
            activity = None
            reason = "no dyn:SHPBCompression lists it under dyn:hasDataSeries"
            if others:
                reason += " (listed by " + ", ".join(map(_short, others)) + ")"
        _plan_node(graph, subj, _SAMPLING_INTERVAL, obj, activity, reason, result)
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
    brackets : list of tuple
        ``(predicate token, bracket frame)`` for each ``[ ... ]`` object
        directly at this frame's level.
    last_end : int
        End offset of the last token before the closing ``.`` / ``]``.
    """

    kind: str
    subject: str | None = None
    predicates: list[_Token] = field(default_factory=list)
    brackets: list[tuple[_Token, _Frame]] = field(default_factory=list)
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
    """Every top-level statement of ``text`` with its predicates and brackets.

    Raises
    ------
    ValueError
        From the tokenizer, or on an unterminated statement.
    """
    statements: list[_Frame] = []
    stack: list[_Frame] = []
    tokens = _tokenize(text)

    def open_bracket(parent: _Frame) -> None:
        frame = _Frame("bracket")
        if parent.kind != "collection" and parent.predicates:
            parent.brackets.append((parent.predicates[-1], frame))
        stack.append(frame)

    def close_bracket(i: int) -> None:
        frame = stack.pop()
        frame.last_end = tokens[i - 1].end
        if stack[-1].kind != "collection":
            stack[-1].expect_predicate = False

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
                # A blank-node subject: consume it as a statement with no
                # subject token.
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
                open_bracket(frame)
            elif text_ == "(":
                stack.append(_Frame("collection"))
            elif text_ == ")":
                stack.pop()
                if stack[-1].kind != "collection":
                    stack[-1].expect_predicate = False
        elif frame.expect_predicate:
            if text_ == "]" and frame.kind == "bracket":
                close_bracket(i)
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
                open_bracket(frame)
            elif text_ == "(":
                stack.append(_Frame("collection"))
            elif text_ == ";":
                frame.expect_predicate = True
            elif text_ == "]" and frame.kind == "bracket":
                close_bracket(i)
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

    _WANTED = ((_DYN_NS, "dyn"), (_XSD_NS, "xsd"), (_PROV_NS, "prov"), (_DC_NS, "dc"))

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
        for ns, wanted in self._WANTED:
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
                pos = 1 if text.startswith("﻿") else 0
                at[pos] = at.get(pos, "") + line + nl
    if 0 in at and not spelling.matches:
        at[0] += nl
    if 1 in at and not spelling.matches:
        at[1] += nl
    return [(pos, pos, new) for pos, new in at.items()]


def _bracket_edits(
    text: str, frame: _Frame, items: list[tuple[URIRef, str]],
    prefixes: dict[str, str], nl: str,
) -> list[tuple[int, int, str]]:
    """Edits placing ``(predicate, 'pred obj')`` lines inside a ``[ ... ]``.

    Each line goes before the first predicate of the block whose IRI sorts
    after it (``a`` always stays first); lines with no such predicate are
    appended after the block's last object, before the closing ``]``.  A
    block whose predicates all share the ``[`` line stays on one line.
    """
    resolved = [(tok, _resolve(tok.text, prefixes)) for tok in frame.predicates]
    indent = next(
        (ind for tok, _ in resolved if (ind := _line_indent(text, tok.start))),
        None,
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
        elif indent is not None:
            line_nl = _line_newline(text, tok.start, nl)
            new = "".join(f"{line} ;{line_nl}{indent}" for line in lines)
            edits.append((tok.start, tok.start, new))
        else:
            edits.append((tok.start, tok.start, "".join(f"{line} ; " for line in lines)))
    if tail:
        if indent is not None:
            line_nl = _line_newline(text, frame.last_end, nl)
            new = "".join(f" ;{line_nl}{indent}{line}" for line in tail)
        else:
            new = "".join(f" ; {line}" for line in tail)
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
    blocks: dict[tuple[str, str], list[_Frame]] = defaultdict(list)
    for frame in statements:
        if frame.subject is None:
            continue
        subj = _resolve(frame.subject, prefixes)
        if subj is None:
            continue
        for tok, bracket in frame.brackets:
            pred = _resolve(tok.text, prefixes)
            if pred is not None:
                blocks[(subj, pred)].append(bracket)

    edits: list[tuple[int, int, str]] = []
    for stamp in result.stamps:
        found = blocks.get((str(stamp.subject), str(stamp.predicate)), [])
        if len(found) != 1:
            result.problems.append(
                f"unhandled layout: {_short(stamp.subject)} {_short(stamp.predicate)} has "
                f"{len(found)} [ ... ] block(s) in the text, expected 1"
            )
            return None
        items = [(p, f"{spelling.iri(p)} {spelling.term(o)}") for _, p, o in stamp.triples()]
        edits.extend(_bracket_edits(text, found[0], items, prefixes, nl))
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
    """Problems if ``after`` is not ``before`` plus exactly the planned triples."""
    added = [t for stamp in result.stamps for t in stamp.triples()]
    problems = []
    if len(after) != len(before) + len(added):
        problems.append(
            f"graph check: {len(after)} triples, expected {len(before)} + {len(added)}"
        )
    before_plain = {t for t in before if not _has_bnode(t)}
    after_plain = {t for t in after if not _has_bnode(t)}
    if before_plain != after_plain:
        problems.append(
            f"graph check: {len(after_plain - before_plain)} unexpected and "
            f"{len(before_plain - after_plain)} missing IRI-only triple(s)"
        )
    expected_b = Graph()
    after_b = Graph()
    for triple in before:
        if _has_bnode(triple):
            expected_b.add(triple)
    for triple in added:
        expected_b.add(triple)
    for triple in after:
        if _has_bnode(triple):
            after_b.add(triple)
    if len(expected_b) != len(after_b) or (len(after_b) and not isomorphic(expected_b, after_b)):
        problems.append("graph check: blank-node part is not the old one plus the stamps")
    return problems


def _verify(
    before: Graph, new_text: str, path: Path, ctx: Context, result: FileResult,
) -> list[str]:
    """Re-parse, compare graphs, and re-plan (must find nothing)."""
    try:
        after = _parse(new_text, path)
    except Exception as exc:  # rdflib raises a variety of parser errors
        return [f"re-parse after edit failed: {exc}"]
    problems = _check_graphs(before, after, result)
    again = plan_graph(after, path, ctx)
    if again.stamps:
        problems.append(f"second pass still plans {len(again.stamps)} stamp(s): not idempotent")
    return problems


def plan_file(
    path: Path, ctx: Context, graph: Graph | None = None, text: str | None = None,
) -> FileResult:
    """Compute the rewrite for one TTL file without writing it.

    Parameters
    ----------
    path : Path
        TTL file.
    ctx : Context
        Tree-wide context (built by ``run``).
    graph, text : optional
        The already-parsed graph and decoded text, to skip a re-read.

    Returns
    -------
    FileResult
        ``new_bytes`` set only when there is something to change and every
        check passed.
    """
    if text is None:
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            result = FileResult(path=path)
            result.problems.append(f"not UTF-8: {exc}")
            return result
    if graph is None:
        try:
            graph = _parse(text, path)
        except Exception as exc:  # rdflib raises a variety of parser errors
            result = FileResult(path=path)
            result.problems.append(f"parse failed: {exc}")
            return result
    result = plan_graph(graph, path, ctx)
    if result.problems or not result.stamps:
        return result
    edits = _text_edits(text, result)
    if edits is None:
        return result
    new_text = text
    for start, end, replacement in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        new_text = new_text[:start] + replacement + new_text[end:]
    result.problems.extend(_verify(graph, new_text, path, ctx, result))
    if not result.problems:
        result.new_bytes = new_text.encode("utf-8")
    return result


def migrate_file(
    path: Path, ctx: Context, *, apply: bool,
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
    graph, text : optional
        Already-parsed graph and text from the scan pass.

    Returns
    -------
    FileResult
        ``written`` is True only after a successful post-write check.
    """
    result = plan_file(path, ctx, graph, text)
    if not apply or result.new_bytes is None:
        return result
    before_bytes = path.read_bytes()
    before = graph if graph is not None else _parse(before_bytes.decode("utf-8"), path)
    path.write_bytes(result.new_bytes)
    logger.debug("wrote %s", path)
    problems = _verify(before, path.read_bytes().decode("utf-8"), path, ctx, result)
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


def _normalise_prefix(prefix: str) -> str:
    cleaned = prefix.replace(chr(92), "/").strip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _is_excluded(rel: str, excludes: list[str]) -> bool:
    return any(rel == ex or rel.startswith(ex + "/") for ex in excludes if ex)


@dataclass
class RunResult:
    """Everything one run found.

    Attributes
    ----------
    scanned : dict
        Per root, ``{"files": n, "excluded": n}``.
    results : list of FileResult
        One per file with a stamp, a skip, an already-stamped node or a
        problem.
    ctx : Context
        The tree-wide context.
    """

    scanned: dict[Path, Counter]
    results: list[FileResult]
    ctx: Context


def run(
    roots: list[Path], *, apply: bool, excludes: list[str] | None = None,
) -> RunResult:
    """Scan every ``*.ttl`` under ``roots``, then plan (and apply) each file.

    Parameters
    ----------
    roots : list of Path
        Scan roots, walked recursively.
    apply : bool
        Write the rewrites; otherwise a dry run.
    excludes : list of str, optional
        Path prefixes relative to each root to leave out.

    Returns
    -------
    RunResult
    """
    ctx = Context()
    prefixes = [_normalise_prefix(ex) for ex in (excludes or [])]
    scanned: dict[Path, Counter] = {}
    results: list[FileResult] = []
    pending: list[tuple[Path, Graph, str]] = []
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
            try:
                text = path.read_bytes().decode("utf-8")
                graph = _parse(text, path)
            except Exception as exc:  # decode or rdflib parser errors
                failed = FileResult(path=path)
                failed.problems.append(f"parse failed: {exc}")
                results.append(failed)
                continue
            scan = _scan_graph(graph)
            ctx.add_scan(scan)
            if scan.candidates:
                pending.append((path, graph, text))
    for path, graph, text in pending:
        result = migrate_file(path, ctx, apply=apply, graph=graph, text=text)
        if result.has_findings():
            results.append(result)
    return RunResult(scanned, results, ctx)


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


def _local(pred: URIRef) -> str:
    return str(pred)[len(_DYN_NS):] if str(pred).startswith(_DYN_NS) else str(pred)


def print_report(outcome: RunResult, roots: list[Path], *, apply: bool) -> int:
    """Print the report; return the exit code (1 when any file failed)."""
    ok = [r for r in outcome.results if not r.problems]
    failed = [r for r in outcome.results if r.problems]
    stamped = [r for r in ok if r.stamps]

    for root in roots:
        counts = outcome.scanned.get(root, Counter())
        print(f"Scan root: {root}  ({counts['files']} files, {counts['excluded']} excluded)")
    print(
        f"dyn:SHPBCompression tests: {len(outcome.ctx.tests)};  "
        f"dyn:RawSignal subjects: {len(outcome.ctx.signals)}"
    )

    print("\nPer file (nodes stamped by predicate; triples added):")
    for r in stamped:
        by_pred = Counter(s.predicate for s in r.stamps)
        summary = ", ".join(f"{_local(p)} {by_pred[p]}" for p in _REPORT_PREDICATES if by_pred[p])
        extra = f" +@prefix {','.join(r.prefixes_added)}" if r.prefixes_added else ""
        status = "written" if r.written else "ok"
        print(f"  {_rel(r.path, roots)}: {summary}; +{r.triples_added}{extra} [{status}]")

    print("\nNodes per predicate:      stamped  already-stamped  not-a-QV  unresolved")
    totals = Counter()
    for pred in _REPORT_PREDICATES:
        row = (
            sum(1 for r in ok for s in r.stamps if s.predicate == pred),
            sum(r.already[pred] for r in outcome.results),
            sum(1 for r in outcome.results for _, p, _ in r.not_qv if p == pred),
            sum(1 for r in outcome.results for _ in r.unresolved) if pred == _SAMPLING_INTERVAL else 0,
        )
        totals.update(dict(zip(("s", "a", "n", "u"), row)))
        print(f"  {_local(pred):<24} {row[0]:>7} {row[1]:>16} {row[2]:>9} {row[3]:>11}")
    print(f"  {'total':<24} {totals['s']:>7} {totals['a']:>16} {totals['n']:>9} {totals['u']:>11}")

    not_qv = [(r, s, p, k) for r in outcome.results for s, p, k in r.not_qv]
    if not_qv:
        print(f"\nNot stamped -- value is not a QuantityValue blank node ({len(not_qv)}):")
        grouped: dict[tuple[str, URIRef, str], list[str]] = defaultdict(list)
        for r, subj, pred, kind in not_qv:
            grouped[(_rel(r.path, roots), subj, kind)].append(_local(pred))
        for (rel, subj, kind), preds in sorted(grouped.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            print(f"  {rel}  {_short(subj)}  [{kind}] {', '.join(preds)}")

    unresolved = [(r, s, why) for r in outcome.results for s, why in r.unresolved]
    if unresolved:
        print(f"\nRaw signals skipped -- owning test not resolved ({len(unresolved)}):")
        for r, subj, why in unresolved:
            print(f"  {_rel(r.path, roots)}  {_short(subj)}: {why}")

    kept = [(r, s, p, v) for r in outcome.results for s, p, v in r.kept_sources]
    if kept:
        print(f"\nStored dc:source kept (not \"Computed\") ({len(kept)}):")
        for r, subj, pred, value in kept:
            print(f"  {_rel(r.path, roots)}  {_short(subj)} {_local(pred)}: {value!r}")

    if failed:
        print(f"\nUnhandled / failed files ({len(failed)}), left untouched:")
        for r in failed:
            for problem in r.problems:
                print(f"  {_rel(r.path, roots)}: {problem}")

    nodes = sum(len(r.stamps) for r in stamped)
    triples = sum(r.triples_added for r in stamped)
    prefix_counts = Counter(p for r in stamped for p in r.prefixes_added)
    prefix_note = ", ".join(f"{k} in {v}" for k, v in sorted(prefix_counts.items())) or "none"
    print("=" * 60)
    print(f"Nodes stamped:          {nodes}")
    print(f"Triples added:          {triples}")
    print(f"Files touched:          {len(stamped)}  (+@prefix: {prefix_note})")
    print(f"Files with problems:    {len(failed)}")
    print(f"Graph check + second pass (0 stamps) passed in {len(stamped)} file(s)")
    if apply:
        print(f"Files written + post-write check passed: {sum(r.written for r in outcome.results)}")
    elif stamped and not failed:
        print("Dry run complete.  Re-run with --apply to write.")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill prov:wasGeneratedBy <test> and dc:source \"Computed\" on the "
            "computed SHPB pulse values and raw-signal sampling intervals "
            "(dry run unless --apply)."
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
        "--exclude",
        action="append",
        default=[],
        help="Path prefix relative to each root to leave out (repeatable).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the changes.  Without it the tool only reports.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    roots = list(args.roots) + list(args.dirs) or default_roots()
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}")
    for ex in args.exclude:
        print(f"Exclude: {ex}")
    outcome = run(roots, apply=args.apply, excludes=args.exclude)
    return print_report(outcome, roots, apply=args.apply)


if __name__ == "__main__":
    sys.exit(main())
