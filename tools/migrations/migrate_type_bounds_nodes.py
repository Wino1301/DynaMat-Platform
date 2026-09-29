"""Type every stored bounds corridor node ``dyn:BoundsQuantityValue``.

Finding H5 (2026-09-29): bounds corridors, the blank nodes written as
``[ qudt:lowerBound ... ; qudt:upperBound ... ]`` (optionally with
``qudt:unit`` and ``qudt:hasQuantityKind``), were stored with no
``rdf:type``.  Every point-value node (``qudt:numericValue``) was already
typed ``qudt:QuantityValue``; the corridors were the one untyped
measurement shape.  From 2026-09-29 the platform types them
``dyn:BoundsQuantityValue``, and this script brings stored data forward.

Targets, per the 2026-09-29 census of the data repository
(``D:\\dynamat-data\\data``): 362 untyped corridor nodes in 112 files --
calibration parameter cards and applicability conditions under
``calibration/`` (SS316 88 files, A356 4, Al6061-T6 2), the two
interrupted-run folders under ``.crash_recovery/`` (8 files each), and the
two bounds catalogues ``individuals/jc_parameter_bounds_individuals.ttl``
and ``individuals/za_parameter_bounds_individuals.ttl``.  The hand-made
backup at ``D:\\dynamat-data\\archive`` sits outside any git repository
and is deliberately not migrated; do not point the script at it.

When to run
-----------
Once, on a data tree written before 2026-09-29.  Data written by the
current application already carries the type.  Run it on a clean data
repository so the rewrite lands as its own commit there.

What it changes
---------------
Each untyped corridor gains exactly one triple,
``(node, rdf:type, dyn:BoundsQuantityValue)``, written as
``a dyn:BoundsQuantityValue ;`` as the first item inside the node's
brackets.  The layout follows the application's own serialiser: a
corridor laid out as ``[ qudt:hasQuantityKind ... ;`` with its other
predicates on indented continuation lines becomes
``[ a dyn:BoundsQuantityValue ;`` with the old first predicate moved to a
new continuation line at the same indent (exactly how the typed point
values next to it are laid out); a single-line corridor gains the type
inline; a bracket that opens on its own line gains a new indented line.
Line endings follow the line being edited (the tree mixes CRLF and LF
files).  A file that does not declare the ``dyn:`` prefix gains
``@prefix dyn: <https://dynamat.utep.edu/ontology#> .`` in its prefix
block; if the label ``dyn`` is bound to some other namespace the full
IRI is written instead.  Both are reported.

Labelled blank nodes (``_:b0 qudt:lowerBound ...``) are handled the same
way, with the type inserted after the subject label, and reported; the
2026-09-29 data tree holds none.

Never touched: corridors already typed ``dyn:BoundsQuantityValue``
(idempotent re-run), corridors carrying some other ``rdf:type``
(reported, skipped), named subjects with ``qudt:lowerBound`` (reported,
skipped), and every node without ``qudt:lowerBound``, point values
included.

The targets are found with rdflib; the rewrite is a text edit located by
a small Turtle tokenizer (string-, IRI- and comment-aware, so a ``[`` in
an ``rdfs:comment`` is not mistaken for a node), so every untouched byte
survives.  Re-serialising through rdflib would reformat whole files and
bury the change in the data repository's diff.

Invariants
----------
Each file is re-parsed after the edit and written only when every check
passes:

* The number of untyped corridors the tokenizer found equals the number
  rdflib found.
* ``rdflib.compare.graph_diff`` of the canonicalised old and new graphs
  has, on its new-only side, exactly N triples
  ``(_, rdf:type, dyn:BoundsQuantityValue)`` (N = targeted corridors), and
  everything else on that side is isomorphic to the old-only side.  The
  old-only side is not required to be empty: a canonical blank-node id
  depends on the node's own triples, so typing a corridor can relabel it
  and its parent link.  On the 2026-09-29 tree this happens in the 72
  PINN parameter cards (15 old-only / 18 new-only for 3 corridors); the
  other 40 files diff as exactly 0 old-only / N new-only.
* The new graph is isomorphic to the old graph plus
  ``(node, rdf:type, dyn:BoundsQuantityValue)`` for each targeted node of
  the old graph, which pins that the type went onto those nodes and no
  other.
* No untyped corridor remains.

A file that fails any check is reported, counted as failed and left
untouched, and the run exits 1.  With ``--apply`` each written file is
re-read from disk and checked again.

Usage
-----
    # dry run over Config.USER_DATA_DIR (+ Config.RESTRICTED_DATA_DIR
    # when it exists)
    python tools/migrations/migrate_type_bounds_nodes.py

    # an explicit tree (positional, repeatable); --dir / --data-dir are
    # accepted as aliases for consistency with the other migrations
    python tools/migrations/migrate_type_bounds_nodes.py <data tree>

    # leave a subtree out (path prefix relative to the root, repeatable)
    python tools/migrations/migrate_type_bounds_nodes.py <data tree> \\
        --exclude .crash_recovery

    # write the changes
    python tools/migrations/migrate_type_bounds_nodes.py <data tree> --apply
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import RDF, BNode, Graph, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic

logger = logging.getLogger("migrate_type_bounds_nodes")

# Namespaces frozen at the time of the migration; a later rename must not
# change what this historical script matches.  Deliberately no import of
# the ontology: the class is new and the script must not depend on it.
_DYN_NS = "https://dynamat.utep.edu/ontology#"
_QUDT_NS = "http://qudt.org/schema/qudt/"
# The class every corridor gains, and the predicate that marks a corridor.
_BOUNDS_CLASS = URIRef(_DYN_NS + "BoundsQuantityValue")
_LOWER_BOUND = URIRef(_QUDT_NS + "lowerBound")
# Prefix label the script adds when a file lacks one for the dyn namespace.
_DYN_LABEL = "dyn"
_FULL_IRI_TOKEN = f"<{_BOUNDS_CLASS}>"

# Cheap pre-filter: a file without this substring cannot hold a corridor,
# whether the predicate is written prefixed or as a full IRI.
_PREFILTER = b"lowerBound"

# Group key depth for the report: ``calibration/SS316``, ``individuals``.
_GROUP_DEPTH = 2

# ``@prefix p: <iri> .`` or SPARQL-style ``PREFIX p: <iri>``, at line start.
_PREFIX_RE = re.compile(
    r"^[ \t]*(?:@prefix|PREFIX)[ \t]+([A-Za-z][\w.-]*)?:[ \t]*<([^>]*)>",
    re.MULTILINE | re.IGNORECASE,
)

# Minimal Turtle lexer: enough to find brackets, predicates and statement
# ends without being fooled by strings, IRIs or comments.  Long strings
# come before short ones so ``"""`` is not read as an empty string.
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


@dataclass
class _Token:
    kind: str
    text: str
    start: int
    end: int


@dataclass
class _Frame:
    """One predicate-object list in the text: a ``[ ... ]`` or a statement.

    Attributes
    ----------
    kind : str
        ``"bracket"``, ``"statement"`` or ``"collection"``.
    head_end : int
        Offset just after ``[`` or after the statement's subject token.
    label : str or None
        The ``_:label`` of a labelled-blank-node statement subject, or
        ``"<subject>"`` for a ``[ ... ]`` / ``( ... )`` that is itself a
        statement subject (the statement continues after it closes).
    predicates : list of tuple
        ``(token_text, start)`` of each predicate at this frame's level.
    expect_predicate : bool
        Parser state: the next significant token is a predicate.
    """

    kind: str
    head_end: int
    label: str | None = None
    predicates: list[tuple[str, int]] = field(default_factory=list)
    expect_predicate: bool = True


@dataclass
class FileResult:
    """Outcome of planning (and optionally applying) one TTL file.

    Attributes
    ----------
    path : Path
        The TTL file.
    group : str
        Report group: the file's folder relative to its root, truncated to
        ``_GROUP_DEPTH`` components (``"."`` for a file at the root).
    targets : int
        Untyped corridor nodes typed (or to be typed).
    already_typed : int
        Corridor nodes already typed ``dyn:BoundsQuantityValue``; skipped.
    other_typed : list of str
        One line per corridor node carrying another ``rdf:type``; skipped.
    named : list of str
        Named (non-blank) subjects with ``qudt:lowerBound``; skipped.
    labelled : int
        Targeted corridors written as labelled blank nodes (``_:b0``).
    prefix_added : bool
        The rewrite adds ``@prefix dyn:``.
    full_iri : bool
        The label ``dyn`` is bound elsewhere, so the full IRI is written.
    new_bytes : bytes or None
        The rewritten content; None when nothing to write or a check failed.
    problems : list of str
        Reasons the file was not (or would not be) written.  Non-empty
        means the run exits 1.
    only_old, only_new : int
        Triple counts of ``graph_diff``'s old-only and new-only graphs.
    added_types : int
        ``dyn:BoundsQuantityValue`` type triples on the new-only side.
    written : bool
        True once ``--apply`` wrote the file and the post-write check
        passed.
    """

    path: Path
    group: str = "."
    targets: int = 0
    already_typed: int = 0
    other_typed: list[str] = field(default_factory=list)
    named: list[str] = field(default_factory=list)
    labelled: int = 0
    prefix_added: bool = False
    full_iri: bool = False
    new_bytes: bytes | None = None
    problems: list[str] = field(default_factory=list)
    only_old: int = 0
    only_new: int = 0
    added_types: int = 0
    written: bool = False

    @property
    def has_corridors(self) -> bool:
        """True when the file holds any corridor, typed or not."""
        return bool(
            self.targets or self.already_typed or self.other_typed or self.named
        )


@dataclass
class _Classified:
    """rdflib's view of the corridors in one graph."""

    untyped: list[BNode] = field(default_factory=list)
    already_typed: list[BNode] = field(default_factory=list)
    other_typed: list[tuple[BNode, list[URIRef]]] = field(default_factory=list)
    named: list[URIRef] = field(default_factory=list)


def _parse(text: str, path: Path) -> Graph:
    graph = Graph()
    graph.parse(data=text, format="turtle", publicID=path.resolve().as_uri())
    return graph


def _classify(graph: Graph) -> _Classified:
    """Sort every subject with ``qudt:lowerBound`` by kind and type."""
    out = _Classified()
    for node in sorted(set(graph.subjects(_LOWER_BOUND, None))):
        if not isinstance(node, BNode):
            out.named.append(node)
            continue
        types = sorted(graph.objects(node, RDF.type))
        if not types:
            out.untyped.append(node)
        elif _BOUNDS_CLASS in types:
            out.already_typed.append(node)
        else:
            out.other_typed.append((node, types))
    return out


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
            # ``dyn:SS316.`` -- the trailing dot is the statement end.
            tokens.append(_Token("word", word[:-1], start, end - 1))
            tokens.append(_Token("punct", ".", end - 1, end))
            continue
        if kind == "word" and word == ".":
            kind = "punct"
        tokens.append(_Token(kind, word, start, end))
    return tokens


def _scan_frames(text: str) -> tuple[list[_Frame], list[_Frame]]:
    """Every ``[ ... ]`` frame and every labelled-blank-node statement.

    Returns
    -------
    tuple of (list of _Frame, list of _Frame)
        Closed bracket frames, and statement frames whose subject is a
        ``_:label``.
    """
    brackets: list[_Frame] = []
    labelled: list[_Frame] = []
    stack: list[_Frame] = []
    tokens = _tokenize(text)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not stack:
            # Statement start: a directive, or a subject.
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
            if tok.text == "[":
                stack.append(_Frame("bracket", tok.end))
                stack[-1].label = "<subject>"
            elif tok.text == "(":
                stack.append(_Frame("collection", tok.end))
                stack[-1].label = "<subject>"
            else:
                label = tok.text if tok.text.startswith("_:") else None
                stack.append(_Frame("statement", tok.end, label=label))
            i += 1
            continue

        frame = stack[-1]
        text_ = tok.text
        if frame.kind == "collection":
            if text_ == "[":
                stack.append(_Frame("bracket", tok.end))
            elif text_ == "(":
                stack.append(_Frame("collection", tok.end))
            elif text_ == ")":
                _close(stack, brackets, labelled, tokens, i)
        elif frame.expect_predicate:
            if text_ == "]" and frame.kind == "bracket":
                _close(stack, brackets, labelled, tokens, i)
            elif text_ == "." and frame.kind == "statement":
                _close(stack, brackets, labelled, tokens, i)
            elif text_ == ";":
                pass  # repeated ``;`` is legal
            else:
                frame.predicates.append((text_, tok.start))
                frame.expect_predicate = False
        else:
            if text_ == "[":
                stack.append(_Frame("bracket", tok.end))
            elif text_ == "(":
                stack.append(_Frame("collection", tok.end))
            elif text_ == ";":
                frame.expect_predicate = True
            elif text_ == "]" and frame.kind == "bracket":
                _close(stack, brackets, labelled, tokens, i)
            elif text_ == "." and frame.kind == "statement":
                _close(stack, brackets, labelled, tokens, i)
        i += 1
    if stack:
        raise ValueError(f"unterminated {stack[-1].kind} at end of file")
    return brackets, labelled


def _close(
    stack: list[_Frame],
    brackets: list[_Frame],
    labelled: list[_Frame],
    tokens: list[_Token],
    index: int,
) -> None:
    """Pop the top frame and hand control back to its parent."""
    frame = stack.pop()
    if frame.kind == "bracket":
        brackets.append(frame)
    elif frame.kind == "statement" and frame.label:
        labelled.append(frame)
    if frame.label == "<subject>" and frame.kind != "statement":
        # ``[ ... ] p o .`` or ``( ... ) p o .``: the statement either
        # continues or ends at the next ``.``; either way a statement frame
        # (with no label, so never a candidate) consumes the rest.
        if index + 1 < len(tokens):
            stack.append(_Frame("statement", tokens[index].end))
        return
    if stack and stack[-1].kind != "collection":
        stack[-1].expect_predicate = False


def _resolve(token: str, prefixes: dict[str, str]) -> str | None:
    """Full IRI of a predicate token, or None when it cannot be resolved."""
    if token == "a":
        return str(RDF.type)
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    if ":" in token:
        label, local = token.split(":", 1)
        if label in prefixes:
            return prefixes[label] + local
    return None


def _newline_before(text: str, line_start: int, fallback: str) -> str:
    """The newline sequence that ends the line before ``line_start``."""
    if line_start >= 2 and text[line_start - 2:line_start] == "\r\n":
        return "\r\n"
    if line_start >= 1 and text[line_start - 1] == "\n":
        return "\n"
    return fallback


def _file_newline(text: str) -> str:
    index = text.find("\n")
    if index > 0 and text[index - 1] == "\r":
        return "\r\n"
    return "\n"


def _type_edit(
    text: str, head_end: int, predicate_starts: list[int], type_token: str, nl: str
) -> tuple[int, int, str]:
    """``(start, end, replacement)`` inserting ``a <type> ;`` first in a frame.

    Parameters
    ----------
    text : str
        File content.
    head_end : int
        Offset after ``[`` or after the ``_:label`` subject.
    predicate_starts : list of int
        Start offsets of the frame's predicates, in order.
    type_token : str
        The class as the file will spell it.
    nl : str
        File-level newline, used only when no line is available to copy.
    """
    first = predicate_starts[0]
    gap = text[head_end:first]
    if "\n" in gap:
        # The first predicate sits on its own line: add a line above it.
        line_start = text.rfind("\n", 0, first) + 1
        indent = text[line_start:first]
        if indent.strip() == "":
            line_nl = _newline_before(text, line_start, nl)
            return line_start, line_start, f"{indent}a {type_token} ;{line_nl}"
        return first, first, f"a {type_token} ; "
    for start in predicate_starts[1:]:
        if "\n" in text[head_end:start]:
            # Continuation lines exist: mirror the serialiser, type on the
            # head line, old first predicate onto a continuation line.
            line_start = text.rfind("\n", 0, start) + 1
            indent = text[line_start:start]
            if indent.strip() != "":
                break
            line_nl = _newline_before(text, line_start, nl)
            lead = gap if gap else " "
            return head_end, first, f"{lead}a {type_token} ;{line_nl}{indent}"
    return first, first, f"a {type_token} ; "


def _prefix_edit(
    text: str, prefix_matches: list[re.Match], nl: str
) -> tuple[int, int, str]:
    """Insert ``@prefix dyn:`` in alphabetical position in the prefix block."""
    line = f"@prefix {_DYN_LABEL}: <{_DYN_NS}> ."
    for match in prefix_matches:
        if (match.group(1) or "") > _DYN_LABEL:
            pos = match.start()
            end_nl = text.find("\n", pos)
            line_nl = "\r\n" if end_nl > 0 and text[end_nl - 1] == "\r" else nl
            return pos, pos, line + line_nl
    if prefix_matches:
        last = prefix_matches[-1]
        end_nl = text.find("\n", last.end())
        if end_nl == -1:
            return len(text), len(text), nl + line + nl
        line_nl = "\r\n" if text[end_nl - 1] == "\r" else "\n"
        return end_nl + 1, end_nl + 1, line + line_nl
    start = 1 if text.startswith("\ufeff") else 0
    return start, start, line + nl + nl


def _plan_edits(
    text: str, expected_targets: int, result: FileResult
) -> list[tuple[int, int, str]]:
    """Text edits typing every untyped corridor; problems go to ``result``."""
    prefix_matches = list(_PREFIX_RE.finditer(text))
    prefixes = {(m.group(1) or ""): m.group(2) for m in prefix_matches}
    nl = _file_newline(text)
    edits: list[tuple[int, int, str]] = []

    dyn_labels = sorted(label for label, ns in prefixes.items() if ns == _DYN_NS)
    if _DYN_LABEL in dyn_labels:
        type_token = f"{_DYN_LABEL}:BoundsQuantityValue"
    elif dyn_labels:
        type_token = f"{dyn_labels[0]}:BoundsQuantityValue"
    elif _DYN_LABEL in prefixes:
        type_token = _FULL_IRI_TOKEN
        result.full_iri = True
    else:
        type_token = f"{_DYN_LABEL}:BoundsQuantityValue"
        result.prefix_added = True
        edits.append(_prefix_edit(text, prefix_matches, nl))

    try:
        brackets, labelled = _scan_frames(text)
    except ValueError as exc:
        result.problems.append(f"tokenizer: {exc}")
        return []

    def iris(frame: _Frame) -> list[str | None]:
        return [_resolve(tok, prefixes) for tok, _ in frame.predicates]

    candidates: list[_Frame] = []
    for frame in brackets:
        resolved = iris(frame)
        if str(_LOWER_BOUND) in resolved and str(RDF.type) not in resolved:
            candidates.append(frame)

    by_label: dict[str, list[_Frame]] = {}
    for frame in labelled:
        by_label.setdefault(frame.label or "", []).append(frame)
    for label, frames in sorted(by_label.items()):
        resolved = [iri for frame in frames for iri in iris(frame)]
        if str(_LOWER_BOUND) in resolved and str(RDF.type) not in resolved:
            first = next(f for f in frames if str(_LOWER_BOUND) in iris(f))
            candidates.append(first)
            result.labelled += 1

    if len(candidates) != expected_targets:
        result.problems.append(
            f"tokenizer found {len(candidates)} untyped corridor(s), rdflib "
            f"found {expected_targets}"
        )
        return []
    for frame in candidates:
        starts = [start for _, start in frame.predicates]
        edits.append(_type_edit(text, frame.head_end, starts, type_token, nl))
    return edits


def _check_graphs(
    before: Graph, after: Graph, targets: list[BNode], result: FileResult
) -> None:
    """Pin that the edit added exactly one type triple per target.

    ``graph_diff`` alone cannot carry the check: canonical blank-node ids
    are derived from each node's own triples, so typing a corridor can
    relabel it (and its parent link) in the canonical form and the same
    content then shows up on both sides.  The diff is therefore accepted
    when its new-only side is exactly N type triples plus a relabelled
    copy of its old-only side, and the full isomorphism check against
    "old graph plus the N type triples" decides.
    """
    _, only_old, only_new = graph_diff(to_isomorphic(before), to_isomorphic(after))
    result.only_old = len(only_old)
    result.only_new = len(only_new)
    added_types = Graph()
    rest = Graph()
    for triple in only_new:
        is_type = triple[1] == RDF.type and triple[2] == _BOUNDS_CLASS
        (added_types if is_type else rest).add(triple)
    result.added_types = len(added_types)
    if len(added_types) != len(targets) or not isomorphic(only_old, rest):
        result.problems.append(
            f"graph_diff: {len(only_old)} old-only / {len(only_new)} new-only "
            f"triple(s), {len(added_types)} of them BoundsQuantityValue type "
            f"(expected {len(targets)} plus a relabelled copy of the old-only side)"
        )
    expected = Graph()
    for triple in before:
        expected.add(triple)
    for node in targets:
        expected.add((node, RDF.type, _BOUNDS_CLASS))
    if not isomorphic(expected, after):
        result.problems.append(
            "new graph is not the old graph plus one type triple per target"
        )
    remaining = _classify(after).untyped
    if remaining:
        result.problems.append(f"{len(remaining)} corridor(s) still untyped")


def plan_file(path: Path, group: str = ".") -> FileResult:
    """Compute the rewrite for one TTL file without writing it.

    Parameters
    ----------
    path : Path
        TTL file to inspect.
    group : str
        Report group recorded on the result.

    Returns
    -------
    FileResult
        ``new_bytes`` set only when there is something to type and every
        check passed.
    """
    result = FileResult(path=path, group=group)
    raw = path.read_bytes()
    if _PREFILTER not in raw:
        return result
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        result.problems.append(f"not UTF-8: {exc}")
        return result
    try:
        before = _parse(text, path)
    except Exception as exc:  # rdflib raises a variety of parser errors
        result.problems.append(f"parse failed: {exc}")
        return result

    found = _classify(before)
    result.targets = len(found.untyped)
    result.already_typed = len(found.already_typed)
    result.other_typed = [
        "blank node typed " + ", ".join(str(t) for t in types)
        for _, types in found.other_typed
    ]
    result.named = [str(node) for node in found.named]
    if not found.untyped:
        return result

    edits = _plan_edits(text, len(found.untyped), result)
    if result.problems:
        return result
    new_text = text
    for start, end, replacement in sorted(edits, reverse=True):
        new_text = new_text[:start] + replacement + new_text[end:]

    try:
        after = _parse(new_text, path)
    except Exception as exc:  # rdflib raises a variety of parser errors
        result.problems.append(f"re-parse after edit failed: {exc}")
        return result
    _check_graphs(before, after, found.untyped, result)
    if not result.problems:
        result.new_bytes = new_text.encode("utf-8")
    return result


def migrate_file(path: Path, *, apply: bool, group: str = ".") -> FileResult:
    """Plan one file and, with ``apply``, write it and re-verify from disk.

    Parameters
    ----------
    path : Path
        TTL file to migrate.
    apply : bool
        Write the rewrite.  A file with any problem is never written.
    group : str
        Report group recorded on the result.

    Returns
    -------
    FileResult
        ``written`` is True only after a successful post-write check.
    """
    result = plan_file(path, group)
    if not apply or result.new_bytes is None:
        return result
    before_bytes = path.read_bytes()
    before = _parse(before_bytes.decode("utf-8"), path)
    targets = _classify(before).untyped
    path.write_bytes(result.new_bytes)
    logger.debug("wrote %s", path)
    check = FileResult(path=path)
    try:
        _check_graphs(before, _parse(path.read_bytes().decode("utf-8"), path), targets, check)
    except Exception as exc:  # rdflib raises a variety of parser errors
        check.problems.append(f"re-parse failed: {exc}")
    if check.problems:
        # Restore the original bytes rather than leave a half-checked file.
        path.write_bytes(before_bytes)
        result.problems.extend(f"post-write (restored): {p}" for p in check.problems)
    else:
        result.written = True
    return result


def default_roots() -> list[Path]:
    """``Config.USER_DATA_DIR`` plus the restricted twin when it exists."""
    # Imported lazily: explicit roots need nothing from the package.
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
    cleaned = prefix.replace("\\", "/").strip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _is_excluded(rel: str, excludes: list[str]) -> bool:
    return any(rel == ex or rel.startswith(ex + "/") for ex in excludes if ex)


def _group_of(rel_path: Path) -> str:
    parts = rel_path.parent.parts[:_GROUP_DEPTH]
    return "/".join(parts) if parts else "."


def run(
    roots: list[Path], *, apply: bool, excludes: list[str] | None = None
) -> tuple[dict[Path, Counter], list[FileResult]]:
    """Walk every ``*.ttl`` under ``roots`` and migrate it.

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
    tuple of (dict, list of FileResult)
        Per root, a ``Counter`` of files scanned per group (plus the key
        ``"<excluded>"``), and one result per file that held a corridor
        or a problem.
    """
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
            rel = path.relative_to(root)
            if _is_excluded(rel.as_posix(), prefixes):
                counts["<excluded>"] += 1
                continue
            group = _group_of(rel)
            counts[group] += 1
            result = migrate_file(path, apply=apply, group=group)
            if result.has_corridors or result.problems:
                results.append(result)
    return scanned, results


_COLUMNS = (
    "group", "scanned", "w/corr", "typed", "skip-typed", "skip-other",
    "prefix+", "failed",
)


def _print_table(
    root: Path, counts: Counter, results: list[FileResult], apply: bool
) -> None:
    """One row per group holding a corridor or a problem, then totals.

    Groups with neither fold into a single "other folders" row that only
    counts the files scanned there.
    """
    columns = _COLUMNS + (("applied",) if apply else ())
    rows: list[list] = []
    quiet_groups = 0
    quiet_files = 0
    for group in sorted(g for g in counts if g != "<excluded>"):
        mine = [r for r in results if r.group == group]
        row = [
            group,
            counts[group],
            sum(r.has_corridors for r in mine),
            sum(r.targets for r in mine if not r.problems),
            sum(r.already_typed for r in mine),
            sum(len(r.other_typed) + len(r.named) for r in mine),
            sum(r.prefix_added for r in mine if not r.problems),
            sum(bool(r.problems) for r in mine),
        ]
        if apply:
            row.append(sum(r.written for r in mine))
        if not any(row[2:]):
            quiet_groups += 1
            quiet_files += row[1]
            continue
        rows.append(row)
    if quiet_groups:
        rows.append(
            [f"({quiet_groups} other folders)", quiet_files]
            + [0] * (len(columns) - 2)
        )
    total = ["TOTAL"] + [sum(r[i] for r in rows) for i in range(1, len(columns))]

    width = max(len(str(r[0])) for r in rows + [total, list(columns)])
    header = f"{columns[0]:<{width}}  " + "  ".join(f"{c:>10}" for c in columns[1:])
    rule = "-" * len(header)
    print(header)
    print(rule)
    for row in rows + [None, total]:
        if row is None:
            print(rule)
            continue
        print(f"{row[0]:<{width}}  " + "  ".join(f"{v:>10}" for v in row[1:]))
    if counts.get("<excluded>"):
        print(f"Excluded files: {counts['<excluded>']}")


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Type every bounds corridor blank node (qudt:lowerBound) "
            "dyn:BoundsQuantityValue (dry run unless --apply)."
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

    scanned, results = run(roots, apply=args.apply, excludes=args.exclude)
    for root in roots:
        print(f"\nScan root: {root}")
        mine = [r for r in results if _under(r.path, root)]
        for r in mine:
            rel = r.path.relative_to(root).as_posix()
            if r.targets:
                status = "written" if r.written else ("FAILED" if r.problems else "ok")
                notes = []
                if r.prefix_added:
                    notes.append("+@prefix dyn")
                if r.full_iri:
                    notes.append("dyn label bound elsewhere, full IRI")
                if r.labelled:
                    notes.append(f"{r.labelled} labelled _: node(s)")
                if r.already_typed:
                    notes.append(f"{r.already_typed} already typed")
                extra = f" ({'; '.join(notes)})" if notes else ""
                print(f"  {rel}: type {r.targets} corridor(s){extra} [{status}]")
            for line in r.other_typed:
                print(f"  SKIP {rel}: corridor is a {line}")
            for node in r.named:
                print(f"  SKIP {rel}: named subject {node} has qudt:lowerBound")
            for problem in r.problems:
                print(f"  PROBLEM {rel}: {problem}")
        print()
        _print_table(root, scanned.get(root, Counter()), mine, args.apply)

    failed = [r for r in results if r.problems]
    targets = sum(r.targets for r in results if not r.problems)
    added_types = sum(r.added_types for r in results if not r.problems)
    relabelled = sum(bool(r.only_old) for r in results if not r.problems)
    print("=" * 60)
    print(f"Corridors typed:         {targets}")
    print(f"Type triples added (graph_diff new-only): {added_types} (expected {targets})")
    print(f"Files whose diff also relabels blank nodes (isomorphic): {relabelled}")
    print(f"Files with problems:     {len(failed)}")
    if args.apply:
        print(f"Files written + post-write check passed: {sum(r.written for r in results)}")
    elif targets and not failed:
        print("Dry run complete.  Re-run with --apply to write.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
