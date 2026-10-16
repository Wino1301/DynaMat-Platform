"""
Turtle as text: locate statements and blank-node blocks, edit in place.

Role
----
A writer that changes one value in a hand-kept or rdflib-written TTL
file and re-serializes the whole graph through rdflib reorders every
statement, drops comments, rewrites prefixes and number spellings and
normalises line endings: the data repository's diff then shows the whole
file.  This module is the small Turtle lexer and statement framer that
lets a writer find the exact span to change and leave every other byte
alone:

- :func:`tokenize` -- significant tokens (string-, long-string-, IRI- and
  comment-aware, so a ``[`` or ``.`` inside a literal or a comment is
  never mistaken for syntax);
- :func:`statements` -- every top-level statement as a :class:`Frame`
  with its predicate tokens, each predicate's object spans and the
  ``[ ... ]`` blocks directly under them, each with its source offsets;
- :func:`resolve`, :func:`prefix_map` -- token -> full IRI;
- :class:`Spelling` -- how a term is written in this file (its own
  prefix labels; a missing prefix is added lazily) and
  :func:`prefix_edits`, which inserts the added ``@prefix`` lines in
  alphabetical position;
- :func:`predicate_edits` -- insert ``predicate object`` lines into a
  statement or a block in rdflib's predicate order, copying the
  neighbouring line's indent and line ending;
- :func:`append_object_edit`, :func:`remove_object_edit` -- add an
  object to a predicate's object list, or cut one (with the whole
  ``predicate object`` pair when it is the only object);
- :func:`file_newline`, :func:`line_newline`, :func:`line_indent`,
  :func:`apply_edits` -- layout helpers.

Edits are ``(start, end, replacement)`` triples on the decoded text;
:func:`apply_edits` applies them back to front.  Callers re-parse the
result and compare graphs before writing: this module finds spans, it
does not prove an edit right.

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.consensus_runner` -- replaces or
  inserts a consensus value in a user catalog file through this module.
- :mod:`dynamat.gui.parsers.rdf_core` -- ``add_triple`` /
  ``remove_triple`` edit a specimen's back-links (``dyn:hasModel``,
  ``dyn:hasSimulation``, ``dyn:hasSHPBCompressionTest``) in place
  through this module.
- ``tools/migrations/backfill_computed_qv_provenance.py`` (H9),
  ``migrate_provenance_stamps.py`` (H8), ``migrate_type_bounds_nodes.py``
  (H5) -- the historical one-shot migrations this was lifted from (the
  H9 copy).  They keep their own frozen copies: a change here must not
  change what a historical script writes.

Notes
-----
Not a Turtle parser: it handles the layouts rdflib and the platform's
writers produce plus ordinary hand edits (comments, any indent, CRLF or
LF, one-line blocks, object lists).  A labelled blank node (``_:b0``) is
a word token like any other, so a caller that expects a ``[ ... ]`` block
and finds none should treat the layout as unhandled.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from rdflib import Literal, URIRef
from rdflib.namespace import RDF
from rdflib.term import Node

#: Namespaces :class:`Spelling` writes as ``label:local`` (the label it
#: adds when the file binds the namespace under none).
DEFAULT_PREFIXES: tuple[tuple[str, str], ...] = (
    ("https://dynamat.utep.edu/ontology#", "dyn"),
    ("http://www.w3.org/2001/XMLSchema#", "xsd"),
    ("http://www.w3.org/ns/prov#", "prov"),
    ("http://purl.org/dc/terms/", "dc"),
    ("http://qudt.org/schema/qudt/", "qudt"),
    ("http://qudt.org/vocab/unit/", "unit"),
    ("http://qudt.org/vocab/quantitykind/", "qkdv"),
)

# Indent of an object-list continuation line below its predicate (rdflib's layout).
_CONTINUATION_INDENT = "    "

# A local name safe to write as ``prefix:local`` without escaping.
_SIMPLE_LOCAL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")

# ``@prefix p: <iri> .`` or SPARQL-style ``PREFIX p: <iri>``, at line start.
_PREFIX_RE = re.compile(
    r"^[ \t]*(?:@prefix|PREFIX)[ \t]+([A-Za-z][\w.-]*)?:[ \t]*<([^>]*)>",
    re.MULTILINE | re.IGNORECASE,
)

# Long strings come before short ones; a leading BOM is whitespace.
_TOKEN_RE = re.compile(
    r"""
      (?P<ws>[\s﻿]+)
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
class Token:
    """One significant token: ``kind`` (``word``, ``iri``, ``string``, ...), text, offsets."""

    kind: str
    text: str
    start: int
    end: int


@dataclass
class Frame:
    """
    One predicate-object list: a statement, a ``[ ... ]`` or a ``( ... )``.

    Attributes
    ----------
    kind : str
        ``"statement"``, ``"bracket"`` or ``"collection"``.
    subject : str or None
        The statement's subject token (``None`` for a bracket subject).
    start, end : int
        Source span: the subject token to the closing ``.`` (statement),
        the ``[`` to the ``]`` (bracket), both delimiters included.
    predicates : list of Token
        Predicate tokens at this frame's level.
    objects : list of list of tuple
        ``objects[i]`` holds the ``(start, end)`` span of each object of
        ``predicates[i]``, in source order: an IRI or prefixed name, a
        literal with its ``^^datatype`` or ``@lang``, or a whole
        ``[ ... ]`` / ``( ... )``.
    brackets : list of tuple
        ``(predicate token, bracket frame)`` for each ``[ ... ]`` object
        directly at this frame's level.
    last_end : int
        End offset of the last token before the closing ``.`` / ``]``.
    """

    kind: str
    subject: str | None = None
    start: int = 0
    end: int = 0
    predicates: list[Token] = field(default_factory=list)
    objects: list[list[tuple[int, int]]] = field(default_factory=list)
    brackets: list[tuple[Token, Frame]] = field(default_factory=list)
    expect_predicate: bool = True
    last_end: int = 0


def tokenize(text: str) -> list[Token]:
    """
    Significant tokens of *text* (whitespace and comments dropped).

    Raises
    ------
    ValueError
        On a character no token rule matches (e.g. an unterminated string).
    """
    tokens: list[Token] = []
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
            tokens.append(Token("word", word[:-1], start, end - 1))
            tokens.append(Token("punct", ".", end - 1, end))
            continue
        if kind == "word" and word == ".":
            kind = "punct"
        tokens.append(Token(kind, word, start, end))
    return tokens


def statements(text: str) -> list[Frame]:
    """
    Every top-level statement of *text* with its predicates and blocks.

    Directives (``@prefix``, ``@base``, ``PREFIX``, ``BASE``) are skipped.

    Raises
    ------
    ValueError
        From the tokenizer, or on an unterminated statement.
    """
    found: list[Frame] = []
    stack: list[Frame] = []
    tokens = tokenize(text)

    def open_bracket(parent: Frame, tok: Token) -> None:
        frame = Frame("bracket", start=tok.start)
        if parent.kind != "collection" and parent.predicates:
            parent.brackets.append((parent.predicates[-1], frame))
        stack.append(frame)

    def close_bracket(i: int) -> None:
        frame = stack.pop()
        frame.last_end = tokens[i - 1].end
        frame.end = tokens[i].end
        if stack[-1].kind != "collection":
            stack[-1].expect_predicate = False
            if stack[-1].objects:
                stack[-1].objects[-1].append((frame.start, frame.end))

    def close_statement(i: int) -> None:
        frame = stack.pop()
        frame.last_end = tokens[i - 1].end
        frame.end = tokens[i].end
        found.append(frame)

    def add_object(frame: Frame, tok: Token) -> None:
        if not frame.objects:
            return  # after a bracket subject: no predicate to file it under
        spans = frame.objects[-1]
        # ``^^datatype`` and ``@lang`` continue the literal before them.
        if spans and (tok.text.startswith(("^^", "@")) or text.endswith("^^", *spans[-1])):
            spans[-1] = (spans[-1][0], tok.end)
        else:
            spans.append((tok.start, tok.end))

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
                # A blank-node subject: a statement with no subject token.
                stack.append(Frame("statement", start=tok.start))
                stack.append(Frame("bracket" if tok.text == "[" else "collection",
                                   start=tok.start))
            else:
                stack.append(Frame("statement", subject=tok.text, start=tok.start))
            i += 1
            continue

        frame = stack[-1]
        text_ = tok.text
        if frame.kind == "collection":
            if text_ == "[":
                open_bracket(frame, tok)
            elif text_ == "(":
                stack.append(Frame("collection", start=tok.start))
            elif text_ == ")":
                collection = stack.pop()
                if stack[-1].kind != "collection":
                    stack[-1].expect_predicate = False
                    if stack[-1].objects:
                        stack[-1].objects[-1].append((collection.start, tok.end))
        elif frame.expect_predicate:
            if text_ == "]" and frame.kind == "bracket":
                close_bracket(i)
            elif text_ == "." and frame.kind == "statement":
                close_statement(i)
            elif text_ == ";":
                pass
            else:
                frame.predicates.append(tok)
                frame.objects.append([])
                frame.expect_predicate = False
        else:
            if text_ == "[":
                open_bracket(frame, tok)
            elif text_ == "(":
                stack.append(Frame("collection", start=tok.start))
            elif text_ == ";":
                frame.expect_predicate = True
            elif text_ == "]" and frame.kind == "bracket":
                close_bracket(i)
            elif text_ == "." and frame.kind == "statement":
                close_statement(i)
            elif tok.kind != "punct":
                add_object(frame, tok)
        i += 1
    if stack:
        raise ValueError(f"unterminated {stack[-1].kind} at end of file")
    return found


def prefix_map(text: str) -> dict[str, str]:
    """The file's ``label -> namespace`` bindings (``""`` for the empty label)."""
    return {(m.group(1) or ""): m.group(2) for m in _PREFIX_RE.finditer(text)}


def resolve(token: str, prefixes: dict[str, str]) -> str | None:
    """Full IRI of a predicate or subject token (``a``, ``<iri>``, ``p:local``), or ``None``."""
    if token == "a":
        return str(RDF.type)
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    if ":" in token and not token.startswith("_:"):
        label, local = token.split(":", 1)
        if label in prefixes:
            return prefixes[label] + local
    return None


def file_newline(text: str) -> str:
    """The newline sequence of the file's first line (CRLF or LF)."""
    index = text.find("\n")
    if index > 0 and text[index - 1] == "\r":
        return "\r\n"
    return "\n"


def line_newline(text: str, pos: int, fallback: str) -> str:
    """The newline sequence ending the line that holds *pos* (*fallback* on the last line)."""
    end = text.find("\n", pos)
    if end == -1:
        return fallback
    return "\r\n" if end > 0 and text[end - 1] == "\r" else "\n"


def line_indent(text: str, pos: int) -> str | None:
    """Whitespace before *pos* on its line, or ``None`` if other text precedes it."""
    line_start = text.rfind("\n", 0, pos) + 1
    indent = text[line_start:pos]
    return indent if indent.strip() == "" else None


class Spelling:
    """
    How IRIs and literals are spelled in one file; adds prefixes lazily.

    Parameters
    ----------
    text : str
        The file's text (its ``@prefix`` lines are read).
    wanted : sequence of (str, str), optional
        ``(namespace, label)`` pairs written as ``label:local``; defaults
        to :data:`DEFAULT_PREFIXES`.  A namespace the file binds under
        another label is written with the file's label; one the file
        does not bind is added (:attr:`added`) unless the label is taken
        by another namespace, in which case the full IRI is written.

    Attributes
    ----------
    prefixes : dict of str to str
        The file's bindings plus the added ones.
    added : dict of str to str
        Bindings to add (:func:`prefix_edits`).
    """

    def __init__(self, text: str, wanted: Sequence[tuple[str, str]] = DEFAULT_PREFIXES) -> None:
        self.matches = list(_PREFIX_RE.finditer(text))
        self.prefixes = {(m.group(1) or ""): m.group(2) for m in self.matches}
        self.added: dict[str, str] = {}
        self._wanted = tuple(wanted)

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

    def iri(self, iri: URIRef | str) -> str:
        """``a`` for ``rdf:type``, ``label:local`` for a wanted namespace, else ``<iri>``."""
        text = str(iri)
        if text == str(RDF.type):
            return "a"
        for ns, wanted in self._wanted:
            if text.startswith(ns) and _SIMPLE_LOCAL_RE.match(text[len(ns):]):
                label = self._label(ns, wanted)
                if label is not None:
                    return f"{label}:{text[len(ns):]}"
        return f"<{text}>"

    def term(self, node: Node) -> str:
        """An IRI or a literal (lexical form kept, datatype or language tag written)."""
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


def prefix_edits(text: str, spelling: Spelling, nl: str) -> list[tuple[int, int, str]]:
    """
    Edits inserting each of ``spelling.added`` as an ``@prefix`` line in alphabetical position.

    Lines landing at the same offset are merged into one edit so they
    keep their alphabetical order; a file with no prefix block gets one
    at the top, followed by a blank line.
    """
    at: dict[int, str] = {}
    for label, ns in sorted(spelling.added.items()):
        line = f"@prefix {label}: <{ns}> ."
        for match in spelling.matches:
            if (match.group(1) or "") > label:
                pos = text.rfind("\n", 0, match.start()) + 1
                at[pos] = at.get(pos, "") + line + line_newline(text, pos, nl)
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
                    at[pos] = at.get(pos, "") + line + line_newline(text, last.end(), nl)
            else:
                pos = 1 if text.startswith("﻿") else 0
                at[pos] = at.get(pos, "") + line + nl
    if not spelling.matches:
        for pos in (0, 1):
            if pos in at:
                at[pos] += nl
    return [(pos, pos, new) for pos, new in at.items()]


def predicate_edits(
    text: str, frame: Frame, items: Iterable[tuple[URIRef | str, str]],
    prefixes: dict[str, str], nl: str,
) -> list[tuple[int, int, str]]:
    """
    Edits placing ``(predicate, "pred obj")`` lines inside a statement or a block.

    Each line goes before the first predicate of *frame* whose IRI sorts
    after it (``a`` always stays first: rdflib's serialiser order); lines
    with no such predicate are appended after the frame's last object,
    before the closing ``.`` / ``]``.  Each copies the indent and line
    ending of the line it lands next to; a frame whose predicates all
    share one line stays on one line.
    """
    resolved = [(tok, resolve(tok.text, prefixes)) for tok in frame.predicates]
    indent = next(
        (ind for tok, _ in resolved if (ind := line_indent(text, tok.start))),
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
        own_indent = line_indent(text, tok.start)
        if own_indent is not None:
            line_start = tok.start - len(own_indent)
            line_nl = line_newline(text, tok.start, nl)
            new = "".join(f"{own_indent}{line} ;{line_nl}" for line in lines)
            edits.append((line_start, line_start, new))
        elif indent is not None:
            line_nl = line_newline(text, tok.start, nl)
            new = "".join(f"{line} ;{line_nl}{indent}" for line in lines)
            edits.append((tok.start, tok.start, new))
        else:
            edits.append((tok.start, tok.start, "".join(f"{line} ; " for line in lines)))
    if tail:
        if indent is not None:
            line_nl = line_newline(text, frame.last_end, nl)
            new = "".join(f" ;{line_nl}{indent}{line}" for line in tail)
        else:
            new = "".join(f" ; {line}" for line in tail)
        edits.append((frame.last_end, frame.last_end, new))
    return edits


def append_object_edit(
    text: str, frame: Frame, index: int, spelled: str, nl: str,
) -> tuple[int, int, str]:
    """
    Edit appending *spelled* to the object list of ``frame.predicates[index]``.

    A list laid out one object per line gets the new object on its own
    line at the last object's indent; a single object on a line that
    starts with its predicate gets a continuation line
    :data:`_CONTINUATION_INDENT` deeper than the predicate, as rdflib
    lays a list out; anything else gets ``, obj`` on the same line.
    """
    spans = frame.objects[index]
    last_start, last_end = spans[-1]
    indent = line_indent(text, last_start) if len(spans) > 1 else None
    if indent is None and len(spans) == 1:
        predicate_indent = line_indent(text, frame.predicates[index].start)
        if predicate_indent is not None:
            indent = predicate_indent + _CONTINUATION_INDENT
    if indent is None:
        return (last_end, last_end, f", {spelled}")
    return (last_end, last_end, f",{line_newline(text, last_start, nl)}{indent}{spelled}")


def remove_object_edit(frame: Frame, index: int, n: int) -> tuple[int, int, str] | None:
    """
    Edit cutting object *n* of ``frame.predicates[index]``, with its separator.

    One of several objects: the object goes with the comma before it
    (after it, for the first) and the whitespace between.  The only
    object: the whole ``predicate object`` pair goes with its ``;``, from
    the predicate to the next predicate, or, for the frame's last
    predicate, from the end of the previous predicate's objects.  Text
    between (a comment line, say) goes with it.

    Returns
    -------
    tuple or None
        The edit; ``None`` when the pair is the frame's only predicate
        (the statement itself would have to go).
    """
    spans = frame.objects[index]
    start, end = spans[n]
    if len(spans) > 1:
        if n > 0:
            return (spans[n - 1][1], end, "")
        return (start, spans[1][0], "")
    if index + 1 < len(frame.predicates):
        return (frame.predicates[index].start, frame.predicates[index + 1].start, "")
    if index > 0 and frame.objects[index - 1]:
        return (frame.objects[index - 1][-1][1], end, "")
    return None


def apply_edits(text: str, edits: Iterable[tuple[int, int, str]]) -> str:
    """*text* with every ``(start, end, replacement)`` applied, back to front (spans must not overlap)."""
    for start, end, replacement in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        text = text[:start] + replacement + text[end:]
    return text
