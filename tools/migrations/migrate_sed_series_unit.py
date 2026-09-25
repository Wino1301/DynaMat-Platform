"""Retag strain-energy-density series from ``unit:MegaPA`` to ``unit:MegaJ-PER-M3``.

Commit 3a782e84 (2026-09-25) moved the default unit of the series
individual ``dyn:StrainEnergyDensity`` from ``unit:MegaPA`` to
``unit:MegaJ-PER-M3``.  ``unit:MegaPA`` is a ForcePerArea unit and not a
member of the series' declared kind ``qkdv:EnergyDensity``; the two units
are numerically identical (1 MJ/m^3 = 1 MPa).  SHPB test files written
before that commit tag both strain-energy-density series (1-wave and
3-wave) ``dyn:hasSeriesUnit unit:MegaPA``.

This is a tag-only rewrite for consistency.  The stored values are
already MJ/m^3 and nothing reads the stored tag back to convert (the
results page, ``regenerate.py`` and the series-metadata resolver take the
unit from the ontology), so no number changes.

When to run
-----------
Once, on a data tree holding SHPB tests processed before 2026-09-25.
Data written by the current application already carries the new tag.
Run it on a clean data repository so the rewrite lands as its own commit
there.

What it changes
---------------
On every subject that has ``dyn:hasSeriesType dyn:StrainEnergyDensity``
and ``dyn:hasSeriesUnit unit:MegaPA``, the object ``unit:MegaPA`` becomes
``unit:MegaJ-PER-M3``.  Nothing else: no other triple, no other series
(stress series keep their ``unit:MegaPA``), no numeric value.

The target subjects are found with rdflib, but the rewrite is a text
edit of the one object token inside that subject's block, so prefixes,
ordering, line endings (the data tree mixes CRLF and LF files), encoding
and every other byte survive.  Re-serialising through rdflib would
reformat whole files and bury the change in the data repository's diff.

Invariants
----------
Each file is re-parsed after the edit and written only when both checks
pass:

* The ground-triple symmetric difference between the old and new graphs
  is exactly ``{(s, hasSeriesUnit, MegaPA)}`` removed and
  ``{(s, hasSeriesUnit, MegaJ-PER-M3)}`` added, one pair per target
  series; the blank-node parts of the two graphs are isomorphic.
* No ``dyn:StrainEnergyDensity`` series keeps ``unit:MegaPA``.

A file that fails either check, or whose target token cannot be located
exactly once inside its series block, is reported and left untouched,
and the run exits 1.  Idempotent: a second run finds no targets.

Usage
-----
    # dry run over Config.USER_DATA_DIR and Config.RESTRICTED_DATA_DIR
    python tools/migrations/migrate_sed_series_unit.py

    # write the changes
    python tools/migrations/migrate_sed_series_unit.py --apply

    # another tree (repeatable; replaces the two default roots)
    python tools/migrations/migrate_sed_series_unit.py --dir <data tree>

``--data-dir`` is accepted as an alias of ``--dir``.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from rdflib import BNode, Graph, Namespace, URIRef
from rdflib.compare import isomorphic

# Make ``dynamat`` importable when run as a script.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dynamat.config import config  # noqa: E402

logger = logging.getLogger("migrate_sed_series_unit")

# Namespaces frozen at the time of the migration; a later rename must not
# change what this historical script matches.
_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_UNIT = Namespace("http://qudt.org/vocab/unit/")

# Series type whose unit tag is rewritten.
_SERIES_TYPE = _DYN.StrainEnergyDensity
# Predicate carrying the stored unit tag.
_UNIT_PREDICATE = _DYN.hasSeriesUnit
_TYPE_PREDICATE = _DYN.hasSeriesType
# Old tag (ForcePerArea, wrong kind) and new tag (EnergyDensity).
_OLD_UNIT = _UNIT.MegaPA
_NEW_UNIT = _UNIT["MegaJ-PER-M3"]

# Cheap pre-filter: a file without this substring cannot hold a target,
# whether the type is written prefixed or as a full IRI.
_PREFILTER = "StrainEnergyDensity"

# ``@prefix p: <iri> .`` or SPARQL-style ``PREFIX p: <iri>``.
_PREFIX_RE = re.compile(
    r"^[ \t]*(?:@prefix|PREFIX)[ \t]+([A-Za-z][\w.-]*)?:[ \t]*<([^>]*)>",
    re.MULTILINE | re.IGNORECASE,
)
# End of a subject block in rdflib-serialised Turtle: a blank line.
_BLOCK_END_RE = re.compile(r"\r?\n[ \t]*\r?\n")


@dataclass
class FileResult:
    """Outcome of planning (and optionally applying) one TTL file.

    Attributes
    ----------
    path : Path
        The TTL file.
    targets : list of URIRef
        Series subjects retagged (or to be retagged).
    new_bytes : bytes or None
        The rewritten file content; None when there is nothing to write
        or the file failed a check.
    problems : list of str
        Reasons the file was not (or would not be) written.  Non-empty
        means the run exits 1.
    removed, added : set of tuple
        Ground-triple symmetric difference between the old and new
        graphs, split by side.  Empty when nothing was rewritten.
    written : bool
        True once ``--apply`` wrote the file and the post-write check
        passed.
    """

    path: Path
    targets: list[URIRef] = field(default_factory=list)
    new_bytes: bytes | None = None
    problems: list[str] = field(default_factory=list)
    removed: set[tuple] = field(default_factory=set)
    added: set[tuple] = field(default_factory=set)
    written: bool = False


def _parse(text: str, path: Path) -> Graph:
    graph = Graph()
    graph.parse(data=text, format="turtle", publicID=path.resolve().as_uri())
    return graph


def _stale_series(graph: Graph) -> list:
    """Strain-energy-density series still tagged ``unit:MegaPA``, sorted."""
    return sorted(
        s
        for s in graph.subjects(_TYPE_PREDICATE, _SERIES_TYPE)
        if (s, _UNIT_PREDICATE, _OLD_UNIT) in graph
    )


def _spellings(iri: str, prefixes: dict[str, str]) -> list[str]:
    """Every way ``iri`` can appear in this file: full IRI or prefixed name."""
    forms = [f"<{iri}>"]
    for label, ns in prefixes.items():
        if ns and iri.startswith(ns) and len(iri) > len(ns):
            forms.append(f"{label}:{iri[len(ns):]}")
    return forms


def _alternation(forms: list[str]) -> str:
    return "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))


def _plan_edits(
    text: str, targets: list[URIRef], problems: list[str]
) -> list[tuple[int, int, str]]:
    """Locate the one ``hasSeriesUnit unit:MegaPA`` object token per target.

    Returns ``(start, end, replacement)`` spans over ``text``; appends to
    ``problems`` for any target whose block or token is not found exactly
    once.
    """
    prefixes = {(m.group(1) or ""): m.group(2) for m in _PREFIX_RE.finditer(text)}
    pred_alt = _alternation(_spellings(str(_UNIT_PREDICATE), prefixes))
    old_forms = _spellings(str(_OLD_UNIT), prefixes)
    token_re = re.compile(
        rf"(?<![\w:<-])(?:{pred_alt})\s+(?P<obj>{_alternation(old_forms)})(?![\w-])"
    )

    edits: list[tuple[int, int, str]] = []
    for subject in targets:
        subj_alt = _alternation(_spellings(str(subject), prefixes))
        heads = list(re.finditer(rf"^(?:{subj_alt})(?=\s)", text, re.MULTILINE))
        if len(heads) != 1:
            problems.append(f"{subject}: subject block found {len(heads)} times")
            continue
        start = heads[0].start()
        end_match = _BLOCK_END_RE.search(text, start)
        end = end_match.start() if end_match else len(text)
        hits = list(token_re.finditer(text, start, end))
        if len(hits) != 1:
            problems.append(
                f"{subject}: hasSeriesUnit MegaPA token found {len(hits)} times"
            )
            continue
        obj = hits[0].group("obj")
        if obj.startswith("<"):
            replacement = f"<{_NEW_UNIT}>"
        else:
            # Keep whichever prefix label the file used for the old unit.
            label = obj.split(":", 1)[0]
            replacement = f"{label}:{str(_NEW_UNIT)[len(prefixes[label]):]}"
        edits.append((hits[0].start("obj"), hits[0].end("obj"), replacement))
    return edits


def _check_graphs(
    before: Graph, after: Graph, targets: list[URIRef], result: FileResult
) -> None:
    """Pin that the edit changed exactly the expected triples."""
    def ground(g: Graph) -> set[tuple]:
        return {t for t in g if not any(isinstance(x, BNode) for x in t)}

    def bnode_part(g: Graph) -> Graph:
        sub = Graph()
        for t in g:
            if any(isinstance(x, BNode) for x in t):
                sub.add(t)
        return sub

    before_ground, after_ground = ground(before), ground(after)
    result.removed = before_ground - after_ground
    result.added = after_ground - before_ground
    expected_removed = {(s, _UNIT_PREDICATE, _OLD_UNIT) for s in targets}
    expected_added = {(s, _UNIT_PREDICATE, _NEW_UNIT) for s in targets}
    if result.removed != expected_removed or result.added != expected_added:
        result.problems.append(
            "graph diff is not the expected shape: "
            f"{len(result.removed)} removed / {len(result.added)} added, "
            f"expected {len(targets)} / {len(targets)}"
        )
    if not isomorphic(bnode_part(before), bnode_part(after)):
        result.problems.append("blank-node subgraphs differ after the edit")
    stale = _stale_series(after)
    if stale:
        result.problems.append(
            f"{len(stale)} StrainEnergyDensity series still tagged MegaPA"
        )


def plan_file(path: Path) -> FileResult:
    """Compute the rewrite for one TTL file without writing it.

    Parameters
    ----------
    path : Path
        TTL file to inspect.

    Returns
    -------
    FileResult
        ``targets`` empty when the file holds no stale series;
        ``new_bytes`` set only when every check passed.
    """
    result = FileResult(path=path)
    raw = path.read_bytes()
    if _PREFILTER.encode() not in raw:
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

    result.targets = _stale_series(before)
    if not result.targets:
        return result
    if any(isinstance(s, BNode) for s in result.targets):
        result.problems.append("a target series is a blank node; cannot locate it")
        return result

    edits = _plan_edits(text, result.targets, result.problems)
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
    _check_graphs(before, after, result.targets, result)
    if not result.problems:
        result.new_bytes = new_text.encode("utf-8")
    return result


def migrate_file(path: Path, *, apply: bool) -> FileResult:
    """Plan one file and, with ``apply``, write it and re-verify from disk.

    Parameters
    ----------
    path : Path
        TTL file to migrate.
    apply : bool
        Write the rewrite.  A file with any problem is never written.

    Returns
    -------
    FileResult
        ``written`` is True only after a successful post-write check.
    """
    result = plan_file(path)
    if not apply or result.new_bytes is None:
        return result
    before_text = path.read_bytes().decode("utf-8")
    path.write_bytes(result.new_bytes)
    logger.debug("wrote %s", path)
    after = _parse(path.read_bytes().decode("utf-8"), path)
    check = FileResult(path=path)
    _check_graphs(_parse(before_text, path), after, result.targets, check)
    if check.problems:
        result.problems.extend(f"post-write: {p}" for p in check.problems)
    else:
        result.written = True
    return result


def default_roots() -> list[Path]:
    """``Config.USER_DATA_DIR`` plus the restricted twin when it exists."""
    roots = [Path(config.USER_DATA_DIR)]
    restricted = Path(config.RESTRICTED_DATA_DIR)
    if restricted.exists():
        roots.append(restricted)
    return roots


def run(roots: list[Path], *, apply: bool) -> tuple[int, list[FileResult]]:
    """Walk every ``*.ttl`` under ``roots`` and migrate it.

    Parameters
    ----------
    roots : list of Path
        Scan roots, walked recursively.
    apply : bool
        Write the rewrites; otherwise a dry run.

    Returns
    -------
    tuple of (int, list of FileResult)
        Files scanned, and one result per file that held a target or a
        problem.
    """
    scanned = 0
    results: list[FileResult] = []
    for root in roots:
        if not root.exists():
            logger.warning("scan root %s does not exist", root)
            continue
        for path in sorted(root.rglob("*.ttl")):
            scanned += 1
            result = migrate_file(path, apply=apply)
            if result.targets or result.problems:
                results.append(result)
    return scanned, results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Retag dyn:StrainEnergyDensity series from unit:MegaPA to "
            "unit:MegaJ-PER-M3 (dry run unless --apply)."
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the changes.  Without it the tool only reports.",
    )
    parser.add_argument(
        "--dir",
        "--data-dir",
        dest="dirs",
        type=Path,
        action="append",
        default=None,
        help=(
            "Scan root (repeatable).  Default: Config.USER_DATA_DIR plus "
            "Config.RESTRICTED_DATA_DIR when it exists."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    roots = args.dirs or default_roots()
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"Mode: {mode}")
    for root in roots:
        print(f"Scan root: {root}")

    scanned, results = run(roots, apply=args.apply)
    matched = [r for r in results if r.targets]
    failed = [r for r in results if r.problems]
    for r in matched:
        status = "written" if r.written else ("FAILED" if r.problems else "ok")
        print(f"  {r.path}: {len(r.targets)} series [{status}]")
    for r in failed:
        for problem in r.problems:
            print(f"  PROBLEM {r.path}: {problem}")
    other_types = [r for r in matched if not r.path.name.endswith("_SHPBTest.ttl")]

    series = sum(len(r.targets) for r in matched)
    removed = sum(len(r.removed) for r in matched)
    added = sum(len(r.added) for r in matched)
    print("=" * 60)
    print(f"Files scanned:           {scanned}")
    print(f"Files with SED MegaPA:   {len(matched)}")
    print(f"  of which not *_SHPBTest.ttl: {len(other_types)}")
    print(f"Series retagged:         {series}")
    print(f"Triples removed / added: {removed} / {added} (expected {series} / {series})")
    print(f"Files with problems:     {len(failed)}")
    if args.apply:
        written = sum(r.written for r in matched)
        print(f"Files written + post-write check passed: {written}")
    elif matched and not failed:
        print("Dry run complete.  Re-run with --apply to write.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
