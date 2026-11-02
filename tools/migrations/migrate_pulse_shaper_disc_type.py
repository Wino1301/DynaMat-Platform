"""Retype catalog pulse shapers from ``dyn:PulseShaper`` to ``dyn:PulseShaperDisc``.

The pulse-shaper split (2026-11-02) made ``dyn:PulseShaper`` the shared
parent of two catalog classes: ``dyn:PulseShaperDisc`` (one disc:
material, diameter, thickness) and ``dyn:PulseShaperStack`` (two discs in
order).  ``dyn:PulseShaper`` is no longer a catalog form and is never
typed directly (``dyn:PulseShaperTypedShape``), so every stored entry
typed ``dyn:PulseShaper`` alone was a single disc and becomes a
``dyn:PulseShaperDisc``.  The URIs do not change: the tests that name a
shaper (``dyn:hasPulseShaper``) and the consensus rise time stay as they
are.

What the tool touches
---------------------
The ``*.ttl`` files of the individuals roots (``Config.USER_INDIVIDUALS_DIR``
and the restricted twin, or ``--dir``).  In each, the class token of a
``rdf:type`` object -- ``dyn:PulseShaper`` or
``<https://dynamat.utep.edu/ontology#PulseShaper>`` followed by ``,``,
``;`` or ``.`` -- is replaced, on the subjects the parsed graph types
``dyn:PulseShaper`` and nothing more specific.  Every other byte stays.

Verification
------------
After the text edit the file is re-parsed: the new graph must equal the
old one with each retyped subject's ``rdf:type dyn:PulseShaper`` triple
swapped for ``rdf:type dyn:PulseShaperDisc``, and nothing else.  A file
that fails the check is not written.

Usage
-----

    # dry run over the configured individuals roots
    python tools/migrations/migrate_pulse_shaper_disc_type.py

    # write
    python tools/migrations/migrate_pulse_shaper_disc_type.py --apply

    # another tree
    python tools/migrations/migrate_pulse_shaper_disc_type.py --dir <individuals dir>

Idempotent: a second run finds no bare ``dyn:PulseShaper`` and exits clean.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import RDF

# Make ``dynamat`` importable when run as a script.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dynamat.config import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("migrate_pulse_shaper_disc_type")

DYN = "https://dynamat.utep.edu/ontology#"
OLD_CLASS = URIRef(DYN + "PulseShaper")
NEW_CLASS = URIRef(DYN + "PulseShaperDisc")
#: Classes a shaper may already carry; a subject typed with one is left alone.
_SPECIFIC = (URIRef(DYN + "PulseShaperDisc"), URIRef(DYN + "PulseShaperStack"))

#: The bare class token as a type object: the CURIE or the full IRI, then
#: a list / statement separator.  ``dyn:PulseShaper_CU101_...`` never
#: matches (the character after the name is ``_``).
_TOKEN = re.compile(
    r"(dyn:PulseShaper|<https://dynamat\.utep\.edu/ontology#PulseShaper>)(?=\s*[,;.])"
)


def plan_file(text: str) -> tuple[str, list[URIRef]] | None:
    """
    The rewritten text and the retyped subjects, or ``None`` for a no-op.

    Raises
    ------
    ValueError
        The rewrite does not re-parse to the expected graph.
    """
    old = Graph()
    old.parse(data=text, format="turtle")
    targets = [s for s in old.subjects(RDF.type, OLD_CLASS)
               if not any((s, RDF.type, c) in old for c in _SPECIFIC)]
    if not targets:
        return None
    # Bare-class tokens outside a type position would also match: refuse
    # a file where the token count differs from the subjects to retype.
    hits = _TOKEN.findall(text)
    if len(hits) != len(targets):
        raise ValueError(f"{len(hits)} class tokens for {len(targets)} subjects; "
                         "edit by hand")
    new_text = _TOKEN.sub(
        lambda m: "dyn:PulseShaperDisc" if m.group(1).startswith("dyn:")
        else f"<{NEW_CLASS}>", text)
    new = Graph()
    new.parse(data=new_text, format="turtle")
    expected = Graph()
    for triple in old:
        expected.add(triple)
    # The new parse mints fresh blank nodes (the QuantityValue nodes), so
    # the graphs are compared up to blank-node renaming.
    for s in targets:
        expected.remove((s, RDF.type, OLD_CLASS))
        expected.add((s, RDF.type, NEW_CLASS))
    if not isomorphic(new, expected):
        raise ValueError("re-parsed graph differs from the planned retype")
    return new_text, targets


def migrate_file(path: Path, *, apply: bool) -> int:
    """Retype the shapers of one file; the count retyped (0 for a no-op)."""
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8").replace("\r\n", "\n")
    try:
        plan = plan_file(text)
    except ValueError as exc:
        logger.error("%s: not migrated (%s)", path, exc)
        return 0
    if plan is None:
        return 0
    new_text, targets = plan
    for s in targets:
        logger.info("%s %s: %s -> dyn:PulseShaperDisc",
                    "APPLY" if apply else "DRY-RUN", path.name, str(s).split("#")[-1])
    if apply:
        path.write_bytes(new_text.replace("\n", newline).encode("utf-8"))
    return len(targets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retype catalog pulse shapers dyn:PulseShaper -> dyn:PulseShaperDisc.")
    parser.add_argument("--apply", action="store_true",
                        help="Write the changes.  Without it the tool is a dry run.")
    parser.add_argument("--dir", type=Path, action="append", default=None,
                        help="Individuals directory to scan (repeatable).  Default: "
                             "Config.USER_INDIVIDUALS_DIR and the restricted twin.")
    args = parser.parse_args(argv)

    roots = args.dir or [Path(str(r)) for r in config.individuals_roots()]
    logger.info("Mode: %s", "APPLY (writing)" if args.apply else "DRY-RUN (no writes)")
    total = 0
    for root in roots:
        if not root.is_dir():
            logger.info("Skipping %s (no such directory)", root)
            continue
        for path in sorted(root.glob("*.ttl")):
            total += migrate_file(path, apply=args.apply)
    logger.info("Shapers retyped: %d", total)
    if total and not args.apply:
        logger.info("Dry run complete.  Re-run with --apply to write.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
