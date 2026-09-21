"""Strip the retired Tukey-window vocabulary from existing TTL files.

The Tukey subsystem was inert: ``TukeyWindowPage`` tapered the aligned
pulses into ``state.tapered_pulses``, which nothing ever read.  The page
ran after the stress-strain results page, so no analysis output depended
on it, and the only surviving artefact was a ``dyn:hasTukeyAlpha``
literal recording a taper that was computed and discarded.  With the
page, ontology terms and wiring removed, those triples reference
vocabulary that no longer exists.

This tool removes them from already-written TTL files.

What it removes
---------------
1. Datatype-property triples, on any subject:
   ``dyn:hasTukeyAlpha``, ``dyn:hasTukeyAlphaParam`` (the name the
   2026 QuantityValue migration renamed alpha to on the test node),
   ``dyn:hasTukeyFactor``, ``dyn:hasTukeyWindowLength``,
   ``dyn:isTukeyEnabled``.
2. ``rdf:type dyn:TukeyProcessedSeries`` typing triples — the type
   assertion only.  The series node itself is kept; a node left with no
   remaining ``rdf:type`` is reported and NOT stripped, so an untyped
   orphan can never be created silently.
3. ``dyn:TukeyWindowParams`` sub-instances, together with any triples
   pointing at them.  Nothing in the shipped writer created these, so
   the expected count is zero; the pass exists so hand-authored files
   are covered.

Usage
-----
::

    python tools/migrations/migrate_drop_tukey.py                       # dry-run, repo fixtures
    python tools/migrations/migrate_drop_tukey.py --dir D:/dynamat-data/data
    python tools/migrations/migrate_drop_tukey.py --dir <path> --apply
    python tools/migrations/migrate_drop_tukey.py --dir <path> --apply --backup

Dry-run is the default and writes nothing.  ``--dir`` accepts any path
on disk, so the per-user ``platformdirs`` data location and the separate
``dynamat-data`` repository are both reachable.

Notes
-----
Rewriting is deliberately conservative: a file whose triple count does
not change is left untouched on disk, so ``--apply`` never reformats a
TTL it had no reason to edit.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from collections import Counter
from pathlib import Path

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

DYN = Namespace("https://dynamat.utep.edu/ontology#")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Datatype properties retired with the Tukey page.  `hasTukeyAlphaParam`
# is the name migrate_to_quantity_value.py step 8 renamed alpha to on the
# test node, so both spellings can appear depending on when a file was
# written.
_RETIRED_PREDICATES: tuple[URIRef, ...] = (
    DYN.hasTukeyAlpha,
    DYN.hasTukeyAlphaParam,
    DYN.hasTukeyFactor,
    DYN.hasTukeyWindowLength,
    DYN.isTukeyEnabled,
)

# Class whose rdf:type assertion is dropped while the node is preserved.
_RETIRED_SERIES_TYPE: URIRef = DYN.TukeyProcessedSeries

# Class whose instances are removed outright, along with inbound links.
_RETIRED_PARAMS_CLASS: URIRef = DYN.TukeyWindowParams


def strip_tukey(graph: Graph) -> tuple[Counter, list[str]]:
    """Remove retired Tukey vocabulary from *graph* in place.

    Parameters
    ----------
    graph : Graph
        Parsed TTL graph; mutated in place.

    Returns
    -------
    counts : Counter
        Removed-triple tally keyed by local name.
    warnings : list of str
        Conditions that need a human decision — currently, series nodes
        that would be left with no ``rdf:type`` at all.
    """
    counts: Counter = Counter()
    warnings: list[str] = []

    # 1. Retired datatype properties, any subject.
    for pred in _RETIRED_PREDICATES:
        for subj, obj in list(graph.subject_objects(pred)):
            graph.remove((subj, pred, obj))
            counts[pred.split("#")[-1]] += 1

    # 2. TukeyProcessedSeries typing — drop the type, keep the node, but
    #    refuse to leave it untyped.
    for subj in list(graph.subjects(RDF.type, _RETIRED_SERIES_TYPE)):
        other_types = [
            t for t in graph.objects(subj, RDF.type)
            if t != _RETIRED_SERIES_TYPE
        ]
        if not other_types:
            warnings.append(
                f"{subj} is typed ONLY as TukeyProcessedSeries — left "
                f"untouched to avoid creating an untyped node"
            )
            continue
        graph.remove((subj, RDF.type, _RETIRED_SERIES_TYPE))
        counts["TukeyProcessedSeries(type)"] += 1

    # 3. TukeyWindowParams instances plus anything referencing them.
    for subj in list(graph.subjects(RDF.type, _RETIRED_PARAMS_CLASS)):
        for _, pred, obj in list(graph.triples((subj, None, None))):
            graph.remove((subj, pred, obj))
            counts["TukeyWindowParams(triples)"] += 1
        for src, pred in list(graph.subject_predicates(subj)):
            graph.remove((src, pred, subj))
            counts["TukeyWindowParams(links)"] += 1

    return counts, warnings


def process_file(path: Path, apply: bool, backup: bool) -> Counter:
    """Strip one TTL file, reporting what changed.

    Parameters
    ----------
    path : Path
        TTL file to process.
    apply : bool
        Write the result back. When False nothing is written.
    backup : bool
        Keep a ``.bak`` copy before writing. Only meaningful with *apply*.

    Returns
    -------
    Counter
        Removed-triple tally for this file; empty when nothing matched.
    """
    graph = Graph()
    try:
        graph.parse(str(path), format="turtle")
    except Exception as exc:
        logger.error(f"  PARSE FAILED {path.name}: {exc}")
        return Counter()

    before = len(graph)
    counts, warnings = strip_tukey(graph)
    removed = before - len(graph)

    if not counts:
        return counts

    detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    logger.info(f"  {path.name}: -{removed} triples ({detail})")
    for warning in warnings:
        logger.warning(f"    {warning}")

    if apply and removed:
        if backup:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        graph.serialize(destination=str(path), format="turtle")

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strip retired Tukey vocabulary from TTL files.",
    )
    parser.add_argument(
        "--dir", type=Path, default=None,
        help="Root to scan recursively for *.ttl. Defaults to the repo's "
             "tests/fixtures directory.",
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Write changes. Omit for a dry run (the default).",
    )
    parser.add_argument(
        "--backup", action="store_true",
        help="Keep .bak copies of modified files (only with --apply).",
    )
    args = parser.parse_args()

    root = args.dir or (Path(__file__).resolve().parents[2] / "tests" / "fixtures")
    if not root.exists():
        logger.error(f"No such directory: {root}")
        return 1

    if args.apply:
        logger.info(f"APPLYING changes under {root}")
    else:
        logger.info(f"DRY RUN under {root} — no files will be modified.")

    ttl_files = sorted(root.rglob("*.ttl"))
    logger.info(f"Scanning {len(ttl_files)} TTL file(s)\n")

    total: Counter = Counter()
    touched = 0
    for path in ttl_files:
        counts = process_file(path, apply=args.apply, backup=args.backup)
        if counts:
            touched += 1
            total.update(counts)

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"Files scanned : {len(ttl_files)}")
    logger.info(f"Files affected: {touched}")
    if total:
        logger.info("Triples to remove:")
        for key, value in sorted(total.items()):
            logger.info(f"  {key:32s} {value}")
        logger.info(f"  {'TOTAL':32s} {sum(total.values())}")
    else:
        logger.info("No retired Tukey vocabulary found.")
    if not args.apply and total:
        logger.info("")
        logger.info("Run with --apply to write these changes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
