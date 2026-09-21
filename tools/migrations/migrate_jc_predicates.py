"""Migrate JC calibration cards/bounds to the gray-zone subproperties.

Renames the two gray-zone Johnson-Cook predicates on calibration
instances so they match the post-split ontology:

    dyn:hasYieldStrength     -> dyn:hasJCYieldStrength   (param A)
    dyn:hasHardeningExponent -> dyn:hasJCHardeningExponent (param n)

ONLY on ``dyn:JCParameterCard`` / ``dyn:JCParameterBounds`` /
``dyn:EnsembleParameterCard`` subjects.  Material individuals keep the
bare parent predicates (``dyn:hasYieldStrength`` / ``dyn:hasHardeningExponent``)
— those are the abstract material properties, and consensus over them
must stay model-agnostic.  B/C/m are unchanged (JC-only, no split).

This is the user_data counterpart of the in-repo ontology/SHACL/writer
migration.  Run it against your data directory (the one the app points
at via ``--set-data-dir``); user_data lives outside the code repo.

Usage
-----
    python tools/migrations/migrate_jc_predicates.py <data_dir> [--dry-run] [--no-backup]

``--dry-run`` reports what would change without writing.  By default each
modified file is backed up to ``<file>.bak`` before rewriting.

Notes
-----
The rewrite is type-aware: a subject is migrated only if the same graph
declares it a card/bounds/ensemble type.  A file that carries one of the
two predicates on an *untyped* subject is reported and skipped (review by
hand) rather than guessed at — this avoids accidentally rewriting a
material's yield strength.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from rdflib import Graph, Namespace, RDF, URIRef

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("migrate_jc_predicates")

DYN = Namespace("https://dynamat.utep.edu/ontology#")

# Subject types whose gray-zone params live on the JC subproperties.
_MIGRATABLE_TYPES = {
    DYN.JCParameterCard,
    DYN.JCParameterBounds,
    DYN.EnsembleParameterCard,
}

# old predicate -> new (gray-zone JC subproperty)
_RENAME = {
    DYN.hasYieldStrength: DYN.hasJCYieldStrength,
    DYN.hasHardeningExponent: DYN.hasJCHardeningExponent,
}


def _is_migratable(graph: Graph, subject: URIRef) -> bool:
    """True if ``subject`` is typed as a card/bounds/ensemble in this graph."""
    return any(t in _MIGRATABLE_TYPES for t in graph.objects(subject, RDF.type))


def migrate_file(path: Path, *, dry_run: bool, backup: bool) -> int:
    """Migrate one TTL file in place; return the number of triples rewritten."""
    g = Graph()
    try:
        g.parse(str(path), format="turtle")
    except Exception as exc:  # noqa: BLE001 — report and skip unparseable files
        logger.warning("skip %s: parse error: %s", path, exc)
        return 0

    rewrites: list[tuple] = []
    skipped_untyped = 0
    for old_pred, new_pred in _RENAME.items():
        for s, _, o in list(g.triples((None, old_pred, None))):
            if _is_migratable(g, s):
                rewrites.append((s, old_pred, new_pred, o))
            else:
                skipped_untyped += 1
                logger.warning(
                    "%s: %s on non-card/bounds subject %s — skipped (review by hand)",
                    path.name, g.qname(old_pred), s,
                )

    if not rewrites:
        return 0

    if not dry_run:
        for s, old_pred, new_pred, o in rewrites:
            g.remove((s, old_pred, o))
            g.add((s, new_pred, o))
        if backup:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        g.serialize(destination=str(path), format="turtle")

    verb = "would rewrite" if dry_run else "rewrote"
    logger.info("%s %d triple(s) in %s", verb, len(rewrites), path)
    if skipped_untyped:
        logger.info("  (%d untyped occurrence(s) skipped)", skipped_untyped)
    return len(rewrites)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Root of the data directory to migrate")
    parser.add_argument("--dry-run", action="store_true", help="Report changes without writing")
    parser.add_argument("--no-backup", action="store_true", help="Do not write .bak files")
    args = parser.parse_args(argv)

    if not args.data_dir.is_dir():
        logger.error("not a directory: %s", args.data_dir)
        return 2

    total = 0
    files = 0
    for ttl in sorted(args.data_dir.rglob("*.ttl")):
        n = migrate_file(ttl, dry_run=args.dry_run, backup=not args.no_backup)
        if n:
            files += 1
            total += n

    logger.info(
        "%s: %d triple(s) across %d file(s)",
        "dry run" if args.dry_run else "done", total, files,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
