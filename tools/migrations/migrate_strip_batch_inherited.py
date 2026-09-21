"""Strip batch-owned predicates from existing specimen TTLs.

Retroactive migration for the strip-on-export change introduced in
``gui+ontology: route SpecimenBatchID-owned predicates through the
batch link`` (commit ``04e47bc``).  Before that change, batch-linked
specimens duplicated the nine ``dyn:SpecimenBatchID``-owned predicates
on disk.  New saves no longer write them, but existing TTL files still
carry the redundant triples.  This tool removes them in place.

Behaviour
---------
For every ``*_specimen.ttl`` under ``config.SPECIMENS_DIR``:

1. Skip specimens with no ``dyn:hasSpecimenBatchID`` (the link is the
   precondition for the strip -- without it the values have no other
   home).
2. For each of the nine predicates in
   :data:`dynamat.ontology.query.batch_inheritance.BATCH_OWNED_PREDICATE_URIS`
   present on the specimen subject:

   * Compare the specimen's value with the linked batch's value and
     report divergences (information only -- the strip still runs;
     divergences are reconciled by editing the batch, not by keeping
     duplicates on the specimen).
   * Remove the triple from the specimen.
   * If the object is a ``qudt:QuantityValue`` BNode, remove the
     BNode subtree too (numericValue / unit / quantityKind /
     uncertainty / dc:* / prov:*) so the file does not carry an
     orphan node.

3. Rewrite the file (dry-run by default; ``--apply`` writes in place).

Usage
-----
    python tools/migrations/migrate_strip_batch_inherited.py                  # dry-run
    python tools/migrations/migrate_strip_batch_inherited.py --apply          # write in place
    python tools/migrations/migrate_strip_batch_inherited.py --apply --backup # write + .bak
    python tools/migrations/migrate_strip_batch_inherited.py --dir <path>     # custom dir

Idempotent: a second run finds nothing to strip.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Make `dynamat` importable when run as a script.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rdflib import BNode, Graph, Literal, Namespace, URIRef  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402

from dynamat.config import config  # noqa: E402
from dynamat.ontology.query.batch_inheritance import (  # noqa: E402
    BATCH_OWNED_PREDICATE_URIS,
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("migrate_strip_batch_inherited")


def _load_batch_graph(individuals_dir: Path) -> Graph:
    """Parse every catalog individuals TTL into one graph for batch lookups."""
    g = Graph()
    if not individuals_dir.exists():
        return g
    for ttl in individuals_dir.glob("*.ttl"):
        try:
            g.parse(ttl, format="turtle")
        except Exception as e:
            logger.warning(f"Could not parse {ttl.name} for batch lookup: {e}")
    return g


def _value_for_compare(graph: Graph, node: Any) -> Any:
    """Coerce a triple object into a comparable value (BNode -> numeric)."""
    if isinstance(node, Literal):
        return node.toPython()
    if isinstance(node, URIRef):
        return str(node)
    if isinstance(node, BNode):
        # QuantityValue: compare on numericValue + unit.
        num = next(graph.objects(node, QUDT.numericValue), None)
        unit = next(graph.objects(node, QUDT.unit), None)
        if num is not None:
            return (float(num.toPython()), str(unit) if unit else None)
    return None


def _remove_bnode_subtree(graph: Graph, bnode: BNode) -> int:
    """Remove every triple where *bnode* is the subject. Returns count."""
    removed = 0
    for s, p, o in list(graph.triples((bnode, None, None))):
        graph.remove((s, p, o))
        removed += 1
    return removed


def process_specimen_file(
    path: Path,
    batch_graph: Graph,
    apply: bool,
) -> dict[str, Any]:
    """Strip batch-owned predicates from one specimen TTL.

    Returns a dict with per-file stats: stripped predicate counts,
    divergence reports, and whether the file was rewritten.
    """
    g = Graph()
    g.parse(path, format="turtle")

    stripped: list[str] = []
    divergences: list[str] = []
    bnodes_removed = 0

    specimens = list(g.subjects(RDF.type, DYN.Specimen))
    if not specimens:
        return {
            "stripped": stripped,
            "divergences": divergences,
            "bnodes_removed": bnodes_removed,
            "rewritten": False,
            "skipped_reason": "no Specimen subject",
        }

    for specimen in specimens:
        batch = next(g.objects(specimen, DYN.hasSpecimenBatchID), None)
        if batch is None:
            return {
                "stripped": stripped,
                "divergences": divergences,
                "bnodes_removed": bnodes_removed,
                "rewritten": False,
                "skipped_reason": "no hasSpecimenBatchID",
            }

        for pred_uri in BATCH_OWNED_PREDICATE_URIS:
            pred = URIRef(pred_uri)
            local = pred_uri.rsplit("#", 1)[-1]
            specimen_objs = list(g.objects(specimen, pred))
            if not specimen_objs:
                continue

            batch_objs = list(batch_graph.objects(URIRef(str(batch)), pred))

            # Compare full sets so multi-valued predicates
            # (hasManufacturingMethod often has Casting + Machining for
            # A356 specimens) are reported accurately rather than
            # collapsing to first-object compare.
            spec_set = {_value_for_compare(g, o) for o in specimen_objs}
            batch_set = {_value_for_compare(batch_graph, o) for o in batch_objs}

            if not batch_objs:
                divergences.append(
                    f"{local}: specimen={sorted(map(repr, spec_set))}, "
                    f"batch=<missing entirely>"
                )
            elif spec_set != batch_set:
                only_spec = spec_set - batch_set
                only_batch = batch_set - spec_set
                parts = []
                if only_spec:
                    parts.append(
                        f"only_on_specimen={sorted(map(repr, only_spec))}"
                    )
                if only_batch:
                    parts.append(
                        f"only_on_batch={sorted(map(repr, only_batch))}"
                    )
                divergences.append(f"{local}: " + ", ".join(parts))

            for obj in specimen_objs:
                g.remove((specimen, pred, obj))
                stripped.append(local)
                if isinstance(obj, BNode):
                    bnodes_removed += _remove_bnode_subtree(g, obj)

    rewritten = False
    if stripped and apply:
        g.serialize(destination=path, format="turtle")
        rewritten = True

    return {
        "stripped": stripped,
        "divergences": divergences,
        "bnodes_removed": bnodes_removed,
        "rewritten": rewritten,
        "skipped_reason": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write changes in place. Default is dry-run.",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="With --apply, write a .bak alongside each modified file.",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help=(
            "Specimen root directory. Defaults to config.SPECIMENS_DIR. "
            "Each first-level subfolder is expected to hold one specimen."
        ),
    )
    parser.add_argument(
        "--individuals-dir",
        type=Path,
        default=None,
        help=(
            "Catalog individuals directory (where batches live). "
            "Defaults to config.USER_INDIVIDUALS_DIR."
        ),
    )
    args = parser.parse_args()

    specimens_dir = args.dir or config.SPECIMENS_DIR
    individuals_dir = args.individuals_dir or config.USER_INDIVIDUALS_DIR

    if not specimens_dir.exists():
        logger.error(f"Specimen directory not found: {specimens_dir}")
        return 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    logger.info(f"Mode: {mode}")
    logger.info(f"Specimens dir: {specimens_dir}")
    logger.info(f"Individuals dir: {individuals_dir}")

    batch_graph = _load_batch_graph(individuals_dir)
    logger.info(f"Loaded {len(batch_graph)} triples from individuals dir")

    totals = Counter()
    per_predicate = Counter()
    divergence_report: list[tuple[str, list[str]]] = []
    rewritten_files: list[str] = []
    skipped_no_batch: list[str] = []

    for folder in sorted(specimens_dir.iterdir()):
        if not folder.is_dir():
            continue
        for ttl in sorted(folder.glob("*_specimen.ttl")):
            totals["files_scanned"] += 1
            try:
                result = process_specimen_file(ttl, batch_graph, args.apply)
            except Exception as e:
                logger.error(f"{ttl.name}: parse / process error: {e}")
                totals["files_errored"] += 1
                continue

            if result["skipped_reason"] == "no hasSpecimenBatchID":
                skipped_no_batch.append(ttl.name)
                continue

            if not result["stripped"]:
                continue

            totals["files_with_strips"] += 1
            totals["predicates_stripped"] += len(result["stripped"])
            totals["bnodes_removed"] += result["bnodes_removed"]
            for local in result["stripped"]:
                per_predicate[local] += 1

            if result["divergences"]:
                divergence_report.append((ttl.name, result["divergences"]))

            if args.apply:
                if args.backup:
                    shutil.copy2(ttl, ttl.with_suffix(".ttl.bak"))
                # process_specimen_file already serialised when apply=True.
                if result["rewritten"]:
                    rewritten_files.append(ttl.name)

    # ── Report ──────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print(f"  {mode} summary")
    print("=" * 72)
    print(f"  files scanned:        {totals['files_scanned']}")
    print(f"  unlinked (skipped):   {len(skipped_no_batch)}")
    print(f"  files with strips:    {totals['files_with_strips']}")
    print(f"  predicates stripped:  {totals['predicates_stripped']}")
    print(f"  QV BNodes removed:    {totals['bnodes_removed']}")
    if totals["files_errored"]:
        print(f"  ERRORS:               {totals['files_errored']}")

    print()
    print("  per-predicate strip counts:")
    for local, count in sorted(per_predicate.items(), key=lambda kv: -kv[1]):
        print(f"    {local:<32s}{count}")

    if divergence_report:
        print()
        print(f"  Divergences vs batch ({len(divergence_report)} files):")
        for fname, diffs in divergence_report[:10]:
            print(f"    {fname}")
            for d in diffs:
                print(f"      - {d}")
        if len(divergence_report) > 10:
            print(f"    ... and {len(divergence_report) - 10} more files")

    if args.apply and rewritten_files:
        print()
        print(f"  Rewrote {len(rewritten_files)} files in place.")
        if args.backup:
            print(f"  Backups written alongside as *.ttl.bak.")

    if not args.apply and totals["files_with_strips"]:
        print()
        print("  Dry-run only. Re-run with --apply to write changes.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
