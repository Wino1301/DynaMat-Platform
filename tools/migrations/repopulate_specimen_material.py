"""Re-attach dyn:hasMaterial to specimens that were over-stripped.

Companion follow-up to ``migrate_strip_batch_inherited.py`` (commit
``e81e301``).  The initial strip migration treated ``dyn:hasMaterial``
as batch-owned and removed it from 110 specimens that link a
``dyn:SpecimenBatchID``.  The design has since been revised:
``dyn:hasMaterial`` lives on the specimen instance, not on the batch.
This tool reads the linked batch's ``dyn:hasMaterial`` and writes it
back onto every specimen that is missing the direct triple.

Behaviour
---------
For every ``*_specimen.ttl`` under ``config.SPECIMENS_DIR``:

1. Skip specimens that already carry a direct ``dyn:hasMaterial``.
2. Skip specimens with no ``dyn:hasSpecimenBatchID`` (no source to
   re-populate from).
3. Look up the batch's ``dyn:hasMaterial`` in the catalog individuals
   graph.  Skip + warn when the batch has no material recorded.
4. Add ``specimen dyn:hasMaterial <batch_material>`` to the specimen
   graph and rewrite the file.

Dry-run by default; ``--apply`` writes in place; ``--backup`` writes
``.ttl.bak`` siblings.  Idempotent: a second run finds nothing to do.

Usage
-----
    python tools/migrations/repopulate_specimen_material.py                  # dry-run
    python tools/migrations/repopulate_specimen_material.py --apply          # write
    python tools/migrations/repopulate_specimen_material.py --apply --backup # + .bak
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rdflib import Graph, Namespace, URIRef  # noqa: E402
from rdflib.namespace import RDF  # noqa: E402

from dynamat.config import config  # noqa: E402

DYN = Namespace("https://dynamat.utep.edu/ontology#")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("repopulate_specimen_material")


def _load_batch_graph(individuals_dir: Path) -> Graph:
    g = Graph()
    if not individuals_dir.exists():
        return g
    for ttl in individuals_dir.glob("*.ttl"):
        try:
            g.parse(ttl, format="turtle")
        except Exception as e:
            logger.warning(f"Could not parse {ttl.name}: {e}")
    return g


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true",
                        help="Write changes in place. Default is dry-run.")
    parser.add_argument("--backup", action="store_true",
                        help="With --apply, write a .bak alongside each modified file.")
    parser.add_argument("--dir", type=Path, default=None,
                        help="Specimen root. Defaults to config.SPECIMENS_DIR.")
    parser.add_argument("--individuals-dir", type=Path, default=None,
                        help="Catalog individuals dir. Defaults to config.USER_INDIVIDUALS_DIR.")
    args = parser.parse_args()

    specimens_dir = args.dir or config.SPECIMENS_DIR
    individuals_dir = args.individuals_dir or config.USER_INDIVIDUALS_DIR

    if not specimens_dir.exists():
        logger.error(f"Specimen directory not found: {specimens_dir}")
        return 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    logger.info(f"Mode: {mode}")
    logger.info(f"Specimens dir: {specimens_dir}")

    batch_graph = _load_batch_graph(individuals_dir)
    logger.info(f"Loaded {len(batch_graph)} triples from individuals dir")

    totals = Counter()
    by_material: Counter[str] = Counter()
    no_batch_material: list[str] = []
    rewritten: list[str] = []

    for folder in sorted(specimens_dir.iterdir()):
        if not folder.is_dir():
            continue
        for ttl in sorted(folder.glob("*_specimen.ttl")):
            totals["files_scanned"] += 1
            g = Graph()
            try:
                g.parse(ttl, format="turtle")
            except Exception as e:
                logger.error(f"{ttl.name}: parse error: {e}")
                totals["files_errored"] += 1
                continue

            modified = False
            for specimen in g.subjects(RDF.type, DYN.Specimen):
                if next(g.objects(specimen, DYN.hasMaterial), None) is not None:
                    totals["already_has_material"] += 1
                    continue

                batch = next(g.objects(specimen, DYN.hasSpecimenBatchID), None)
                if batch is None:
                    totals["no_batch_link"] += 1
                    continue

                material = next(
                    batch_graph.objects(URIRef(str(batch)), DYN.hasMaterial),
                    None,
                )
                if material is None:
                    no_batch_material.append(
                        f"{ttl.name} -> {str(batch).rsplit('#', 1)[-1]}"
                    )
                    continue

                g.add((specimen, DYN.hasMaterial, material))
                modified = True
                totals["material_added"] += 1
                by_material[str(material).rsplit("#", 1)[-1]] += 1

            if modified and args.apply:
                if args.backup:
                    shutil.copy2(ttl, ttl.with_suffix(".ttl.bak"))
                g.serialize(destination=ttl, format="turtle")
                rewritten.append(ttl.name)

    # ── Report ──────────────────────────────────────────────────────
    print()
    print("=" * 72)
    print(f"  {mode} summary")
    print("=" * 72)
    print(f"  files scanned:               {totals['files_scanned']}")
    print(f"  already had hasMaterial:     {totals['already_has_material']}")
    print(f"  no batch link (skipped):     {totals['no_batch_link']}")
    print(f"  material added:              {totals['material_added']}")
    if totals["files_errored"]:
        print(f"  ERRORS:                      {totals['files_errored']}")
    if no_batch_material:
        print(f"  batch has no material (SKIPPED, {len(no_batch_material)}):")
        for entry in no_batch_material[:10]:
            print(f"    {entry}")

    if by_material:
        print()
        print("  by material:")
        for mat, count in by_material.most_common():
            print(f"    {mat:<24s}{count}")

    if args.apply and rewritten:
        print()
        print(f"  Rewrote {len(rewritten)} files in place.")

    if not args.apply and totals["material_added"]:
        print()
        print("  Dry-run only. Re-run with --apply to write changes.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
