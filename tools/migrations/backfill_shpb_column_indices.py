"""
Backfill ``dyn:hasColumnIndex`` on SHPB DataSeries to match actual CSV positions.

Background
----------
Through commit 4d67fa0, ``results_graph_builder.build_series_graph`` computed
``csv_col_lookup`` with ``enumerate(results.items())`` *before* filtering scalar
uncertainty channels via ``hasattr(v, '__len__')``.  ``enumerate`` advanced past
the filtered scalars, so every array entry past the first scalar received an
off-by-N column index in the TTL even though the matching ``_processed.csv``
header packed the same arrays contiguously.

The writer was fixed in-flight; this tool rewrites the stale indices on existing
specimen TTLs by re-reading each ``_processed.csv`` header and mapping
``dyn:hasColumnName`` → actual CSV position.

Scope
-----
Walks ``Config.SPECIMENS_DIR`` and rewrites ``*_SHPBTest.ttl`` for specimens whose
folder name matches one of the requested material prefixes
(``--materials SS316 A356 AL6061T6``).  Raw-signal DataSeries are left alone —
their indices come from ``raw_df.columns.index(col_name)`` in
``raw_data_page.py`` and were never affected by the bug.

The tool is idempotent: a re-run after the writer fix produces zero changes.

Usage
-----
    python tools/migrations/backfill_shpb_column_indices.py --materials SS316 A356 AL6061T6
    python tools/migrations/backfill_shpb_column_indices.py --dry-run

Exits non-zero only on hard I/O / parse errors; per-specimen issues
(missing CSV, missing ColumnName triple) are logged and skipped.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

from dynamat.config import config
from dynamat.gui.parsers import rdf_core
from dynamat.ontology import NamespaceManager


logger = logging.getLogger("backfill_shpb_column_indices")

DEFAULT_MATERIALS = ("SS316", "A356", "AL6061T6")


def _processed_csv_path(specimen_dir: Path) -> Path | None:
    """Return the lone ``*_processed.csv`` under ``processed/`` or ``None``."""
    processed_dir = specimen_dir / "processed"
    if not processed_dir.is_dir():
        return None
    matches = sorted(processed_dir.glob("*_processed.csv"))
    if not matches:
        return None
    if len(matches) > 1:
        logger.warning(
            "%s: multiple processed CSVs found, using %s",
            specimen_dir.name, matches[0].name,
        )
    return matches[0]


def _shpb_ttl_path(specimen_dir: Path) -> Path | None:
    """Return the SHPBTest TTL under the specimen folder, or ``None``."""
    matches = sorted(specimen_dir.glob("*_SHPBTest.ttl"))
    if not matches:
        return None
    if len(matches) > 1:
        logger.warning(
            "%s: multiple SHPBTest TTLs found, using %s",
            specimen_dir.name, matches[0].name,
        )
    return matches[0]


def _processed_file_node(g: Graph, dyn) -> URIRef | None:
    """Find the AnalysisFile whose hasFilePath points at the processed CSV."""
    for s, _, o in g.triples((None, dyn.hasFilePath, None)):
        path = str(o)
        if path.endswith("_processed.csv") or "processed/" in path and path.endswith(".csv"):
            return s if isinstance(s, URIRef) else None
    return None


def _rewrite_specimen(
    ttl_path: Path,
    csv_path: Path,
    ns: NamespaceManager,
    dry_run: bool,
) -> tuple[int, int]:
    """
    Rewrite one specimen's TTL.

    Returns
    -------
    (fixed_count, total_processed_series)
    """
    dyn = ns.DYN

    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    name_to_idx = {name: idx for idx, name in enumerate(header)}

    g = Graph()
    g.parse(ttl_path, format="turtle")
    rdf_core.setup_namespaces(g, ns)

    processed_csv_node = _processed_file_node(g, dyn)
    if processed_csv_node is None:
        logger.warning("%s: no processed-CSV AnalysisFile found, skipping",
                       ttl_path.name)
        return (0, 0)

    series_with_csv = {
        s for s, _, _ in g.triples((None, dyn.hasDataFile, processed_csv_node))
    }

    fixed = 0
    total = 0
    for series in series_with_csv:
        col_name_lit = g.value(series, dyn.hasColumnName)
        if col_name_lit is None:
            continue
        col_name = str(col_name_lit)
        target_idx = name_to_idx.get(col_name)
        if target_idx is None:
            logger.warning(
                "%s: series %s has hasColumnName=%r but CSV header has no such column",
                ttl_path.name, series.n3(g.namespace_manager), col_name,
            )
            continue
        total += 1

        current_lit = g.value(series, dyn.hasColumnIndex)
        current_idx = int(current_lit) if current_lit is not None else None
        if current_idx == target_idx:
            continue

        g.remove((series, dyn.hasColumnIndex, None))
        g.add((
            series,
            dyn.hasColumnIndex,
            Literal(target_idx, datatype=XSD.integer),
        ))
        fixed += 1
        logger.debug(
            "%s: %s  hasColumnIndex %s -> %s  (col %s)",
            ttl_path.name, series.n3(g.namespace_manager),
            current_idx, target_idx, col_name,
        )

    if fixed and not dry_run:
        g.serialize(destination=str(ttl_path), format="turtle")
    return (fixed, total)


def _iter_targets(materials: tuple[str, ...]) -> list[Path]:
    specimens_dir = Path(config.SPECIMENS_DIR)
    if not specimens_dir.is_dir():
        raise FileNotFoundError(f"SPECIMENS_DIR not found: {specimens_dir}")
    prefixes = tuple(f"DYNML-{m}-" for m in materials)
    return sorted(
        d for d in specimens_dir.iterdir()
        if d.is_dir() and d.name.startswith(prefixes)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--materials",
        nargs="+",
        default=list(DEFAULT_MATERIALS),
        help="Material codes (folder prefixes after DYNML-).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report changes without rewriting any TTL.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="DEBUG-level logging (one line per fixed triple).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        format="%(levelname)s  %(message)s",
        level=logging.DEBUG if args.verbose else logging.INFO,
    )

    materials = tuple(m.upper() for m in args.materials)
    ns = NamespaceManager()

    specimen_dirs = _iter_targets(materials)
    if not specimen_dirs:
        logger.error("No specimen folders found for materials %s", materials)
        return 1

    logger.info("Scanning %d specimens (materials=%s, dry_run=%s)",
                len(specimen_dirs), ",".join(materials), args.dry_run)

    total_fixed = 0
    total_specs = 0
    total_series = 0
    skipped = []
    per_material: dict[str, list[int]] = {m: [0, 0] for m in materials}

    for d in specimen_dirs:
        ttl = _shpb_ttl_path(d)
        csv = _processed_csv_path(d)
        if ttl is None or csv is None:
            skipped.append((d.name, "missing ttl" if ttl is None else "missing csv"))
            continue
        try:
            fixed, total = _rewrite_specimen(ttl, csv, ns, args.dry_run)
        except Exception:
            logger.exception("%s: rewrite failed", d.name)
            skipped.append((d.name, "exception"))
            continue
        total_specs += 1
        total_fixed += fixed
        total_series += total
        for m in materials:
            if d.name.startswith(f"DYNML-{m}-"):
                per_material[m][0] += fixed
                per_material[m][1] += 1
                break
        if fixed:
            logger.info("  %s  fixed=%d / %d processed-series",
                        d.name, fixed, total)

    logger.info("-" * 60)
    for m, (f, n) in per_material.items():
        logger.info("%-10s  specimens=%d  triples_fixed=%d", m, n, f)
    logger.info("TOTAL       specimens=%d  triples_fixed=%d  triples_checked=%d",
                total_specs, total_fixed, total_series)
    if skipped:
        logger.warning("Skipped %d specimens:", len(skipped))
        for name, reason in skipped:
            logger.warning("  %s  (%s)", name, reason)
    if args.dry_run:
        logger.info("(dry-run — no files written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
