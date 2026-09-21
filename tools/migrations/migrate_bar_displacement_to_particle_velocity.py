"""Migrate bar_displacement → particle_velocity + compute real bar_displacement.

This script updates existing SHPB test data to reflect the corrected naming:
  - bar_displacement_1w/3w → particle_velocity_1w/3w (c × ε, was misnamed)
  - NEW bar_displacement_1w/3w = c × ∫ε dt  (proper time integration)

Affected files per specimen:
  - processed/*.csv  — rename columns, add new displacement columns
  - processed/*.parquet — same
  - *SHPBTest*.ttl — rename DataSeries URIs, add new series, update hasDataSeries links

Usage:
    python tools/migrations/migrate_bar_displacement_to_particle_velocity.py [--dry-run]

The script reads hasPulseSpeed from each test TTL to get the bar wave speed,
and computes dt from the time_windowed column in the CSV.
"""

import argparse
import logging
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from rdflib import Graph, Namespace, URIRef, Literal, BNode
from rdflib.namespace import RDF, XSD

# Resolve paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dynamat.config import config

DYN_NS = "https://dynamat.utep.edu/ontology#"
DYN = Namespace(DYN_NS)
QUDT = Namespace("http://qudt.org/schema/qudt/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
UNIT = Namespace("http://qudt.org/vocab/unit/")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Target specimen prefixes
TARGET_PREFIXES = ("DYNML-A356-", "DYNML-SS316-")


def find_test_ttl(specimen_dir: Path) -> Path | None:
    """Find the SHPBTest or elastic test TTL file in a specimen directory."""
    # Specimen tests
    candidates = list(specimen_dir.glob("*SHPBTest*.ttl"))
    if candidates:
        return candidates[0]
    # Elastic tests (ELASTIC_SHPB_*.ttl)
    candidates = list(specimen_dir.glob("ELASTIC_SHPB_*.ttl"))
    return candidates[0] if candidates else None


def extract_wave_speed(ttl_path: Path) -> float | None:
    """Extract hasPulseSpeed numeric value (m/s) from test TTL."""
    g = Graph()
    g.parse(ttl_path, format="turtle")

    for s in g.subjects(RDF.type, DYN.SHPBCompression):
        for bnode in g.objects(s, DYN.hasPulseSpeed):
            val = g.value(bnode, QUDT.numericValue)
            if val is not None:
                return float(val)
    return None


def migrate_csv(csv_path: Path, wave_speed: float, dry_run: bool) -> bool:
    """Rename columns and add real displacement to CSV."""
    df = pd.read_csv(csv_path)

    if "bar_displacement_1w" not in df.columns:
        logger.info(f"  CSV already migrated: {csv_path.name}")
        return False

    # Get dt from time column
    time_col = df["time_windowed"].values
    dt = time_col[1] - time_col[0] if len(time_col) > 1 else 1e-6
    # time_windowed is in ms, wave_speed is in m/s → convert dt to seconds
    dt_s = dt * 1e-3

    # Current bar_displacement columns are actually particle velocity (c × ε)
    # Rename them — only rename columns that exist
    rename_map = {}
    if "bar_displacement_1w" in df.columns:
        rename_map["bar_displacement_1w"] = "particle_velocity_1w"
    if "bar_displacement_3w" in df.columns:
        rename_map["bar_displacement_3w"] = "particle_velocity_3w"
    df = df.rename(columns=rename_map)

    # Compute real displacement via time integration
    # particle_velocity = c × ε (m/s), so displacement = ∫v dt (m)
    # Convert to mm for storage (series unit = unit:MilliM)
    cols = list(df.columns)

    if "particle_velocity_1w" in df.columns:
        pv_1w = df["particle_velocity_1w"].values
        disp_1w_m = cumulative_trapezoid(pv_1w, dx=dt_s, initial=0)
        df["bar_displacement_1w"] = np.abs(disp_1w_m) * 1e3
        # Reorder: bar_displacement right after particle_velocity
        cols = list(df.columns)
        pv1_idx = cols.index("particle_velocity_1w")
        cols.remove("bar_displacement_1w")
        cols.insert(pv1_idx + 1, "bar_displacement_1w")

    if "particle_velocity_3w" in df.columns:
        pv_3w = df["particle_velocity_3w"].values
        disp_3w_m = cumulative_trapezoid(pv_3w, dx=dt_s, initial=0)
        df["bar_displacement_3w"] = np.abs(disp_3w_m) * 1e3
        cols = list(df.columns)
        pv3_idx = cols.index("particle_velocity_3w")
        cols.remove("bar_displacement_3w")
        cols.insert(pv3_idx + 1, "bar_displacement_3w")

    df = df[cols]

    if dry_run:
        logger.info(f"  [DRY RUN] Would update CSV: {csv_path.name}")
        logger.info(f"    Columns: {', '.join(cols[:10])}...")
        return True

    # Backup original
    backup = csv_path.with_suffix(".csv.bak")
    if not backup.exists():
        shutil.copy2(csv_path, backup)

    df.to_csv(csv_path, index=False, float_format="%.6e")
    logger.info(f"  Updated CSV: {csv_path.name}")
    return True


def migrate_parquet(parquet_path: Path, csv_path: Path, dry_run: bool) -> bool:
    """Regenerate parquet from the already-migrated CSV."""
    if not parquet_path.exists():
        return False

    if dry_run:
        logger.info(f"  [DRY RUN] Would regenerate parquet: {parquet_path.name}")
        return True

    # Backup original
    backup = parquet_path.with_suffix(".parquet.bak")
    if not backup.exists():
        shutil.copy2(parquet_path, backup)

    df = pd.read_csv(csv_path)
    try:
        df.to_parquet(
            parquet_path,
            engine="pyarrow",
            compression="snappy",
            row_group_size=10000,
            index=False,
        )
        logger.info(f"  Updated parquet: {parquet_path.name}")
        return True
    except ImportError:
        logger.warning("  pyarrow not installed — skipping parquet update")
        return False


def migrate_ttl(ttl_path: Path, dry_run: bool) -> bool:
    """Update TTL: rename bar_displacement series → particle_velocity, add new bar_displacement series."""
    content = ttl_path.read_text(encoding="utf-8")

    if "particle_velocity_1w" in content:
        logger.info(f"  TTL already migrated: {ttl_path.name}")
        return False

    if "bar_displacement_1w" not in content:
        logger.info(f"  No bar_displacement series in TTL: {ttl_path.name}")
        return False

    original_content = content

    # Step 1: For each bar_displacement DataSeries block, create a particle_velocity
    # clone AND update the original to be the real displacement.
    #
    # Strategy: use RDFlib to parse, transform, and serialize.
    g = Graph()
    g.parse(ttl_path, format="turtle")

    # Find the test instance
    test_uri = None
    for s in g.subjects(RDF.type, DYN.SHPBCompression):
        test_uri = s
        break

    if test_uri is None:
        logger.warning(f"  No SHPBCompression instance found in {ttl_path.name}")
        return False

    changes_made = False

    for suffix in ("1w", "3w"):
        old_col = f"bar_displacement_{suffix}"
        new_col = f"particle_velocity_{suffix}"

        # Find the existing bar_displacement series URI
        bd_uri = None
        for s in g.subjects(RDF.type, DYN.DataSeries):
            col_name = g.value(s, DYN.hasColumnName)
            if col_name is not None and str(col_name) == old_col:
                bd_uri = s
                break

        if bd_uri is None:
            continue

        # Construct the particle_velocity URI from the bar_displacement URI
        bd_uri_str = str(bd_uri)
        pv_uri_str = bd_uri_str.replace(f"bar_displacement_{suffix}", f"particle_velocity_{suffix}")
        pv_uri = URIRef(pv_uri_str)

        # Clone all triples from bar_displacement → particle_velocity
        for p, o in list(g.predicate_objects(bd_uri)):
            new_o = o
            # Update series-specific metadata
            if p == DYN.hasColumnName:
                new_o = Literal(new_col, datatype=XSD.string)
            elif p == DYN.hasSeriesType:
                new_o = DYN.ParticleVelocity
            elif p == DYN.hasQuantityKind:
                new_o = QKDV.Velocity
            elif p == DYN.hasSeriesUnit:
                new_o = UNIT["M-PER-SEC"]
            elif p == DYN.hasLegendName:
                old_legend = str(o)
                new_o = Literal(
                    old_legend.replace("Bar Displacement", "Particle Velocity"),
                    datatype=XSD.string,
                )
            g.add((pv_uri, p, new_o))

        # Update the original bar_displacement to reflect the real displacement
        # (BarDisplacement series type + Length quantity kind + MilliM unit stay the same)
        # Just update the legend
        for o in list(g.objects(bd_uri, DYN.hasLegendName)):
            g.remove((bd_uri, DYN.hasLegendName, o))
        analysis = "1-wave" if suffix == "1w" else "3-wave"
        g.add((bd_uri, DYN.hasLegendName, Literal(
            f"Bar Displacement ({analysis})", datatype=XSD.string
        )))

        # Update column index: particle_velocity keeps the old index,
        # bar_displacement gets a new higher index
        old_idx = g.value(bd_uri, DYN.hasColumnIndex)
        if old_idx is not None:
            old_idx_val = int(old_idx)
            # particle_velocity takes the old position
            g.add((pv_uri, DYN.hasColumnIndex, Literal(old_idx_val)))
            # Remove the cloned hasColumnIndex if it was set
            for o in list(g.objects(pv_uri, DYN.hasColumnIndex)):
                if o != Literal(old_idx_val):
                    g.remove((pv_uri, DYN.hasColumnIndex, o))
            # bar_displacement moves to old_idx + 1
            g.remove((bd_uri, DYN.hasColumnIndex, old_idx))
            g.add((bd_uri, DYN.hasColumnIndex, Literal(old_idx_val + 1)))

        # Link test → new particle_velocity DataSeries
        g.add((test_uri, DYN.hasDataSeries, pv_uri))

        changes_made = True

    if not changes_made:
        return False

    if dry_run:
        logger.info(f"  [DRY RUN] Would update TTL: {ttl_path.name}")
        return True

    # Backup original
    backup = ttl_path.with_suffix(".ttl.bak")
    if not backup.exists():
        shutil.copy2(ttl_path, backup)

    # Serialize
    g.serialize(destination=str(ttl_path), format="turtle")
    logger.info(f"  Updated TTL: {ttl_path.name}")
    return True


def process_specimen(specimen_dir: Path, dry_run: bool) -> bool:
    """Process a single specimen directory."""
    name = specimen_dir.name
    logger.info(f"Processing {name}...")

    ttl_path = find_test_ttl(specimen_dir)
    if ttl_path is None:
        logger.info(f"  No test TTL found, skipping")
        return False

    # Get wave speed for displacement integration
    wave_speed = extract_wave_speed(ttl_path)
    if wave_speed is None:
        logger.warning(f"  Could not extract wave speed from TTL, skipping")
        return False
    logger.info(f"  Wave speed: {wave_speed:.3f} m/s")

    # Migrate CSV
    processed_dir = specimen_dir / "processed"
    csv_files = list(processed_dir.glob("*_processed.csv")) if processed_dir.exists() else []
    csv_updated = False
    for csv_path in csv_files:
        csv_updated = migrate_csv(csv_path, wave_speed, dry_run) or csv_updated

    # Migrate parquet (regenerate from updated CSV)
    if csv_updated:
        for csv_path in csv_files:
            parquet_path = csv_path.with_suffix(".parquet")
            migrate_parquet(parquet_path, csv_path, dry_run)

    # Migrate TTL
    migrate_ttl(ttl_path, dry_run)

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Migrate bar_displacement → particle_velocity + real displacement"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview changes without modifying files"
    )
    parser.add_argument(
        "--specimens-dir", type=Path, default=config.SPECIMENS_DIR,
        help=f"Specimens directory (default: {config.SPECIMENS_DIR})"
    )
    parser.add_argument(
        "--elastic-dir", type=Path, default=config.ELASTIC_DIR,
        help=f"Elastic tests directory (default: {config.ELASTIC_DIR})"
    )
    args = parser.parse_args()

    if args.dry_run:
        logger.info("=== DRY RUN MODE — no files will be modified ===\n")

    # Process A356 and SS316 specimens
    processed = 0
    skipped = 0

    if args.specimens_dir.exists():
        for specimen_dir in sorted(args.specimens_dir.iterdir()):
            if not specimen_dir.is_dir():
                continue
            if not any(specimen_dir.name.startswith(p) for p in TARGET_PREFIXES):
                continue
            if process_specimen(specimen_dir, args.dry_run):
                processed += 1
            else:
                skipped += 1

    # Also process elastic tests
    if args.elastic_dir.exists():
        for elastic_dir in sorted(args.elastic_dir.iterdir()):
            if not elastic_dir.is_dir():
                continue
            if process_specimen(elastic_dir, args.dry_run):
                processed += 1
            else:
                skipped += 1

    logger.info(f"\nDone. Processed: {processed}, Skipped: {skipped}")
    if args.dry_run:
        logger.info("Re-run without --dry-run to apply changes.")


if __name__ == "__main__":
    main()
