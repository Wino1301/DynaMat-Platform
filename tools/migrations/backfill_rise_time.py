"""Backfill dyn:hasPulseRiseTime on existing SHPB test TTLs.

Walks SPECIMENS_DIR and ELASTIC_DIR for *_SHPBTest.ttl files, reads
``incident_windowed`` and ``time_windowed`` from the processed CSV,
computes rise time (10%-85% of |peak|) on the already-segmented
incident pulse, and writes it back as a ``qudt:QuantityValue`` blank
node in ``unit:MicroSEC`` (SHPB native time scale).

The time axis is taken directly from ``time_windowed`` (converted to
ms via its declared ``hasSeriesUnit``), not reconstructed from
``hasSamplingInterval`` — the latter has a unit-annotation bug in
legacy files.  The script audits every TTL for a mismatch between
the observed CSV dt and the stored sampling interval, logging any
discrepancy as a WARNING so the bug can be fixed separately.

Any pre-existing ``dyn:hasPulseRiseTime`` triple (flat xsd:double or
QV BNode) is removed first so the script is idempotent.

Usage
-----
    python tools/migrations/backfill_rise_time.py                 # process both dirs
    python tools/migrations/backfill_rise_time.py --dry-run       # preview only
    python tools/migrations/backfill_rise_time.py --only-missing  # skip files that
                                                       # already have QV
    python tools/migrations/backfill_rise_time.py --specimens-only
    python tools/migrations/backfill_rise_time.py --elastic-only
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dynamat.config import config  # noqa: E402
from dynamat.ontology.qudt import QUDTConverter, QUDTManager  # noqa: E402

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
UNIT = Namespace("http://qudt.org/vocab/unit/")

_TARGET_TIME_UNIT = str(UNIT.MicroSEC)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(message)s",
)
logger = logging.getLogger("backfill_rise_time")


def _make_converter() -> QUDTConverter:
    """Build a QUDTConverter with a lazily loaded QUDTManager."""
    qm = QUDTManager()
    qm.load()
    return QUDTConverter(qm)


class BackfillError(Exception):
    """Raised when a TTL file cannot be backfilled."""


def _stored_sampling_interval_us(
    g: Graph, converter: QUDTConverter
) -> float | None:
    """Return the stored sampling interval (μs) for audit, or None."""
    for series in g.subjects(RDF.type, DYN.DataSeries):
        col = g.value(series, DYN.hasColumnName)
        if col is None or str(col) != "incident":
            continue
        qv = g.value(series, DYN.hasSamplingInterval)
        if qv is None:
            continue
        value = g.value(qv, QUDT.numericValue)
        unit = g.value(qv, QUDT.unit)
        if value is None or unit is None:
            continue
        try:
            return converter.convert(
                float(value.toPython()), str(unit), _TARGET_TIME_UNIT
            )
        except Exception:
            continue
    return None


def _time_windowed_unit_scale_us(
    g: Graph, converter: QUDTConverter
) -> float:
    """Return a multiplier that converts time_windowed column values → μs."""
    for series in g.subjects(RDF.type, DYN.DataSeries):
        col = g.value(series, DYN.hasColumnName)
        if col is None or str(col) != "time_windowed":
            continue
        unit = g.value(series, DYN.hasSeriesUnit)
        if unit is None:
            continue
        try:
            # Scale = convert(1.0, unit → MicroSEC)
            return converter.convert(1.0, str(unit), _TARGET_TIME_UNIT)
        except Exception as exc:
            raise BackfillError(
                f"unsupported time_windowed unit: {unit} ({exc})"
            )
    raise BackfillError("no time_windowed DataSeries with hasSeriesUnit")


def _find_processed_csv_path(g: Graph, specimen_dir: Path) -> Path:
    """Return absolute path to the processed CSV for this test."""
    for af in g.subjects(RDF.type, DYN.AnalysisFile):
        fmt = g.value(af, DYN.hasFileFormat)
        fp = g.value(af, DYN.hasFilePath)
        if fmt is None or fp is None:
            continue
        if str(fmt) != "csv":
            continue
        rel = str(fp)
        if "processed" in rel.lower():
            return (specimen_dir / rel).resolve()
    raise BackfillError("no processed CSV AnalysisFile found")


def _find_test_node(g: Graph) -> URIRef:
    """Return the SHPBCompression / elastic test subject in the graph."""
    for cls in (DYN.SHPBCompression, DYN.SHPBTensile,
                DYN.SHPBElasticBarToBar, DYN.SHPBTest):
        for subj in g.subjects(RDF.type, cls):
            return subj
    # Fallback: any subject that has a hasPulseShaper property
    for subj in g.subjects(DYN.hasPulseShaper, None):
        return subj
    raise BackfillError("could not locate test subject in graph")


def _compute_rise_time(
    incident: np.ndarray, time: np.ndarray
) -> tuple[float, int, int]:
    """Rise time from 10% to 85% of |peak|, in whatever unit ``time`` uses.

    Returns (t_rise, idx_low, idx_high).
    """
    abs_p = np.abs(incident)
    peak = float(abs_p.max())
    if peak <= 0:
        raise BackfillError("zero pulse amplitude")

    idx_low = int(np.argmax(abs_p >= 0.10 * peak))
    idx_high = int(np.argmax(abs_p >= 0.85 * peak))
    if idx_high <= idx_low or idx_high >= len(time):
        raise BackfillError(
            f"invalid threshold ordering: low={idx_low}, high={idx_high}"
        )

    t_rise = float(time[idx_high] - time[idx_low])
    if t_rise <= 0:
        raise BackfillError("non-positive rise time")
    return t_rise, idx_low, idx_high


def _existing_rise_time_is_qv(g: Graph, test_node: URIRef) -> bool:
    """Return True iff the test already has a QV-format rise time."""
    for obj in g.objects(test_node, DYN.hasPulseRiseTime):
        if isinstance(obj, BNode):
            if g.value(obj, QUDT.numericValue) is not None:
                return True
    return False


def _remove_existing_rise_time(g: Graph, test_node: URIRef) -> int:
    """Strip every hasPulseRiseTime triple (flat or QV) on the test node."""
    removed = 0
    for obj in list(g.objects(test_node, DYN.hasPulseRiseTime)):
        if isinstance(obj, BNode):
            # Remove the full BNode subtree
            for p, o in list(g.predicate_objects(obj)):
                g.remove((obj, p, o))
        g.remove((test_node, DYN.hasPulseRiseTime, obj))
        removed += 1
    return removed


def _write_rise_time_qv(
    g: Graph, test_node: URIRef, t_rise_us: float, dt_us: float
) -> None:
    """Attach a fresh QV BNode in MicroSEC (SHPB-native) to the test node."""
    bn = BNode()
    g.add((test_node, DYN.hasPulseRiseTime, bn))
    g.add((bn, RDF.type, QUDT.QuantityValue))
    g.add((bn, QUDT.numericValue, Literal(t_rise_us, datatype=XSD.double)))
    g.add((bn, QUDT.unit, URIRef(_TARGET_TIME_UNIT)))
    g.add((bn, QUDT.hasQuantityKind, QKDV.Time))
    if dt_us > 0:
        g.add((bn, QUDT.standardUncertainty,
               Literal(dt_us, datatype=XSD.double)))


def process_ttl(
    ttl_path: Path,
    dry_run: bool,
    only_missing: bool,
    converter: QUDTConverter,
) -> dict:
    """Backfill a single TTL file.  Returns a status record."""
    record: dict = {"file": str(ttl_path), "status": "ok"}

    g = Graph()
    g.parse(ttl_path, format="turtle")

    test_node = _find_test_node(g)
    record["test"] = str(test_node)

    if only_missing and _existing_rise_time_is_qv(g, test_node):
        record["status"] = "skipped (already QV)"
        return record

    try:
        time_scale_us = _time_windowed_unit_scale_us(g, converter)
    except BackfillError:
        record["status"] = "skipped (legacy schema: no time_windowed series)"
        return record

    csv_path = _find_processed_csv_path(g, ttl_path.parent)
    if not csv_path.exists():
        raise BackfillError(f"processed CSV missing: {csv_path}")

    try:
        df = pd.read_csv(
            csv_path, usecols=["incident_windowed", "time_windowed"]
        )
    except ValueError as exc:
        # CSV lacks the windowed columns despite the TTL claiming so.
        record["status"] = f"skipped (csv missing windowed cols: {exc})"
        return record
    df = df.dropna(subset=["incident_windowed", "time_windowed"])
    if len(df) < 10:
        raise BackfillError(f"incident_windowed too short ({len(df)})")

    incident = df["incident_windowed"].to_numpy(dtype=float)
    time_us = df["time_windowed"].to_numpy(dtype=float) * time_scale_us

    # Observed dt from the CSV (median of diffs is robust to any gaps).
    dt_us = float(np.median(np.diff(time_us)))
    if dt_us <= 0:
        raise BackfillError(f"non-positive observed dt: {dt_us}")

    # Audit: compare observed CSV dt against the TTL-stored sampling
    # interval.  Mismatches indicate the legacy unit-annotation bug.
    stored_dt_us = _stored_sampling_interval_us(g, converter)
    if stored_dt_us is not None:
        ratio = stored_dt_us / dt_us
        if not (0.99 <= ratio <= 1.01):
            record["unit_mismatch"] = {
                "stored_dt_us": stored_dt_us,
                "observed_dt_us": dt_us,
                "ratio": ratio,
            }
            logger.warning(
                f"[AUDIT] {ttl_path.name}: hasSamplingInterval="
                f"{stored_dt_us:g} us but observed dt="
                f"{dt_us:g} us (ratio {ratio:.3g})"
            )

    t_rise_us, i_lo, i_hi = _compute_rise_time(incident, time_us)
    record.update({
        "rise_time_us": t_rise_us,
        "dt_us": dt_us,
        "idx_low": i_lo,
        "idx_high": i_hi,
        "n_samples": len(incident),
    })

    removed = _remove_existing_rise_time(g, test_node)
    record["removed_existing"] = removed

    _write_rise_time_qv(g, test_node, t_rise_us, dt_us)

    if not dry_run:
        g.serialize(ttl_path, format="turtle")
        record["written"] = True
    else:
        record["written"] = False

    return record


def iter_test_ttls(root: Path) -> list[Path]:
    """Yield every *_SHPBTest.ttl under *root* (recursive)."""
    if not root.exists():
        return []
    return sorted(root.rglob("*_SHPBTest.ttl"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true",
                   help="compute but do not write TTLs")
    p.add_argument("--only-missing", action="store_true",
                   help="skip tests that already have a QV rise time")
    p.add_argument("--specimens-only", action="store_true")
    p.add_argument("--elastic-only", action="store_true")
    args = p.parse_args()

    roots: list[Path] = []
    if not args.elastic_only:
        roots.append(Path(config.SPECIMENS_DIR))
    if not args.specimens_only:
        roots.append(Path(config.ELASTIC_DIR))

    files: list[Path] = []
    for r in roots:
        files.extend(iter_test_ttls(r))

    logger.info(f"Found {len(files)} test TTL(s) across {len(roots)} root(s)")
    if args.dry_run:
        logger.info("DRY RUN — no files will be modified")

    converter = _make_converter()

    n_ok = n_skip = n_err = 0
    for ttl in files:
        try:
            rec = process_ttl(
                ttl, args.dry_run, args.only_missing, converter
            )
        except BackfillError as exc:
            n_err += 1
            logger.error(f"[FAIL] {ttl.name}: {exc}")
            continue
        except Exception as exc:  # unexpected
            n_err += 1
            logger.exception(f"[CRASH] {ttl.name}: {exc}")
            continue

        if rec["status"].startswith("skipped"):
            n_skip += 1
            logger.info(f"[SKIP] {ttl.name}: {rec['status']}")
        else:
            n_ok += 1
            logger.info(
                f"[OK]   {ttl.name}: "
                f"rise_time={rec['rise_time_us']:.3f} us "
                f"(dt={rec['dt_us']:.4f} us, "
                f"removed={rec['removed_existing']}, "
                f"written={rec['written']})"
            )

    logger.info(
        f"Done. ok={n_ok}  skipped={n_skip}  failed={n_err}  total={len(files)}"
    )
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
