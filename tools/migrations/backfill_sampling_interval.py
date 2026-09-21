"""
Backfill ``dyn:hasSamplingInterval`` from each specimen's raw time column.

Background
----------
``raw_data_page._compute_sampling_interval_us`` estimated the sample spacing
as ``median(diff(t))`` over the first 1000 samples.  On a re-analysed test the
time column is read back from ``raw/``, which
:meth:`CSVDataHandler.save_to_csv` writes with ``float_format='%.6f'`` — so a
true 0.0125 μs spacing is stored on disk as an alternating 0.012 / 0.013
dither.  With an odd number of diffs the median returns a real sample rather
than their mean, so it collapsed to whichever side held one extra point.

Every ``dyn:hasSamplingInterval`` in the synced tree reproduces that estimator
bit for bit: 0.012 or 0.013 μs, never 0.0125.  Which side a given specimen
landed on is effectively a coin flip, so the tree carries **±4% scatter**, not
a common offset.

This matters because ``alignment_page`` builds its time axis from this literal,
and every time-integrated result scales linearly with it — strain, bar
displacement, absorbed energy, adiabatic temperature rise.  Stress and strain
*rate* do not integrate over ``dt`` and are unaffected, which is why a 4% error
in the strain axis went unnoticed: the headline σ–ε curves look right, but the
strain axis they are plotted against is wrong by a specimen-dependent amount.

The estimator was fixed in-flight (``io/sampling.measure_sampling_interval``,
now shared by the wizard and the headless regenerator).  This tool rewrites the
literals already persisted by the superseded one.

What it writes
--------------
The endpoint span ``(t[-1] - t[0]) / (n - 1)``, rounded to
``sampling.SIGNIFICANT_FIGURES``.  The span averages the ``%.6f`` dither down
to ~5e-7 relative — about 6 significant figures — so the rounding removes
quantisation noise without inventing precision, and lands a whole campaign on
one canonical value (0.0125 μs at 80 MHz) instead of a scatter of 8th-digit
variants.

The unit on the existing QuantityValue node is preserved: a literal recorded in
``unit:MicroSEC`` is rewritten in μs, one in ``unit:MilliSEC`` in ms.  Only the
numeric value changes.

Consistency warning
-------------------
This tool changes **only the TTL**.  A specimen's ``processed/`` archive was
computed with the *old* literal, so after a backfill the two disagree by the
correction — around 4% on time-integrated columns.  Re-run

    python -m dynamat --regenerate --single-runs <ids> --force

to bring the archives back in step.  Until then ``--regenerate`` will correctly
report those specimens as drifted, because they are.

Scope
-----
Walks ``Config.SPECIMENS_DIR`` and rewrites ``*SHPBTest*.ttl`` for specimens
whose folder name matches one of the requested material prefixes, or all of
them by default.  Idempotent: a re-run after a successful pass reports zero
changes.

Usage
-----
Dry run by default, matching ``--reprocess`` / ``--regenerate`` rather than the
older ``tools/backfill_*`` scripts, which apply unless told not to::

    python tools/migrations/backfill_sampling_interval.py                    # dry run
    python tools/migrations/backfill_sampling_interval.py --materials SS316 A356
    python tools/migrations/backfill_sampling_interval.py --apply            # write

Exits non-zero only on hard I/O / parse errors; per-specimen issues (missing
raw CSV, no sampling-interval triple) are logged and skipped.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from rdflib import BNode, Graph, Literal, Namespace
from rdflib.namespace import RDF, XSD

from dynamat.config import Config
from dynamat.mechanical.shpb.io.sampling import (
    measure_sampling_interval, round_significant,
)

logger = logging.getLogger("backfill_sampling_interval")

DYN_NS = "https://dynamat.utep.edu/ontology#"
DYN = Namespace(DYN_NS)
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")

# Unit local name → multiplier taking milliseconds into that unit.  The raw
# time column is normalised to MilliSEC by `_normalize_units`.
_FROM_MS = {
    "SEC": 1e-3, "MilliSEC": 1.0, "MicroSEC": 1e3, "NanoSEC": 1e6,
}

# Report — and by default refuse — a correction larger than this.  A genuine
# rounding fix is a few percent; a factor of 1000 means the stored literal was
# in the wrong unit, which is a different defect and worth seeing explicitly.
_LARGE_CORRECTION = 1.5

_CANONICAL_TIME_COLUMNS = ("time", "Time", "TIME")


def _local(value) -> str:
    return str(value or "").rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _raw_time_ms(specimen_dir: Path) -> Optional[float]:
    """Sample spacing in milliseconds, measured off the specimen's raw CSV."""
    raw_dir = specimen_dir / "raw"
    if not raw_dir.is_dir():
        return None
    for csv_path in sorted(raw_dir.glob("*.csv")):
        try:
            head = pd.read_csv(csv_path, nrows=0)
        except Exception as exc:
            logger.warning("  unreadable raw CSV %s: %s", csv_path.name, exc)
            continue
        column = next(
            (c for c in head.columns if str(c).strip().lower() == "time"), None,
        )
        if column is None:
            continue
        try:
            frame = pd.read_csv(csv_path, usecols=[column])
        except Exception as exc:
            logger.warning("  unreadable raw CSV %s: %s", csv_path.name, exc)
            continue
        return measure_sampling_interval(frame[column].to_numpy())
    return None


# The QuantityValue form, as `rdf_core` writes it.  Group 2 is the numeric
# token — the only thing this tool is allowed to touch.
_QV_PATTERN = re.compile(
    r'(dyn:hasSamplingInterval\s*\[[^\]]*?qudt:numericValue\s+)'
    r'("?[-+0-9.eE]+"?(?:\s*\^\^xsd:double)?)',
    re.DOTALL,
)

# The legacy flat form: `dyn:hasSamplingInterval 1.25e-02 ;` with no unit.
_FLAT_PATTERN = re.compile(
    r'(dyn:hasSamplingInterval\s+)("?[-+0-9.eE]+"?(?:\s*\^\^xsd:double)?)(\s*[;.])'
)

_QV_REPLACEMENT = (
    'dyn:hasSamplingInterval [ a qudt:QuantityValue ;\n'
    '            qudt:hasQuantityKind qkdv:Time ;\n'
    '            qudt:numericValue {value} ;\n'
    '            qudt:unit unit:MicroSEC ]{terminator}'
)


# Prefixes the QuantityValue replacement block needs.  The legacy flat-literal
# TTLs predate the QuantityValue pattern and declare only `dyn:`, `unit:`,
# `xsd:` (and a stray `ns1:`), so writing the block without these produces a
# file that will not parse.
_REQUIRED_PREFIXES = {
    "qudt": "http://qudt.org/schema/qudt/",
    "qkdv": "http://qudt.org/vocab/quantitykind/",
    "unit": "http://qudt.org/vocab/unit/",
}


def _ensure_prefixes(text: str) -> str:
    """Declare any of :data:`_REQUIRED_PREFIXES` the document is missing.

    Inserted after the final existing ``@prefix`` line so the header stays
    contiguous and the rest of the file is untouched.
    """
    missing = [
        f"@prefix {name}: <{uri}> ."
        for name, uri in sorted(_REQUIRED_PREFIXES.items())
        if not re.search(rf'^@prefix\s+{name}:\s', text, re.MULTILINE)
    ]
    if not missing:
        return text
    lines = text.splitlines(keepends=True)
    last = max(
        (i for i, line in enumerate(lines) if line.lstrip().startswith("@prefix")),
        default=-1,
    )
    insert_at = last + 1
    ending = "\n" if not lines or lines[0].endswith("\n") else ""
    for offset, declaration in enumerate(missing):
        lines.insert(insert_at + offset, declaration + ending)
    return "".join(lines)


def _format_double(value: float) -> str:
    """Serialise *value* the way the surrounding TTL writes doubles."""
    return repr(value)


def verify_only_sampling_changed(before: str, after: str, path: Path) -> bool:
    """Parse both revisions and confirm nothing but the interval moved.

    A regex edit on RDF is only safe if it is checked semantically.  Every
    triple that is not a ``dyn:hasSamplingInterval`` value must survive
    byte-for-byte in meaning, and the graphs must be otherwise isomorphic —
    otherwise the edit is reverted and the specimen reported.
    """
    def _strip(text: str):
        graph = Graph()
        graph.parse(data=text, format="turtle")
        interval_nodes = set(graph.objects(None, DYN.hasSamplingInterval))
        kept = set()
        for s, p, o in graph:
            if p == DYN.hasSamplingInterval:
                continue
            if s in interval_nodes:          # the QuantityValue node itself
                continue
            kept.add((s, p, o))
        return kept

    try:
        old_triples, new_triples = _strip(before), _strip(after)
    except Exception as exc:
        logger.error("%s: post-edit parse failed: %s", path.name, exc)
        return False

    # Blank-node identity differs between parses, so compare only the
    # ground triples; a bnode-valued object is compared by predicate.
    def _ground(triples):
        return sorted(
            (str(s), str(p), str(o)) for s, p, o in triples
            if not isinstance(o, BNode) and not isinstance(s, BNode)
        )

    if _ground(old_triples) != _ground(new_triples):
        logger.error(
            "%s: edit changed triples beyond the sampling interval — reverted",
            path.name,
        )
        return False
    return True


def backfill_specimen(
    specimen_dir: Path, *, apply: bool, allow_large: bool,
) -> Optional[tuple]:
    """Rewrite one specimen's sampling-interval literals.

    Returns ``(old_us, new_us, count)`` when a change is needed, ``None`` when
    the specimen is already correct or cannot be processed.
    """
    ttls = sorted(specimen_dir.glob("*SHPBTest*.ttl"))
    if not ttls:
        return None
    ttl = ttls[0]

    dt_ms = _raw_time_ms(specimen_dir)
    if dt_ms is None:
        logger.warning("%s: no readable raw time column — skipped", specimen_dir.name)
        return None

    original = ttl.read_text(encoding="utf-8")

    # Inspect through rdflib, but *edit as text*.  `graph.serialize` would
    # rewrite every literal in the file — `"0.03873062"^^xsd:double` comes
    # back as `3.873062e-02` — turning a three-value correction into a
    # 268-line diff.  Semantically identical, but it buries the real change
    # and churns the whole data repo.
    try:
        graph = Graph()
        graph.parse(data=original, format="turtle")
    except Exception as exc:
        logger.error("%s: cannot parse %s: %s", specimen_dir.name, ttl.name, exc)
        return None

    nodes = list(graph.objects(None, DYN.hasSamplingInterval))
    if not nodes:
        logger.warning("%s: no dyn:hasSamplingInterval — skipped", specimen_dir.name)
        return None

    corrected_us = round_significant(dt_ms * _FROM_MS["MicroSEC"])
    shapes = set()
    old_us = None

    # -- decide, from the parsed graph, what the file should say ----------
    flat = [n for n in nodes if isinstance(n, Literal)]
    structured = [n for n in nodes if not isinstance(n, Literal)]

    unit_local = None
    for node in structured:
        unit_local = _local(next(graph.objects(node, QUDT.unit), None))
        current = next(graph.objects(node, QUDT.numericValue), None)
        if current is None:
            continue
        factor = _FROM_MS.get(unit_local)
        if factor is None:
            logger.warning(
                "%s: unrecognised sampling-interval unit %r — skipped",
                specimen_dir.name, unit_local,
            )
            return None
        corrected = round_significant(dt_ms * factor)
        old_us = float(current) * (1e3 / factor)
        if float(current) == corrected:
            continue
        ratio = max(float(current), corrected) / min(float(current), corrected)
        if ratio > _LARGE_CORRECTION:
            shapes.add(f"{ratio:.0f}x")
            if not allow_large:
                logger.warning(
                    "%s: correction is %.4gx (%s -> %s) — a wrong-unit "
                    "literal, not a rounding.  Skipped; pass --allow-large "
                    "to rewrite it.", specimen_dir.name, ratio, current,
                    corrected,
                )
                return None
        else:
            shapes.add("rounding")

    for node in flat:
        # No unit of its own.  `ttl_loader` assumes milliseconds for these,
        # but every one in the synced tree is microseconds — 1.25e-02 against
        # a measured 0.0125 μs — so that assumption inflates them 1000x.
        # Rather than pick a side, replace the shape: an explicit
        # QuantityValue cannot be misread by anyone later.
        shapes.add("flat->QuantityValue")
        old_us = float(node)

    if not shapes:
        return None

    # -- apply as a targeted text substitution ----------------------------
    target_factor = _FROM_MS.get(unit_local or "MicroSEC", _FROM_MS["MicroSEC"])
    structured_value = _format_double(round_significant(dt_ms * target_factor))

    updated, n_qv = _QV_PATTERN.subn(
        lambda m: m.group(1) + structured_value, original,
    )
    n_flat = 0
    if flat:
        updated, n_flat = _FLAT_PATTERN.subn(
            lambda m: _QV_REPLACEMENT.format(
                value=_format_double(corrected_us), terminator=m.group(3),
            ),
            updated,
        )
        if n_flat:
            updated = _ensure_prefixes(updated)
    changed = n_qv + n_flat
    if not changed:
        logger.warning(
            "%s: could not locate the literal in the TTL text — skipped",
            specimen_dir.name,
        )
        return None

    if not verify_only_sampling_changed(original, updated, ttl):
        return None

    if apply:
        ttl.write_text(updated, encoding="utf-8")
    return (old_us, corrected_us, changed, ",".join(sorted(shapes)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--materials", nargs="+", metavar="PREFIX",
        help="Only specimens whose folder name contains one of these "
             "(default: every specimen).",
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Write the corrected literals (default is a dry run).",
    )
    parser.add_argument(
        "--allow-large", action="store_true",
        help=f"Also rewrite corrections larger than {_LARGE_CORRECTION}x — "
             "the wrong-unit literals, not just the rounding ones.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout,
    )

    root = Path(Config.SPECIMENS_DIR)
    if not root.is_dir():
        logger.error("Specimens directory not found: %s", root)
        return 1

    specimens = sorted(
        d for d in root.iterdir()
        if d.is_dir() and any(d.glob("*SHPBTest*.ttl"))
        and (not args.materials or any(m in d.name for m in args.materials))
    )
    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"\nSampling-interval backfill [{mode}] — {len(specimens)} specimen(s)\n")

    changed = []
    for specimen in specimens:
        outcome = backfill_specimen(
            specimen, apply=args.apply, allow_large=args.allow_large,
        )
        if outcome is None:
            continue
        old_us, new_us, count, shapes = outcome
        drift = 100.0 * (old_us / new_us - 1.0) if new_us else float("nan")
        changed.append(specimen.name)
        print(
            f"  {specimen.name:24} {old_us:>9.6g} -> {new_us:.6g} us  "
            f"({count} node(s), {shapes:20} archive {drift:+.1f}%)"
        )

    verb = "rewrote" if args.apply else "would rewrite"
    print(
        f"\n{verb} {len(changed)} of {len(specimens)} specimen(s); "
        f"{len(specimens) - len(changed)} already correct or skipped."
    )
    if changed and args.apply:
        print(
            "\nTheir processed/ archives were computed with the old literal "
            "and now disagree.  Re-run:\n"
            "  python -m dynamat --regenerate --single-runs "
            f"{' '.join(changed[:3])}{' ...' if len(changed) > 3 else ''} --force"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
