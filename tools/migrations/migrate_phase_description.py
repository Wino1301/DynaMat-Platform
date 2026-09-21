"""Rename CompositePhaseDescription → PhaseDescription across user_data TTLs.

Migrates user-side TTL files in place to match the 2026-05-22 ontology
refactor that:

  1. Renamed ``dyn:CompositePhaseDescription`` → ``dyn:PhaseDescription``
     (now reused by both composite specimens and lattice designs).
  2. Renamed the matrix/reinforcement phase predicates to neutral
     phase1/phase2 names:

       - ``dyn:hasMatrixMaterial``           → ``dyn:hasPhase1Material``
       - ``dyn:hasReinforcementMaterial``    → ``dyn:hasPhase2Material``
       - ``dyn:hasMatrixVolumeFraction``     → ``dyn:hasPhase1VolumeFraction``
       - ``dyn:hasReinforcementVolumeFraction`` → ``dyn:hasPhase2VolumeFraction``

  3. Renamed the specimen-side selector predicate
     ``dyn:hasCompositePhaseDescription`` → ``dyn:hasPhaseDescription``.

  4. Renamed the 2 catalog individual local names
     ``dyn:CompositePhase_SS316_33_A356_66`` /
     ``dyn:CompositePhase_SS316_66_A356_33`` →
     ``dyn:PhaseDescription_SS316_33_A356_66`` /
     ``dyn:PhaseDescription_SS316_66_A356_33`` (and any other
     ``dyn:CompositePhase_*`` user-defined individuals).

  5. Merged ``dyn:PhasePair`` into ``dyn:PhaseDescription``: renames
     ``dyn:PhasePair`` (class), ``dyn:hasPhasePair`` (property), and
     any inline lattice-design phase-pair URIs ending in ``_PhasePair``
     to their ``_PhaseDescription`` equivalents.

The rewrites are textual — TTL formatting, comments, and prefix
declarations are preserved. Idempotent: running twice produces no
additional changes (the old patterns are gone after the first pass).

Usage
-----
    python tools/migrations/migrate_phase_description.py                    # dry-run
    python tools/migrations/migrate_phase_description.py --apply             # write in place
    python tools/migrations/migrate_phase_description.py --apply --backup    # write + .bak

By default the migration walks ``config.USER_DATA_DIR`` recursively.
Pass ``--dir <path>`` to scope the run to a specific subtree.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

# Make `dynamat` importable when run as a script.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dynamat.config import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("migrate_phase_description")


# Order is significant: rename longer-prefix patterns first so they do
# not get partially consumed by a shorter rule. Within each prefix
# family the items below are non-overlapping but we keep the order
# explicit for auditability.
SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    # Selector predicate (specimen + lattice side).
    ("dyn:hasCompositePhaseDescription", "dyn:hasPhaseDescription"),
    # PhasePair merge — predicate, class, inline-instance suffix.
    ("dyn:hasPhasePair", "dyn:hasPhaseDescription"),
    ("dyn:PhasePair", "dyn:PhaseDescription"),
    ("_PhasePair", "_PhaseDescription"),
    # Phase property names.
    ("dyn:hasMatrixVolumeFraction", "dyn:hasPhase1VolumeFraction"),
    ("dyn:hasReinforcementVolumeFraction", "dyn:hasPhase2VolumeFraction"),
    ("dyn:hasMatrixMaterial", "dyn:hasPhase1Material"),
    ("dyn:hasReinforcementMaterial", "dyn:hasPhase2Material"),
    # Class rename (must come after hasCompositePhaseDescription so the
    # property name is consumed first; safe either way because the
    # property starts with "has").
    ("dyn:CompositePhaseDescription", "dyn:PhaseDescription"),
    # Catalog individual local-name prefix.
    ("dyn:CompositePhase_", "dyn:PhaseDescription_"),
)


def apply_substitutions(text: str) -> tuple[str, dict[str, int]]:
    """
    Apply each rewrite to *text*; return new text plus per-rule hit count.

    Counts are computed via ``str.count`` on the original (pre-rewrite)
    text per rule. Because the substitutions are ordered, downstream
    rules see the already-rewritten text, so a textual hit for a later
    rule cannot include occurrences of an earlier rule's pattern.
    """
    hits: dict[str, int] = {}
    for old, new in SUBSTITUTIONS:
        n = text.count(old)
        if n:
            hits[old] = n
            text = text.replace(old, new)
    return text, hits


def migrate_file(path: Path, *, apply: bool, backup: bool) -> dict[str, int]:
    """
    Migrate a single TTL file. Return hit counts (empty if unchanged).

    When ``apply`` is False the file is left untouched; the function
    still reports what *would* change. When ``apply`` is True the file
    is overwritten in place; ``backup`` toggles writing a sibling
    ``.bak`` copy.
    """
    original = path.read_text(encoding="utf-8")
    rewritten, hits = apply_substitutions(original)
    if not hits:
        return {}

    if apply:
        if backup:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        path.write_text(rewritten, encoding="utf-8")
        logger.info("Rewrote %s (%d patterns)", path, sum(hits.values()))
    else:
        logger.info("Would rewrite %s (%d patterns)", path, sum(hits.values()))
    return hits


def walk_ttls(root: Path):
    """Yield every ``*.ttl`` file under *root* (sorted for stable output)."""
    yield from sorted(root.rglob("*.ttl"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite CompositePhaseDescription / matrix / reinforcement / "
            "PhasePair URIs to their PhaseDescription / phase1 / phase2 "
            "replacements across user_data TTL files."
        )
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Write changes in place (default: dry-run).",
    )
    parser.add_argument(
        "--backup", action="store_true",
        help="When --apply is set, also write a .bak copy alongside each file.",
    )
    parser.add_argument(
        "--dir", type=Path, default=None,
        help="Root directory to walk (default: config.USER_DATA_DIR).",
    )
    args = parser.parse_args(argv)

    root = args.dir or config.USER_DATA_DIR
    if not root.exists():
        logger.error("Root directory does not exist: %s", root)
        return 1

    mode = "APPLY" if args.apply else "DRY-RUN"
    logger.info("Migration %s — walking %s", mode, root)

    totals: dict[str, int] = {}
    files_touched = 0
    for ttl in walk_ttls(root):
        hits = migrate_file(ttl, apply=args.apply, backup=args.backup)
        if hits:
            files_touched += 1
            for k, v in hits.items():
                totals[k] = totals.get(k, 0) + v

    logger.info("---- Summary ----")
    logger.info("Files touched: %d", files_touched)
    for old, _new in SUBSTITUTIONS:
        if old in totals:
            logger.info("  %-44s %d", old, totals[old])
    if not args.apply and files_touched:
        logger.info("Re-run with --apply to write changes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
