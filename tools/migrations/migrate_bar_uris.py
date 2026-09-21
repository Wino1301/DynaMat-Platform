"""Rewrite legacy ``dyn:{Incident,Striker,Transmission}Bar_C350_*`` URIs
to the new canonical-material-code form.

Retroactive migration for the bar catalog editor rollout (2026-05-26).
The four pre-catalog-editor bar individuals used ``_C350_`` as a
casual material abbreviation; the new convention (matching the
PulseShaper precedent) uses the canonical ``hasMaterialCode`` for
``dyn:C350_Maraging`` which is ``SC350``:

    dyn:IncidentBar_C350_8ft_0375in       -> _SC350_8ft_0375in
    dyn:StrikerBar_C350_12in_0375in       -> _SC350_12in_0375in
    dyn:StrikerBar_C350_18in_0375in       -> _SC350_18in_0375in
    dyn:TransmissionBar_C350_6ft_0375in   -> _SC350_6ft_0375in

The three predicates that reference these individuals on SHPB tests
(``dyn:hasIncidentBar``, ``dyn:hasStrikerBar``, ``dyn:hasTransmissionBar``)
appear in ~351 specimen / elastic-test TTLs under
``Config.USER_DATA_DIR``.

Sources of references the tool touches:

* ``user_data/specimens/*/*.ttl``
* ``user_data/shpb_elastic/*/*.ttl``
* ``user_data/individuals/*.ttl`` (idempotent no-op on the new
  ``bar_individuals.ttl``)

The substitution is a pure text replace.  The four legacy local names
do not substring-overlap with any other URI in the namespace, so
byte-level replace is safe; no RDF round-trip needed.

Usage
-----

    # default: dry-run, scans Config.USER_DATA_DIR
    python tools/migrations/migrate_bar_uris.py

    # write the changes
    python tools/migrations/migrate_bar_uris.py --apply

    # write + leave .bak alongside each modified TTL
    python tools/migrations/migrate_bar_uris.py --apply --backup

    # custom scan root
    python tools/migrations/migrate_bar_uris.py --dir /path/to/user_data

Idempotent: a second run finds nothing to substitute and exits clean.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from collections import Counter
from pathlib import Path

# Make ``dynamat`` importable when run as a script.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dynamat.config import config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("migrate_bar_uris")


#: Old local name -> new local name.  Keys are the exact strings that
#: appear in TTL serialisations after the ``dyn:`` prefix.
URI_RENAME: dict[str, str] = {
    "IncidentBar_C350_8ft_0375in": "IncidentBar_SC350_8ft_0375in",
    "TransmissionBar_C350_6ft_0375in": "TransmissionBar_SC350_6ft_0375in",
    "StrikerBar_C350_12in_0375in": "StrikerBar_SC350_12in_0375in",
    "StrikerBar_C350_18in_0375in": "StrikerBar_SC350_18in_0375in",
}


def rewrite_text(text: str) -> tuple[str, Counter]:
    counts: Counter = Counter()
    out = text
    for old, new in URI_RENAME.items():
        n = out.count(old)
        if n:
            out = out.replace(old, new)
            counts[old] += n
    return out, counts


def migrate_file(path: Path, *, apply: bool, backup: bool) -> Counter:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        logger.error("Skipping %s (read failed: %s)", path, exc)
        return Counter()

    new_text, counts = rewrite_text(text)
    if not counts:
        return counts

    logger.info(
        "%s %s -- %d substitutions: %s",
        "APPLY" if apply else "DRY-RUN",
        path,
        sum(counts.values()),
        ", ".join(f"{k}->{URI_RENAME[k]}={v}" for k, v in counts.items()),
    )

    if apply:
        if backup:
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        path.write_text(new_text, encoding="utf-8")

    return counts


def walk_root(root: Path) -> list[Path]:
    if not root.exists():
        logger.warning("Scan root %s does not exist", root)
        return []
    return sorted(root.rglob("*.ttl"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rewrite legacy bar URIs to the canonical-material-code form.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write changes to disk.  Without this flag the tool is a dry-run.",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="When --apply is set, also write a .bak copy of each modified file.",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help=(
            "Override the scan root.  Default: Config.USER_DATA_DIR "
            "(your platform's per-user dynamat data directory)."
        ),
    )
    args = parser.parse_args(argv)

    scan_root = args.dir or Path(str(config.USER_DATA_DIR))
    logger.info("Scan root: %s", scan_root)
    logger.info("Mode: %s", "APPLY (writing)" if args.apply else "DRY-RUN (no writes)")

    paths = walk_root(scan_root)
    logger.info("Found %d .ttl files under the scan root", len(paths))

    files_touched = 0
    total = Counter()
    for path in paths:
        counts = migrate_file(path, apply=args.apply, backup=args.backup)
        if counts:
            files_touched += 1
            total.update(counts)

    logger.info("=" * 60)
    logger.info("Summary")
    logger.info("  Files with substitutions: %d", files_touched)
    for old in URI_RENAME:
        logger.info("  %s -> %s: %d", old, URI_RENAME[old], total.get(old, 0))
    logger.info("  Total substitutions: %d", sum(total.values()))
    if not args.apply and files_touched:
        logger.info("Dry-run complete.  Re-run with --apply to write changes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
