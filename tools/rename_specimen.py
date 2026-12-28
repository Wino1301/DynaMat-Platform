#!/usr/bin/env python
"""
Renumber a specimen within a single data tree, fixing cross-bundle referrers.

Renames a ``DYNML-{code}-{seq}`` specimen bundle to a new ID and keeps the
whole tree consistent:

- **inside the bundle** — every URI, literal, filename and folder is
  rewritten via :func:`dynamat.sync.reconcile.rename_specimen`;
- **everywhere else** — every TTL that references one of the specimen's
  tests (most commonly a ``dyn:JCCalibrationActivity`` that rests on
  a ``dyn:SHPBCompression`` test, a manufacturing/FEA model, or a
  catalog consensus value computed from the test) is retargeted via
  :func:`dynamat.sync.reconcile.rewrite_referrers`.  Each file keeps
  every byte but the ID.

After ``--apply`` the renamed bundle and the rewritten records are read
again: one that still names the old ID is listed and the tool exits 1.

This is the operational counterpart to the in-app "contested ID"
re-claim: when the lab book forces a specimen to a different number after
data already references it, run this to move the bundle *and* fix the
calibration runs / models that point at it.

Single-tree operation only
---------------------------
This rewrites **every** reference to the old ID across the searched roots,
which is correct only when they all unambiguously mean this specimen —
i.e. one coherent data tree.  It is **not** a two-tree merge tool; for
merging a collaborator's tree use ``tools/reconcile_user_data.py`` (which
deliberately leaves cross-bundle referrers alone, see its caveat).

**Dry-run by default** — prints the bundle move and the referring files
that would be rewritten, and changes nothing.  Pass ``--apply`` to execute.

Usage
-----
    python tools/rename_specimen.py DYNML-SS316-0009 DYNML-SS316-0099
    python tools/rename_specimen.py OLD NEW --apply
    python tools/rename_specimen.py OLD NEW --data-root D:/dynamat-data/data --apply

With ``--data-root`` the tool operates on that tree's ``specimens/``,
``calibration/``, ``batches/`` and ``individuals/`` subfolders; without it,
it uses the application's configured (and restricted) data roots via
``dynamat.config``.  Both lists come from
:func:`dynamat.sync.reconcile.referrer_roots`.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dynamat.sync.reconcile import (  # noqa: E402
    find_referrers,
    referrer_roots,
    rename_specimen,
    rewrite_referrers,
)

logger = logging.getLogger("rename_specimen")

_ID_RE = re.compile(r"^DYNML-(?P<code>.+)-(?P<seq>\d+)$")


def _resolve_roots(data_root: Path | None) -> tuple[list[Path], Path]:
    """
    Return ``(search_roots, specimens_root)`` for the chosen tree.

    The search roots are :func:`dynamat.sync.reconcile.referrer_roots`:
    with *data_root*, its four sub-roots; otherwise the application's
    configured roots (open + restricted).
    """
    roots = list(referrer_roots(data_root))
    if data_root is not None:
        return roots, data_root / "specimens"
    from dynamat.config import config  # lazy: only when no explicit tree
    return roots, config.specimen_roots()[0]


def _find_bundle(old_id: str, data_root: Path | None) -> Path | None:
    """Locate the specimen bundle folder for *old_id*, or ``None``."""
    if data_root is not None:
        candidate = data_root / "specimens" / old_id
        return candidate if candidate.exists() else None

    from dynamat.config import config

    resolved = config.resolve_specimen_dir(old_id)
    return resolved if resolved.exists() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Renumber a specimen within one data tree and fix cross-bundle referrers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("old_id", help="Existing specimen ID, e.g. DYNML-SS316-0009.")
    parser.add_argument("new_id", help="Target specimen ID, e.g. DYNML-SS316-0099.")
    parser.add_argument(
        "--data-root", type=Path, default=None,
        help="Tree to operate on (its specimens/calibration/batches/individuals). "
             "Default: the application's configured data roots.",
    )
    parser.add_argument("--apply", action="store_true", help="Execute (default: dry-run).")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    for label, value in (("old_id", args.old_id), ("new_id", args.new_id)):
        if not _ID_RE.match(value):
            parser.error(f"{label} '{value}' is not a DYNML-<code>-<seq> ID")
    if args.old_id == args.new_id:
        parser.error("old_id and new_id are identical")

    search_roots, specimens_root = _resolve_roots(args.data_root)
    bundle = _find_bundle(args.old_id, args.data_root)
    if bundle is None:
        parser.error(f"no specimen bundle found for {args.old_id} under {specimens_root}")

    new_bundle = bundle.with_name(args.new_id)
    if new_bundle.exists():
        parser.error(f"target bundle already exists: {new_bundle}")

    referrers = find_referrers(args.old_id, search_roots, skip_dir=bundle)

    print(f"Rename {args.old_id} -> {args.new_id}")
    print(f"  bundle: {bundle}")
    print(f"  -> {new_bundle}")
    print(f"  cross-bundle referrers to rewrite: {len(referrers)}")
    for ttl in referrers:
        print(f"    ~ {ttl}")

    if not args.apply:
        print("\nDry run - nothing changed. Re-run with --apply to execute.")
        return 0

    new_folder = rename_specimen(bundle, args.old_id, args.new_id)
    rewritten = rewrite_referrers(
        args.old_id, args.new_id, search_roots, skip_dir=new_folder, files=referrers,
    )
    print(f"\nApplied: bundle renamed, {len(rewritten)} referrer file(s) rewritten.")
    stale = find_referrers(args.old_id, [new_folder, *rewritten])
    if stale:
        print(f"\n{len(stale)} record(s) still name {args.old_id}:")
        for ttl in stale:
            print(f"    ! {ttl}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
