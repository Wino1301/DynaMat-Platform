#!/usr/bin/env python
"""
Merge one specimen tree into another, reconciling shared IDs.

Walks two ``specimens/`` trees — a *base* (the canonical tree you keep)
and an *incoming* (e.g. a collaborator's copy that extended the base) —
and reconciles every specimen they share, using the engine in
:mod:`dynamat.sync.reconcile`:

- specimens only in *incoming*           -> copied into *base* (new)
- shared, identical                       -> DEDUPE (skipped; base kept)
- shared, complementary additions         -> UNION (missing files copied)
- shared, conflicting                     -> CONFLICT (reported; only
                                             renamed with --rename-conflicts)

**Dry-run by default** — prints the plan and changes nothing. Pass
``--apply`` to execute. The base tree's existing specimen data is never
overwritten or deleted: UNION only copies files the base lacks, DEDUPE
skips, and a CONFLICT either is reported (default) or the *incoming*
copy is renamed to a free ID and added alongside.

Usage
-----
    python tools/reconcile_user_data.py <base_specimens> <incoming_specimens>
    python tools/reconcile_user_data.py BASE INCOMING --apply
    python tools/reconcile_user_data.py BASE INCOMING --apply --rename-conflicts

Both arguments point at the directory that *contains* the
``DYNML-{code}-{seq}/`` folders (typically ``<data tree>/specimens``).

Caveat — cross-bundle references
--------------------------------
``--rename-conflicts`` rewrites the renamed specimen's own bundle. A
referrer in another tree (e.g. a calibration run that ``prov:used`` one
of its tests) is NOT updated here — and deliberately so: in a two-tree
merge a referrer authored against the *base* tree's specimen of the same
ID must not be redirected to the renamed incoming one. The common merge
(new + dedupe + union) has no such references.

To renumber a specimen *within a single coherent tree* and fix every
cross-bundle referrer (calibration runs, models) at the same time, use
``tools/rename_specimen.py`` instead — that path is unambiguous and
rewrites referrers via :func:`dynamat.sync.reconcile.rewrite_referrers`.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dynamat.sync.reconcile import (  # noqa: E402
    BundleComparison,
    Verdict,
    classify,
    rename_specimen,
    union_into,
)

logger = logging.getLogger("reconcile_user_data")

_ID_RE = re.compile(r"^DYNML-(?P<code>.+)-(?P<seq>\d+)$")


@dataclass
class MergePlan:
    """The reconciliation decision for every specimen across two trees."""

    new: list[str] = field(default_factory=list)          # incoming-only IDs
    dedupe: list[BundleComparison] = field(default_factory=list)
    union: list[BundleComparison] = field(default_factory=list)
    conflict: list[BundleComparison] = field(default_factory=list)


def _specimen_dirs(tree: Path) -> dict[str, Path]:
    """Map specimen-ID → bundle path for every DYNML-* folder in *tree*."""
    out: dict[str, Path] = {}
    if not tree.exists():
        return out
    for child in tree.iterdir():
        if child.is_dir() and _ID_RE.match(child.name):
            out[child.name] = child
    return out


def plan_merge(base_tree: Path, incoming_tree: Path) -> MergePlan:
    """Classify every shared specimen and list incoming-only specimens."""
    base = _specimen_dirs(base_tree)
    incoming = _specimen_dirs(incoming_tree)

    plan = MergePlan()
    for sid in sorted(set(incoming) - set(base)):
        plan.new.append(sid)
    for sid in sorted(set(base) & set(incoming)):
        comparison = classify(base[sid], incoming[sid])
        if comparison.verdict is Verdict.DEDUPE:
            plan.dedupe.append(comparison)
        elif comparison.verdict is Verdict.UNION:
            plan.union.append(comparison)
        else:
            plan.conflict.append(comparison)
    return plan


def _next_free_seq(base_tree: Path, code: str) -> int:
    """Return max existing sequence for *code* across base + 1."""
    pattern = re.compile(rf"^DYNML-{re.escape(code)}-(\d+)$", re.IGNORECASE)
    hi = 0
    for sid in _specimen_dirs(base_tree):
        m = pattern.match(sid)
        if m:
            hi = max(hi, int(m.group(1)))
    return hi + 1


def apply_merge(
    plan: MergePlan,
    base_tree: Path,
    incoming_tree: Path,
    *,
    rename_conflicts: bool = False,
) -> dict[str, int]:
    """
    Execute *plan* against the base tree.

    Copies new specimens, unions complementary files, skips dedupes, and
    — only when ``rename_conflicts`` — renames each conflicting incoming
    bundle to a free ID and adds it. Returns a per-action count summary.
    Never overwrites or deletes existing base data.
    """
    base = _specimen_dirs(base_tree)
    incoming = _specimen_dirs(incoming_tree)
    counts = {"new": 0, "union": 0, "dedupe": len(plan.dedupe), "renamed": 0, "skipped_conflict": 0}

    for sid in plan.new:
        shutil.copytree(incoming[sid], base_tree / sid)
        counts["new"] += 1
        logger.info("copied new specimen %s", sid)

    for comparison in plan.union:
        union_into(base[comparison.specimen_id], incoming[comparison.specimen_id])
        counts["union"] += 1

    for comparison in plan.conflict:
        sid = comparison.specimen_id
        if not rename_conflicts:
            counts["skipped_conflict"] += 1
            logger.warning("CONFLICT left unresolved: %s (%s)", sid, ", ".join(comparison.conflicting_files))
            continue
        code = _ID_RE.match(sid).group("code")
        new_id = f"DYNML-{code}-{_next_free_seq(base_tree, code):04d}"
        # Copy the incoming bundle straight to the free-ID folder (the
        # old-named folder already exists in base — that's the conflict),
        # then rewrite the token in its contents + filenames. The folder
        # is already correctly named, so rename_specimen leaves it put.
        staged = shutil.copytree(incoming[sid], base_tree / new_id)
        rename_specimen(staged, sid, new_id)
        counts["renamed"] += 1
        logger.info("renamed conflicting incoming %s -> %s", sid, new_id)

    return counts


def _format_report(plan: MergePlan) -> str:
    lines = [
        "Reconciliation plan",
        "=" * 50,
        f"  new (incoming-only): {len(plan.new)}",
        f"  dedupe (identical) : {len(plan.dedupe)}",
        f"  union (merge files): {len(plan.union)}",
        f"  CONFLICT           : {len(plan.conflict)}",
        "",
    ]
    if plan.new:
        lines.append("New specimens to copy:")
        lines += [f"  + {sid}" for sid in plan.new]
        lines.append("")
    if plan.union:
        lines.append("Union (complementary files):")
        lines += [f"  ~ {c.summary}" for c in plan.union]
        lines.append("")
    if plan.conflict:
        lines.append("CONFLICTS (need a human / --rename-conflicts):")
        lines += [f"  ! {c.summary}" for c in plan.conflict]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge an incoming specimen tree into a base tree, reconciling shared IDs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("base", type=Path, help="Base specimens/ directory (kept canonical).")
    parser.add_argument("incoming", type=Path, help="Incoming specimens/ directory to merge in.")
    parser.add_argument("--apply", action="store_true", help="Execute the plan (default: dry-run).")
    parser.add_argument(
        "--rename-conflicts", action="store_true",
        help="Auto-rename conflicting incoming specimens to a free ID (see cross-bundle caveat).",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    if not args.base.exists():
        parser.error(f"base tree does not exist: {args.base}")
    if not args.incoming.exists():
        parser.error(f"incoming tree does not exist: {args.incoming}")

    plan = plan_merge(args.base, args.incoming)
    print(_format_report(plan))

    if not args.apply:
        print("Dry run - nothing changed. Re-run with --apply to execute.")
        return 0

    counts = apply_merge(plan, args.base, args.incoming, rename_conflicts=args.rename_conflicts)
    print("Applied:", ", ".join(f"{k}={v}" for k, v in counts.items()))
    if counts["skipped_conflict"]:
        print(
            f"WARNING: {counts['skipped_conflict']} conflict(s) left unresolved — "
            "resolve manually or re-run with --rename-conflicts."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
