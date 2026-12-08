"""Replace a PINN run's collocation ratio by its on-trajectory point count.

Until 2026-12-08 a PINN calibration set its on-trajectory collocation
points as a ratio of each test's record length
(``dyn:hasCollocationRatio``, ``TrainingConfig.collocation_ratio``), so
the total grew with the number of tests.  It is now one total for the
campaign, split evenly across its tests (``dyn:hasOnTrajectoryNPoints``,
``TrainingConfig.on_trajectory_n_points``).  The ratio no longer exists in
the ontology or in the code, and nothing converts it on load: a run saved
before the change has to be migrated once.

When to run
-----------
Once, on a data tree holding PINN runs saved before 2026-12-08.  Run it on
a clean data repository so the rewrite lands as its own commit there.

What it changes
---------------
Per run folder (the folder of a ``*calibration_activity.ttl``):

* **Activity TTL** — ``dyn:hasCollocationRatio <ratio>`` becomes
  ``dyn:hasOnTrajectoryNPoints <count>``: a text edit of that one
  predicate-object pair, every other byte kept.
* **checkpoint_final.pt** — the same change in its ``config`` dict, which
  "Continue" builds the trainer from.  The settings in
  ``_RETIRED_SETTINGS``, removed from ``TrainingConfig`` on 2026-08-05,
  are dropped when they were inactive; they made "Continue" fail.  The
  other checkpoints of a run are left alone: nothing reads their config.

The count is what the run drew: ``sum(max(1, int(ratio * n_points)))`` over
the tests its training card lists as included.  With equal record lengths
the even split gives every test that same number, so the migrated setting
draws the same points from the same seed.

Invariants
----------
A run is written only when all of these hold; otherwise it is reported,
left untouched, and the run exits 1:

* The card's included tests are the activity's ``prov:used`` tests, and
  their record lengths are equal.
* The re-parsed TTL differs from the old one by that one triple.
* The checkpoint carries the same ratio as the TTL, and the rewritten
  checkpoint, read back, equals the old one in everything else.

Idempotent: a second run finds no targets.

Usage
-----
    # dry run over Config.CALIBRATION_DIR and Config.RESTRICTED_CALIBRATION_DIR
    python tools/migrations/migrate_collocation_ratio_to_count.py

    # write the changes
    python tools/migrations/migrate_collocation_ratio_to_count.py --apply

    # another tree (repeatable; replaces the two default roots)
    python tools/migrations/migrate_collocation_ratio_to_count.py --dir <calibration tree>
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdflib import Graph, Literal, Namespace
from rdflib.compare import isomorphic
from rdflib.namespace import XSD

# Make ``dynamat`` importable when run as a script.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dynamat.config import config  # noqa: E402

logger = logging.getLogger("migrate_collocation_ratio_to_count")

# Names frozen at the time of the migration; a later rename must not change
# what this historical script matches.
_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_PROV = Namespace("http://www.w3.org/ns/prov#")
_OLD, _NEW = _DYN.hasCollocationRatio, _DYN.hasOnTrajectoryNPoints
_OLD_FIELD, _NEW_FIELD = "collocation_ratio", "on_trajectory_n_points"

# TrainingConfig fields removed on 2026-08-05, with the value that meant "off".
_RETIRED_SETTINGS = {"lambda_temp_flat": 0.0, "temp_freeze_epochs": 0}

# The pair as rdflib writes it: prefixed predicate, bare numeric literal.
_PAIR_RE = re.compile(r"\bdyn:hasCollocationRatio\s+[-+.\deE]+(?=\s)")


@dataclass
class RunResult:
    """Outcome of planning (and optionally applying) one run folder.

    Attributes
    ----------
    ttl : Path
        The run's activity TTL.
    ratio : float or None
        The stored ratio; None when the run holds none.
    n_tests, count : int
        Tests the run trained on, and the point total it drew.
    checkpoint : Path or None
        The ``checkpoint_final.pt`` to rewrite, when the run has one.
    dropped : list of str
        Retired settings dropped from the checkpoint's config.
    new_files : dict of Path to bytes
        Rewritten content; empty when a check failed.
    problems : list of str
        Reasons the run was not (or would not be) written.
    written : bool
        True once ``--apply`` replaced the run's files.
    """

    ttl: Path
    ratio: float | None = None
    n_tests: int = 0
    count: int = 0
    checkpoint: Path | None = None
    dropped: list[str] = field(default_factory=list)
    new_files: dict[Path, bytes] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    written: bool = False


def same(a: Any, b: Any) -> bool:
    """Whether two checkpoint values are equal, tensors and NaN included."""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and (
            a.numpy().tobytes() == b.numpy().tobytes()
        )
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b or (a != a and b != b)


def _parse(text: str) -> Graph:
    return Graph().parse(data=text, format="turtle")


def _point_count(result: RunResult, graph: Graph) -> None:
    """Set ``n_tests`` and ``count`` from the tests the run trained on."""
    cards = list(result.ttl.parent.glob("*training_card.json"))
    if len(cards) != 1:
        result.problems.append(f"{len(cards)} training cards found")
        return
    manifest = json.loads(cards[0].read_text(encoding="utf-8"))["test_manifest"]
    lengths = {t["test_uri"]: t["n_points"] for t in manifest if t["included"]}
    used = {str(o) for o in graph.objects(None, _PROV.used)}
    if not lengths or not set(lengths) <= used or any(
        u.endswith("_SHPBTest") for u in used - set(lengths)
    ):
        result.problems.append(
            f"the card's {len(lengths)} included tests are not the activity's "
            f"{len(used)} prov:used entries"
        )
        return
    if len(set(lengths.values())) != 1:
        result.problems.append(
            "record lengths differ between tests; an even split would not "
            "reproduce the run's draw"
        )
        return
    result.n_tests = len(lengths)
    result.count = sum(max(1, int(result.ratio * n)) for n in lengths.values())


def _plan_ttl(result: RunResult, text: str, before: Graph) -> None:
    """Plan the one-pair text edit and pin that it changes one triple."""
    new_text, n = _PAIR_RE.subn(f"dyn:hasOnTrajectoryNPoints {result.count}", text)
    if n != 1:
        result.problems.append(f"hasCollocationRatio found {n} times in the text")
        return
    expected = Graph()
    for s, p, o in before:
        if p == _OLD:
            p, o = _NEW, Literal(result.count, datatype=XSD.integer)
        expected.add((s, p, o))
    if not isomorphic(_parse(new_text), expected):
        result.problems.append("the edited TTL differs by more than the one triple")
        return
    result.new_files[result.ttl] = new_text.encode("utf-8")


def _plan_checkpoint(result: RunResult) -> None:
    """Plan the checkpoint rewrite and pin that only its config changes."""
    found = list(result.ttl.parent.glob("*checkpoint_final.pt"))
    if not found:
        return   # an ensemble: its members hold the checkpoints
    if len(found) != 1:
        result.problems.append(f"{len(found)} checkpoint_final.pt files found")
        return
    [path] = found
    # weights_only=False: the payload holds numpy RNG state.  Own files only.
    old = torch.load(path, map_location="cpu", weights_only=False)
    cfg = old.get("config")
    if cfg is None:
        return   # written before checkpoints carried a config; cannot be continued
    if cfg.get(_OLD_FIELD) != result.ratio:
        result.problems.append(
            f"checkpoint ratio {cfg.get(_OLD_FIELD)!r} is not the TTL's {result.ratio!r}"
        )
        return
    for name, off in _RETIRED_SETTINGS.items():
        if name in cfg:
            if cfg[name] != off:
                result.problems.append(f"retired setting {name}={cfg[name]!r} was active")
                return
            result.dropped.append(name)
    # Same key order, the new field in the old one's place.
    new_cfg = {
        (_NEW_FIELD if k == _OLD_FIELD else k): (result.count if k == _OLD_FIELD else v)
        for k, v in cfg.items() if k not in _RETIRED_SETTINGS
    }
    buffer = io.BytesIO()
    torch.save({**old, "config": new_cfg}, buffer)
    buffer.seek(0)
    back = torch.load(buffer, map_location="cpu", weights_only=False)
    if not same(back, {**old, "config": new_cfg}):
        result.problems.append("the rewritten checkpoint does not read back equal")
        return
    result.checkpoint = path
    result.new_files[path] = buffer.getvalue()


def plan_run(ttl: Path) -> RunResult:
    """Compute the rewrite of one run folder without writing it.

    Parameters
    ----------
    ttl : Path
        The run's activity TTL.

    Returns
    -------
    RunResult
        ``ratio`` is None when the run holds no ratio; ``new_files`` is
        empty unless every check passed.
    """
    result = RunResult(ttl=ttl)
    raw = ttl.read_bytes()
    if b"hasCollocationRatio" not in raw:
        return result
    text = raw.decode("utf-8")
    graph = _parse(text)
    ratios = list(graph.objects(None, _OLD))
    if len(ratios) != 1:
        result.problems.append(f"{len(ratios)} collocation ratios found")
        return result
    result.ratio = float(ratios[0])
    _point_count(result, graph)
    if not result.problems:
        _plan_ttl(result, text, graph)
    if not result.problems:
        _plan_checkpoint(result)
    if result.problems:
        result.new_files.clear()
    return result


def migrate_run(ttl: Path, *, apply: bool) -> RunResult:
    """Plan one run and, with ``apply``, replace its files.

    The checkpoint goes first: the TTL is what marks a run as not yet
    migrated, so an interrupted run is reported by the next one instead of
    being skipped.

    Parameters
    ----------
    ttl : Path
        The run's activity TTL.
    apply : bool
        Write the rewrite.  A run with any problem is never written.

    Returns
    -------
    RunResult
        ``written`` is True only after both files were replaced.
    """
    result = plan_run(ttl)
    if not apply or not result.new_files:
        return result
    for path in sorted(result.new_files, key=lambda p: p.suffix != ".pt"):
        tmp = path.with_name(path.name + ".migrating")
        tmp.write_bytes(result.new_files[path])
        os.replace(tmp, path)
        logger.debug("wrote %s", path)
    result.written = True
    return result


def default_roots() -> list[Path]:
    """``Config.CALIBRATION_DIR`` plus the restricted twin when it exists."""
    roots = [Path(config.CALIBRATION_DIR), Path(config.RESTRICTED_CALIBRATION_DIR)]
    return [r for r in roots if r.exists()]


def run(roots: list[Path], *, apply: bool) -> tuple[int, list[RunResult]]:
    """Migrate every run folder under ``roots``.

    Parameters
    ----------
    roots : list of Path
        Scan roots, walked recursively.
    apply : bool
        Write the rewrites; otherwise a dry run.

    Returns
    -------
    tuple of (int, list of RunResult)
        Runs scanned, and one result per run that held a ratio.
    """
    scanned = 0
    results: list[RunResult] = []
    for root in roots:
        if not root.exists():
            logger.warning("scan root %s does not exist", root)
            continue
        for ttl in sorted(root.rglob("*calibration_activity.ttl")):
            scanned += 1
            result = migrate_run(ttl, apply=apply)
            result.new_files.clear()   # a checkpoint is ~1 MB; keep the report only
            if result.ratio is not None or result.problems:
                results.append(result)
    return scanned, results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replace dyn:hasCollocationRatio by dyn:hasOnTrajectoryNPoints in "
            "saved PINN runs (dry run unless --apply)."
        ),
    )
    parser.add_argument(
        "--apply", action="store_true",
        help="Write the changes.  Without it the tool only reports.",
    )
    parser.add_argument(
        "--dir", dest="dirs", type=Path, action="append", default=None,
        help=(
            "Scan root (repeatable).  Default: Config.CALIBRATION_DIR plus "
            "Config.RESTRICTED_CALIBRATION_DIR when it exists."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    roots = args.dirs or default_roots()
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN'}")
    for root in roots:
        print(f"Scan root: {root}")

    scanned, results = run(roots, apply=args.apply)
    failed = [r for r in results if r.problems]
    ok = [r for r in results if not r.problems]
    groups = Counter((r.ratio, r.n_tests, r.count) for r in ok)
    for (ratio, n_tests, count), n in sorted(groups.items()):
        print(f"  {n:3d} runs: ratio {ratio:g} x {n_tests} tests -> {count:,} points")
    for r in failed:
        for problem in r.problems:
            print(f"  PROBLEM {r.ttl.parent.name}: {problem}")
    print("=" * 60)
    print(f"Runs scanned:                {scanned}")
    print(f"Runs with a ratio:           {len(results)}")
    print(f"Checkpoints to rewrite:      {sum(r.checkpoint is not None for r in ok)}")
    print(f"  dropping retired settings: {sum(bool(r.dropped) for r in ok)}")
    print(f"Runs with problems:          {len(failed)}")
    if args.apply:
        print(f"Runs written:                {sum(r.written for r in ok)}")
    elif ok and not failed:
        print("Dry run complete.  Re-run with --apply to write.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
