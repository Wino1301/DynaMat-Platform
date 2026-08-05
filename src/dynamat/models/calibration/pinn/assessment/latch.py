"""Training-log reader: loss trajectory + ``best_data`` latch report.

Role
----
Pure, torch-free companion to :mod:`.run_battery`.  Parses a run's
``logs/epoch_metrics.csv`` and answers two questions the wizard's
evaluation page surfaces beside the loss figure:

1. **What did the run look like over its epochs?**
   (:func:`loss_trajectory`) — either the phase-boundary summary or,
   under a ``stride``, the whole log at the trainer's own console
   cadence, carrying the five raw loss terms
   (:data:`TRAJECTORY_LOSS_COLUMNS`) and the model's parameter values
   at that epoch.  Reading the raw columns keeps magnitudes comparable
   across runs; the EMA normalizer makes the ``*_norm`` columns
   scale-free and therefore useless for that comparison.  The loss set
   is exactly the set the wizard's loss figure plots, in the same
   units, so a table row is a slice through the curves rather than a
   separate quantity — a transform such as ``sqrt(L_phys_off)`` in MPa
   reads as an unrelated number next to the plot and is not applied
   here.

2. **Which network did each stage checkpoint capture?**
   (:func:`latch_report`) — ``best_data`` updates whenever the raw
   data loss improves, and under the gated window that bottoms
   mid-Phase-2 while the physics weights are still at a fraction of
   their target (campaign §4.6: run 014 latched at epoch 7092 of
   20k with ``lambda_phys`` at 0.066 of target; 015 at 9999; 016 at
   9499).  The snapshot the export path prefers is therefore a
   weakly-anchored network.  A latch epoch below the Phase-3 start is
   the signal, and this module computes it.

Column-name note: ``epoch_metrics.csv`` carries model-keyed columns
(``RMSE_JC`` vs ``RMSE_ZA``, ``L_jc_direct_raw`` vs
``L_za_direct_raw``).  The direct-loss column is resolved through
:data:`_DIRECT_LOSS_ALIASES`; everything else read here — ``epoch``,
``phase``, ``lambda_*``, the remaining ``L_*_raw`` — is
model-invariant.  Parameter columns are named by the caller
(``A``/``B``/``n``/``C``/``m`` for Johnson-Cook, ``C1``… for
Zerilli-Armstrong), so this module never has to know the model.
Columns a run predates come back ``None`` rather than raising.

Ontology Terms
--------------
None read or written.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.assessment.run_battery` —
  :func:`~.run_battery.checkpoint_epochs` supplies the
  ``stage_epochs`` mapping :func:`latch_report` consumes.
- :mod:`dynamat.models.calibration.pinn.core.training` — writes the
  CSV this module reads (one row per logged epoch).
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.evaluation_page`
  — renders :func:`loss_trajectory` as the left pane's Loss Trajectory
  table and :func:`format_latch_line` as the status line below it.

Public API
----------
- :func:`read_epoch_metrics`
- :func:`phase_start_epochs`
- :func:`param_columns`
- :func:`loss_trajectory`
- :func:`latch_report`
- :func:`format_latch_line`
- :data:`LATCH_STAGES`
- :data:`TRAJECTORY_LOSS_COLUMNS`
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

logger = logging.getLogger(__name__)


#: Checkpoint stages the latch report covers, in report order.
#: ``best_clean`` is phase-3-only by construction, so its entry reads
#: as a sanity check (``mid_curriculum`` always False when present);
#: absence means no phase-3 snapshot ever probed clean.
LATCH_STAGES: tuple[str, ...] = ("best_data", "best_phys", "best_clean", "final")

#: Lambda columns mirrored into every latch row.  These are the three
#: weights whose ramp state determines how anchored a snapshot is;
#: ``lambda_temp_flat`` is absent before run 016.  They belong to the
#: latch report, which is about *how ramped* a checkpoint was — the
#: trajectory table carries losses and parameters only.
_LAMBDA_COLUMNS: tuple[str, ...] = (
    "lambda_phys", "lambda_phys_off", "lambda_temp_flat",
)

#: Raw loss columns carried by every trajectory row, in the order the
#: wizard's loss figure plots them.  Canonical (model-agnostic) names;
#: ``L_model_direct_raw`` is model-keyed on disk and resolved through
#: :data:`_DIRECT_LOSS_ALIASES`.
TRAJECTORY_LOSS_COLUMNS: tuple[str, ...] = (
    "L_data_raw",
    "L_phys_raw",
    "L_model_direct_raw",
    "L_phys_off_raw",
    "L_bound_raw",
)

#: On-disk spellings of the direct-loss column, newest first.  The
#: logger keys it per model (``TrainingLogger._model_keyed``), so a JC
#: run writes ``L_jc_direct_raw`` and a ZA run ``L_za_direct_raw``;
#: the canonical name is accepted first for any writer that stops
#: renaming.
_DIRECT_LOSS_ALIASES: tuple[str, ...] = (
    "L_model_direct_raw", "L_jc_direct_raw", "L_za_direct_raw",
)


class TrajectoryRow(TypedDict):
    """One phase-boundary (or final) snapshot of the training log.

    ``losses`` is keyed by :data:`TRAJECTORY_LOSS_COLUMNS` and
    ``params`` by the ``param_names`` passed to
    :func:`loss_trajectory`; both carry ``None`` for a column the run
    predates rather than omitting the key, so a consumer can render a
    fixed column set without membership tests.
    """

    epoch: int
    phase: int
    label: str
    losses: dict[str, float | None]
    params: dict[str, float | None]


class LatchEntry(TypedDict):
    """Where one checkpoint stage latched, and how ramped it was."""

    stage: str
    epoch: int | None
    phase: int | None
    lambda_phys: float | None
    lambda_phys_off: float | None
    lambda_temp_flat: float | None
    lambda_phys_target: float | None
    lambda_phys_fraction: float | None
    mid_curriculum: bool


def read_epoch_metrics(csv_path: Path | str) -> list[dict[str, float]]:
    """Parse ``epoch_metrics.csv`` into a list of numeric row dicts.

    Parameters
    ----------
    csv_path : pathlib.Path or str
        Path to the CSV.  A missing or unreadable file yields an empty
        list with a debug log — callers treat "no rows" and "no file"
        identically.

    Returns
    -------
    list[dict[str, float]]
        One dict per row.  Cells that don't parse as floats are
        dropped from that row (the ``converged`` column is a bool
        string and is not needed here), so a key's presence means a
        usable number.
    """
    path = Path(csv_path)
    rows: list[dict[str, float]] = []
    try:
        with path.open("r", newline="") as handle:
            for record in csv.DictReader(handle):
                parsed: dict[str, float] = {}
                for key, value in record.items():
                    if key is None:
                        continue
                    try:
                        parsed[key] = float(value)
                    except (TypeError, ValueError):
                        continue
                if parsed:
                    rows.append(parsed)
    except OSError as exc:
        logger.debug("Could not read %s: %s", path, exc)
        return []
    return rows


def phase_start_epochs(rows: Sequence[Mapping[str, float]]) -> dict[int, int]:
    """First logged epoch of each curriculum phase.

    Inferred from transitions in the ``phase`` column rather than from
    the training config, so a loaded run reports what it actually ran
    instead of what the current form says.

    Parameters
    ----------
    rows : sequence of mapping
        Rows from :func:`read_epoch_metrics`.

    Returns
    -------
    dict[int, int]
        Phase number -> first epoch logged at that phase.  Empty when
        the rows carry no ``phase`` / ``epoch`` columns.
    """
    starts: dict[int, int] = {}
    for row in rows:
        if "phase" not in row or "epoch" not in row:
            continue
        phase = int(row["phase"])
        if phase not in starts:
            starts[phase] = int(row["epoch"])
    return starts


def _pick(row: Mapping[str, float], key: str) -> float | None:
    """Read a column, or ``None`` when the run predates it."""
    value = row.get(key)
    return None if value is None else float(value)


def param_columns(rows: Sequence[Mapping[str, float]]) -> tuple[str, ...]:
    """Parameter column names read off the log's own column order.

    ``TrainingLogger.epoch_columns`` lays the CSV out as prefix +
    ``param_names`` + ``delta_0 … delta_{p-1}`` + ``converged``, and
    writes one ``delta`` per parameter.  So the ``p`` columns
    immediately before ``delta_0`` are the model's parameters —
    ``A``/``B``/``n``/``C``/``m`` for a Johnson-Cook run, ``C1``… for
    Zerilli-Armstrong — with no schema table to keep in sync here.

    This is what makes a reloaded run render under its own model:
    the GUI's model resolution needs an attached dataset, but the log
    always names the model that actually trained.

    Parameters
    ----------
    rows : sequence of mapping
        Rows from :func:`read_epoch_metrics`.  The first row carrying
        ``delta_0`` decides; key order is the CSV's column order.

    Returns
    -------
    tuple[str, ...]
        Parameter names in column order, or empty when no row carries
        a ``delta_0`` column (a log written by something other than
        :class:`TrainingLogger`).
    """
    for row in rows:
        keys = list(row)
        if "delta_0" not in keys:
            continue
        cut = keys.index("delta_0")
        count = sum(1 for key in keys if key.startswith("delta_"))
        return tuple(keys[max(0, cut - count):cut])
    return ()


def _pick_direct_loss(row: Mapping[str, float]) -> float | None:
    """Read the direct-loss column under whichever name the run used."""
    for name in _DIRECT_LOSS_ALIASES:
        if name in row:
            return _pick(row, name)
    return None


def _trajectory_row(
    row: Mapping[str, float],
    label: str,
    param_names: Sequence[str],
) -> TrajectoryRow:
    """Package one CSV row into a :class:`TrajectoryRow`."""
    return {
        "epoch": int(row.get("epoch", 0)),
        "phase": int(row.get("phase", 0)),
        "label": label,
        "losses": {
            name: (
                _pick_direct_loss(row)
                if name == "L_model_direct_raw"
                else _pick(row, name)
            )
            for name in TRAJECTORY_LOSS_COLUMNS
        },
        "params": {name: _pick(row, name) for name in param_names},
    }


def loss_trajectory(
    rows: Sequence[Mapping[str, float]],
    param_names: Sequence[str] = (),
    stride: int | None = None,
) -> list[TrajectoryRow]:
    """The run's log, either summarised or sampled at a cadence.

    Parameters
    ----------
    rows : sequence of mapping
        Rows from :func:`read_epoch_metrics`.
    param_names : sequence of str, optional
        Constitutive-parameter columns to carry alongside the losses,
        in display order — ``("A", "B", "n", "C", "m")`` for
        Johnson-Cook, the ZA names for Zerilli-Armstrong.  The caller
        supplies them because the CSV names them per model and this
        module stays model-agnostic.  Default carries no parameters.
    stride : int, optional
        When given, emit one row per ``stride`` epochs
        (``epoch % stride == 0``, the same rule the trainer's console
        progress line uses with ``cfg.log_interval``) plus every phase
        start and the final epoch.  Default (``None``) emits the
        phase-boundary summary only: one row per phase start plus the
        final epoch.

    Returns
    -------
    list[TrajectoryRow]
        Ascending in epoch.  ``label`` names the phase starts and the
        final epoch; under a ``stride`` the rows in between carry an
        empty label, so the boundaries stay legible in a long listing.
        The final epoch keeps its phase label when it coincides with a
        phase start (a single-phase run).  Empty input yields an empty
        list.

    Notes
    -----
    The trainer writes one row per epoch — ``log_epoch`` is not gated
    by ``log_interval``, only the flush and the console line are — so
    a 20k-epoch run is a 20k-row CSV.  ``stride`` exists because the
    evaluation page is the only view of that log once a run is
    reloaded (there is no training-progress page to go back to) and it
    has to render the whole run without materialising every row.
    """
    usable = [r for r in rows if "epoch" in r and "phase" in r]
    if not usable:
        return []

    starts = phase_start_epochs(usable)
    labels = {epoch: f"Phase {phase} start" for phase, epoch in starts.items()}
    last_epoch = int(usable[-1]["epoch"])

    if stride is None:
        by_epoch = {int(r["epoch"]): r for r in usable}
        out: list[TrajectoryRow] = []
        for phase in sorted(starts):
            row = by_epoch.get(starts[phase])
            if row is not None:
                out.append(
                    _trajectory_row(row, f"Phase {phase} start", param_names),
                )
        if last_epoch not in {int(o["epoch"]) for o in out}:
            out.append(_trajectory_row(usable[-1], "Final", param_names))
        return out

    step = max(1, int(stride))
    sampled: list[TrajectoryRow] = []
    for row in usable:
        epoch = int(row["epoch"])
        if epoch % step and epoch not in labels and epoch != last_epoch:
            continue
        label = labels.get(epoch, "Final" if epoch == last_epoch else "")
        sampled.append(_trajectory_row(row, label, param_names))
    return sampled


def latch_report(
    rows: Sequence[Mapping[str, float]],
    stage_epochs: Mapping[str, int | None],
    stages: Sequence[str] = LATCH_STAGES,
) -> dict[str, LatchEntry]:
    """Describe where each checkpoint stage latched in the curriculum.

    Parameters
    ----------
    rows : sequence of mapping
        Rows from :func:`read_epoch_metrics`.
    stage_epochs : mapping
        Stage tag -> stored checkpoint epoch, typically from
        :func:`~.run_battery.checkpoint_epochs`.  A ``None`` epoch (or
        a missing stage) yields an entry with everything ``None`` and
        ``mid_curriculum=False``, so a run without a ``best_phys``
        file reports cleanly instead of raising.
    stages : sequence of str, default :data:`LATCH_STAGES`
        Stages to report, in order.

    Returns
    -------
    dict[str, LatchEntry]
        Keyed by stage tag.  ``lambda_phys_target`` is the maximum
        ``lambda_phys`` observed over the whole run (the ramp's
        plateau); ``lambda_phys_fraction`` is the latch value against
        it.  ``mid_curriculum`` is ``True`` when the latch epoch falls
        before the Phase-3 start — the campaign's §4.6 signal that
        the snapshot is weakly anchored.
    """
    usable = [r for r in rows if "epoch" in r]
    by_epoch = {int(r["epoch"]): r for r in usable}
    phase3_start = phase_start_epochs(usable).get(3)

    targets = [r["lambda_phys"] for r in usable if "lambda_phys" in r]
    target = max(targets) if targets else None

    report: dict[str, LatchEntry] = {}
    for stage in stages:
        epoch = stage_epochs.get(stage)
        row = by_epoch.get(int(epoch)) if epoch is not None else None
        lam = {
            name: (_pick(row, name) if row is not None else None)
            for name in _LAMBDA_COLUMNS
        }
        fraction = (
            lam["lambda_phys"] / target
            if lam["lambda_phys"] is not None and target
            else None
        )
        report[stage] = {
            "stage": stage,
            "epoch": int(epoch) if epoch is not None else None,
            "phase": int(row["phase"]) if row is not None and "phase" in row else None,
            "lambda_phys": lam["lambda_phys"],
            "lambda_phys_off": lam["lambda_phys_off"],
            "lambda_temp_flat": lam["lambda_temp_flat"],
            "lambda_phys_target": target,
            "lambda_phys_fraction": fraction,
            "mid_curriculum": bool(
                epoch is not None
                and phase3_start is not None
                and int(epoch) < phase3_start
            ),
        }
    return report


def format_latch_line(entry: LatchEntry) -> str:
    """One-line human summary of a :class:`LatchEntry`.

    Parameters
    ----------
    entry : LatchEntry
        One stage's report from :func:`latch_report`.

    Returns
    -------
    str
        e.g. ``"best_data latched at epoch 7092 (phase 2, lambda_phys
        at 6.6% of target) — mid-curriculum"``.  Degrades to a short
        "no checkpoint" form when the stage has no epoch.
    """
    if entry["epoch"] is None:
        return f"{entry['stage']}: no checkpoint on disk."
    parts = [f"{entry['stage']} latched at epoch {entry['epoch']}"]
    detail: list[str] = []
    if entry["phase"] is not None:
        detail.append(f"phase {entry['phase']}")
    if entry["lambda_phys_fraction"] is not None:
        detail.append(
            f"lambda_phys at {entry['lambda_phys_fraction'] * 100:.1f}% of target"
        )
    if detail:
        parts.append(f" ({', '.join(detail)})")
    if entry["mid_curriculum"]:
        parts.append(" — mid-curriculum, physics weights not yet ramped")
    return "".join(parts)
