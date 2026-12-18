"""Sequential seed-campaign driver: N single-seed runs, gated exports.

Role
----
The seed campaign's QThread.  Where :class:`TrainingWorker` runs one
training and hands the result to the wizard for interactive export,
this worker loops the identical pipeline
(:func:`~.training_worker.run_single_calibration`) over the campaign's
sequential seeds and exports every member unattended through the
validate-first gate (:func:`~..state.campaign.export_campaign_member`).

Failure containment is per member: a diverged training or a blocked
export is recorded on the campaign report and the loop continues —
a campaign's value is the survivors, and one bad seed must not cost a
night of GPU time.  Cancellation is polled between epochs (the shared
``stop_requested`` event reaches the trainer) and between members;
whatever exported before the stop stays exported and reported.

The wizard state is never touched from this thread.  Each member
exports through a :func:`dataclasses.replace` clone carrying its own
config / results / output tree; the page folds the last successful
member's result into the live state on ``finished_ok``, exactly as it
folds a single run's.

Resource lifecycle
------------------
A campaign is the one caller that runs this pipeline tens of times in
a single process, so anything a run merely *forgets* to release stops
being negligible and becomes the campaign's steady-state cost.  Three
things are handed back at every member boundary — the one moment
nothing is mid-flight:

- **The staging tree.**  Released once the member is exported (finalize
  already copied every artefact into the calibration slot, and the page
  folds by ``last_destination``, never by the temp path), and *kept*
  when the member failed, because then it is the only record of why.
  Retained trees are reclaimed a week later by
  :func:`_sweep_stale_member_trees`, which runs once at campaign start.
- **Device memory.**  Torch's caching allocator holds freed blocks
  against the process; trimming at the boundary is what lets a second
  session on the same workstation see the card actually free between
  members.
- **The member's Python handles.**  ``result`` holds a network,
  optimiser states, and the assessment arrays; left bound it survives
  the whole of the *next* member's training.

Until 2026-08-11 none of the three happened, which is why campaign
temp trees accumulated across every session since the feature landed.

Each member closes with a resource line (:meth:`_log_resources`)
reporting the floor it carried out — host RSS, CUDA allocated /
reserved, and staging trees kept — as a delta against the first
member's.  It exists because the stage timings alone could not settle
whether a campaign degrades: they were flat across an 80-member night
while the workstation was reported as slowing, so the footprint had to
become measurable too.  On this line a leak is a monotone rise in
``RSS`` or ``reserved``; a healthy campaign holds both flat and moves
only in ``peak``.

Ontology Terms
--------------
None directly — the member exports carry everything through
:mod:`..state.calibration_writer`; each member's activity TTL records
the campaign shape (``dyn:hasEnsembleEnabled`` true +
``dyn:hasEnsembleMemberCount``) plus its own ``dyn:hasSeed``, and
``dyn:hasRootSeed`` holds the campaign's starting seed on every
member, so the whole campaign reconstructs from any one card.

Related Modules
---------------
- :mod:`.training_worker` — :func:`run_single_calibration`, the shared
  per-run pipeline; also the single-run worker this one parallels.
- :mod:`..state.campaign` — unattended export + report rows.
- :mod:`dynamat.models.calibration.pinn.core.config` —
  :func:`sequential_seeds`.
- :mod:`..pages.training_config_page` — constructs + wires this
  worker when the campaign toggle is on.

Public API
----------
- :class:`CampaignWorker`
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QThread, pyqtSignal

from dynamat.ontology.kept_analyses import kept_copies, unkept_note
from ..constants import DYN_NS

if TYPE_CHECKING:
    from ..state.calibration_state import CalibrationState

logger = logging.getLogger(__name__)

#: Prefix for every member's staging tree.  Named once because the
#: janitor below matches on it — the sweep must never widen to the
#: single-run ``jcpinn_`` trees, whose lifetime is deliberately open
#: (``CalibrationState.has_unexported_run``: that tree is the *only*
#: copy of a trained-but-unexported run, and the wizard prompts before
#: stranding it).
_MEMBER_PREFIX = "jcpinn_campaign_"

#: How long a *retained* member tree (one kept for diagnosis after a
#: failed train or a blocked export) stays before the janitor reclaims
#: it.  Deliberately generous: the window has to outlast a weekend so
#: a Friday-night campaign is still diagnosable on Monday, and it has
#: to be far longer than any single campaign so a sweep started by one
#: session can never delete a tree a *concurrent* session is still
#: writing into.
_STALE_TREE_AGE_S = 7 * 24 * 3600


def _resource_snapshot(device: str) -> dict[str, float | None]:
    """Host + device memory as of now, in MB.

    The instrument behind the per-member resource line.  Every value is
    independently optional: ``psutil`` is not a declared dependency of
    this project (it happens to be installed in the calibration env),
    and the CUDA counters are meaningless on a CPU run — a missing
    reading is reported as ``None`` and logged as ``n/a`` rather than
    costing the campaign a measurement it *can* take.

    Parameters
    ----------
    device : str
        Torch device identifier; CUDA counters are read only when this
        names a CUDA device.

    Returns
    -------
    dict
        ``rss`` (resident set size), ``cuda_alloc`` (live tensors),
        ``cuda_peak`` (high-water mark since the last reset — see
        :meth:`CampaignWorker._arm_resource_watch`), and
        ``cuda_reserved`` (what the caching allocator holds against
        the process, i.e. what a *concurrent* session cannot have).
        Values in MB, or ``None`` where unreadable.
    """
    snap: dict[str, float | None] = {
        "rss": None, "cuda_alloc": None,
        "cuda_peak": None, "cuda_reserved": None,
    }
    try:
        import psutil

        snap["rss"] = psutil.Process().memory_info().rss / 1e6
    except Exception:
        logger.debug("RSS unreadable.", exc_info=True)

    if not device.startswith("cuda"):
        return snap
    try:
        import torch

        snap["cuda_alloc"] = torch.cuda.memory_allocated() / 1e6
        snap["cuda_peak"] = torch.cuda.max_memory_allocated() / 1e6
        snap["cuda_reserved"] = torch.cuda.memory_reserved() / 1e6
    except Exception:
        logger.debug("CUDA counters unreadable.", exc_info=True)
    return snap


def _sweep_stale_member_trees(max_age_s: float = _STALE_TREE_AGE_S) -> None:
    """Delete campaign staging trees older than ``max_age_s``.

    The backstop for the trees :meth:`CampaignWorker._retire_member`
    deliberately keeps — a blocked member's evidence is worth a week,
    not forever.  Scoped three ways so it can never take something
    live:

    - only the system temp directory, only entries whose name carries
      :data:`_MEMBER_PREFIX`, and only directories;
    - only entries older than ``max_age_s``, which at a week is orders
      of magnitude beyond any single campaign — so a sweep run by one
      session cannot touch a tree a *concurrent* session is writing
      into, which is the case that made this problem visible;
    - each removal is independent and fail-soft, so one undeletable
      tree does not abort the sweep or the campaign.

    Parameters
    ----------
    max_age_s : float
        Age threshold in seconds, from the tree's modification time.
    """
    root = Path(tempfile.gettempdir())
    cutoff = time.time() - max_age_s
    removed = 0
    freed = 0
    try:
        candidates = list(root.glob(f"{_MEMBER_PREFIX}*"))
    except OSError:
        logger.debug("Could not list %s for sweeping.", root, exc_info=True)
        return

    for tree in candidates:
        try:
            if not tree.is_dir() or tree.stat().st_mtime > cutoff:
                continue
            size = sum(
                f.stat().st_size for f in tree.rglob("*") if f.is_file()
            )
            shutil.rmtree(tree)
        except OSError:
            logger.debug("Skipped stale tree %s.", tree, exc_info=True)
            continue
        removed += 1
        freed += size

    if removed:
        logger.info(
            "Campaign janitor: removed %d stale staging tree(s), %.1f MB.",
            removed, freed / 1e6,
        )


class CampaignWorker(QThread):
    """Run a seed campaign: sequential single-seed runs, auto-exported.

    Parameters
    ----------
    state : CalibrationState
        The live wizard state — read for the dataset, config, and
        export context; never mutated here (members export through
        clones).
    ontology_manager : OntologyManager
        Writers + SHACL contract for the unattended exports.
    created_by : str
        Current user URI for provenance stamps (and each member
        activity's ``dyn:hasUser``) on every member.  Required: the
        member export raises ``ValueError`` without it, and the
        training page blocks a start with no user selected.
    sync_manager : SyncManager or None
        Hub sync for publishing each member as it lands.  ``None``
        (sync off / unwired) keeps the pre-sync behaviour: members stay
        local until something else pushes them.
    parent : QObject or None
        Qt parent.

    Signals
    -------
    seed_started : (int, int)
        1-based member index and total — same contract as
        :class:`TrainingWorker`, so the page's progress handler is
        reused unchanged.
    member_finished : dict
        One report row per member (see
        :func:`~..state.campaign.build_report_row`), emitted as each
        member settles — pass or fail.
    finished_ok : dict
        ``{"report": list[dict], "last_result": dict | None,
        "last_destination": str | None, "stopped_early": bool}``.
        ``last_result`` is the last *exported* member's result dict
        (the page folds it into state so the diagnostic pages show a
        real run); ``None`` when no member exported.
    finished_error : str
        Traceback of an error outside the per-member containment
        (e.g. seed derivation) — per-member failures never end up
        here.
    """

    seed_started = pyqtSignal(int, int)
    member_finished = pyqtSignal(dict)
    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)

    def __init__(
        self,
        state: "CalibrationState",
        ontology_manager,
        created_by: str | None = None,
        sync_manager=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._om = ontology_manager
        self._created_by = created_by
        self._sync_manager = sync_manager

        #: Cancellation hook — shared with each member's trainer, so a
        #: stop lands mid-epoch, and polled again between members.
        self.stop_requested = threading.Event()

        #: The current member's live ``epoch_metrics.csv`` — the page's
        #: progress poll reads this, same as on :class:`TrainingWorker`.
        self.active_csv_path: Path | None = None

        #: First member's post-cleanup footprint, the baseline every
        #: later member's resource line is reported against.  A leak
        #: reads as a monotone drift away from it; steady-state noise
        #: reads as a wobble around it.
        self._baseline: dict[str, float | None] | None = None

        #: Staging trees this campaign deliberately kept (failed
        #: members).  Reported per member so a growing temp area is
        #: attributable to failures rather than to the leak that used
        #: to strand every tree.
        self._trees_kept = 0

    def run(self) -> None:
        """Run the seed campaign, emitting the payload or the traceback.

        See Also
        --------
        PyQt6.QtCore.QThread.run : Base contract.
        """
        try:
            payload = self._run_campaign()
        except Exception:
            msg = traceback.format_exc()
            logger.error("Campaign failed: %s", msg)
            self.finished_error.emit(msg)
            return
        self.finished_ok.emit(payload)

    def _run_campaign(self) -> dict[str, Any]:
        from dynamat.models.calibration.pinn.core.config import (
            sequential_seeds,
        )

        from ..state.campaign import (
            CampaignExportBlocked,
            build_report_row,
            export_campaign_member,
            phase1_note,
        )
        from .training_worker import run_single_calibration

        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

        base_cfg = self._state.training_config
        seeds = sequential_seeds(base_cfg.seed, self._state.ensemble_size)

        report: list[dict[str, Any]] = []
        last_result: dict[str, Any] | None = None
        last_destination: Path | None = None
        stopped = False

        # Reclaim what earlier campaigns retained for diagnosis and
        # nobody came back for.  Done once, before the first member, so
        # an overnight campaign starts against a temp area it did not
        # inherit from the previous ten.
        _sweep_stale_member_trees()

        for index, seed in enumerate(seeds, start=1):
            if self.stop_requested.is_set():
                stopped = True
                break
            self.seed_started.emit(index, len(seeds))

            # ``root_seed`` keeps the campaign's starting seed on every
            # member, so any one card reconstructs the whole slate.
            member_cfg = dataclasses.replace(
                base_cfg, seed=seed, root_seed=base_cfg.seed,
            )
            member_dir = Path(tempfile.mkdtemp(prefix=_MEMBER_PREFIX))
            result = summary = member_state = None
            exported = False
            self._arm_resource_watch(device)

            # Everything below runs under the ``finally``: a member owns
            # a staging tree and a device allocation, and both must be
            # handed back before the next member starts whichever way
            # this one ends — including the ``continue`` and ``break``
            # paths, which is why the cleanup is a finally and not a
            # line at the bottom of the body.
            try:
                try:
                    result = run_single_calibration(
                        self._state.dataset, member_cfg, member_dir, device,
                        stop_event=self.stop_requested,
                        on_csv_path=lambda p: setattr(
                            self, "active_csv_path", p,
                        ),
                        # "Stop at Phase-1 Swap": a member the Phase-1
                        # check flags stops there and is never exported.
                        # Off, it trains on and carries a warning.  Its
                        # own switch, not Discard's: the limit is only
                        # confirmed on Al7075-T6, and a new material
                        # with Discard on must not lose every member.
                        abort_on_phase1_swap=bool(
                            self._state.stop_at_phase1_swap
                        ),
                    )
                except Exception as exc:
                    logger.exception("Campaign member seed=%d failed.", seed)
                    row = build_report_row(
                        seed, None, "train_failed", detail=f"{exc}",
                    )
                    report.append(row)
                    self.member_finished.emit(row)
                    continue

                if result.get("stopped_early"):
                    stopped = True
                    row = build_report_row(seed, None, "stopped")
                    report.append(row)
                    self.member_finished.emit(row)
                    break

                if result.get("phase1_aborted"):
                    ratio = result.get("phase1_thermal_ratio")
                    row = build_report_row(
                        seed, None, "phase1_discarded",
                        summary={"surface_phase1_thermal_ratio": ratio},
                        detail=phase1_note(
                            ratio, stopped=True,
                            limit=member_cfg.phase1_thermal_ratio_limit,
                        ),
                    )
                    report.append(row)
                    self.member_finished.emit(row)
                    continue

                summary = (result.get("assessment") or {}).get("summary") or {}
                # Report-only warning for a member that trained on past a
                # Phase-1 flag (stop off); empty when nothing to say.
                warning = phase1_note(
                    summary.get("surface_phase1_thermal_ratio"),
                    limit=member_cfg.phase1_thermal_ratio_limit,
                )
                member_state = self._member_state(member_cfg, result)
                try:
                    destination = export_campaign_member(
                        member_state, self._om, created_by=self._created_by,
                        discard_failing_gate=bool(
                            self._state.discard_failing_members
                        ),
                    )
                except CampaignExportBlocked as exc:
                    # A gate discard is a deliberate outcome, not a
                    # malfunction: it gets its own status so the report
                    # (and the operator's log) never reads a working
                    # filter as an export that went wrong.
                    discarded = any(
                        r.startswith("surface gate:") for r in exc.reasons
                    )
                    row = build_report_row(
                        seed, None,
                        "gate_discarded" if discarded else "export_blocked",
                        summary=summary,
                        detail="; ".join(filter(None, [*exc.reasons, warning])),
                    )
                except Exception as exc:
                    logger.exception(
                        "Campaign member seed=%d export crashed.", seed,
                    )
                    row = build_report_row(
                        seed, None, "export_blocked", summary=summary,
                        detail="; ".join(filter(None, [f"{exc}", warning])),
                    )
                else:
                    row = build_report_row(
                        seed, Path(destination).name, "exported",
                        summary=summary,
                        detail="; ".join(filter(None, [warning, unkept_note(Path(destination))])),
                    )
                    last_result = result
                    last_destination = Path(destination)
                    self._publish_member(last_destination)
                    exported = True
                report.append(row)
                self.member_finished.emit(row)
            finally:
                self._retire_member(member_dir, seed, exported=exported)
                # Drop this member's handles before the next one
                # allocates.  ``result`` is a function-scoped binding:
                # without this it stays alive — network, optimiser
                # states, and the assessment's arrays — for the whole
                # of the *next* member's training, doubling the
                # campaign's steady-state footprint for no reason.
                # The one member that must survive is already held by
                # ``last_result``.
                result = summary = member_state = None
                self._release_device_memory(device)
                self._log_resources(index, len(seeds), seed, device)

        return {
            "report": report,
            "last_result": last_result,
            "last_destination": (
                str(last_destination) if last_destination else None
            ),
            "stopped_early": stopped,
        }

    @staticmethod
    def _arm_resource_watch(device: str) -> None:
        """Zero the CUDA high-water mark for the member about to start.

        ``max_memory_allocated`` is cumulative until reset, so without
        this every member would report the same campaign-wide peak and
        the per-member number would be worthless.  Reset at the member
        boundary, it answers "how much did *this* member need", which
        is what tells a genuine growth trend from one unlucky seed.
        """
        if not device.startswith("cuda"):
            return
        try:
            import torch

            torch.cuda.reset_peak_memory_stats()
        except Exception:
            logger.debug("Could not reset CUDA peak stats.", exc_info=True)

    def _log_resources(
        self, index: int, total: int, seed: int, device: str,
    ) -> None:
        """Emit this member's resource line, against the first member's.

        Read *after* the member's cleanup, so the host/reserved figures
        are the floor carried into the next member rather than a
        mid-flight peak: on this line a leak is a monotone rise in
        ``RSS`` or ``reserved`` across members, while a healthy
        campaign holds both flat and varies only in ``peak``.

        The deltas are against the first member's floor
        (:attr:`_baseline`), not the previous member's, because a leak
        of a few MB per member is invisible member-to-member and
        obvious over eighty.

        Never raises: instrumentation must not be able to end a
        campaign.
        """
        try:
            snap = _resource_snapshot(device)
            if self._baseline is None:
                self._baseline = snap

            def fmt(key: str, *, delta: bool = True) -> str:
                value = snap.get(key)
                if value is None:
                    return "n/a"
                base = (self._baseline or {}).get(key)
                if not delta or base is None or index == 1:
                    return f"{value:.0f} MB"
                return f"{value:.0f} MB ({value - base:+.0f})"

            logger.info(
                "campaign member %d/%d seed=%d resources: RSS %s | "
                "CUDA alloc %s, peak %s, reserved %s | trees kept %d",
                index, total, seed,
                fmt("rss"), fmt("cuda_alloc"),
                fmt("cuda_peak", delta=False), fmt("cuda_reserved"),
                self._trees_kept,
            )
        except Exception:
            logger.debug("Resource line failed.", exc_info=True)

    def _retire_member(
        self, member_dir: Path, seed: int, *, exported: bool,
    ) -> None:
        """Release one member's staging tree, or keep it for diagnosis.

        An **exported** member's tree is redundant the moment
        :func:`finalize_calibration_export` returns: finalize copies
        every artefact into the calibration slot, and the page folds
        the campaign's outcome using ``last_destination`` — never
        ``last_result["output_dir"]`` — so nothing downstream reads the
        temp tree back (see
        :meth:`TrainingConfigPage._on_campaign_finished`, whose
        docstring already states "nothing of value remains in temp
        trees").  Before this, that redundant copy was simply left
        behind: an 80-member overnight campaign stranded 80 of them,
        every campaign since 2026-08-04 was still on disk, and nothing
        but a reboot ever collected them.

        A **failed** member's tree is the opposite — it is the only
        record of why the member diverged or why the gate refused its
        cards — so it is kept and its path logged, and the janitor
        (:func:`_sweep_stale_member_trees`) reclaims it a week later.

        Never raises: a campaign must not die because a temp tree
        would not delete.

        Parameters
        ----------
        member_dir : pathlib.Path
            The member's staging tree.
        seed : int
            The member's seed, for the log line.
        exported : bool
            Whether the member reached a finalized slot.
        """
        if not exported:
            self._trees_kept += 1
            logger.info(
                "Campaign member seed=%d: staging tree kept for diagnosis "
                "at %s", seed, member_dir,
            )
            return
        try:
            shutil.rmtree(member_dir)
        except OSError:
            logger.warning(
                "Campaign member seed=%d: could not remove staging tree %s; "
                "left for the janitor.", seed, member_dir, exc_info=True,
            )

    @staticmethod
    def _release_device_memory(device: str) -> None:
        """Hand this member's device memory back before the next starts.

        Torch's caching allocator keeps freed blocks reserved to the
        *process*, which is invisible while one campaign owns the
        workstation and decisive when two do: the second session sees
        a card whose free memory never recovers between members, even
        though the first is between runs and using none of it.
        Trimming the cache at the member boundary — the one moment
        nothing is allocated and the cost cannot be paid mid-training —
        is what makes concurrent campaigns share the GPU.

        Never raises; a driver that refuses the trim is not a reason to
        abandon a night of training.
        """
        if not device.startswith("cuda"):
            return
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            logger.debug("empty_cache failed; continuing.", exc_info=True)

    def _publish_member(self, destination: Path) -> None:
        """Commit + push one finalized member to the hub, fail-soft.

        The campaign's durability boundary.  Without it a 100-member
        campaign stays entirely local until the window closes, where the
        exit sync tries to publish the whole batch under a ceiling it
        cannot meet for that much LFS — and each timed-out attempt used
        to leave uploaders contending with the next one.  One member is
        a couple of dozen LFS objects and settles in seconds.

        Runs inline on the worker thread: this is already off the GUI
        thread, and serialising the push against the next member's
        training keeps two members from pushing at once.

        Never raises, and never renumbers on a contested slot the way
        the interactive claim does — a member that cannot publish (hub
        down, or another workstation holding the number) stays local and
        rides along with the next successful sync.  Losing a night of
        GPU time to a sync hiccup would be the worse failure.
        """
        mgr = self._sync_manager
        if mgr is None:
            return
        try:
            repo = Path(mgr.repo_dir).resolve()
            if not destination.resolve().is_relative_to(repo):
                return  # restricted tree — never synced
        except (OSError, ValueError):
            return
        try:
            report = mgr.sync_out(
                f"calibration: export {destination.name}",
                paths=[destination, *kept_copies(destination)],
            )
        except Exception:
            logger.exception(
                "Campaign member %s: sync raised; left local.",
                destination.name,
            )
            return
        if report is not None and not getattr(report, "ok", False):
            logger.warning(
                "Campaign member %s not published: %s",
                destination.name, getattr(report, "message", ""),
            )

    def _member_state(
        self, member_cfg, result: dict[str, Any],
    ) -> "CalibrationState":
        """Clone the wizard state for one member's unattended export.

        The clone points at the member's config, results, and staged
        tree; parent-run pointers are cleared (every member is a New
        run) and the export snapshot the worker derived is recorded so
        the card describes the checkpoint the artefacts came from.
        """
        base_form = dict(self._state.calibration_config_form_data or {})
        derived_stage = result.get("derived_stage")
        if derived_stage:
            base_form[f"{DYN_NS}hasExportSnapshot"] = derived_stage
        return dataclasses.replace(
            self._state,
            training_config=member_cfg,
            training_result=result.get("training_result"),
            assessment=result.get("assessment"),
            uncertainty=result.get("uncertainty"),
            output_dir=result.get("output_dir"),
            calibration_config_form_data=base_form,
            exported_file_path=None,
            parent_checkpoint_path=None,
            parent_card_uri=None,
            parent_activity_uri=None,
        )
