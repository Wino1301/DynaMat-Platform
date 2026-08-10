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
import tempfile
import threading
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QThread, pyqtSignal

from ..constants import DYN_NS

if TYPE_CHECKING:
    from ..state.calibration_state import CalibrationState

logger = logging.getLogger(__name__)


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
    created_by : str or None
        Current user URI for provenance stamps on every member.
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
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._om = ontology_manager
        self._created_by = created_by

        #: Cancellation hook — shared with each member's trainer, so a
        #: stop lands mid-epoch, and polled again between members.
        self.stop_requested = threading.Event()

        #: The current member's live ``epoch_metrics.csv`` — the page's
        #: progress poll reads this, same as on :class:`TrainingWorker`.
        self.active_csv_path: Path | None = None

    def run(self) -> None:  # noqa: D102 - QThread contract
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
            member_dir = Path(tempfile.mkdtemp(prefix="jcpinn_campaign_"))

            try:
                result = run_single_calibration(
                    self._state.dataset, member_cfg, member_dir, device,
                    stop_event=self.stop_requested,
                    on_csv_path=lambda p: setattr(
                        self, "active_csv_path", p,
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

            summary = (result.get("assessment") or {}).get("summary") or {}
            member_state = self._member_state(member_cfg, result)
            try:
                destination = export_campaign_member(
                    member_state, self._om, created_by=self._created_by,
                )
            except CampaignExportBlocked as exc:
                row = build_report_row(
                    seed, None, "export_blocked", summary=summary,
                    detail="; ".join(exc.reasons),
                )
            except Exception as exc:
                logger.exception(
                    "Campaign member seed=%d export crashed.", seed,
                )
                row = build_report_row(
                    seed, None, "export_blocked", summary=summary,
                    detail=f"{exc}",
                )
            else:
                row = build_report_row(
                    seed, Path(destination).name, "exported",
                    summary=summary,
                )
                last_result = result
                last_destination = Path(destination)
            report.append(row)
            self.member_finished.emit(row)

        return {
            "report": report,
            "last_result": last_result,
            "last_destination": (
                str(last_destination) if last_destination else None
            ),
            "stopped_early": stopped,
        }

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
