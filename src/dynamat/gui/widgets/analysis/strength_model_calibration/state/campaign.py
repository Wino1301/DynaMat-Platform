"""Unattended per-member export + report rows for a seed campaign.

Role
----
A campaign trains N single-seed runs back to back; nobody clicks
through the Export page N times.  This module is the headless
equivalent of that page's validate-first / write-on-pass pipeline,
one member at a time:

0. the Surface Physicality verdict, when the campaign asked for it
   (``discard_failing_gate``) — checked before anything is claimed or
   written, so a refused member costs no run number.
1. :func:`claim_calibration_slot` — next free ``single_seed/NNN``
   slot, *reserved by creating the directory* so concurrent campaigns
   on one workstation cannot be handed the same number (members
   export sequentially within a campaign, so it still lands
   contiguous numbers).
2. :func:`prepare_calibration_artefacts` — cards written into the
   member's staged tree under the destination's name/URIs.
3. :func:`verify_staged_artefacts` — card-vs-checkpoint pre-flight.
4. :func:`validate_export_tree` — the same per-file SHACL closure the
   Export page runs.
5. :func:`finalize_calibration_export` — staged tree promoted to the
   slot.

Any pre-flight issue or SHACL violation raises
:class:`CampaignExportBlocked` *before* finalize, so a non-conforming
member never reaches the calibration tree — it is recorded on the
campaign report instead, and its staged temp tree is left on disk for
diagnosis.  The same exception carries the optional gate discard
(step 0), which the worker tells apart by its reason prefix so the
report can call it ``gate_discarded`` rather than a block.

``mark as active`` is never set by a campaign: members are candidate
ensemble inputs, not deliverables.

The report row (:func:`build_report_row`) is the campaign's verdict
record — seed, slot, status, the Surface Physicality gate criteria
(read from the assessment summary's ``surface_`` keys) and the two
headline fit metrics.  Rows render on the Export page's Campaign
Report tab; the durable record is each member's card (the DQV gate
measurements), not this dict.

Ontology Terms
--------------
None directly — everything RDF flows through
:mod:`.calibration_writer`; the gate values quoted on the report were
computed by ``evaluate_surface_gate`` during assessment.

Related Modules
---------------
- :mod:`..workers.campaign_worker` — drives this per member.
- :mod:`._export_validation` — the shared SHACL gate.
- :mod:`.calibration_writer` — destination/prepare/finalize.
- :mod:`._artefact_preflight` — :func:`verify_staged_artefacts`.

Public API
----------
- :func:`export_campaign_member`
- :func:`build_report_row`
- :func:`phase1_note`
- :class:`CampaignExportBlocked`
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Light: config imports no torch.
from dynamat.models.calibration.pinn.core.config import (
    PHASE1_THERMAL_RATIO_LIMIT,
)

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

    from .calibration_state import CalibrationState

logger = logging.getLogger(__name__)

#: Report-row keys quoting the assessment summary, in display order.
#: ``surface_gate_passed`` is the keep/discard verdict; the rest let
#: the operator see WHY without opening the run.
_SUMMARY_KEYS: tuple[str, ...] = (
    "surface_gate_passed",
    "surface_rate_inversions",
    "surface_max_inversion_depth_mpa",
    "surface_rate_spread_frac",
    "surface_f_rate_fall",
    "surface_f_temp_ratio",
    "surface_f_temp_rebound",
    "surface_delta_swing_mpa",
    "surface_delta_dominance",
    "surface_delta_nonlinearity",
    "surface_delta_rate_order",
    "surface_delta_strain_reversal",
    "surface_delta_band_crossings",
    "surface_delta_knee_share",
    "surface_backbone_rate_share",
    "surface_backbone_strain_share",
    "surface_forward_bias_share",
    "surface_forward_bias_mpa",
    "surface_solver_rmse_mpa",
    "surface_solver_fast_rmse_ratio",
    "surface_solver_early_rate_trend",
    "surface_solver_late_rate_trend",
    "surface_phase1_thermal_ratio",
    "RMSE_median",
    "CCC_median",
)


def phase1_note(
    ratio: float | None,
    stopped: bool = False,
    limit: float | None = PHASE1_THERMAL_RATIO_LIMIT,
) -> str:
    """Report-row text for a member the Phase-1 check flagged.

    Parameters
    ----------
    ratio : float or None
        The member's Phase-1 temperature-branch ratio
        (``surface_phase1_thermal_ratio``); ``None`` / NaN when unread.
    stopped : bool, default False
        Whether training stopped at the check ("Stop at Phase-1 Swap"
        on) rather than continuing past it.
    limit : float or None, default PHASE1_THERMAL_RATIO_LIMIT
        The limit the member was checked against — its config's
        ``phase1_thermal_ratio_limit``.  ``None``: not checked.

    Returns
    -------
    str
        Empty when the ratio is unread, the member was not checked, or
        the ratio is at or below *limit*; otherwise one sentence giving
        the reading, the limit and what happened.
    """
    if limit is None or not isinstance(ratio, (int, float)) or not ratio > limit:
        return ""
    head = (
        f"Phase-1 check: temperature branch rose {ratio:.1f}x over the "
        f"T* box (limit {limit:g})"
    )
    if stopped:
        return f"{head}; training stopped at the end of Phase 1"
    return f"{head}; trained on (Stop at Phase-1 Swap is off)"


class CampaignExportBlocked(RuntimeError):
    """A member's artefacts failed the pre-flight or SHACL gate.

    Carries the individual reasons so the campaign report can show
    them; the member's staged tree is left in place for diagnosis.
    """

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons) or "export blocked")
        self.reasons = list(reasons)


def export_campaign_member(
    member_state: "CalibrationState",
    ontology_manager: "OntologyManager",
    created_by: str | None = None,
    discard_failing_gate: bool = False,
) -> Path:
    """Export one trained campaign member, validate-first.

    Parameters
    ----------
    member_state : CalibrationState
        A per-member clone of the wizard state: ``training_result`` /
        ``assessment`` / ``uncertainty`` / ``output_dir`` hold this
        member's artefacts and ``training_config.seed`` its seed.
        Mutated exactly like an interactive export would be
        (``exported_file_path`` stamped by finalize) — pass a clone,
        never the live wizard state.
    ontology_manager : OntologyManager
        Namespace resolution for the writers + the SHACL contract.
    created_by : str
        Current user URI for the provenance stamps and the activity's
        ``dyn:hasUser``.  Required: the writer raises ``ValueError``
        without it.
    discard_failing_gate : bool, default False
        When true, refuse a member whose assessment recorded
        ``surface_gate_passed == 0.0`` (``dyn:hasDiscardFailingMembers``).
        The default keeps every member and lets its card carry the
        verdict, which is what makes a later threshold change
        re-evaluable against the failures' checkpoints.

        A *missing* gate value never discards: an unevaluable gate is
        "unknown", not "failed", and dropping artefacts on a reading
        the assessor could not produce would be the one irreversible
        way to be wrong here.

    Returns
    -------
    pathlib.Path
        The finalized run folder (``single_seed/<run_name>/``).

    Raises
    ------
    CampaignExportBlocked
        The gate refused the member (when *discard_failing_gate*), or
        pre-flight issues / SHACL violations; nothing was finalized.
    """
    from ._artefact_preflight import verify_staged_artefacts
    from ._export_validation import validate_export_tree
    from .calibration_writer import (
        claim_calibration_slot,
        finalize_calibration_export,
        log_wall_time,
        prepare_calibration_artefacts,
    )

    # Checked BEFORE the slot is claimed: a discarded member must not
    # burn a run number, or the campaign's contiguous numbering turns
    # into a sequence with holes whose meaning nothing records.
    if discard_failing_gate:
        summary = (member_state.assessment or {}).get("summary") or {}
        gate = summary.get("surface_gate_passed")
        if gate == 0.0:
            raise CampaignExportBlocked([
                "surface gate: member failed the Surface Physicality "
                "check and 'Discard Gate Failures' is on — artefacts "
                "dropped, verdict kept on the campaign report"
            ])

    # Every stage under a wall-time log: a campaign pays this whole
    # gate once per member, back to back, so "where did the gap
    # between seeds go?" must be answerable from the app log alone.
    #
    # The slot is CLAIMED (directory created) rather than merely
    # resolved: concurrent campaigns on one workstation finish members
    # in near lockstep, and a resolve-only allocation hands both the
    # same number — after which finalize interleaves their files.
    with log_wall_time("campaign_export.claim"):
        destination = claim_calibration_slot(
            member_state, ontology_manager=ontology_manager,
        )

    try:
        staged = prepare_calibration_artefacts(
            member_state, ontology_manager,
            destination=destination, is_active=False, created_by=created_by,
        )

        with log_wall_time("campaign_export.preflight"):
            issues = verify_staged_artefacts(staged, Path(destination).name)
        if issues:
            raise CampaignExportBlocked(
                [f"pre-flight: {issue}" for issue in issues]
            )

        with log_wall_time("campaign_export.shacl"):
            violations: list[str] = []
            for path, result in validate_export_tree(
                staged, ontology_manager,
            ).items():
                for v in getattr(result, "violations", []):
                    violations.append(f"SHACL {path.name}: {v.message}")
        if violations:
            raise CampaignExportBlocked(violations)
    except Exception:
        # Release the reservation so the number is not burned by a
        # member that never shipped.  ``rmdir`` only succeeds on an
        # empty directory, so a partially-written slot is left alone
        # for diagnosis rather than deleted.
        try:
            destination.rmdir()
        except OSError:
            logger.debug(
                "Claimed slot %s not empty; leaving it in place.",
                destination.name,
            )
        raise

    return finalize_calibration_export(member_state, destination)


def build_report_row(
    seed: int,
    run_name: str | None,
    status: str,
    summary: dict[str, Any] | None = None,
    detail: str = "",
) -> dict[str, Any]:
    """One campaign-report row: seed, slot, verdict, and the gate criteria.

    Parameters
    ----------
    seed : int
        The member's training seed.
    run_name : str or None
        Finalized slot name (``JCPINN_SS316_006``); ``None`` when the
        member never reached a slot (training failed, export blocked).
    status : str
        ``"exported"`` / ``"stopped"`` / ``"train_failed"`` /
        ``"export_blocked"`` / ``"gate_discarded"`` (the member failed
        the surface gate and the campaign was asked to drop such
        members — a deliberate outcome, not an error) /
        ``"phase1_discarded"`` (the same request, met earlier: the
        Phase-1 check flagged the member and training stopped there).
    summary : dict or None
        The member's assessment summary.  The ``surface_`` gate keys
        may be absent ("gate unknown") — quoted as ``None``, never
        fabricated.
    detail : str
        Free-text context (block reasons, traceback tail).

    Returns
    -------
    dict
        ``{"seed", "run_name", "status", "detail"}`` plus one key per
        :data:`_SUMMARY_KEYS` entry.
    """
    summary = summary or {}
    row: dict[str, Any] = {
        "seed": int(seed),
        "run_name": run_name,
        "status": status,
        "detail": detail,
    }
    for key in _SUMMARY_KEYS:
        value = summary.get(key)
        row[key] = float(value) if isinstance(value, (int, float)) else None
    return row
