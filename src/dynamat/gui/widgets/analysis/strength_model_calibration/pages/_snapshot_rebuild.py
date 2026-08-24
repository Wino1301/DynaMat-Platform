"""Shared snapshot-rebuild plumbing for the wizard's diagnostic pages.

Role
----
A run is many networks.  Which one its artefacts describe is a single
*global* wizard fact — recorded as ``dyn:hasExportSnapshot`` on the
calibration config — because re-deriving a snapshot replaces
``state.assessment`` / ``state.uncertainty`` wholesale and repatches
the :class:`TrainingResult`.  Every page that surfaces those objects
(Model Assessor, Residual Overlay, Export) therefore moves together.

This module holds the page-agnostic half of that action so more than
one page can offer it without a second notion of "current stage"
appearing:

- :func:`launch_rebuild` — the guards (dataset loaded, seed folders
  resolvable) plus worker construction.
- :func:`apply_single_seed_bundle` / :func:`apply_ensemble_bundle` —
  the state mutation, returning ``(stage, detail)`` for the status
  line.
- :func:`record_stage` — pins the resolved stage (and optionally the
  surface T*_ref) onto ``calibration_config_form_data``.

Each page keeps its own UI refresh: the Export page repopulates the
parameter card and reveals Re-export, the Residual Overlay page
reloads its per-test table and plot.  Only the state transition is
shared, which is exactly the part that must not diverge.

Ontology Terms
--------------
- ``dyn:hasExportSnapshot`` — stage tag the run's artefacts describe.
- ``dyn:hasSurfaceTstarRef`` — reference homologous temperature the
  regenerated σ slices were drawn at.

Related Modules
---------------
- :mod:`..workers.snapshot_rebuild_worker` — the QThread wrapper.
- :mod:`dynamat.models.calibration.pinn.assessment.snapshot` —
  :func:`rederive_snapshot`, the engine.
- :mod:`..workers.training_worker` — ``_resolve_deliverable`` is the
  fresh-run mirror of the same derivation.

Public API
----------
- :func:`launch_rebuild`
- :func:`apply_single_seed_bundle`
- :func:`apply_ensemble_bundle`
- :func:`record_stage`
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import DYN_NS

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.assessment.snapshot import SnapshotBundle
    from dynamat.models.calibration.pinn.ensemble.snapshot import (
        EnsembleSnapshotBundle,
    )

    from ..state.calibration_state import CalibrationState

logger = logging.getLogger(__name__)

#: Shown when a page offers the rebuild without a loaded dataset.
_NO_DATASET_MESSAGE = (
    "The run's dataset is not loaded — cannot re-run the assessors.  "
    "Load the run through the launcher (which reloads the dataset with "
    "the run's own window settings) and try again."
)

#: Shown when an ensemble's per-seed folders cannot be resolved.
_NO_SEEDS_MESSAGE = (
    "This ensemble's per-seed run folders could not be resolved, so "
    "there is nothing to re-derive.  Load the ensemble through the "
    "launcher (which resolves each prov:hadMember card back to its "
    "single_seed/ folder) and try again."
)


def launch_rebuild(
    page: Any, stage: str, tstar_ref: float, seed_dirs: list[Path] | None,
) -> Any | None:
    """Construct and start a :class:`SnapshotRebuildWorker`, or warn.

    Guards first: the assessors need the dataset, and an ensemble
    rebuild needs its per-seed folders.  Both failure modes are user
    error with a clear remedy (load the run through the launcher), so
    they surface as warnings rather than exceptions.

    The caller owns signal wiring — each page connects its own
    ``finished_ok`` / ``finished_error`` / ``progress`` handlers, since
    what happens after the state transition is page-specific.

    Parameters
    ----------
    page : BaseWizardPage
        Host page.  Read for ``state`` and ``show_warning``; also
        becomes the worker's Qt parent.
    stage : str
        Stage tag to re-derive from.
    tstar_ref : float
        Reference homologous temperature for the regenerated σ slices.
    seed_dirs : list of pathlib.Path or None
        Per-seed folders for an ensemble rebuild; ``None`` for
        single-seed.

    Returns
    -------
    SnapshotRebuildWorker or None
        The started worker, or ``None`` when a guard fired.
    """
    state = page.state
    if state.dataset is None:
        page.show_warning("No Dataset", _NO_DATASET_MESSAGE)
        return None
    if state.is_ensemble() and not seed_dirs:
        page.show_warning("No Seed Folders", _NO_SEEDS_MESSAGE)
        return None

    from ..state._run_folder_loader import _ctx_from_dataset
    from ..workers.snapshot_rebuild_worker import SnapshotRebuildWorker

    worker = SnapshotRebuildWorker(
        run_dir=Path(state.output_dir),
        stage=stage,
        dataset=state.dataset,
        training_config=state.training_config,
        model=state.model,
        ctx=_ctx_from_dataset(state.dataset),
        tstar_ref=tstar_ref,
        seed_dirs=seed_dirs or None,
        parent=page,
    )
    worker.start()
    return worker


def apply_single_seed_bundle(
    state: "CalibrationState", bundle: "SnapshotBundle",
) -> tuple[str, str]:
    """Patch state from a :class:`SnapshotBundle`; return ``(stage, detail)``."""
    tr = state.training_result
    if tr is not None:
        tr.network = bundle.network
        tr.parameter_layer = bundle.parameter_layer
        tr.jc_params = dict(bundle.jc_params)
        if bundle.sigmoid_values:
            tr.sigmoid_values = dict(bundle.sigmoid_values)
    state.assessment = bundle.assessment
    state.uncertainty = bundle.uncertainty
    return bundle.stage, f"epoch {bundle.epoch}"


def apply_ensemble_bundle(
    state: "CalibrationState", bundle: "EnsembleSnapshotBundle",
) -> tuple[str, str]:
    """Patch state from an :class:`EnsembleSnapshotBundle`.

    Every field the ensemble result carries is replaced from the
    re-derived bundle — per-seed networks, heads, assessments and
    uncertainties, then the consensus and the three DQV metrics
    recomputed from them.  Patching the seed results rather than only
    the consensus matters: the diagnostic pages read
    ``seed_results[i].training_result.network``, so a consensus-only
    patch would leave every plot on the final epoch while the card
    claimed otherwise — the split at ensemble scale.

    The seed *cards* on disk are rewritten separately, at export time
    (``ExportPage._rewrite_ensemble_seed_cards``), because a fresh
    run's cards are written from the snapshot already and only a
    loaded run needs the retrofit.

    Parameters
    ----------
    state : CalibrationState
        Patched in place.
    bundle : EnsembleSnapshotBundle
        The re-derived ensemble, as produced by
        :func:`~dynamat.models.calibration.pinn.ensemble.snapshot.aggregate_snapshot_consensus`.

    Returns
    -------
    tuple of (str, str)
        ``(stage, detail)`` for the status line, following this module's
        convention.  The stage is the *effective* one — what
        ``dyn:hasExportSnapshot`` records — so a rebuild where the latch
        fired in no seed reports ``final`` rather than claiming the
        stage that was asked for.
    """
    result = state.training_result
    if result is None:
        return bundle.requested_stage, "no ensemble result on state"

    seed_results = getattr(result, "seed_results", None) or []
    for seed_result, snapshot in zip(seed_results, bundle.seeds):
        tr = getattr(seed_result, "training_result", None)
        if tr is not None:
            tr.network = snapshot.bundle.network
            tr.parameter_layer = snapshot.bundle.parameter_layer
            tr.jc_params = dict(snapshot.jc_params)
            if snapshot.bundle.sigmoid_values:
                tr.sigmoid_values = dict(snapshot.bundle.sigmoid_values)
        seed_result.assessment = snapshot.bundle.assessment or {}
        seed_result.uncertainty = snapshot.bundle.uncertainty or {}
        seed_result.snapshot_stage = snapshot.stage
        seed_result.snapshot_epoch = snapshot.bundle.epoch

    result.consensus_params = dict(bundle.consensus_params)
    result.consensus_se = dict(bundle.consensus_se)
    result.param_iqr = dict(bundle.param_iqr)
    result.param_spread = bundle.param_spread
    result.surface_uncertainty = bundle.surface_uncertainty
    result.adequacy_concordance = bundle.adequacy_concordance
    result.median_seed_index = bundle.median_seed_index
    result.snapshot_stage = bundle.requested_stage
    # Consensus-integrity fields (2026-08-05): stage-filtered
    # aggregation subset, majority flags, and the consensus vector's
    # own constitutive-vs-data assessment.  getattr defaults keep a
    # stale bundle (pickled worker result from an older build) from
    # raising here.
    result.aggregated_seed_indices = list(
        getattr(bundle, "aggregated_seed_indices", []) or []
    )
    result.excluded_seed_indices = list(
        getattr(bundle, "excluded_seed_indices", []) or []
    )
    result.consensus_assessment = dict(
        getattr(bundle, "consensus_assessment", {}) or {}
    )
    result.consensus_flags = dict(
        getattr(bundle, "consensus_flags", {}) or {}
    )
    result.consensus_flag_m = getattr(bundle, "consensus_flag_m", "unknown")

    # The ensemble has no single ``state.assessment``; Page 12's
    # summary falls back to the median seed's, which the loop above
    # just replaced.
    state.assessment = None
    state.uncertainty = None
    # The *effective* stage is what dyn:hasExportSnapshot records: a
    # rebuild where the latch fired in no seed is uniformly 'final' and
    # must not claim otherwise.
    return bundle.effective_stage(), bundle.stage_summary()


def apply_bundle(
    state: "CalibrationState", bundle: Any,
) -> tuple[str, str]:
    """Dispatch to the ensemble or single-seed applier by run shape."""
    if state.is_ensemble():
        return apply_ensemble_bundle(state, bundle)
    return apply_single_seed_bundle(state, bundle)


def record_stage(
    state: "CalibrationState", stage: str, tstar_ref: float | None = None,
) -> None:
    """Pin the derived stage (and σ-slice T*_ref) onto the config form.

    ``dyn:hasExportSnapshot`` is the wizard's single record of which
    network the artefacts describe; the Export page's "Artefacts
    describe: …" line and its pending-rebuild gate both read it back.
    """
    if state.calibration_config_form_data is None:
        state.calibration_config_form_data = {}
    state.calibration_config_form_data[f"{DYN_NS}hasExportSnapshot"] = stage
    if tstar_ref is not None:
        state.calibration_config_form_data[
            f"{DYN_NS}hasSurfaceTstarRef"
        ] = tstar_ref


def current_stage(state: "CalibrationState") -> str:
    """Stage the artefacts currently describe, defaulting to ``"final"``."""
    return (
        (state.calibration_config_form_data or {}).get(
            f"{DYN_NS}hasExportSnapshot"
        ) or "final"
    )
