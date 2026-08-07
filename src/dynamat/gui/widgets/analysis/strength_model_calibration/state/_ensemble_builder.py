"""Assemble a post-hoc ensemble state from existing single-seed runs.

Role
----
Backend of the launcher's Build Ensemble action (the eligibility
gate is :mod:`._ensemble_eligibility`; this module runs *after* the
selection passed it).  Given N already-exported single-seed run
folders, it produces a fully-populated :class:`CalibrationState`
whose ``training_result`` is an
:class:`~dynamat.models.calibration.pinn.ensemble.runner.EnsembleResult`
— the same shape a freshly-trained or reloaded ensemble carries — so
wizard pages 4-11 render without knowing the ensemble was assembled
rather than trained.

The assembly:

1. Reads the shared run configuration off the first member (the
   eligibility blockers guarantee material / bounds / model /
   architecture / fixed-params agree; divergent soft config was
   confirmed by the user).
2. Reloads the **union** dataset: a test is excluded only when every
   member excluded it (intersection of ``dyn:hasExcludedTest``), so
   consensus metrics describe all data any member saw.
3. Re-derives every member at one snapshot stage via
   :func:`~dynamat.models.calibration.pinn.ensemble.snapshot.rederive_ensemble_snapshot`
   — against **staged checkpoint copies**, never the member folders:
   :func:`~dynamat.models.calibration.pinn.assessment.snapshot.rederive_snapshot`
   writes ``assessment/`` + ``surfaces/`` CSVs into its run dir in
   place, and a member's exported CSVs describe *its own* run, which
   a union-dataset re-assessment would silently falsify.
4. Reconstructs per-member :class:`SeedResult` objects from the real
   folders (epoch history, JSON identity) and patches them with the
   staged snapshot's network / head / assessment / uncertainty —
   the same patch the ensemble runner applies after training.
5. Aggregates the consensus (component-wise parameter medians +
   pointwise surface medians + consensus re-assessment), so a built
   ensemble never has the empty-consensus gap a *loaded* one has.

Ontology Terms
--------------
Reads only (via :mod:`._run_folder_loader` helpers):
``dyn:forMaterial``, ``dyn:usedJCBounds`` / ``dyn:usedZABounds``,
``dyn:hasMethod``, ``dyn:hasCalibrationConfig`` (+ criteria, batch
filter, ``dyn:hasExcludedTest``, ``dyn:hasSurfaceTstarRef``),
``dyn:hasHyperparameterConfig``.  Writing happens at export
(``prov:hadMember`` to the member cards — see
:meth:`CalibrationState.is_posthoc_ensemble`).

Related Modules
---------------
- :mod:`._ensemble_eligibility` — the selection gate; its profiles
  supply the member card/activity URIs recorded on the state.
- :mod:`._run_folder_loader` — every TTL reader reused here, so the
  built state cannot drift from what Load reconstructs.
- :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` — the
  re-derivation + consensus engine.
- :mod:`..workers.ensemble_build_worker` — QThread wrapper that runs
  :func:`build_posthoc_ensemble_state` off the GUI thread.

Public API
----------
- :func:`build_posthoc_ensemble_state`
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import DYN_NS
from ._ensemble_eligibility import profile_member_run
from ._run_folder_loader import (
    _ctx_from_dataset,
    _find_parameter_card_subject,
    _find_subject_of_type,
    _locate_activity_ttl,
    _locate_parameter_card,
    _parse_batch_filter,
    _parse_calibration_config,
    _parse_hyperparameter_config,
    _parse_quality_assessment_criteria,
    _parse_quality_measurement_criteria,
    _read_material_uri,
    _read_method_uri,
    _read_used_bounds,
    _reconstruct_pinn_training_config,
    _reconstruct_seed_results,
    _reload_dataset,
    _resolve_material_label,
    _resolve_run_model,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .calibration_state import CalibrationState

logger = logging.getLogger(__name__)

_TSTAR_REF_KEY = f"{DYN_NS}hasSurfaceTstarRef"


def build_posthoc_ensemble_state(
    member_dirs: list[Path] | list[str],
    ontology_manager: Any,
    stage: str | None = None,
    device: str = "cpu",
    staging_root: Path | None = None,
    on_seed: Any = None,
) -> "CalibrationState":
    """Build a wizard state aggregating ``member_dirs`` post hoc.

    Parameters
    ----------
    member_dirs : list[pathlib.Path or str]
        Exported single-seed run folders, in selection order.  The
        caller has already vetted them through
        :func:`._ensemble_eligibility.evaluate_ensemble_selection`.
    ontology_manager : OntologyManager
        For material-label resolution + dataset reload.
    stage : str or None, default None
        Snapshot stage to re-derive every member at.  ``None`` honours
        the members: when every member's exported artefacts describe
        one stage (``export_snapshot``), that stage is used — the
        rederived heads then agree with the member cards to float32,
        which is what the export pre-flight's consensus check
        verifies.  Mixed member stages fall back to
        :data:`~dynamat.models.calibration.pinn.ensemble.snapshot.DEFAULT_ENSEMBLE_STAGE`
        (surfaced as an eligibility warning; such an export may still
        be blocked by the consensus pre-flight, since the member
        cards genuinely describe different networks).  Members
        without the chosen checkpoint fall back to ``final`` per seed
        (the standard latch-missed rule).
    device : str, default "cpu"
        Torch device for the re-derivation.
    staging_root : pathlib.Path or None, default None
        Directory for the staged checkpoint copies + re-derived
        artefacts.  ``None`` creates a fresh temp directory — the
        same lifecycle as a fresh ensemble training's staging tree.
    on_seed : callable or None, default None
        Progress callback ``(index, total, seed_dir)`` forwarded to
        the re-derivation loop.

    Returns
    -------
    CalibrationState
        Ensemble-shaped state: ``training_result`` is an
        :class:`EnsembleResult` with the recomputed consensus,
        ``ensemble_members`` records the member identities for the
        export writer, ``posthoc_bundle`` the snapshot bundle, and
        ``output_dir`` the staging root.

    Raises
    ------
    RuntimeError
        A member could not be reconstructed — post-hoc ensembles do
        not silently shrink (unlike the lenient reload path, where a
        missing member is survivable).
    """
    from rdflib import Graph

    from dynamat.models.calibration.pinn.assessment.run_battery import (
        resolve_run_file,
    )
    from dynamat.models.calibration.pinn.ensemble.snapshot import (
        DEFAULT_ENSEMBLE_STAGE,
        FALLBACK_STAGE,
        rederive_ensemble_snapshot,
    )

    from .calibration_state import CalibrationState

    member_dirs = [Path(d) for d in member_dirs]
    if not member_dirs:
        raise ValueError("build_posthoc_ensemble_state: no members given.")

    profiles = [profile_member_run(d) for d in member_dirs]
    if stage is None:
        member_stages = {p.snapshot_stage for p in profiles}
        stage = (
            member_stages.pop() if len(member_stages) == 1
            else DEFAULT_ENSEMBLE_STAGE
        )

    # Shared configuration off the first member — blockers guarantee
    # the fields that must agree do; the rest was user-confirmed.
    first_dir = member_dirs[0]
    activity_path, _ = _locate_activity_ttl(first_dir)
    activity_graph = Graph()
    activity_graph.parse(str(activity_path), format="turtle")
    card_path = _locate_parameter_card(first_dir, is_ensemble=False)
    card_graph = Graph()
    card_graph.parse(str(card_path), format="turtle")
    card_uri = _find_parameter_card_subject(
        card_graph, ttl_path=card_path, is_ensemble=False,
    )
    run_model = _resolve_run_model(card_graph, card_uri)
    activity_uri = _find_subject_of_type(
        activity_graph,
        _dyn_uri(run_model.activity_class),
        ttl_path=activity_path,
    )

    method_uri = _read_method_uri(activity_graph, activity_uri)
    material_uri = _read_material_uri(card_graph, card_uri)
    material_name = _resolve_material_label(ontology_manager, material_uri)
    bounds_uri = _read_used_bounds(activity_graph, activity_uri)
    config_form_data = _parse_calibration_config(activity_graph, activity_uri)
    qm_criteria = _parse_quality_measurement_criteria(
        activity_graph, activity_uri,
    )
    qa_criteria = _parse_quality_assessment_criteria(
        activity_graph, activity_uri,
    )
    batch_uris = _parse_batch_filter(activity_graph, activity_uri)
    pinn_form_data, simplified_form_data = _parse_hyperparameter_config(
        activity_graph, activity_uri, method_uri,
    )

    # Union dataset: drop a test only when EVERY member dropped it.
    exclusion_sets = [set(p.excluded_test_uris) for p in profiles]
    common_excluded = (
        sorted(set.intersection(*exclusion_sets)) if exclusion_sets else []
    )

    dataset = _reload_dataset(
        ontology_manager, material_uri, config_form_data,
        qm_criteria, qa_criteria, model_family=run_model.family,
        batch_uris=batch_uris,
        excluded_test_uris=common_excluded or None,
        bounds_uri=bounds_uri,
    )
    model = getattr(dataset, "model", None) or run_model
    ctx = _ctx_from_dataset(dataset)

    training_config = _reconstruct_pinn_training_config(
        pinn_form_data, json_data={},
    )

    seed_results = _reconstruct_seed_results(
        member_dirs, training_config, method_uri, model, ctx,
    )
    if len(seed_results) != len(member_dirs):
        raise RuntimeError(
            f"Only {len(seed_results)} of {len(member_dirs)} members "
            "could be reconstructed; a post-hoc ensemble must not "
            "silently shrink.  Check the logs for the failing folder.",
        )

    # Staged checkpoint copies — the re-derivation writes assessment/
    # + surfaces/ CSVs beside the checkpoint it reads, and those
    # writes must never land in the members' exported folders.
    if staging_root is None:
        staging_root = Path(tempfile.mkdtemp(prefix="dynamat_posthoc_ens_"))
    staged_dirs: list[Path] = []
    for index, (member_dir, profile) in enumerate(
        zip(member_dirs, profiles), start=1,
    ):
        staged = staging_root / f"member_{index:02d}"
        staged.mkdir(parents=True, exist_ok=True)
        # The build stage + the always-present fallback + the stage
        # the member's own artefacts describe (needed by the export
        # pre-flight's per-member head-vs-snapshot check).
        for tag in dict.fromkeys(
            (stage, FALLBACK_STAGE, profile.snapshot_stage),
        ):
            source = resolve_run_file(member_dir, f"checkpoint_{tag}.pt")
            if source is not None:
                shutil.copy2(source, staged / f"checkpoint_{tag}.pt")
        # Bare-named copies of the member's activity TTL + JSON card
        # make each staged dir a verifiable run for the export
        # pre-flight (architecture + head-vs-snapshot + consensus
        # checks) without it ever touching the member folder.
        for basename in ("calibration_activity.ttl", "training_card.json"):
            source = resolve_run_file(member_dir, basename)
            if source is not None:
                shutil.copy2(source, staged / basename)
        staged_dirs.append(staged)

    tstar_ref = (config_form_data or {}).get(_TSTAR_REF_KEY)
    bundle = rederive_ensemble_snapshot(
        staged_dirs, stage, dataset,
        config=training_config, device=device, model=model, ctx=ctx,
        tstar_ref=tstar_ref, on_seed=on_seed,
    )

    # Patch each reconstructed SeedResult with its snapshot — the
    # exact substitution EnsembleRunner._run_single_seed performs
    # after training, plus re-pointing output_dir at the staged copy
    # so any later snapshot rebuild stays out of the member folders.
    for seed_result, snapshot, staged in zip(
        seed_results, bundle.seeds, staged_dirs,
    ):
        result = seed_result.training_result
        result.network = snapshot.bundle.network
        result.parameter_layer = snapshot.bundle.parameter_layer
        result.jc_params = snapshot.bundle.jc_params
        result.sigmoid_values = snapshot.bundle.sigmoid_values
        seed_result.assessment = snapshot.bundle.assessment or {}
        seed_result.uncertainty = snapshot.bundle.uncertainty or {}
        seed_result.snapshot_stage = snapshot.stage
        seed_result.snapshot_epoch = snapshot.bundle.epoch
        seed_result.output_dir = staged

    training_result = _build_ensemble_result(
        seed_results, bundle, staging_root,
    )

    # Record the effective stage so the export writes an honest
    # dyn:hasExportSnapshot (mirrors the runner's effective-stage rule).
    config_form_data = dict(config_form_data or {})
    config_form_data[f"{DYN_NS}hasExportSnapshot"] = bundle.effective_stage()

    if pinn_form_data is not None:
        pinn_form_data.setdefault(f"{DYN_NS}hasEnsembleEnabled", True)
        pinn_form_data.setdefault(
            f"{DYN_NS}hasEnsembleMemberCount", len(seed_results),
        )

    members = [
        {
            "run_dir": p.run_dir,
            "run_name": p.run_name,
            "card_uri": p.card_uri,
            "activity_uri": p.activity_uri,
        }
        for p in profiles
    ]

    logger.info(
        "Built post-hoc ensemble state from %d members (%s) at stage %s.",
        len(members), [m["run_name"] for m in members],
        bundle.stage_summary(),
    )

    return CalibrationState(
        material_uri=material_uri,
        material_name=material_name,
        method_uri=method_uri,
        selected_method_uris=[],
        quality_measurement_criteria=qm_criteria,
        quality_assessment_criteria=qa_criteria,
        batch_uris=batch_uris,
        excluded_test_uris=common_excluded or None,
        calibration_config_form_data=config_form_data,
        selected_bounds_uri=bounds_uri,
        dataset=dataset,
        ensemble_enabled=True,
        ensemble_size=len(seed_results),
        pinn_form_data=pinn_form_data,
        simplified_form_data=simplified_form_data,
        training_config=training_config,
        training_result=training_result,
        assessment=None,
        uncertainty=None,
        output_dir=staging_root,
        ensemble_members=members,
        posthoc_bundle=bundle,
    )


def _dyn_uri(prefixed: str):
    """Resolve a ``dyn:LocalName`` prefixed string to a full URIRef."""
    from rdflib import URIRef
    return URIRef(f"{DYN_NS}{prefixed.split(':', 1)[1]}")


def _build_ensemble_result(seed_results, bundle, staging_root: Path):
    """Shape the snapshot bundle into a runner-compatible EnsembleResult.

    Field-for-field mirror of what
    :meth:`EnsembleRunner._aggregate` + the run-folder loader's
    ensemble branch produce; the ``_ensemble_`` URI placeholders
    follow the runner's convention so the export step can mint real
    run names the same way it does for a fresh ensemble.
    """
    from dynamat.models.calibration.pinn.ensemble.runner import EnsembleResult

    return EnsembleResult(
        seed_results=seed_results,
        consensus_params=bundle.consensus_params,
        consensus_se=bundle.consensus_se,
        param_iqr=bundle.param_iqr,
        param_spread=bundle.param_spread,
        surface_uncertainty=bundle.surface_uncertainty,
        adequacy_concordance=bundle.adequacy_concordance,
        median_seed_index=bundle.median_seed_index,
        output_dir=staging_root,
        activity_id="_ensemble_CalibActivity",
        card_id="_ensemble_CalibCard",
        snapshot_stage=bundle.requested_stage,
        aggregated_seed_indices=list(bundle.aggregated_seed_indices),
        excluded_seed_indices=list(bundle.excluded_seed_indices),
        consensus_assessment=bundle.consensus_assessment,
        consensus_flags=bundle.consensus_flags,
        consensus_flag_m=bundle.consensus_flag_m,
    )
