"""Build an ensemble by merging already-exported single-seed runs.

Role
----
An ensemble is a **median over independently trained networks**, and
nothing about that requires the members to have been trained in one
sitting.  This module forms an ensemble from N runs that already exist
on disk under ``<material>/single_seed/``: it reconstructs each run,
runs the same aggregation the inline runner used, and writes the
ensemble-level artefacts into a fresh ``<material>/ensemble/<run>/``
slot.

Why this replaces the inline path
---------------------------------
The previous design trained N seeds inside one ensemble run, writing
them into ``seed_NN/`` sub-folders of a staging tree with placeholder
URIs (``_seed_<N>_CalibCard``), which the export step then scattered
out to ``single_seed/`` siblings and rewrote to final URIs.  Merging
removes that entire round trip: the members are *already* final runs in
their final folders with their final URIs, so the ensemble card's
``prov:hadMember`` links point at them directly and no file moves or
URI rewrites are needed.

It also makes the ensemble incremental — train a run, look at it, and
decide later which runs to combine — instead of committing to a member
count before the first epoch.

What is reused, unchanged
-------------------------
:meth:`EnsembleRunner._aggregate` and
:meth:`EnsembleRunner._write_ensemble_outputs` do all the statistical
and RDF work here, driven exactly as
:func:`..calibration_writer.rewrite_ensemble_artefacts` drives them for
the snapshot retrofit.  The consensus math, the three DQV metrics, the
four summary CSVs, and the ensemble TTL/JSON are therefore identical to
what an inline-trained ensemble produced — this module changes where
the members come from, not what is computed from them.

One artefact goes *beyond* the inline path: the merge writes ensemble
OOD surfaces (``surfaces/`` — pointwise-median NN across the members
vs the consensus-vector analytic surface, via
:class:`EnsembleSurfaceGenerator`) so the wizard's OOD Surfaces page
shows the ensemble itself rather than a representative member.

The mergeability contract
-------------------------
The inline runner got comparability for free: every seed shared one
config, one dataset, one bounds card.  Merging does not, and a median
across runs trained on different test sets or against different bounds
is not an ensemble — it is an average of unlike things.
:func:`check_mergeable` therefore blocks by default, splitting its
checks in two:

- **Structural** — fewer than three runs, mixed materials, mixed
  constitutive models, repeated networks.  These are *never*
  overridable: the aggregation is undefined across them (different
  parameter names, different material), or the spread it reports would
  be a fiction (the same network counted twice).

  "Repeated" is keyed on the seed *and* the constitutive-init mode,
  not the seed alone.  A seed feeds the network weights, but the
  constitutive parameters start either at their bounds' midpoint or
  sampled within them, so two runs on one seed with opposed init modes
  begin at different parameter vectors and diverge in every RNG draw
  after — different networks, legitimately mergeable.  They still
  share their weight initialisation, so the merge warns that those
  members are correlated draws and the reported spread runs slightly
  tight.
- **Comparability** — mixed methods, bounds cards, dataset selections,
  snapshot stages, or a member whose card records a *failed* surface
  gate (``dyn:SurfaceGateMetric`` = 0 — a degenerate seed, see
  :mod:`dynamat.models.calibration.pinn.assessment.surface_gate`).
  Real risks to the meaning of the consensus, but a knowing user may
  have a reason.  ``allow_mismatch=True`` downgrades these to
  warnings, which are recorded on the returned verdict so the caller
  can surface them.  A member with *no* gate record (exported before
  the gate landed) warns without blocking.
- **Validation set** — members may hold out different tests (one
  leave-bucket-out run per rate bucket): not a mismatch.  The ensemble
  is validated on the tests *every* member held out; a test one member
  trained on returns to the ensemble's training tests, and a note says
  how far the set narrowed (:func:`_shared_validation_tests`, H34).

Ontology Terms
--------------
- ``prov:hadMember`` — ensemble card to each member's parameter card.
- ``dyn:forMaterial`` / ``dyn:hasMethod`` / ``dyn:hasUsedBounds`` —
  read per member for the contract.
- Everything the ensemble activity + card carry is written by
  :class:`EnsembleTTLWriter` through the runner, unchanged.

Related Modules
---------------
- :mod:`._run_folder_loader` — :func:`read_run_identity` (the cheap
  pre-flight read) and ``_reconstruct_seed_results`` (the expensive
  one), both already used by the Load workflow.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — the
  aggregation + writer halves this module drives.
- :mod:`.calibration_writer` — :func:`resolve_calibration_destination`
  allocates the ``ensemble/`` slot.

Public API
----------
- :class:`MergeVerdict`
- :exc:`MergeBlocked`
- :func:`check_mergeable`
- :func:`merge_runs_into_ensemble`
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.payload_checksum import without_version

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

    from .calibration_state import CalibrationState

logger = logging.getLogger(__name__)

#: Below this many members the median + IQR the ensemble card reports
#: is statistically meaningless.  Same threshold the inline runner
#: enforced on surviving seeds, kept here so the two paths agree on
#: what counts as an ensemble.
MIN_MEMBERS = 3


@dataclass(frozen=True)
class MergeVerdict:
    """Outcome of the mergeability pre-flight.

    Attributes
    ----------
    ok : bool
        ``True`` when the merge may proceed.
    blockers : list of str
        Reasons the merge is refused, each naming the runs involved.
        Empty when ``ok``.
    warnings : list of str
        Comparability mismatches that were downgraded by
        ``allow_mismatch``, or non-blocking notes. Present even when
        ``ok`` — the caller should surface them.
    identities : list of RunIdentity
        The per-run reads the verdict was computed from, in the order
        given.  Reused by :func:`merge_runs_into_ensemble` so the
        folders are parsed once.
    """

    ok: bool
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    identities: list = field(default_factory=list)


class MergeBlocked(RuntimeError):
    """Raised when a merge is attempted against a failing verdict.

    Carries the :class:`MergeVerdict` so a caller that went straight to
    :func:`merge_runs_into_ensemble` can still render the same
    explanation a pre-flight would have given.
    """

    def __init__(self, verdict: MergeVerdict) -> None:
        super().__init__("; ".join(verdict.blockers) or "merge blocked")
        self.verdict = verdict


def _distinct(identities: Sequence, attr: str) -> list:
    """Distinct values of *attr* across identities, order-preserving."""
    seen: list = []
    for ident in identities:
        value = getattr(ident, attr)
        if value not in seen:
            seen.append(value)
    return seen


def _shared_validation_tests(identities: Sequence) -> list[str]:
    """The tests every member held out of training, sorted.

    A member that held none out trained on every test, so it empties the
    list.  The ensemble's validation set: a test some member trained on
    does not validate the ensemble.
    """
    held_out = [set(ident.validation_test_uris) for ident in identities]
    return sorted(set.intersection(*held_out)) if held_out else []


def _bounds_digests(identities: Sequence) -> dict[str, str]:
    """
    The checksum of each bounds card that every member naming it recorded alike.

    A card one of its members recorded no checksum for, or two members
    recorded different ones for (the card changed between their runs), gets
    none: the ensemble's record cannot say which values it rests on, and the
    members' own records say what each of them read.
    """
    digests: dict[str, str] = {}
    for uri in _distinct(identities, "bounds_uri"):
        recorded = {dict(ident.bounds_digests).get(uri)
                    for ident in identities if ident.bounds_uri == uri}
        if uri and len(recorded) == 1 and None not in recorded:
            digests[uri] = recorded.pop()
    return digests


def check_mergeable(
    run_dirs: Sequence[Path | str],
    *,
    allow_mismatch: bool = False,
) -> MergeVerdict:
    """Decide whether *run_dirs* may be merged into one ensemble.

    Reads each run's identity (cheap — TTL + JSON only, see
    :func:`.._run_folder_loader.read_run_identity`) and applies the
    contract described in the module docstring.

    Parameters
    ----------
    run_dirs : sequence of pathlib.Path or str
        Single-seed run folders. Order is preserved into the ensemble's
        member list.
    allow_mismatch : bool, default False
        Downgrade the *comparability* checks (method, bounds, dataset
        selection, snapshot stage, failed surface gate) from blockers
        to warnings.  The structural checks — member count, material,
        model, repeated networks (seed *and* constitutive-init mode) —
        are unaffected: no override can make a median across two
        materials mean something.

    Returns
    -------
    MergeVerdict
    """
    from ._run_folder_loader import read_run_identity

    blockers: list[str] = []
    warnings: list[str] = []
    identities: list = []

    for run_dir in run_dirs:
        path = Path(run_dir)
        try:
            identities.append(read_run_identity(path))
        except (OSError, ValueError) as exc:
            blockers.append(f"{path.name}: {exc}")
        except Exception as exc:  # noqa: BLE001 - one bad run must not hide the rest
            logger.warning("Could not read %s: %s", path, exc, exc_info=True)
            blockers.append(f"{path.name}: unreadable run folder ({exc})")

    if blockers:
        # Identity reads failed; the comparisons below would be
        # misleading over a partial set.
        return MergeVerdict(ok=False, blockers=blockers, identities=identities)

    # --- Structural: never overridable ---------------------------------
    if len(identities) < MIN_MEMBERS:
        blockers.append(
            f"An ensemble needs at least {MIN_MEMBERS} members; "
            f"{len(identities)} selected. The median and IQR the "
            f"ensemble card reports are meaningless below that."
        )

    materials = _distinct(identities, "material_uri")
    if len(materials) > 1:
        blockers.append(f"Mixed materials: {', '.join(str(m) for m in materials)}.")

    models = _distinct(identities, "model_key")
    if len(models) > 1:
        blockers.append(
            f"Mixed constitutive models: {', '.join(str(m) for m in models)}. "
            f"Their parameter sets differ, so there is nothing to take a "
            f"median over."
        )

    # What makes two members the same network is the whole
    # initialisation path, not the seed alone: the seed feeds
    # ``torch.manual_seed`` for the network weights, but the
    # constitutive parameters start either at the midpoint of their
    # bounds or sampled within them, per
    # ``TrainingConfig.random_constitutive_init``.  Two runs on one
    # seed with opposed init modes therefore begin at different
    # parameter vectors, and because the random branch draws from the
    # same generator, every RNG-fed step after it (collocation
    # resampling included) diverges too.  They are genuinely distinct
    # draws, so the duplicate check keys on the pair.
    fingerprints = [
        (i.seed, i.random_constitutive_init)
        for i in identities
        if i.seed is not None
    ]
    repeated = [fp for fp, n in Counter(fingerprints).items() if n > 1]
    if repeated:
        names = ", ".join(
            i.run_name for i in identities
            if (i.seed, i.random_constitutive_init) in repeated
        )
        seeds_repeated = sorted({fp[0] for fp in repeated})
        blockers.append(
            f"Duplicate seed(s) {seeds_repeated} across {names}, at the same "
            f"constitutive-init mode. Members trained from the same seed and "
            f"the same initialisation are the same network, and counting one "
            f"twice understates the ensemble's spread."
        )

    # A shared seed that survived the check above still means the
    # members share their network weight initialisation, so they are
    # correlated draws rather than independent ones.  Worth saying —
    # the spread the card reports is a little tighter than N truly
    # independent members would give — but not worth blocking, since
    # the networks really do differ.
    blocked_seeds = {fp[0] for fp in repeated}
    shared_seed_split_init = sorted({
        seed for seed, n in Counter(
            seed for seed, _init in fingerprints
        ).items()
        if n > 1 and seed not in blocked_seeds  # already a blocker
    })
    if shared_seed_split_init:
        warnings.append(
            f"Seed(s) {shared_seed_split_init} appear on more than one "
            f"member, differing only in constitutive-init mode. Those "
            f"members are distinct networks but share their weight "
            f"initialisation, so they are correlated draws and the "
            f"ensemble's spread is slightly understated."
        )

    if len(fingerprints) < len(identities):
        warnings.append(
            "Some members record no seed; duplicate-network detection is "
            "incomplete for those."
        )

    # --- Comparability: overridable ------------------------------------
    comparability: list[str] = []
    methods = _distinct(identities, "method_uri")
    if len(methods) > 1:
        comparability.append(
            f"Mixed calibration methods: {', '.join(str(m) for m in methods)}."
        )

    bounds = _distinct(identities, "bounds_uri")
    if len(bounds) > 1:
        comparability.append(
            f"Mixed bounds cards: {', '.join(str(b) for b in bounds)}. "
            f"Members were constrained to different physical ranges."
        )

    selections = _distinct(identities, "batch_uris")
    exclusions = _distinct(identities, "excluded_test_uris")
    if len(selections) > 1 or len(exclusions) > 1:
        comparability.append(
            "Mixed dataset selections (specimen batches or excluded "
            "tests). Members were not trained against the same data."
        )

    # Different validation sets are expected (leave-bucket-out members);
    # the ensemble keeps the tests all of them held out.
    if len({frozenset(i.validation_test_uris) for i in identities}) > 1:
        shared = _shared_validation_tests(identities)
        warnings.append(
            f"Members hold out different tests. The ensemble is validated "
            f"on the {len(shared)} test(s) every member held out"
            + (f": {', '.join(NamespaceManager.extract_local_name(u) for u in shared)}." if shared else
               "; it has no validation set.")
            + " A test some member trained on counts as an ensemble training test."
        )

    if len(_distinct(identities, "qm_criteria")) > 1:
        comparability.append(
            "Mixed DQV metric gates. The members' training sets "
            "were filtered by different criteria."
        )

    stages = _distinct(identities, "snapshot_stage")
    if len(stages) > 1:
        comparability.append(
            f"Mixed snapshot stages: {', '.join(stages)}. The aggregation "
            f"excludes members that do not match the requested stage."
        )

    # --- Surface Physicality gate --------------------------------------
    # A member whose card records dyn:SurfaceGateMetric = 0.0 is a
    # degenerate training outcome (rate inversions, T*-leakage, dead
    # rate branch) — a failed optimisation, not an alternative
    # calibration.  Averaging it in corrupts both the consensus and the
    # IQR, so failed members block like any comparability breach (the
    # allow_mismatch override still applies for a knowing user).  A
    # member with no gate value predates the gate — warn, never block:
    # the runs the merge feature shipped against carry no gate yet.
    failed_gate = [
        i.run_name for i in identities if i.surface_gate == 0.0
    ]
    if failed_gate:
        comparability.append(
            f"Degenerate member(s) {', '.join(failed_gate)}: the surface "
            f"gate (dyn:SurfaceGateMetric) recorded a failed physics "
            f"check. A median over a degenerate surface corrupts the "
            f"consensus and misreports the ensemble's spread."
        )
    ungated = [i.run_name for i in identities if i.surface_gate is None]
    if ungated:
        warnings.append(
            f"No surface-gate record on {', '.join(ungated)} (exported "
            f"before the gate landed, or gate not evaluable). Rebuild the "
            f"run's assessment to certify it before trusting the ensemble."
        )

    versions: dict[str, set[str]] = defaultdict(set)
    for identity in identities:
        for file_uri, checksum in identity.used_files:
            versions[without_version(file_uri)].add(checksum)
    changed = sum(len(checksums) > 1 for checksums in versions.values())
    if changed:
        warnings.append(
            f"{changed} of {len(versions)} input files changed between the "
            f"members' runs: they were not all trained on the same curves."
        )

    if allow_mismatch:
        warnings.extend(f"Override accepted: {c}" for c in comparability)
    else:
        blockers.extend(comparability)

    return MergeVerdict(
        ok=not blockers, blockers=blockers, warnings=warnings,
        identities=identities,
    )


def merge_runs_into_ensemble(
    run_dirs: Sequence[Path | str],
    ontology_manager: "OntologyManager",
    *,
    allow_mismatch: bool = False,
    created_by: str | None = None,
    destination: Path | None = None,
    sequence: int | None = None,
) -> tuple[Path, "CalibrationState"]:
    """Merge exported single-seed runs into a new ensemble on disk.

    Reconstructs each member, aggregates them through
    :meth:`EnsembleRunner._aggregate`, and writes the ensemble-level
    artefacts with :meth:`EnsembleRunner._write_ensemble_outputs` into a
    freshly allocated ``<material>/ensemble/<run_name>/`` folder.

    The written card carries final URIs from the outset — the members'
    real ``<run_name>_CalibCard`` URIs under ``prov:hadMember``, and its
    own ``<ensemble_run>_CalibCard`` — so nothing needs renaming or
    rewriting afterwards.  The new ensemble is **not** marked active;
    promotion stays a separate, deliberate act (see
    :func:`.calibration_writer.set_run_active`).

    Parameters
    ----------
    run_dirs : sequence of pathlib.Path or str
        Member run folders, at least :data:`MIN_MEMBERS` of them.
    ontology_manager : OntologyManager
        Required — the TTL writers resolve namespaces through it, and
        the dataset reload needs it.
    allow_mismatch : bool, default False
        Forwarded to :func:`check_mergeable`.
    created_by : str
        User URI stamped as ``dyn:hasCreatedBy`` on the ensemble
        artefacts and as the ensemble activity's ``dyn:hasUser``.
        Required despite the ``None`` default: :class:`EnsembleRunner`
        raises ``ValueError`` without it.
    destination : pathlib.Path or None
        Explicit output folder. When ``None`` the next free
        ``ensemble/`` slot for the material is allocated.
    sequence : int or None
        Explicit run sequence, as on the Export page's Run # control.
        Ignored when *destination* is given.

    Returns
    -------
    (pathlib.Path, CalibrationState)
        The ensemble folder written, and a state describing it — the
        same shape ``CalibrationState.from_run_folder`` would return
        for that folder, so the wizard can open the result directly.

    Raises
    ------
    MergeBlocked
        When the mergeability contract fails.
    RuntimeError
        When fewer than :data:`MIN_MEMBERS` members survive
        reconstruction (a member whose checkpoint or assessment cannot
        be read is skipped with a warning rather than failing the
        merge).
    """
    from dynamat.models.calibration.pinn.ensemble.runner import (
        EnsembleConfig, EnsembleRunner,
    )

    from ._run_folder_loader import _ctx_from_dataset, _reconstruct_seed_results
    from .calibration_state import CalibrationState
    from .calibration_writer import resolve_calibration_destination

    verdict = check_mergeable(run_dirs, allow_mismatch=allow_mismatch)
    if not verdict.ok:
        raise MergeBlocked(verdict)
    for note in verdict.warnings:
        logger.warning("Ensemble merge: %s", note)

    member_dirs = [Path(r) for r in run_dirs]

    # The first member supplies the shared context: dataset, training
    # config, method, material.  The contract has already established
    # that every member agrees on all of it (or that the user knowingly
    # overrode a mismatch), so any member would do — first is the one
    # the user listed first.
    base_state = CalibrationState.from_run_folder(member_dirs[0], ontology_manager)
    dataset = base_state.dataset
    model = getattr(dataset, "model", None)
    ctx = _ctx_from_dataset(dataset)

    # The ensemble's validation set is the tests every member held out
    # (H34); the first member's own set may be wider.  The dataset is
    # what the writer records, so it is narrowed with the state.
    shared = _shared_validation_tests(verdict.identities)
    if set(shared) != set(base_state.validation_test_uris or ()):
        base_state.validation_test_uris = shared or None
        dataset = (
            dataset.as_loaded
            .with_exclusions(base_state.excluded_test_uris)
            .with_validation_set(shared)
        )
        base_state.dataset = dataset

    seed_results = _reconstruct_seed_results(
        member_dirs, base_state.training_config, base_state.method_uri,
        model, ctx,
    )
    if len(seed_results) < MIN_MEMBERS:
        raise RuntimeError(
            f"Only {len(seed_results)} of {len(member_dirs)} members could be "
            f"reconstructed (minimum {MIN_MEMBERS}); see the log for which "
            f"failed and why."
        )

    if destination is None:
        destination = resolve_calibration_destination(
            base_state, ontology_manager=ontology_manager,
            sequence=sequence, is_ensemble=True,
        )
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    run_name = destination.name

    # One resolution of the surface T*_ref, handed to BOTH the runner
    # config (whose _config_with_snapshot stamps dyn:hasSurfaceTstarRef
    # on the activity TTL) and the surface generation below.  Leaving
    # the config field unset let the runner fall back to its own
    # mid-envelope rule while the CSVs honoured the member's pin — a
    # TTL that disagreed with the artefact it described.
    from dynamat.ontology.query import resolve_surface_tstar_ref

    surface_tstar_ref = resolve_surface_tstar_ref(
        base_state.calibration_config_form_data, dataset,
    )

    # The runner is used purely as an aggregation + writing engine: no
    # seed is trained here.  ``seeds`` mirrors the members so
    # EnsembleConfig's own consistency check passes; ``labels`` are the
    # member folder names, which is what the members are actually
    # called on disk.
    runner = EnsembleRunner(
        dataset,
        EnsembleConfig(
            n_seeds=len(seed_results),
            seeds=[sr.seed for sr in seed_results],
            training_config=base_state.training_config,
            labels=[sr.label for sr in seed_results],
            snapshot_stage=_requested_stage(seed_results),
            surface_tstar_ref=surface_tstar_ref,
        ),
        destination,
        ontology_manager=ontology_manager,
        calibration_config=base_state.build_calibration_config_dict(),
        created_by=created_by,
        run_name=run_name,
        # What the members recorded, not the first one's card: a merge
        # with allow_mismatch accepts members with different cards.
        bounds_uris=[uri for uri in _distinct(verdict.identities, "bounds_uri") if uri],
        bounds_digests=_bounds_digests(verdict.identities),
    )

    ensemble_result, surface_grid_data = runner._aggregate(seed_results)
    # Final URIs from the outset — the inline path wrote placeholders
    # here and rewrote them at export, which is exactly the round trip
    # merging exists to avoid.
    ensemble_result.activity_id = f"{run_name}_CalibActivity"
    ensemble_result.card_id = f"{run_name}_CalibCard"
    ensemble_result.output_dir = destination
    # Ensemble OOD surfaces (pointwise-median NN vs the consensus
    # model) go in BEFORE the writers so the activity TTL lists them.
    _write_ensemble_surfaces(
        destination, seed_results, ensemble_result, dataset, model, ctx,
        surface_tstar_ref,
    )
    runner._write_ensemble_outputs(ensemble_result, surface_grid_data)

    logger.info(
        "Merged %d runs into ensemble %s (%s).",
        len(seed_results), run_name,
        ", ".join(sr.label for sr in seed_results),
    )

    merged_state = CalibrationState.from_run_folder(destination, ontology_manager)
    return destination, merged_state


def _write_ensemble_surfaces(
    destination: Path,
    seed_results: Sequence[Any],
    ensemble_result: Any,
    dataset: Any,
    model: Any,
    ctx: Any,
    tstar_ref: float,
) -> None:
    """Generate the ensemble's OOD surface CSVs under ``surfaces/``.

    Drives :class:`EnsembleSurfaceGenerator` over the **aggregated**
    member subset (the same seeds the card's consensus describes):
    ``sigma_nn_*`` columns are the pointwise median across the member
    networks, the analytic columns evaluate the consensus parameter
    vector, and the residual is their difference — so the OOD Surfaces
    page's Ensemble row shows the ensemble, not a representative
    member.

    The grid mirrors the page's own recompute defaults (the dataset
    envelope); *tstar_ref* comes from the caller's single
    :func:`~dynamat.ontology.query.resolve_surface_tstar_ref` resolution — the same value the
    runner stamps as ``dyn:hasSurfaceTstarRef`` on the activity TTL.

    Failure is non-fatal — the merge's TTL/CSV artefacts matter more
    than a diagnostic view the page can regenerate on demand, so any
    exception is logged and swallowed.
    """
    try:
        from dynamat.models.calibration.pinn.assessment.surfaces import (
            EnsembleSurfaceGenerator,
        )
        from dynamat.models.constitutive import JOHNSON_COOK

        agg_idx = (
            ensemble_result.aggregated_seed_indices
            or list(range(len(seed_results)))
        )
        networks = [seed_results[i].training_result.network for i in agg_idx]

        eps = tuple(float(v) for v in dataset.strain_range)
        rate = tuple(abs(float(v)) for v in dataset.strain_rate_range)
        ts_hi = max(float(v) for v in dataset.T_star_range)

        generator = EnsembleSurfaceGenerator(
            networks,
            ensemble_result.consensus_params,
            model or JOHNSON_COOK,
            destination,
            ctx=ctx,
            device="cpu",
            elastic_modulus=getattr(dataset, "elastic_modulus", None),
            support=(
                dataset.data_support()
                if hasattr(dataset, "data_support") else None
            ),
            stage=ensemble_result.effective_snapshot_stage()
            if hasattr(ensemble_result, "effective_snapshot_stage")
            else None,
        )
        generator.generate_all(
            eps_range=(min(eps), max(eps)),
            edot_range=(min(rate), max(rate)),
            Tstar_range=(0.0, max(ts_hi, tstar_ref)),
            Tstar_ref=tstar_ref,
        )
        logger.info(
            "Ensemble surfaces written for %s (%d members).",
            destination.name, len(networks),
        )
    except Exception:
        logger.warning(
            "Ensemble surface generation failed for %s; the OOD Surfaces "
            "page can recompute them on demand.", destination, exc_info=True,
        )


def _requested_stage(seed_results: Sequence[Any]) -> str:
    """The stage to aggregate at: what the members agree on, else final.

    The inline runner *asked* every seed for a stage up front.  A merge
    has no such request — the members already exist — so the requested
    stage is inferred from them: their common stage when they share
    one, ``"final"`` when they do not.  The aggregation then excludes
    members that do not match, exactly as it did for a mixed-latch
    inline run.
    """
    stages = {getattr(sr, "snapshot_stage", "final") or "final"
              for sr in seed_results}
    return stages.pop() if len(stages) == 1 else "final"
