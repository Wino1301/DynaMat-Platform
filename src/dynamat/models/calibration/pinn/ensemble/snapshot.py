"""Ensemble snapshot re-derivation: one stage, every seed, one consensus.

Role
----
The single-seed export gained a snapshot selector in 2026-08-05 —
``dyn:hasExportSnapshot`` names the checkpoint stage every derived
artefact describes, because the deliverable network is routinely
*not* the final epoch (runs JCPINN_SS316_058/060 ship the
``best_clean`` phase-3 latch).  The ensemble path never got the same
treatment: :class:`~..runner.EnsembleRunner` derived each seed's
assessment, Hessian, surfaces and cards from the final-epoch network
in memory, and the consensus was a median over five final-epoch
heads.

That is the mis-alignment this module closes.  Given the seed folders
of an ensemble and a stage tag, :func:`rederive_ensemble_snapshot`
re-runs the single-seed re-derivation
(:func:`..assessment.snapshot.rederive_snapshot`) once per seed, then
re-aggregates the consensus through the same four primitives a fresh
run uses (:mod:`._aggregation`).  Fresh runs call it from inside the
runner so the cards are right by construction; the wizard's Export
page calls it on a loaded ensemble as the retrofit path.

Per-seed stage fallback
-----------------------
``best_clean`` is a *latch*: a seed whose phase-3 trajectory never
produced a rate-monotone probe has no ``checkpoint_best_clean.pt``.
Rather than dropping the seed (which can push an ensemble below the
3-seed minimum) or failing the whole run after N trainings,
:func:`resolve_seed_stage` falls back to ``final`` for that seed
alone and the bundle records the per-seed truth in
:attr:`SeedSnapshot.stage`.  :attr:`EnsembleSnapshotBundle.is_mixed`
tells a caller whether the consensus spans more than one stage so it
can say so instead of implying uniformity.

Ontology Terms
--------------
- ``dyn:hasExportSnapshot`` — the stage the artefacts beside it
  describe.  The callers write it onto the ensemble activity (the
  *effective* stage, see :meth:`EnsembleSnapshotBundle.effective_stage`);
  :func:`set_seed_export_snapshot` keeps each seed activity's copy
  (that seed's *own* stage) in step with the cards
  :func:`rewrite_seed_cards` rewrites.
- ``dyn:hasSurfaceTstarRef`` — the constant homologous temperature
  the regenerated surface CSVs are sliced at, threaded through as
  ``tstar_ref``.

Related Modules
---------------
- :mod:`..assessment.snapshot` — :func:`rederive_snapshot`, the
  per-seed workhorse; this module is its N-seed fan-out.
- :mod:`._aggregation` — :func:`aggregate_params`,
  :func:`param_spread`, :func:`adequacy_concordance`,
  :func:`surface_uncertainty_grid`; shared with
  :class:`..runner.EnsembleRunner` so a rebuilt consensus and a
  freshly-trained one cannot diverge.
- :mod:`..runner` — calls :func:`rederive_seed_snapshot` per seed
  during training.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.snapshot_rebuild_worker`
  — GUI worker; the ensemble branch calls
  :func:`rederive_ensemble_snapshot` off-thread.

Public API
----------
- :data:`DEFAULT_ENSEMBLE_STAGE`
- :func:`resolve_seed_stage`
- :func:`available_ensemble_stages`
- :class:`SeedSnapshot`
- :class:`EnsembleSnapshotBundle`
- :func:`rederive_seed_snapshot`
- :func:`rederive_ensemble_snapshot`
- :func:`set_seed_export_snapshot`
- :func:`rewrite_seed_cards`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..assessment.run_battery import resolve_run_file
from ..assessment.snapshot import (
    SNAPSHOT_STAGES,
    SnapshotBundle,
    available_snapshot_stages,
    rederive_snapshot,
)
from ._aggregation import aggregate_ensemble

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dynamat.models.constitutive import ConstitutiveModel, ModelContext
    from dynamat.ontology import OntologyManager
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )
    from ..core.config import TrainingConfig

logger = logging.getLogger(__name__)

#: Stage an ensemble derives its consensus from unless told otherwise.
#: ``best_clean`` — the phase-3 latch — rather than ``final``: the
#: SS316 campaign (runs 051-065) showed the final epoch's head drifts
#: off the starved-delta / NLLS consensus while the phase-3 clean
#: snapshot stays on it, so a median over ``best_clean`` heads is the
#: more consistent aggregate.  See ``docs/SS316_CAMPAIGN_GUIDE.md``.
DEFAULT_ENSEMBLE_STAGE: str = "best_clean"

#: Stage every trainer writes unconditionally at the last epoch — the
#: per-seed fallback when the requested stage never latched.
FALLBACK_STAGE: str = "final"

#: Namespace the seed activity's ``dyn:hasExportSnapshot`` lives in.
#: Spelled out rather than imported from the GUI's ``constants`` — this
#: module sits below the GUI layer.
_DYN_NS: str = "https://dynamat.utep.edu/ontology#"


def resolve_seed_stage(seed_dir: Path | str, stage: str) -> str:
    """Stage this seed can actually serve, falling back to ``final``.

    Parameters
    ----------
    seed_dir : pathlib.Path or str
        One seed's run folder.
    stage : str
        Requested stage tag, one of
        :data:`..assessment.snapshot.SNAPSHOT_STAGES`.

    Returns
    -------
    str
        ``stage`` when ``checkpoint_<stage>.pt`` exists in
        ``seed_dir``; :data:`FALLBACK_STAGE` otherwise.

    Raises
    ------
    ValueError
        ``stage`` is not a known stage tag.
    """
    if stage not in SNAPSHOT_STAGES:
        raise ValueError(
            f"Unknown snapshot stage {stage!r}; expected one of "
            f"{SNAPSHOT_STAGES}."
        )
    seed_dir = Path(seed_dir)
    if resolve_run_file(seed_dir, f"checkpoint_{stage}.pt") is not None:
        return stage
    logger.warning(
        "Seed %s has no checkpoint_%s.pt — this seed falls back to %r.  "
        "Whether the consensus ends up spanning more than one stage "
        "depends on the other seeds; see EnsembleSnapshotBundle.is_mixed.",
        seed_dir.name, stage, FALLBACK_STAGE,
    )
    return FALLBACK_STAGE


def available_ensemble_stages(
    seed_dirs: list[Path] | tuple[Path, ...],
) -> list[str]:
    """Stage tags at least one seed can serve, in canonical order.

    The union rather than the intersection: a stage present in four
    of five seeds is still offerable because
    :func:`resolve_seed_stage` covers the fifth with ``final``.
    ``final`` is always included when any seed has it.
    """
    seen: set[str] = set()
    for seed_dir in seed_dirs:
        seen.update(available_snapshot_stages(Path(seed_dir)))
    return [stage for stage in SNAPSHOT_STAGES if stage in seen]


@dataclass
class SeedSnapshot:
    """One seed's re-derived artefacts plus the stage it actually used.

    Attributes
    ----------
    seed_dir : pathlib.Path
        The seed's run folder — where the rewritten ``assessment/``
        and ``surfaces/`` CSVs landed.
    stage : str
        Stage this seed was re-derived from.  May be
        :data:`FALLBACK_STAGE` even when a different stage was
        requested — see :func:`resolve_seed_stage`.
    requested_stage : str
        What the caller asked for, so a consumer can report the
        fallback without re-deriving it.
    bundle : SnapshotBundle
        Full per-seed result from :func:`..assessment.snapshot.rederive_snapshot`.
    """

    seed_dir: Path
    stage: str
    requested_stage: str
    bundle: SnapshotBundle

    @property
    def fell_back(self) -> bool:
        """``True`` when the requested stage was unavailable here."""
        return self.stage != self.requested_stage

    @property
    def jc_params(self) -> dict[str, float]:
        """Head values of this seed's snapshot."""
        return self.bundle.jc_params


@dataclass
class EnsembleSnapshotBundle:
    """Re-derived per-seed artefacts + the consensus recomputed from them.

    Field names mirror :class:`..runner.EnsembleResult` so a GUI
    consumer can patch a loaded ensemble result one field at a time.

    Attributes
    ----------
    requested_stage : str
        Stage the caller asked every seed for.
    seeds : list[SeedSnapshot]
        Per-seed results, in the order ``seed_dirs`` was given.
    consensus_params, param_iqr : dict[str, float]
        Per-parameter median / IQR across the **aggregated** snapshot
        heads (never-latched fallback seeds excluded — see
        :func:`.._aggregation.select_aggregation_indices`).
    consensus_se : dict[str, float]
        Hessian standard errors of the *median seed's* snapshot —
        JSON back-compat only; the ensemble card's
        ``standardUncertainty`` is :attr:`param_iqr` (same policy as
        a fresh run).
    param_spread, surface_uncertainty, adequacy_concordance : float
        The three ensemble DQV metrics, recomputed from the
        aggregated snapshot networks and assessments.
    median_seed_index : int
        0-based index into :attr:`seeds` (the FULL list).
    surface_grid_data : list[dict[str, float]]
        Per-point rows for ``ensemble_summary/surface_uncertainty.csv``.
    aggregated_seed_indices, excluded_seed_indices : list[int]
        Which seeds the consensus statistics describe / which
        fallback seeds were excluded (indices into :attr:`seeds`).
    consensus_assessment : dict
        :func:`.._aggregation.assess_consensus` output for the
        consensus vector (constitutive vs data; no NN).
    consensus_flags : dict[str, str]
        Per-parameter majority identifiability flags over aggregated
        seeds.
    consensus_flag_m : str
        Majority ``identifiability_flag_m`` over aggregated seeds.
    """

    requested_stage: str
    seeds: list[SeedSnapshot]
    consensus_params: dict[str, float]
    consensus_se: dict[str, float]
    param_iqr: dict[str, float]
    param_spread: float
    surface_uncertainty: float
    adequacy_concordance: float
    median_seed_index: int
    surface_grid_data: list[dict[str, float]] = field(default_factory=list)
    aggregated_seed_indices: list[int] = field(default_factory=list)
    excluded_seed_indices: list[int] = field(default_factory=list)
    consensus_assessment: dict[str, Any] = field(default_factory=dict)
    consensus_flags: dict[str, str] = field(default_factory=dict)
    consensus_flag_m: str = "unknown"

    @property
    def stages(self) -> list[str]:
        """Stage actually used by each seed, positionally."""
        return [s.stage for s in self.seeds]

    @property
    def is_mixed(self) -> bool:
        """``True`` when the seeds do not all describe the same stage."""
        return len(set(self.stages)) > 1

    @property
    def fallback_seeds(self) -> list[str]:
        """Folder names of the seeds that fell back to ``final``."""
        return [s.seed_dir.name for s in self.seeds if s.fell_back]

    def effective_stage(self) -> str:
        """Stage the ensemble card may honestly claim.

        The seeds' common stage when they agree — even when that is
        not what was requested, because a run where the latch fired
        in no seed is uniformly ``final`` and must not carry a
        ``dyn:hasExportSnapshot`` naming a network none of its members
        describes.  The requested stage when they genuinely disagree,
        with the per-seed truth carried by :attr:`stages`.

        Mirrors :meth:`..runner.EnsembleResult.effective_snapshot_stage`
        so a rebuilt ensemble and a freshly-trained one record the
        same thing.
        """
        stages = set(self.stages)
        if len(stages) == 1:
            return stages.pop()
        return self.requested_stage

    def stage_summary(self) -> str:
        """One-line human description of the stage coverage."""
        if not self.is_mixed:
            return self.stages[0] if self.stages else self.requested_stage
        return (
            f"{self.requested_stage} "
            f"({len(self.fallback_seeds)}/{len(self.seeds)} seeds fell "
            f"back to {FALLBACK_STAGE}: "
            f"{', '.join(self.fallback_seeds)})"
        )


def rederive_seed_snapshot(
    seed_dir: Path | str,
    stage: str,
    dataset: "CalibrationDataset",
    config: "TrainingConfig | None" = None,
    device: str = "cpu",
    model: "ConstitutiveModel | None" = None,
    ctx: "ModelContext | None" = None,
    tstar_ref: float | None = None,
    write_surfaces: bool = True,
) -> SeedSnapshot:
    """Re-derive one seed at ``stage``, falling back to ``final``.

    Thin wrapper over :func:`..assessment.snapshot.rederive_snapshot`
    that applies :func:`resolve_seed_stage` first and records both the
    requested and the effective stage.  See that function for the
    parameter contract; every argument is forwarded unchanged.

    Parameters
    ----------
    seed_dir : pathlib.Path or str
        One seed's run directory.
    stage : str
        Requested stage. When absent from the seed it falls back to
        ``final``; both the requested and effective stage are recorded.
    dataset : CalibrationDataset
        Dataset the snapshot is re-derived against.
    config : TrainingConfig or None, optional
        Training config; read from the seed directory when omitted.
    device : str, optional
        Torch device for the re-derivation. Defaults to ``"cpu"``.
    model : ConstitutiveModel or None, optional
        Constitutive model; falls back to the dataset's.
    ctx : ModelContext or None, optional
        Model context. ZA callers must thread one carrying ``T_melt``.
    tstar_ref : float or None, optional
        Reference homologous temperature for the emitted surfaces.
    write_surfaces : bool, optional
        Write surface artifacts alongside the snapshot. Defaults to ``True``.

    Returns
    -------
    SeedSnapshot
        The re-derived bundle plus the requested and effective stages —
        compare them (or read :attr:`SeedSnapshot.fell_back`) to detect
        a fallback.

    See Also
    --------
    dynamat.models.calibration.pinn.assessment.snapshot.rederive_snapshot
        The underlying re-derivation this wraps.
    """
    seed_dir = Path(seed_dir)
    effective = resolve_seed_stage(seed_dir, stage)
    bundle = rederive_snapshot(
        seed_dir, effective, dataset,
        config=config, device=device, model=model, ctx=ctx,
        write_surfaces=write_surfaces, tstar_ref=tstar_ref,
    )
    return SeedSnapshot(
        seed_dir=seed_dir,
        stage=effective,
        requested_stage=stage,
        bundle=bundle,
    )


def rederive_ensemble_snapshot(
    seed_dirs: list[Path] | tuple[Path, ...],
    stage: str,
    dataset: "CalibrationDataset",
    config: "TrainingConfig | None" = None,
    device: str = "cpu",
    model: "ConstitutiveModel | None" = None,
    ctx: "ModelContext | None" = None,
    tstar_ref: float | None = None,
    write_surfaces: bool = True,
    on_seed: Any = None,
) -> EnsembleSnapshotBundle:
    """Re-derive every seed at ``stage`` and recompute the consensus.

    Parameters
    ----------
    seed_dirs : sequence of pathlib.Path
        One run folder per seed, in the order the ensemble's
        ``prov:hadMember`` list holds them.  Both layouts work: the
        staged ``<temp>/seed_NN/`` tree of a fresh run and the
        finalized ``<material>/single_seed/<run>/`` slots of an
        exported one.
    stage : str
        Requested stage tag for every seed; per-seed availability is
        resolved by :func:`resolve_seed_stage`.
    dataset : CalibrationDataset
        The ensemble's dataset, reloaded with the run's own window
        settings.  Shared by every seed — an ensemble varies the seed
        only.
    config, device, model, ctx, tstar_ref, write_surfaces
        Forwarded to :func:`..assessment.snapshot.rederive_snapshot`
        for each seed.
    on_seed : callable or None, default None
        Optional progress callback ``(index, total, seed_dir)``
        invoked *before* each seed is re-derived, so a GUI worker can
        report "seed 3/5" without owning the loop.

    Returns
    -------
    EnsembleSnapshotBundle
        Per-seed results plus the recomputed consensus.

    Raises
    ------
    ValueError
        ``seed_dirs`` is empty, or ``stage`` is not a known tag.
    """
    if stage not in SNAPSHOT_STAGES:
        raise ValueError(
            f"Unknown snapshot stage {stage!r}; expected one of "
            f"{SNAPSHOT_STAGES}."
        )
    seed_dirs = [Path(d) for d in seed_dirs]
    if not seed_dirs:
        raise ValueError(
            "rederive_ensemble_snapshot: no seed directories given; "
            "an ensemble needs at least one seed folder to re-derive."
        )

    seeds: list[SeedSnapshot] = []
    for index, seed_dir in enumerate(seed_dirs):
        if on_seed is not None:
            on_seed(index + 1, len(seed_dirs), seed_dir)
        seeds.append(rederive_seed_snapshot(
            seed_dir, stage, dataset,
            config=config, device=device, model=model, ctx=ctx,
            tstar_ref=tstar_ref, write_surfaces=write_surfaces,
        ))

    bundle = aggregate_snapshot_consensus(
        seeds, dataset, stage, device=device, model=model, ctx=ctx,
    )
    logger.info(
        "Re-derived ensemble snapshot %r over %d seeds: %s",
        stage, len(seeds), bundle.stage_summary(),
    )
    return bundle


def aggregate_snapshot_consensus(
    seeds: list[SeedSnapshot],
    dataset: "CalibrationDataset",
    requested_stage: str,
    device: str = "cpu",
    model: "ConstitutiveModel | None" = None,
    ctx: "ModelContext | None" = None,
) -> EnsembleSnapshotBundle:
    """Recompute the consensus + DQV metrics from re-derived seeds.

    Split out from :func:`rederive_ensemble_snapshot` so the runner can
    aggregate the snapshots it derived inline without re-reading any
    checkpoint.  Delegates to :func:`.._aggregation.aggregate_ensemble`
    — the same single audit point a fresh run uses, so a rebuilt
    consensus (stage filtering, IQR uncertainty, majority flags,
    consensus re-assessment included) matches a freshly-trained one
    exactly.  ``model`` / ``ctx`` mirror
    :func:`rederive_ensemble_snapshot`'s parameters; ZA callers must
    thread a ctx carrying ``T_melt`` or the consensus re-assessment
    raises inside the ZA backend.

    Parameters
    ----------
    seeds : list of SeedSnapshot
        Already re-derived seeds. Their effective stages are passed
        through to the aggregator, which does the stage filtering.
    dataset : CalibrationDataset
        Dataset the consensus is re-assessed against.
    requested_stage : str
        The stage originally asked for, used to flag a mixed-stage
        ensemble.
    device : str, optional
        Torch device for the consensus re-assessment. Defaults to ``"cpu"``.
    model : ConstitutiveModel or None, optional
        Constitutive model; falls back to ``dataset.model``.
    ctx : ModelContext or None, optional
        Model context. ZA callers must thread one carrying ``T_melt``.

    Returns
    -------
    EnsembleSnapshotBundle
        Consensus parameters, IQR uncertainty, majority identifiability
        flags, and the consensus re-assessment — byte-for-byte what a
        freshly-trained ensemble produces, since both go through
        :func:`.._aggregation.aggregate_ensemble`.
    """
    uncertainties = [s.bundle.uncertainty or {} for s in seeds]
    agg = aggregate_ensemble(
        per_seed_params=[s.jc_params for s in seeds],
        per_seed_assessments=[s.bundle.assessment for s in seeds],
        per_seed_networks=[s.bundle.network for s in seeds],
        per_seed_flag_dicts=[
            u.get("identifiability_flags", {}) for u in uncertainties
        ],
        per_seed_flag_m=[
            u.get("identifiability_flag_m") for u in uncertainties
        ],
        per_seed_stages=[s.stage for s in seeds],
        requested_stage=requested_stage,
        dataset=dataset,
        device=device,
        model=model or getattr(dataset, "model", None),
        ctx=ctx,
    )

    median_uncertainty = uncertainties[agg["median_seed_index"]]
    consensus_se = dict(median_uncertainty.get("standard_errors") or {})

    return EnsembleSnapshotBundle(
        requested_stage=requested_stage,
        seeds=seeds,
        consensus_params=agg["consensus_params"],
        consensus_se=consensus_se,
        param_iqr=agg["param_iqr"],
        param_spread=agg["param_spread"],
        surface_uncertainty=agg["surface_uncertainty"],
        adequacy_concordance=agg["adequacy_concordance"],
        median_seed_index=agg["median_seed_index"],
        surface_grid_data=agg["surface_grid_data"],
        aggregated_seed_indices=agg["aggregated_indices"],
        excluded_seed_indices=agg["excluded_indices"],
        consensus_assessment=agg["consensus_assessment"],
        consensus_flags=agg["consensus_flags"],
        consensus_flag_m=agg["consensus_flag_m"],
    )


def set_seed_export_snapshot(ttl_path: Path, stage: str) -> bool:
    """Point one seed activity's ``dyn:hasExportSnapshot`` at ``stage``.

    The seed activity is written once, during training, with the
    stage :func:`resolve_seed_stage` picked for that seed.  A later
    rebuild at a different stage rewrites the seed's parameter card
    and training-card JSON but leaves the activity behind, so the
    card and the predicate naming the checkpoint it describes drift
    apart — the split ``_compare_snapshot_params`` in
    :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state._artefact_preflight`
    blocks the export on.  This is the missing half of
    :func:`rewrite_seed_cards`.

    Surgical rather than a full re-write: the activity carries the
    run's whole provenance record, none of which a re-derivation
    changes.  Parsed and re-serialised with rdflib, mirroring
    ``_set_is_active_in_ttl`` in that package's ``calibration_writer``.

    Parameters
    ----------
    ttl_path : pathlib.Path
        One seed's ``[<run_name>_]calibration_activity.ttl``.
    stage : str
        Stage the seed's cards now describe —
        :attr:`SeedSnapshot.stage`, not the requested stage: a seed
        that fell back to ``final`` must say so.

    Returns
    -------
    bool
        ``True`` when the file was rewritten; ``False`` when it
        already named ``stage`` (nothing to do) or carries no
        ``dyn:hasCalibrationConfig`` node to hang the predicate on.
    """
    from rdflib import Graph, Literal, URIRef
    from rdflib.namespace import XSD

    predicate = URIRef(f"{_DYN_NS}hasExportSnapshot")

    graph = Graph()
    graph.parse(str(ttl_path), format="turtle")

    existing = list(graph.triples((None, predicate, None)))
    if existing and all(str(obj) == stage for _s, _p, obj in existing):
        return False

    literal = Literal(stage, datatype=XSD.string)
    if existing:
        for subject, _p, obj in existing:
            graph.remove((subject, predicate, obj))
            graph.add((subject, predicate, literal))
    else:
        # Pre-selector runs (< 2026-08-05) have no such triple; hang
        # one on the CalibrationConfig BNode, where the writers put
        # it, so a retrofitted run reads like a freshly-written one.
        config_nodes = list(graph.objects(
            None, URIRef(f"{_DYN_NS}hasCalibrationConfig"),
        ))
        if not config_nodes:
            logger.warning(
                "%s has no dyn:hasCalibrationConfig node — cannot record "
                "dyn:hasExportSnapshot %r on it.", ttl_path.name, stage,
            )
            return False
        for node in config_nodes:
            graph.add((node, predicate, literal))

    graph.serialize(destination=str(ttl_path), format="turtle")
    return True


def _read_stored_card(ttl_path: Path) -> dict[str, Any]:
    """
    Read what a seed-card rewrite keeps from the card in ``ttl_path``.

    A snapshot re-derives a card's numbers (parameters, standard errors,
    quality measurements and what they were judged against); the card's
    standing is not the snapshot's to change:

    - ``created_by`` / ``created_date`` -- the creation stamps;
    - ``is_active`` -- ``dyn:isActive``: a merged ensemble's members are
      exported single-seed runs, one of which may be its material's
      active card;
    - ``parent_card_uri`` -- ``prov:wasDerivedFrom``, a Fork's lineage,
      and ``parent_card_digest`` -- the checksum of the parent's values
      then (``prov:qualifiedDerivation``), when the card recorded it.

    Also ``mat224_tables``: the local names of the card's
    ``dyn:hasMAT224Table`` links, which the rewrite reports and does not
    carry (the tables were generated from the parameters it replaces).

    Parameters
    ----------
    ttl_path : pathlib.Path
        A parameter card TTL.

    Returns
    -------
    dict of str to Any
        The keys the card has, in the payload shape of
        :meth:`CalibrationTTLWriter.write_parameter_card`; URIs in the
        ``dyn:`` namespace come back prefixed.  The card is the subject
        carrying ``dyn:isActive`` (every card writer emits it), else the
        one carrying ``dyn:hasCreatedBy``.  ``{}`` for an unreadable
        file or one without a card.
    """
    from rdflib import Graph, URIRef
    from rdflib.namespace import PROV

    from dynamat.ontology.payload_checksum import read_derivations

    dyn = "https://dynamat.utep.edu/ontology#"

    def short(node: Any) -> str:
        text = str(node)
        return "dyn:" + text[len(dyn):] if text.startswith(dyn) else text

    g = Graph()
    try:
        g.parse(str(ttl_path), format="turtle")
    except Exception:
        logger.debug("Could not read the stored card %s", ttl_path, exc_info=True)
        return {}
    subject = (next(g.subjects(URIRef(dyn + "isActive"), None), None)
               or next(g.subjects(URIRef(dyn + "hasCreatedBy"), None), None))
    if subject is None:
        return {}
    out: dict[str, Any] = {}
    creator = g.value(subject, URIRef(dyn + "hasCreatedBy"))
    if creator is not None:
        out["created_by"] = short(creator)
    created = g.value(subject, URIRef(dyn + "hasCreatedDate"))
    if created is not None:
        out["created_date"] = str(created)
    active = g.value(subject, URIRef(dyn + "isActive"))
    if active is not None:
        out["is_active"] = str(active).strip().lower() == "true"
    parent = g.value(subject, PROV.wasDerivedFrom)
    if parent is not None:
        out["parent_card_uri"] = short(parent)
        digest = read_derivations(g, subject).get(str(parent))
        if digest is not None:
            out["parent_card_digest"] = digest
    tables = sorted(short(t) for t in g.objects(subject, URIRef(dyn + "hasMAT224Table")))
    if tables:
        out["mat224_tables"] = tables
    return out


def rewrite_seed_cards(
    bundle: EnsembleSnapshotBundle,
    seed_meta: list[dict[str, Any]],
    dataset: "CalibrationDataset",
    ontology_manager: "OntologyManager",
    applicability: list[dict[str, Any]],
    dqv_metrics_fn: Any,
    model: "ConstitutiveModel | None" = None,
    *,
    modified_by: str | None = None,
) -> list[Path]:
    """Rewrite each seed's cards — and the stage tag naming them — in place.

    The retrofit half of the feature: a *fresh* ensemble writes its
    per-seed cards from the snapshot in the first place, but a
    *loaded* one already has final-epoch cards on disk.  Leaving them
    behind is exactly the 058/059 split at ensemble scale — the
    ensemble card would name ``best_clean`` while its members
    describe the final epoch.

    Three files per seed: ``parameter_card.ttl``,
    ``training_card.json``, and the ``dyn:hasExportSnapshot`` on
    ``calibration_activity.ttl``
    (:func:`set_seed_export_snapshot`).  The third was missing until
    2026-08-06 and produced the mirror-image split *inside* one seed:
    a rebuild at ``final`` rewrote the cards but left the training-time
    ``"best_clean"`` on the activity, so the export pre-flight compared
    final-epoch card values against the ``best_clean`` checkpoint and
    blocked every ensemble whose seeds did not all latch.

    Parameters
    ----------
    bundle : EnsembleSnapshotBundle
        Output of :func:`rederive_ensemble_snapshot`.
    seed_meta : list[dict]
        One dict per seed, positionally aligned with
        ``bundle.seeds``, carrying the identity the writers need:
        ``card_id``, ``activity_id``, ``seed``.  The GUI builds these
        from ``EnsembleResult.seed_results``.
    dataset : CalibrationDataset
        Supplies ``material_uri`` and ``edot_ref``.
    ontology_manager : OntologyManager
        Namespace resolution for :class:`CalibrationTTLWriter`.
    applicability : list[dict]
        Applicability payload
        (:func:`~dynamat.models.calibration.io.applicability.applicability_conditions`),
        identical for every seed
        (they share the dataset).
    dqv_metrics_fn : callable
        ``summary -> list[dict]`` reshaper — the runner's
        ``_seed_dqv_metrics``, passed in to keep this module free of
        a back-import into :mod:`..runner`.
    model : ConstitutiveModel or None, default None
        Resolved model driving the card's RDF class and per-parameter
        predicates.  Falls back to ``dataset.model``.
    modified_by : str or None, optional
        ``dyn:User`` URI of the user running the retrofit, stamped as
        ``dyn:hasModifiedBy``.  Each card keeps the creation stamps it
        carries on disk (:func:`_read_stored_card`); a card with no
        creator on disk is credited to ``modified_by``.  With neither,
        the writer refuses the card (it requires a creator), which the
        per-seed best-effort handling logs and skips.

    Returns
    -------
    list[pathlib.Path]
        Every file rewritten, in write order.

    Notes
    -----
    All three writes are best-effort per seed: a seed whose card
    cannot be located is logged and skipped rather than aborting the
    rebuild, because a partially-retrofitted family is still an
    improvement over none and the export pre-flight will catch what is
    left.

    **What a rewritten card keeps.**  A loaded ensemble's seed folders
    are its members' own exported runs (``single_seed/``; a merged
    ensemble points at them in place), so the rewrite must not change
    what the snapshot does not: the card keeps its creation stamps, its
    ``dyn:isActive`` flag and its ``prov:wasDerivedFrom`` lineage
    (:func:`_read_stored_card`).  The ``dyn:hasUncertaintySource`` and
    ``dyn:usedSurfaceProfile`` follow the snapshot, whose standard
    errors and surface gate the card now publishes
    (:func:`~dynamat.models.calibration.io.ttl_writer.uncertainty_source`,
    :func:`~dynamat.models.calibration.pinn.assessment.surface_gate.profile_individual_uri`).
    ``dyn:hasMAT224Table`` links are not carried: the tables were
    generated from the parameters the rewrite replaces; the rewrite logs
    them (regenerate from the Forward Predictions page).  Until
    2026-10-19 the rewrite wrote ``dyn:isActive false`` on every card
    and dropped all five of these links.
    """
    import json

    from ...io.json_writer import TrainingCardWriter
    from ...io.ttl_writer import CalibrationTTLWriter, uncertainty_source
    from ..assessment.surface_gate import profile_individual_uri

    if model is None:
        model = getattr(dataset, "model", None)

    ttl_writer = CalibrationTTLWriter(ontology_manager)
    json_writer = TrainingCardWriter()
    written: list[Path] = []

    for index, snapshot in enumerate(bundle.seeds):
        try:
            meta = seed_meta[index]
        except IndexError:
            logger.warning(
                "No identity metadata for seed %s; skipping its card "
                "rewrite.", snapshot.seed_dir.name,
            )
            continue

        uncertainty = snapshot.bundle.uncertainty or {}
        assessment = snapshot.bundle.assessment or {}
        summary = assessment.get("summary") or {}

        card_path = resolve_run_file(snapshot.seed_dir, "parameter_card.ttl")
        if card_path is not None:
            try:
                stored = _read_stored_card(card_path)
                if stored.get("mat224_tables"):
                    logger.warning(
                        "%s: dropping its MAT_224 table links (%s); they were "
                        "generated from the parameters the %r snapshot replaces. "
                        "Regenerate them from the Forward Predictions page.",
                        card_path.name, ", ".join(stored["mat224_tables"]),
                        snapshot.stage,
                    )
                profile_name = summary.get("surface_profile")
                profile_version = summary.get("surface_profile_version")
                ttl_writer.write_parameter_card({
                    # Rewriting in place is a modification: keep the
                    # card's creation stamps, record who retrofitted it.
                    "created_by": stored.get("created_by") or modified_by,
                    "created_date": stored.get("created_date"),
                    "modified_by": modified_by,
                    "modified_date": datetime.now().isoformat(),
                    "card_id": meta["card_id"],
                    "material_uri": dataset.material_uri,
                    "activity_uri": f"dyn:{meta['activity_id']}",
                    "seed": meta.get("seed"),
                    # The card's standing is not the snapshot's to change
                    # (Notes); a fresh seed card is inactive.
                    "is_active": stored.get("is_active", False),
                    "parent_card_uri": stored.get("parent_card_uri"),
                    "parent_card_digest": stored.get("parent_card_digest"),
                    "model": model,
                    "jc_params": snapshot.jc_params,
                    "standard_errors": uncertainty.get("standard_errors") or {},
                    "uncertainty_source": uncertainty_source(uncertainty),
                    "surface_profile_uri": (
                        profile_individual_uri(str(profile_name), str(profile_version))
                        if profile_name and profile_version else ""
                    ),
                    "edot_ref": dataset.edot_ref,
                    "applicability": applicability,
                    "dqv_metrics": dqv_metrics_fn(summary),
                    "identifiability_flags":
                        uncertainty.get("identifiability_flags", {}),
                    "identifiability_flag_m":
                        uncertainty.get("identifiability_flag_m", "unknown"),
                }, card_path)
                written.append(card_path)
            except Exception:
                logger.warning(
                    "Failed to rewrite %s from the %r snapshot; the seed's "
                    "card still describes its previous derivation.",
                    card_path, snapshot.stage, exc_info=True,
                )

        # The activity's dyn:hasExportSnapshot names the checkpoint the
        # cards above describe.  Written once at training time with
        # this seed's own resolved stage, it goes stale the moment a
        # rebuild moves the cards to another stage — the drift the
        # export pre-flight reports as a head-parameter mismatch.
        activity_path = resolve_run_file(
            snapshot.seed_dir, "calibration_activity.ttl",
        )
        if activity_path is not None:
            try:
                if set_seed_export_snapshot(activity_path, snapshot.stage):
                    written.append(activity_path)
            except Exception:
                logger.warning(
                    "Failed to retag %s to the %r snapshot; its cards and "
                    "its dyn:hasExportSnapshot now disagree and the export "
                    "pre-flight will block.",
                    activity_path, snapshot.stage, exc_info=True,
                )

        json_path = resolve_run_file(snapshot.seed_dir, "training_card.json")
        if json_path is None:
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning(
                "Could not read %s; skipping its JSON refresh.",
                json_path, exc_info=True,
            )
            continue
        payload.update({
            "jc_params": snapshot.jc_params,
            "sigmoid_values": snapshot.bundle.sigmoid_values,
            "standard_errors": uncertainty.get("standard_errors") or {},
            "covariance_matrix": uncertainty.get("covariance_matrix"),
            "correlation_matrix": uncertainty.get("correlation_matrix"),
            "assessment_summary": summary,
            "identifiability_flag_m":
                uncertainty.get("identifiability_flag_m", "unknown"),
            "export_snapshot": snapshot.stage,
            "snapshot_epoch": snapshot.bundle.epoch,
        })
        try:
            json_writer.write(payload, json_path)
            written.append(json_path)
        except Exception:
            logger.warning(
                "Failed to rewrite %s from the %r snapshot.",
                json_path, snapshot.stage, exc_info=True,
            )

    return written
