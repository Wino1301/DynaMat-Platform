"""Unified export pipeline for the calibration wizard.

Role
----
Single :func:`export_calibration_session` entry that takes the wizard's
in-memory :class:`CalibrationState`, an :class:`OntologyManager`, and a
destination directory; assembles the activity / parameter-card /
training-card input dicts in the shape the
:mod:`dynamat.models.calibration.io` writers expect; emits the TTL +
JSON via those writers; and copies the full training output tree
(``state.output_dir``) into the destination so the user gets every
artefact (CSVs, checkpoints, surfaces) alongside the freshly-written
TTL.

Destinations are resolved by :func:`resolve_calibration_destination`,
which lays runs out under :attr:`Config.CALIBRATION_DIR` as
``<material_slug>/{PINN|FIT}_<YYYY-MM-DD>_<NNN>/``.  The wizard
trains into a tempdir (``state.output_dir``) and promotes that tree to
the resolver-computed path on save — single-seed and ensemble runs use
the same destination shape.

Mirrors :mod:`dynamat.models.calibration.fit.io.writer.write_outputs` and the
TTL emission in
:mod:`dynamat.models.calibration.pinn.ensemble.runner._write_seed_ttl` so the
GUI-emitted output is byte-equivalent to the notebook / runner paths.
Decision 4 + Decision 5 of the strength-model calibration plan.

Two paths by mode:

- **Single-seed**: the trainer + assessor + surface generator have
  already written CSVs + checkpoint into ``state.output_dir``, but
  **not** the activity / parameter-card TTL.  This helper writes them
  fresh via :class:`CalibrationTTLWriter` + :class:`TrainingCardWriter`,
  then copies the whole tree to the destination.
- **Ensemble**: :class:`EnsembleRunner.run` already wrote every TTL +
  JSON (per-seed + ensemble-level) into ``state.output_dir`` during
  training.  This helper skips the write step and only copies the
  tree.  Re-emitting from the in-memory ``EnsembleResult`` would
  duplicate the runner's work and risk divergence if the in-memory
  dataclass doesn't carry every field the runner wrote.

Ontology Terms
--------------
No URIs added at this level — every triple goes through
:mod:`dynamat.models.calibration.io.ttl_writer`.  This module provides:

- ``dyn:hasMethod dyn:PINN`` or ``dyn:hasMethod dyn:SimplifiedFit``
  on the activity (URI individual references, not literals).

A loaded run that is written again in place keeps what its records say of
the run itself (``_RUN_FACTS``): ``prov:startedAtTime`` /
``prov:endedAtTime``, ``prov:used``, ``prov:qualifiedUsage``,
``prov:wasInformedBy``, ``prov:wasDerivedFrom``, ``dyn:usedJCBounds`` /
``dyn:usedZABounds``, ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate``,
``dyn:hasUser``, ``dyn:hasAppCommit``, ``dyn:hasUncommittedChanges``,
``rdfs:comment`` (a note on the record, which no writer emits) and the
card's applicability ranges (``dyn:hasApplicableStrainRange`` /
``dyn:hasApplicableStrainRateRange`` / ``dyn:hasApplicableTstarRange``: the
tests as the run read them, where a rewrite reads today's files).  The
card's ``dyn:hasMAT224Table`` links, to tables generated from its values,
are kept while those values are (``_LINKS_TO_DERIVED_FILES``).

Related Modules
---------------
- :mod:`dynamat.models.calibration.io.ttl_writer` — emits the TTL.
- :mod:`dynamat.models.calibration.io.json_writer` — emits the JSON.
- :mod:`dynamat.models.calibration.fit.io.writer` — notebook precedent
  (mirrors the dict-assembly shape).
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — equivalent caller
  for in-tree ensemble runs; :func:`rewrite_ensemble_artefacts`
  re-drives its output writers so a retrofitted ensemble emits the
  same graph shapes a freshly-trained one does.
- :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` —
  :func:`rewrite_seed_cards`, the per-member half of that retrofit.

Public API
----------
- :func:`export_calibration_session`
- :func:`prepare_calibration_artefacts`
- :func:`finalize_calibration_export`
- :func:`resolve_calibration_destination`
- :func:`records_holding_runs`
- :func:`describe_holding_records`
- :func:`rewrite_ensemble_artefacts`
- :func:`set_run_active`
"""

from __future__ import annotations

import logging
import re
import shutil
import time
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Iterator

from rdflib import BNode, Graph, URIRef
from rdflib.namespace import PROV, RDFS

from dynamat.file_moves import rename_when_free
from dynamat.models.calibration.io.applicability import applicability_conditions
from dynamat.models.calibration.io.quality_metrics import quality_measurements
from dynamat.models.calibration.io.run_names import RUN_NAME_RE, parse_run_name
from dynamat.ontology.card_digest import card_value_digest
from dynamat.ontology.core.namespace_manager import (
    DYN_NAMESPACE_URI,
    NamespaceManager,
)
from dynamat.ontology.kept_analyses import keep_run_inputs
from dynamat.ontology.provenance import (
    CREATION_STAMPS,
    HAS_APP_COMMIT,
    HAS_UNCOMMITTED_CHANGES,
)

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

    from .calibration_state import CalibrationState

logger = logging.getLogger(__name__)

#: Per record file: the predicate that identifies the record, then what it
#: states of the run itself, which a rewrite in place keeps.  A card's
#: applicability ranges are those of its tests as the run read them; a
#: rewrite would compute them again from the files as they are today.
_CREATION_STAMPS = tuple(URIRef(predicate) for predicate in CREATION_STAMPS)
_APPLICABILITY_RANGES = tuple(
    URIRef(DYN_NAMESPACE_URI + name) for name in (
        "hasApplicableStrainRange", "hasApplicableStrainRateRange",
        "hasApplicableTstarRange",
    )
)
_RUN_FACTS: dict[str, tuple[URIRef, ...]] = {
    "calibration_activity.ttl": (
        PROV.startedAtTime,
        PROV.startedAtTime, PROV.endedAtTime,
        PROV.used, PROV.qualifiedUsage, PROV.wasInformedBy,
        URIRef(DYN_NAMESPACE_URI + "usedJCBounds"),
        URIRef(DYN_NAMESPACE_URI + "usedZABounds"), RDFS.comment,
        *_CREATION_STAMPS, URIRef(DYN_NAMESPACE_URI + "hasUser"),
        URIRef(HAS_APP_COMMIT), URIRef(HAS_UNCOMMITTED_CHANGES),
    ),
    "parameter_card.ttl": (
        URIRef(DYN_NAMESPACE_URI + "isActive"),
        PROV.wasDerivedFrom, PROV.qualifiedDerivation, RDFS.comment, *_CREATION_STAMPS,
        *_APPLICABILITY_RANGES,
    ),
}

#: A parameter card's links to files generated from its values: the MAT_224
#: tables of the Forward Predictions page.  A rewrite in place writes none
#: (it does not run the forward solver), so it keeps the stored links beside
#: any it wrote while the card's values are unchanged; once a rebuild has
#: changed them the tables no longer describe the card, and are dropped.
_LINKS_TO_DERIVED_FILES = (URIRef(DYN_NAMESPACE_URI + "hasMAT224Table"),)


@contextmanager
def log_wall_time(label: str) -> "Iterator[None]":
    """Log wall-clock duration of the wrapped block at DEBUG level.

    Used by the calibration export pipeline to surface per-step
    timings without adding a CLI flag — set the
    ``dynamat.gui.widgets.analysis.strength_model_calibration``
    logger to ``DEBUG`` to see them.  Public (no leading underscore)
    so the Export page's SHACL-validation step can use the same
    helper for symmetry across the three pipeline phases (prepare /
    validate / finalize).

    Always emits a single ``logger.debug`` line on exit — both on
    success and on exception — so partial-failure timings are still
    recorded.  Re-raises any exception unchanged.

    Parameters
    ----------
    label : str
        Short descriptor used in the debug message ("prepare",
        "validate", "finalize").  Appears as
        ``"<label> took X.XXXs"``.
    """
    t0 = time.monotonic()
    try:
        yield
    finally:
        dt = time.monotonic() - t0
        logger.debug("%s took %.3fs", label, dt)

# Method half of a run's folder/URI prefix, keyed by the method dispatch
# label (``_resolve_method_label``).  The FULL prefix is
# ``{model_abbrev}{method}`` — e.g. ``JCPINN`` / ``ZAPINN`` / ``JCFIT`` /
# ``ZAFIT`` — so the artefact name reflects BOTH the calibrated model and
# the method (a JC-PINN run and a ZA-PINN run carry different parameter
# sets, so their activities must be distinguishable by name).  The method
# half is model-agnostic (it matches the ``dyn:PINN`` / ``dyn:SimplifiedFit``
# method individual); the model half comes from ``state.model.abbrev``
# (see :func:`_run_prefix`).
_METHOD_PREFIX = {
    "PINN": "PINN",
    "SimplifiedFit": "FIT",
}

# Fallback model abbreviations by family, used when a resolved model lacks
# an explicit ``abbrev`` (older descriptors / test doubles).
_FAMILY_ABBREV = {
    "johnson_cook": "JC",
    "zerilli_armstrong": "ZA",
}

# Modern run-folder naming: ``{METHOD}_{MATERIAL}_{NNN}`` for single-
# seed (e.g. ``PINN_A356_001``) and
# ``{METHOD}_{MATERIAL}_Ensemble_{NNN}`` for the ensemble aggregate.
# The pattern is owned by ``calibration.io.run_names`` — this module
# mints run names, the FEA comparison plot reads meaning back out of
# them, and one shared regex keeps the two from drifting.  Aliased
# rather than inlined so the call sites below stay unchanged.
_RUN_NAME_RE = RUN_NAME_RE

# Sub-directory under the per-material root that holds single-seed
# runs (both standalone runs and per-seed slices of ensemble runs).
# Ensemble aggregates live in a sibling ``ensemble/`` sub-directory.
# Split is by run type, not by training method, so a future
# ``SimplifiedFit`` ensemble would land under
# ``<material>/ensemble/FIT_<material>_Ensemble_<NNN>/``.
_SINGLE_SEED_SUBDIR = "single_seed"
_ENSEMBLE_SUBDIR = "ensemble"

# A run's URIs that other records name: its parameter card (a fork's
# prov:wasDerivedFrom / prov:used, a simulation's prov:used, an
# ensemble's prov:hadMember) and its activity (a fork's
# prov:wasInformedBy).  Matched in the file text, prefixed, full or
# literal; the run name is the captured group.
#: The most records a held-number message names one by one; the rest
#: are counted.  The card the FEA matrix ran on is named by hundreds of
#: simulations.
_MAX_NAMED_RECORDS = 5

_NAMED_RUN_RE = re.compile(
    rb"(?<![A-Za-z0-9_-])([A-Z]+_[A-Za-z0-9_-]+?_\d{3})_Calib(?:Card|Activity)\b"
)


def resolve_calibration_destination(
    state: "CalibrationState",
    base_dir: Path | str | None = None,
    *,
    ontology_manager: "OntologyManager | None" = None,
    sequence: int | None = None,
    is_ensemble: bool | None = None,
) -> Path:
    """Compute the canonical destination path for a finished calibration.

    Layout, by run type:

    - **Single-seed**:
      ``<base>/<material>/single_seed/<METHOD>_<material>_<NNN>/``
      where ``NNN`` is the smallest 3-digit integer not yet used under
      the ``single_seed/`` directory for this material.
    - **Ensemble**:
      ``<base>/<material>/ensemble/<METHOD>_<material>_Ensemble_<NNN>/``
      with an independent counter scoped to the ``ensemble/``
      sub-directory.  The N constituent seeds of the ensemble are
      separately allocated under ``single_seed/`` (each gets its own
      run folder), with cross-folder ``prov:hadMember`` links written
      into the ensemble parameter card — that allocation lives in
      :func:`finalize_calibration_export` (next commit).

    Per-material counters are independent across run types — a fresh
    A356 ensemble at index 001 doesn't collide with single-seed runs
    at 001-005.  Each counter takes the sub-directory's folders and the
    numbers records still hold (:func:`_next_run_sequence`).

    Parameters
    ----------
    state : CalibrationState
        Wizard state.  ``material_name`` drives the material-slug
        component; ``method_uri`` selects the prefix
        (``PINN`` / ``FIT``); ``is_ensemble()`` selects the
        sub-directory + naming pattern.
    base_dir : pathlib.Path or str or None, default None
        Override for the calibration root.  When ``None``, defaults to
        :attr:`dynamat.config.Config.CALIBRATION_DIR`
        (``user_data/calibration/``) — or to
        :attr:`Config.RESTRICTED_CALIBRATION_DIR` when
        *ontology_manager* is provided and ``state.material_uri``
        carries ``dyn:isExportControlled true``.
    ontology_manager : OntologyManager or None, default None
        Enables export-control routing of the default root.  When
        ``None`` (legacy callers), the open root is used unchanged.
    sequence : int or None, default None
        Explicit run sequence override (the Export page's Run # spin
        box), taken as given: the page refuses a held one before it
        writes (:func:`_records_naming_runs`).  When ``None``, the next
        free sequence is auto-allocated (:func:`_next_run_sequence`) —
        the multi-writer collision window this override exists to
        escape: two workstations can auto-allocate the same slot, and
        the manual override (or the contested auto-renumber) picks a
        different one.
    is_ensemble : bool or None, default None
        Override for ``state.is_ensemble()``.  Needed by the ensemble
        *merge* path (:mod:`.ensemble_merge`), which must allocate an
        ``ensemble/`` slot **before** it has an
        :class:`EnsembleResult` to put in ``state.training_result`` —
        the aggregation writes into the resolved folder, so the folder
        has to exist as a name first.  ``None`` keeps the inferred
        behaviour every other caller relies on.

    Returns
    -------
    pathlib.Path
        Resolved leaf path; the directory does **not** yet exist —
        :func:`finalize_calibration_export` creates it during
        promotion.
    """
    from dynamat.config import Config

    if base_dir is None:
        base = Path(Config.CALIBRATION_DIR)
        if ontology_manager is not None and state.material_uri:
            from dynamat.ontology.query.export_control import (
                calibration_root_for_material,
            )
            base = calibration_root_for_material(ontology_manager, state.material_uri)
    else:
        base = Path(base_dir)

    material_slug = _material_slug(state.material_name)
    prefix = _run_prefix(state)
    if is_ensemble is None:
        is_ensemble = state.is_ensemble()

    sub_dir_name = _ENSEMBLE_SUBDIR if is_ensemble else _SINGLE_SEED_SUBDIR
    sub_dir = base / material_slug / sub_dir_name
    seq = (
        sequence if sequence is not None
        else _next_run_sequence(sub_dir, prefix, material_slug, ensemble=is_ensemble)
    )

    if is_ensemble:
        run_name = f"{prefix}_{material_slug}_Ensemble_{seq:03d}"
    else:
        run_name = f"{prefix}_{material_slug}_{seq:03d}"
    return sub_dir / run_name


def _material_slug(name: str | None) -> str:
    """Slugify a material name for use as a directory component.

    Keeps alphanumerics, dashes, and underscores; collapses runs of
    whitespace to a single underscore; drops everything else.  Empty
    or ``None`` input yields ``"unknown"``.
    """
    if not name:
        return "unknown"
    cleaned = re.sub(r"\s+", "_", name.strip())
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "", cleaned)
    return cleaned or "unknown"


def _model_abbrev(state: "CalibrationState") -> str:
    """Model half of the run prefix (``JC`` / ``ZA``) from the resolved model."""
    model = state.model
    return getattr(model, "abbrev", "") or _FAMILY_ABBREV.get(
        getattr(model, "family", ""), ""
    )


def _run_prefix(state: "CalibrationState") -> str:
    """Run folder/URI prefix ``{model_abbrev}{method}`` (e.g. ``ZAPINN``).

    The model half (``JC`` / ``ZA``) comes from the resolved constitutive
    model so a JC-PINN run and a ZA-PINN run get distinct, content-revealing
    names; the method half (``PINN`` / ``FIT``) comes from the method label.
    """
    label = _resolve_method_label(state)
    method = _METHOD_PREFIX.get(label, "PINN")
    return f"{_model_abbrev(state)}{method}"


def _records_naming_runs(
    roots: Iterable[Path], *, skip: Iterable[Path] = (),
) -> dict[str, list[Path]]:
    """Run names whose card or activity a record names, with the records.

    A run's number is held while any record names its parameter card
    or its activity: a fork's parent link, a simulation's card, an
    ensemble's member.  Deleting the run does not delete those records,
    so a new run given the number would take over their links. This
    is the one answer to "which numbers are held" for the allocator
    (:func:`_next_run_sequence`) and, through
    :func:`records_holding_runs`, for the Export page's check on a
    number chosen by hand and the delete warning in the Model Browser.

    Parameters
    ----------
    roots : Iterable of pathlib.Path
        Directories searched recursively for ``*.ttl``; missing ones are
        skipped, overlapping ones read once.
    skip : Iterable of pathlib.Path, default ()
        Folders whose records are not counted: the run being checked
        (its own files name its card) or the runs about to be deleted.

    Returns
    -------
    dict[str, list[pathlib.Path]]
        Run name -> the records naming its card or activity, sorted.

    Notes
    -----
    A text scan, not the reference index: it reads every TTL under the
    roots (about 1100 files, 0.5 s on the lab tree, 2026-12-28) where a
    cold index parse takes 45 s, and it is run on the GUI thread at
    allocation time.  A mention in a literal (a note naming
    ``JCPINN_SS316_003_CalibCard``) holds the number too; holding one
    too many is harmless, reusing one a record names is not.
    """
    skipped = [Path(s).resolve() for s in skip]
    seen: set[Path] = set()
    named: dict[str, list[Path]] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for ttl in root.rglob("*.ttl"):
            resolved = ttl.resolve()
            if resolved in seen or any(resolved.is_relative_to(s) for s in skipped):
                continue
            seen.add(resolved)
            data = ttl.read_bytes()
            if b"_Calib" not in data:
                continue
            for name in {m.decode("ascii") for m in _NAMED_RUN_RE.findall(data)}:
                named.setdefault(name, []).append(ttl)
    return {name: sorted(paths) for name, paths in named.items()}


def _held_roots(run_dir: Path) -> tuple[Path, ...]:
    """The roots whose records may name a run allocated in *run_dir*.

    *run_dir* is ``<calibration root>/<material>/<single_seed|ensemble>``.
    A configured calibration root gives every configured data root
    (:func:`~dynamat.sync.reconcile.referrer_roots`: a simulation in the
    restricted tree may name an open run); any other root gives its own
    data tree only, so an allocation in a scratch tree never reads the
    lab's records.  A folder outside that layout gives no roots: its
    calibration root cannot be told, and a guess could be a drive root.
    """
    from dynamat.config import config
    from dynamat.sync.reconcile import referrer_roots

    run_dir = Path(run_dir)
    if run_dir.name not in (_SINGLE_SEED_SUBDIR, _ENSEMBLE_SUBDIR):
        return ()
    base = run_dir.parent.parent
    configured = {Path(r).resolve() for r in config.calibration_roots()}
    if base.resolve() in configured:
        return referrer_roots()
    return tuple(dict.fromkeys((base, *referrer_roots(base.parent))))


def records_holding_runs(run_dirs: Iterable[Path]) -> dict[str, list[Path]]:
    """The records outside *run_dirs* that name one of these runs.

    Parameters
    ----------
    run_dirs : Iterable of pathlib.Path
        Run folders (existing or not) under
        ``<calibration root>/<material>/<single_seed|ensemble>/``: a
        destination about to be written, or runs about to be deleted.

    Returns
    -------
    dict[str, list[pathlib.Path]]
        Run name -> the records naming its card or activity, for the
        runs some record names; records inside *run_dirs* do not count.
        A run listed here holds its number.
    """
    run_dirs = [Path(d) for d in run_dirs]
    roots = dict.fromkeys(root for d in run_dirs for root in _held_roots(d.parent))
    named = _records_naming_runs(roots, skip=run_dirs)
    return {d.name: named[d.name] for d in run_dirs if d.name in named}


def describe_holding_records(holders: dict[str, list[Path]]) -> list[str]:
    """One line per held run, for a dialog.

    Parameters
    ----------
    holders : dict[str, list[pathlib.Path]]
        As returned by :func:`records_holding_runs`.

    Returns
    -------
    list[str]
        ``"<run> — N records: <folder>/<file>, ... and M more"``, the
        first :data:`_MAX_NAMED_RECORDS` records named.
    """
    lines = []
    for name, paths in holders.items():
        shown = ", ".join(f"{p.parent.name}/{p.name}" for p in paths[:_MAX_NAMED_RECORDS])
        if len(paths) > _MAX_NAMED_RECORDS:
            shown += f" and {len(paths) - _MAX_NAMED_RECORDS} more"
        noun = "record" if len(paths) == 1 else "records"
        lines.append(f"{name} — {len(paths)} {noun}: {shown}")
    return lines


def _held_run_sequences(
    run_dir: Path, prefix: str, material_slug: str, *, ensemble: bool,
) -> frozenset[int]:
    """The numbers of this counter that records still hold.

    Parameters
    ----------
    run_dir, prefix, material_slug, ensemble
        As for :func:`_next_run_sequence`: the counter's folder and the
        name pattern it allocates.

    Returns
    -------
    frozenset[int]
        Sequences whose run's card or activity some record names
        (:func:`_records_naming_runs` over :func:`_held_roots`), whether
        or not the run's folder still exists.
    """
    sequences = set()
    for name in _records_naming_runs(_held_roots(run_dir)):
        parsed = parse_run_name(name)
        if (
            parsed is not None
            and parsed.prefix == prefix
            and parsed.material == material_slug
            and parsed.is_ensemble == ensemble
        ):
            sequences.add(parsed.sequence)
    return frozenset(sequences)


def _next_run_sequence(
    run_dir: Path,
    prefix: str,
    material_slug: str,
    *,
    ensemble: bool,
    held: Iterable[int] | None = None,
) -> int:
    """Next 3-digit sequence: one past every number in use or held.

    Returns ``max(NNN) + 1`` over the run folders in ``run_dir`` and
    the numbers records still hold (:func:`_held_run_sequences`); ``1``
    when there are none.

    Parameters
    ----------
    run_dir : Path
        The ``single_seed/`` or ``ensemble/`` sub-directory under the
        material root.  Each scope has an independent counter.
    prefix : str
        Method prefix (``PINN`` / ``FIT``).
    material_slug : str
        Material slug — used to disambiguate sibling materials that
        share a directory tree (only this material's prefix should
        contribute to the counter).
    ensemble : bool
        ``True`` to match ``{prefix}_{material}_Ensemble_NNN`` style
        names; ``False`` to match ``{prefix}_{material}_NNN``.
    held : Iterable of int or None, default None
        The held numbers, when the caller already has them (a loop
        allocating several slots scans once); ``None`` scans.

    Notes
    -----
    A number is held while a record names its run's card or activity,
    folder or no folder: a deleted run's number used to be handed out
    again when it was the highest, and the new run then took over the
    links of every fork and simulation that named the old one.  It
    frees itself once no record names the card any more.

    The 999-run ceiling is intentional — the format reserves three
    digits so the directory listing stays aligned.  Independent
    allocation per the user's explicit preference: a new ensemble run
    doesn't need to coordinate with any concurrent single-seed run
    (single-process wizard, no race window).
    """
    used: set[int] = set(
        _held_run_sequences(run_dir, prefix, material_slug, ensemble=ensemble)
        if held is None else held
    )
    if run_dir.exists():
        for entry in run_dir.iterdir():
            if not entry.is_dir():
                continue
            m = _RUN_NAME_RE.match(entry.name)
            if m is None:
                continue
            if m.group("prefix") != prefix:
                continue
            if m.group("material") != material_slug:
                continue
            # An ``_Ensemble`` segment is allowed only for ensemble scans
            # and required only there.  The two scopes use independent
            # counters and must not bleed across.
            has_ensemble = m.group("ensemble") is not None
            if has_ensemble != ensemble:
                continue
            used.add(int(m.group("seq")))
    return (max(used) + 1) if used else 1


#: Consecutive taken slots a claim will step over before giving up.
#: Only a pathological pile-up of concurrent writers reaches double
#: digits; the ceiling exists so a bug cannot spin forever.
_MAX_SLOT_CLAIM_ATTEMPTS = 50


def claim_calibration_slot(
    state: "CalibrationState",
    ontology_manager: "OntologyManager | None" = None,
    base_dir: Path | str | None = None,
) -> Path:
    """Resolve a destination and *reserve it on disk*, atomically.

    :func:`resolve_calibration_destination` only reads the directory
    listing, so between resolving and finalizing there is a window in
    which another process resolving the same material sees the same
    ``max(NNN)`` and picks the same slot.  Both then finalize into it
    (``copytree(dirs_exist_ok=True)``) and the loser's files are
    silently interleaved with the winner's — a run whose card
    describes one network while the checkpoint beside it is another.
    That window is not hypothetical for concurrent seed campaigns:
    same config and same hardware means members finish in near
    lockstep, so their exports queue up together.

    This closes it by making the claim the *creation* of the
    directory: ``mkdir(exist_ok=False)`` either succeeds — nobody
    else can now resolve that number, since the listing includes it —
    or raises, in which case the next sequence is tried.  The
    check-and-create is a single filesystem operation, which is what
    makes it safe against a concurrent writer.

    Parameters
    ----------
    state : CalibrationState
        Read for the material / method / run-type naming.
    ontology_manager : OntologyManager or None
        Enables export-control routing of the default root.
    base_dir : pathlib.Path or str or None
        Calibration-root override, forwarded unchanged.

    Returns
    -------
    pathlib.Path
        The reserved (existing, empty) destination directory.

    Raises
    ------
    RuntimeError
        If :data:`_MAX_SLOT_CLAIM_ATTEMPTS` consecutive sequences are
        already taken.

    Notes
    -----
    Same-filesystem concurrency only.  Two *workstations* exporting
    through the hub still resolve independently and are reconciled by
    the sync layer's claim + auto-renumber, which this does not
    replace.

    An empty reserved directory left behind by a blocked export is
    the caller's to clean up (see
    :func:`.campaign.export_campaign_member`); a later claim steps
    over it rather than reusing it, because an empty directory is
    indistinguishable from one whose files are still being written.
    """
    first = resolve_calibration_destination(
        state, base_dir, ontology_manager=ontology_manager,
    )
    match = _RUN_NAME_RE.match(first.name)
    start = int(match.group("seq")) if match else 1

    for offset in range(_MAX_SLOT_CLAIM_ATTEMPTS):
        candidate = resolve_calibration_destination(
            state, base_dir,
            ontology_manager=ontology_manager, sequence=start + offset,
        )
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        if offset:
            logger.info(
                "Slot %s was taken; claimed %s instead (concurrent "
                "writer on this material).", first.name, candidate.name,
            )
        return candidate

    raise RuntimeError(
        f"Could not claim a calibration slot: sequences "
        f"{start}-{start + _MAX_SLOT_CLAIM_ATTEMPTS - 1} are all taken "
        f"under {first.parent}."
    )


def prepare_calibration_artefacts(
    state: "CalibrationState",
    ontology_manager: "OntologyManager",
    destination: Path | str | None = None,
    *,
    is_active: bool = False,
    created_by: str | None = None,
    ensemble_bundle: Any = None,
) -> Path:
    """Write the calibration TTL + JSON into ``state.output_dir`` (no copy).

    Splits the write step out of :func:`export_calibration_session` so
    callers can validate the staged artefacts before they leave the
    temp area.  This is the canonical SHPB / specimen-form pattern:
    validate first, copy to the user-facing destination only on a
    conforming verdict — never ship a TTL that fails SHACL.

    Single-seed runs land three files in ``state.output_dir``
    (``<run>_calibration_activity.ttl``, ``<run>_parameter_card.ttl``,
    ``<run>_training_card.json`` where ``<run>`` is the destination
    folder name, e.g. ``PINN_A356_001``).  Ensemble runs normally
    no-op here — the :class:`EnsembleRunner` already wrote per-seed
    TTL + JSON during training, so the temp area is the
    validate-ready artefact set.  The exception is a *rebuilt*
    ensemble (``ensemble_bundle`` given): its on-disk cards still
    describe the old derivation and are rewritten by
    :func:`rewrite_ensemble_artefacts` before validation.

    Parameters
    ----------
    state : CalibrationState
        Wizard state populated by Page 1-3.  Must satisfy
        ``state.has_training_result()`` and carry a valid
        ``state.output_dir``.
    ontology_manager : OntologyManager
        Required by :class:`CalibrationTTLWriter` for namespace
        resolution + graph prefix binding.
    destination : pathlib.Path or str or None, default None
        User-facing destination the artefacts will be copied to by
        :func:`finalize_calibration_export`.  The folder's basename is
        used as the per-file prefix and as the activity / card URI
        local name (e.g. destination
        ``…/PINN_A356_001/`` → activity URI
        ``dyn:PINN_A356_001_CalibActivity``, parameter card URI
        ``dyn:PINN_A356_001_CalibCard``, files
        ``PINN_A356_001_calibration_activity.ttl`` etc.).  When
        ``None`` the function falls back to
        :func:`resolve_calibration_destination` — convenient for
        callers that don't preallocate, at the cost of a counter
        re-scan and a moment of race-window risk if two callers
        export concurrently.  The wizard's Export page always passes
        the destination explicitly.
    is_active : bool, default False
        Written as the card's ``dyn:isActive``.
    created_by : str
        ``dyn:User`` URI of the exporting user: ``dyn:hasCreatedBy`` on
        the activity and card, ``dyn:hasUser`` on the activity.
        Required despite the ``None`` default (kept for keyword
        compatibility).
    ensemble_bundle : EnsembleSnapshotBundle or None, default None
        Result of an Export-page snapshot rebuild over an ensemble.
        When given, every ensemble artefact — the per-seed cards, the
        ensemble cards, and the three ``ensemble_summary/`` CSVs — is
        rewritten from it, so the whole family describes the rebuilt
        stage.  Ignored on single-seed runs (whose rebuild is folded
        into ``state`` and flows through the normal writer).

    Returns
    -------
    pathlib.Path
        ``state.output_dir`` as a resolved :class:`Path` — the
        directory the caller should pass to its SHACL validator.

    Raises
    ------
    ValueError
        If the state lacks a training result, its ``output_dir`` is
        missing / unreadable, or ``created_by`` is empty (checked in
        that order, before anything is written).
    """
    if not state.has_training_result():
        raise ValueError("No training result to export; run training first.")
    if not state.output_dir:
        raise ValueError("state.output_dir is unset; cannot export.")
    src_dir = Path(state.output_dir)
    if not src_dir.exists():
        raise ValueError(
            f"Training output directory {src_dir} no longer exists "
            "(tempdir cleaned up?); re-run training to recreate artefacts."
        )
    if not created_by:
        raise ValueError(
            "No user selected: the calibration activity and card record "
            "the user who created them. Select a user in the action panel."
        )

    if destination is None:
        destination = resolve_calibration_destination(
            state, ontology_manager=ontology_manager,
        )
    run_name = Path(destination).name

    with log_wall_time("calibration_export.prepare"):
        if not state.is_ensemble():
            # A loaded run re-exported into its own folder: like a rebuilt
            # ensemble, it keeps its provenance and its active flag (the
            # "Mark as active" box is out of reach in view mode).
            in_place = Path(destination).resolve() == src_dir.resolve()
            if in_place:
                is_active = is_active or bool(_read_is_active_from_ttl(
                    src_dir / f"{run_name}_parameter_card.ttl"))
            with (_run_facts_kept(src_dir, f"{run_name}_") if in_place
                  else nullcontext()):
                _write_single_seed_artefacts(
                    state, ontology_manager, run_name=run_name,
                    is_active=is_active, created_by=created_by,
                )
        elif ensemble_bundle is not None:
            rewrite_ensemble_artefacts(
                state, ontology_manager, ensemble_bundle,
                run_name=run_name, created_by=created_by,
            )
        else:
            logger.info(
                "Ensemble export — runner already wrote TTL + JSON; "
                "staged artefacts already in %s.", src_dir,
            )
    return src_dir


def rewrite_ensemble_artefacts(
    state: "CalibrationState",
    ontology_manager: "OntologyManager",
    bundle: Any,
    *,
    run_name: str,
    created_by: str | None = None,
) -> None:
    """Rewrite an ensemble's whole card family from a rebuilt snapshot.

    The retrofit half of the ensemble snapshot feature.  A freshly
    trained ensemble writes every card from its snapshot stage during
    training; a *loaded* one carries cards written at whatever stage
    it originally shipped, so after an Export-page rebuild four
    groups of artefact would otherwise disagree with the numbers on
    screen:

    1. Per-seed ``parameter_card.ttl`` + ``training_card.json``.
    2. The ensemble ``parameter_card.ttl`` (consensus + IQR + the
       three DQV metrics).
    3. The ensemble ``calibration_activity.ttl`` (its
       ``dyn:hasExportSnapshot``).
    4. ``ensemble_summary/{param_spread,surface_uncertainty,
       adequacy_concordance}.csv``.

    Groups 2-4 are written by re-driving :class:`EnsembleRunner`'s own
    output writers rather than reimplementing them, so a rebuilt
    ensemble and a freshly-trained one emit byte-identical graph
    shapes.  The runner is constructed in write-only mode (no
    training, no seeds run).

    Filename form is decided from the tree, not from the caller: a
    *staged* tree (fresh run, rebuilt before its first export) still
    carries the runner's bare ``calibration_activity.ttl`` and gets
    the ``<run_name>_`` prefix later from
    :func:`_prefix_top_level_files`; writing prefixed names into it
    would strand the stale bare card, since that helper skips a
    rename whose target already exists.  A *finalized* tree is
    already prefixed and is written in place.

    Parameters
    ----------
    state : CalibrationState
        Must carry an ensemble ``training_result`` already patched
        with the bundle (the Export page does this in
        ``_apply_ensemble_bundle``), plus ``dataset`` and
        ``output_dir``.
    ontology_manager : OntologyManager
        Namespace resolution for both TTL writers.
    bundle : EnsembleSnapshotBundle
        The rebuild's output — supplies the surface-uncertainty grid
        rows and the requested stage.
    run_name : str
        Destination folder basename.  Drives both the emitted
        filenames and the ``<run_name>_Calib*`` URIs already on disk.
    created_by : str
        The user rebuilding, stamped as ``dyn:hasModifiedBy`` on every
        rewritten record; the records keep who created them and who ran
        the calibration (``_run_facts_kept``).  Required despite the
        ``None`` default: :class:`EnsembleRunner` raises ``ValueError``
        without it.

    Notes
    -----
    Per-seed rewrites are best-effort (logged and skipped on
    failure); the ensemble-level writes are not, because a
    half-written ensemble card is worse than a raised error the
    Export page can surface before anything is validated.
    """
    from dynamat.models.calibration.pinn.ensemble.runner import (
        EnsembleConfig, EnsembleRunner,
    )
    from dynamat.models.calibration.pinn.assessment.run_battery import (
        resolve_run_file,
    )
    from dynamat.models.calibration.pinn.ensemble.snapshot import (
        rewrite_seed_cards,
    )

    result = state.training_result
    seed_results = getattr(result, "seed_results", None) or []
    root = Path(state.output_dir)

    # Which filename form this tree uses.  A *staged* tree (fresh run,
    # rebuilt before its first export) carries the runner's bare
    # names and gets prefixed later by ``_prefix_top_level_files``;
    # writing prefixed names into it would leave the stale bare card
    # behind, because that helper skips a rename whose target exists.
    # A *finalized* tree (the retrofit case) is already prefixed and
    # must be written in place.
    staged = (root / "calibration_activity.ttl").is_file()
    effective_run_name = None if staged else run_name

    # The runner hard-codes ``dyn:isActive true`` on the ensemble
    # card (a fresh export's finalize step then honours the user's
    # checkbox).  A retrofit has no checkbox — the Export button is
    # hidden in view mode — so preserve whatever the card already
    # says rather than silently promoting or demoting it.
    ensemble_card = root / (
        "parameter_card.ttl" if staged else f"{run_name}_parameter_card.ttl"
    )
    was_active = _read_is_active_from_ttl(ensemble_card)

    runner = EnsembleRunner(
        state.dataset,
        EnsembleConfig(
            n_seeds=max(len(seed_results), 1),
            seeds=[getattr(sr, "seed", 0) for sr in seed_results] or [0],
            training_config=state.training_config,
            labels=[getattr(sr, "label", f"seed_{i + 1:02d}")
                    for i, sr in enumerate(seed_results)] or None,
            snapshot_stage=bundle.requested_stage,
        ),
        root,
        ontology_manager=ontology_manager,
        calibration_config=state.build_calibration_config_dict(),
        created_by=created_by,
        run_name=effective_run_name,
    )

    # 1. Per-seed cards — identity comes from the seed results, whose
    # card / activity IDs already match the on-disk URIs (the loader
    # derives them from each seed folder's name).  Each keeps what its
    # stored card says of its run, as the ensemble's own records do below:
    # the rewrite carries the card's standing itself, this the rest
    # (a comment, the applicability ranges, the MAT_224 links).
    with ExitStack() as kept:
        for snapshot in bundle.seeds:
            card = resolve_run_file(snapshot.seed_dir, "parameter_card.ttl")
            if card is not None:
                kept.enter_context(_run_facts_kept(
                    card.parent, card.name.removesuffix("parameter_card.ttl"),
                    files=("parameter_card.ttl",),
                ))
        rewrite_seed_cards(
            bundle,
            [
                {
                    "card_id": sr.card_id,
                    "activity_id": sr.activity_id,
                    "seed": getattr(sr, "seed", None),
                }
                for sr in seed_results
            ],
            state.dataset,
            ontology_manager,
            applicability_conditions(state.dataset),
            model=state.model,
            modified_by=created_by,
        )

    # 2-4. Ensemble cards + summary CSVs, through the runner's own
    # writers so the rebuilt graph matches a fresh run's exactly.
    with _run_facts_kept(root, "" if staged else f"{run_name}_"):
        runner._write_ensemble_outputs(result, bundle.surface_grid_data)
    if was_active is not None and ensemble_card.exists():
        _set_is_active_in_ttl(ensemble_card, was_active)
    logger.info(
        "Rewrote ensemble artefacts for %s from the %r snapshot (%s).",
        run_name, bundle.requested_stage, bundle.stage_summary(),
    )


def _read_is_active_from_ttl(ttl_path: Path) -> bool | None:
    """Current ``dyn:isActive`` value in ``ttl_path``, or ``None``.

    ``None`` when the file is absent, unparseable, or carries no
    ``dyn:isActive`` triple — callers treat that as "nothing to
    preserve" rather than as ``False``, so an unreadable card is
    never silently demoted.
    """
    if not ttl_path.is_file():
        return None
    from rdflib import Graph, URIRef

    try:
        g = Graph()
        g.parse(str(ttl_path), format="turtle")
    except Exception:
        logger.debug("Could not read isActive from %s", ttl_path, exc_info=True)
        return None
    for _s, _p, o in g.triples(
        (None, URIRef(_DYN_NAMESPACE + "isActive"), None)
    ):
        return bool(o.toPython())
    return None


@contextmanager
def _run_facts_kept(
    root: Path, prefix: str, files: tuple[str, ...] = tuple(_RUN_FACTS),
) -> Iterator[None]:
    """Keep what a stored run's records say of the run while they are rewritten.

    A loaded run written again in place re-derives its card from a
    checkpoint; nothing is trained.  The writers describe a new run: now, by
    the current user, with the running code, on the files as they are today.
    On exit the predicates in ``_RUN_FACTS`` go back to what the files stated
    on entry, absent ones included; the modification stamps and the
    re-derived values stay as written.  A parameter card also keeps its links
    to files generated from its values while those values hold
    (:func:`_keep_derived_file_links`).

    Parameters
    ----------
    root : pathlib.Path
        The run folder.
    prefix : str
        What the file names start with (``"<run_name>_"``, or ``""`` in a
        staged ensemble).  A file that does not exist yet keeps nothing.
    files : tuple of str, default every ``_RUN_FACTS`` file
        The record files to keep, by unprefixed name.
    """
    stored = {
        path: Graph().parse(path, format="turtle")
        for basename in files
        if (path := root / f"{prefix}{basename}").is_file()
    }
    yield
    for path, before in stored.items():
        anchor, *facts = _RUN_FACTS[path.name.removeprefix(prefix)]
        after = Graph().parse(path, format="turtle")
        old, new = (next(graph.subjects(anchor), None) for graph in (before, after))
        if old is None:
            logger.warning("%s: no stored run to keep the provenance of", path.name)
            continue
        for predicate in facts:
            for value in list(after.objects(new, predicate)):
                after.remove((new, predicate, value))
                if isinstance(value, BNode):
                    for triple in after.cbd(value):
                        after.remove(triple)
            for value in before.objects(old, predicate):
                after.add((new, predicate, value))
                if isinstance(value, BNode):
                    after += before.cbd(value)
        if path.name.removeprefix(prefix) == "parameter_card.ttl":
            _keep_derived_file_links(before, old, after, new, path.name)
        after.serialize(destination=str(path), format="turtle")


def _keep_derived_file_links(
    before: Graph, old: URIRef, after: Graph, new: URIRef, name: str,
) -> None:
    """Put a rewritten card's links to files generated from its values back.

    The stored links (``_LINKS_TO_DERIVED_FILES``) come back beside any the
    rewrite wrote, with each file's description from the stored card (its
    type, label, path and format), so the file does not lose its node.  Only
    while the card's values are unchanged, by their checksum
    (:func:`~dynamat.ontology.card_digest.card_value_digest`): a rebuild that
    moved the card to another snapshot changed them, and the tables no longer
    describe the card.  Those are logged and dropped.

    Parameters
    ----------
    before, after : rdflib.Graph
        The card file as stored and as rewritten; *after* is changed.
    old, new : rdflib.URIRef
        The card in each.
    name : str
        The file name, for the log.
    """
    links = [(predicate, target) for predicate in _LINKS_TO_DERIVED_FILES
             for target in before.objects(old, predicate)]
    if not links:
        return
    if card_value_digest(before, old) != card_value_digest(after, new):
        logger.warning(
            "%s: dropping its links to %s; they were generated from the values "
            "the rewrite replaced. Regenerate them from the Forward Predictions page.",
            name, ", ".join(sorted(
                NamespaceManager.extract_local_name(str(target)) for _p, target in links)),
        )
        return
    for predicate, target in links:
        after.add((new, predicate, target))
        after += before.cbd(target)


def finalize_calibration_export(
    state: "CalibrationState",
    destination: Path | str,
    *,
    is_active: bool = False,
) -> Path:
    """Copy the staged calibration tree to the user-facing ``destination``.

    Run only after :func:`prepare_calibration_artefacts` and a
    conforming SHACL validation — this step physically promotes the
    temp-area artefacts to the canonical calibration directory.
    Validation failures must abort before reaching this call so the
    user-facing destination is never polluted with non-conforming
    TTL.

    Two layouts by run type:

    - **Single-seed**: temp tree is copied flat into ``destination``;
      top-level files are prefix-renamed by
      :func:`_prefix_top_level_files`.  The destination is the only
      folder touched.
    - **Ensemble**: each ``seed_NN/`` subdir of the temp tree is
      copied to a freshly-allocated ``single_seed/<run_name>/``
      sibling under the same material root as ``destination``; the
      remaining temp-root files (ensemble cards + ensemble_summary/)
      land in ``destination`` itself.  Every TTL has its placeholder
      URIs (``_seed_<N>_*`` / ``_ensemble_*``) rewritten to the
      final ``<run_name>_*`` form so the on-disk URIs match the
      destination folder names.  See :func:`_finalize_ensemble_export`.

    Parameters
    ----------
    state : CalibrationState
        Wizard state with a populated ``state.output_dir``.
    destination : pathlib.Path or str
        User-chosen output directory.  Created if missing.  Existing
        contents are preserved; only files inside the source tree
        get added or overwritten.  For ensemble runs the destination
        is the ensemble-folder slot (``ensemble/<run_name>/``); the
        per-seed slots are allocated by this function.

    Notes
    -----
    A copy of each test file the run read is kept in its specimen's
    folder (:func:`~dynamat.ontology.kept_analyses.keep_run_inputs`).  A
    test analysed again since the run read it stays listed, in the
    ensemble and in its members, without a link to a file version; a
    loaded run written again in place keeps the links it has.

    Returns
    -------
    pathlib.Path
        ``destination`` as a resolved :class:`Path`.  Also stamped
        on ``state.exported_file_path`` so downstream code can pick
        it up.

    Raises
    ------
    ValueError
        If ``state.output_dir`` is unset (no staged artefacts).
    """
    if not state.output_dir:
        raise ValueError("state.output_dir is unset; cannot finalize export.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    members: list[Path] = []
    with log_wall_time("calibration_export.finalize"):
        try:
            in_place = (
                Path(state.output_dir).resolve() == destination.resolve()
            )
        except OSError:
            in_place = False
        if in_place:
            # In-place re-export (loaded-run snapshot rebuild): the
            # staged tree IS the destination — prepare wrote the cards
            # there with the folder's own name/URIs, and the artefact
            # files already carry the run prefix.  Copying onto itself
            # would raise SameFileError, so skip both steps.
            #
            # Checked before the ensemble branch: a loaded ensemble
            # has no ``seed_NN/`` subfolders (finalize scattered them
            # into ``single_seed/`` the first time round), so
            # ``_finalize_ensemble_export`` would raise on a retrofit
            # rather than recognising there is nothing to move.
            pass
        elif state.is_ensemble():
            members = _finalize_ensemble_export(state, destination, is_active=is_active)
        else:
            _copy_tree(Path(state.output_dir), destination)
            _prefix_top_level_files(destination, destination.name)
        # Global-singleton enforcement: when the user opted in via
        # the Export-page "Mark as active" checkbox, demote every
        # prior active card under this material to
        # ``dyn:isActive false`` so only the freshly-written card
        # stays authoritative.  The freshly-written card's own
        # ``dyn:isActive true`` triple is already on disk from the
        # writer; the deactivation walks every *other* TTL under
        # ``<material>/{single_seed,ensemble}/**/`` and flips its
        # flag without touching the new card.
        if is_active:
            _deactivate_other_cards(state, destination)
        # The run is saved: keep the version of each test file it read.
        # An ensemble's members read the same files as the ensemble.
        keep_run_inputs(destination, members=members, saved_before=in_place)
    state.exported_file_path = destination
    logger.info("Calibration session exported to %s", destination)
    return destination


def export_calibration_session(
    state: "CalibrationState",
    ontology_manager: "OntologyManager",
    destination: Path | str,
    *,
    is_active: bool = False,
) -> Path:
    """Write + copy calibration artefacts in one call (no validation gate).

    Thin compose of :func:`prepare_calibration_artefacts` +
    :func:`finalize_calibration_export` kept for callers that don't
    need to interleave SHACL validation.  The Export wizard page
    calls the two primitives directly so it can validate between
    them; non-GUI consumers (notebooks, future CLI exports) can
    keep using this one-shot helper.

    Parameters
    ----------
    state : CalibrationState
    ontology_manager : OntologyManager
    destination : pathlib.Path or str
    is_active : bool, default False
        Forwarded to both inner primitives.  ``True`` writes the
        new card with ``dyn:isActive true`` and deactivates every
        prior active card under the same material.

    Returns
    -------
    pathlib.Path
        Same as :func:`finalize_calibration_export`.
    """
    prepare_calibration_artefacts(
        state, ontology_manager, destination=destination, is_active=is_active,
    )
    return finalize_calibration_export(state, destination, is_active=is_active)


# ----------------------------------------------------------------------
# Single-seed TTL + JSON emission
# ----------------------------------------------------------------------

def _write_single_seed_artefacts(
    state: "CalibrationState",
    ontology_manager: "OntologyManager",
    *,
    run_name: str,
    is_active: bool = False,
    created_by: str | None = None,
) -> None:
    """Write the three single-seed artefacts into ``state.output_dir``.

    Mirrors the shape of :func:`dynamat.models.calibration.fit.io.writer.write_outputs`.
    Three files land in ``state.output_dir``, all prefixed by the
    destination ``run_name`` so the staged file names match what the
    user-facing destination will see post-copy:

    - ``<run_name>_calibration_activity.ttl`` — :class:`dyn:JCCalibrationActivity`.
    - ``<run_name>_parameter_card.ttl`` — :class:`dyn:JCParameterCard`.
    - ``<run_name>_training_card.json`` — pure-JSON reproducibility record.

    Activity + card URI local names are derived from the same
    ``run_name`` (``dyn:<run_name>_CalibActivity`` /
    ``dyn:<run_name>_CalibCard``) so the URI scheme matches the
    folder + file scheme.
    """
    from dynamat.models.calibration.io.json_writer import TrainingCardWriter
    from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter

    output_dir = Path(state.output_dir)
    method_label = _resolve_method_label(state)
    timestamp = datetime.now().isoformat()
    activity_id = f"{run_name}_CalibActivity"
    card_id = f"{run_name}_CalibCard"

    activity_data = _build_activity_data(
        state=state,
        activity_id=activity_id,
        card_id=card_id,
        method_label=method_label,
        timestamp=timestamp,
        output_dir=output_dir,
        run_name=run_name,
        created_by=created_by,
    )
    card_data = _build_card_data(
        state=state,
        activity_id=activity_id,
        card_id=card_id,
        is_active=is_active,
        created_by=created_by,
    )

    writer = CalibrationTTLWriter(ontology_manager)
    writer.write_activity(
        activity_data, output_dir / f"{run_name}_calibration_activity.ttl",
    )
    writer.write_parameter_card(
        card_data, output_dir / f"{run_name}_parameter_card.ttl",
    )

    json_writer = TrainingCardWriter()
    json_data = _build_json_data(
        state=state,
        method_label=method_label,
        timestamp=timestamp,
    )
    # Prefixed like its two TTL siblings above — NOT the bare
    # "training_card.json" the ensemble/fit writers use.  Those flows
    # rely on _prefix_top_level_files renaming at finalize, but the
    # in-place re-export path skips finalize's rename: a bare write
    # here left the loaded run's stale prefixed JSON in place, and the
    # pre-flight (prefixed-first resolution) then read the OLD head
    # and blocked the export it had just rebuilt.
    json_writer.write(json_data, output_dir / f"{run_name}_training_card.json")

    logger.info("Single-seed TTL + JSON written to %s", output_dir)


def _resolve_method_label(state: "CalibrationState") -> str:
    """Map the state's `method_uri` to the string the writer dispatches on.

    The writer's `_SCHEMA_SPECS` registry keys on ``"PINN"`` and
    ``"SimplifiedFit"`` exactly — match those strings here.  The
    dispatch label doubles as the URI fragment the writer feeds into
    ``DYN[method]`` when emitting ``dyn:hasMethod``, so the label
    must equal the ``dyn:CalibrationMethod`` individual's local name.
    """
    from ..constants import METHOD_PINN, METHOD_SIMPLIFIED_FIT

    if state.method_uri == METHOD_SIMPLIFIED_FIT:
        return "SimplifiedFit"
    if state.method_uri == METHOD_PINN:
        return "PINN"
    # Fallback: trainer worker only supports JC-PINN today.
    logger.warning(
        "state.method_uri=%r; defaulting to 'PINN' for the writer "
        "dispatch.", state.method_uri,
    )
    return "PINN"


def _build_activity_data(
    state: "CalibrationState",
    activity_id: str,
    card_id: str,
    method_label: str,
    timestamp: str,
    output_dir: Path,
    run_name: str | None = None,
    *,
    created_by: str | None = None,
) -> dict[str, Any]:
    """Assemble the activity_data dict ``CalibrationTTLWriter.write_activity`` expects.

    ``run_name`` is the destination folder's basename
    (e.g. ``"PINN_A356_001"``) used to prefix the AnalysisFile
    paths so they resolve correctly after the temp → destination
    copy.  When ``None`` the AnalysisFile paths use bare names —
    legacy path retained for callers that haven't migrated to the
    folder-name URI scheme yet.
    """
    dataset = state.dataset
    bounds_uri = ""
    bounds_digests: dict[str, str] = {}
    if dataset is not None and hasattr(dataset, "jc_bounds"):
        bounds_uri = getattr(dataset.jc_bounds, "source_uri", "") or ""
        # The checksum of the card's values as the dataset read them.
        digest = getattr(dataset.jc_bounds, "value_digest", "")
        bounds_digests = {bounds_uri: digest} if bounds_uri and digest else {}

    test_uris = []
    if dataset is not None:
        test_uris = [getattr(t, "test_uri", "") for t in dataset.tests if getattr(t, "test_uri", "")]

    activity_data: dict[str, Any] = {
        "activity_id": activity_id,
        "method": method_label,
        "seed": _resolve_seed(state),
        # Resolved model drives the activity RDF class + the model-typed
        # bounds link (dyn:usedJCBounds / dyn:usedZABounds).
        "model": getattr(dataset, "model", None),
        "material_uri": state.material_uri or "",
        "test_uris": test_uris,
        "used_files": dataset.used_files() if hasattr(dataset, "used_files") else {},
        "validation_files": dataset.validation_files() if hasattr(dataset, "validation_files") else {},
        "analyses": dataset.used_analyses() if hasattr(dataset, "used_analyses") else {},
        "card_uri": f"dyn:{card_id}",
        "bounds_uri": bounds_uri,
        "bounds_digests": bounds_digests,
        # Merge form-data + DQV measurement / assessment criteria so
        # the writer's ``_write_calibration_config`` finds every key
        # it expects on one dict.  See
        # ``CalibrationState.build_calibration_config_dict`` for the
        # three-source merge.
        "config": state.build_calibration_config_dict(),
        "analysis_files": _build_analysis_files(
            activity_id, output_dir, run_name=run_name,
        ),
        "timestamp": timestamp,
    }
    if state.training_config is not None:
        activity_data["training_config"] = state.training_config
    # Parent activity URI for prov:wasInformedBy — populated by the
    # launcher's Continue Training action; ``None`` for fresh starts
    # and Fork (Fork uses prov:wasDerivedFrom on the card instead).
    if state.workflow_mode == "continue" and state.parent_activity_uri:
        activity_data["parent_activity_uri"] = state.parent_activity_uri
    # Canonical ``dyn:Entity`` metadata stamps (writer emits when present).
    _attach_entity_metadata(activity_data, created_by=created_by, timestamp=timestamp)
    return activity_data


def _build_card_data(
    state: "CalibrationState",
    activity_id: str,
    card_id: str,
    is_active: bool = False,
    *,
    created_by: str | None = None,
) -> dict[str, Any]:
    """Assemble the card_data dict ``CalibrationTTLWriter.write_parameter_card`` expects.

    ``is_active`` defaults to ``False`` — the user explicitly opts
    in to marking a card as active via the Export page checkbox.
    The previous default ``True`` produced the now-deprecated
    "every freshly-written card is active" behaviour, which broke
    the global-singleton invariant whenever the user re-exported
    after a parameter rework.
    """
    from dynamat.models.calibration.io.ttl_writer import uncertainty_source

    jc_params = state.get_params() or {}
    se = state.get_standard_errors() or {}
    unc = state.uncertainty or {}
    assessment = state.assessment or {}
    summary = assessment.get("summary") or {}
    dqv_metrics = (
        assessment.get("dqv_metrics")  # Fit-shaped DiagnosticsResult
        or quality_measurements(summary)
    )

    # The Surface Physicality profile that judged this run — resolved
    # from the strings the assessor stamped at gate time, NOT from the
    # current in-code profile, so re-exporting a run assessed under a
    # superseded profile links the individual that actually produced
    # its verdict.  Absent on fit cards and on "gate unknown" runs.
    profile_name = summary.get("surface_profile")
    profile_version = summary.get("surface_profile_version")
    surface_profile_uri = ""
    if profile_name and profile_version:
        from dynamat.models.calibration.pinn.assessment import (
            profile_individual_uri,
        )
        surface_profile_uri = profile_individual_uri(
            str(profile_name), str(profile_version),
        )

    card_data: dict[str, Any] = {
        "card_id": card_id,
        "material_uri": state.material_uri or "",
        "activity_uri": f"dyn:{activity_id}",
        "seed": _resolve_seed(state),
        "is_active": bool(is_active),
        # Resolved model — drives the card RDF class + per-parameter predicates
        # (Johnson-Cook by default; ZA writes a dyn:ZAParameterCard).
        "model": getattr(state.dataset, "model", None),
        "jc_params": jc_params,
        "standard_errors": se,
        # Reference strain rate the fitted C is expressed against —
        # emitted as dyn:hasReferenceStrainRate on the card TTL.
        "edot_ref": getattr(state.dataset, "edot_ref", 1.0),
        "applicability": applicability_conditions(state.dataset),
        "dqv_metrics": dqv_metrics,
        # The same over the held-out tests, dqv:computedOn the run's set
        "validation_summary": assessment.get("validation_summary"),
        "surface_profile_uri": surface_profile_uri,
        "identifiability_flags": unc.get("identifiability_flags", {}),
        "identifiability_flag_m": unc.get("identifiability_flag_m", ""),
        # Which estimator produced ``standard_errors`` above.  A bare SE
        # is uninterpretable without it: the analytic Jacobian form and
        # the cluster bootstrap differ by 15-59x on the SS316 campaign,
        # and the PINN's cluster-robust sandwich runs 50-80x its own
        # curvature form.  Absent on runs predating the selector -> the
        # writer omits the triple, and a reader treats absence as
        # "jacobian" for a fit card and "hessian" for a PINN card.
        "uncertainty_source": uncertainty_source(unc),
        "mat224_tables": _build_mat224_tables(state, card_id),
    }
    # Parent card URI for prov:wasDerivedFrom — populated by the
    # launcher's Fork and Continue Training actions.  Stays absent
    # for fresh starts.
    if state.workflow_mode in ("fork", "continue") and state.parent_card_uri:
        card_data["parent_card_uri"] = state.parent_card_uri
        card_data["parent_card_digest"] = state.parent_card_digest
    # Canonical ``dyn:Entity`` metadata stamps (writer emits when present).
    _attach_entity_metadata(card_data, created_by=created_by)
    return card_data


def _attach_entity_metadata(
    payload: dict[str, Any],
    *,
    created_by: str | None,
    timestamp: str | None = None,
) -> None:
    """Inject the provenance stamps into a writer payload.

    Same five fields the specimen form stamps: created/modified user,
    ISO 8601 timestamps, and the platform version.  ``timestamp``
    defaults to ``datetime.now()`` so card payloads (which don't carry
    a separate ``prov:startedAtTime``) get the write moment; activity
    payloads pass their existing ``prov:startedAtTime`` so the same
    value is shared by ``hasCreatedDate`` and the PROV-O timestamp.
    :class:`~dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter`
    also writes ``created_by`` as the activity's ``dyn:hasUser``.

    Raises
    ------
    ValueError
        If ``created_by`` is empty: every calibration record names its
        creator (review finding H8). The wizard pages check for a
        selected user before a write can reach here.
    """
    from dynamat.config import Config

    if not created_by:
        raise ValueError(
            "Cannot stamp the calibration payload: no created_by user. "
            "Select a user in the action panel before training or exporting."
        )
    ts = timestamp or datetime.now().isoformat()
    payload["created_by"] = created_by
    payload["created_date"] = ts
    payload["modified_by"] = created_by
    payload["modified_date"] = ts
    payload["app_version"] = Config.VERSION


def _build_json_data(
    state: "CalibrationState",
    method_label: str,
    timestamp: str,
) -> dict[str, Any]:
    """Assemble the dict ``TrainingCardWriter.write`` consumes."""
    from dynamat.models.calibration.io.ttl_writer import uncertainty_source

    import numpy as np  # local import — JSON writer needs numpy values intact

    dataset = state.dataset
    jc_params = state.get_params() or {}
    se = state.get_standard_errors() or {}
    unc = state.uncertainty or {}
    assessment = state.assessment or {}
    summary = assessment.get("summary") or {}

    tests_payload: list[dict[str, Any]] = []
    bounds_payload: dict[str, tuple[float, float]] = {}
    bounds_source: str | None = None
    bounds_level: Any = None
    if dataset is not None:
        # The corridor's own names() carry the resolved model's
        # parameter set (JC 5, ZA 6/7); the former hardcoded JC list
        # silently produced an empty payload for a ZA run.
        names_fn = getattr(dataset.jc_bounds, "names", None)
        param_names = list(names_fn()) if callable(names_fn) else list(dataset.jc_bounds)
        for p in param_names:
            try:
                lo, hi = dataset.jc_bounds[p]
                bounds_payload[p] = (lo, hi)
            except (KeyError, TypeError, ValueError):
                continue
        bounds_source = getattr(dataset.jc_bounds, "source_uri", None)
        bounds_level = getattr(dataset.jc_bounds, "level", None)

        for t in dataset.tests:
            tests_payload.append({
                "test_id": getattr(t, "test_id", ""),
                "specimen_id": getattr(t, "specimen_id", ""),
                "n_points": int(len(getattr(t, "stress", []))),
                # Masked to the assessment window, matching
                # ``ModelAssessor``'s per-test rows.  The unmasked mean
                # this replaced averaged over the whole 25k-point record
                # -- baseline, elastic ramp and ring-down included --
                # and so understated every SS316 test by 1.7-2.7x.
                "strain_rate_mean": float(
                    np.mean(np.abs(t.strain_rate[t.assessment_mask]))
                ) if hasattr(t, "assessment_mask") else 0.0,
            })

    json_data = {
        "method": method_label,
        "material_uri": state.material_uri or "",
        "material_name": state.material_name or "",
        "tests": tests_payload,
        # Audit manifest: every discovered test, included or excluded,
        # with the DQV gate's exclusion reasons.  hasattr-guarded so a
        # dataset double without the helper stays valid.
        "test_manifest": (
            dataset.manifest_records()
            if dataset is not None and hasattr(dataset, "manifest_records")
            else []
        ),
        "bounds": bounds_payload,
        "bounds_source": bounds_source,
        "bounds_level": bounds_level,
        # JC reference strain rate the bounds / fitted C are expressed
        # against (1.0 = quasi-static convention when dataset absent).
        "edot_ref": getattr(dataset, "edot_ref", 1.0) if dataset is not None else 1.0,
        "optimizer": _build_optimizer_block(state, method_label),
        "jc_params": jc_params,
        "standard_errors": se,
        "covariance_matrix": unc.get("covariance_matrix"),
        "correlation_matrix": unc.get("correlation_matrix"),
        "residual_variance": unc.get("residual_variance"),
        "identifiability_flags": unc.get("identifiability_flags", {}),
        "identifiability_flag_m": unc.get("identifiability_flag_m", ""),
        # Which estimator produced ``standard_errors`` above.  A bare SE
        # is uninterpretable without it: the analytic Jacobian form and
        # the cluster bootstrap differ by 15-59x on the SS316 campaign,
        # and the PINN's cluster-robust sandwich runs 50-80x its own
        # curvature form.  Absent on runs predating the selector -> the
        # writer omits the triple, and a reader treats absence as
        # "jacobian" for a fit card and "hessian" for a PINN card.
        "uncertainty_source": uncertainty_source(unc),
        "seed": _resolve_seed(state),
        "timestamp": timestamp,
        # Stage the head / SE / assessment above describe after an
        # Export-page snapshot rebuild; None = as-trained final epoch.
        # TTL twin: dyn:hasExportSnapshot on the CalibrationConfig BNode.
        "export_snapshot": (state.calibration_config_form_data or {}).get(
            DYN_NAMESPACE_URI + "hasExportSnapshot"
        ),
        # T* the surface CSVs are sliced at, when pinned (OOD page or a
        # rebuild); None = unpinned, the CSVs follow
        # resolve_surface_tstar_ref's card / mid-envelope default.
        # TTL twin: dyn:hasSurfaceTstarRef.
        "surface_tstar_ref": (state.calibration_config_form_data or {}).get(
            DYN_NAMESPACE_URI + "hasSurfaceTstarRef"
        ),
        "assessment_summary": summary,
        "n_tests": len(tests_payload),
        "n_points": sum(t.get("n_points", 0) for t in tests_payload),
        "generator": f"{_model_abbrev(state)}-{method_label} (DynaMat GUI Calibration Wizard)",
    }

    # Cluster-robust audit trail (PINN only -- the Fit path has no
    # curvature twin, so these keys stay absent on a fit card rather
    # than landing as nulls).  Three things a reader cannot reconstruct
    # from the published SE alone:
    #
    # - ``standard_errors_curvature`` is the superseded i.i.d. bar.
    #   Every figure and table produced before 2026-08-25 quotes it, so
    #   dropping it would make an old draft irreconcilable with a
    #   re-exported card.
    # - ``n_clusters`` is G.  Intervals off a sandwich want t(G-1)
    #   critical values, not 1.96, and G is not recoverable from the
    #   card -- a test excluded after training changes it.
    # - ``robust_correlation_matrix`` is the only record that clustering
    #   changed the *shape* of the uncertainty and not just its scale
    #   (SS316_001: C-B reads 0.19 curvature against 0.73 robust).
    #   ``correlation_matrix`` above stays the curvature one, because
    #   that is what the identifiability flags key off.
    for key in (
        "standard_errors_curvature", "uncertainty_basis", "n_clusters",
        "robust_correlation_matrix",
    ):
        if unc.get(key) is not None:
            json_data[key] = unc[key]

    # Uncertainty-ensemble block for a SimplifiedFit run.  Keeps the
    # replicate distribution on disk so the interval can be re-derived
    # or re-plotted without re-running minutes of scipy fits, and keeps
    # the superseded analytic SEs alongside for comparison.
    #
    # This block used to sit after a bare ``return`` of the dict literal
    # above, so it never ran: every bootstrap / multistart run exported a
    # training card with no ``ensemble``, no ``analytic_standard_errors``,
    # and ``uncertainty_source`` taken from the analytic estimator -- the
    # replicates were computed and then discarded at write time.  The
    # notebook writer (fit.io.writer.write_outputs) always did this
    # correctly; only the GUI path was affected.
    ens = getattr(state, "fit_ensemble", None)
    if ens is not None:
        from dynamat.models.calibration.fit.io.writer import (
            _build_ensemble_block,
        )
        json_data["ensemble"] = _build_ensemble_block(ens)
        json_data["analytic_standard_errors"] = dict(
            ens.analytic_uncertainty.standard_errors
        )
        json_data["uncertainty_source"] = ens.uncertainty_source

    return json_data


def _build_optimizer_block(
    state: "CalibrationState", method_label: str,
) -> dict[str, Any]:
    """JSON optimizer block summarising the run for reproducibility."""
    cfg = state.training_config
    if cfg is None:
        return {"type": method_label}

    if method_label == "SimplifiedFit":
        block = {
            "type": "scipy.optimize.least_squares",
            "method": getattr(cfg, "method", "trf"),
            "ftol": getattr(cfg, "ftol", None),
            "xtol": getattr(cfg, "xtol", None),
            "gtol": getattr(cfg, "gtol", None),
            "max_nfev": getattr(cfg, "max_nfev", None),
        }
        # Persist the scipy termination diagnostics off the FitResult so
        # a loaded run can repopulate the convergence panel — the JSON is
        # the only round-trip carrier (the FitResult itself is never
        # serialised, and the parameter-card TTL carries values + SE but
        # not the optimiser's convergence counters).
        fit = state.training_result
        if fit is not None and hasattr(fit, "success"):
            block.update({
                "success": bool(getattr(fit, "success")),
                "message": str(getattr(fit, "message", "") or ""),
                "cost": getattr(fit, "cost", None),
                "optimality": getattr(fit, "optimality", None),
                "nfev": getattr(fit, "nfev", None),
                "njev": getattr(fit, "njev", None),
            })
        return block
    # PINN
    return {
        "type": "PINNTrainer",
        "max_epochs": getattr(cfg, "max_epochs", None),
        "phase1_epochs": getattr(cfg, "phase1_epochs", None),
        "phase2_start": getattr(cfg, "phase2_start", None),
        "phase3_start": getattr(cfg, "phase3_start", None),
        "lr_initial": getattr(cfg, "lr_initial", None),
        "lr_final": getattr(cfg, "lr_final", None),
        "constitutive_optimizer": getattr(cfg, "constitutive_optimizer", None),
        "constitutive_lr": getattr(cfg, "constitutive_lr", None),
        "off_trajectory_form": getattr(cfg, "off_trajectory_form", None),
        "ensemble_enabled": state.ensemble_enabled,
        "ensemble_size": state.ensemble_size if state.ensemble_enabled else None,
    }


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------

def _resolve_seed(state: "CalibrationState") -> int:
    """Pull the seed off the training_config when present (PINN); else 0."""
    cfg = state.training_config
    if cfg is not None and hasattr(cfg, "seed"):
        try:
            return int(cfg.seed)
        except (TypeError, ValueError):
            return 0
    return 0


def _build_mat224_tables(
    state: "CalibrationState",
    card_id: str,
) -> list[dict[str, str]]:
    """Build the ``dyn:hasMAT224Table`` entries for the parameter card.

    Materialises one entry per cached forward-prediction rate (each
    becomes a ``load_curve_<RATE>s.csv``) plus one for the
    consolidated ``mat224_table1.csv``.  Returns an empty list when
    Page 10's forward solver wasn't run — the typed property is
    optional on the SHACL shape, so an empty MAT_224 set is the
    valid "no LS-DYNA artefacts yet" state.

    Paths are written **relative to the parameter card's destination
    folder** as ``mat224/<filename>`` — these resolve correctly
    after :func:`finalize_calibration_export` copies the MAT_224
    tree alongside the TTL.  URIs are derived from ``card_id`` so
    they don't collide across runs.

    Parameters
    ----------
    state : CalibrationState
        Wizard state.  ``state.forward_predictions`` (rate → pred)
        drives entry generation.
    card_id : str
        Local-name of the parent :class:`dyn:JCParameterCard`
        individual.  Used as the URI prefix for the MAT_224
        individuals (``<card_id>_MAT224_<RATE>s`` /
        ``<card_id>_MAT224_Table1``).

    Notes
    -----
    Emitted only for models with a native LS-DYNA tabulated card
    (``model.tabulated_card == "MAT_224"`` — Johnson-Cook).  A model with
    no tabulated form (Zerilli-Armstrong, whose only LS-DYNA card is the
    analytic MAT_065) returns an empty list: its forward-prediction curves
    are still written to disk as a generic tabulated *surrogate*, but they
    are deliberately **not** typed as ``dyn:MAT224Table`` instances.
    """
    if state.model.tabulated_card != "MAT_224":
        return []
    predictions = state.forward_predictions or {}
    if not predictions:
        return []
    entries: list[dict[str, str]] = []
    for rate in sorted(predictions.keys()):
        entries.append({
            "uri":   f"{card_id}_MAT224_{rate}s",
            "label": f"MAT_224 load curve at {rate}/s",
            "path":  f"mat224/load_curve_{rate}s.csv",
        })
    entries.append({
        "uri":   f"{card_id}_MAT224_Table1",
        "label": "MAT_224 consolidated table",
        "path":  "mat224/mat224_table1.csv",
    })
    return entries


def _build_analysis_files(
    activity_id: str,
    output_dir: Path,
    *,
    run_name: str | None = None,
) -> list[dict[str, str]]:
    """Build the AnalysisFile reference dicts for the calibration activity.

    One :class:`dyn:AnalysisFile` per concrete on-disk training-time
    artefact — no folder pointers, no self-reference back to the
    activity TTL.  Per-file enumeration lets the writer's
    ``_DEFAULT_VIS_BY_EXT`` map each entry to the most precise
    ``gui:VisualizationType`` for its extension (CSVs render as
    tables, JSON as a tree, checkpoints as binary, etc.).

    Categories of entries (in this order):

    1. **Top-level deliverables** — parameter card TTL, training
       card JSON, and every ``*.pt`` checkpoint the trainer
       emitted (final + best_data / best_phys / phase snapshots).
       The activity TTL itself is **not** listed — a card referring
       to itself via ``dyn:hasAnalysisFile`` was a previous bug.
    2. **Sub-folder contents** — every file directly inside
       ``logs/``, ``assessment/``, and ``surfaces/`` (one level deep,
       no recursion into ``residuals/`` or other diagnostic-only
       trees that may not exist).

    MAT_224 CSVs are owned by the parameter card via the typed
    :data:`dyn:hasMAT224Table` predicate (see
    :meth:`CalibrationTTLWriter._write_mat224_tables`); listing them
    here too would double the URI inventory under two families for
    the same physical files.  Anything LS-DYNA-bound should query
    ``?card dyn:hasMAT224Table ?file`` instead of walking
    ``dyn:hasAnalysisFile``.

    Paths are **relative** to the destination folder so the TTL
    stays portable.  Top-level files carry the ``<run_name>_``
    prefix to match the destination layout; sub-folder contents
    keep their bare filenames (folder names are stable).  URIs are
    slugified from the relative path so each file maps to a unique
    :class:`dyn:AnalysisFile` individual.

    Parameters
    ----------
    activity_id : str
        Local-name of the parent :class:`dyn:JCCalibrationActivity`
        individual.  Used as the URI prefix for every AnalysisFile.
    output_dir : Path
        Trainer's output directory — the temp tree the AnalysisFile
        scan walks.  Contains the trainer's writes (logs/,
        assessment/, surfaces/, ``*.pt`` checkpoints,
        training_card.json) at activity-write time.
    run_name : str or None
        Destination folder basename.  Prefixes the top-level
        deliverable filenames; sub-folder contents keep bare names.
        Legacy ``None`` means bare top-level names.
    """
    prefix = f"{run_name}_" if run_name else ""
    files: list[dict[str, str]] = []

    # ── 1. Top-level deliverables ─────────────────────────────────
    files.append({
        "uri":   f"{activity_id}_ParameterCard",
        "label": "Parameter card (TTL)",
        "path":  f"{prefix}parameter_card.ttl",
    })
    files.append({
        "uri":   f"{activity_id}_TrainingCard",
        "label": "Training card (JSON)",
        "path":  f"{prefix}training_card.json",
    })
    # Checkpoint files — scan for every ``*.pt`` at the temp-tree
    # root.  Trainer keeps checkpoint_final.pt + best_data /
    # best_phys / phase snapshots at the top level (flat layout);
    # picking them up dynamically catches whatever the trainer
    # actually emitted without hardcoding the snapshot list.
    if output_dir.exists():
        for ckpt in sorted(output_dir.glob("*.pt")):
            # A loaded run's checkpoints already carry the run prefix
            # (in-place re-export); a fresh temp tree's are bare and
            # get the prefix at finalize.  Normalise to the bare stem
            # for the URI + label (so a re-export mints the SAME
            # AnalysisFile URIs the original export did) and record
            # the path under the name the file will actually have —
            # prefixing an already-prefixed name doubled it and
            # pointed the AnalysisFile at a nonexistent path.
            bare_stem = (
                ckpt.stem.removeprefix(prefix) if prefix else ckpt.stem
            )
            files.append({
                "uri":   f"{activity_id}_{NamespaceManager.uri_slug(bare_stem)}",
                "label": f"Checkpoint: {bare_stem}",
                "path":  f"{prefix}{bare_stem}.pt",
            })

    # ── 2. Sub-folder contents ────────────────────────────────────
    # One entry per actual file in logs/ / assessment/ / surfaces/.
    # Recursion intentionally one level deep — diagnostic sub-trees
    # like ``residuals/`` are opt-in (Export page checkbox) and
    # wouldn't exist at activity-write time anyway.
    sub_folder_specs = (
        ("logs",       "Log"),
        ("assessment", "Assess"),
        ("surfaces",   "Surface"),
    )
    if output_dir.exists():
        for folder_name, uri_kind in sub_folder_specs:
            folder = output_dir / folder_name
            if not folder.exists():
                continue
            for entry in sorted(folder.iterdir()):
                if not entry.is_file():
                    continue
                rel_path = f"{folder_name}/{entry.name}"
                files.append({
                    "uri":   f"{activity_id}_{uri_kind}_{NamespaceManager.uri_slug(entry.stem)}",
                    "label": f"{folder_name}/{entry.name}",
                    "path":  rel_path,
                })

    return files


def _copy_tree(src: Path, dest: Path) -> None:
    """Copy every file under ``src`` into ``dest`` preserving relative paths.

    ``shutil.copytree`` with ``dirs_exist_ok=True`` collapses the
    behaviour we want — the destination directory may or may not
    pre-exist; either way the source contents land flat under it
    (the source basename is not preserved as a subfolder).
    """
    shutil.copytree(src, dest, dirs_exist_ok=True)


def _prefix_top_level_files(destination: Path, run_name: str) -> None:
    """Rename top-level files under ``destination`` to use ``run_name`` as prefix.

    Walks the immediate children of ``destination`` (no recursion)
    and renames every regular file to ``<run_name>_<original>`` so
    the on-disk filenames match what the activity TTL's
    AnalysisFile triples reference.  Sub-folders (``surfaces/``,
    ``logs/``, etc.) are intentionally left untouched — their
    contents are referenced as a folder pointer in the activity TTL,
    not file-by-file, so the per-file names stay stable.

    Idempotent: files already starting with ``<run_name>_`` are
    skipped so a re-finalize (e.g. after the user cancels and
    re-exports) doesn't end up with double-prefixed names.  The TTL
    activity + parameter card files written by
    :func:`_write_single_seed_artefacts` already carry the prefix;
    this helper picks up the trainer-written files (checkpoints,
    JSON cards, etc.) that arrive un-prefixed.

    Parameters
    ----------
    destination : Path
        The user-facing destination directory (already populated by
        :func:`_copy_tree`).
    run_name : str
        Destination folder basename — used as the prefix.
    """
    prefix = f"{run_name}_"
    for entry in destination.iterdir():
        if not entry.is_file():
            continue
        if entry.name.startswith(prefix):
            continue
        target = entry.with_name(f"{prefix}{entry.name}")
        if target.exists():
            # Defensive: a collision is unexpected (the temp tree is
            # supposed to be unique) but renaming over an existing
            # file would silently lose data.  Log and skip.
            logger.warning(
                "Skipping rename %s -> %s: target already exists.",
                entry.name, target.name,
            )
            continue
        rename_when_free(entry, target)


# ----------------------------------------------------------------------
# Ensemble finalize — per-seed reorg + URI rewrite
# ----------------------------------------------------------------------
#
# Local alias for the DynaMat ontology namespace string (used by the
# URI-rewrite + isActive-flip passes below).  Read from the canonical
# :data:`namespace_manager.DYN_NAMESPACE_URI` so the constant tracks
# the platform's namespace declaration — no hand-rolled literal here.
_DYN_NAMESPACE = DYN_NAMESPACE_URI


def _finalize_ensemble_export(
    state: "CalibrationState",
    destination: Path,
    *,
    is_active: bool = False,
) -> list[Path]:
    """Promote the staged ensemble tree to ``destination`` + sibling seed slots.

    Layout transformation (temp → user-facing destination):

    - ``<temp>/seed_NN/``  →  ``<material>/single_seed/<seed_run_name>/``
      for a freshly-allocated ``<seed_run_name>`` per seed.  Seeds
      may not land in contiguous slots if a sibling single-seed run
      was completed between the ensemble's training start and this
      finalize call.
    - ``<temp>/<everything else>``  →  ``destination/`` (which is
      ``<material>/ensemble/<run_name>/`` — already preallocated by
      the caller via :func:`resolve_calibration_destination`).

    URI rewriting (every TTL in every freshly-populated folder):

    - ``dyn:_seed_<N>_CalibActivity`` → ``dyn:<seed_run_name>_CalibActivity``
    - ``dyn:_seed_<N>_CalibCard``     → ``dyn:<seed_run_name>_CalibCard``
    - ``dyn:_seed_<N>_*`` (any other fragment with this prefix —
      e.g. the per-seed AnalysisFile URIs ``_seed_<N>_ActivityTTL``,
      ``_seed_<N>_LogsFolder``, etc.) — rewritten by suffix-preserving
      substitution so any future AnalysisFile-style URI scheme keeps
      working without code changes here.
    - ``dyn:_ensemble_CalibActivity`` → ``dyn:<run_name>_CalibActivity``
    - ``dyn:_ensemble_CalibCard``     → ``dyn:<run_name>_CalibCard``

    The rewrite is graph-aware (uses :mod:`rdflib`) so it correctly
    updates subjects, predicates, and objects — including cross-TTL
    references in the ensemble's ``prov:hadMember`` /
    ``prov:wasInformedBy`` links pointing into the freshly-allocated
    per-seed URIs.

    Parameters
    ----------
    state : CalibrationState
        Wizard state.  ``state.output_dir`` is the temp tree;
        ``state.material_name`` drives single-seed slot allocation.
    destination : pathlib.Path
        Preallocated ensemble destination
        (``<material>/ensemble/<run_name>/``).  Already created by
        :func:`finalize_calibration_export`.

    Returns
    -------
    list of pathlib.Path
        The members' new ``single_seed/<seed_run_name>/`` folders.

    Raises
    ------
    ValueError
        If the temp tree contains no ``seed_NN/`` subdirectories —
        the ensemble runner is expected to have written at least one
        seed before this function is invoked.
    """
    src = Path(state.output_dir)
    ensemble_run_name = destination.name

    # Per-seed reorg: find every seed_NN/ subdir, allocate a
    # single_seed/<seed_run_name>/ for it, copy, build URI map.
    seed_dirs = sorted(
        d for d in src.iterdir() if d.is_dir() and _SEED_DIR_RE.match(d.name)
    )
    if not seed_dirs:
        raise ValueError(
            f"No seed_NN/ subdirectories found under {src}; "
            "ensemble runner must complete at least one seed before "
            "finalize."
        )

    material_slug = _material_slug(state.material_name)
    method_prefix = _run_prefix(state)
    # ``destination.parent.parent`` is the material root (the
    # ``ensemble/`` directory's parent); the single_seed allocation
    # lives in the sibling ``single_seed/`` directory under the same
    # material slug.
    single_seed_dir = destination.parent.parent / _SINGLE_SEED_SUBDIR

    uri_map: dict[str, str] = {}
    seed_slots: list[tuple[Path, Path, str, int]] = []
    # One scan for the loop: each reserved slot below is a folder, so
    # the next call counts it without scanning again.
    held = _held_run_sequences(
        single_seed_dir, method_prefix, material_slug, ensemble=False,
    )
    # ``seed_slots`` tracks (src_seed_dir, dst_seed_dir, seed_run_name,
    # seed_index).  Materialised before any copy so we can build the
    # URI map up front and then iterate the copy + rewrite in one
    # pass per destination.

    for seed_dir in seed_dirs:
        match = _SEED_DIR_RE.match(seed_dir.name)
        if match is None:
            continue  # defensive — filtered above
        seed_index = int(match.group("idx"))
        seq = _next_run_sequence(
            single_seed_dir, method_prefix, material_slug, ensemble=False,
            held=held,
        )
        seed_run_name = f"{method_prefix}_{material_slug}_{seq:03d}"
        dst_seed_dir = single_seed_dir / seed_run_name
        # Reserve the slot now (empty mkdir) so that subsequent seeds
        # in the same loop don't collide on ``_next_run_sequence``.
        dst_seed_dir.mkdir(parents=True, exist_ok=True)
        seed_slots.append((seed_dir, dst_seed_dir, seed_run_name, seed_index))

        # URI map entries — placeholder fragment → final fragment.
        # The suffix-preserving form ``_seed_<N>_`` → ``<seed_run_name>_``
        # catches every URI fragment that uses the runner's
        # convention (``_seed_<N>_CalibActivity``,
        # ``_seed_<N>_CalibCard``, plus any AnalysisFile-style
        # ``_seed_<N>_*Folder`` / ``_seed_<N>_*TTL``).  The map is
        # keyed on the prefix string so the rewriter can do a single
        # string substitution per URI.
        uri_map[f"_seed_{seed_index}_"] = f"{seed_run_name}_"

    # Ensemble placeholder → destination run name.  Same suffix-
    # preserving substitution pattern as per-seed entries.
    uri_map["_ensemble_"] = f"{ensemble_run_name}_"

    # Copy + rewrite each seed folder.
    for src_seed, dst_seed, seed_run_name, _ in seed_slots:
        _copy_tree(src_seed, dst_seed)
        _prefix_top_level_files(dst_seed, seed_run_name)
        _rewrite_uris_in_folder(dst_seed, uri_map)

    # Copy the ensemble root (everything outside seed_NN/) to the
    # destination, then rewrite + prefix-rename.  The ensemble
    # ``shutil.copytree`` with ``ignore`` skips the per-seed dirs so
    # we don't carry stale temp copies into the ensemble folder.
    seed_dir_names = {sd.name for sd in seed_dirs}

    def _skip_seed_dirs(_src: str, names: list[str]) -> list[str]:
        return [n for n in names if n in seed_dir_names]

    shutil.copytree(src, destination, ignore=_skip_seed_dirs, dirs_exist_ok=True)
    _prefix_top_level_files(destination, ensemble_run_name)
    _rewrite_uris_in_folder(destination, uri_map)

    # The runner hard-codes ``is_active=True`` on the ensemble
    # parameter card (see ``runner._write_ensemble_ttl``).  Override
    # the on-disk value to honor the user's checkbox choice; the
    # global-singleton enforcement (deactivating other cards) is
    # handled by ``finalize_calibration_export`` after this returns.
    card_ttl = destination / f"{ensemble_run_name}_parameter_card.ttl"
    if card_ttl.exists():
        _set_is_active_in_ttl(card_ttl, is_active)

    # Inject MAT_224 typed links post-finalize.  Runner runs during
    # training (before Page 10 caches forward predictions), so the
    # ensemble parameter card it emitted carried no
    # ``dyn:hasMAT224Table`` triples.  By Export time the user has
    # (optionally) run the forward solver and the predictions live
    # on ``state.forward_predictions``; this step adds the typed
    # links symmetrically with the single-seed path's
    # ``_build_card_data`` integration.  No-op when no predictions
    # are cached.
    if card_ttl.exists():
        mat224_tables = _build_mat224_tables(
            state, f"{ensemble_run_name}_CalibCard",
        )
        if mat224_tables:
            _inject_mat224_tables_into_card(
                card_ttl, f"{ensemble_run_name}_CalibCard", mat224_tables,
            )
    return [dst_seed for _, dst_seed, _, _ in seed_slots]


# Match the runner's ``seed_NN`` / ``seed_NNN`` / ``run_NN`` folder
# naming (set in :data:`EnsembleConfig.labels`).  Capture the integer
# index so :func:`_finalize_ensemble_export` can read it from the
# folder name without having to consult the runner result.
_SEED_DIR_RE = re.compile(r"^(?:seed|run)_(?P<idx>\d+)$")


def _deactivate_other_cards(
    state: "CalibrationState",
    destination: Path,
) -> None:
    """Demote every prior active card under this material to ``dyn:isActive false``.

    Enforces the global-singleton invariant: only one
    :class:`dyn:JCParameterCard` per material carries
    ``dyn:isActive true`` at any moment.  Scans every TTL under
    ``<material>/{single_seed,ensemble}/**/*.ttl`` and flips any
    matching triple to ``false`` — except inside ``destination``
    itself, which holds the freshly-written card the user wants to
    promote.

    A scan-and-rewrite pass beats SHACL ``sh:maxCount 1`` because
    SHACL would require the constraint to be expressed across all
    instances of ``dyn:JCParameterCard`` for one material, which
    needs a SPARQL constraint (``sh:sparql``) to scope properly —
    too much surface for the modest reward.  In-code enforcement
    runs in a tight, auditable loop with logged before/after
    counts.

    Parameters
    ----------
    state : CalibrationState
        Wizard state — only ``state.material_name`` is consulted
        (drives the slug for the directory walk).
    destination : pathlib.Path
        Freshly-written destination folder.  Any TTL inside this
        directory tree is **left alone** — that's the new card.
    """
    if not state.material_name:
        return
    material_slug = _material_slug(state.material_name)
    material_root = destination.parent.parent
    # Defensive: only proceed when ``destination.parent.parent`` is
    # actually the material slug folder.  If a caller hands in an
    # unexpected layout, we'd rather skip the scan than corrupt an
    # unrelated tree.
    if material_root.name != material_slug:
        logger.debug(
            "Skipping deactivation scan: destination.parent.parent (%s) "
            "is not the expected material slug (%s).",
            material_root.name, material_slug,
        )
        return

    _demote_cards_under(material_root, skip_dir=destination)


def _demote_cards_under(material_root: Path, *, skip_dir: Path) -> int:
    """Flip every ``dyn:isActive true`` under a material tree to ``false``.

    The singleton sweep shared by the export path
    (:func:`_deactivate_other_cards`) and the post-run promotion
    (:func:`set_run_active`).  Walks
    ``<material_root>/{single_seed,ensemble}/**/*.ttl``, skipping
    anything inside ``skip_dir`` — the run being promoted.

    Every TTL is offered to :func:`_set_is_active_in_ttl` rather than
    only the ``*_parameter_card.ttl`` files: the helper no-ops on a
    graph carrying no ``dyn:isActive`` triple, so scanning wide costs
    a parse per file and catches a flag wherever it ended up.

    Parameters
    ----------
    material_root : pathlib.Path
        Per-material root holding the ``single_seed/`` + ``ensemble/``
        sub-trees.
    skip_dir : pathlib.Path
        Directory whose contents are left untouched.

    Returns
    -------
    int
        Count of files whose flag was flipped.
    """
    try:
        skip_resolved = skip_dir.resolve()
    except OSError:
        skip_resolved = skip_dir

    demoted = 0
    for sub in (_SINGLE_SEED_SUBDIR, _ENSEMBLE_SUBDIR):
        sub_root = material_root / sub
        if not sub_root.exists():
            continue
        for ttl in sub_root.rglob("*.ttl"):
            try:
                if ttl.resolve().is_relative_to(skip_resolved):
                    continue
            except (OSError, AttributeError):
                # is_relative_to landed in Python 3.9; the AttributeError
                # branch is defensive for unusual filesystems.  Fall
                # back to string-prefix comparison.
                if str(ttl).startswith(str(skip_dir)):
                    continue
            if _set_is_active_in_ttl(ttl, False, only_if_currently_true=True):
                demoted += 1
    if demoted:
        logger.info(
            "Deactivated %d prior parameter card(s) under %s.",
            demoted, material_root,
        )
    return demoted


def set_run_active(run_dir: Path | str, *, active: bool = True) -> int:
    """Promote or demote one calibration run's parameter card.

    Post-run counterpart to the Export page's "Mark as active"
    checkbox.  The Model Browser calls this so a run exported
    unmarked can still be made the card the FEA deck builder pulls —
    :func:`dynamat.mechanical.shpb.sim.resolve_material_card_spec`
    selects a material's card purely on this flag.

    Promotion enforces the same per-material singleton the export
    path does: the run's own card goes ``true`` and every other card
    under ``<material_root>/{single_seed,ensemble}/**/`` is demoted.
    Demotion touches only *run_dir*, leaving the material with no
    active card — a legitimate state, not an error: the resolver then
    reports no usable card and the FEA runner blocks the specimen.

    Parameters
    ----------
    run_dir : pathlib.Path or str
        Run folder, laid out as
        ``<material_root>/{single_seed|ensemble}/<run_name>/``.  The
        material root is taken two levels up, matching
        :func:`resolve_calibration_destination`'s layout.
    active : bool, default True
        ``True`` promotes this run; ``False`` clears its flag and
        leaves every other card alone.

    Returns
    -------
    int
        Number of *other* cards demoted.  Always ``0`` when *active*
        is ``False``.  A count above one on promotion is the repair
        signal for a tree that had drifted past the singleton (hand
        edits, a cross-machine merge).

    Raises
    ------
    FileNotFoundError
        When *run_dir* holds no ``*_parameter_card.ttl``.
    ValueError
        When that card carries no ``dyn:isActive`` triple, so the
        flag cannot be moved.  Every writer emits one; a card without
        it predates the flag or was hand-edited, and silently doing
        nothing would leave the browser showing the old glyph.
    """
    run_dir = Path(run_dir)
    card_ttl = next(iter(sorted(run_dir.glob("*_parameter_card.ttl"))), None)
    if card_ttl is None:
        raise FileNotFoundError(
            f"No *_parameter_card.ttl in {run_dir}; cannot set dyn:isActive."
        )
    if not _set_is_active_in_ttl(card_ttl, active):
        raise ValueError(
            f"{card_ttl.name} carries no dyn:isActive triple; "
            f"cannot mark the run {'active' if active else 'inactive'}."
        )
    if not active:
        logger.info("Cleared dyn:isActive on %s.", card_ttl.name)
        return 0

    demoted = _demote_cards_under(run_dir.parent.parent, skip_dir=run_dir)
    logger.info(
        "Promoted %s to the active card (%d other card(s) demoted).",
        run_dir.name, demoted,
    )
    return demoted


def _set_is_active_in_ttl(
    ttl_path: Path,
    value: bool,
    *,
    only_if_currently_true: bool = False,
) -> bool:
    """Set ``dyn:isActive`` on every parameter card in ``ttl_path``.

    Parses ``ttl_path`` with rdflib, finds every subject carrying a
    ``dyn:isActive`` triple, and rewrites the literal to ``value``.
    Re-serialises to the same path with the same Turtle formatting.

    Parameters
    ----------
    ttl_path : Path
        TTL file to mutate in place.
    value : bool
        Target ``xsd:boolean`` value for ``dyn:isActive``.
    only_if_currently_true : bool, default False
        When ``True``, skip subjects whose current value is already
        ``False`` — avoids re-serialising files that already have
        the right state.  Used by :func:`_deactivate_other_cards`
        to scope the rewrite to actually-active cards.

    Returns
    -------
    bool
        ``True`` when at least one triple was rewritten; ``False``
        when the file had no ``dyn:isActive`` triples (or none
        matched the ``only_if_currently_true`` filter).
    """
    from rdflib import Graph, Literal, URIRef
    from rdflib.namespace import XSD

    is_active_pred = URIRef(_DYN_NAMESPACE + "isActive")

    g = Graph()
    g.parse(str(ttl_path), format="turtle")

    rewrites: list[tuple] = []
    for s, _p, o in g.triples((None, is_active_pred, None)):
        if only_if_currently_true:
            try:
                current = bool(o.toPython())
            except (AttributeError, ValueError):
                current = bool(str(o).lower() == "true")
            if not current:
                continue
        rewrites.append((s, o))

    if not rewrites:
        return False

    new_literal = Literal(value, datatype=XSD.boolean)
    for s, old_obj in rewrites:
        g.remove((s, is_active_pred, old_obj))
        g.add((s, is_active_pred, new_literal))

    g.serialize(destination=str(ttl_path), format="turtle")
    return True


def _inject_mat224_tables_into_card(
    card_ttl_path: Path,
    card_id: str,
    mat224_tables: list[dict[str, str]],
) -> None:
    """Add ``dyn:hasMAT224Table`` triples to an existing parameter card TTL.

    Mirrors :meth:`CalibrationTTLWriter._write_mat224_tables`
    byte-for-byte so the ensemble post-finalize injection produces
    the same triple shape as the single-seed path's card-write-time
    emission.  Used only on the ensemble parameter card — single-
    seed runs get MAT_224 links via
    :func:`_build_mat224_tables` plumbed through
    :func:`_build_card_data` into the writer's first emission.

    Parameters
    ----------
    card_ttl_path : Path
        TTL file to mutate in place.  Re-serialised to the same
        path with the same Turtle formatting.
    card_id : str
        Local-name fragment of the parent
        :class:`dyn:JCParameterCard` URI (``<run_name>_CalibCard``).
        Used to locate the subject the new triples attach to.
    mat224_tables : list[dict[str, str]]
        Output of :func:`_build_mat224_tables` — one dict per
        emitted file with keys ``uri`` (local name), ``label``
        (optional), ``path`` (optional).  Format derived from the
        path extension.

    Notes
    -----
    Idempotent against re-runs: if a ``dyn:hasMAT224Table`` triple
    for a given MAT_224 individual already exists, the rdflib
    ``Graph.add`` is a set-insertion no-op.  Safe to call on a
    card that already has MAT_224 links.
    """
    if not mat224_tables:
        return
    from rdflib import Graph, Literal, URIRef
    from rdflib.namespace import RDF, RDFS, XSD

    DYN_NS = _DYN_NAMESPACE
    OWL_NAMED = URIRef("http://www.w3.org/2002/07/owl#NamedIndividual")
    has_mat = URIRef(DYN_NS + "hasMAT224Table")
    mat_class = URIRef(DYN_NS + "MAT224Table")
    has_path = URIRef(DYN_NS + "hasFilePath")
    has_format = URIRef(DYN_NS + "hasFileFormat")

    # Format-by-extension table (mirrors ttl_writer._FORMAT_BY_EXT).
    fmt_by_ext = {
        ".csv": "csv",
        ".tsv": "tsv",
        ".json": "json",
        ".ttl": "turtle",
        ".txt": "text",
        ".parquet": "binary",
        ".pt": "binary",
        ".npz": "binary",
    }

    g = Graph()
    g.parse(str(card_ttl_path), format="turtle")
    card_uri = URIRef(DYN_NS + card_id)

    for entry in mat224_tables:
        mat_uri = URIRef(DYN_NS + entry["uri"])
        g.add((card_uri, has_mat, mat_uri))
        g.add((mat_uri, RDF.type, mat_class))
        g.add((mat_uri, RDF.type, OWL_NAMED))

        label = entry.get("label")
        if label:
            g.add((mat_uri, RDFS.label, Literal(label, lang="en")))

        path_str = entry.get("path")
        if path_str:
            g.add((mat_uri, has_path,
                   Literal(path_str, datatype=XSD.string)))
            from pathlib import PurePosixPath
            ext = PurePosixPath(path_str.replace("\\", "/")).suffix.lower()
        else:
            ext = ""

        fmt = entry.get("format") or fmt_by_ext.get(ext, "unknown")
        g.add((mat_uri, has_format,
               Literal(fmt, datatype=XSD.string)))

    g.serialize(destination=str(card_ttl_path), format="turtle")


def _rewrite_uris_in_folder(folder: Path, uri_map: dict[str, str]) -> None:
    """Apply :func:`_rewrite_uris_in_ttl` to every ``*.ttl`` in ``folder``.

    Walks ``folder`` non-recursively for ``*.ttl`` files (per-seed
    and ensemble TTLs land at the top level of their respective
    destination folders; sub-folders carry CSVs / JSON / checkpoints
    that don't need URI rewriting).
    """
    for ttl in folder.glob("*.ttl"):
        _rewrite_uris_in_ttl(ttl, uri_map)


def _rewrite_uris_in_ttl(
    ttl_path: Path,
    uri_map: dict[str, str],
) -> None:
    """Rewrite placeholder URI fragments in a single TTL file in place.

    Thin wrapper that scopes the rewrite to the DynaMat ontology
    namespace and delegates to
    :func:`dynamat.gui.parsers.rdf_core.rewrite_uri_fragments_in_ttl`
    for the graph-level work.  ``uri_map`` keys are fragment
    prefixes (e.g. ``"_seed_1_"``); each value is the replacement
    prefix (``"PINN_A356_001_"``).  URIs outside the DynaMat
    namespace pass through unchanged.
    """
    from dynamat.gui.parsers.rdf_core import rewrite_uri_fragments_in_ttl
    rewrite_uri_fragments_in_ttl(ttl_path, _DYN_NAMESPACE, uri_map)
