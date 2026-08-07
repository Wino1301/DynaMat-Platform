"""Pre-export guards: does the activity card describe what ships beside it?

Role
----
Guards the Export page's write-time gate against two classes of drift
SHACL cannot see.

**Card vs. checkpoint** (:func:`verify_staged_artefacts`).
SHACL validates that the staged graph is *well formed* —
that ``dyn:hasCouplingDims`` carries a string, that the hyperparameter
BNode has the right type.  It has no way to know whether the value
agrees with the ``.pt`` file sitting beside it.  Run 014 shipped an
activity card whose architecture block disagreed with the checkpoint it
described; every downstream reader (Fork, Continue, the reproducibility
record) trusted the card.

This module runs before the SHACL worker and blocks the export when the
card and the checkpoint disagree.  It is a pure function returning
human-readable strings — the page decides how to present them.

Scope is deliberately narrow: the architecture fields that change what
network a reader reconstructs (``coupling_dims``, ``branch_dims``,
``activation``, and ``edot_ref`` when the card carries it), plus the
head-parameter check below.  Wider card-vs-artefact reconciliation is
a bigger job and belongs with the writer, not with a pre-flight.

**Head vs. export snapshot** (:func:`_compare_snapshot_params`, run
from :func:`verify_staged_artefacts`).  ``dyn:hasExportSnapshot``
names the stage the run's derived artefacts describe (absent →
``"final"``); the staged training-card JSON's ``jc_params`` must
match that stage checkpoint's payload.  Runs JCPINN_SS316_058/059
shipped a ``best_clean`` surrogate beside final-epoch cards — this
check blocks that split's card-side half at the gate.

**Ensemble layout** (:func:`_verify_ensemble`, dispatched from
:func:`verify_staged_artefacts`).  An ensemble's staged root holds
only the ensemble cards and ``ensemble_summary/`` — every ``.pt``
lives in a per-seed folder.  The root-checkpoint rule above therefore
reported *"No checkpoint_final.pt … the activity card cannot be
verified"* against every ensemble ever exported, blocking the export
unconditionally; both ``ensemble/`` trees on disk were empty as a
result.  The ensemble branch instead:

1. Runs the whole single-seed check against each seed folder (each
   is a complete run: activity TTL, checkpoints, training card), so
   the per-seed head-vs-snapshot guard applies N times.
2. Compares the *ensemble* activity's architecture block against the
   first seed's checkpoint — architecture is invariant across the
   seeds of an ensemble, which vary the RNG seed only.
3. Checks the ensemble card's ``consensus_params`` really are the
   median of the *aggregated* seed heads
   (:func:`_compare_consensus`) — the ensemble-level analogue of the
   head-vs-snapshot check, and the one that catches a consensus
   computed from final-epoch heads sitting beside seed cards rebuilt
   at ``best_clean``.  "Aggregated" is load-bearing: seeds whose
   stage never latched are excluded from the consensus by the
   writer, and a check that medianed all N reported a false
   mismatch on every mixed-stage ensemble.

**Method gate** (:func:`_activity_method`, run from
:func:`verify_staged_artefacts`).  Every check in this module compares
a card against a checkpoint, and ``dyn:SimplifiedFit`` runs have no
checkpoint — the scipy least-squares fit trains no network.  A fit
export therefore reached the same missing-checkpoint return the
ensemble branch was built to avoid, and blocked unconditionally:
``JCFIT_SS316_001`` (the only fit on disk) predates this module, and
no fit has been exportable since.  The gate reads ``dyn:hasMethod``
off the activity itself rather than trusting wizard state, so it
follows the artefact under inspection.  A fit's card *is* still
verified — by SHACL, which runs next, and which is the whole of the
fit's card-side contract.

**Card vs. tabulated curves** (:func:`missing_tabulated_export`).
Page 10 pins ``dyn:hasForwardCheckpoint`` at Compute time and clears
``state.forward_predictions`` whenever the checkpoint combo changes.
Browsing a second snapshot without recomputing therefore leaves the pin
behind with nothing to write: run ZAPINN_SS316_001 (2026-08-03) shipped
a card tagged ``phase3_start`` with an empty ``tabulated_surrogate/``,
because :meth:`..pages.export_page.ExportPage._write_mat224` returns
``0`` on an empty predictions dict and says nothing.  This check reads
wizard state only — no staged files — so the page can raise it before
anything is written.

Ontology Terms
--------------
- ``dyn:hasForwardCheckpoint`` — short snapshot tag (``"best_data"``,
  ``"final"``, ``"phase3_start"``, …) pinned onto
  ``state.calibration_config_form_data`` by Page 10; its presence is
  what makes an empty predictions dict a contradiction rather than a
  plain metadata-only export.
- ``dyn:hasMethod`` — ``dyn:PINN`` or ``dyn:SimplifiedFit`` on the
  activity; selects whether a checkpoint is expected at all.  Absent
  is read as PINN, the checkpoint-bearing shape.
- :class:`dyn:PINNHyperparameterConfig` — the BNode reached through
  ``dyn:hasHyperparameterConfig`` on the calibration activity; the
  block this module reads.  A ``dyn:SimplifiedFit`` activity carries
  :class:`dyn:SimplifiedFitHyperparameterConfig` instead, which has no
  architecture predicates and is never reached.
- ``dyn:hasCouplingDims`` — ``"none"`` (pure separable) or a
  comma-separated width list; compared against the checkpoint's
  ``coupling_dims`` key, where ``None`` is the pure-separable form.
- ``dyn:hasBranchDims`` — comma-separated hidden widths of each 1D
  branch.
- ``dyn:hasActivation`` — a URI individual (e.g.
  ``dyn:Activation_Tanh``); compared leniently against the
  checkpoint's ``activation`` string.
- ``dyn:hasReferenceStrainRate`` / ``dyn:hasEdotRef`` — optional; only
  compared when the card carries one.

Related Modules
---------------
- :mod:`.calibration_writer` — :func:`prepare_calibration_artefacts`
  writes the staged card this module reads; the run name it derives
  from the destination basename is the same one passed here.
- :mod:`..pages.export_page` — the caller; runs both guards before
  :class:`ValidationWorker`, blocking on a non-empty
  :func:`verify_staged_artefacts` result and confirming on a non-``None``
  :func:`missing_tabulated_export` result.
- :mod:`..pages.forward_predictions_page` — pins the checkpoint tag and
  clears the cached predictions on combo change; the two halves of the
  state :func:`missing_tabulated_export` detects.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` is the consumer whose reconstruction
  silently diverges when the card lies.

Public API
----------
- :func:`verify_staged_artefacts`
- :func:`missing_tabulated_export`
- :func:`mixed_snapshot_seeds`
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..constants import DYN_NS

logger = logging.getLogger(__name__)


#: Checkpoint file the pre-flight reads.  ``final`` is the snapshot
#: that always exists (the trainer writes it unconditionally at the
#: last epoch) and it carries the same architecture keys as every
#: other stage — architecture cannot change mid-run.
_CHECKPOINT_BASENAME = "checkpoint_final.pt"

#: Activity-card file suffix; the staged file is
#: ``<run_name>_calibration_activity.ttl``.
_ACTIVITY_SUFFIX = "_calibration_activity.ttl"

#: Local name of the method individual whose runs have no checkpoint.
#: Read off ``dyn:hasMethod`` rather than taken from wizard state, so
#: the gate follows the artefact being verified — a loaded run whose
#: state drifted still gets checked against what it actually is.
_FIT_METHOD_LOCAL = "SimplifiedFit"

#: Card literal meaning "pure separable, no coupling network".
_NONE_TOKEN = "none"

#: Optional predicates carrying the reference strain rate.  Not every
#: writer generation emitted one, so absence is not a discrepancy.
_EDOT_REF_PREDICATES: tuple[str, ...] = (
    "hasReferenceStrainRate", "hasEdotRef",
)

#: Relative tolerance for the reference-rate comparison — the card
#: writes a rounded scientific literal, the checkpoint a float.
_EDOT_REF_RTOL = 1e-6

#: Full-URI key Page 10 pins onto ``calibration_config_form_data``.
#: Built from ``DYN_NS`` because the form dict is keyed by full URI,
#: not by local name.
_FORWARD_CHECKPOINT_KEY = f"{DYN_NS}hasForwardCheckpoint"

#: Per-seed folder naming inside a *staged* ensemble tree.  Mirrors
#: :data:`..state.calibration_writer._SEED_DIR_RE` — the labels
#: :class:`EnsembleConfig` generates.  Only used as the fallback
#: discovery route: callers that know the seed folders (a finalized
#: ensemble scatters them into ``single_seed/``) pass them in.
_SEED_DIR_RE = re.compile(r"^(?:seed|run)_\d+$")

#: Relative tolerance for the ensemble consensus-vs-seed-median
#: comparison.  Looser than :data:`_PARAM_RTOL` because the consensus
#: is written from in-memory float64 medians while the seed cards
#: round-trip through float32 JSON — 1e-6 still separates that from a
#: consensus computed over a different set of heads.
_CONSENSUS_RTOL = 1e-6


def missing_tabulated_export(
    form_data: Mapping[str, Any] | None,
    forward_predictions: Mapping[Any, Any] | None,
) -> str | None:
    """Detect a pinned forward checkpoint with no curves left to export.

    Page 10 writes the checkpoint tag into the calibration-config form
    at Compute time and drops ``state.forward_predictions`` whenever the
    checkpoint combo changes, so the pin outlives the data it describes.
    An export in that state writes an activity card naming the
    checkpoint and an empty (or absent) ``mat224/`` —
    :meth:`..pages.export_page.ExportPage._write_mat224` returns ``0``
    without raising.

    Parameters
    ----------
    form_data : Mapping[str, Any] or None
        ``state.calibration_config_form_data`` — keyed by full URI.
    forward_predictions : Mapping or None
        ``state.forward_predictions`` — rate to prediction bundle.

    Returns
    -------
    str or None
        The pinned checkpoint tag when the pin is present but the
        predictions are empty; ``None`` otherwise.  A run that never
        computed a forward sweep carries no pin and returns ``None``,
        so a metadata-only export is never flagged.

    Notes
    -----
    A present-but-empty tag counts as no pin: the TTL writer skips
    empty values, so nothing would reach the card to contradict.
    """
    if not form_data:
        return None
    tag = form_data.get(_FORWARD_CHECKPOINT_KEY)
    if not tag:
        return None
    if forward_predictions:
        return None
    return str(tag)


def mixed_snapshot_seeds(training_result: Any) -> tuple[str, list[str]] | None:
    """Detect an ensemble whose seeds do not all describe one stage.

    ``best_clean`` is a latch: a seed whose phase-3 trajectory never
    produced a rate-monotone probe has no such checkpoint and falls
    back to ``final`` on its own
    (:func:`~dynamat.models.calibration.pinn.ensemble.snapshot.resolve_seed_stage`).
    That is deliberate — dropping the seed can push the ensemble under
    its 3-seed minimum — but the consensus then spans two networks and
    the user should be told rather than shown a card that implies
    uniformity.

    Parameters
    ----------
    training_result : Any
        ``state.training_result``.  Anything without the ensemble
        snapshot API (a single-seed :class:`TrainingResult`, a run
        reconstructed by an older loader) returns ``None``.

    Returns
    -------
    tuple[str, list[str]] or None
        ``(requested_stage, labels_of_fallback_seeds)`` when the
        stages are mixed; ``None`` when uniform or not applicable.
        Confirm-only — this is honest metadata, not a defect.
    """
    seed_results = getattr(training_result, "seed_results", None)
    if not seed_results:
        return None
    requested = getattr(training_result, "snapshot_stage", None)
    if not requested:
        return None
    fallback = [
        getattr(sr, "label", None) or Path(str(sr.output_dir)).name
        for sr in seed_results
        if getattr(sr, "snapshot_stage", requested) != requested
    ]
    return (requested, fallback) if fallback else None


def _resolve(directory: Path, run_name: str, basename: str) -> Path | None:
    """Locate ``<run_name>_<basename>`` or the bare ``<basename>``.

    Staged (pre-finalize) trees carry the bare form; a re-export of an
    already-finalized run carries the prefixed one.
    """
    prefixed = directory / f"{run_name}_{basename}"
    if prefixed.is_file():
        return prefixed
    bare = directory / basename
    if bare.is_file():
        return bare
    return None


def _parse_dims(text: str) -> tuple[int, ...] | None:
    """Parse a card dims literal to a tuple, or ``None`` for ``"none"``.

    Returns an empty tuple when the literal is unparseable, which the
    comparison reports as a discrepancy rather than swallowing.
    """
    cleaned = text.strip().lower()
    if cleaned in ("", _NONE_TOKEN):
        return None
    try:
        return tuple(int(part) for part in cleaned.split(",") if part.strip())
    except ValueError:
        return ()


def _normalise_dims(value: Any) -> tuple[int, ...] | None:
    """Normalise a checkpoint dims value to a tuple, preserving ``None``."""
    if value is None:
        return None
    try:
        return tuple(int(v) for v in value)
    except (TypeError, ValueError):
        return ()


def _format_dims(value: tuple[int, ...] | None) -> str:
    """Render a dims tuple the way the card would write it."""
    if value is None:
        return _NONE_TOKEN
    if not value:
        return "(unparseable)"
    return ",".join(str(v) for v in value)


def _activation_token(value: str) -> str:
    """Reduce a card URI or a checkpoint string to a comparable token.

    ``dyn:Activation_Tanh`` and ``"tanh"`` both reduce to ``"tanh"``.
    """
    local = str(value).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    for prefix in ("Activation_", "OutputActivation_"):
        if local.startswith(prefix):
            local = local[len(prefix):]
    return local.strip().lower()


def _parse_activity(path: Path):
    """Parse an activity TTL once, for every check that reads it.

    Both the architecture comparison and the head-vs-snapshot
    comparison need this graph.  Parsing it in the caller means an
    unparseable card is reported exactly once — two messages naming
    the same rdflib syntax error is noise, not information — and the
    file is read once instead of twice on the happy path.

    Raises
    ------
    Exception
        Any rdflib parse failure; :func:`verify_staged_artefacts`
        converts it to a single discrepancy string.
    """
    from rdflib import Graph

    graph = Graph()
    graph.parse(str(path), format="turtle")
    return graph


def _activity_method(graph) -> str | None:
    """Local name of the activity's ``dyn:hasMethod``, or None.

    ``"PINN"`` / ``"SimplifiedFit"`` on a well-formed card.  ``None``
    when the predicate is absent, which the caller treats as the
    checkpoint-bearing (PINN) shape — the conservative default, since
    every card that predates the method-aware writers is a PINN run.
    """
    from rdflib import URIRef

    # ``Graph.value`` needs a bound subject; the activity URI is not
    # known here (it is derived from the run name, which the writer
    # may prefix), so scan the predicate instead.
    for obj in graph.objects(None, URIRef(f"{DYN_NS}hasMethod")):
        text = str(obj)
        return text[len(DYN_NS):] if text.startswith(DYN_NS) else text
    return None


def _read_hyperparameters(graph) -> dict[str, Any]:
    """Read the hyperparameter BNode's architecture predicates.

    Returns a dict keyed by local name (``hasCouplingDims`` etc.).
    Absent predicates are simply absent from the dict — the caller
    distinguishes "missing" from "present but different".
    """
    from rdflib import URIRef

    config_pred = URIRef(f"{DYN_NS}hasHyperparameterConfig")
    values: dict[str, Any] = {}
    for _, _, node in graph.triples((None, config_pred, None)):
        for pred, obj in graph.predicate_objects(node):
            local = str(pred)
            if not local.startswith(DYN_NS):
                continue
            values[local[len(DYN_NS):]] = obj
    return values


def _compare_dims(
    field: str,
    predicate: str,
    card: dict[str, Any],
    checkpoint: dict[str, Any],
) -> list[str]:
    """Compare one dims field between the card and the checkpoint."""
    issues: list[str] = []
    in_checkpoint = field in checkpoint
    card_value = card.get(predicate)

    if card_value is None:
        if in_checkpoint:
            issues.append(
                f"Activity card is missing dyn:{predicate} while the "
                f"checkpoint records {field}="
                f"{_format_dims(_normalise_dims(checkpoint[field]))}. "
                "A reader that trusts the card would reconstruct a "
                "different network."
            )
        return issues

    if not in_checkpoint:
        issues.append(
            f"Activity card declares dyn:{predicate}=\"{card_value}\" but "
            f"the checkpoint has no {field} key to check it against."
        )
        return issues

    card_dims = _parse_dims(str(card_value))
    ckpt_dims = _normalise_dims(checkpoint[field])
    if card_dims != ckpt_dims:
        issues.append(
            f"dyn:{predicate} mismatch: card says "
            f"\"{_format_dims(card_dims)}\", checkpoint says "
            f"\"{_format_dims(ckpt_dims)}\"."
        )
    return issues


def verify_staged_artefacts(
    output_dir: Path | str,
    run_name: str,
    seed_dirs: Sequence[Path | str] | None = None,
) -> list[str]:
    """Compare the staged activity card against the staged checkpoint.

    Parameters
    ----------
    output_dir : pathlib.Path or str
        Staged artefact directory — ``state.output_dir`` at export
        time, before anything is copied to the user-facing
        destination.
    run_name : str
        Destination folder basename (e.g. ``"PINN_SS316_018"``), used
        as the file-name prefix.  Both the prefixed and bare forms
        resolve, so a staged temp tree and a re-exported finalized run
        both work.
    seed_dirs : sequence of path or None, default None
        Per-seed run folders of an ensemble.  Pass them for a
        *finalized* ensemble, whose seeds live in the sibling
        ``single_seed/`` tree and cannot be found by globbing
        ``output_dir``; a *staged* ensemble is discovered
        automatically from its ``seed_NN/`` subfolders.  ``None`` on a
        single-seed run, where it is ignored.

    Returns
    -------
    list[str]
        Human-readable discrepancies; empty means the card and the
        checkpoint agree on every field in scope.  Every failure mode
        — missing card, missing checkpoint, unparseable TTL, torch not
        importable — is reported as a discrepancy string rather than
        raised, so the caller has exactly one branch to handle.

        Also empty for a ``dyn:SimplifiedFit`` activity, which has no
        checkpoint for any of these checks to read; an empty list there
        means "nothing in scope", not "verified".  SHACL, which the
        caller runs next, is the fit's card-side gate.

    Notes
    -----
    Torch is imported inside the function so importing this module
    (and therefore the Export page) stays cheap and headless-safe.

    A card-vs-JSON parameter check (``parameter_card.ttl`` against
    ``training_card.json``) would give the fit a real pre-flight of its
    own, and would apply equally to the PINN.  Not added here: it is a
    new check rather than a fix to this one, and the fit's parameters
    reach both files from the same in-memory ``FitResult`` with no
    stage-selection step between them — the drift this module exists to
    catch has no analogue on that path yet.  The trigger would be a fit
    writer that gains a stage or snapshot concept.
    """
    directory = Path(output_dir)
    if not directory.is_dir():
        return [f"Staged artefact directory {directory} does not exist."]

    activity = _resolve(directory, run_name, _ACTIVITY_SUFFIX.lstrip("_"))
    if activity is None:
        matches = sorted(directory.glob(f"*{_ACTIVITY_SUFFIX}"))
        activity = matches[0] if matches else None
    if activity is None:
        return [
            f"No {run_name}{_ACTIVITY_SUFFIX} in {directory} — nothing to "
            "check the checkpoint against."
        ]

    try:
        graph = _parse_activity(activity)
    except Exception as exc:
        return [f"Could not parse {activity.name}: {exc}"]

    # SimplifiedFit is a closed-form scipy least-squares fit: it has no
    # network, so it writes no ``.pt`` at all.  Every check below is
    # card-vs-checkpoint, so there is nothing here to verify and the
    # absent checkpoint is correct rather than a discrepancy.  Without
    # this gate the fit branch fell through to the missing-checkpoint
    # return and blocked every fit export — the same shape of bug the
    # ensemble branch below exists to fix.
    if _activity_method(graph) == _FIT_METHOD_LOCAL:
        logger.debug(
            "%s is a %s activity — no checkpoint to verify the card "
            "against; pre-flight passes trivially.",
            activity.name, _FIT_METHOD_LOCAL,
        )
        return []

    checkpoint_path = _resolve(directory, run_name, _CHECKPOINT_BASENAME)
    if checkpoint_path is None:
        # Ensemble root: the checkpoints live one level down, per
        # seed.  Dispatch before reporting a missing checkpoint — the
        # root of an ensemble is not supposed to have one.
        resolved_seeds = _resolve_seed_dirs(directory, seed_dirs)
        if resolved_seeds:
            return _verify_ensemble(
                directory, run_name, activity, graph, resolved_seeds,
            )
        return [
            f"No {_CHECKPOINT_BASENAME} in {directory} — the activity "
            "card cannot be verified against the trained network."
        ]

    issues = _compare_architecture(graph, activity.name, checkpoint_path)
    issues += _compare_snapshot_params(
        directory, run_name, graph, activity.name,
    )
    return issues


def _compare_architecture(
    graph, activity_name: str, checkpoint_path: Path,
) -> list[str]:
    """Compare one activity card's architecture block to one checkpoint.

    The reconstruction-critical fields only: ``coupling_dims``,
    ``branch_dims``, ``activation``, and ``edot_ref`` when the card
    carries one.  Extracted from :func:`verify_staged_artefacts` so the
    ensemble branch can reuse it against the first seed's checkpoint —
    an ensemble's activity card describes the shared architecture, but
    the ensemble root has no ``.pt`` of its own to check it against.

    Same fail-as-string contract as the caller.
    """
    card = _read_hyperparameters(graph)

    try:
        import torch

        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False,
        )
    except Exception as exc:
        return [f"Could not read {checkpoint_path.name}: {exc}"]

    if not isinstance(checkpoint, dict):
        return [
            f"{checkpoint_path.name} is not a checkpoint dict "
            f"({type(checkpoint).__name__}); cannot verify the card."
        ]

    issues: list[str] = []
    issues += _compare_dims(
        "coupling_dims", "hasCouplingDims", card, checkpoint,
    )
    issues += _compare_dims(
        "branch_dims", "hasBranchDims", card, checkpoint,
    )

    card_activation = card.get("hasActivation")
    ckpt_activation = checkpoint.get("activation")
    if card_activation is not None and ckpt_activation is not None:
        card_token = _activation_token(card_activation)
        ckpt_token = _activation_token(ckpt_activation)
        # Lenient: an individual whose local name doesn't reduce to a
        # known activation word is skipped rather than reported — the
        # naming convention is not load-bearing for reconstruction.
        if card_token and ckpt_token and card_token != ckpt_token:
            issues.append(
                f"dyn:hasActivation mismatch: card says \"{card_token}\", "
                f"checkpoint says \"{ckpt_token}\"."
            )

    ckpt_edot = checkpoint.get("edot_ref")
    for predicate in _EDOT_REF_PREDICATES:
        card_edot = card.get(predicate)
        if card_edot is None or ckpt_edot is None:
            continue
        try:
            card_value = float(card_edot)
        except (TypeError, ValueError):
            logger.debug("Non-numeric dyn:%s on %s", predicate, activity_name)
            continue
        if abs(card_value - float(ckpt_edot)) > _EDOT_REF_RTOL * max(
            abs(float(ckpt_edot)), 1.0,
        ):
            issues.append(
                f"dyn:{predicate} mismatch: card says {card_value:g}, "
                f"checkpoint says {float(ckpt_edot):g}."
            )

    return issues


def _resolve_seed_dirs(
    directory: Path,
    seed_dirs: Sequence[Path | str] | None,
) -> list[Path]:
    """Per-seed folders of an ensemble, explicit or discovered.

    An explicit list wins (a finalized ensemble scatters its seeds
    into the sibling ``single_seed/`` tree, where no glob of the
    ensemble folder can reach them); otherwise fall back to the
    staged layout's ``seed_NN/`` subfolders.  Either way a folder
    only counts when it actually holds a ``checkpoint_final.pt``, so
    an unrelated subdirectory never turns a single-seed run into an
    apparent ensemble.
    """
    candidates: list[Path]
    if seed_dirs is not None:
        candidates = [Path(d) for d in seed_dirs]
    else:
        candidates = sorted(
            d for d in directory.iterdir()
            if d.is_dir() and _SEED_DIR_RE.match(d.name)
        ) if directory.is_dir() else []
    return [
        d for d in candidates
        if d.is_dir() and _resolve(d, d.name, _CHECKPOINT_BASENAME) is not None
    ]


def _verify_ensemble(
    directory: Path,
    run_name: str,
    activity: Path,
    graph,
    seed_dirs: list[Path],
) -> list[str]:
    """Pre-flight an ensemble root plus every one of its seed folders.

    Parameters
    ----------
    directory : pathlib.Path
        The ensemble root — holds the ensemble activity + parameter
        card + ``training_card.json`` + ``ensemble_summary/``.
    run_name : str
        Ensemble destination basename, for file-prefix resolution.
    activity : pathlib.Path
        The already-located ensemble activity TTL — kept for its
        name in messages.
    graph : rdflib.Graph
        ``activity`` already parsed by :func:`_parse_activity`.
    seed_dirs : list[pathlib.Path]
        Per-seed run folders, each a complete single-seed run.

    Returns
    -------
    list[str]
        Discrepancies across all three checks, seed issues prefixed
        with the seed folder name so a five-seed report stays
        readable.
    """
    issues: list[str] = []

    # 1. Each seed is a complete run — reuse the whole single-seed
    # check, which includes that seed's own head-vs-snapshot guard.
    for seed_dir in seed_dirs:
        for issue in verify_staged_artefacts(seed_dir, seed_dir.name):
            issues.append(f"[{seed_dir.name}] {issue}")

    # 2. The ensemble activity's architecture block against the first
    # seed's checkpoint.  An ensemble varies the RNG seed only, so one
    # comparison covers the shared architecture; each seed's own card
    # was already checked against its own checkpoint in step 1.
    first_checkpoint = _resolve(
        seed_dirs[0], seed_dirs[0].name, _CHECKPOINT_BASENAME,
    )
    if first_checkpoint is not None:
        issues += _compare_architecture(
            graph, activity.name, first_checkpoint,
        )

    # 3. Consensus vs. the seed heads it claims to summarise.
    issues += _compare_consensus(directory, run_name, seed_dirs)

    return issues


def _compare_consensus(
    directory: Path, run_name: str, seed_dirs: list[Path],
) -> list[str]:
    """Verify the ensemble card's consensus is the median of the seed heads.

    The ensemble-level analogue of :func:`_compare_snapshot_params`.
    A consensus written from final-epoch heads beside seed cards
    rebuilt at ``best_clean`` is exactly the mis-alignment that
    motivated the ensemble snapshot work; SHACL cannot see it because
    both graphs are well formed in isolation.

    Reads JSON only — no torch, no checkpoint loads — so it stays
    cheap enough to run on every export.  Same fail-as-string
    contract as the rest of the module; a missing or unreadable card
    on either side means "nothing to compare" rather than a
    discrepancy, because the pieces that *are* missing were already
    reported by the seed loop.

    Aggregation subset
    ------------------
    The consensus is *not* the median of every seed: a seed whose
    requested stage never latched falls back to ``final``, and
    :func:`~dynamat.models.calibration.pinn.ensemble._aggregation.select_aggregation_indices`
    drops it from the median/IQR so a non-comparable head cannot
    inflate the spread.  This check originally took the median over
    all N seeds and therefore fired on *every* correctly-built
    ensemble with at least one fallback seed — the failure mode that
    pushed run JCPINN_SS316 ensembles into a rebuild at ``final``
    just to make the seeds uniform.  The subset is re-derived here
    from the per-seed cards' own ``export_snapshot`` rather than read
    off the ensemble card, so a card that misreports which seeds it
    aggregated is still caught.
    """
    import json

    ensemble_json = _resolve(directory, run_name, "training_card.json")
    if ensemble_json is None:
        return []
    try:
        ensemble_card = json.loads(ensemble_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Could not parse {ensemble_json.name}: {exc}"]
    consensus = ensemble_card.get("consensus_params") or {}
    if not consensus:
        return []

    seed_heads: list[dict[str, float]] = []
    seed_stages: list[str] = []
    for seed_dir in seed_dirs:
        seed_json = _resolve(seed_dir, seed_dir.name, "training_card.json")
        if seed_json is None:
            continue
        try:
            seed_card = json.loads(seed_json.read_text(encoding="utf-8"))
        except Exception:
            logger.debug(
                "Unreadable seed card %s during consensus check.", seed_json,
                exc_info=True,
            )
            continue
        head = seed_card.get("jc_params") or {}
        if head:
            seed_heads.append({k: float(v) for k, v in head.items()})
            seed_stages.append(str(seed_card.get("export_snapshot") or "final"))
    if not seed_heads:
        return []

    from dynamat.models.calibration.pinn.ensemble import aggregate_params
    from dynamat.models.calibration.pinn.ensemble._aggregation import (
        select_aggregation_indices,
    )

    # Same subset rule the writer used — but only for cards written by
    # a writer that *has* that rule.  ``aggregated_seed_indices`` is
    # the marker: a card from before stage filtering carries it as
    # ``null`` and its consensus really is the median of all N, so
    # filtering here would invent a mismatch.
    requested = ensemble_card.get("requested_snapshot")
    if requested and ensemble_card.get("aggregated_seed_indices"):
        aggregated, _excluded = select_aggregation_indices(
            seed_stages, str(requested),
        )
        seed_heads = [seed_heads[i] for i in aggregated]
    if not seed_heads:
        return []

    try:
        expected, _iqr, _idx = aggregate_params(seed_heads)
    except ValueError:
        return []

    issues: list[str] = []
    for name, expected_value in expected.items():
        actual = consensus.get(name)
        if actual is None:
            continue
        try:
            actual_f = float(actual)
        except (TypeError, ValueError):
            continue
        if abs(actual_f - expected_value) > _CONSENSUS_RTOL * max(
            abs(expected_value), 1e-12,
        ):
            issues.append(
                f"Ensemble consensus '{name}' is {actual_f:g} but the median "
                f"of the {len(seed_heads)} aggregated seed heads is "
                f"{expected_value:g}.  The ensemble card and its member cards "
                "describe different networks — rebuild the ensemble from one "
                "snapshot before exporting."
            )
    return issues


# Relative tolerance for head-parameter agreement between the staged
# JSON card and the export-snapshot checkpoint.  Both sides originate
# from ``ParameterLayer.get_params()`` at float32, so agreement is
# near-bitwise when the stage matches; stages differ from one another
# at the percent level (058: C 0.0252 at best_clean vs 0.0202 final),
# so 1e-3 separates dtype noise from a genuine stage mismatch.
_PARAM_RTOL = 1e-3


def _compare_snapshot_params(
    directory: Path, run_name: str, graph, activity_name: str,
) -> list[str]:
    """Verify the staged head values against the export-snapshot checkpoint.

    Reads ``dyn:hasExportSnapshot`` off the staged activity's
    CalibrationConfig BNode (absent → ``"final"``, the as-trained
    convention), then compares the staged training-card JSON's
    ``jc_params`` against that stage checkpoint's payload
    ``jc_params``.  Catches the run-058/059 failure mode at the gate:
    a card whose head describes a different network than the stage the
    export claims to ship.

    Same fail-as-string contract as the caller: every failure mode is
    a discrepancy string, never an exception.
    """
    import json

    from rdflib import URIRef

    stage = None
    for _s, _p, o in graph.triples(
        (None, URIRef(f"{DYN_NS}hasExportSnapshot"), None)
    ):
        stage = str(o)
        break
    stage = stage or "final"

    snapshot_path = _resolve(directory, run_name, f"checkpoint_{stage}.pt")
    if snapshot_path is None:
        return [
            f"dyn:hasExportSnapshot=\"{stage}\" but no checkpoint_{stage}.pt "
            f"is staged in {directory} — the card cannot describe a "
            "checkpoint that is not shipped."
        ]

    json_path = _resolve(directory, run_name, "training_card.json")
    if json_path is None:
        # SimplifiedFit trees and pre-JSON runs: nothing to compare.
        return []
    try:
        card_params = (
            json.loads(json_path.read_text(encoding="utf-8")).get("jc_params")
            or {}
        )
    except Exception as exc:
        return [f"Could not parse {json_path.name}: {exc}"]
    if not card_params:
        return []

    try:
        import torch

        payload = torch.load(
            snapshot_path, map_location="cpu", weights_only=False,
        )
        ckpt_params = payload.get("jc_params") or {}
    except Exception as exc:
        return [f"Could not read {snapshot_path.name}: {exc}"]
    if not ckpt_params:
        # Pre-payload checkpoints (no jc_params key): nothing to compare.
        return []

    issues: list[str] = []
    for name, ckpt_value in ckpt_params.items():
        card_value = card_params.get(name)
        if card_value is None:
            continue
        try:
            card_f, ckpt_f = float(card_value), float(ckpt_value)
        except (TypeError, ValueError):
            continue
        if abs(card_f - ckpt_f) > _PARAM_RTOL * max(abs(ckpt_f), 1e-12):
            issues.append(
                f"Head parameter '{name}' mismatch against the "
                f"'{stage}' snapshot: card says {card_f:g}, checkpoint "
                f"says {ckpt_f:g}.  Rebuild the artefacts from the "
                "selected snapshot before exporting."
            )
    return issues
