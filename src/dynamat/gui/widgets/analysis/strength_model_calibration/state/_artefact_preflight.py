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
- :class:`dyn:PINNHyperparameterConfig` — the BNode reached through
  ``dyn:hasHyperparameterConfig`` on the calibration activity; the
  block this module reads.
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
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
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


def _read_hyperparameters(path: Path) -> dict[str, Any]:
    """Read the hyperparameter BNode's architecture predicates.

    Returns a dict keyed by local name (``hasCouplingDims`` etc.).
    Absent predicates are simply absent from the dict — the caller
    distinguishes "missing" from "present but different".

    Raises
    ------
    Exception
        Any rdflib parse failure propagates to
        :func:`verify_staged_artefacts`, which converts it to a
        discrepancy string.
    """
    from rdflib import Graph, URIRef

    graph = Graph()
    graph.parse(str(path), format="turtle")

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


def verify_staged_artefacts(output_dir: Path | str, run_name: str) -> list[str]:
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

    Returns
    -------
    list[str]
        Human-readable discrepancies; empty means the card and the
        checkpoint agree on every field in scope.  Every failure mode
        — missing card, missing checkpoint, unparseable TTL, torch not
        importable — is reported as a discrepancy string rather than
        raised, so the caller has exactly one branch to handle.

    Notes
    -----
    Torch is imported inside the function so importing this module
    (and therefore the Export page) stays cheap and headless-safe.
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

    checkpoint_path = _resolve(directory, run_name, _CHECKPOINT_BASENAME)
    if checkpoint_path is None:
        return [
            f"No {_CHECKPOINT_BASENAME} in {directory} — the activity "
            "card cannot be verified against the trained network."
        ]

    try:
        card = _read_hyperparameters(activity)
    except Exception as exc:
        return [f"Could not parse {activity.name}: {exc}"]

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
            logger.debug("Non-numeric dyn:%s on %s", predicate, activity.name)
            continue
        if abs(card_value - float(ckpt_edot)) > _EDOT_REF_RTOL * max(
            abs(float(ckpt_edot)), 1.0,
        ):
            issues.append(
                f"dyn:{predicate} mismatch: card says {card_value:g}, "
                f"checkpoint says {float(ckpt_edot):g}."
            )

    issues += _compare_snapshot_params(directory, run_name, activity)

    return issues


# Relative tolerance for head-parameter agreement between the staged
# JSON card and the export-snapshot checkpoint.  Both sides originate
# from ``ParameterLayer.get_params()`` at float32, so agreement is
# near-bitwise when the stage matches; stages differ from one another
# at the percent level (058: C 0.0252 at best_clean vs 0.0202 final),
# so 1e-3 separates dtype noise from a genuine stage mismatch.
_PARAM_RTOL = 1e-3


def _compare_snapshot_params(
    directory: Path, run_name: str, activity: Path,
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

    from rdflib import Graph, URIRef

    try:
        g = Graph()
        g.parse(str(activity), format="turtle")
        stage = None
        for _s, _p, o in g.triples(
            (None, URIRef(f"{DYN_NS}hasExportSnapshot"), None)
        ):
            stage = str(o)
            break
    except Exception as exc:
        return [f"Could not read dyn:hasExportSnapshot from {activity.name}: {exc}"]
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
