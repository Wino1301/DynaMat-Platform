"""Unified export pipeline for the calibration wizard.

Role
----
Single :func:`export_calibration_session` entry that takes the wizard's
in-memory :class:`CalibrationState`, an :class:`OntologyManager`, and a
destination directory; assembles the activity / parameter-card /
training-card input dicts in the shape the
:mod:`dynamat.models.calibration_io` writers expect; emits the TTL +
JSON via those writers; and copies the full training output tree
(``state.output_dir``) into the destination so the user gets every
artefact (CSVs, checkpoints, surfaces) alongside the freshly-written
TTL.

Destinations are resolved by :func:`resolve_calibration_destination`,
which lays runs out under :attr:`Config.CALIBRATION_DIR` as
``<material_slug>/{JCPINN|JCFIT}_<YYYY-MM-DD>_<NNN>/``.  The wizard
trains into a tempdir (``state.output_dir``) and promotes that tree to
the resolver-computed path on save — single-seed and ensemble runs use
the same destination shape.

Mirrors :mod:`dynamat.models.JC_fit.io.writer.write_outputs` and the
TTL emission in
:mod:`dynamat.models.JC_PINN.ensemble.runner._write_seed_ttl` so the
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
:mod:`dynamat.models.calibration_io.ttl_writer`.  This module provides:

- ``dyn:hasMethod dyn:JCPINN`` or ``dyn:hasMethod dyn:SimplifiedFit``
  on the activity (URI individual references, not literals).
- ``qkdv:DimensionlessRatio`` / ``qkdv:StrainRate`` / ``unit:UNITLESS``
  / ``unit:PER-SEC`` — quantity-kind + unit URIs (prefixed forms)
  attached to applicability conditions via the writer.

Related Modules
---------------
- :mod:`dynamat.models.calibration_io.ttl_writer` — emits the TTL.
- :mod:`dynamat.models.calibration_io.json_writer` — emits the JSON.
- :mod:`dynamat.models.JC_fit.io.writer` — notebook precedent
  (mirrors the dict-assembly shape).
- :mod:`dynamat.models.JC_PINN.ensemble.runner` — equivalent caller
  for in-tree ensemble runs.

Public API
----------
- :func:`export_calibration_session`
"""

from __future__ import annotations

import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

    from .calibration_state import CalibrationState

logger = logging.getLogger(__name__)

# Folder-name prefixes by training method.  Mirrors the established
# module naming (``dynamat.models.JC_PINN`` → JCPINN,
# ``dynamat.models.JC_fit`` → JCFIT).  Used in the canonical run-folder
# name ``{prefix}_{YYYY-MM-DD}_{NNN}``.
#
# The ``"JCPINN"`` key matches the local name of the
# ``dyn:JCPINN`` CalibrationMethod individual — same string is used as
# the method dispatch label everywhere, so the folder prefix equals
# the URI fragment.
_METHOD_FOLDER_PREFIX = {
    "JCPINN": "JCPINN",
    "SimplifiedFit": "JCFIT",
}

_RUN_NAME_RE = re.compile(r"^(?P<prefix>[A-Z]+)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<seq>\d{3})$")


def resolve_calibration_destination(
    state: "CalibrationState",
    base_dir: Path | str | None = None,
) -> Path:
    """Compute the canonical destination path for a finished calibration.

    Yields ``<base>/<material_slug>/<METHOD>_<YYYY-MM-DD>_<NNN>`` where
    the sequence number is the smallest 3-digit integer ``NNN`` such
    that the path does not already exist.  Single-seed and ensemble
    runs share the same naming pattern — the directory's internal
    layout (``seed_xx/`` subfolders vs flat) is what distinguishes
    them.

    Parameters
    ----------
    state : CalibrationState
        Wizard state.  ``material_name`` drives the material-slug
        component; ``method_uri`` selects the prefix
        (``JCPINN`` / ``JCFIT``).
    base_dir : pathlib.Path or str or None, default None
        Override for the calibration root.  When ``None``, defaults to
        :attr:`dynamat.config.Config.CALIBRATION_DIR`
        (``user_data/calibration/``).

    Returns
    -------
    pathlib.Path
        Resolved leaf path; the directory does **not** yet exist —
        :func:`export_calibration_session` creates it during promotion.
    """
    from dynamat.config import Config

    if base_dir is None:
        base = Path(Config.CALIBRATION_DIR)
    else:
        base = Path(base_dir)

    material_slug = _material_slug(state.material_name)
    prefix = _method_prefix(state)
    date_part = datetime.now().strftime("%Y-%m-%d")

    material_dir = base / material_slug
    seq = _next_run_sequence(material_dir, prefix, date_part)
    return material_dir / f"{prefix}_{date_part}_{seq:03d}"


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


def _method_prefix(state: "CalibrationState") -> str:
    """Folder prefix from the state's calibration method."""
    label = _resolve_method_label(state)
    return _METHOD_FOLDER_PREFIX.get(label, "JCPINN")


def _next_run_sequence(material_dir: Path, prefix: str, date_part: str) -> int:
    """Smallest 3-digit sequence not yet used for this prefix+date.

    Scans ``material_dir`` for entries matching
    ``{prefix}_{date_part}_NNN`` and returns ``max(NNN) + 1``; returns
    ``1`` when the directory doesn't exist or has no matching entries.
    The 999-run ceiling is intentional — the format reserves three
    digits so the directory listing stays aligned.
    """
    if not material_dir.exists():
        return 1
    used: set[int] = set()
    for entry in material_dir.iterdir():
        if not entry.is_dir():
            continue
        m = _RUN_NAME_RE.match(entry.name)
        if m is None:
            continue
        if m.group("prefix") != prefix or m.group("date") != date_part:
            continue
        used.add(int(m.group("seq")))
    return (max(used) + 1) if used else 1


def prepare_calibration_artefacts(
    state: "CalibrationState",
    ontology_manager: "OntologyManager",
) -> Path:
    """Write the calibration TTL + JSON into ``state.output_dir`` (no copy).

    Splits the write step out of :func:`export_calibration_session` so
    callers can validate the staged artefacts before they leave the
    temp area.  This is the canonical SHPB / specimen-form pattern:
    validate first, copy to the user-facing destination only on a
    conforming verdict — never ship a TTL that fails SHACL.

    Single-seed runs land three files in ``state.output_dir``
    (``calibration_activity.ttl``, ``parameter_card.ttl``,
    ``training_card.json``).  Ensemble runs no-op here — the
    :class:`EnsembleRunner` already wrote per-seed TTL + JSON during
    training, so the temp area is the validate-ready artefact set.

    Parameters
    ----------
    state : CalibrationState
        Wizard state populated by Page 1-3.  Must satisfy
        ``state.has_training_result()`` and carry a valid
        ``state.output_dir``.
    ontology_manager : OntologyManager
        Required by :class:`CalibrationTTLWriter` for namespace
        resolution + graph prefix binding.

    Returns
    -------
    pathlib.Path
        ``state.output_dir`` as a resolved :class:`Path` — the
        directory the caller should pass to its SHACL validator.

    Raises
    ------
    ValueError
        If the state lacks a training result or its ``output_dir`` is
        missing / unreadable.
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

    if not state.is_ensemble():
        _write_single_seed_artefacts(state, ontology_manager)
    else:
        logger.info(
            "Ensemble export — runner already wrote TTL + JSON; "
            "staged artefacts already in %s.", src_dir,
        )
    return src_dir


def finalize_calibration_export(
    state: "CalibrationState",
    destination: Path | str,
) -> Path:
    """Copy the staged calibration tree to the user-facing ``destination``.

    Run only after :func:`prepare_calibration_artefacts` and a
    conforming SHACL validation — this step physically promotes the
    temp-area artefacts to the canonical calibration directory.
    Validation failures must abort before reaching this call so the
    user-facing destination is never polluted with non-conforming
    TTL.

    Parameters
    ----------
    state : CalibrationState
        Wizard state with a populated ``state.output_dir``.
    destination : pathlib.Path or str
        User-chosen output directory.  Created if missing.  Existing
        contents are preserved; only files inside the source tree
        get added or overwritten.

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
    _copy_tree(Path(state.output_dir), destination)
    state.exported_file_path = destination
    logger.info("Calibration session exported to %s", destination)
    return destination


def export_calibration_session(
    state: "CalibrationState",
    ontology_manager: "OntologyManager",
    destination: Path | str,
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

    Returns
    -------
    pathlib.Path
        Same as :func:`finalize_calibration_export`.
    """
    prepare_calibration_artefacts(state, ontology_manager)
    return finalize_calibration_export(state, destination)


# ----------------------------------------------------------------------
# Single-seed TTL + JSON emission
# ----------------------------------------------------------------------

def _write_single_seed_artefacts(
    state: "CalibrationState",
    ontology_manager: "OntologyManager",
) -> None:
    """Write the three single-seed artefacts into ``state.output_dir``.

    Mirrors the shape of :func:`dynamat.models.JC_fit.io.writer.write_outputs`.
    Three files land in ``state.output_dir``:

    - ``calibration_activity.ttl`` — :class:`dyn:JCCalibrationActivity`.
    - ``parameter_card.ttl`` — :class:`dyn:JCParameterCard`.
    - ``training_card.json`` — pure-JSON reproducibility record.
    """
    from dynamat.models.calibration_io.json_writer import TrainingCardWriter
    from dynamat.models.calibration_io.ttl_writer import CalibrationTTLWriter

    output_dir = Path(state.output_dir)
    method_label = _resolve_method_label(state)
    timestamp = datetime.now().isoformat()
    material_name = (state.material_name or "unknown").replace(" ", "_")
    timestamp_short = datetime.now().strftime("%Y%m%dT%H%M%S")
    activity_id = f"CalibActivity_{material_name}_{timestamp_short}"
    card_id = f"CalibCard_{material_name}_{timestamp_short}"

    activity_data = _build_activity_data(
        state=state,
        activity_id=activity_id,
        card_id=card_id,
        method_label=method_label,
        timestamp=timestamp,
        output_dir=output_dir,
    )
    card_data = _build_card_data(
        state=state,
        activity_id=activity_id,
        card_id=card_id,
    )

    writer = CalibrationTTLWriter(ontology_manager)
    writer.write_activity(activity_data, output_dir / "calibration_activity.ttl")
    writer.write_parameter_card(card_data, output_dir / "parameter_card.ttl")

    json_writer = TrainingCardWriter()
    json_data = _build_json_data(
        state=state,
        method_label=method_label,
        timestamp=timestamp,
    )
    json_writer.write(json_data, output_dir / "training_card.json")

    logger.info("Single-seed TTL + JSON written to %s", output_dir)


def _resolve_method_label(state: "CalibrationState") -> str:
    """Map the state's `method_uri` to the string the writer dispatches on.

    The writer's `_SCHEMA_SPECS` registry keys on ``"JCPINN"`` and
    ``"SimplifiedFit"`` exactly — match those strings here.  The
    dispatch label doubles as the URI fragment the writer feeds into
    ``DYN[method]`` when emitting ``dyn:hasMethod``, so the label
    must equal the ``dyn:CalibrationMethod`` individual's local name.
    """
    from ..constants import METHOD_PINN, METHOD_SIMPLIFIED_FIT

    if state.method_uri == METHOD_SIMPLIFIED_FIT:
        return "SimplifiedFit"
    if state.method_uri == METHOD_PINN:
        return "JCPINN"
    # Fallback: trainer worker only supports JC-PINN today.
    logger.warning(
        "state.method_uri=%r; defaulting to 'JCPINN' for the writer "
        "dispatch.", state.method_uri,
    )
    return "JCPINN"


def _build_activity_data(
    state: "CalibrationState",
    activity_id: str,
    card_id: str,
    method_label: str,
    timestamp: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Assemble the activity_data dict ``CalibrationTTLWriter.write_activity`` expects."""
    dataset = state.dataset
    bounds_uri = ""
    if dataset is not None and hasattr(dataset, "jc_bounds"):
        bounds_uri = getattr(dataset.jc_bounds, "source_uri", "") or ""

    test_uris = []
    if dataset is not None:
        test_uris = [getattr(t, "test_uri", "") for t in dataset.tests if getattr(t, "test_uri", "")]

    activity_data: dict[str, Any] = {
        "activity_id": activity_id,
        "method": method_label,
        "seed": _resolve_seed(state),
        "material_uri": state.material_uri or "",
        "test_uris": test_uris,
        "card_uri": f"dyn:{card_id}",
        "bounds_uri": bounds_uri,
        "config": state.calibration_config_form_data or {},
        "analysis_files": _build_analysis_files(activity_id, output_dir),
        "timestamp": timestamp,
    }
    if state.training_config is not None:
        activity_data["training_config"] = state.training_config
    return activity_data


def _build_card_data(
    state: "CalibrationState",
    activity_id: str,
    card_id: str,
) -> dict[str, Any]:
    """Assemble the card_data dict ``CalibrationTTLWriter.write_parameter_card`` expects."""
    jc_params = state.get_jc_params() or {}
    se = state.get_standard_errors() or {}
    unc = state.uncertainty or {}
    assessment = state.assessment or {}
    dqv_metrics = (
        assessment.get("dqv_metrics")  # JC_fit-shaped DiagnosticsResult
        or _derive_dqv_metrics(assessment.get("summary") or {})
    )

    return {
        "card_id": card_id,
        "material_uri": state.material_uri or "",
        "activity_uri": f"dyn:{activity_id}",
        "seed": _resolve_seed(state),
        "is_active": True,
        "jc_params": jc_params,
        "standard_errors": se,
        "applicability": _build_applicability(state.dataset),
        "dqv_metrics": dqv_metrics,
        "identifiability_flag_m": unc.get("identifiability_flag_m", ""),
    }


def _build_json_data(
    state: "CalibrationState",
    method_label: str,
    timestamp: str,
) -> dict[str, Any]:
    """Assemble the dict ``TrainingCardWriter.write`` consumes."""
    import numpy as np  # local import — JSON writer needs numpy values intact

    dataset = state.dataset
    jc_params = state.get_jc_params() or {}
    se = state.get_standard_errors() or {}
    unc = state.uncertainty or {}
    assessment = state.assessment or {}
    summary = assessment.get("summary") or {}

    tests_payload: list[dict[str, Any]] = []
    bounds_payload: dict[str, tuple[float, float]] = {}
    bounds_source: str | None = None
    bounds_level: Any = None
    if dataset is not None:
        from dynamat.models.JC_fit.core.jc_model import PARAM_NAMES
        for p in PARAM_NAMES:
            try:
                lo, hi = getattr(dataset.jc_bounds, p)
                bounds_payload[p] = (lo, hi)
            except (AttributeError, ValueError):
                continue
        bounds_source = getattr(dataset.jc_bounds, "source_uri", None)
        bounds_level = getattr(dataset.jc_bounds, "level", None)

        for t in dataset.tests:
            tests_payload.append({
                "test_id": getattr(t, "test_id", ""),
                "specimen_id": getattr(t, "specimen_id", ""),
                "n_points": int(len(getattr(t, "stress", []))),
                "strain_rate_mean": float(
                    np.mean(np.abs(t.strain_rate))
                ) if hasattr(t, "strain_rate") else 0.0,
            })

    return {
        "method": method_label,
        "material_uri": state.material_uri or "",
        "material_name": state.material_name or "",
        "tests": tests_payload,
        "bounds": bounds_payload,
        "bounds_source": bounds_source,
        "bounds_level": bounds_level,
        "optimizer": _build_optimizer_block(state, method_label),
        "jc_params": jc_params,
        "standard_errors": se,
        "covariance_matrix": unc.get("covariance_matrix"),
        "correlation_matrix": unc.get("correlation_matrix"),
        "residual_variance": unc.get("residual_variance"),
        "identifiability_flag_m": unc.get("identifiability_flag_m", ""),
        "seed": _resolve_seed(state),
        "timestamp": timestamp,
        "assessment_summary": summary,
        "n_tests": len(tests_payload),
        "n_points": sum(t.get("n_points", 0) for t in tests_payload),
        "generator": f"JC-{method_label} (DynaMat GUI Calibration Wizard)",
    }


def _build_optimizer_block(
    state: "CalibrationState", method_label: str,
) -> dict[str, Any]:
    """JSON optimizer block summarising the run for reproducibility."""
    cfg = state.training_config
    if cfg is None:
        return {"type": method_label}

    if method_label == "SimplifiedFit":
        return {
            "type": "scipy.optimize.least_squares",
            "method": getattr(cfg, "method", "trf"),
            "ftol": getattr(cfg, "ftol", None),
            "xtol": getattr(cfg, "xtol", None),
            "gtol": getattr(cfg, "gtol", None),
            "max_nfev": getattr(cfg, "max_nfev", None),
        }
    # PINN
    return {
        "type": "JCPINNTrainer",
        "max_epochs": getattr(cfg, "max_epochs", None),
        "phase1_epochs": getattr(cfg, "phase1_epochs", None),
        "phase2_start": getattr(cfg, "phase2_start", None),
        "phase3_start": getattr(cfg, "phase3_start", None),
        "lr_initial": getattr(cfg, "lr_initial", None),
        "lr_final": getattr(cfg, "lr_final", None),
        "jc_optimizer": getattr(cfg, "jc_optimizer", None),
        "jc_lr": getattr(cfg, "jc_lr", None),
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


def _build_applicability(dataset) -> list[dict[str, Any]]:
    """Build the three :class:`dyn:hasApplicability` bound conditions.

    Mirrors :func:`dynamat.models.JC_fit.io.writer._build_applicability`
    line-for-line so GUI-emitted and notebook-emitted parameter cards
    carry identical applicability triples.  Promoting this to a shared
    helper in :mod:`dynamat.models.calibration_io` is parked under
    Tier-C of the doc-pass commit; for now duplication keeps the
    cross-module change surface small.
    """
    if dataset is None:
        return []

    conditions: list[dict[str, Any]] = []
    if hasattr(dataset, "strain_range"):
        conditions.append({
            "quantity_kind": "qkdv:DimensionlessRatio",
            "lower": dataset.strain_range[0],
            "upper": dataset.strain_range[1],
            "unit": "unit:UNITLESS",
        })
    if hasattr(dataset, "strain_rate_range"):
        conditions.append({
            "quantity_kind": "qkdv:StrainRate",
            "lower": dataset.strain_rate_range[0],
            "upper": dataset.strain_rate_range[1],
            "unit": "unit:PER-SEC",
        })
    if hasattr(dataset, "T_star_range"):
        conditions.append({
            "quantity_kind": "qkdv:DimensionlessRatio",
            "lower": dataset.T_star_range[0],
            "upper": dataset.T_star_range[1],
            "unit": "unit:UNITLESS",
        })
    return conditions


def _build_analysis_files(activity_id: str, output_dir: Path) -> list[dict[str, str]]:
    """Build the three :class:`dyn:AnalysisFile` reference dicts.

    These reference the TTL + JSON files this helper is about to write.
    The writer attaches them to the activity with ``prov:generated`` +
    ``dyn:hasFilePath`` triples.
    """
    # No ``vis_type`` / ``format`` here — the writer derives both
    # from the file extension via its ``_FORMAT_BY_EXT`` /
    # ``_DEFAULT_VIS_BY_EXT`` tables.  TTL + JSON both land on
    # ``gui:VisualizationType_JSON`` (collapsible tree viewer), which
    # is the closest fit for metadata files in the canonical
    # individuals list.  The earlier ``"metadata"`` tag failed SHACL
    # validation: the shape requires ``gui:hasVisualizationType`` to
    # be a ``gui:VisualizationType`` individual URI (``sh:nodeKind
    # sh:IRI``), not a string literal.
    return [
        {
            "uri": f"{activity_id}_ActivityTTL",
            "label": "Calibration activity (TTL)",
            "path": str(output_dir / "calibration_activity.ttl"),
        },
        {
            "uri": f"{activity_id}_ParameterCard",
            "label": "Parameter card (TTL)",
            "path": str(output_dir / "parameter_card.ttl"),
        },
        {
            "uri": f"{activity_id}_TrainingCard",
            "label": "Training card (JSON)",
            "path": str(output_dir / "training_card.json"),
        },
    ]


def _derive_dqv_metrics(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a DQV metric list from a JC_PINN-style assessment summary.

    JC_fit's ``DiagnosticsResult`` already carries a pre-shaped
    ``dqv_metrics`` list; JC_PINN's ``ModelAssessor.assess()`` returns
    only the raw summary, so we reshape here to the same dict-of-dicts
    the writer expects.  Mirrors JC_fit.assessment.diagnostics._DQV_METRIC_MAP.
    """
    mapping = (
        ("RMSE_median",          "dyn:RMSEMetric"),
        ("NRMSE_median",         "dyn:NRMSEMetric"),
        ("CCC_median",           "dyn:CCCMetric"),
        ("mean_bias_median",     "dyn:MeanBiasMetric"),
        ("max_abs_error_median", "dyn:MaxAbsErrorMetric"),
        ("rho_e_median",         "dyn:ResidualAutocorrDataMetric"),
    )
    out: list[dict[str, Any]] = []
    for key, uri in mapping:
        val = summary.get(key)
        if val is not None:
            out.append({"metric_uri": uri, "value": val})
    return out


def _copy_tree(src: Path, dest: Path) -> None:
    """Copy every file under ``src`` into ``dest`` preserving relative paths.

    ``shutil.copytree`` with ``dirs_exist_ok=True`` collapses the
    behaviour we want — the destination directory may or may not
    pre-exist; either way the source contents land flat under it
    (the source basename is not preserved as a subfolder).
    """
    shutil.copytree(src, dest, dirs_exist_ok=True)
