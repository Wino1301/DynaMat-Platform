"""TTL + JSON output driver for the Fit calibration method.

Role
----
Single :func:`write_outputs` entry that orchestrates the
:mod:`dynamat.models.calibration.io` writers to produce the standard
calibration artefact trio:

- ``<output_dir>/calibration_activity.ttl`` —
  :class:`dyn:JCCalibrationActivity` carrying ``dyn:hasMethod
  "SimplifiedFit"``, PROV-O timestamps + ``used`` test links +
  ``generated`` card link, ``dyn:hasCalibrationConfig`` BNode
  (DQV gates + loader data-window knobs), and ``dyn:AnalysisFile``
  references for the three output files.
- ``<output_dir>/parameter_card.ttl`` —
  :class:`dyn:JCParameterCard` with five ``qudt:QuantityValue``
  BNodes for the fitted JC parameters (each carrying
  ``qudt:standardUncertainty`` from the uncertainty result), the
  ``dyn:hasApplicability`` bounds, the six DQV
  ``dqv:QualityMeasurement`` BNodes, and
  ``dyn:hasIdentifiabilityFlag_M``.
- ``<output_dir>/training_card.json`` — pure-JSON reproducibility
  record carrying everything the TTL captures plus the full
  covariance + correlation matrices and the scipy optimiser
  diagnostics.

Cross-method peerage with the PINN: this module assembles dicts in
exactly the shape the shared writers expect (``activity_data``,
``card_data``).  Adding a new applicability condition or DQV metric
means updating the writer in :mod:`dynamat.models.calibration.io`
once; both the PINN and Fit methods pick it up automatically.

Ontology Terms
--------------
None directly added at the writer-driver level — every URI emission
goes through :mod:`dynamat.models.calibration.io`.  This module
provides:

- ``dyn:hasMethod "SimplifiedFit"`` on the activity.
- :class:`dyn:SimplifiedFitHyperparameterConfig` BNode when
  ``fit_config`` is passed — emitted via the writer's
  method-aware dispatch (the ontology's ``gui:hasFieldName``
  annotations on the 5 SimplifiedFit properties drive the
  serialisation).
- :class:`qkdv:DimensionlessRatio` / :class:`qkdv:StrainRate` /
  :class:`unit:UNITLESS` / :class:`unit:PER-SEC` — quantity-kind +
  unit URIs (prefixed forms) attached to applicability conditions.

Related Modules
---------------
- :mod:`dynamat.models.calibration.io.ttl_writer` — emits the activity
  and card TTL.
- :mod:`dynamat.models.calibration.io.json_writer` — emits the
  training-card JSON.
- :mod:`dynamat.models.calibration.fit.core.fit` — :class:`FitResult` input.
- :mod:`dynamat.models.calibration.fit.assessment.uncertainty` —
  :class:`UncertaintyResult` input.
- :mod:`dynamat.models.calibration.fit.assessment.diagnostics` —
  :class:`DiagnosticsResult` input.

Public API
----------
- :func:`write_outputs`
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

    from ..assessment.diagnostics import DiagnosticsResult
    from ..assessment.uncertainty import UncertaintyResult
    from ..core.fit import FitResult, JCFitConfig

logger = logging.getLogger(__name__)


def write_outputs(
    fit_result: "FitResult",
    uncertainty_result: "UncertaintyResult",
    diagnostics_result: "DiagnosticsResult",
    dataset: "CalibrationDataset",
    output_dir: Path | str,
    ontology_manager: "OntologyManager",
    config: dict[str, Any] | None = None,
    fit_config: "JCFitConfig | None" = None,
) -> dict[str, Path]:
    """Write activity TTL, parameter-card TTL, and training-card JSON.

    Delegates every RDF + JSON emission to the shared
    :mod:`dynamat.models.calibration.io` writers.  This driver's only
    job is to assemble the input dicts in the shape those writers
    expect.

    Parameters
    ----------
    fit_result : FitResult
        Output of :func:`dynamat.models.calibration.fit.core.fit.fit_parameters`.
    uncertainty_result : UncertaintyResult
        Output of :func:`dynamat.models.calibration.fit.assessment.uncertainty.compute_uncertainty`.
    diagnostics_result : DiagnosticsResult
        Output of :func:`dynamat.models.calibration.fit.assessment.diagnostics.assess_fit`.
    dataset : CalibrationDataset
        The same dataset the fit consumed; needed for material URI,
        test URIs, JC-bounds source URI, and applicability ranges.
    output_dir : pathlib.Path or str
        Destination directory for the three output files.  Created
        if missing.
    ontology_manager : OntologyManager
        Required by :class:`CalibrationTTLWriter` for namespace
        resolution + graph prefix binding.
    config : dict[str, Any], optional
        Calibration-config dict (DQV gating + loader data-window knobs)
        threaded into the activity TTL's ``dyn:CalibrationConfig``
        BNode.  ``None`` → empty dict (no gates emitted).
    fit_config : JCFitConfig, optional
        The optimiser configuration that produced this fit.  When
        provided, the activity TTL emits a
        :class:`dyn:SimplifiedFitHyperparameterConfig` BNode shadowing
        every field via the ontology's ``gui:hasFieldName``
        annotations.  ``None`` skips the hyperparameter-config block
        (legacy behaviour; the rest of the activity TTL is unaffected).

    Returns
    -------
    dict[str, pathlib.Path]
        Keys ``activity_ttl`` / ``parameter_card_ttl`` /
        ``training_card_json`` mapping to the on-disk paths.
    """
    from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter
    from dynamat.models.calibration.io.json_writer import TrainingCardWriter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()

    material_name = dataset.material_name.replace(" ", "_")
    # Resolved model drives the ID prefix ("JC" for Johnson-Cook,
    # "ZA" for Zerilli-Armstrong) — JC output is byte-identical to
    # the former hardcoded JCFit_/JCCard_ scheme.
    model = getattr(dataset, "model", None)
    abbrev = getattr(model, "abbrev", None) or "JC"
    activity_id = f"{abbrev}Fit_{material_name}"
    card_id = f"{abbrev}Card_{material_name}_fit"

    # --- Activity TTL ---
    activity_data: dict[str, Any] = {
        "activity_id": activity_id,
        "method": "SimplifiedFit",
        "seed": 0,
        "material_uri": dataset.material_uri,
        "test_uris": [t.test_uri for t in dataset.tests],
        "card_uri": f"dyn:{card_id}",
        "bounds_uri": dataset.jc_bounds.source_uri or "",
        "config": config or {},
        "analysis_files": _build_analysis_files(activity_id, output_dir),
        "timestamp": timestamp,
    }
    if fit_config is not None:
        activity_data["training_config"] = fit_config

    ttl_writer = CalibrationTTLWriter(ontology_manager)
    activity_path = output_dir / "calibration_activity.ttl"
    ttl_writer.write_activity(activity_data, activity_path)

    # --- Parameter Card TTL ---
    card_data = {
        "card_id": card_id,
        "material_uri": dataset.material_uri,
        "activity_uri": f"dyn:{activity_id}",
        "seed": 0,
        "is_active": True,
        # Resolved model drives the card RDF class + per-parameter predicates.
        "model": getattr(dataset, "model", None),
        "jc_params": fit_result.params,
        "standard_errors": uncertainty_result.standard_errors,
        # Reference strain rate the fitted C is expressed against —
        # emitted as dyn:hasReferenceStrainRate on the card TTL.
        "edot_ref": getattr(dataset, "edot_ref", 1.0),
        "applicability": _build_applicability(dataset),
        "dqv_metrics": diagnostics_result.dqv_metrics,
        "identifiability_flag_m": uncertainty_result.identifiability_flag_m,
    }

    card_path = output_dir / "parameter_card.ttl"
    ttl_writer.write_parameter_card(card_data, card_path)

    # --- JSON Training Card ---
    # The corridor's own names() carry the resolved model's parameter
    # set (JC 5, ZA 6/7) in canonical order.
    bounds_dict = {
        p: (dataset.jc_bounds[p][0], dataset.jc_bounds[p][1])
        for p in dataset.jc_bounds.names()
    }

    json_data = {
        "method": "SimplifiedFit",
        "material_uri": dataset.material_uri,
        "material_name": dataset.material_name,
        "tests": [
            {
                "test_id": t.test_id,
                "specimen_id": t.specimen_id,
                "n_points": len(t.stress),
                # Masked to the assessment window.  Averaging over the
                # whole record folds in the pre-trigger baseline, the
                # elastic ramp and the ring-down, where the rate is near
                # zero -- it understated every SS316 test by 1.7-2.7x.
                "strain_rate_mean": float(
                    np.mean(np.abs(t.strain_rate[t.assessment_mask]))
                ),
            }
            for t in dataset.tests
        ],
        # Audit manifest: every discovered test, included or excluded,
        # with the DQV gate's exclusion reasons.  hasattr-guarded like
        # the model/edot_ref reads so dataset doubles stay valid.
        "test_manifest": (
            dataset.manifest_records()
            if hasattr(dataset, "manifest_records") else []
        ),
        "bounds": bounds_dict,
        "bounds_source": dataset.jc_bounds.source_uri,
        "bounds_level": dataset.jc_bounds.level,
        "edot_ref": getattr(dataset, "edot_ref", 1.0),
        "optimizer": {
            "type": "scipy.optimize.least_squares",
            "method": fit_config.method if fit_config is not None else "trf",
            "nfev": fit_result.nfev,
            "njev": fit_result.njev,
            "cost": fit_result.cost,
            "optimality": fit_result.optimality,
            "success": fit_result.success,
            "message": fit_result.message,
        },
        "jc_params": fit_result.params,
        "standard_errors": uncertainty_result.standard_errors,
        "covariance_matrix": uncertainty_result.covariance_matrix,
        "correlation_matrix": uncertainty_result.correlation_matrix,
        "residual_variance": uncertainty_result.residual_variance,
        "identifiability_flag_m": uncertainty_result.identifiability_flag_m,
        "seed": 0,
        "timestamp": timestamp,
        "assessment_summary": diagnostics_result.summary,
        "n_tests": fit_result.n_tests,
        "n_points": fit_result.n_points,
        # In-window points — the observation count behind the SEs above.
        "n_effective": fit_result.n_effective,
        "generator": "JC-SimplifiedFit v1.0 (DynaMat Platform)",
    }

    json_writer = TrainingCardWriter()
    json_path = output_dir / "training_card.json"
    json_writer.write(json_data, json_path)

    paths = {
        "activity_ttl": activity_path,
        "parameter_card_ttl": card_path,
        "training_card_json": json_path,
    }

    logger.info("Fit outputs written to %s", output_dir)
    return paths


def _build_applicability(dataset: "CalibrationDataset") -> list[dict[str, str | float]]:
    """Assemble the three :class:`dyn:hasApplicability` bound conditions.

    Each condition pairs a ``qudt:hasQuantityKind`` URI with the
    observed ``[lower, upper]`` range and a unit URI; the writer
    serialises them as ``qudt:QuantityValue`` BNodes carrying
    ``qudt:lowerBound`` and ``qudt:upperBound`` literals.

    Returns
    -------
    list[dict]
        One dict per condition with keys ``quantity_kind`` /
        ``lower`` / ``upper`` / ``unit``.  Prefixed URIs throughout
        (``qkdv:`` / ``unit:``); resolved by
        :meth:`NamespaceManager.resolve_prefixed_uri` at write time.
    """
    conditions: list[dict[str, str | float]] = []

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

    Each entry becomes a ``dyn:AnalysisFile`` instance the writer
    attaches to the activity with ``prov:generated`` + ``dyn:hasFilePath``
    triples.

    Returns
    -------
    list[dict]
        One dict per output file with keys ``uri`` / ``label`` /
        ``path`` / ``vis_type``.
    """
    return [
        {
            "uri": f"{activity_id}_ActivityTTL",
            "label": "Calibration activity (TTL)",
            "path": str(output_dir / "calibration_activity.ttl"),
            "vis_type": "metadata",
        },
        {
            "uri": f"{activity_id}_ParameterCard",
            "label": "Parameter card (TTL)",
            "path": str(output_dir / "parameter_card.ttl"),
            "vis_type": "metadata",
        },
        {
            "uri": f"{activity_id}_TrainingCard",
            "label": "Training card (JSON)",
            "path": str(output_dir / "training_card.json"),
            "vis_type": "metadata",
        },
    ]
