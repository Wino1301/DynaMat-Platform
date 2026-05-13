"""Output writer for JC_fit — delegates to existing CalibrationTTLWriter + TrainingCardWriter."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .jc_model import PARAM_NAMES

logger = logging.getLogger(__name__)


def write_outputs(
    fit_result,
    uncertainty_result,
    diagnostics_result,
    dataset,
    output_dir,
    ontology_manager,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Write TTL activity, TTL parameter card, and JSON training card.

    Delegates to CalibrationTTLWriter and TrainingCardWriter from JC_PINN.

    Args:
        fit_result: FitResult from fit.py.
        uncertainty_result: UncertaintyResult from uncertainty.py.
        diagnostics_result: DiagnosticsResult from diagnostics.py.
        dataset: CalibrationDataset.
        output_dir: Directory for output files.
        ontology_manager: OntologyManager — required by the
            CalibrationTTLWriter for namespace resolution.
        config: Optional calibration config dict (thresholds, windows).

    Returns:
        Dict mapping file type to Path: 'activity_ttl', 'parameter_card_ttl', 'training_card_json'.
    """
    from dynamat.models.calibration_io.ttl_writer import CalibrationTTLWriter
    from dynamat.models.calibration_io.json_writer import TrainingCardWriter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()

    material_name = dataset.material_name.replace(" ", "_")
    activity_id = f"JCFit_{material_name}"
    card_id = f"JCCard_{material_name}_fit"

    # --- Activity TTL ---
    activity_data = {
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
        "jc_params": fit_result.params,
        "standard_errors": uncertainty_result.standard_errors,
        "applicability": _build_applicability(dataset),
        "dqv_metrics": diagnostics_result.dqv_metrics,
        "identifiability_flag_m": uncertainty_result.identifiability_flag_m,
    }

    card_path = output_dir / "parameter_card.ttl"
    ttl_writer.write_parameter_card(card_data, card_path)

    # --- JSON Training Card ---
    bounds_dict = {
        p: (getattr(dataset.jc_bounds, p)[0], getattr(dataset.jc_bounds, p)[1])
        for p in PARAM_NAMES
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
                "strain_rate_mean": float(np.mean(np.abs(t.strain_rate))),
            }
            for t in dataset.tests
        ],
        "bounds": bounds_dict,
        "bounds_source": dataset.jc_bounds.source_uri,
        "bounds_level": dataset.jc_bounds.level,
        "optimizer": {
            "type": "scipy.optimize.least_squares",
            "method": "trf",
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

    logger.info(f"JC_fit outputs written to {output_dir}")
    return paths


def _build_applicability(dataset) -> list:
    """Build applicability conditions from dataset ranges.

    Uses full HTTP URIs because CalibrationTTLWriter._uri() only resolves
    dyn: and http:// prefixes — prefixed forms like qkdv: would be misresolved.
    """
    conditions = []

    if hasattr(dataset, "strain_range"):
        conditions.append({
            "quantity_kind": "http://qudt.org/vocab/quantitykind/DimensionlessRatio",
            "lower": dataset.strain_range[0],
            "upper": dataset.strain_range[1],
            "unit": "http://qudt.org/vocab/unit/UNITLESS",
        })

    if hasattr(dataset, "strain_rate_range"):
        conditions.append({
            "quantity_kind": "http://qudt.org/vocab/quantitykind/StrainRate",
            "lower": dataset.strain_rate_range[0],
            "upper": dataset.strain_rate_range[1],
            "unit": "http://qudt.org/vocab/unit/PER-SEC",
        })

    if hasattr(dataset, "T_star_range"):
        conditions.append({
            "quantity_kind": "http://qudt.org/vocab/quantitykind/DimensionlessRatio",
            "lower": dataset.T_star_range[0],
            "upper": dataset.T_star_range[1],
            "unit": "http://qudt.org/vocab/unit/UNITLESS",
        })

    return conditions


def _build_analysis_files(activity_id: str, output_dir: Path) -> list:
    """Build analysis file references."""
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
