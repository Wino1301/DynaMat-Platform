"""Shared state for the JC-PINN Calibration Wizard.

Role
----
Single dataclass passed by the wizard to every page; the pages
mutate it across the 4-page workflow (DQV setup → dataset
exploration → training → evaluation).  Form-data-only design:
ontology-class form bodies live as ``{property_uri: value}`` dicts
keyed by the ontology's prefixed URI strings.  Only runtime
objects (the loaded dataset, the trainer's result, the
assessor's dict) carry typed structure; the rest stays dict-shaped
so adding a property to the ontology automatically extends the
form without a state-class edit.

Ontology Terms
--------------
- :class:`dyn:Material` — URI stored in ``material_uri``.
- :class:`dyn:CalibrationMethod` individuals — ``method_uri``
  carries either ``dyn:PINN`` or ``dyn:SimplifiedFit``.
- :class:`dyn:CalibrationConfig` — form data dict keyed by
  ``dyn:has*`` property URIs (science-window bounds + FBC
  sigmoid scalars).
- :class:`dyn:PINNHyperparameterConfig` /
  :class:`dyn:SimplifiedFitHyperparameterConfig` — per-method
  hyperparameter form data dicts.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.calibration_wizard`
  — owns the state instance and shares it with every page.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
  — consumes state at export time to build writer-input dicts.
- :mod:`dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset`
  — runtime type of ``dataset``.
- :mod:`dynamat.models.JC_PINN` — ``training_result`` is a
  ``TrainingResult`` (single-seed) or ``EnsembleResult`` (ensemble).
- :mod:`dynamat.models.JC_fit` — ``training_config`` may be a
  ``JCFitConfig`` when ``method_uri`` is ``dyn:SimplifiedFit``.

Public API
----------
- :class:`CalibrationState`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import DYN_NS

if TYPE_CHECKING:
    # Runtime objects on the state are typed via TYPE_CHECKING so the
    # state module itself stays importable without torch / scipy /
    # rdflib in the load path.
    from rdflib import Graph

    from dynamat.models.JC_fit.core.fit import FitResult, JCFitConfig
    from dynamat.models.JC_PINN.assessment.model_assessor import AssessmentResult
    from dynamat.models.JC_PINN.assessment.uncertainty import UncertaintyResult
    from dynamat.models.JC_PINN.core.config import TrainingConfig
    from dynamat.models.JC_PINN.core.training import TrainingResult
    from dynamat.models.JC_PINN.ensemble.runner import EnsembleResult
    from dynamat.ontology.query.calibration_experiment_loader import CalibrationDataset


@dataclass
class CalibrationState:
    """Wizard-wide state for the 4-page calibration workflow.

    Attributes
    ----------
    material_uri : str or None
        Full ``dyn:Material`` URI selected on Page 1.
    material_name : str or None
        Human-readable label shown in the combo box; used in
        export-time artefact naming.
    selected_method_uris : list[str]
        Manufacturing-method URIs checked on Page 1; empty means
        "no method filter" (include all batches).
    quality_measurement_criteria : dict or None
        ``{metric_uri: (operator, threshold)}`` from the DQV metric
        gate widget on Page 1.  ``None`` means no metric gates.
    quality_assessment_criteria : dict or None
        ``{annotation_uri: True|False}`` from the assessment-label
        gate widget.  ``None`` means no annotation gates.
    batch_uris : list[str] or None
        Resolved batch URIs from ``selected_method_uris``.  ``None``
        means "all batches for this material".
    calibration_config_form_data : dict or None
        ``dyn:CalibrationConfig`` form body keyed by property URI.
        Populated by the auto-built form on Page 1; consumed by the
        writer's ``_write_calibration_config`` at export.
    dataset : CalibrationDataset or None
        Loaded by Page 2's data-loader worker.
    method_uri : str or None
        ``dyn:PINN`` or ``dyn:SimplifiedFit`` — selected on Page 3.
    ensemble_enabled : bool
        Page 3's ensemble toggle state.
    ensemble_size : int
        Page 3's seed count when ``ensemble_enabled`` is True.
    pinn_form_data : dict or None
        ``dyn:PINNHyperparameterConfig`` form body (33 keys + seed).
    simplified_form_data : dict or None
        ``dyn:SimplifiedFitHyperparameterConfig`` form body (5 keys).
    training_config : TrainingConfig or JCFitConfig or None
        The config dataclass actually used by the training run.
        Type depends on ``method_uri``.
    training_result : TrainingResult or EnsembleResult or FitResult or None
        Output of the run (single-seed vs ensemble vs simplified-fit
        differs).
    assessment : AssessmentResult or None
        ``ModelAssessor.assess()`` output (single-seed PINN).
    uncertainty : UncertaintyResult or None
        ``HessianUncertainty.compute()`` output (single-seed PINN).
    output_dir : Path or None
        Directory the trainer / runner wrote into; copied to the
        user-chosen destination on Export.
    exported_file_path : Path or None
        Set by the export helper after a successful Save.
    page_graphs : dict[str, Graph]
        Cumulative RDF graphs from each page's
        ``_build_graph_from_form_data`` call.  Merged at write time
        by the export-page SHACL gate.
    """

    # ==================== PAGE 1: DQV Setup ====================
    material_uri: str | None = None
    material_name: str | None = None
    selected_method_uris: list[str] = field(default_factory=list)
    quality_measurement_criteria: dict[str, Any] | None = None
    quality_assessment_criteria: dict[str, Any] | None = None
    batch_uris: list[str] | None = None
    calibration_config_form_data: dict[str, Any] | None = None

    # ==================== PAGE 2: Dataset Exploration ====================
    dataset: "CalibrationDataset | None" = None

    # ==================== PAGE 3: Training Configuration ====================
    method_uri: str | None = None
    ensemble_enabled: bool = False
    ensemble_size: int = 5
    pinn_form_data: dict[str, Any] | None = None
    simplified_form_data: dict[str, Any] | None = None

    # ==================== Training results (populated by worker) ====================
    training_config: "TrainingConfig | JCFitConfig | None" = None
    training_result: "TrainingResult | EnsembleResult | FitResult | None" = None
    assessment: "AssessmentResult | None" = None
    uncertainty: "UncertaintyResult | None" = None
    output_dir: Path | None = None

    # ==================== PAGE 4: Evaluation & Export ====================
    exported_file_path: Path | None = None

    # ==================== Cumulative SHACL validation ====================
    page_graphs: dict[str, "Graph"] = field(default_factory=dict)

    # ==================== Accessor helpers ====================

    def get_config_value(self, property_name: str) -> Any:
        """Read a value from the :class:`dyn:CalibrationConfig` form body.

        Parameters
        ----------
        property_name : str
            Local name without namespace, e.g. ``"hasFBCThreshold"``.

        Returns
        -------
        Any
            The value or ``None`` if the form hasn't been filled or
            the property is absent.
        """
        if not self.calibration_config_form_data:
            return None
        return self.calibration_config_form_data.get(f"{DYN_NS}{property_name}")

    def get_active_form_data(self) -> dict[str, Any] | None:
        """Return the form body for the currently-selected method.

        Returns
        -------
        dict or None
            ``pinn_form_data`` when ``method_uri`` is ``dyn:PINN``,
            ``simplified_form_data`` otherwise.  ``None`` if the
            relevant form hasn't been filled yet.
        """
        from ..constants import METHOD_PINN
        if self.method_uri == METHOD_PINN:
            return self.pinn_form_data
        return self.simplified_form_data

    def has_dataset(self) -> bool:
        """Whether Page 2's data-loader has produced a dataset."""
        return self.dataset is not None

    def has_training_result(self) -> bool:
        """Whether Page 3's training worker has produced a result."""
        return self.training_result is not None

    def get_jc_params(self) -> dict[str, float] | None:
        """Fitted JC parameter dict, regardless of single-seed vs ensemble.

        Returns
        -------
        dict[str, float] or None
            Single-seed: ``TrainingResult.jc_params`` /
            ``FitResult.params``.
            Ensemble: ``EnsembleResult.consensus_params``.
            ``None`` when no training has run yet.
        """
        if self.training_result is None:
            return None
        # Single seed: TrainingResult.jc_params or FitResult.params
        if hasattr(self.training_result, "jc_params"):
            return self.training_result.jc_params
        if hasattr(self.training_result, "params"):
            return self.training_result.params
        # Ensemble: EnsembleResult.consensus_params
        if hasattr(self.training_result, "consensus_params"):
            return self.training_result.consensus_params
        return None

    def get_standard_errors(self) -> dict[str, float] | None:
        """Parameter SEs from the uncertainty result, or ``None`` if absent."""
        if self.uncertainty is None:
            return None
        if isinstance(self.uncertainty, dict):
            return self.uncertainty.get("standard_errors")
        return getattr(self.uncertainty, "standard_errors", None)

    def is_ensemble(self) -> bool:
        """Whether the training result was produced by the ensemble runner."""
        return (
            self.training_result is not None
            and hasattr(self.training_result, "consensus_params")
        )

    def reset_from_training(self) -> None:
        """Clear training results + downstream state so the user can re-train."""
        self.training_config = None
        self.training_result = None
        self.assessment = None
        self.uncertainty = None
        self.output_dir = None
        self.exported_file_path = None
        self.page_graphs.pop("results", None)
