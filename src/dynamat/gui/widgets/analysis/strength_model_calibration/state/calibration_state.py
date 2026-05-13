"""Shared state for the JC-PINN Calibration Wizard.

Form-data-only design: metadata stored as property_uri -> value dicts
per ontology class. Only runtime objects (datasets, results) are typed.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..constants import DYN_NS


@dataclass
class CalibrationState:
    """Shared state for the JC-PINN Calibration Wizard.

    Organized by wizard page to match the 4-page workflow
    (DQV setup → dataset exploration → training → evaluation).
    """

    # ==================== PAGE 1: DQV Setup ====================
    # Material + manufacturing filter selections persisted so Back
    # navigation from Page 2 keeps the user's gate configuration.
    material_uri: Optional[str] = None
    material_name: Optional[str] = None
    selected_method_uris: List[str] = field(default_factory=list)

    # DQV gate criteria built from MetricGateWidget + AssessmentGateWidget
    # on Page 1; consumed by the data-loader worker called from Page 2.
    quality_measurement_criteria: Optional[Dict[str, Any]] = None
    quality_assessment_criteria: Optional[Dict[str, Any]] = None
    batch_uris: Optional[List[str]] = None

    # CalibrationConfig form data (4 BNode properties: science-window
    # bounds + FBC sigmoid scalars).  Auto-built via CustomizableFormBuilder
    # on Page 1; consumed by the writer's _write_calibration_config at
    # export time.
    calibration_config_form_data: Optional[Dict[str, Any]] = None

    # ==================== PAGE 2: Dataset Exploration ====================
    # CalibrationDataset from CalibrationExperimentLoader.load(), populated
    # by the data-loader worker after the user clicks Load Data.
    dataset: Optional[Any] = None

    # ==================== PAGE 3: Training Configuration ====================
    method_uri: Optional[str] = None  # full URI: dyn:PINN or dyn:SimplifiedFit

    # Ensemble settings
    ensemble_enabled: bool = False
    ensemble_size: int = 5

    # Per-method form data (separate so switching doesn't lose values)
    pinn_form_data: Optional[Dict[str, Any]] = None
    simplified_form_data: Optional[Dict[str, Any]] = None

    # ==================== Training Results (populated by worker) ====================
    # TrainingConfig (PINN) or JCFitConfig (SimplifiedFit) used for the run
    # (for TTL serialization via the writer's method-dispatch).
    training_config: Optional[Any] = None
    # Single-seed: TrainingResult; Ensemble: EnsembleResult
    training_result: Optional[Any] = None
    assessment: Optional[Dict] = None       # from ModelAssessor.assess()
    uncertainty: Optional[Dict] = None      # from HessianUncertainty.compute()
    output_dir: Optional[Path] = None       # training output directory

    # ==================== PAGE 4: Evaluation & Export ====================
    exported_file_path: Optional[Path] = None

    # ==================== Cumulative SHACL Validation ====================
    page_graphs: Dict[str, Any] = field(default_factory=dict)

    # ==================== Accessor Helpers ====================

    def get_config_value(self, property_name: str) -> Any:
        """Read a value from CalibrationConfig form data.

        Args:
            property_name: Local name without namespace, e.g. 'hasFBCThreshold'

        Returns:
            The value or None if not found.
        """
        if not self.calibration_config_form_data:
            return None
        return self.calibration_config_form_data.get(f"{DYN_NS}{property_name}")

    def get_active_form_data(self) -> Optional[Dict[str, Any]]:
        """Return the form data dict for the currently selected method."""
        from ..constants import METHOD_PINN
        if self.method_uri == METHOD_PINN:
            return self.pinn_form_data
        return self.simplified_form_data

    def has_dataset(self) -> bool:
        """Check if calibration data has been loaded."""
        return self.dataset is not None

    def has_training_result(self) -> bool:
        """Check if training has completed."""
        return self.training_result is not None

    def get_jc_params(self) -> Optional[Dict[str, float]]:
        """Get fitted JC parameters from the training result."""
        if self.training_result is None:
            return None
        # Single seed: TrainingResult has .jc_params
        if hasattr(self.training_result, 'jc_params'):
            return self.training_result.jc_params
        # Ensemble: EnsembleResult has .consensus_params
        if hasattr(self.training_result, 'consensus_params'):
            return self.training_result.consensus_params
        return None

    def get_standard_errors(self) -> Optional[Dict[str, float]]:
        """Get parameter standard errors from uncertainty analysis."""
        if self.uncertainty is None:
            return None
        return self.uncertainty.get('standard_errors')

    def is_ensemble(self) -> bool:
        """Check if result is from an ensemble run."""
        return (self.training_result is not None
                and hasattr(self.training_result, 'consensus_params'))

    def reset_from_training(self) -> None:
        """Clear training results and downstream state."""
        self.training_config = None
        self.training_result = None
        self.assessment = None
        self.uncertainty = None
        self.output_dir = None
        self.exported_file_path = None
        self.page_graphs.pop("results", None)
