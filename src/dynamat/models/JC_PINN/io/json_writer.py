"""TrainingCardWriter: writes training_card.json with full reproducibility info."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class TrainingCardWriter:
    """Write a machine-readable training card as JSON.

    Contains: material, tests, bounds, architecture, curriculum,
    optimizer, fitted_params (with SE), covariance, correlation,
    convergence info.
    """

    def write(
        self,
        data: Dict[str, Any],
        path: Path,
    ) -> Path:
        """Write training_card.json.

        Args:
            data: Dict with keys:
                - material_uri, material_name
                - tests: list[dict] with {test_id, specimen_id, n_points, strain_rate_mean}
                - bounds: dict with {A, B, n, C, m} each (min, max)
                - bounds_source, bounds_level
                - architecture: dict
                - curriculum: dict
                - optimizer: dict
                - jc_params: dict {A, B, n, C, m}
                - standard_errors: dict {A, B, n, C, m}
                - sigmoid_values: dict {A, B, n, C, m}
                - covariance_matrix: 5×5 list/array
                - correlation_matrix: 5×5 list/array
                - convergence: dict with {converged, epoch, criteria}
                - seed: int
                - timestamp: str
                - identifiability_flag_m: str
                - assessment_summary: dict
            path: Output JSON file path.
        """
        # Convert numpy arrays to lists
        card = self._sanitize(data)

        card.setdefault("timestamp", datetime.now().isoformat())
        card.setdefault("generator", "JC-PINN v1.0 (DynaMat Platform)")

        with open(path, "w") as f:
            json.dump(card, f, indent=2, default=self._json_default)

        logger.info(f"Wrote training card JSON: {path}")
        return path

    @staticmethod
    def _json_default(obj):
        """Handle non-serializable types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "__dict__"):
            return str(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    def _sanitize(self, data: Dict) -> Dict:
        """Deep-convert numpy types to Python natives."""
        out = {}
        for k, v in data.items():
            if isinstance(v, dict):
                out[k] = self._sanitize(v)
            elif isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif isinstance(v, (np.integer, np.int64, np.int32)):
                out[k] = int(v)
            elif isinstance(v, (np.floating, np.float64, np.float32)):
                out[k] = float(v)
            elif isinstance(v, list):
                out[k] = [self._sanitize(i) if isinstance(i, dict) else
                          i.tolist() if isinstance(i, np.ndarray) else
                          int(i) if isinstance(i, np.integer) else
                          float(i) if isinstance(i, np.floating) else i
                          for i in v]
            elif isinstance(v, Path):
                out[k] = str(v)
            else:
                out[k] = v
        return out
