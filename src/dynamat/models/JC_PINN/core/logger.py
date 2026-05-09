"""CSV-based training logger for JC-PINN."""

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class TrainingLogger:
    """Logs training metrics to CSV files.

    Creates directory structure::

        output_dir/
        ├── logs/
        │   ├── epoch_metrics.csv
        │   ├── gradient_norms.csv
        │   └── network_health.csv
        ├── assessment/
        │   └── residuals/
        └── surfaces/
    """

    EPOCH_COLS = [
        "epoch", "phase", "lr",
        "lambda_data", "lambda_phys", "lambda_jc_direct",
        "L_data_raw", "L_phys_raw", "L_jc_direct_raw",
        "RMSE_NN", "RMSE_PHYS", "RMSE_JC",
        "EMA_data", "EMA_phys", "EMA_jc_direct",
        "L_data_norm", "L_phys_norm", "L_jc_direct_norm",
        "L_total",
        "A", "B", "n", "C", "m",
        "delta_0", "delta_1", "delta_2", "delta_3", "delta_4",
        "converged",
    ]

    GRAD_COLS = [
        "epoch",
        "grad_phi_total", "grad_delta_total",
        "grad_L_data_phi", "grad_L_phys_phi",
        "grad_L_phys_delta",
        "grad_W1", "grad_W2", "grad_W3", "grad_Wout",
    ]

    HEALTH_COLS = [
        "epoch", "layer",
        "act_mean", "act_std", "frac_saturated",
        "weight_norm", "weight_update_ratio",
    ]

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.logs_dir = self.output_dir / "logs"
        self.assessment_dir = self.output_dir / "assessment"
        self.residuals_dir = self.assessment_dir / "residuals"
        self.surfaces_dir = self.output_dir / "surfaces"

        # Create directories
        for d in [self.logs_dir, self.residuals_dir, self.surfaces_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Open CSV writers
        self._epoch_file = open(self.logs_dir / "epoch_metrics.csv", "w", newline="")
        self._epoch_writer = csv.DictWriter(self._epoch_file, fieldnames=self.EPOCH_COLS)
        self._epoch_writer.writeheader()

        self._grad_file = open(self.logs_dir / "gradient_norms.csv", "w", newline="")
        self._grad_writer = csv.DictWriter(self._grad_file, fieldnames=self.GRAD_COLS)
        self._grad_writer.writeheader()

        self._health_file = open(self.logs_dir / "network_health.csv", "w", newline="")
        self._health_writer = csv.DictWriter(self._health_file, fieldnames=self.HEALTH_COLS)
        self._health_writer.writeheader()

    def log_epoch(self, metrics: Dict):
        """Write one row to epoch_metrics.csv."""
        row = {k: metrics.get(k, "") for k in self.EPOCH_COLS}
        self._epoch_writer.writerow(row)

    def log_gradients(self, metrics: Dict):
        """Write one row to gradient_norms.csv.

        Per-loss gradient columns (grad_L_data_phi, etc.) are only populated
        at diagnostic epochs; DictWriter writes empty strings for missing keys.
        """
        row = {k: metrics.get(k, "") for k in self.GRAD_COLS}
        self._grad_writer.writerow(row)

    def log_health(self, rows: Union[Dict, List[Dict]]):
        """Write one or more rows to network_health.csv.

        Args:
            rows: A single dict (legacy) or list of dicts (one per layer).
        """
        if isinstance(rows, dict):
            rows = [rows]
        for row_data in rows:
            row = {k: row_data.get(k, "") for k in self.HEALTH_COLS}
            self._health_writer.writerow(row)

    def flush(self):
        """Flush all CSV files to disk."""
        for f in [self._epoch_file, self._grad_file, self._health_file]:
            f.flush()

    def close(self):
        """Flush and close all CSV files."""
        for f in [self._epoch_file, self._grad_file, self._health_file]:
            f.flush()
            f.close()
