"""CSV-based training logger for JC-PINN.

Role
----
Captures per-epoch training metrics, periodic gradient diagnostics, and
periodic network-health snapshots to three flat CSV files in the
trainer's output directory.  No torch dependency — the trainer
extracts plain Python floats / ints from the model state and hands them
to this logger as dicts.

The logger is fail-soft on missing keys: ``DictWriter`` writes empty
strings when a metric isn't present in the dict (used for per-loss
diagnostic gradients that only fire on convergence-check epochs).

Ontology Terms
--------------
None — the CSV files are downstream artifacts referenced by
:class:`dyn:AnalysisFile` instances written by
:mod:`dynamat.models.JC_PINN.io.ttl_writer` only by relative path.

Related Modules
---------------
- :mod:`dynamat.models.JC_PINN.core.training` — sole consumer;
  instantiates one ``TrainingLogger`` per training run inside
  ``JCPINNTrainer.__init__``.
- :mod:`dynamat.models.JC_PINN.io.ttl_writer` — references the produced
  CSV files via ``dyn:hasFilePath`` triples on
  :class:`dyn:AnalysisFile` individuals.

Public API
----------
- :class:`TrainingLogger`

Notes
-----
The ``EPOCH_COLS`` / ``GRAD_COLS`` / ``HEALTH_COLS`` class constants
define the CSV schema.  The trainer currently emits a few additional
metrics (``lambda_phys_off`` / ``lambda_bound`` / ``EMA_phys_off`` /
``EMA_bound`` / ``L_phys_off_*`` / ``L_bound_*`` / ``RMSE_PHYS_OFF``)
that are NOT in ``EPOCH_COLS`` and therefore get silently dropped by
``DictWriter``.  This is a pre-existing schema drift, not introduced
by the doc pass.  The fix is to extend ``EPOCH_COLS`` to include the
phase-2-onward columns, but doing so is a downstream-consumer change
(any tooling that parses ``epoch_metrics.csv`` would also need to
handle the wider schema).  Flagged here, not fixed in this pass.
"""

import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class TrainingLogger:
    """Logs training metrics to CSV files.

    Creates a fixed directory layout under ``output_dir`` on
    construction::

        output_dir/
        ├── logs/
        │   ├── epoch_metrics.csv
        │   ├── gradient_norms.csv
        │   └── network_health.csv
        ├── assessment/
        │   └── residuals/
        └── surfaces/

    The three CSV files in ``logs/`` are opened on ``__init__`` and
    held open until :meth:`close` is called (typically at the end of
    :meth:`JCPINNTrainer.train`).  Headers are written immediately.

    Parameters
    ----------
    output_dir : pathlib.Path or str
        Root output directory for this training run.

    Attributes
    ----------
    output_dir, logs_dir, assessment_dir, residuals_dir, surfaces_dir : Path
        Resolved subdirectory paths.  Created on construction.

    Notes
    -----
    The ``assessment/`` and ``surfaces/`` subdirectories are not
    populated by the logger itself — they're created here as a
    convenience for the trainer's downstream consumers
    (:class:`ModelAssessor` writes residuals into ``assessment/``,
    :class:`SurfaceGenerator` writes constitutive surfaces into
    ``surfaces/``).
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

    def log_epoch(self, metrics: dict) -> None:
        """Write one row to ``epoch_metrics.csv``.

        Parameters
        ----------
        metrics : dict
            Per-epoch metrics keyed by column name (see ``EPOCH_COLS``).
            Missing keys are written as empty strings.

        Notes
        -----
        Trainer keys absent from ``EPOCH_COLS`` are silently dropped
        — see the module docstring's schema-drift note.
        """
        row = {k: metrics.get(k, "") for k in self.EPOCH_COLS}
        self._epoch_writer.writerow(row)

    def log_gradients(self, metrics: dict) -> None:
        """Write one row to ``gradient_norms.csv``.

        Parameters
        ----------
        metrics : dict
            Gradient-norm metrics keyed by column name (see
            ``GRAD_COLS``).

        Notes
        -----
        Per-loss gradient columns (``grad_L_data_phi`` etc.) are only
        populated on convergence-check epochs by the trainer's
        :meth:`_compute_diagnostic_gradients`; on other epochs those
        keys are absent and ``DictWriter`` writes empty strings.
        """
        row = {k: metrics.get(k, "") for k in self.GRAD_COLS}
        self._grad_writer.writerow(row)

    def log_health(self, rows: dict | list[dict]) -> None:
        """Write one or more rows to ``network_health.csv``.

        Parameters
        ----------
        rows : dict or list[dict]
            Either a single dict (legacy single-row form) or a list
            of per-layer dicts (modern form — one row per Linear
            layer in the network).
        """
        if isinstance(rows, dict):
            rows = [rows]
        for row_data in rows:
            row = {k: row_data.get(k, "") for k in self.HEALTH_COLS}
            self._health_writer.writerow(row)

    def flush(self) -> None:
        """Flush all CSV files to disk.

        Called periodically by the trainer (every
        ``cfg.log_interval`` epochs) so progress is visible in
        external CSV-watching tools without waiting for the run to
        finish.
        """
        for f in [self._epoch_file, self._grad_file, self._health_file]:
            f.flush()

    def close(self) -> None:
        """Flush and close all CSV files.

        Called once by the trainer at the end of :meth:`train`.  Safe
        to call multiple times; subsequent flushes/writes on the
        closed handles will raise.
        """
        for f in [self._epoch_file, self._grad_file, self._health_file]:
            f.flush()
            f.close()
