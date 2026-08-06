"""CSV-based training logger for the strength-model PINN trainer.

Role
----
Captures per-epoch training metrics, periodic gradient diagnostics
(aggregate + per-layer), and periodic network-health snapshots to
four flat CSV files in the trainer's output directory.  No torch
dependency — the trainer extracts plain Python floats / ints from
the model state and hands them to this logger as dicts.

The five model-branch metric columns are **model-keyed** on disk:
the trainer emits model-agnostic dict keys (``RMSE_MODEL``,
``lambda_model_direct``, ``L_model_direct_{raw,norm}``,
``EMA_model_direct``) and this logger renames them per the active
model's abbreviation when writing the CSV header + rows — ``RMSE_JC``
/ ``RMSE_ZA``, ``lambda_jc_direct`` / ``lambda_za_direct``, etc.  A
Johnson-Cook run and a Zerilli-Armstrong run therefore produce
sibling columns that don't collide when their epoch logs are
compared side by side, mirroring the model-keyed predicted-stress
column (``sigma_jc`` / ``sigma_za``).  In-memory consumers
(``trainer._history``, the assessor) keep the agnostic keys.

The logger is fail-soft on missing keys: ``DictWriter`` writes empty
strings when a metric isn't present in the dict (used for per-loss
diagnostic gradients that only fire on convergence-check epochs).
Per-layer gradient norms and network-health rows use long format —
one row per ``(epoch, layer)`` — so they scale to any
``branch_dims`` / ``coupling_dims`` shape without column-schema
drift.

Ontology Terms
--------------
None — the CSV files are downstream artifacts referenced by
:class:`dyn:AnalysisFile` instances written by
:mod:`dynamat.models.calibration.io.ttl_writer` only by relative path.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — sole consumer;
  instantiates one ``TrainingLogger`` per training run inside
  ``PINNTrainer.__init__``.
- :mod:`dynamat.models.calibration.io.ttl_writer` — references the produced
  CSV files via ``dyn:hasFilePath`` triples on
  :class:`dyn:AnalysisFile` individuals.

Public API
----------
- :class:`TrainingLogger`

Notes
-----
Four class constants define the CSV schemas: ``EPOCH_COLS``,
``GRAD_COLS``, ``PER_LAYER_GRAD_COLS``, ``HEALTH_COLS``.

``EPOCH_COLS`` covers every metric the trainer emits, including the
Phase-2-onward off-trajectory and soft-wall terms
(``lambda_phys_off`` / ``lambda_bound`` / ``EMA_phys_off`` /
``EMA_bound`` / ``L_phys_off_*`` / ``L_bound_*`` / ``RMSE_PHYS_OFF``).
Phase 1 rows carry ``0.0`` for those columns because the trainer
initialises the corresponding loss tensors to zero before the lambda
ramps activate; the canonical signal for "which phase produced this
row" is the ``phase`` column itself, not the presence/absence of a
column.  Consumers that want to restrict to Phase 2+ rows should
filter on ``phase >= 2`` rather than treating zero loss values as
missing.

``GRAD_COLS`` is wide format and aggregate-only (network-wide grad
norms + per-loss diagnostics).  Per-layer gradient norms live in
``per_layer_gradient_norms.csv`` (long format,
``PER_LAYER_GRAD_COLS``), one row per Linear layer per log-epoch
with explicit ``sub_network`` + ``layer`` labels.  Same shape as
``network_health.csv`` (``HEALTH_COLS``).
"""

import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


#: Model-agnostic dict keys the trainer emits for the five model-branch
#: metrics.  Renamed to model-keyed CSV columns by :func:`_model_keyed`
#: (e.g. ``RMSE_MODEL`` → ``RMSE_JC`` / ``RMSE_ZA``).  Every other epoch
#: column keeps its name verbatim.
_MODEL_BRANCH_CANONICAL = (
    "lambda_model_direct",
    "L_model_direct_raw",
    "RMSE_MODEL",
    "EMA_model_direct",
    "L_model_direct_norm",
)


def _model_keyed(canonical: str, abbrev: str) -> str:
    """Model-keyed CSV column name for a canonical model-branch metric.

    ``RMSE_MODEL`` → ``RMSE_JC`` / ``RMSE_ZA`` (upper-cased abbrev);
    ``lambda_model_direct`` → ``lambda_jc_direct`` / ``lambda_za_direct``,
    and likewise for ``L_*_direct_{raw,norm}`` / ``EMA_*_direct``
    (lower-cased abbrev).  Reverts Johnson-Cook columns to their original
    pre-rename names, so historical JC run CSVs are natively in-schema.

    Parameters
    ----------
    canonical : str
        One of :data:`_MODEL_BRANCH_CANONICAL`.
    abbrev : str
        Model abbreviation (``"JC"`` / ``"ZA"``); empty falls back to JC.

    Returns
    -------
    str
        The model-keyed column name.
    """
    a = (abbrev or "JC").lower()
    return {
        "lambda_model_direct": f"lambda_{a}_direct",
        "L_model_direct_raw": f"L_{a}_direct_raw",
        "L_model_direct_norm": f"L_{a}_direct_norm",
        "RMSE_MODEL": f"RMSE_{(abbrev or 'JC').upper()}",
        "EMA_model_direct": f"EMA_{a}_direct",
    }[canonical]


class TrainingLogger:
    """Logs training metrics to CSV files.

    Creates a fixed directory layout under ``output_dir`` on
    construction::

        output_dir/
        ├── logs/
        │   ├── epoch_metrics.csv
        │   ├── gradient_norms.csv
        │   ├── per_layer_gradient_norms.csv
        │   └── network_health.csv
        ├── assessment/
        │   └── residuals/
        └── surfaces/

    The four CSV files in ``logs/`` are opened on ``__init__`` and
    held open until :meth:`close` is called (typically at the end of
    :meth:`PINNTrainer.train`).  Headers are written immediately.
    Two are wide-format (one row per log-epoch):
    ``epoch_metrics.csv`` (all aggregate per-epoch metrics) and
    ``gradient_norms.csv`` (aggregate gradient diagnostics).  Two are
    long-format (one row per ``(epoch, layer)``):
    ``per_layer_gradient_norms.csv`` (gradient norm per Linear layer,
    labelled by sub-network) and ``network_health.csv`` (activation
    stats + weight norms per layer).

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

    # Canonical (model-agnostic) prefix columns — loss / LR / EMA — shared
    # by every model.  The five model-branch entries (``RMSE_MODEL`` etc.)
    # are renamed to model-keyed columns (``RMSE_JC`` / ``RMSE_ZA`` …) by
    # :meth:`_epoch_prefix_cols` driven by the model abbreviation.  The
    # per-parameter (``A``, ``B``, … or ``C1``, ``C2``, …) and ``delta_i``
    # columns + the ``converged`` flag are appended per-model in __init__,
    # driven by the trainer's ``param_names`` (5 for Johnson-Cook, 6 for
    # ZA-FCC, 7 for ZA-BCC).
    _EPOCH_PREFIX_COLS = [
        "epoch", "phase", "lr",
        "lambda_data", "lambda_phys", "lambda_model_direct",
        "lambda_phys_off", "lambda_bound",
        "L_data_raw", "L_phys_raw", "L_model_direct_raw",
        "L_phys_off_raw", "L_bound_raw",
        "RMSE_NN", "RMSE_PHYS", "RMSE_MODEL", "RMSE_PHYS_OFF",
        "EMA_data", "EMA_phys", "EMA_model_direct",
        "EMA_phys_off", "EMA_bound",
        "L_data_norm", "L_phys_norm", "L_model_direct_norm",
        "L_phys_off_norm", "L_bound_norm",
        "L_total",
    ]

    #: Johnson-Cook default epoch columns (back-compat for consumers that
    #: read the class constant directly).  Model-keyed to JC — i.e. the
    #: original pre-rename column names (``RMSE_JC`` …).
    EPOCH_COLS = (
        [_model_keyed(c, "JC") if c in _MODEL_BRANCH_CANONICAL else c
         for c in _EPOCH_PREFIX_COLS]
        + ["A", "B", "n", "C", "m"]
        + [f"delta_{i}" for i in range(5)]
        + ["converged"]
    )

    @classmethod
    def _epoch_prefix_cols(cls, abbrev: str) -> list[str]:
        """Prefix columns with the five model-branch entries model-keyed."""
        return [
            _model_keyed(c, abbrev) if c in _MODEL_BRANCH_CANONICAL else c
            for c in cls._EPOCH_PREFIX_COLS
        ]

    @classmethod
    def epoch_columns(
        cls, param_names: tuple[str, ...], abbrev: str = "JC",
    ) -> list[str]:
        """Epoch-CSV columns for a model with these ``param_names``.

        The five model-branch columns are keyed to ``abbrev`` (``"JC"`` /
        ``"ZA"``); the default preserves the legacy Johnson-Cook schema.
        """
        return (
            cls._epoch_prefix_cols(abbrev)
            + list(param_names)
            + [f"delta_{i}" for i in range(len(param_names))]
            + ["converged"]
        )

    GRAD_COLS = [
        "epoch",
        "grad_phi_total", "grad_delta_total",
        "grad_L_data_phi", "grad_L_phys_phi",
        "grad_L_phys_delta",
    ]

    PER_LAYER_GRAD_COLS = [
        "epoch", "sub_network", "layer", "grad_norm",
    ]

    HEALTH_COLS = [
        "epoch", "layer",
        "act_mean", "act_std", "frac_saturated",
        "weight_norm", "weight_update_ratio",
    ]

    def __init__(
        self,
        output_dir: Path,
        param_names: tuple[str, ...] = ("A", "B", "n", "C", "m"),
        model_abbrev: str = "JC",
    ):
        self.output_dir = Path(output_dir)
        self.logs_dir = self.output_dir / "logs"
        self.assessment_dir = self.output_dir / "assessment"
        self.residuals_dir = self.assessment_dir / "residuals"
        self.surfaces_dir = self.output_dir / "surfaces"

        # Per-model epoch columns (Johnson-Cook default; the trainer passes
        # the resolved model's param_names + abbrev for Zerilli-Armstrong).
        self.model_abbrev = model_abbrev or "JC"
        self.epoch_cols = self.epoch_columns(param_names, self.model_abbrev)

        # Reverse map: model-keyed CSV column -> agnostic metric-dict key,
        # so log_epoch() can look up the trainer's agnostic keys while
        # writing model-keyed headers.  Identity for non-model-branch cols.
        self._col_to_metric = {
            _model_keyed(c, self.model_abbrev): c
            for c in _MODEL_BRANCH_CANONICAL
        }

        # Create directories
        for d in [self.logs_dir, self.residuals_dir, self.surfaces_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self._warn_if_clobbering()

        # Open CSV writers
        self._epoch_file = open(self.logs_dir / "epoch_metrics.csv", "w", newline="")
        self._epoch_writer = csv.DictWriter(self._epoch_file, fieldnames=self.epoch_cols)
        self._epoch_writer.writeheader()

        self._grad_file = open(self.logs_dir / "gradient_norms.csv", "w", newline="")
        self._grad_writer = csv.DictWriter(self._grad_file, fieldnames=self.GRAD_COLS)
        self._grad_writer.writeheader()

        self._per_layer_grad_file = open(
            self.logs_dir / "per_layer_gradient_norms.csv", "w", newline="",
        )
        self._per_layer_grad_writer = csv.DictWriter(
            self._per_layer_grad_file, fieldnames=self.PER_LAYER_GRAD_COLS,
        )
        self._per_layer_grad_writer.writeheader()

        self._health_file = open(self.logs_dir / "network_health.csv", "w", newline="")
        self._health_writer = csv.DictWriter(self._health_file, fieldnames=self.HEALTH_COLS)
        self._health_writer.writeheader()

    #: CSVs opened with mode ``"w"`` in :meth:`__init__`, i.e. every file
    #: this logger truncates.  Named here so the pre-open guard and the
    #: open calls cannot drift apart.
    _TRUNCATED_FILES = (
        "epoch_metrics.csv", "gradient_norms.csv",
        "per_layer_gradient_norms.csv", "network_health.csv",
    )

    def _warn_if_clobbering(self) -> None:
        """Log a WARNING naming any populated log this construction destroys.

        The four CSVs are opened ``"w"``, so constructing a logger against
        a directory that already holds a completed run empties them.  That
        is correct for a fresh run and catastrophic for an existing one:
        pointing a continued trainer at its parent's folder cost run
        JCPINN_SS316_005 all four of its logs, recoverable only because the
        data repo keeps them in LFS.

        Deliberately a warning, not a refusal.  A run folder is allocated
        fresh by the wizard, so a populated directory here means a caller
        passed the wrong path — but raising would turn a recoverable
        mistake into a failed training run, and the loss is only of
        diagnostics, never of checkpoints or cards.  The message names the
        file and its row count so the loss is greppable after the fact.

        See Also
        --------
        dynamat.models.calibration.pinn.core.training.PINNTrainer.from_checkpoint
            Takes ``output_dir`` explicitly so a continued run cannot
            land here by default.
        """
        for name in self._TRUNCATED_FILES:
            path = self.logs_dir / name
            try:
                if not path.is_file() or path.stat().st_size == 0:
                    continue
                with path.open("r", newline="", encoding="utf-8") as fh:
                    rows = sum(1 for _ in fh)
            except OSError as e:
                logger.debug("Could not inspect %s before truncating: %s",
                             path, e)
                continue
            if rows > 1:   # header only is nothing to lose
                logger.warning(
                    "TrainingLogger is truncating %s, which already holds "
                    "%d data rows — a completed run's diagnostics are being "
                    "overwritten. Check the caller's output_dir.",
                    path, rows - 1,
                )

    def log_epoch(self, metrics: dict) -> None:
        """Write one row to ``epoch_metrics.csv``.

        Parameters
        ----------
        metrics : dict
            Per-epoch metrics keyed by the trainer's model-agnostic dict
            keys (``RMSE_MODEL`` etc.).  The five model-branch keys are
            resolved to model-keyed columns via :attr:`_col_to_metric`;
            all others map by identity.  Missing keys are written as empty
            strings.

        Notes
        -----
        Trainer keys absent from :attr:`epoch_cols` are silently dropped
        — see the module docstring's schema-drift note.
        """
        row = {
            col: metrics.get(self._col_to_metric.get(col, col), "")
            for col in self.epoch_cols
        }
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
        Per-layer gradient norms are emitted separately to
        ``per_layer_gradient_norms.csv`` via
        :meth:`log_per_layer_grad_norms`.
        """
        row = {k: metrics.get(k, "") for k in self.GRAD_COLS}
        self._grad_writer.writerow(row)

    def log_per_layer_grad_norms(
        self, epoch: int, rows: list[dict[str, str | float]],
    ) -> None:
        """Write one row per Linear layer to ``per_layer_gradient_norms.csv``.

        Long-format companion to :meth:`log_gradients` — each input
        row carries the labels needed to disambiguate which Linear
        produced the gradient (sub-network tag + local position).
        Scales to any network architecture; mirrors the per-layer
        rows already written to ``network_health.csv``.

        Parameters
        ----------
        epoch : int
            Current epoch; prepended to each output row.
        rows : list[dict]
            Long-format rows from
            :func:`_grad_utils.per_layer_grad_norms` — each must have
            keys ``sub_network``, ``layer``, ``grad_norm``.
        """
        for row_data in rows:
            row = {"epoch": epoch}
            for k in ("sub_network", "layer", "grad_norm"):
                row[k] = row_data.get(k, "")
            self._per_layer_grad_writer.writerow(row)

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

    def _all_files(self):
        """Yield every CSV file handle managed by this logger."""
        return (
            self._epoch_file,
            self._grad_file,
            self._per_layer_grad_file,
            self._health_file,
        )

    def flush(self) -> None:
        """Flush all CSV files to disk.

        Called periodically by the trainer (every
        ``cfg.log_interval`` epochs) so progress is visible in
        external CSV-watching tools without waiting for the run to
        finish.  No-op for handles that are already closed.
        """
        for f in self._all_files():
            if not f.closed:
                f.flush()

    def close(self) -> None:
        """Flush and close all CSV files.

        Called once by the trainer at the end of :meth:`train`.
        Idempotent — already-closed handles are skipped.
        """
        for f in self._all_files():
            if not f.closed:
                f.flush()
                f.close()
