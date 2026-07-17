"""Ensemble analysis: N-seed orchestration + aggregation for the PINN.

Role
----
Orchestrates N-seed PINN training and aggregates the per-seed
results into ensemble-level consensus parameters with quality
metrics.  Supports two modes:

- **Ensemble** (default) — same :class:`TrainingConfig` per seed,
  varying the random seed only.  Quantifies optimizer / init
  epistemic uncertainty.  Produces median ± IQR per JC parameter
  and three DQV metrics (param spread, surface uncertainty,
  adequacy concordance).
- **Sweep** — vary :class:`TrainingConfig` per run via
  ``config_overrides`` (a list of dicts applied via
  :func:`dataclasses.replace`).  Useful for hyperparameter
  comparison; ``EnsembleRunner.print_comparison`` formats the
  results.

Per-seed pipeline (inside :meth:`_run_single_seed`):

1. Train via :class:`PINNTrainer`.
2. Assess fit quality + JC adequacy via :class:`ModelAssessor`.
3. Compute Hessian SE via :class:`HessianUncertainty`.
4. Generate constitutive surface CSVs via :class:`SurfaceGenerator`.
5. Write per-seed activity TTL + parameter card TTL +
   training_card.json.

Ensemble-level outputs after all seeds complete:

- ``ensemble_summary/param_spread.csv``
- ``ensemble_summary/surface_uncertainty.csv``
- ``ensemble_summary/adequacy_concordance.csv``
- ``calibration_activity.ttl`` (ensemble activity, root)
- ``parameter_card.ttl`` (ensemble parameter card, root — symmetric
  with the single-seed layout so the same loader path
  ``<dir>/parameter_card.ttl`` works for both flavours)
- ``training_card.json`` (ensemble JSON summary)

Cancellation / progress: :class:`EnsembleRunner` accepts a
``stop_event: threading.Event`` and an
``on_seed_start: Callable[[int, int, Path], None]`` callback for
GUI integration.  The ``stop_event`` is checked before each seed
*and* propagated into each per-seed :class:`PINNTrainer` for
between-epoch cancellation; the callback receives the 1-based
seed index, total seed count, and the live ``epoch_metrics.csv``
path so the GUI can poll training progress.

Ontology Terms
--------------
Outputs flow through :mod:`dynamat.models.calibration.io.ttl_writer`
and :mod:`dynamat.models.calibration.io.ensemble_writer`; see those
modules' docstrings for the URI inventory (``dyn:JCCalibrationActivity``,
``dyn:EnsembleCalibrationActivity``, ``dyn:JCParameterCard``,
``dyn:EnsembleParameterCard``, ``dyn:ParamSpreadMetric``,
``dyn:SurfaceUncertaintyMetric``, ``dyn:AdequacyConcordanceMetric``,
+ the QV BNodes for each JC parameter).

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — :class:`PINNTrainer`.
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor`
- :mod:`dynamat.models.calibration.pinn.assessment.uncertainty`
- :mod:`dynamat.models.calibration.pinn.assessment.surfaces`
- :mod:`dynamat.models.calibration.io.ttl_writer` /
  :mod:`dynamat.models.calibration.io.ensemble_writer` /
  :mod:`dynamat.models.calibration.io.json_writer`
- :mod:`dynamat.models.calibration.pinn.ensemble._aggregation` —
  :func:`aggregate_params` shared helper.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker`
  — GUI worker that drives the runner in a background thread.

Public API
----------
- :class:`EnsembleConfig`
- :class:`EnsembleRunner`
- :class:`EnsembleResult`
- :class:`SeedResult`
"""

import csv
import logging
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dynamat.ontology.core.namespace_manager import NamespaceManager

from ..core.config import TrainingConfig
from ._aggregation import aggregate_params

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.assessment import (
        AssessmentResult, UncertaintyResult,
    )
    from dynamat.models.calibration.pinn.core.training import TrainingResult
    from dynamat.ontology import OntologyManager
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)

# Upper bound for random seed generation.  2**31 - 1 keeps seeds
# within signed 32-bit int range, which both PyTorch and NumPy
# RNG seeders accept without warning across platforms.
_SEED_MAX: int = 2**31 - 1


def _generate_random_seeds(n: int) -> list[int]:
    """Return ``n`` cryptographically-random seeds in ``[0, 2**31)``.

    Uses :mod:`secrets` (not :mod:`random`) so successive ensemble
    runs in the same Python session get independent seed sets even
    when nothing has reseeded the default RNG.  Each call produces a
    fresh list — the caller is expected to log / persist the seeds
    if reproducibility of a specific ensemble is needed (the per-seed
    parameter card's ``dyn:hasSeed`` records each one).
    """
    return [secrets.randbelow(_SEED_MAX) for _ in range(n)]

# Concordance threshold for "adequate" rho_r — used by
# ``EnsembleRunner._compute_adequacy_concordance``.  A test's median
# |rho_r| below this value is treated as JC-adequate (residual lag-1
# autocorrelation small enough that the JC form captures the NN
# surface well).  0.3 is the conventional cutoff used in the
# calibration audit notes.
ADEQUACY_RHO_R_THRESHOLD: float = 0.3

# Per-seed DQV metric mapping — mirrors
# `_derive_dqv_metrics` in the wizard's `calibration_writer.py` and
# `calibration.fit.assessment.diagnostics._DQV_METRIC_MAP`.  Inlined (rather
# than imported from the GUI layer) to keep the ensemble runner
# free of GUI dependencies.  Keys reference the assessment summary
# field; values are the DQV metric URI emitted on the per-seed
# JCParameterCard so each card satisfies the
# JCParameterCardShape minCount-1 constraint on
# `dqv:hasQualityMeasurement`.
_PER_SEED_DQV_METRIC_MAP: tuple[tuple[str, str], ...] = (
    ("RMSE_median",          "dyn:RMSEMetric"),
    ("NRMSE_median",         "dyn:NRMSEMetric"),
    ("CCC_median",           "dyn:CCCMetric"),
    ("mean_bias_median",     "dyn:MeanBiasMetric"),
    ("max_abs_error_median", "dyn:MaxAbsErrorMetric"),
    ("rho_e_median",         "dyn:ResidualAutocorrDataMetric"),
)


def _seed_dqv_metrics(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Reshape a seed's assessment summary into a DQV metric list.

    See :data:`_PER_SEED_DQV_METRIC_MAP` for the field → URI mapping.
    Skips keys whose summary value is ``None`` so a partial summary
    doesn't crash TTL emission.
    """
    out: list[dict[str, Any]] = []
    for key, uri in _PER_SEED_DQV_METRIC_MAP:
        val = summary.get(key)
        if val is not None:
            out.append({"metric_uri": uri, "value": val})
    return out


# Ensemble-level DQV metric URIs — the three dqv:Metric individuals
# declared in `jc_calibration_individuals.ttl` and emitted on the
# EnsembleParameterCard by `_write_ensemble_ttl`.  Keys are the
# corresponding :class:`EnsembleResult` field names.  Run-folder
# reloading (`gui...state._run_folder_loader`) looks up these URIs'
# local names in the reloaded card, so writer and loader share this
# single source of truth and cannot drift apart.
ENSEMBLE_DQV_METRIC_URIS: dict[str, str] = {
    "param_spread": "dyn:ParamSpreadMetric",
    "surface_uncertainty": "dyn:SurfaceUncertaintyMetric",
    "adequacy_concordance": "dyn:AdequacyConcordanceMetric",
}


def _seed_analysis_files(
    activity_id: str, seed_dir: Path,
) -> list[dict[str, str]]:
    """Per-seed activity AnalysisFile entries — one per concrete file.

    Mirrors the per-file enumeration shape in
    :func:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer._build_analysis_files`
    so per-seed TTL files match the single-seed layout after the
    finalize-time copy into ``single_seed/<run_name>/``.  Lists
    every concrete file (no folder pointers, no self-reference back
    to the seed's own activity TTL) so the writer's
    ``_DEFAULT_VIS_BY_EXT`` table can pick the most precise
    ``gui:VisualizationType`` per file.

    Categories:

    1. Top-level deliverables: parameter card TTL, training card
       JSON, any ``*.pt`` checkpoint at the seed-dir root.  The
       seed's own activity TTL is intentionally **not** listed
       (self-reference dropped).
    2. Sub-folder contents: every file inside ``logs/``,
       ``assessment/``, ``surfaces/`` (one level deep).

    Paths are bare (no run-name prefix) — the finalize step
    renames top-level files to ``<seed_run_name>_<...>`` once the
    slot is allocated.

    ``mat224/`` is intentionally omitted from per-seed entries —
    MAT_224 export is an aggregate output that lands under the
    ensemble folder, not each seed.
    """
    files: list[dict[str, str]] = [
        {
            "uri":   f"{activity_id}_ParameterCard",
            "label": "Parameter card (TTL)",
            "path":  "parameter_card.ttl",
        },
        {
            "uri":   f"{activity_id}_TrainingCard",
            "label": "Training card (JSON)",
            "path":  "training_card.json",
        },
    ]
    # Top-level checkpoints (scan; trainer's snapshot set varies).
    if seed_dir.exists():
        for ckpt in sorted(seed_dir.glob("*.pt")):
            files.append({
                "uri":   f"{activity_id}_{NamespaceManager.uri_slug(ckpt.stem)}",
                "label": f"Checkpoint: {ckpt.stem}",
                "path":  ckpt.name,
            })

    # Sub-folder contents — one entry per concrete file.
    sub_folder_specs = (
        ("logs",       "Log"),
        ("assessment", "Assess"),
        ("surfaces",   "Surface"),
    )
    if seed_dir.exists():
        for folder_name, uri_kind in sub_folder_specs:
            folder = seed_dir / folder_name
            if not folder.exists():
                continue
            for entry in sorted(folder.iterdir()):
                if not entry.is_file():
                    continue
                files.append({
                    "uri":   f"{activity_id}_{uri_kind}_{NamespaceManager.uri_slug(entry.stem)}",
                    "label": f"{folder_name}/{entry.name}",
                    "path":  f"{folder_name}/{entry.name}",
                })
    return files


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class EnsembleConfig:
    """Configuration for ensemble analysis or hyperparameter comparison.

    Two operating modes selected by which optional fields are set:

    - **Ensemble** (default) — same ``training_config`` per run,
      varying the random seed only.  Set ``n_seeds`` and ``seeds``.
    - **Sweep** — vary ``training_config`` per run via
      ``config_overrides`` (each dict applied on top of
      ``training_config`` via :func:`dataclasses.replace`).
      ``n_seeds`` is inferred from ``len(config_overrides)``.

    Attributes
    ----------
    n_seeds : int, default 5
        Number of seeds / runs.  In sweep mode this is overwritten
        by ``__post_init__`` to ``len(config_overrides)``.
    seeds : list[int] or None, default None
        Per-run reproducibility seeds.  When ``None``,
        :func:`_generate_random_seeds` fills in ``n_seeds`` fresh
        :mod:`secrets`-sourced integers in ``[0, 2**31)``.  Each
        seed lands on the corresponding per-seed parameter card
        (``dyn:hasSeed``) and in the JSON training card, so a
        completed run can still be reproduced bit-for-bit; the
        intent of the default is to keep two consecutive ensemble
        runs from collapsing onto the same JC parameter vector.
    training_config : TrainingConfig or None, default None
        Base :class:`TrainingConfig`.  When ``None``,
        ``__post_init__`` instantiates ``TrainingConfig()`` with
        default values.  In sweep mode this is the base each
        override is layered onto.
    config_overrides : list[dict[str, Any]] or None, default None
        Sweep-mode per-run overrides.  Each dict is applied via
        :func:`dataclasses.replace(training_config, **override)`.
        When ``None``, ensemble mode is used.
    labels : list[str] or None, default None
        Human-readable run labels (used for per-seed output
        directory names and the comparison table).  When ``None``,
        ``__post_init__`` generates ``"seed_NN"`` in ensemble mode
        or ``"run_NN"`` in sweep mode.
    """

    n_seeds: int = 5
    seeds: list[int] | None = None
    training_config: TrainingConfig | None = None
    config_overrides: list[dict[str, Any]] | None = None
    labels: list[str] | None = None

    def __post_init__(self) -> None:
        if self.config_overrides:
            self.n_seeds = len(self.config_overrides)
        if self.seeds is None:
            self.seeds = _generate_random_seeds(self.n_seeds)
        if self.training_config is None:
            self.training_config = TrainingConfig()
        if self.labels is None:
            if self.config_overrides:
                self.labels = [f"run_{i + 1:02d}" for i in range(self.n_seeds)]
            else:
                self.labels = [f"seed_{i + 1:02d}" for i in range(self.n_seeds)]


@dataclass
class SeedResult:
    """Result from a single seed run.

    Attributes
    ----------
    seed : int
        Per-seed reproducibility seed (also passed to
        ``PINNTrainer``).
    seed_index : int
        1-based index of this seed within the ensemble.
    label : str
        Human-readable run label (``"seed_01"`` style or per
        ``EnsembleConfig.labels``).
    training_result : TrainingResult
        Output of :meth:`PINNTrainer.train` — trained network +
        JC layer + convergence metadata.
    assessment : AssessmentResult
        Output of :meth:`ModelAssessor.assess` — per-test fit-quality
        + JC adequacy + aggregate summary.
    uncertainty : UncertaintyResult
        Output of :meth:`HessianUncertainty.compute` — SE +
        covariance/correlation matrices + identifiability flag.
    output_dir : Path
        Per-seed output directory; contains ``logs/``,
        ``assessment/``, ``surfaces/`` plus the seed's TTL + JSON.
    activity_id : str
        Per-seed calibration-activity URI fragment
        (``"CALIB_{material}_s{index}"``).
    card_id : str
        Per-seed parameter-card URI fragment
        (``"PARAM_{material}_s{index}"``).
    elapsed_seconds : float, default 0.0
        Wall-clock seconds for this seed's full pipeline (train +
        assess + uncertainty + surfaces + TTL/JSON).
    """

    seed: int
    seed_index: int                          # 1-based
    label: str                               # human-readable run label
    training_result: "TrainingResult"
    assessment: "AssessmentResult"
    uncertainty: "UncertaintyResult"
    output_dir: Path
    activity_id: str                         # "CALIB_{material}_s{index}"
    card_id: str                             # "PARAM_{material}_s{index}"
    elapsed_seconds: float = 0.0


@dataclass
class EnsembleResult:
    """Aggregated result from all seed runs.

    Attributes
    ----------
    seed_results : list[SeedResult]
        Per-seed result dataclasses for every seed that completed
        successfully (failed seeds don't appear here — they're
        logged via the ``failed_seeds`` channel inside
        :meth:`EnsembleRunner._run_sequential`).
    consensus_params : dict[str, float]
        Per-parameter median across seeds, keys ``A`` / ``B`` /
        ``n`` / ``C`` / ``m``.  Produced by
        :func:`_aggregation.aggregate_params`.
    consensus_se : dict[str, float]
        Hessian SE for each JC parameter from the **median seed
        only** (not averaged across seeds — see README).
    param_iqr : dict[str, float]
        Per-parameter inter-quartile range across seeds.
    param_spread : float
        Maximum coefficient of variation across the 5 JC
        parameters (``dyn:ParamSpreadMetric``).
    surface_uncertainty : float
        Median IQR of ``σ̂`` across seeds over a 50×20 ``(ε, ε̇)``
        grid at ``T*=0``, in MPa
        (``dyn:SurfaceUncertaintyMetric``).
    adequacy_concordance : float
        Fraction of seeds whose median per-test ``|ρ_r|`` falls
        below :data:`ADEQUACY_RHO_R_THRESHOLD`
        (``dyn:AdequacyConcordanceMetric``).
    median_seed_index : int
        0-based index of the seed in ``seed_results`` whose JC
        parameter vector has the smallest IQR-weighted L1 distance
        from the per-param median.  Source of ``consensus_se``.
    output_dir : Path
        Root output directory for the ensemble run.
    activity_id : str
        Ensemble activity URI fragment
        (``"ENSEMBLE_{material}"``).
    card_id : str
        Ensemble parameter-card URI fragment
        (``"EPARAMS_{material}"``).
    """

    seed_results: list[SeedResult]
    consensus_params: dict[str, float]     # median {A, B, n, C, m}
    consensus_se: dict[str, float]         # Hessian SE from median seed
    param_iqr: dict[str, float]            # IQR per param
    param_spread: float                     # max CV (ParamSpreadMetric)
    surface_uncertainty: float              # median IQR of sigma_hat (MPa)
    adequacy_concordance: float             # fraction agreeing
    median_seed_index: int                  # 0-based
    output_dir: Path
    activity_id: str
    card_id: str


# ------------------------------------------------------------------
# EnsembleRunner
# ------------------------------------------------------------------

class EnsembleRunner:
    """Orchestrates N-seed ensemble training and aggregation.

    Parameters
    ----------
    dataset : CalibrationDataset
        Output of :class:`CalibrationExperimentLoader`; consumed by
        every per-seed pipeline stage (trainer / assessor /
        uncertainty / surfaces) plus the ensemble aggregation.
    config : EnsembleConfig
        Ensemble configuration — seeds, training-config base, optional
        sweep overrides, labels.
    output_dir : Path or str
        Root directory for the ensemble run; per-seed dirs land
        under ``output_dir / <label>/`` and the ensemble-level
        outputs under ``output_dir / ensemble_summary/``.
    ontology_manager : OntologyManager or None, default None
        Optional :class:`OntologyManager` for TTL writing.  Required
        by the TTL writers (``CalibrationTTLWriter`` +
        ``EnsembleTTLWriter``); if ``None``, TTL emission paths will
        raise downstream.
    device : str, default "cpu"
        Torch device identifier passed through to every per-seed
        trainer + assessor.
    stop_event : threading.Event or None, default None
        Optional cancellation hook.  Polled between seeds in
        :meth:`_run_sequential` and propagated into each per-seed
        :class:`PINNTrainer` for between-epoch cancellation.
    on_seed_start : Callable[[int, int, Path], None] or None, default None
        Optional GUI-progress callback invoked before each seed is
        trained.  Receives ``(seed_index, n_seeds, csv_path)`` where
        ``csv_path`` is the about-to-be-created
        ``logs/epoch_metrics.csv`` for that seed's live CSV-watch.
    """

    def __init__(
        self,
        dataset: "CalibrationDataset",
        config: EnsembleConfig,
        output_dir: Path | str,
        ontology_manager: "OntologyManager | None" = None,
        device: str = "cpu",
        stop_event: threading.Event | None = None,
        on_seed_start: Callable[[int, int, Path], None] | None = None,
        calibration_config: dict[str, Any] | None = None,
        parent_card_uri: str | None = None,
        parent_activity_uri: str | None = None,
        created_by: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.om = ontology_manager
        self.device = device

        # Cancellation + per-seed progress callback (checked between
        # seeds in `_run_sequential` and propagated into each per-seed
        # PINNTrainer for between-epoch cancellation).
        self.stop_event = stop_event
        self.on_seed_start = on_seed_start

        # CalibrationConfig form-data dict (keyed by full property URI)
        # — threaded from the wizard's
        # ``state.calibration_config_form_data`` so each per-seed
        # activity TTL carries the same ``dyn:hasCalibrationConfig``
        # BNode the single-seed path emits.  Required by
        # ``JCCalibrationActivityShape`` (sh:minCount 1).
        self.calibration_config = calibration_config or {}

        # Fork / Continue Training parent URIs — threaded into the
        # ensemble TTL writer so the new activity / card emit
        # ``prov:wasInformedBy`` / ``prov:wasDerivedFrom`` linking back
        # to the run that was forked from.  Caller (wizard's
        # TrainingWorker) gates by ``state.workflow_mode`` so:
        # - Fork: ``parent_card_uri`` set, ``parent_activity_uri`` None.
        # - Continue: both set.
        # - New: both None.
        self.parent_card_uri = parent_card_uri
        self.parent_activity_uri = parent_activity_uri

        # User URI for canonical ``dyn:hasCreatedBy`` /
        # ``dyn:hasModifiedBy`` metadata stamps on the ensemble
        # activity + card TTLs.  Mirrors the specimen form's
        # provenance pattern; ``None`` skips the stamps entirely
        # (same tolerance as the single-seed writer).
        self.created_by = created_by

        # Material name for IDs
        self._mat_name = dataset.material_name.replace(" ", "").replace("-", "")

    def run(self) -> EnsembleResult:
        """Run all seeds sequentially and aggregate.

        Returns
        -------
        EnsembleResult
            Consensus parameters + quality metrics (param_spread,
            surface_uncertainty, adequacy_concordance) +
            median-seed index.

        Raises
        ------
        RuntimeError
            If fewer than 3 seeds succeed.  The ensemble parameter
            card's median ± IQR aggregation is statistically
            meaningless below 3 surviving seeds — better to fail
            loudly than to produce a misleading "ensemble" card from
            1-2 results.
        """
        seed_results, failed_seeds = self._run_sequential()

        if len(seed_results) < 3:
            raise RuntimeError(
                f"Only {len(seed_results)} seeds succeeded "
                f"(minimum 3 required). Failed: {failed_seeds}"
            )

        # Aggregate (grid data flows through the return tuple rather
        # than via instance state — see _aggregate docstring).
        ensemble_result, surface_grid_data = self._aggregate(seed_results)

        # Write ensemble-level outputs
        self._write_ensemble_outputs(ensemble_result, surface_grid_data)

        logger.info(
            "Ensemble complete: %d/%d seeds, "
            "param_spread=%.4f, concordance=%.2f",
            len(seed_results), len(self.config.seeds),
            ensemble_result.param_spread,
            ensemble_result.adequacy_concordance,
        )
        return ensemble_result

    def _run_sequential(
        self,
    ) -> tuple[list[SeedResult], list[tuple[int, str]]]:
        """Run all configurations one at a time.

        Returns
        -------
        tuple[list[SeedResult], list[tuple[int, str]]]
            ``(seed_results, failed_seeds)`` — successful runs and a
            list of ``(seed, error_message)`` tuples for the seeds
            that raised.
        """
        from dataclasses import replace as dc_replace

        seed_results = []
        failed_seeds = []
        n_runs = self.config.n_seeds

        for i, seed in enumerate(self.config.seeds[:n_runs]):
            seed_index = i + 1
            label = self.config.labels[i]

            # Cancellation check before starting each seed
            if self.stop_event is not None and self.stop_event.is_set():
                logger.info(
                    "Ensemble stopped by user before seed %d/%d",
                    seed_index, n_runs,
                )
                break

            # Progress callback (GUI uses this to emit seed_started signal
            # and update its live-CSV-watch path)
            if self.on_seed_start is not None:
                csv_path = self.output_dir / label / "logs" / "epoch_metrics.csv"
                self.on_seed_start(seed_index, n_runs, csv_path)

            # Per-run config override (sweep mode)
            if self.config.config_overrides:
                cfg = dc_replace(self.config.training_config,
                                 **self.config.config_overrides[i])
            else:
                cfg = self.config.training_config

            try:
                result = self._run_single_seed(seed, seed_index, cfg, label)
                seed_results.append(result)
                logger.info(
                    "[%s] (%d/%d, seed=%d) completed (%.0fs): %s",
                    label, seed_index, n_runs, seed,
                    result.elapsed_seconds,
                    ", ".join(
                        f"{p}={v:.4g}"
                        for p, v in result.training_result.jc_params.items()
                    ),
                )
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                logger.exception(
                    "[%s] (%d/%d, seed=%d) failed: %s",
                    label, seed_index, n_runs, seed, e,
                )
                failed_seeds.append((seed, str(e)))

        return seed_results, failed_seeds

    # ------------------------------------------------------------------
    # Single seed
    # ------------------------------------------------------------------

    def _run_single_seed(
        self,
        seed: int,
        seed_index: int,
        training_config: TrainingConfig | None = None,
        label: str | None = None,
    ) -> SeedResult:
        """Train, assess, and write outputs for one run."""
        import torch
        from ..core.training import PINNTrainer
        from ..assessment.model_assessor import ModelAssessor
        from ..assessment.uncertainty import HessianUncertainty
        from ..assessment.surfaces import SurfaceGenerator
        from ...io.ttl_writer import CalibrationTTLWriter
        from ...io.json_writer import TrainingCardWriter

        cfg = training_config or self.config.training_config
        label = label or f"seed_{seed_index:02d}"

        seed_dir = self.output_dir / label
        seed_dir.mkdir(parents=True, exist_ok=True)

        # Placeholder URIs — rewritten to ``<seed_run_name>_*`` at
        # :func:`finalize_calibration_export` time once the destination
        # ``single_seed/`` slot is allocated.  Leading underscore marks
        # the URI as a temp-area placeholder so the finalize-time
        # URI-rewrite pass can target only the placeholders without
        # collateral damage to ontology URIs that happen to share a
        # prefix.
        activity_id = f"_seed_{seed_index}_CalibActivity"
        card_id = f"_seed_{seed_index}_CalibCard"

        t0 = time.time()

        # 1. Train — the resolved model travels on the dataset (JC or a
        # Zerilli-Armstrong variant); every seed trains the same model.
        trainer = PINNTrainer(
            self.dataset, cfg, seed_dir, self.device, seed=seed,
            stop_event=self.stop_event, model=self.dataset.model,
        )
        training_result = trainer.train()

        network = training_result.network
        parameter_layer = training_result.parameter_layer

        # 2. Assess
        assessor = ModelAssessor(
            network, parameter_layer, self.dataset, seed_dir, self.device,
            elastic_modulus=getattr(self.dataset, "elastic_modulus", None),
        )
        assessment = assessor.assess()

        # 3. Uncertainty (profile-likelihood on valid-window data)
        device_t = torch.device(self.device)
        vw_eps = torch.cat([
            torch.tensor(t.strain[t.w_point > 0], dtype=torch.float32, device=device_t)
            for t in self.dataset.tests
        ])
        vw_edot = torch.cat([
            torch.tensor(t.strain_rate[t.w_point > 0], dtype=torch.float32, device=device_t)
            for t in self.dataset.tests
        ])
        vw_Ts = torch.cat([
            torch.tensor(t.T_star[t.w_point > 0], dtype=torch.float32, device=device_t)
            for t in self.dataset.tests
        ])
        vw_stress = torch.cat([
            torch.tensor(t.stress[t.w_point > 0], dtype=torch.float32, device=device_t)
            for t in self.dataset.tests
        ])

        hessian = HessianUncertainty(parameter_layer, device=self.device)
        # Pass cfg.sigmoid_corridor so the prior_dominated diagnostic
        # uses the same band as the trainer's convergence-healthy
        # check (Item 5 of the assessment audit).
        uncertainty = hessian.compute(
            vw_eps, vw_edot, vw_Ts,
            sigma_obs=vw_stress,
            sigmoid_corridor=cfg.sigmoid_corridor,
        )

        # 4. Surfaces — elastic-cap propagation matches the assessor
        # call above, so per-seed CSVs are consistent across the
        # ensemble run.
        surfaces = SurfaceGenerator(
            network, parameter_layer, seed_dir, self.device,
            elastic_modulus=getattr(self.dataset, "elastic_modulus", None),
        )
        surfaces.generate_all(
            eps_range=self.dataset.strain_range,
            edot_range=self.dataset.strain_rate_range,
            Tstar_range=self.dataset.T_star_range,
        )

        # 5. Write seed TTL
        timestamp = datetime.now().isoformat()
        ttl_writer = CalibrationTTLWriter(self.om)

        seed_activity_payload: dict[str, Any] = {
            "activity_id": activity_id,
            "method": "PINN",
            "seed": seed,
            # Resolved model drives the activity RDF class + bounds link.
            "model": getattr(self.dataset, "model", None),
            "material_uri": self.dataset.material_uri,
            "test_uris": [t.test_uri for t in self.dataset.tests],
            "card_uri": f"dyn:{card_id}",
            # CalibrationConfig + HyperparameterConfig BNodes —
            # required by JCCalibrationActivityShape (minCount 1 each).
            # Mirrors the single-seed path in calibration_writer.py.
            "config": self.calibration_config,
            "training_config": cfg,
            "analysis_files": _seed_analysis_files(activity_id, seed_dir),
            "timestamp": timestamp,
        }
        self._attach_entity_metadata(seed_activity_payload, timestamp)
        ttl_writer.write_activity(
            seed_activity_payload, seed_dir / "calibration_activity.ttl",
        )

        seed_card_payload: dict[str, Any] = {
            "card_id": card_id,
            "material_uri": self.dataset.material_uri,
            "activity_uri": f"dyn:{activity_id}",
            "seed": seed,
            "is_active": False,  # seed cards are not active, ensemble card is
            # Resolved model drives the card RDF class + per-parameter predicates.
            "model": getattr(self.dataset, "model", None),
            "jc_params": training_result.jc_params,
            "standard_errors": uncertainty["standard_errors"],
            "edot_ref": self.dataset.edot_ref,
            "applicability": self._build_applicability(),
            # Per-seed DQV — required by JCParameterCardShape
            # (minCount 1 on dqv:hasQualityMeasurement).  Reshapes the
            # assessor's median summary into the same metric URIs the
            # single-seed wizard path emits via _derive_dqv_metrics.
            "dqv_metrics": _seed_dqv_metrics(assessment.get("summary") or {}),
            "identifiability_flags": uncertainty.get("identifiability_flags", {}),
            "identifiability_flag_m": uncertainty.get("identifiability_flag_m", "unknown"),
        }
        self._attach_entity_metadata(seed_card_payload, timestamp)
        ttl_writer.write_parameter_card(
            seed_card_payload, seed_dir / "parameter_card.ttl",
        )

        # 6. Write seed JSON
        json_writer = TrainingCardWriter()
        json_writer.write({
            "material_uri": self.dataset.material_uri,
            "material_name": self.dataset.material_name,
            "seed": seed,
            "seed_index": seed_index,
            "jc_params": training_result.jc_params,
            "edot_ref": self.dataset.edot_ref,
            "sigmoid_values": training_result.sigmoid_values,
            "standard_errors": uncertainty["standard_errors"],
            "covariance_matrix": uncertainty["covariance_matrix"],
            "correlation_matrix": uncertainty["correlation_matrix"],
            "convergence": {
                "converged": training_result.converged,
                "epoch": training_result.convergence_epoch,
            },
            "assessment_summary": assessment.get("summary", {}),
            "identifiability_flag_m": uncertainty.get("identifiability_flag_m", "unknown"),
            "timestamp": timestamp,
        }, seed_dir / "training_card.json")

        elapsed = time.time() - t0

        return SeedResult(
            seed=seed,
            seed_index=seed_index,
            label=label,
            training_result=training_result,
            assessment=assessment,
            uncertainty=uncertainty,
            output_dir=seed_dir,
            activity_id=activity_id,
            card_id=card_id,
            elapsed_seconds=elapsed,
        )

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def _aggregate(
        self, seed_results: list[SeedResult],
    ) -> tuple[EnsembleResult, list[dict[str, float]]]:
        """Compute consensus parameters and quality metrics across seeds.

        Median + IQR + median-seed-index delegate to
        :func:`_aggregation.aggregate_params`; the param-spread
        (max coefficient of variation), surface uncertainty, and
        adequacy concordance are computed locally.

        Returns
        -------
        tuple[EnsembleResult, list[dict[str, float]]]
            ``(ensemble_result, surface_grid_data)`` — the consensus
            dataclass plus the per-point surface-uncertainty grid
            data (consumed by :meth:`_write_surface_uncertainty_csv`).
            The grid data is returned alongside rather than stashed
            on ``self`` so the aggregation pipeline stays free of
            hidden state.
        """
        # Per-parameter median + IQR + median-seed selection
        # (shared helper consumed by both runner and predictor)
        per_seed = [sr.training_result.jc_params for sr in seed_results]
        consensus_params, param_iqr, median_seed_index = aggregate_params(per_seed)

        # Param spread = max coefficient of variation across the model's params
        param_cv = {}
        for p in consensus_params:
            arr = np.array([s[p] for s in per_seed])
            std = float(np.std(arr))
            mean = float(np.mean(arr))
            param_cv[p] = std / abs(mean) if abs(mean) > 1e-10 else 0.0
        param_spread = max(param_cv.values())

        # Consensus SE from median seed
        consensus_se = seed_results[median_seed_index].uncertainty["standard_errors"]

        # Surface uncertainty — grid data flows back through the
        # return value rather than via ``self._surface_grid_data``
        # (the previous hidden-state coupling between _aggregate and
        # _write_surface_uncertainty_csv).
        surface_uncertainty, surface_grid_data = self._compute_surface_uncertainty(seed_results)

        # Adequacy concordance
        adequacy_concordance = self._compute_adequacy_concordance(seed_results)

        # Placeholder URIs — rewritten to ``<run_name>_CalibActivity``
        # / ``<run_name>_CalibCard`` at finalize time, where
        # ``run_name`` is the destination ensemble folder's basename
        # (e.g. ``PINN_A356_Ensemble_001``).  See the matching
        # placeholder scheme for per-seed URIs in
        # :meth:`_run_single_seed`.
        activity_id = "_ensemble_CalibActivity"
        card_id = "_ensemble_CalibCard"

        return (
            EnsembleResult(
                seed_results=seed_results,
                consensus_params=consensus_params,
                consensus_se=consensus_se,
                param_iqr=param_iqr,
                param_spread=param_spread,
                surface_uncertainty=surface_uncertainty,
                adequacy_concordance=adequacy_concordance,
                median_seed_index=median_seed_index,
                output_dir=self.output_dir,
                activity_id=activity_id,
                card_id=card_id,
            ),
            surface_grid_data,
        )

    def _compute_surface_uncertainty(
        self, seed_results: list[SeedResult],
    ) -> tuple[float, list[dict[str, float]]]:
        """Compute median IQR of sigma_hat across seeds on a 50×20 grid at T*=0.

        Returns
        -------
        tuple[float, list[dict[str, float]]]
            ``(median_iqr, grid_data)`` — the scalar
            ``SurfaceUncertainty`` DQV metric (median over the grid)
            and the per-point grid data (one dict per
            ``(ε, ε̇)`` point with keys ``eps``, ``edot``,
            ``sigma_median``, ``sigma_iqr``).

        Notes
        -----
        Overlaps :meth:`SurfaceGenerator.generate_residual_surface`'s
        grid construction (Tier-C H, deferred — see
        ``project_jcpinn_doc_pass_plan.md``'s parking lot).  The two
        diagnostics differ in their aggregation semantics: this
        method takes IQR across seeds at each grid point, while
        :meth:`SurfaceGenerator.generate_residual_surface` takes
        ``σ_NN − σ_JC`` within a single seed.
        """
        import torch

        n_eps, n_edot = 50, 20
        eps_vals = np.linspace(
            self.dataset.strain_range[0] + 1e-4,
            self.dataset.strain_range[1],
            n_eps,
        )
        edot_vals = np.logspace(
            np.log10(max(self.dataset.strain_rate_range[0], 1.0)),
            np.log10(self.dataset.strain_rate_range[1]),
            n_edot,
        )

        # Vectorized grid: (n_eps * n_edot,) flat tensors
        eps_grid, edot_grid = np.meshgrid(eps_vals, edot_vals, indexing="ij")
        device = torch.device(self.device)
        eps_flat = torch.tensor(eps_grid.ravel(), dtype=torch.float32, device=device)
        edot_flat = torch.tensor(edot_grid.ravel(), dtype=torch.float32, device=device)
        Ts_flat = torch.zeros_like(eps_flat)

        n_seeds = len(seed_results)
        grid_size = n_eps * n_edot
        sigma_all = np.empty((n_seeds, grid_size))

        for s_idx, sr in enumerate(seed_results):
            network = sr.training_result.network
            network.eval()
            with torch.no_grad():
                sigma_all[s_idx] = network(eps_flat, edot_flat, Ts_flat).cpu().numpy()

        # Per-point statistics across seeds
        point_median = np.median(sigma_all, axis=0)
        point_iqr = np.percentile(sigma_all, 75, axis=0) - np.percentile(sigma_all, 25, axis=0)

        # Build grid data for CSV output
        eps_ravel = eps_grid.ravel()
        edot_ravel = edot_grid.ravel()
        grid_data = [
            {
                "eps": float(eps_ravel[k]),
                "edot": float(edot_ravel[k]),
                "sigma_median": float(point_median[k]),
                "sigma_iqr": float(point_iqr[k]),
            }
            for k in range(grid_size)
        ]

        return float(np.median(point_iqr)), grid_data

    @staticmethod
    def _compute_adequacy_concordance(seed_results: list[SeedResult]) -> float:
        """Fraction of seeds agreeing on adequacy.

        A seed is "adequate" when its median per-test ``|rho_r|`` is
        below :data:`ADEQUACY_RHO_R_THRESHOLD` (default 0.3).  Empty
        ``per_test`` or missing ``rho_r`` values count as adequate so
        a partial-data seed doesn't suppress concordance.
        """
        n_adequate = 0
        for sr in seed_results:
            per_test = sr.assessment.get("per_test", [])
            if per_test:
                rho_r_values = [t["rho_r"] for t in per_test if t.get("rho_r") is not None]
                if rho_r_values:
                    median_rho_r = float(np.median(np.abs(rho_r_values)))
                    if median_rho_r < ADEQUACY_RHO_R_THRESHOLD:
                        n_adequate += 1
                else:
                    n_adequate += 1  # no data = assume adequate
            else:
                n_adequate += 1

        return n_adequate / len(seed_results) if seed_results else 0.0

    # ------------------------------------------------------------------
    # Output writing
    # ------------------------------------------------------------------

    def _write_ensemble_outputs(
        self,
        result: EnsembleResult,
        surface_grid_data: list[dict[str, float]],
    ) -> None:
        """Write ensemble-level CSV, TTL, and JSON outputs."""
        summary_dir = self.output_dir / "ensemble_summary"
        summary_dir.mkdir(parents=True, exist_ok=True)

        self._write_param_spread_csv(result, summary_dir)
        self._write_surface_uncertainty_csv(surface_grid_data, summary_dir)
        self._write_adequacy_concordance_csv(result, summary_dir)
        self._write_ensemble_ttl(result, summary_dir)
        self._write_ensemble_json(result)

    @staticmethod
    def _write_param_spread_csv(
        result: EnsembleResult, summary_dir: Path,
    ) -> None:
        """``param_spread.csv``: param, median, iqr, cv, s1..sN."""
        path = summary_dir / "param_spread.csv"

        header = ["param", "median", "iqr", "cv"]
        for i, sr in enumerate(result.seed_results):
            header.append(f"s{i+1}")

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for p in result.consensus_params:
                row = [
                    p,
                    result.consensus_params[p],
                    result.param_iqr[p],
                ]
                # CV
                vals = [sr.training_result.jc_params[p] for sr in result.seed_results]
                mean = np.mean(vals)
                cv = np.std(vals) / abs(mean) if abs(mean) > 1e-10 else 0.0
                row.append(cv)
                row.extend(vals)
                writer.writerow(row)

    @staticmethod
    def _write_surface_uncertainty_csv(
        surface_grid_data: list[dict[str, float]],
        summary_dir: Path,
    ) -> None:
        """``surface_uncertainty.csv``: per-grid-point sigma median + IQR."""
        path = summary_dir / "surface_uncertainty.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["eps", "edot", "sigma_median", "sigma_iqr"])
            for row in surface_grid_data:
                writer.writerow([row["eps"], row["edot"], row["sigma_median"], row["sigma_iqr"]])

    @staticmethod
    def _write_adequacy_concordance_csv(
        result: EnsembleResult, summary_dir: Path,
    ) -> None:
        """``adequacy_concordance.csv``: seed, rho_r_median, adequate."""
        path = summary_dir / "adequacy_concordance.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "rho_r_median", "adequate"])
            for sr in result.seed_results:
                per_test = sr.assessment.get("per_test", [])
                rho_r_values = [t["rho_r"] for t in per_test if t.get("rho_r") is not None]
                if rho_r_values:
                    median_rho_r = float(np.median(np.abs(rho_r_values)))
                else:
                    median_rho_r = 0.0
                adequate = median_rho_r < ADEQUACY_RHO_R_THRESHOLD
                writer.writerow([sr.seed, median_rho_r, adequate])

    def _write_ensemble_ttl(self, result: EnsembleResult, summary_dir: Path) -> None:
        """Write ensemble activity + ensemble parameter card TTL."""
        from ...io.ensemble_writer import EnsembleTTLWriter

        timestamp = datetime.now().isoformat()
        ttl_writer = EnsembleTTLWriter(self.om)

        # Ensemble activity
        activity_payload: dict[str, Any] = {
            "activity_id": result.activity_id,
            "ensemble_size": len(result.seed_results),
            "seed_activity_uris": [f"dyn:{sr.activity_id}" for sr in result.seed_results],
            "card_uri": f"dyn:{result.card_id}",
            # Resolved model drives the ensemble activity RDF class.
            "model": getattr(self.dataset, "model", None),
            "material_uri": self.dataset.material_uri,
            "test_uris": [t.test_uri for t in self.dataset.tests],
            "config": self.calibration_config,
            # Method + shared TrainingConfig — required by
            # JCCalibrationActivityShape (minCount 1 each) now that
            # EnsembleCalibrationActivity subclasses JCCalibrationActivity.
            "method": "PINN",
            "training_config": self.config.training_config,
            "analysis_files": [
                {"uri": f"{result.activity_id}_param_spread",
                 "label": "Parameter spread CSV", "path": "ensemble_summary/param_spread.csv"},
                {"uri": f"{result.activity_id}_surface_unc",
                 "label": "Surface uncertainty CSV", "path": "ensemble_summary/surface_uncertainty.csv"},
                {"uri": f"{result.activity_id}_adequacy",
                 "label": "Adequacy concordance CSV", "path": "ensemble_summary/adequacy_concordance.csv"},
            ],
            "timestamp": timestamp,
        }
        if self.parent_activity_uri:
            activity_payload["parent_activity_uri"] = self.parent_activity_uri
        self._attach_entity_metadata(activity_payload, timestamp)
        ttl_writer.write_ensemble_activity(
            activity_payload, self.output_dir / "calibration_activity.ttl",
        )

        # Ensemble parameter card
        median_sr = result.seed_results[result.median_seed_index]

        card_payload: dict[str, Any] = {
            "card_id": result.card_id,
            "ensemble_size": len(result.seed_results),
            "material_uri": self.dataset.material_uri,
            "activity_uri": f"dyn:{result.activity_id}",
            "is_active": True,
            "seed_card_uris": [f"dyn:{sr.card_id}" for sr in result.seed_results],
            # Resolved model drives the per-parameter predicates (the
            # EnsembleParameterCard RDF class itself is model-agnostic).
            "model": getattr(self.dataset, "model", None),
            "jc_params": result.consensus_params,
            "standard_errors": result.consensus_se,
            "edot_ref": self.dataset.edot_ref,
            "ensemble_iqr": result.param_iqr,
            "dqv_metrics": [
                {"metric_uri": uri, "value": getattr(result, field)}
                for field, uri in ENSEMBLE_DQV_METRIC_URIS.items()
            ],
            "identifiability_flags": median_sr.uncertainty.get("identifiability_flags", {}),
            "identifiability_flag_m": median_sr.uncertainty.get("identifiability_flag_m", "unknown"),
            "applicability": self._build_applicability(),
        }
        if self.parent_card_uri:
            card_payload["parent_card_uri"] = self.parent_card_uri
        self._attach_entity_metadata(card_payload, timestamp)
        ttl_writer.write_ensemble_parameter_card(
            card_payload, self.output_dir / "parameter_card.ttl",
        )

    def _attach_entity_metadata(
        self,
        payload: dict[str, Any],
        timestamp: str,
    ) -> None:
        """Stamp ``dyn:Entity`` metadata on an ensemble writer payload.

        Mirrors ``calibration_writer._attach_entity_metadata`` (the
        single-seed path's equivalent) so the same five fields land
        on both run types.  ``timestamp`` is reused as both
        ``created_date`` and ``modified_date`` since a fresh ensemble
        run has identical create / modify moments.
        """
        if not self.created_by:
            return
        from dynamat.config import Config
        payload["created_by"] = self.created_by
        payload["created_date"] = timestamp
        payload["modified_by"] = self.created_by
        payload["modified_date"] = timestamp
        payload["app_version"] = Config.VERSION

    def _write_ensemble_json(self, result: EnsembleResult) -> None:
        """Write ensemble-level training_card.json."""
        from ...io.json_writer import TrainingCardWriter

        json_writer = TrainingCardWriter()
        json_writer.write({
            "type": "ensemble",
            "material_uri": self.dataset.material_uri,
            "material_name": self.dataset.material_name,
            "n_seeds": len(result.seed_results),
            "seeds": [sr.seed for sr in result.seed_results],
            # Audit manifest: every discovered test, included or excluded,
            # with the DQV gate's exclusion reasons.  Recorded once at
            # ensemble level — the dataset is identical across seeds.
            "test_manifest": (
                self.dataset.manifest_records()
                if hasattr(self.dataset, "manifest_records") else []
            ),
            "consensus_params": result.consensus_params,
            "consensus_se": result.consensus_se,
            "edot_ref": self.dataset.edot_ref,
            "param_iqr": result.param_iqr,
            "param_spread": result.param_spread,
            "surface_uncertainty": result.surface_uncertainty,
            "adequacy_concordance": result.adequacy_concordance,
            "median_seed_index": result.median_seed_index,
            "per_seed": [
                {
                    "seed": sr.seed,
                    "seed_index": sr.seed_index,
                    "jc_params": sr.training_result.jc_params,
                    "converged": sr.training_result.converged,
                    "convergence_epoch": sr.training_result.convergence_epoch,
                    "assessment_summary": sr.assessment.get("summary", {}),
                    "standard_errors": sr.uncertainty["standard_errors"],
                    "identifiability_flag_m": sr.uncertainty.get("identifiability_flag_m", "unknown"),
                }
                for sr in result.seed_results
            ],
            "timestamp": datetime.now().isoformat(),
        }, self.output_dir / "training_card.json")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_applicability(self) -> list[dict[str, str | float]]:
        """Build applicability conditions from dataset ranges.

        Returns
        -------
        list[dict[str, str | float]]
            Three dicts (strain / strain-rate / T* ranges), each
            with keys ``quantity_kind`` (QUDT URI), ``lower`` /
            ``upper`` (numeric range bounds), and ``unit`` (QUDT
            URI).  Consumed by both ``write_parameter_card`` and
            ``write_ensemble_parameter_card`` in the TTL writers.
        """
        return [
            {
                "quantity_kind": "http://qudt.org/vocab/quantitykind/DimensionlessRatio",
                "lower": self.dataset.strain_range[0],
                "upper": self.dataset.strain_range[1],
                "unit": "http://qudt.org/vocab/unit/UNITLESS",
            },
            {
                "quantity_kind": "http://qudt.org/vocab/quantitykind/StrainRate",
                "lower": self.dataset.strain_rate_range[0],
                "upper": self.dataset.strain_rate_range[1],
                "unit": "http://qudt.org/vocab/unit/PER-SEC",
            },
            {
                "quantity_kind": "http://qudt.org/vocab/quantitykind/DimensionlessRatio",
                "lower": self.dataset.T_star_range[0],
                "upper": self.dataset.T_star_range[1],
                "unit": "http://qudt.org/vocab/unit/UNITLESS",
            },
        ]

    # ------------------------------------------------------------------
    # Comparison table
    # ------------------------------------------------------------------

    @staticmethod
    def print_comparison(result: 'EnsembleResult') -> None:
        """Print a comparison table of all runs (useful for sweep mode)."""
        if not result.seed_results:
            print("No results to compare.")
            return

        # Param columns from the first seed's dict — insertion order is
        # the model's canonical param_names order (JC 5, ZA 6/7).
        param_names = list(result.seed_results[0].training_result.jc_params)

        header = (
            f"{'Label':<16} {'Seed':>5} {'RMSE':>8} {'CCC':>7} {'Adeq':>7} "
            + " ".join(f"{p:>9}" for p in param_names)
            + f" {'Conv':>6} {'Time':>6}"
        )
        print(header)
        print("-" * len(header))

        for sr in result.seed_results:
            s = sr.assessment.get("summary", {})
            rmse = s.get("RMSE_median", float("nan"))
            ccc = s.get("CCC_median", float("nan"))
            adeq = s.get("adequacy_ratio_median", float("nan"))
            conv = "Y" if sr.training_result.converged else "N"
            ep = f"@{sr.training_result.convergence_epoch}" if sr.training_result.converged else ""
            p = sr.training_result.jc_params

            print(
                f"{sr.label:<16} {sr.seed:>5} {rmse:>8.2f} {ccc:>7.3f} "
                f"{adeq:>7.3f} "
                + " ".join(f"{p[name]:>9.4g}" for name in param_names)
                + f" {conv + ep:>6} {sr.elapsed_seconds:>5.0f}s"
            )
