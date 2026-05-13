"""Ensemble analysis: N-seed orchestration + aggregation for JC-PINN.

Role
----
Orchestrates N-seed JC-PINN training and aggregates the per-seed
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

1. Train via :class:`JCPINNTrainer`.
2. Assess fit quality + JC adequacy via :class:`ModelAssessor`.
3. Compute Hessian SE via :class:`HessianUncertainty`.
4. Generate constitutive surface CSVs via :class:`SurfaceGenerator`.
5. Write per-seed activity TTL + parameter card TTL +
   training_card.json.

Ensemble-level outputs after all seeds complete:

- ``ensemble_summary/param_spread.csv``
- ``ensemble_summary/surface_uncertainty.csv``
- ``ensemble_summary/adequacy_concordance.csv``
- ``calibration_activity.ttl`` (ensemble activity)
- ``ensemble_summary/ensemble_card.ttl`` (ensemble parameter card)
- ``training_card.json`` (ensemble JSON summary)

Cancellation / progress: :class:`EnsembleRunner` accepts a
``stop_event: threading.Event`` and an
``on_seed_start: Callable[[int, int, Path], None]`` callback for
GUI integration.  The ``stop_event`` is checked before each seed
*and* propagated into each per-seed :class:`JCPINNTrainer` for
between-epoch cancellation; the callback receives the 1-based
seed index, total seed count, and the live ``epoch_metrics.csv``
path so the GUI can poll training progress.

Ontology Terms
--------------
Outputs flow through :mod:`dynamat.models.JC_PINN.io.ttl_writer`
and :mod:`dynamat.models.JC_PINN.io.ensemble_writer`; see those
modules' docstrings for the URI inventory (``dyn:JCCalibrationActivity``,
``dyn:EnsembleCalibrationActivity``, ``dyn:JCParameterCard``,
``dyn:EnsembleParameterCard``, ``dyn:Metric_ParamSpread``,
``dyn:Metric_SurfaceUncertainty``, ``dyn:Metric_AdequacyConcordance``,
+ the QV BNodes for each JC parameter).

Related Modules
---------------
- :mod:`dynamat.models.JC_PINN.core.training` — :class:`JCPINNTrainer`.
- :mod:`dynamat.models.JC_PINN.assessment.model_assessor`
- :mod:`dynamat.models.JC_PINN.assessment.uncertainty`
- :mod:`dynamat.models.JC_PINN.assessment.surfaces`
- :mod:`dynamat.models.JC_PINN.io.ttl_writer` /
  :mod:`dynamat.models.JC_PINN.io.ensemble_writer` /
  :mod:`dynamat.models.JC_PINN.io.json_writer`
- :mod:`dynamat.models.JC_PINN.ensemble._aggregation` —
  :func:`aggregate_jc_params` shared helper.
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
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import TrainingConfig
from ._aggregation import PARAM_NAMES, aggregate_jc_params

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = [42, 123, 256, 512, 789]


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class EnsembleConfig:
    """Configuration for ensemble analysis or hyperparameter comparison.

    Two modes:

    **Ensemble** (default): Same config, different seeds.
        Set ``n_seeds`` and ``seeds``; all runs use ``training_config``.

    **Sweep**: Different configs per run.
        Set ``config_overrides`` — a list of dicts, each applied on top of
        ``training_config`` via ``dataclasses.replace()``.  ``n_seeds`` is
        inferred from the list length.  Use ``labels`` for readable output.
    """

    n_seeds: int = 5
    seeds: list[int] | None = None
    training_config: TrainingConfig | None = None
    config_overrides: list[dict[str, Any]] | None = None
    labels: list[str] | None = None

    def __post_init__(self):
        if self.config_overrides:
            self.n_seeds = len(self.config_overrides)
        if self.seeds is None:
            self.seeds = DEFAULT_SEEDS[:self.n_seeds]
        if self.training_config is None:
            self.training_config = TrainingConfig()
        if self.labels is None:
            if self.config_overrides:
                self.labels = [f"run_{i + 1:02d}" for i in range(self.n_seeds)]
            else:
                self.labels = [f"seed_{i + 1:02d}" for i in range(self.n_seeds)]


@dataclass
class SeedResult:
    """Result from a single seed run."""

    seed: int
    seed_index: int           # 1-based
    label: str                # human-readable run label
    training_result: object   # TrainingResult
    assessment: dict          # from ModelAssessor.assess()
    uncertainty: dict         # from HessianUncertainty.compute()
    output_dir: Path
    activity_id: str          # "CALIB_{material}_s{index}"
    card_id: str              # "PARAM_{material}_s{index}"
    elapsed_seconds: float = 0.0


@dataclass
class EnsembleResult:
    """Aggregated result from all seed runs."""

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

    Args:
        dataset: CalibrationDataset from the loader.
        config: EnsembleConfig.
        output_dir: Root output directory for ensemble.
        ontology_manager: Optional OntologyManager for TTL writing.
        device: Torch device string.
    """

    def __init__(self, dataset, config: EnsembleConfig, output_dir,
                 ontology_manager=None, device="cpu",
                 stop_event: threading.Event | None = None,
                 on_seed_start: Callable[[int, int, Path], None] | None = None):
        self.dataset = dataset
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.om = ontology_manager
        self.device = device

        # Cancellation + per-seed progress callback (checked between
        # seeds in `_run_sequential` and propagated into each per-seed
        # JCPINNTrainer for between-epoch cancellation).
        self.stop_event = stop_event
        self.on_seed_start = on_seed_start

        # Material name for IDs
        self._mat_name = dataset.material_name.replace(" ", "").replace("-", "")

    def run(self) -> EnsembleResult:
        """Run all seeds sequentially and aggregate.

        Returns:
            EnsembleResult with consensus parameters and quality metrics.

        Raises:
            RuntimeError: If fewer than 3 seeds succeed.
        """
        seed_results, failed_seeds = self._run_sequential()

        if len(seed_results) < 3:
            raise RuntimeError(
                f"Only {len(seed_results)} seeds succeeded "
                f"(minimum 3 required). Failed: {failed_seeds}"
            )

        # Aggregate
        ensemble_result = self._aggregate(seed_results)

        # Write ensemble-level outputs
        self._write_ensemble_outputs(ensemble_result)

        logger.info(
            f"Ensemble complete: {len(seed_results)}/{len(self.config.seeds)} seeds, "
            f"param_spread={ensemble_result.param_spread:.4f}, "
            f"concordance={ensemble_result.adequacy_concordance:.2f}"
        )
        return ensemble_result

    def _run_sequential(self):
        """Run all configurations one at a time."""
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
                    f"Ensemble stopped by user before seed {seed_index}/{n_runs}"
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
                    f"[{label}] ({seed_index}/{n_runs}, seed={seed}) "
                    f"completed ({result.elapsed_seconds:.0f}s): "
                    f"A={result.training_result.jc_params['A']:.1f}"
                )
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                logger.exception(
                    f"[{label}] ({seed_index}/{n_runs}, seed={seed}) "
                    f"failed: {e}"
                )
                failed_seeds.append((seed, str(e)))

        return seed_results, failed_seeds

    # ------------------------------------------------------------------
    # Single seed
    # ------------------------------------------------------------------

    def _run_single_seed(self, seed: int, seed_index: int,
                         training_config: TrainingConfig = None,
                         label: str = None) -> SeedResult:
        """Train, assess, and write outputs for one run."""
        import torch
        from ..core.training import JCPINNTrainer
        from ..assessment.model_assessor import ModelAssessor
        from ..assessment.uncertainty import HessianUncertainty
        from ..assessment.surfaces import SurfaceGenerator
        from ..io.ttl_writer import CalibrationTTLWriter
        from ..io.json_writer import TrainingCardWriter

        cfg = training_config or self.config.training_config
        label = label or f"seed_{seed_index:02d}"

        seed_dir = self.output_dir / label
        seed_dir.mkdir(parents=True, exist_ok=True)

        activity_id = f"CALIB_{self._mat_name}_s{seed_index}"
        card_id = f"PARAM_{self._mat_name}_s{seed_index}"

        t0 = time.time()

        # 1. Train
        trainer = JCPINNTrainer(
            self.dataset, cfg, seed_dir, self.device, seed=seed,
            stop_event=self.stop_event,
        )
        training_result = trainer.train()

        network = training_result.network
        jc_layer = training_result.jc_layer

        # 2. Assess
        assessor = ModelAssessor(
            network, jc_layer, self.dataset, seed_dir, self.device,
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

        hessian = HessianUncertainty(jc_layer, device=self.device)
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
            network, jc_layer, seed_dir, self.device,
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

        ttl_writer.write_activity({
            "activity_id": activity_id,
            "method": "PINN",
            "seed": seed,
            "material_uri": self.dataset.material_uri,
            "test_uris": [t.test_uri for t in self.dataset.tests],
            "card_uri": f"dyn:{card_id}",
            "config": {},
            "analysis_files": [],
            "timestamp": timestamp,
        }, seed_dir / "calibration_activity.ttl")

        ttl_writer.write_parameter_card({
            "card_id": card_id,
            "material_uri": self.dataset.material_uri,
            "activity_uri": f"dyn:{activity_id}",
            "seed": seed,
            "is_active": False,  # seed cards are not active, ensemble card is
            "jc_params": training_result.jc_params,
            "standard_errors": uncertainty["standard_errors"],
            "applicability": self._build_applicability(),
            "dqv_metrics": [],
            "identifiability_flag_m": uncertainty.get("identifiability_flag_m", "unknown"),
        }, seed_dir / "parameter_card.ttl")

        # 6. Write seed JSON
        json_writer = TrainingCardWriter()
        json_writer.write({
            "material_uri": self.dataset.material_uri,
            "material_name": self.dataset.material_name,
            "seed": seed,
            "seed_index": seed_index,
            "jc_params": training_result.jc_params,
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

    def _aggregate(self, seed_results: list[SeedResult]) -> EnsembleResult:
        """Compute consensus parameters and quality metrics across seeds.

        Median + IQR + median-seed-index delegate to
        :func:`_aggregation.aggregate_jc_params`; the param-spread
        (max coefficient of variation), surface uncertainty, and
        adequacy concordance are computed locally.
        """
        # Per-parameter median + IQR + median-seed selection
        # (shared helper consumed by both runner and predictor)
        per_seed = [sr.training_result.jc_params for sr in seed_results]
        consensus_params, param_iqr, median_seed_index = aggregate_jc_params(per_seed)

        # Param spread = max coefficient of variation across the 5 JC params
        param_cv = {}
        for p in PARAM_NAMES:
            arr = np.array([s[p] for s in per_seed])
            std = float(np.std(arr))
            mean = float(np.mean(arr))
            param_cv[p] = std / abs(mean) if abs(mean) > 1e-10 else 0.0
        param_spread = max(param_cv.values())

        # Consensus SE from median seed
        consensus_se = seed_results[median_seed_index].uncertainty["standard_errors"]

        # Surface uncertainty
        surface_uncertainty, self._surface_grid_data = self._compute_surface_uncertainty(seed_results)

        # Adequacy concordance
        adequacy_concordance = self._compute_adequacy_concordance(seed_results)

        # IDs
        activity_id = f"ENSEMBLE_{self._mat_name}"
        card_id = f"EPARAMS_{self._mat_name}"

        return EnsembleResult(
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
        )

    def _compute_surface_uncertainty(self, seed_results: list[SeedResult]):
        """Compute median IQR of sigma_hat across seeds on a 50x20 grid at T*=0.

        Returns:
            Tuple of (median_iqr: float, grid_data: list of dicts) where
            grid_data has keys eps, edot, sigma_median, sigma_iqr per point.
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
        """Fraction of seeds that agree on adequacy (median rho_r < 0.3)."""
        n_adequate = 0
        for sr in seed_results:
            per_test = sr.assessment.get("per_test", [])
            if per_test:
                rho_r_values = [t["rho_r"] for t in per_test if t.get("rho_r") is not None]
                if rho_r_values:
                    median_rho_r = float(np.median(np.abs(rho_r_values)))
                    if median_rho_r < 0.3:
                        n_adequate += 1
                else:
                    n_adequate += 1  # no data = assume adequate
            else:
                n_adequate += 1

        return n_adequate / len(seed_results) if seed_results else 0.0

    # ------------------------------------------------------------------
    # Output writing
    # ------------------------------------------------------------------

    def _write_ensemble_outputs(self, result: EnsembleResult):
        """Write ensemble-level CSV, TTL, and JSON outputs."""
        summary_dir = self.output_dir / "ensemble_summary"
        summary_dir.mkdir(parents=True, exist_ok=True)

        self._write_param_spread_csv(result, summary_dir)
        self._write_surface_uncertainty_csv(result, summary_dir)
        self._write_adequacy_concordance_csv(result, summary_dir)
        self._write_ensemble_ttl(result, summary_dir)
        self._write_ensemble_json(result)

    def _write_param_spread_csv(self, result: EnsembleResult, summary_dir: Path):
        """param_spread.csv: param, median, iqr, cv, s1..sN."""
        path = summary_dir / "param_spread.csv"

        header = ["param", "median", "iqr", "cv"]
        for i, sr in enumerate(result.seed_results):
            header.append(f"s{i+1}")

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for p in PARAM_NAMES:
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

    def _write_surface_uncertainty_csv(self, result: EnsembleResult, summary_dir: Path):
        """surface_uncertainty.csv: per-grid-point sigma median and IQR."""
        path = summary_dir / "surface_uncertainty.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["eps", "edot", "sigma_median", "sigma_iqr"])
            for row in self._surface_grid_data:
                writer.writerow([row["eps"], row["edot"], row["sigma_median"], row["sigma_iqr"]])

    def _write_adequacy_concordance_csv(self, result: EnsembleResult, summary_dir: Path):
        """adequacy_concordance.csv: seed, rho_r_median, adequate."""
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
                adequate = median_rho_r < 0.3
                writer.writerow([sr.seed, median_rho_r, adequate])

    def _write_ensemble_ttl(self, result: EnsembleResult, summary_dir: Path):
        """Write ensemble activity + ensemble parameter card TTL."""
        from ..io.ensemble_writer import EnsembleTTLWriter

        timestamp = datetime.now().isoformat()
        ttl_writer = EnsembleTTLWriter(self.om)

        # Ensemble activity
        ttl_writer.write_ensemble_activity({
            "activity_id": result.activity_id,
            "ensemble_size": len(result.seed_results),
            "seed_activity_uris": [f"dyn:{sr.activity_id}" for sr in result.seed_results],
            "card_uri": f"dyn:{result.card_id}",
            "material_uri": self.dataset.material_uri,
            "test_uris": [t.test_uri for t in self.dataset.tests],
            "config": {},
            "analysis_files": [
                {"uri": f"{result.activity_id}_param_spread",
                 "label": "Parameter spread CSV", "path": "ensemble_summary/param_spread.csv"},
                {"uri": f"{result.activity_id}_surface_unc",
                 "label": "Surface uncertainty CSV", "path": "ensemble_summary/surface_uncertainty.csv"},
                {"uri": f"{result.activity_id}_adequacy",
                 "label": "Adequacy concordance CSV", "path": "ensemble_summary/adequacy_concordance.csv"},
            ],
            "timestamp": timestamp,
        }, self.output_dir / "calibration_activity.ttl")

        # Ensemble parameter card
        median_sr = result.seed_results[result.median_seed_index]

        ttl_writer.write_ensemble_parameter_card({
            "card_id": result.card_id,
            "material_uri": self.dataset.material_uri,
            "activity_uri": f"dyn:{result.activity_id}",
            "is_active": True,
            "seed_card_uris": [f"dyn:{sr.card_id}" for sr in result.seed_results],
            "jc_params": result.consensus_params,
            "standard_errors": result.consensus_se,
            "ensemble_iqr": result.param_iqr,
            "dqv_metrics": [
                {"metric_uri": "dyn:ParamSpreadMetric", "value": result.param_spread},
                {"metric_uri": "dyn:SurfaceUncertaintyMetric", "value": result.surface_uncertainty},
                {"metric_uri": "dyn:AdequacyConcordanceMetric", "value": result.adequacy_concordance},
            ],
            "identifiability_flag_m": median_sr.uncertainty.get("identifiability_flag_m", "unknown"),
            "applicability": self._build_applicability(),
        }, summary_dir / "ensemble_card.ttl")

    def _write_ensemble_json(self, result: EnsembleResult):
        """Write ensemble-level training_card.json."""
        from ..io.json_writer import TrainingCardWriter

        json_writer = TrainingCardWriter()
        json_writer.write({
            "type": "ensemble",
            "material_uri": self.dataset.material_uri,
            "material_name": self.dataset.material_name,
            "n_seeds": len(result.seed_results),
            "seeds": [sr.seed for sr in result.seed_results],
            "consensus_params": result.consensus_params,
            "consensus_se": result.consensus_se,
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

    def _build_applicability(self) -> list:
        """Build applicability conditions from dataset ranges."""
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
    def print_comparison(result: 'EnsembleResult'):
        """Print a comparison table of all runs (useful for sweep mode)."""
        if not result.seed_results:
            print("No results to compare.")
            return

        header = (
            f"{'Label':<16} {'Seed':>5} {'RMSE':>8} {'CCC':>7} "
            f"{'Adeq':>7} {'A':>8} {'B':>8} {'n':>7} {'C':>7} "
            f"{'m':>7} {'Conv':>6} {'Time':>6}"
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
                f"{adeq:>7.3f} {p['A']:>8.1f} "
                f"{p['B']:>8.1f} {p['n']:>7.3f} "
                f"{p['C']:>7.4f} {p['m']:>7.3f} "
                f"{conv + ep:>6} {sr.elapsed_seconds:>5.0f}s"
            )
