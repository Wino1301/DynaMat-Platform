"""Ensemble analysis: N-seed runs for robustness assessment of JC parameters."""

import csv
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import TrainingConfig

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = [42, 123, 256, 512, 789]


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class EnsembleConfig:
    """Configuration for ensemble analysis."""

    n_seeds: int = 5
    seeds: Optional[List[int]] = None
    training_config: Optional[TrainingConfig] = None

    def __post_init__(self):
        if self.seeds is None:
            self.seeds = DEFAULT_SEEDS[:self.n_seeds]
        if self.training_config is None:
            self.training_config = TrainingConfig()


@dataclass
class SeedResult:
    """Result from a single seed run."""

    seed: int
    seed_index: int           # 1-based
    training_result: object   # TrainingResult
    assessment: Dict          # from ModelAssessor.assess()
    uncertainty: Dict         # from HessianUncertainty.compute()
    output_dir: Path
    activity_id: str          # "CALIB_{material}_s{index}"
    card_id: str              # "PARAM_{material}_s{index}"


@dataclass
class EnsembleResult:
    """Aggregated result from all seed runs."""

    seed_results: List[SeedResult]
    consensus_params: Dict[str, float]     # median {A, B, n, C, m}
    consensus_se: Dict[str, float]         # Hessian SE from median seed
    param_iqr: Dict[str, float]            # IQR per param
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
                 ontology_manager=None, device="cpu"):
        self.dataset = dataset
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.om = ontology_manager
        self.device = device

        # Material name for IDs
        self._mat_name = dataset.material_name.replace(" ", "").replace("-", "")

    def run(self) -> EnsembleResult:
        """Run all N seeds sequentially and aggregate.

        Returns:
            EnsembleResult with consensus parameters and quality metrics.

        Raises:
            RuntimeError: If fewer than 3 seeds succeed.
        """
        seed_results = []
        failed_seeds = []

        for i, seed in enumerate(self.config.seeds):
            seed_index = i + 1  # 1-based
            try:
                result = self._run_single_seed(seed, seed_index)
                seed_results.append(result)
                logger.info(
                    f"Seed {seed_index}/{len(self.config.seeds)} "
                    f"(seed={seed}) completed: "
                    f"A={result.training_result.jc_params['A']:.1f}"
                )
            except Exception as e:
                logger.error(
                    f"Seed {seed_index}/{len(self.config.seeds)} "
                    f"(seed={seed}) failed: {e}"
                )
                failed_seeds.append((seed, str(e)))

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

    # ------------------------------------------------------------------
    # Single seed
    # ------------------------------------------------------------------

    def _run_single_seed(self, seed: int, seed_index: int) -> SeedResult:
        """Train, assess, and write outputs for one seed."""
        import torch
        from .training import JCPINNTrainer
        from .assessment import ModelAssessor
        from .uncertainty import HessianUncertainty
        from .surfaces import SurfaceGenerator
        from .collocation import CollocationSampler
        from .ttl_writer import CalibrationTTLWriter
        from .json_writer import TrainingCardWriter

        seed_dir = self.output_dir / f"seed_{seed_index:02d}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        activity_id = f"CALIB_{self._mat_name}_s{seed_index}"
        card_id = f"PARAM_{self._mat_name}_s{seed_index}"

        # 1. Train
        trainer = JCPINNTrainer(
            self.dataset,
            self.config.training_config,
            seed_dir,
            self.device,
            seed=seed,
        )
        training_result = trainer.train()

        network = training_result.network
        jc_layer = training_result.jc_layer

        # 2. Assess
        assessor = ModelAssessor(
            network, jc_layer, self.dataset, seed_dir, self.device,
        )
        assessment = assessor.assess()

        # 3. Uncertainty
        collocation = CollocationSampler(
            strain_range=self.dataset.strain_range,
            strain_rate_range=self.dataset.strain_rate_range,
            T_star_range=self.dataset.T_star_range,
        )
        device_t = torch.device(self.device)
        eps_col, edot_col, Tstar_col = collocation.sample(10000, device_t)

        hessian = HessianUncertainty(network, jc_layer, self.device)
        uncertainty = hessian.compute(eps_col, edot_col, Tstar_col, n_col=10000)

        # 4. Surfaces
        surfaces = SurfaceGenerator(network, jc_layer, seed_dir, self.device)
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

        return SeedResult(
            seed=seed,
            seed_index=seed_index,
            training_result=training_result,
            assessment=assessment,
            uncertainty=uncertainty,
            output_dir=seed_dir,
            activity_id=activity_id,
            card_id=card_id,
        )

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def _aggregate(self, seed_results: List[SeedResult]) -> EnsembleResult:
        """Compute consensus parameters and quality metrics."""
        param_names = ("A", "B", "n", "C", "m")

        # Collect per-param values across seeds
        param_values = {p: [] for p in param_names}
        for sr in seed_results:
            for p in param_names:
                param_values[p].append(sr.training_result.jc_params[p])

        # Median and IQR per parameter
        consensus_params = {}
        param_iqr = {}
        param_cv = {}
        for p in param_names:
            arr = np.array(param_values[p])
            consensus_params[p] = float(np.median(arr))
            param_iqr[p] = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            std = float(np.std(arr))
            mean = float(np.mean(arr))
            param_cv[p] = std / abs(mean) if abs(mean) > 1e-10 else 0.0

        # Param spread = max CV
        param_spread = max(param_cv.values())

        # Find median seed: minimizes sum |p_i - median_i| / IQR_i
        median_seed_index = self._find_median_seed(seed_results, consensus_params, param_iqr)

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

    @staticmethod
    def _find_median_seed(
        seed_results: List[SeedResult],
        consensus_params: Dict[str, float],
        param_iqr: Dict[str, float],
    ) -> int:
        """Find seed minimizing sum |p_i - median_i| / IQR_i."""
        param_names = ("A", "B", "n", "C", "m")
        best_idx = 0
        best_score = float("inf")

        for idx, sr in enumerate(seed_results):
            score = 0.0
            for p in param_names:
                iqr = param_iqr[p] if param_iqr[p] > 1e-10 else 1.0
                score += abs(sr.training_result.jc_params[p] - consensus_params[p]) / iqr
            if score < best_score:
                best_score = score
                best_idx = idx

        return best_idx

    def _compute_surface_uncertainty(self, seed_results: List[SeedResult]):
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

        device = torch.device(self.device)
        n_seeds = len(seed_results)
        grid_size = n_eps * n_edot
        sigma_all = np.empty((n_seeds, grid_size))

        for s_idx, sr in enumerate(seed_results):
            network = sr.training_result.network
            network.eval()
            with torch.no_grad():
                k = 0
                for eps in eps_vals:
                    for edot in edot_vals:
                        eps_t = torch.tensor([eps], dtype=torch.float32, device=device)
                        edot_t = torch.tensor([edot], dtype=torch.float32, device=device)
                        Ts_t = torch.zeros(1, dtype=torch.float32, device=device)
                        sigma_all[s_idx, k] = network(eps_t, edot_t, Ts_t).item()
                        k += 1

        # Per-point statistics across seeds
        point_median = np.median(sigma_all, axis=0)
        point_iqr = np.percentile(sigma_all, 75, axis=0) - np.percentile(sigma_all, 25, axis=0)

        # Build grid data for CSV output
        grid_data = []
        k = 0
        for eps in eps_vals:
            for edot in edot_vals:
                grid_data.append({
                    "eps": float(eps),
                    "edot": float(edot),
                    "sigma_median": float(point_median[k]),
                    "sigma_iqr": float(point_iqr[k]),
                })
                k += 1

        return float(np.median(point_iqr)), grid_data

    @staticmethod
    def _compute_adequacy_concordance(seed_results: List[SeedResult]) -> float:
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
        param_names = ("A", "B", "n", "C", "m")
        path = summary_dir / "param_spread.csv"

        header = ["param", "median", "iqr", "cv"]
        for i, sr in enumerate(result.seed_results):
            header.append(f"s{i+1}")

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for p in param_names:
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
        from .ensemble_writer import EnsembleTTLWriter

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
        from .json_writer import TrainingCardWriter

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
