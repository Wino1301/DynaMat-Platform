"""ModelAssessor: per-test and aggregate quality metrics for JC-PINN."""

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class ModelAssessor:
    """Compute assessment metrics for a trained JC-PINN model.

    Per-test: RMSE, NRMSE, CCC (Lin's), mean_bias, max_abs_error, ρ_e.
    JC adequacy: r(t) = σ̂ − σ_JC, then RMSE_r, adequacy_ratio, ρ_r.
    Aggregation: median ± IQR across included tests.

    Args:
        network: Trained SeparableNetwork.
        jc_layer: Trained JCParameterLayer.
        dataset: CalibrationDataset.
        output_dir: Path for writing CSV outputs.
        device: Torch device.
    """

    def __init__(self, network, jc_layer, dataset, output_dir, device="cpu",
                 elastic_modulus=None):
        self.network = network
        self.jc_layer = jc_layer
        self.dataset = dataset
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)
        self.E_mpa = elastic_modulus  # MPa or None

        self.assessment_dir = self.output_dir / "assessment"
        self.residuals_dir = self.assessment_dir / "residuals"
        self.residuals_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def assess(self) -> Dict:
        """Run full assessment and write CSV outputs.

        Returns:
            Dict with 'per_test' (list of dicts) and 'summary' (aggregate dict).
        """
        self.network.eval()
        self.jc_layer.eval()

        per_test = []
        for test in self.dataset.tests:
            eps = torch.tensor(test.strain, dtype=torch.float32, device=self.device)
            edot = torch.tensor(test.strain_rate, dtype=torch.float32, device=self.device)
            Ts = torch.tensor(test.T_star, dtype=torch.float32, device=self.device)
            sigma_obs = test.stress  # numpy, MPa
            w = test.w_point

            sigma_nn = self.network(eps, edot, Ts).cpu().numpy()
            sigma_jc = self.jc_layer(eps, edot, Ts).cpu().numpy()

            # Elastic cap: σ = min(E·ε, σ_model)
            if self.E_mpa is not None:
                elastic = self.E_mpa * np.maximum(test.strain, 0.0)
                sigma_nn = np.minimum(elastic, sigma_nn)
                sigma_jc = np.minimum(elastic, sigma_jc)

            # Apply assessment window (science window from DQV, or loading window)
            a_start = getattr(test, "assessment_start", 0)
            a_end = getattr(test, "assessment_end", len(sigma_obs) - 1)
            mask = np.zeros(len(sigma_obs), dtype=bool)
            mask[a_start:a_end + 1] = True
            if not np.any(mask):
                mask = w > 0
            if not np.any(mask):
                mask = np.ones(len(sigma_obs), dtype=bool)

            obs = sigma_obs[mask]
            nn_pred = sigma_nn[mask]
            jc_pred = sigma_jc[mask]

            # --- Fit quality ---
            rmse = float(np.sqrt(np.mean((nn_pred - obs) ** 2)))
            obs_range = float(np.max(obs) - np.min(obs))
            nrmse = rmse / obs_range if obs_range > 0 else 0.0
            ccc = self._concordance_correlation(nn_pred, obs)
            mean_bias = float(np.mean(nn_pred - obs))
            max_abs_error = float(np.max(np.abs(nn_pred - obs)))

            # Residual autocorrelation (data)
            e = nn_pred - obs
            rho_e = self._autocorrelation(e)

            # --- JC adequacy ---
            r = nn_pred - jc_pred  # adequacy residual
            rmse_r = float(np.sqrt(np.mean(r ** 2)))
            adequacy_ratio = rmse_r / rmse if rmse > 0 else 0.0
            rho_r = self._autocorrelation(r)

            metrics = {
                "test_id": test.test_id,
                "specimen_id": test.specimen_id,
                "n_points": int(np.sum(mask)),
                "strain_rate_mean": float(np.mean(np.abs(test.strain_rate[mask]))),
                "RMSE": rmse,
                "NRMSE": nrmse,
                "CCC": ccc,
                "mean_bias": mean_bias,
                "max_abs_error": max_abs_error,
                "rho_e": rho_e,
                "RMSE_r": rmse_r,
                "adequacy_ratio": adequacy_ratio,
                "rho_r": rho_r,
            }
            per_test.append(metrics)

            # Write per-test residual CSV
            self._write_residual_csv(test, sigma_nn, sigma_jc, mask)

        # Aggregate: median ± IQR
        summary = self._aggregate(per_test)

        # Write outputs
        self._write_per_test_csv(per_test)
        self._write_summary_csv(summary)

        return {"per_test": per_test, "summary": summary}

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _concordance_correlation(pred: np.ndarray, obs: np.ndarray) -> float:
        """Lin's Concordance Correlation Coefficient."""
        if len(pred) < 2:
            return 0.0
        mu_p, mu_o = np.mean(pred), np.mean(obs)
        var_p, var_o = np.var(pred), np.var(obs)
        cov = np.mean((pred - mu_p) * (obs - mu_o))
        denom = var_p + var_o + (mu_p - mu_o) ** 2
        if denom < 1e-12:
            return 1.0
        return float(2.0 * cov / denom)

    @staticmethod
    def _autocorrelation(residuals: np.ndarray) -> float:
        """Lag-1 autocorrelation of residuals."""
        if len(residuals) < 3:
            return 0.0
        r = residuals - np.mean(residuals)
        denom = np.sum(r ** 2)
        if denom < 1e-12:
            return 0.0
        return float(np.sum(r[:-1] * r[1:]) / denom)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def _aggregate(self, per_test: List[Dict]) -> Dict:
        """Compute median ± IQR across tests."""
        summary = {}
        numeric_keys = [
            "RMSE", "NRMSE", "CCC", "mean_bias", "max_abs_error",
            "rho_e", "RMSE_r", "adequacy_ratio", "rho_r",
        ]
        for key in numeric_keys:
            values = [m[key] for m in per_test if m[key] is not None]
            if values:
                arr = np.array(values)
                summary[f"{key}_median"] = float(np.median(arr))
                summary[f"{key}_iqr"] = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            else:
                summary[f"{key}_median"] = None
                summary[f"{key}_iqr"] = None
        summary["n_tests"] = len(per_test)
        return summary

    # ------------------------------------------------------------------
    # CSV writers
    # ------------------------------------------------------------------

    def _write_per_test_csv(self, per_test: List[Dict]):
        path = self.assessment_dir / "per_test_metrics.csv"
        if not per_test:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=per_test[0].keys())
            writer.writeheader()
            writer.writerows(per_test)

    def _write_summary_csv(self, summary: Dict):
        path = self.assessment_dir / "material_summary.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary.keys())
            writer.writeheader()
            writer.writerow(summary)

    def _write_residual_csv(self, test, sigma_nn, sigma_jc, mask):
        test_label = test.test_id.replace("-", "_").replace(" ", "_")
        path = self.residuals_dir / f"{test_label}_residual.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "time", "strain", "strain_rate", "T_star",
                "sigma_obs", "sigma_nn", "sigma_jc",
                "residual_data", "residual_adequacy", "in_window",
            ])
            for i in range(len(test.stress)):
                writer.writerow([
                    test.time[i],
                    test.strain[i],
                    test.strain_rate[i],
                    test.T_star[i],
                    test.stress[i],
                    sigma_nn[i],
                    sigma_jc[i],
                    sigma_nn[i] - test.stress[i],
                    sigma_nn[i] - sigma_jc[i],
                    int(mask[i]),
                ])
