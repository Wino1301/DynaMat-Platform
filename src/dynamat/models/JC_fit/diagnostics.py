"""Per-test and aggregate quality metrics for the simplified JC fit.

Metric functions reimplemented in pure NumPy (no torch dependency).
Matches JC_PINN/assessment.py:121-166 for the non-adequacy metrics.
"""

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .jc_model import PARAM_NAMES, jc_stress

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Standalone metric functions
# ------------------------------------------------------------------

def rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((pred - obs) ** 2)))


def nrmse(pred: np.ndarray, obs: np.ndarray) -> float:
    """Normalized RMSE (by observed range)."""
    obs_range = float(np.max(obs) - np.min(obs))
    if obs_range < 1e-12:
        return 0.0
    return rmse(pred, obs) / obs_range


def concordance_correlation(pred: np.ndarray, obs: np.ndarray) -> float:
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


def mean_bias(pred: np.ndarray, obs: np.ndarray) -> float:
    """Mean bias (pred - obs)."""
    return float(np.mean(pred - obs))


def max_abs_error(pred: np.ndarray, obs: np.ndarray) -> float:
    """Maximum absolute error."""
    return float(np.max(np.abs(pred - obs)))


def autocorrelation_lag1(residuals: np.ndarray) -> float:
    """Lag-1 autocorrelation of residuals."""
    if len(residuals) < 3:
        return 0.0
    r = residuals - np.mean(residuals)
    denom = np.sum(r ** 2)
    if denom < 1e-12:
        return 0.0
    return float(np.sum(r[:-1] * r[1:]) / denom)


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------

@dataclass
class DiagnosticsResult:
    """Assessment results for a JC fit."""
    per_test: List[Dict]
    summary: Dict
    dqv_metrics: List[Dict]


# ------------------------------------------------------------------
# Core assessment function
# ------------------------------------------------------------------

def assess_fit(
    params: Dict[str, float],
    dataset,
    output_dir: Optional[Path] = None,
) -> DiagnosticsResult:
    """Compute per-test and aggregate quality metrics for a JC fit.

    Args:
        params: Dict with keys A, B, n, C, m.
        dataset: CalibrationDataset with .tests.
        output_dir: If provided, write CSVs to output_dir/assessment/.

    Returns:
        DiagnosticsResult with per_test metrics, summary, and DQV metric list.
    """
    params_array = np.array([params[p] for p in PARAM_NAMES])
    edot_ref = getattr(dataset, "edot_ref", 1.0)

    per_test = []
    for test in dataset.tests:
        sigma_jc = jc_stress(
            params_array, test.strain, test.strain_rate, test.T_star, edot_ref
        )

        # Apply science window mask
        mask = test.w_point > 0
        if not np.any(mask):
            mask = np.ones(len(test.stress), dtype=bool)

        obs = test.stress[mask]
        pred = sigma_jc[mask]

        e = pred - obs
        metrics = {
            "test_id": test.test_id,
            "specimen_id": test.specimen_id,
            "n_points": int(np.sum(mask)),
            "strain_rate_mean": float(np.mean(np.abs(test.strain_rate[mask]))),
            "RMSE": rmse(pred, obs),
            "NRMSE": nrmse(pred, obs),
            "CCC": concordance_correlation(pred, obs),
            "mean_bias": mean_bias(pred, obs),
            "max_abs_error": max_abs_error(pred, obs),
            "rho_e": autocorrelation_lag1(e),
        }
        per_test.append(metrics)

    # Aggregate: median +/- IQR
    summary = _aggregate(per_test)

    # Build DQV metric list
    dqv = _build_dqv_metrics(summary)

    # Write CSVs if output_dir provided
    if output_dir is not None:
        _write_csvs(per_test, summary, dataset, params_array, edot_ref, Path(output_dir))

    return DiagnosticsResult(per_test=per_test, summary=summary, dqv_metrics=dqv)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _aggregate(per_test: List[Dict]) -> Dict:
    """Compute median +/- IQR across tests."""
    numeric_keys = [
        "RMSE", "NRMSE", "CCC", "mean_bias", "max_abs_error", "rho_e",
    ]
    summary = {}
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


def _build_dqv_metrics(summary: Dict) -> List[Dict]:
    """Build DQV metric dicts from summary for TTL writer."""
    mapping = [
        ("RMSE_median", "dyn:RMSEMetric"),
        ("NRMSE_median", "dyn:NRMSEMetric"),
        ("CCC_median", "dyn:CCCMetric"),
        ("mean_bias_median", "dyn:MeanBiasMetric"),
        ("max_abs_error_median", "dyn:MaxAbsErrorMetric"),
        ("rho_e_median", "dyn:ResidualAutocorrDataMetric"),
    ]
    metrics = []
    for key, uri in mapping:
        val = summary.get(key)
        if val is not None:
            metrics.append({"metric_uri": uri, "value": val})
    return metrics


def _write_csvs(
    per_test: List[Dict],
    summary: Dict,
    dataset,
    params_array: np.ndarray,
    edot_ref: float,
    output_dir: Path,
):
    """Write assessment CSVs and per-test residual files."""
    assessment_dir = output_dir / "assessment"
    residuals_dir = assessment_dir / "residuals"
    residuals_dir.mkdir(parents=True, exist_ok=True)

    # Per-test summary CSV
    if per_test:
        path = assessment_dir / "per_test_metrics.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=per_test[0].keys())
            writer.writeheader()
            writer.writerows(per_test)

    # Material summary CSV
    path = assessment_dir / "material_summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary.keys())
        writer.writeheader()
        writer.writerow(summary)

    # Per-test residual CSVs
    for test in dataset.tests:
        sigma_jc = jc_stress(
            params_array, test.strain, test.strain_rate, test.T_star, edot_ref
        )
        mask = test.w_point > 0
        if not np.any(mask):
            mask = np.ones(len(test.stress), dtype=bool)

        test_label = test.test_id.replace("-", "_").replace(" ", "_")
        path = residuals_dir / f"{test_label}_residual.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "time", "strain", "strain_rate", "T_star",
                "sigma_obs", "sigma_jc", "residual", "in_window",
            ])
            for i in range(len(test.stress)):
                w.writerow([
                    test.time[i], test.strain[i], test.strain_rate[i],
                    test.T_star[i], test.stress[i], sigma_jc[i],
                    sigma_jc[i] - test.stress[i], int(mask[i]),
                ])
