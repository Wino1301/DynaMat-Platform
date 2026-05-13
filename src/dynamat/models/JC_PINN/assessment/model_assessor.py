"""ModelAssessor: per-test and aggregate quality metrics for a trained JC-PINN.

Role
----
Post-training fit-quality + JC-adequacy assessment.  Given a trained
:class:`SeparableNetwork` + :class:`JCParameterLayer` and the
:class:`CalibrationDataset` they were calibrated on, computes:

- **Fit quality** (per test): RMSE, NRMSE, Lin's Concordance
  Correlation Coefficient (CCC), mean bias, max absolute error,
  lag-1 residual autocorrelation ρ_e.
- **JC adequacy** (per test): the residual ``r(t) = σ̂_NN − σ_JC``
  measures how well the closed-form JC equation captures the network's
  surface.  Yields RMSE_r, ``adequacy_ratio = RMSE_r / RMSE``, and
  lag-1 autocorrelation ρ_r.
- **Aggregate**: median ± IQR across all tests for every metric.

Outputs three CSV families under ``output_dir/assessment/``:

- ``per_test_metrics.csv`` — one row per test with 9 numeric metrics
  + 4 identifier / count columns.
- ``material_summary.csv`` — single-row aggregate (median + IQR).
- ``residuals/{test_id}_residual.csv`` — per-test residual time series
  (one row per time sample) for diagnostic plotting.

Ontology Terms
--------------
None directly — outputs are CSV artifacts referenced as
:class:`dyn:AnalysisFile` instances by downstream RDF writers.  The
fit-quality metrics produced here populate
:class:`dqv:QualityMeasurement` blank nodes attached to the
:class:`dyn:JCParameterCard` by
:mod:`dynamat.models.calibration_io.ttl_writer`.

Related Modules
---------------
- :mod:`dynamat.models.JC_PINN.core.network` — :class:`SeparableNetwork`.
- :mod:`dynamat.models.JC_PINN.core.jc_layer` — :class:`JCParameterLayer`.
- :mod:`dynamat.models.JC_PINN.assessment.uncertainty` — companion
  Hessian-SE assessor (different concern: parameter uncertainty rather
  than fit quality).
- :mod:`dynamat.models.JC_PINN.assessment.surfaces` — companion
  surface CSV generator (consumes the same trained models).
- :mod:`dynamat.models.JC_PINN.ensemble.runner` — calls this assessor
  once per seed; the GUI worker calls it once per single-seed run.

Public API
----------
- :class:`ModelAssessor`
"""

import csv
import logging
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from .._elastic import elastic_cap_array

if TYPE_CHECKING:
    from dynamat.models.JC_PINN.core.jc_layer import JCParameterLayer
    from dynamat.models.JC_PINN.core.network import SeparableNetwork
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)


class TestMetrics(TypedDict):
    """Per-test row written to ``per_test_metrics.csv``.

    Four identifiers + nine numeric metrics; consumers indexing into
    this dict get IDE completion on the field set.
    """

    test_id: str
    specimen_id: str
    n_points: int
    strain_rate_mean: float
    RMSE: float
    NRMSE: float
    CCC: float
    mean_bias: float
    max_abs_error: float
    rho_e: float
    RMSE_r: float
    adequacy_ratio: float
    rho_r: float


class AssessmentResult(TypedDict):
    """Shape of the dict returned by :meth:`ModelAssessor.assess`."""

    per_test: list[TestMetrics]
    summary: dict[str, float | int | None]


class ModelAssessor:
    """Compute per-test + aggregate assessment metrics for a JC-PINN.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network in eval mode (assessor calls ``.eval()`` defensively).
    jc_layer : JCParameterLayer
        Trained JC layer in eval mode.
    dataset : CalibrationDataset
        Source dataset; iterates ``dataset.tests`` and consumes each
        test's ``strain``, ``strain_rate``, ``T_star``, ``stress``,
        ``time``, ``w_point`` fields plus optional
        ``assessment_start`` / ``assessment_end`` window indices.
    output_dir : pathlib.Path or str
        Root output directory; assessor writes under
        ``output_dir/assessment/``.
    device : str, default "cpu"
        Torch device identifier.
    elastic_modulus : float or None, default None
        Specimen elastic modulus in MPa.  When provided, both NN and
        JC predictions are capped at the elastic limit
        ``E·max(ε, 0)`` — keeps the NN from drawing beyond the
        physical yield surface during the sub-elastic regime.

    Attributes
    ----------
    assessment_dir, residuals_dir : Path
        Resolved output subdirectories; created on construction.
    E_mpa : float or None
        Stored elastic modulus (alias).

    Notes
    -----
    The assessment window precedence is:

    1. Test-level ``assessment_start`` / ``assessment_end`` (set by
       the loader's DQV science-window logic).
    2. ``w_point > 0`` mask (loading window) — fallback when no DQV
       window is present.
    3. All points — fallback when both above yield empty masks.

    All assess-window slicing happens inside :meth:`assess`; the
    per-test residual CSV captures the *full* time series with the
    window mask in the ``in_window`` column for downstream plotting.
    """

    #: Column ordering for ``residuals/{test_id}_residual.csv``.
    #: Long format — one row per time sample with the assessment
    #: window flagged via ``in_window``.
    RESIDUAL_COLS: tuple[str, ...] = (
        "time", "strain", "strain_rate", "T_star",
        "sigma_obs", "sigma_nn", "sigma_jc",
        "residual_data", "residual_adequacy", "in_window",
    )

    def __init__(
        self,
        network: "SeparableNetwork",
        jc_layer: "JCParameterLayer",
        dataset: "CalibrationDataset",
        output_dir: Path | str,
        device: str = "cpu",
        elastic_modulus: float | None = None,
    ) -> None:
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
    def assess(self) -> AssessmentResult:
        """Run full assessment and write CSV outputs.

        Iterates every test in the dataset, computes fit-quality + JC
        adequacy metrics, writes per-test residual CSVs, then
        aggregates median ± IQR across tests and writes the two
        summary CSVs.

        Returns
        -------
        AssessmentResult
            ``{"per_test": list[TestMetrics], "summary": dict}``.
            Each ``per_test`` row carries 9 numeric metrics + 4
            identifier / count columns (``test_id``, ``specimen_id``,
            ``n_points``, ``strain_rate_mean``).  ``summary`` carries
            ``{key}_median`` + ``{key}_iqr`` for every numeric metric
            plus ``n_tests``.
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

            # Elastic cap via the shared helper (single source of
            # truth for the σ = min(E·ε, σ_model) rule across JC-PINN).
            sigma_nn = elastic_cap_array(sigma_nn, test.strain, self.E_mpa)
            sigma_jc = elastic_cap_array(sigma_jc, test.strain, self.E_mpa)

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

        logger.info(
            "Assessed %d tests → %s/{per_test_metrics,material_summary}.csv "
            "+ %d residual CSVs",
            len(per_test), self.assessment_dir, len(per_test),
        )

        return {"per_test": per_test, "summary": summary}

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _concordance_correlation(pred: np.ndarray, obs: np.ndarray) -> float:
        """Lin's Concordance Correlation Coefficient.

        ``CCC = 2·cov(pred, obs) / (var(pred) + var(obs) + (mean(pred) − mean(obs))²)``.
        Equals 1 for perfect agreement, 0 for no concordance, −1 for
        perfect anticorrelation.  Stricter than Pearson correlation
        because the mean-difference term penalises bias.

        Returns ``0.0`` for fewer than 2 points and ``1.0`` for the
        degenerate case where the denominator collapses to numerical
        zero (both signals constant).
        """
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
        """Lag-1 autocorrelation of residuals.

        Diagnostic for whether residuals carry serial structure (a
        well-fit model should produce ~uncorrelated residuals; |ρ|
        close to 1 signals systematic miss).  Returns ``0.0`` for
        fewer than 3 points or when residuals are identically zero.
        """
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

    def _aggregate(
        self, per_test: list[TestMetrics],
    ) -> dict[str, float | int | None]:
        """Compute median ± IQR across tests for every numeric metric.

        Aggregates the 9 numeric metrics (RMSE / NRMSE / CCC / mean_bias
        / max_abs_error / rho_e / RMSE_r / adequacy_ratio / rho_r);
        identifiers (test_id, specimen_id) and counts (n_points,
        strain_rate_mean) are not aggregated.  Empty ``per_test``
        produces ``None`` for every ``_median``/``_iqr`` pair and
        ``n_tests=0``.
        """
        summary: dict[str, float | int | None] = {}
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

    def _write_per_test_csv(self, per_test: list[dict]) -> None:
        """Write ``per_test_metrics.csv`` (one row per test)."""
        path = self.assessment_dir / "per_test_metrics.csv"
        if not per_test:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=per_test[0].keys())
            writer.writeheader()
            writer.writerows(per_test)

    def _write_summary_csv(self, summary: dict) -> None:
        """Write ``material_summary.csv`` (single aggregate row)."""
        path = self.assessment_dir / "material_summary.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary.keys())
            writer.writeheader()
            writer.writerow(summary)

    def _write_residual_csv(
        self,
        test,
        sigma_nn: np.ndarray,
        sigma_jc: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        """Write ``residuals/{test_id}_residual.csv`` (full time series).

        Captures every sample (not just window-masked ones) with the
        ``in_window`` column flagging the assessment window — lets
        downstream plotting tools render full-trajectory residuals
        with the science window highlighted.  Schema =
        :attr:`RESIDUAL_COLS`.

        Parameters
        ----------
        test : TestData
            One element of ``CalibrationDataset.tests``; structural
            interface (read access to ``test_id`` + numpy attributes
            ``time``, ``strain``, ``strain_rate``, ``T_star``,
            ``stress``, ``w_point``).
        sigma_nn, sigma_jc : np.ndarray
            Predicted stress from the network and JC layer over the
            full test time series.
        mask : np.ndarray
            Boolean mask flagging the assessment window; written to
            the ``in_window`` column as 0/1.
        """
        test_label = test.test_id.replace("-", "_").replace(" ", "_")
        path = self.residuals_dir / f"{test_label}_residual.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.RESIDUAL_COLS)
            writer.writeheader()
            for i in range(len(test.stress)):
                writer.writerow({
                    "time": test.time[i],
                    "strain": test.strain[i],
                    "strain_rate": test.strain_rate[i],
                    "T_star": test.T_star[i],
                    "sigma_obs": test.stress[i],
                    "sigma_nn": sigma_nn[i],
                    "sigma_jc": sigma_jc[i],
                    "residual_data": sigma_nn[i] - test.stress[i],
                    "residual_adequacy": sigma_nn[i] - sigma_jc[i],
                    "in_window": int(mask[i]),
                })
