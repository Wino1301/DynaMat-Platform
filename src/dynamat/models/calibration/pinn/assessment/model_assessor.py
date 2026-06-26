"""ModelAssessor: per-test and aggregate quality metrics for a trained PINN model.

Role
----
Post-training fit-quality + JC-adequacy assessment.  Given a trained
:class:`SeparableNetwork` + :class:`ParameterLayer` and the
:class:`CalibrationDataset` they were calibrated on, computes:

- **Fit quality** (per test): RMSE, NRMSE, Lin's Concordance
  Correlation Coefficient (CCC), mean bias, max absolute error,
  lag-1 residual autocorrelation ρ_e.
- **JC adequacy** (per test): the residual ``r(t) = σ̂_NN − σ_JC``
  measures how well the closed-form JC equation captures the network's
  surface.  Yields RMSE_r, ``adequacy_ratio = RMSE_r / RMSE``, and
  lag-1 autocorrelation ρ_r.
- **Aggregate**: median ± IQR across all tests for every metric.

Outputs two CSV families under ``output_dir/assessment/``:

- ``per_test_metrics.csv`` — one row per test with 9 numeric metrics
  + 4 identifier / count columns.
- ``material_summary.csv`` — single-row aggregate (median + IQR).

A third family — ``residuals/{test_id}_residual.csv`` per-test
time-series CSVs — is **opt-in** via the ``write_residuals=True``
constructor flag (default ``False``).  When the flag is off the
per-test arrays are still computed and returned on the
:class:`AssessmentResult` ``per_test_arrays`` field so the GUI's
Residual Overlay page (and other downstream consumers) can render
them in-memory without paying the per-test CSV cost on every run.
Persisting them is reserved for users who want post-hoc disk-backed
audit access and is opted into at Export time via a checkbox; the
notebook caller flips the flag explicitly because its post-run cells
read the CSVs back from disk.

Ontology Terms
--------------
None directly — outputs are CSV artifacts referenced as
:class:`dyn:AnalysisFile` instances by downstream RDF writers.  The
fit-quality metrics produced here populate
:class:`dqv:QualityMeasurement` blank nodes attached to the
:class:`dyn:JCParameterCard` by
:mod:`dynamat.models.calibration.io.ttl_writer`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.network` — :class:`SeparableNetwork`.
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` — :class:`ParameterLayer`.
- :mod:`dynamat.models.calibration.pinn.assessment.uncertainty` — companion
  Hessian-SE assessor (different concern: parameter uncertainty rather
  than fit quality).
- :mod:`dynamat.models.calibration.pinn.assessment.surfaces` — companion
  surface CSV generator (consumes the same trained models).
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — calls this assessor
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
from ...io._metrics import (
    autocorrelation_lag1,
    concordance_correlation,
    max_abs_error,
    mean_bias,
    nrmse as _nrmse,
    rmse as _rmse,
)

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.core.parameter_layer import ParameterLayer
    from dynamat.models.calibration.pinn.core.network import SeparableNetwork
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


class PerTestArrays(TypedDict):
    """Per-test array bundle returned on :class:`AssessmentResult`.

    Mirrors the column layout of the per-test residual CSV
    (:attr:`ModelAssessor.RESIDUAL_COLS`) one-for-one so the GUI's
    Residual Overlay page can render the overlay directly from arrays
    in memory rather than re-parsing a freshly-written CSV — same
    semantic contract, just RAM-resident.  Held for every test
    regardless of the ``write_residuals`` flag; persistence to disk is
    opt-in (Export-page checkbox) while the in-memory cache is
    always-on so the wizard's drill-down works without I/O.
    """

    time: np.ndarray
    strain: np.ndarray
    strain_rate: np.ndarray
    T_star: np.ndarray
    sigma_obs: np.ndarray
    sigma_nn: np.ndarray
    sigma_model: np.ndarray
    residual_data: np.ndarray
    residual_adequacy: np.ndarray
    in_window: np.ndarray


class AssessmentResult(TypedDict):
    """Shape of the dict returned by :meth:`ModelAssessor.assess`.

    ``per_test_arrays`` was added when residual-CSV emission became
    opt-in: downstream consumers (the wizard's Residual Overlay page)
    used to read the per-test CSVs from disk, but now read from this
    dict directly — keyed by ``test_id`` (raw, not slugged) — so the
    wizard works whether or not ``write_residuals=True`` was passed.
    """

    per_test: list[TestMetrics]
    summary: dict[str, float | int | None]
    per_test_arrays: dict[str, PerTestArrays]


class ModelAssessor:
    """Compute per-test + aggregate assessment metrics for a PINN model.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network in eval mode (assessor calls ``.eval()`` defensively).
    parameter_layer : ParameterLayer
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
    write_residuals : bool, default False
        Whether to persist ``residuals/{test_id}_residual.csv`` for
        each test.  Off by default — the wizard renders the overlay
        directly from the :class:`AssessmentResult` ``per_test_arrays``
        dict and only writes the CSVs when the user opts in at Export
        time.  Notebook callers that read the CSVs back from disk
        should pass ``True`` explicitly.  The arrays are computed and
        returned either way; only the disk write is gated.

    Attributes
    ----------
    assessment_dir, residuals_dir : Path
        Resolved output subdirectories.  ``assessment_dir`` is created
        unconditionally (``per_test_metrics.csv`` + ``material_summary.csv``
        always land there).  ``residuals_dir`` is created only when
        ``write_residuals=True`` so default runs leave the destination
        tree free of empty stubs.
    E_mpa : float or None
        Stored elastic modulus (alias).
    write_residuals : bool
        Stored flag — read by :meth:`assess` to gate
        :meth:`_write_residual_csv`.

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
        "sigma_obs", "sigma_nn", "sigma_model",
        "residual_data", "residual_adequacy", "in_window",
    )

    def __init__(
        self,
        network: "SeparableNetwork",
        parameter_layer: "ParameterLayer",
        dataset: "CalibrationDataset",
        output_dir: Path | str,
        device: str = "cpu",
        elastic_modulus: float | None = None,
        write_residuals: bool = False,
    ) -> None:
        self.network = network
        self.parameter_layer = parameter_layer
        self.dataset = dataset
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)
        self.E_mpa = elastic_modulus  # MPa or None
        self.write_residuals = write_residuals

        self.assessment_dir = self.output_dir / "assessment"
        self.residuals_dir = self.assessment_dir / "residuals"
        # ``assessment_dir`` always exists because the per_test_metrics
        # + material_summary CSVs land there; ``residuals_dir`` is only
        # created when the opt-in flag is set so default runs leave the
        # destination tree free of empty residuals/ stubs.
        self.assessment_dir.mkdir(parents=True, exist_ok=True)
        if self.write_residuals:
            self.residuals_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def assess(self) -> AssessmentResult:
        """Run full assessment and write CSV outputs.

        Iterates every test in the dataset, computes fit-quality + JC
        adequacy metrics, optionally writes per-test residual CSVs
        (gated by :attr:`write_residuals`), then aggregates median ±
        IQR across tests and writes the two summary CSVs.

        The per-test array bundles are always collected on the
        returned :class:`AssessmentResult` so downstream consumers can
        render the per-test overlay without round-tripping through
        disk; the CSV write is the only behaviour gated by
        :attr:`write_residuals`.

        Returns
        -------
        AssessmentResult
            ``{"per_test": list[TestMetrics], "summary": dict,
            "per_test_arrays": dict[str, PerTestArrays]}``.
            ``per_test`` rows carry 9 numeric metrics + 4 identifier /
            count columns (``test_id``, ``specimen_id``,
            ``n_points``, ``strain_rate_mean``).  ``summary`` carries
            ``{key}_median`` + ``{key}_iqr`` for every numeric metric
            plus ``n_tests``.  ``per_test_arrays`` is keyed by raw
            ``test_id`` and mirrors the residual CSV column layout
            one-for-one — see :class:`PerTestArrays`.
        """
        self.network.eval()
        self.parameter_layer.eval()

        per_test = []
        per_test_arrays: dict[str, PerTestArrays] = {}
        for test in self.dataset.tests:
            eps = torch.tensor(test.strain, dtype=torch.float32, device=self.device)
            edot = torch.tensor(test.strain_rate, dtype=torch.float32, device=self.device)
            Ts = torch.tensor(test.T_star, dtype=torch.float32, device=self.device)
            sigma_obs = test.stress  # numpy, MPa
            w = test.w_point

            sigma_nn = self.network(eps, edot, Ts).cpu().numpy()
            sigma_model = self.parameter_layer(eps, edot, Ts).cpu().numpy()

            # Elastic cap via the shared helper (single source of
            # truth for the σ = min(E·ε, σ_model) rule across the PINN).
            sigma_nn = elastic_cap_array(sigma_nn, test.strain, self.E_mpa)
            sigma_model = elastic_cap_array(sigma_model, test.strain, self.E_mpa)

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
            jc_pred = sigma_model[mask]

            # --- Fit quality ---
            rmse_val = _rmse(nn_pred, obs)
            nrmse_val = _nrmse(nn_pred, obs)
            ccc = concordance_correlation(nn_pred, obs)
            bias = mean_bias(nn_pred, obs)
            max_err = max_abs_error(nn_pred, obs)

            # Residual autocorrelation (data)
            e = nn_pred - obs
            rho_e = autocorrelation_lag1(e)

            # --- JC adequacy ---
            r = nn_pred - jc_pred  # adequacy residual
            rmse_r = float(np.sqrt(np.mean(r ** 2)))
            adequacy_ratio = rmse_r / rmse_val if rmse_val > 0 else 0.0
            rho_r = autocorrelation_lag1(r)

            metrics = {
                "test_id": test.test_id,
                "specimen_id": test.specimen_id,
                "n_points": int(np.sum(mask)),
                "strain_rate_mean": float(np.mean(np.abs(test.strain_rate[mask]))),
                "RMSE": rmse_val,
                "NRMSE": nrmse_val,
                "CCC": ccc,
                "mean_bias": bias,
                "max_abs_error": max_err,
                "rho_e": rho_e,
                "RMSE_r": rmse_r,
                "adequacy_ratio": adequacy_ratio,
                "rho_r": rho_r,
            }
            per_test.append(metrics)

            # In-memory array bundle — always built so the wizard's
            # Residual Overlay page can render without disk I/O.  Same
            # 10-column contract as :attr:`RESIDUAL_COLS`; the CSV
            # writer just dumps these arrays row-wise when enabled.
            per_test_arrays[test.test_id] = {
                "time": np.asarray(test.time),
                "strain": np.asarray(test.strain),
                "strain_rate": np.asarray(test.strain_rate),
                "T_star": np.asarray(test.T_star),
                "sigma_obs": np.asarray(sigma_obs),
                "sigma_nn": np.asarray(sigma_nn),
                "sigma_model": np.asarray(sigma_model),
                "residual_data": np.asarray(sigma_nn) - np.asarray(sigma_obs),
                "residual_adequacy": np.asarray(sigma_nn) - np.asarray(sigma_model),
                "in_window": mask.astype(int),
            }

            if self.write_residuals:
                self._write_residual_csv(test, sigma_nn, sigma_model, mask)

        # Aggregate: median ± IQR
        summary = self._aggregate(per_test)

        # Write outputs
        self._write_per_test_csv(per_test)
        self._write_summary_csv(summary)

        logger.info(
            "Assessed %d tests → %s/{per_test_metrics,material_summary}.csv%s",
            len(per_test), self.assessment_dir,
            f" + {len(per_test)} residual CSVs" if self.write_residuals else "",
        )

        return {
            "per_test": per_test,
            "summary": summary,
            "per_test_arrays": per_test_arrays,
        }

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
        sigma_model: np.ndarray,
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
        sigma_nn, sigma_model : np.ndarray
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
                    "sigma_model": sigma_model[i],
                    "residual_data": sigma_nn[i] - test.stress[i],
                    "residual_adequacy": sigma_nn[i] - sigma_model[i],
                    "in_window": int(mask[i]),
                })
