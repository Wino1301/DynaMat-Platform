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

import copy
import csv
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from .._elastic import elastic_cap_array
from .surface_gate import evaluate_surface_gate, profile_for_model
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

#: The validation set's pair of the two assessment CSVs (H34): its tests'
#: rows and their aggregate, beside ``per_test_metrics.csv`` /
#: ``material_summary.csv`` of the training tests.
_VALIDATION_PER_TEST_CSV = "validation_per_test_metrics.csv"
_VALIDATION_SUMMARY_CSV = "validation_summary.csv"


def _scatter(values: np.ndarray, mask: np.ndarray, n: int) -> np.ndarray:
    """Place windowed ``values`` back into a full-length NaN array.

    The inverse of ``array[mask]``.  Model predictions are computed on
    the assessment window only, but the array bundle and the residual
    CSV keep one row per sample so a consumer can plot the full
    trajectory with the window highlighted.  NaN is what fills the
    gap — the honest value for a quantity the model does not define
    there, and one that matplotlib breaks lines at and excludes from
    autoscale rather than plotting as signal.

    Parameters
    ----------
    values : numpy.ndarray
        Windowed values, length ``mask.sum()``.
    mask : numpy.ndarray
        Boolean assessment-window mask of length ``n``.
    n : int
        Full trace length.

    Returns
    -------
    numpy.ndarray
        Length-``n`` float array, ``values`` at ``mask`` and ``nan``
        elsewhere.
    """
    full = np.full(n, np.nan, dtype=float)
    full[mask] = values
    return full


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

    Every array is full trace length.  The split is by *provenance*:

    - **Measured** — ``time``, ``strain``, ``strain_rate``, ``T_star``,
      ``sigma_obs`` — finite everywhere.  So is ``in_window``, the 0/1
      assessment-window flag.
    - **Model-derived** — ``sigma_nn``, ``sigma_model``,
      ``residual_data``, ``residual_adequacy`` — **NaN outside the
      window**.

    The NaN is not squeamishness about extrapolation.  Out of window a
    prediction is outside the model's domain of *definition*, not
    merely outside its trained box: an SHPB trace ends with the strain
    rate decayed to zero at constant strain, and a flow-stress surface
    σ(ε, ε̇, T) monotone in ε has no mechanism to represent unloading.
    Filling those samples with a number invites reading it as signal —
    which is exactly what happened before 2026-08-07, when the tail of
    ``DYNML_SS316_0009`` plotted a flat 4594.8 MPa against a peak
    observed stress of 1070.9.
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
    # The dataset's validation tests (H34), scored like ``per_test``;
    # empty / ``None`` when the dataset holds none out.
    validation_per_test: list[TestMetrics]
    validation_summary: dict[str, float | int | None] | None
    validation_per_test_arrays: dict[str, PerTestArrays]


class ModelAssessor:
    """Compute per-test + aggregate assessment metrics for a PINN model.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network in eval mode (assessor calls ``.eval()`` defensively).
    parameter_layer : ParameterLayer
        Trained parameter layer in eval mode.  Its ``model`` descriptor
        also selects the Surface Physicality gate's threshold profile —
        see :func:`~.surface_gate.profile_for_model`.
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

    **The network is never queried outside that window.**  :meth:`assess`
    builds its input tensors from the masked slice and scatters the
    results back through :func:`_scatter`, leaving NaN elsewhere.  Until
    2026-08-07 it evaluated the full trace and stored the result, which
    put a fabricated number on every out-of-window sample: an SHPB tail
    sits at constant strain with the rate decayed to zero, and
    ``_normalize_inputs`` clamps that to 1 /s — on the SS316 campaign
    (rate box ``[964.7, 4743.5]`` /s) that is ``x = -4.31``, 4.3 axis
    widths below the box, where the ``f_rate`` branch folds.  Test
    ``DYNML_SS316_0009`` on run 001 plotted a flat 4594.8 MPa there
    against a peak observed stress of 1070.9, and the Residual Overlay
    page autoscaled to it.

    Every metric already reduced over the masked slice, so masking the
    inputs changed *which* points are evaluated, not how they are
    reduced.  The reported numbers are not bit-identical to the old
    path, though: a float32 GEMM accumulates in a different order for a
    12 965-row batch than for the 25 000-row one it used to see.
    Measured on ``DYNML_SS316_0009`` / run 001, the shift is 3.7e-4 MPa
    on predictions near 1000 MPa (3.7e-7 relative) and 2.8e-8 MPa on
    the reported RMSE (3.7e-10 relative) — reassociation noise, an
    order below anything the campaign reports.  Do not pin an exact
    equality against pre-2026-08-07 CSVs; compare with a tolerance.

    What changed materially is that the array bundle and the residual
    CSV stopped carrying the fabrication.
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
        IQR across tests and writes the two summary CSVs.  The
        dataset's validation tests (``validation_tests``, held out of
        training) are scored the same way and aggregated apart, into
        ``validation_per_test_metrics.csv`` / ``validation_summary.csv``.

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
            plus ``n_tests`` and — when the gate evaluates — the
            ``surface_``-prefixed physicality criteria from
            :func:`~.surface_gate.evaluate_surface_gate` together with
            the ``surface_profile`` / ``surface_profile_version``
            strings naming the thresholds that judged them (absent
            keys mean "gate unknown", not "gate failed").  It also
            carries ``surface_phase1_thermal_ratio`` whenever the run
            folder holds a readable ``phase1_end`` checkpoint (see
            :meth:`_phase1_thermal_ratio`).
            ``per_test_arrays`` is keyed by raw
            ``test_id`` and mirrors the residual CSV column layout
            one-for-one — see :class:`PerTestArrays`.
        """
        self.network.eval()
        self.parameter_layer.eval()

        per_test: list[TestMetrics] = []
        per_test_arrays: dict[str, PerTestArrays] = {}
        for test in self.dataset.tests:
            metrics, per_test_arrays[test.test_id] = self._assess_test(test)
            per_test.append(metrics)
        # The held-out tests, scored the same way and kept apart: they are
        # the card's validation set (dqv:computedOn), not its fit.
        validation_per_test: list[TestMetrics] = []
        validation_arrays: dict[str, PerTestArrays] = {}
        for test in getattr(self.dataset, "validation_tests", None) or ():
            metrics, validation_arrays[test.test_id] = self._assess_test(test)
            validation_per_test.append(metrics)

        # Aggregate: median ± IQR
        summary = self._aggregate(per_test)

        # Surface physicality gate — the seed-screening criteria the
        # ensemble merge reads off the card's DQV measurements.  A gate
        # failure is a *finding* (degenerate surface), so it never blocks
        # assessment; an evaluation *error* (degenerate dataset, checkpoint
        # mismatch) is logged and the surface_ keys are simply absent,
        # which downstream consumers treat as "gate unknown".
        #
        # The profile comes from the calibrated model: the thresholds
        # were all fit on Johnson-Cook campaigns and two do not transfer,
        # so scoring a Zerilli-Armstrong surface against them rejected
        # 116 of 116 ZA runs — every one the operator had accepted on
        # surface review included.  Every MEASURED value is
        # profile-independent; only ``gate_passed`` moves.
        #
        # ``getattr`` rather than attribute access: a real ParameterLayer
        # always carries ``model``, but surrogate layers (tests, notebook
        # stubs) do not, and an identity we cannot read is the resolver's
        # documented ``None`` input — not a reason to discard fifteen
        # MEASURED values, every one of them profile-independent.
        try:
            profile = profile_for_model(
                getattr(self.parameter_layer, "model", None),
            )
            gate = evaluate_surface_gate(
                self.network, self.dataset, device=str(self.device),
                profile=profile, parameter_layer=self.parameter_layer,
            )
        except Exception:  # noqa: BLE001 — a diagnostic must never sink
            # the assessment: the gate decomposes SeparableNetwork
            # internals, so a surrogate network (tests, notebook stubs)
            # fails with arbitrary exception types.  Logged with
            # traceback; absent surface_ keys are the "gate unknown"
            # signal downstream.
            logger.warning(
                "Surface gate evaluation failed; surface_ metrics omitted.",
                exc_info=True,
            )
        else:
            summary.update({f"surface_{k}": v for k, v in gate.items()})
            # A stored verdict is only interpretable with the thresholds
            # that produced it: the card writer turns these two strings
            # into the card's dyn:usedSurfaceProfile link.  Stamped only
            # when the gate evaluated — a "gate unknown" run must not
            # carry a profile claim.
            summary["surface_profile"] = profile.name
            summary["surface_profile_version"] = profile.version

        validation_summary = (
            self._aggregate(validation_per_test) if validation_per_test else None
        )

        # Report-only, and not part of the gate: how the run left the
        # data-only phase.  It is read off the run's own phase1_end
        # checkpoint, not the deliverable, so it is there whatever stage
        # the run exports and a re-assessment of an exported folder
        # reproduces it.
        phase1_ratio = self._phase1_thermal_ratio()
        if phase1_ratio is not None:
            summary["surface_phase1_thermal_ratio"] = phase1_ratio

        # Write outputs
        self._write_per_test_csv(per_test)
        self._write_summary_csv(summary)
        if validation_summary is not None:
            self._write_per_test_csv(validation_per_test, _VALIDATION_PER_TEST_CSV)
            self._write_summary_csv(validation_summary, _VALIDATION_SUMMARY_CSV)

        logger.info(
            "Assessed %d tests → %s/{per_test_metrics,material_summary}.csv%s",
            len(per_test), self.assessment_dir,
            f" + {len(per_test)} residual CSVs" if self.write_residuals else "",
        )

        return {
            "per_test": per_test,
            "summary": summary,
            "per_test_arrays": per_test_arrays,
            "validation_per_test": validation_per_test,
            "validation_summary": validation_summary,
            "validation_per_test_arrays": validation_arrays,
        }

    def _assess_test(self, test) -> tuple[TestMetrics, "PerTestArrays"]:
        """Score the model on one test: its metrics row and its array bundle.

        The same for a training test and a held-out (validation) one, so
        the two sets of metrics compare like for like.  Writes the
        test's residual CSV when :attr:`write_residuals` is set.
        """
        sigma_obs = test.stress  # numpy, MPa

        # Assessment window -> w_point > 0 -> all points.  The rule
        # lives on TestData so the writers that report a per-test
        # strain rate reduce over exactly this window too.
        mask = test.assessment_mask

        # Evaluate on the window ONLY.  Outside it the models are not
        # merely unsupervised, they are undefined: an SHPB trace ends
        # with the strain rate decayed to zero at constant strain, and
        # ``_normalize_inputs`` clamps that to 1 /s — several axis
        # widths below the network's rate box, where the f_rate branch
        # runs off its [0, 1] axis and folds.  See the class Notes.
        eps = torch.tensor(
            test.strain[mask], dtype=torch.float32, device=self.device,
        )
        edot = torch.tensor(
            test.strain_rate[mask], dtype=torch.float32, device=self.device,
        )
        Ts = torch.tensor(
            test.T_star[mask], dtype=torch.float32, device=self.device,
        )

        nn_pred = self.network(eps, edot, Ts).cpu().numpy()
        jc_pred = self.parameter_layer(eps, edot, Ts).cpu().numpy()

        # Elastic cap via the shared helper (single source of
        # truth for the σ = min(E·ε, σ_model) rule across the PINN).
        nn_pred = elastic_cap_array(nn_pred, test.strain[mask], self.E_mpa)
        jc_pred = elastic_cap_array(jc_pred, test.strain[mask], self.E_mpa)

        # Full-length views for the array bundle / CSV, NaN where the
        # models have nothing to say.
        n_pts = len(sigma_obs)
        sigma_nn = _scatter(nn_pred, mask, n_pts)
        sigma_model = _scatter(jc_pred, mask, n_pts)

        obs = sigma_obs[mask]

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

        # In-memory array bundle — always built so the wizard's
        # Residual Overlay page can render without disk I/O.  Same
        # 10-column contract as :attr:`RESIDUAL_COLS`; the CSV
        # writer just dumps these arrays row-wise when enabled.
        arrays: PerTestArrays = {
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
        return metrics, arrays

    def _phase1_thermal_ratio(self) -> float | None:
        """The run's Phase-1 temperature-branch ratio, from its checkpoint.

        Loads ``*checkpoint_phase1_end.pt`` from :attr:`output_dir` into
        a copy of the assessed network (same run, so same architecture
        and box) and reads
        :meth:`~dynamat.models.calibration.pinn.core.network.SeparableNetwork.temperature_branch_ratio`.
        That is the trainer's reading at the end of Phase 1 (see
        ``PHASE1_THERMAL_RATIO_LIMIT`` in ``core.training``).

        Returns
        -------
        float or None
            ``None`` when there is no such checkpoint, it cannot be
            loaded, or the ratio is undefined.  An absent key means
            "unknown".
        """
        paths = sorted(self.output_dir.glob("*checkpoint_phase1_end.pt"))
        if not paths:
            return None
        try:
            payload = torch.load(
                paths[0], map_location=self.device, weights_only=False,
            )
            network = copy.deepcopy(self.network)
            network.load_state_dict(payload["network_state"])
            ratio = float(network.temperature_branch_ratio())
        except Exception:  # noqa: BLE001 — a diagnostic must never sink
            # the assessment (surrogate networks, foreign checkpoints).
            logger.warning(
                "Phase-1 temperature-branch ratio could not be read from "
                "%s; omitted.", paths[0].name, exc_info=True,
            )
            return None
        return ratio if math.isfinite(ratio) else None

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

    def _write_per_test_csv(
        self, per_test: list[dict], name: str = "per_test_metrics.csv",
    ) -> None:
        """Write ``per_test_metrics.csv`` (one row per test), or *name*."""
        path = self.assessment_dir / name
        if not per_test:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=per_test[0].keys())
            writer.writeheader()
            writer.writerows(per_test)

    def _write_summary_csv(
        self, summary: dict, name: str = "material_summary.csv",
    ) -> None:
        """Write ``material_summary.csv`` (single aggregate row), or *name*."""
        path = self.assessment_dir / name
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

        The four model-derived columns (``sigma_nn``, ``sigma_model``,
        ``residual_data``, ``residual_adequacy``) write ``nan`` on
        out-of-window rows, where the models are undefined — see
        :class:`PerTestArrays`.  Readers should filter on ``in_window``;
        pandas parses the empty cells as NaN and a plain ``float()``
        accepts the literal ``'nan'``.  The measured columns are finite
        on every row.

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
