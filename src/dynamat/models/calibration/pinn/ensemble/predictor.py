"""Ensemble predictor: load N trained checkpoints and produce averaged predictions.

Role
----
Multi-checkpoint inference / aggregation companion to
:class:`EnsembleRunner`.  Where the runner *trains* N seeds end-to-end,
the predictor *loads* N already-trained checkpoints from disk and
produces ensemble-averaged predictions.  Two modes:

- **Mode 1 — aggregate trajectory curve**: each seed's network is
  evaluated along every test's actual ``(ε, ε̇, T*)`` trajectory,
  interpolated onto a common strain grid, then pointwise-median'd
  across seeds.  Captures NN behavior under the experimental
  trajectories the seeds were trained on.
- **Mode 2 — rate-indexed forward table**: each seed runs
  :func:`constitutive_predict` at each prescribed constant strain
  rate (with adiabatic heating); pointwise-median'd across seeds.
  Produces MAT_224 Table 1 — the LS-DYNA-consumable load-curve
  table.

JC parameter aggregation (median ± IQR + median seed selection) is
shared with :class:`EnsembleRunner` via :mod:`._aggregation`.

Outputs (CSV under ``output_dir``):

- ``jc_params_ensemble.csv`` — per-parameter median + IQR + per-seed values.
- ``mode1_aggregate.csv`` — aggregate trajectory curve.
- ``mat224/load_curve_<rate>s.csv`` — per-rate Mode 2 curves.
- ``mat224/mat224_table1_ensemble.csv`` — combined MAT_224 table.

Ontology Terms
--------------
None directly — outputs are CSV artifacts.  The MAT_224 table is the
LS-DYNA solver-consumable form; downstream RDF emission of the
ensemble parameter card is handled by :class:`EnsembleRunner` via
:mod:`dynamat.models.calibration.io.ensemble_writer`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` reconstructs each seed's models.
- :mod:`dynamat.models.calibration.pinn.forward.solver` —
  :func:`constitutive_predict` drives the Mode 2 forward predictions.
- :mod:`dynamat.models.calibration.pinn.forward.inputs` —
  :func:`material_from_dataset` (via ``forward.checkpoint``)
  adapts dataset → :class:`MaterialProperties`.
- :mod:`dynamat.models.calibration.pinn.ensemble._aggregation` —
  :func:`aggregate_params` shared with :class:`EnsembleRunner`.

Public API
----------
- :class:`EnsemblePredictor`
- :class:`EnsemblePrediction`
- :class:`Mode1Curve`
- :class:`Mode2Curve`
"""

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import interp1d

from .._elastic import elastic_cap_array
from ..core.config import TrainingConfig
from ._aggregation import aggregate_params

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Result dataclasses
# ------------------------------------------------------------------

@dataclass
class Mode1Curve:
    """Aggregate stress-strain curve from Mode 1 (trajectory) predictions.

    Each seed's network is evaluated along every test's actual
    ``(ε, ε̇, T*)`` trajectory; results are interpolated onto a
    common strain grid, nanmedian'd across tests within each seed,
    then nanmedian'd / IQR'd across seeds at each grid point.

    Attributes
    ----------
    strain : np.ndarray
        Common strain grid spanning the dataset's strain range,
        shape ``(grid_points,)``.
    stress_median : np.ndarray
        Pointwise median across seeds, MPa, shape ``(grid_points,)``.
    stress_iqr : np.ndarray
        Pointwise IQR across seeds, MPa, shape ``(grid_points,)``.
    n_seeds : int
        Number of seeds contributing to the median.
    n_tests : int
        Number of dataset tests evaluated (per-seed inner median is
        over these).
    """

    strain: np.ndarray           # (N,) common strain grid
    stress_median: np.ndarray    # (N,) pointwise median across seeds
    stress_iqr: np.ndarray       # (N,) pointwise IQR across seeds
    n_seeds: int
    n_tests: int


@dataclass
class Mode2Curve:
    """Single rate forward-prediction curve.

    Attributes
    ----------
    strain : np.ndarray
        Strain trajectory, shape ``(n_eval,)``.
    stress_median : np.ndarray
        Pointwise median across seeds, MPa, shape ``(n_eval,)``.
    stress_iqr : np.ndarray
        Pointwise IQR across seeds, MPa, shape ``(n_eval,)``.
    T_star_median : np.ndarray
        Pointwise median homologous temperature across seeds.
    rate : int
        Strain rate (/s).  Matches the integer keys of
        :attr:`EnsemblePrediction.mode2` — both
        ``EnsemblePrediction.prediction_rates`` and the
        ``mode2`` dict keys are ``int`` (rate_step-aligned).
    """

    strain: np.ndarray
    stress_median: np.ndarray
    stress_iqr: np.ndarray
    T_star_median: np.ndarray
    rate: int


@dataclass
class EnsemblePrediction:
    """Complete ensemble prediction output.

    Combines JC-parameter aggregation, Mode 1 aggregate trajectory
    curve, and Mode 2 rate-indexed forward predictions into a
    single dataclass that downstream consumers
    (:class:`EnsemblePredictor._export*` writers, notebooks) can
    iterate over without managing separate result containers.

    Attributes
    ----------
    jc_params_median : dict[str, float]
        Per-parameter median across seeds (keys ``A`` / ``B`` /
        ``n`` / ``C`` / ``m``).  Produced by
        :func:`_aggregation.aggregate_params`.
    jc_params_iqr : dict[str, float]
        Per-parameter inter-quartile range across seeds.
    per_seed_params : list[dict[str, float]]
        Per-seed raw JC parameter dicts (one per loaded checkpoint,
        same ordering as :attr:`EnsemblePredictor.checkpoint_dirs`
        after successful loads).
    mode1 : Mode1Curve
        Aggregate trajectory curve — see :class:`Mode1Curve`.
    mode2 : dict[int, Mode2Curve]
        Rate-indexed forward-prediction curves.  Keys are strain
        rates in /s, integer-aligned to ``rate_step``; values are
        :class:`Mode2Curve` per-rate consensus curves.
    prediction_rates : list[int]
        Sorted strain rates (/s) used in Mode 2.  Equivalent to
        ``sorted(mode2.keys())``; kept as a separate field for
        ordered access without re-sorting the dict.
    n_seeds : int
        Number of seeds whose checkpoints were successfully loaded
        (may be less than ``len(checkpoint_dirs)`` if files were
        missing).
    median_seed_index : int
        0-based index into ``per_seed_params`` of the seed with the
        smallest IQR-weighted L1 distance from the per-param median
        — same selection rule as in
        :class:`runner.EnsembleResult`.
    """

    # JC parameters
    jc_params_median: dict[str, float]
    jc_params_iqr: dict[str, float]
    per_seed_params: list[dict[str, float]]

    # Mode 1: aggregate curve
    mode1: Mode1Curve

    # Mode 2: rate-indexed table
    mode2: dict[int, Mode2Curve]        # rate → curve
    prediction_rates: list[int]

    # Metadata
    n_seeds: int
    median_seed_index: int              # 0-based index of closest-to-median seed


# ------------------------------------------------------------------
# EnsemblePredictor
# ------------------------------------------------------------------

class EnsemblePredictor:
    """Load N trained checkpoints and produce ensemble-averaged predictions.

    Parameters
    ----------
    dataset : CalibrationDataset
        Dataset from :class:`CalibrationExperimentLoader`; provides
        ``tests``, ``strain_range`` / ``strain_rate_range`` /
        ``T_star_range`` and the optional ``elastic_modulus``
        property consumed by Mode 1's vectorised elastic cap.
    checkpoint_dirs : list[Path]
        Paths to seed output directories.  Each must contain a
        resolvable checkpoint (see ``checkpoint_name``).
    config : TrainingConfig or None, default None
        Optional architecture seed for :func:`load_constitutive_model`.
        When ``None``, architecture metadata is read from each
        checkpoint.
    device : str, default "cpu"
        Torch device identifier.
    checkpoint_name : str or None, default None
        Filename of the checkpoint inside each directory.  ``None``
        resolves per directory: ``checkpoint_best_data.pt`` when
        present, else ``checkpoint_final.pt``.  The best-data
        checkpoint is the deliberate choice for the tabulated
        (MAT_224) surface — it is the network state closest to the
        data before the final anneal smooths the high-strain tail
        toward the analytic head.  Pass an explicit filename to pin
        a specific checkpoint instead.
    """

    #: Per-directory resolution order when ``checkpoint_name`` is None.
    _CHECKPOINT_PREFERENCE: tuple[str, ...] = (
        "checkpoint_best_data.pt",
        "checkpoint_final.pt",
    )

    def __init__(
        self,
        dataset: "CalibrationDataset",
        checkpoint_dirs: list[Path],
        config: TrainingConfig | None = None,
        device: str = "cpu",
        checkpoint_name: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.checkpoint_dirs = [Path(d) for d in checkpoint_dirs]
        self.config = config
        self.device = device
        self.checkpoint_name = checkpoint_name

        # Loaded on first call to predict()
        self._models: list[tuple] = []   # [(network, parameter_layer), ...]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        output_dir: Path,
        target_strain: float = 2.0,
        rate_step: int = 500,
        T0: float = 293.0,
        n_eval: int = 1000,
        grid_points: int = 1000,
    ) -> EnsemblePrediction:
        """Run ensemble predictions and export results.

        Parameters
        ----------
        output_dir : Path
            Directory for CSV outputs.  Created if missing.
        target_strain : float, default 2.0
            Maximum strain for Mode 2 curves (sets ``t_end = ε / rate``).
        rate_step : int, default 500
            Strain-rate grid spacing (/s) for Mode 2 auto-detection.
        T0 : float, default 293.0
            Initial temperature in K for the Mode 2 forward solver.
        n_eval : int, default 1000
            Evaluation points per forward-solver curve.
        grid_points : int, default 1000
            Interpolation grid size for Mode 1's common strain axis.

        Returns
        -------
        EnsemblePrediction
            Combined dataclass with JC params median + IQR, Mode 1
            aggregate curve, Mode 2 rate-indexed curves, and the
            median-seed index.

        Raises
        ------
        RuntimeError
            Propagated from :meth:`_load_models` when fewer than 2
            checkpoints could be loaded — ensemble aggregation
            requires at least 2 seeds.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load models
        self._load_models()

        # 2. Extract JC parameters
        jc_median, jc_iqr, per_seed_params, median_idx = self._extract_jc_params()

        # 3. Mode 1: aggregate trajectory curve
        mode1 = self._predict_mode1(grid_points=grid_points)

        # 4. Mode 2: rate-indexed forward predictions
        rates = self._auto_detect_rates(rate_step)
        mode2 = self._predict_mode2(
            rates, target_strain=target_strain, T0=T0, n_eval=n_eval,
        )

        result = EnsemblePrediction(
            jc_params_median=jc_median,
            jc_params_iqr=jc_iqr,
            per_seed_params=per_seed_params,
            mode1=mode1,
            mode2=mode2,
            prediction_rates=rates,
            n_seeds=len(self._models),
            median_seed_index=median_idx,
        )

        # 5. Export
        self._export(result, output_dir)

        return result

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        """Load all checkpoints from disk.

        Raises
        ------
        RuntimeError
            If fewer than 2 checkpoints were successfully loaded.
            Missing-file warnings are logged but not raised
            individually so an ensemble of N can survive K < N
            missing checkpoints as long as N − K ≥ 2.
        """
        if self._models:
            return  # already loaded

        from dynamat.models.constitutive import JOHNSON_COOK

        from ..forward.checkpoint import load_constitutive_model

        # The dataset's resolved model drives the ParameterLayer's
        # δ length (JC 5, ZA 6/7) when rebuilding from checkpoint.
        model = getattr(self.dataset, "model", None) or JOHNSON_COOK

        for d in self.checkpoint_dirs:
            ckpt = self._resolve_checkpoint(d)
            if ckpt is None:
                logger.warning(
                    "No checkpoint found in %s (looked for %s), skipping",
                    d,
                    self.checkpoint_name or "/".join(self._CHECKPOINT_PREFERENCE),
                )
                continue
            network, parameter_layer = load_constitutive_model(
                ckpt, config=self.config, device=self.device, model=model,
            )
            self._models.append((network, parameter_layer))
            logger.info("Loaded checkpoint: %s", ckpt)

        if len(self._models) < 2:
            raise RuntimeError(
                f"Need at least 2 checkpoints, found {len(self._models)}"
            )
        logger.info("Loaded %d seed models", len(self._models))

    def _resolve_checkpoint(self, seed_dir: Path) -> Path | None:
        """Pick the checkpoint file to load from ``seed_dir``.

        An explicit ``checkpoint_name`` wins; otherwise best-data is
        preferred with final as the fallback, so runs predating the
        best-data tag load unchanged.
        """
        if self.checkpoint_name is not None:
            ckpt = seed_dir / self.checkpoint_name
            return ckpt if ckpt.exists() else None
        for name in self._CHECKPOINT_PREFERENCE:
            ckpt = seed_dir / name
            if ckpt.exists():
                return ckpt
        return None

    # ------------------------------------------------------------------
    # JC parameter extraction
    # ------------------------------------------------------------------

    def _extract_jc_params(
        self,
    ) -> tuple[dict[str, float], dict[str, float], list[dict[str, float]], int]:
        """Extract JC params from all seeds, compute median + IQR + median-seed.

        Delegates aggregation to
        :func:`._aggregation.aggregate_params` (shared with
        :class:`EnsembleRunner`).

        Returns
        -------
        tuple[dict[str, float], dict[str, float], list[dict[str, float]], int]
            ``(median, iqr, per_seed_params, median_seed_index)``.
        """
        per_seed = [jc.get_params() for _, jc in self._models]
        median, iqr, best_idx = aggregate_params(per_seed)
        return median, iqr, per_seed, best_idx

    # ------------------------------------------------------------------
    # Mode 1: aggregate trajectory curve
    # ------------------------------------------------------------------

    def _predict_mode1(self, grid_points: int = 1000) -> Mode1Curve:
        """Evaluate each seed's NN along test trajectories, then median across seeds."""
        import torch

        device = torch.device(self.device)

        # Strain grid spanning full dataset range
        eps_min = min(
            t.strain[t.w_point > 0].min() for t in self.dataset.tests
        )
        eps_max = max(
            t.strain[t.w_point > 0].max() for t in self.dataset.tests
        )
        eps_grid = np.linspace(eps_min, eps_max, grid_points)

        n_seeds = len(self._models)
        # Per-seed: interpolate NN prediction from each test onto grid, then nanmedian
        seed_curves = np.full((n_seeds, grid_points), np.nan)

        E_mpa = getattr(self.dataset, "elastic_modulus", None)

        for s_idx, (network, _jc) in enumerate(self._models):
            network.eval()
            test_interp = []

            for test in self.dataset.tests:
                mask = test.w_point > 0
                if mask.sum() < 10:
                    continue
                eps = test.strain[mask]
                eps_t = torch.tensor(eps, dtype=torch.float32, device=device)
                edot_t = torch.tensor(
                    test.strain_rate[mask], dtype=torch.float32, device=device,
                )
                Ts_t = torch.tensor(
                    test.T_star[mask], dtype=torch.float32, device=device,
                )
                with torch.no_grad():
                    s_nn = network(eps_t, edot_t, Ts_t).cpu().numpy()

                # Elastic cap via the shared helper (same rule used
                # by forward.solver + assessment.surfaces /
                # model_assessor — see ``_elastic.py``).
                s_nn = elastic_cap_array(s_nn, eps, E_mpa)

                f_nn = interp1d(
                    eps, s_nn, bounds_error=False, fill_value=np.nan,
                )
                test_interp.append(f_nn(eps_grid))

            if test_interp:
                seed_curves[s_idx] = np.nanmedian(
                    np.array(test_interp), axis=0,
                )

        stress_median = np.nanmedian(seed_curves, axis=0)
        stress_iqr = (
            np.nanpercentile(seed_curves, 75, axis=0)
            - np.nanpercentile(seed_curves, 25, axis=0)
        )

        return Mode1Curve(
            strain=eps_grid,
            stress_median=stress_median,
            stress_iqr=stress_iqr,
            n_seeds=n_seeds,
            n_tests=len(self.dataset.tests),
        )

    # ------------------------------------------------------------------
    # Mode 2: rate-indexed forward predictions
    # ------------------------------------------------------------------

    def _auto_detect_rates(self, rate_step: int) -> list[int]:
        """Determine prediction rates from dataset, rounded to rate_step grid."""
        test_mean_rates = np.array([
            np.mean(np.abs(t.strain_rate[t.w_point > 0]))
            for t in self.dataset.tests
        ])
        rate_lo = math.floor(test_mean_rates.min() / rate_step) * rate_step
        rate_hi = math.ceil(test_mean_rates.max() / rate_step) * rate_step
        rate_lo = max(rate_lo, rate_step)
        rates = list(range(rate_lo, rate_hi + rate_step, rate_step))
        logger.info(
            "Auto-detected rates: %s /s (dataset %.0f–%.0f /s)",
            rates, test_mean_rates.min(), test_mean_rates.max(),
        )
        return rates

    def _predict_mode2(
        self,
        rates: list[int],
        target_strain: float = 2.0,
        T0: float = 293.0,
        n_eval: int = 1000,
    ) -> dict[int, Mode2Curve]:
        """Run constitutive_predict at each rate for all seeds, then median."""
        from ..forward.solver import constitutive_predict_multi
        from ..forward.checkpoint import material_from_dataset

        material = material_from_dataset(self.dataset)
        n_seeds = len(self._models)
        n_rates = len(rates)

        # One fused solve per seed covering every rate, rather than
        # ``n_rates * n_seeds`` separate solves.  Seeds cannot fuse with
        # each other — each is a different network — but the rates
        # within a seed can, and that is the loop that was dominating.
        t_spans = [(0.0, target_strain / r) for r in rates]
        rate_profiles = [float(r) for r in rates]

        stress_all = np.empty((n_rates, n_seeds, n_eval))
        Tstar_all = np.empty((n_rates, n_seeds, n_eval))
        strain_ref: list[np.ndarray | None] = [None] * n_rates

        for s_idx, (network, _jc) in enumerate(self._models):
            network.eval()
            preds = constitutive_predict_multi(
                network=network,
                strain_rate_profiles=rate_profiles,
                material=material,
                t_spans=t_spans,
                T0=T0,
                n_eval=n_eval,
                device=self.device,
            )
            for r_idx, pred in enumerate(preds):
                stress_all[r_idx, s_idx] = pred.stress
                Tstar_all[r_idx, s_idx] = pred.T_star
                if strain_ref[r_idx] is None:
                    strain_ref[r_idx] = pred.strain

        mode2 = {}
        for r_idx, rate in enumerate(rates):
            stress_median = np.median(stress_all[r_idx], axis=0)
            stress_iqr = (
                np.percentile(stress_all[r_idx], 75, axis=0)
                - np.percentile(stress_all[r_idx], 25, axis=0)
            )
            Tstar_median = np.median(Tstar_all[r_idx], axis=0)
            strain = strain_ref[r_idx]

            mode2[rate] = Mode2Curve(
                strain=strain,
                stress_median=stress_median,
                stress_iqr=stress_iqr,
                T_star_median=Tstar_median,
                rate=rate,
            )
            logger.info(
                "  Rate %d/s: max_strain=%.4f, max_T*=%.4f, "
                "stress_iqr_median=%.1f MPa",
                rate, strain[-1], Tstar_median[-1],
                float(np.median(stress_iqr)),
            )

        return mode2

    # ------------------------------------------------------------------
    # CSV export
    # ------------------------------------------------------------------

    def _export(self, result: EnsemblePrediction, output_dir: Path) -> None:
        """Write all ensemble outputs as CSV files."""
        self._export_jc_params(result, output_dir)
        self._export_mode1(result, output_dir)
        self._export_mode2(result, output_dir)
        logger.info("Ensemble predictions exported to %s", output_dir)

    @staticmethod
    def _export_jc_params(result: EnsemblePrediction, output_dir: Path) -> None:
        """jc_params_ensemble.csv: param, median, iqr, per-seed values."""
        path = output_dir / "jc_params_ensemble.csv"

        header = ["param", "median", "iqr"]
        for i in range(result.n_seeds):
            header.append(f"seed_{i+1}")

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            # Keys carry the model's canonical param order (JC 5, ZA 6/7)
            for p in result.jc_params_median:
                row = [p, result.jc_params_median[p], result.jc_params_iqr[p]]
                for seed_params in result.per_seed_params:
                    row.append(seed_params[p])
                writer.writerow(row)

        logger.info("  JC params: %s", path)

    @staticmethod
    def _export_mode1(result: EnsemblePrediction, output_dir: Path) -> None:
        """mode1_aggregate.csv: strain, stress_median, stress_iqr."""
        path = output_dir / "mode1_aggregate.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "effective_plastic_strain",
                "effective_stress_MPa_median",
                "effective_stress_MPa_iqr",
            ])
            for i in range(len(result.mode1.strain)):
                writer.writerow([
                    result.mode1.strain[i],
                    result.mode1.stress_median[i],
                    result.mode1.stress_iqr[i],
                ])
        logger.info("  Mode 1 aggregate: %s", path)

    @staticmethod
    def _export_mode2(result: EnsemblePrediction, output_dir: Path) -> None:
        """MAT_224 table: per-rate CSVs and combined table."""
        mat224_dir = output_dir / "mat224"
        mat224_dir.mkdir(parents=True, exist_ok=True)

        # Individual load curves
        for rate, curve in result.mode2.items():
            path = mat224_dir / f"load_curve_{rate}s.csv"
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "effective_plastic_strain",
                    "effective_stress_MPa_median",
                    "effective_stress_MPa_iqr",
                    "T_star_median",
                ])
                for i in range(len(curve.strain)):
                    writer.writerow([
                        curve.strain[i],
                        curve.stress_median[i],
                        curve.stress_iqr[i],
                        curve.T_star_median[i],
                    ])

        # Combined table
        path = mat224_dir / "mat224_table1_ensemble.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "strain_rate",
                "effective_plastic_strain",
                "effective_stress_MPa_median",
                "effective_stress_MPa_iqr",
                "T_star_median",
            ])
            for rate in sorted(result.mode2.keys()):
                curve = result.mode2[rate]
                for i in range(len(curve.strain)):
                    writer.writerow([
                        rate,
                        curve.strain[i],
                        curve.stress_median[i],
                        curve.stress_iqr[i],
                        curve.T_star_median[i],
                    ])

        logger.info("  Mode 2 MAT_224: %s", mat224_dir)
