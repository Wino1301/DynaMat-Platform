"""JC-PINN training loop with 3-phase curriculum."""

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .config import TrainingConfig
from .network import SeparableNetwork
from .jc_layer import JCParameterLayer
from .losses import (
    compute_data_loss, compute_physics_loss, compute_jc_direct_loss,
    compute_bound_penalty,
)
from .ema_normalizer import EMANormalizer
from .logger import TrainingLogger

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Result returned by JCPINNTrainer.train()."""

    network: SeparableNetwork
    jc_layer: JCParameterLayer
    jc_params: Dict[str, float]
    sigmoid_values: Dict[str, float]
    final_epoch: int
    converged: bool
    convergence_epoch: Optional[int]
    best_data_loss: float
    best_phys_loss: float
    output_dir: Path


class JCPINNTrainer:
    """Trains a JC-PINN model with 3-phase curriculum.

    Phase 1 (0–phase1_epochs): Data-only warm-up (λ_phys=0).
    Phase 2 (phase2_start–phase3_start): λ_phys ramps 0→1 linearly.
    Phase 3 (phase3_start–max_epochs): All losses active, cosine LR annealing.

    Args:
        dataset: CalibrationDataset from the loader.
        config: TrainingConfig with hyperparameters.
        output_dir: Directory for checkpoints, logs, and outputs.
        device: Torch device ('cpu' or 'cuda').
        seed: Random seed for reproducibility.
    """

    def __init__(self, dataset, config: TrainingConfig, output_dir,
                 device="cpu", seed=None):
        self.dataset = dataset
        self.cfg = config
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)
        self.seed = seed if seed is not None else config.seed

        # Set seeds
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Build models
        self.network = SeparableNetwork(
            branch_dims=config.branch_dims,
            coupling_dims=config.coupling_dims,
            activation=config.activation,
            output_activation=config.output_activation,
        ).to(self.device)

        bounds_dict = {
            "A": dataset.jc_bounds.A,
            "B": dataset.jc_bounds.B,
            "n": dataset.jc_bounds.n,
            "C": dataset.jc_bounds.C,
            "m": dataset.jc_bounds.m,
        }
        self.jc_layer = JCParameterLayer(bounds_dict, edot_ref=dataset.edot_ref).to(self.device)

        # Set input normalization from data bounding box
        self._set_normalization()

        # Prepare test-level data tensors
        self._prepare_data()

        # Separate optimizers for NN and JC layer to avoid Adam moment explosion
        self.opt_nn = torch.optim.Adam(
            self.network.parameters(), lr=config.lr_initial,
        )
        if config.jc_optimizer == "sgd":
            self.opt_jc = torch.optim.SGD(
                self.jc_layer.parameters(), lr=config.jc_lr,
                momentum=config.jc_momentum,
            )
        else:
            self.opt_jc = torch.optim.Adam(
                self.jc_layer.parameters(), lr=config.jc_lr,
            )

        # LR scheduler for Phase 3 — cosine annealing from lr_initial to lr_final
        self.scheduler = None  # Created when Phase 3 starts

        # EMA normalizer (5 losses: data, phys_on, jc_direct, phys_off, bound)
        self.ema = EMANormalizer(n_losses=5, alpha=config.ema_alpha)

        # Logger
        self.logger = TrainingLogger(self.output_dir)

        # Activation hooks for network health (Gap #3)
        self.network.register_activation_hooks()

        # Snapshot of weight norms for update-ratio computation (Gap #3)
        self._prev_weight_norms = self._snapshot_weight_norms()

        # Convergence tracking
        self._history: List[Dict] = []
        self._best_data_loss = float("inf")
        self._best_phys_loss = float("inf")

        # Overridable stop hook — GUI sets this to check threading.Event
        self._should_stop = lambda: False

    def train(self) -> TrainingResult:
        """Run the full training loop.

        Returns:
            TrainingResult with trained models and metadata.
        """
        converged = False
        convergence_epoch = None

        for epoch in range(self.cfg.max_epochs):
            if self._should_stop():
                logger.info(f"Training stopped by user at epoch {epoch}")
                break

            phase = self._get_phase(epoch)
            lambdas = self._get_lambdas(epoch, phase)
            lr = self._get_lr(epoch, phase)

            # Resample on-trajectory collocation when enabled and due.
            # Only relevant while L_phys is active (Phase 2 ramp onward).
            on_resample_iv = self.cfg.on_trajectory_resample_interval
            if (on_resample_iv > 0 and epoch > 0 and lambdas["phys"] > 0
                    and epoch % on_resample_iv == 0):
                self._sample_on_trajectory(log=False)

            # Resample off-trajectory collocation when enabled and due.
            # Only relevant while L_phys_off is active (Phase 2 ramp onward).
            resample_iv = self.cfg.off_trajectory_resample_interval
            if (resample_iv > 0 and epoch > 0 and lambdas["phys_off"] > 0
                    and epoch % resample_iv == 0):
                self._sample_off_trajectory(log=False)

            # Update LR (independent schedules for NN and JC)
            for pg in self.opt_nn.param_groups:
                pg["lr"] = lr
            jc_lr = self._get_jc_lr(epoch, phase)
            for pg in self.opt_jc.param_groups:
                pg["lr"] = jc_lr

            is_log_epoch = (epoch % self.cfg.log_interval == 0
                            or epoch == self.cfg.max_epochs - 1)

            # Clear activation stats (hooks only read on log epochs)
            self.network.clear_activation_stats()

            # --- Batched data loss (single forward pass for all tests) ---
            sigma_nn_all = self.network(
                self._batch_strain, self._batch_strain_rate, self._batch_T_star
            )
            residual_sq = (sigma_nn_all - self._batch_stress) ** 2
            L_data_mean = (residual_sq * self._batch_w_norm).sum()

            # --- Collocation physics loss (on-trajectory, pre-computed) ---
            L_phys = torch.tensor(0.0, device=self.device)
            if lambdas["phys"] > 0:
                sigma_nn_col = self.network(self._col_eps, self._col_edot, self._col_Tstar)
                sigma_jc_col = self.jc_layer(self._col_eps, self._col_edot, self._col_Tstar)
                # Detach NN: only JC receives gradient from L_phys (NN stays data-driven)
                L_phys = compute_physics_loss(sigma_nn_col.detach(), sigma_jc_col)

            # --- Direct JC-to-data loss (valid window only) ---
            L_jc_direct = torch.tensor(0.0, device=self.device)
            if lambdas["jc_direct"] > 0:
                sigma_jc_vw = self.jc_layer(self._vw_strain, self._vw_rate, self._vw_Tstar)
                L_jc_direct = compute_jc_direct_loss(sigma_jc_vw, self._vw_stress)

            # --- Off-trajectory NN→JC regularization (Phase 2 ramp onward) ---
            # Grads flow to NN only (JC detached) — NN learns to match JC
            # where data doesn't constrain it, improving surface predictions.
            L_phys_off = torch.tensor(0.0, device=self.device)
            if lambdas["phys_off"] > 0:
                sigma_nn_off = self.network(
                    self._off_eps, self._off_edot, self._off_Tstar,
                )
                sigma_jc_off = self.jc_layer(
                    self._off_eps, self._off_edot, self._off_Tstar,
                )
                L_phys_off = compute_physics_loss(sigma_nn_off, sigma_jc_off.detach())

            # --- Soft-wall bound penalty (Phase 2+) ---
            L_bound = torch.tensor(0.0, device=self.device)
            if lambdas["bound"] > 0:
                L_bound = compute_bound_penalty(self.jc_layer)

            # --- EMA normalization ---
            L_data_norm = self.ema.normalize(0, L_data_mean)
            L_phys_norm = self.ema.normalize(1, L_phys)
            L_jc_direct_norm = self.ema.normalize(2, L_jc_direct)
            L_phys_off_norm = self.ema.normalize(3, L_phys_off)
            L_bound_norm = self.ema.normalize(4, L_bound)

            # --- Weighted total ---
            total_loss = (
                lambdas["data"] * L_data_norm
                + lambdas["phys"] * L_phys_norm
                + lambdas["jc_direct"] * L_jc_direct_norm
                + lambdas["phys_off"] * L_phys_off_norm
                + lambdas["bound"] * L_bound_norm
            )

            # --- Per-loss diagnostic gradients (only on log epochs) ---
            diag_grads = {}
            if (is_log_epoch and epoch > 0
                    and epoch % self.cfg.convergence_check_interval == 0):
                diag_grads = self._compute_diagnostic_gradients(
                    L_data_mean, L_phys, lambdas,
                )

            # Backward + step
            self.opt_nn.zero_grad()
            self.opt_jc.zero_grad()
            total_loss.backward()

            # Clip JC parameter gradients to prevent moment explosion
            if self.cfg.jc_grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.jc_layer.parameters(), self.cfg.jc_grad_clip,
                )

            # Gradient norms + health only on log epochs (saves ~15ms/epoch)
            if is_log_epoch:
                grad_metrics = {
                    "epoch": epoch,
                    "grad_phi_total": self._grad_norm(self.network.parameters()),
                    "grad_delta_total": self._grad_norm(self.jc_layer.parameters()),
                    **self._per_layer_grad_norms(),
                    **diag_grads,
                }
                self.logger.log_gradients(grad_metrics)

                health_rows = self._build_health_rows(epoch)
                self.logger.log_health(health_rows)

            self.opt_nn.step()
            self.opt_jc.step()

            # --- Logging ---
            jc_params = self.jc_layer.get_params()
            jc_raw = self.jc_layer.get_raw()
            emas = self.ema.get_emas()

            rmse_nn = math.sqrt(max(L_data_mean.item(), 0.0))
            rmse_phys = math.sqrt(max(L_phys.item(), 0.0))
            rmse_jc = math.sqrt(max(L_jc_direct.item(), 0.0))
            rmse_phys_off = math.sqrt(max(L_phys_off.item(), 0.0))

            metrics = {
                "epoch": epoch,
                "phase": phase,
                "lr": lr,
                "lambda_data": lambdas["data"],
                "lambda_phys": lambdas["phys"],
                "lambda_jc_direct": lambdas["jc_direct"],
                "lambda_phys_off": lambdas["phys_off"],
                "lambda_bound": lambdas["bound"],
                "L_data_raw": L_data_mean.item(),
                "L_phys_raw": L_phys.item(),
                "L_jc_direct_raw": L_jc_direct.item(),
                "L_phys_off_raw": L_phys_off.item(),
                "L_bound_raw": L_bound.item(),
                "RMSE_NN": rmse_nn,
                "RMSE_PHYS": rmse_phys,
                "RMSE_JC": rmse_jc,
                "RMSE_PHYS_OFF": rmse_phys_off,
                "EMA_data": emas[0],
                "EMA_phys": emas[1],
                "EMA_jc_direct": emas[2],
                "EMA_phys_off": emas[3],
                "EMA_bound": emas[4],
                "L_data_norm": L_data_norm.item(),
                "L_phys_norm": L_phys_norm.item(),
                "L_jc_direct_norm": L_jc_direct_norm.item(),
                "L_phys_off_norm": L_phys_off_norm.item(),
                "L_bound_norm": L_bound_norm.item(),
                "L_total": total_loss.item(),
                **{k: v for k, v in jc_params.items()},
                **{f"delta_{i}": v for i, (_, v) in enumerate(jc_raw.items())},
                "converged": converged,
            }
            self.logger.log_epoch(metrics)

            # Flush CSV files periodically
            if is_log_epoch:
                self.logger.flush()

            self._history.append(metrics)

            # Track best losses
            dl = L_data_mean.item()
            pl = L_phys.item()
            if dl < self._best_data_loss:
                self._best_data_loss = dl
                self._save_checkpoint("best_data")
            if pl < self._best_phys_loss and phase >= 2:
                self._best_phys_loss = pl
                self._save_checkpoint("best_phys")

            # Checkpoints at phase boundaries
            if epoch == self.cfg.phase1_epochs:
                self._save_checkpoint("phase1_end")
            if epoch == (self.cfg.phase2_start + self.cfg.phase3_start) // 2:
                self._save_checkpoint("phase2_mid")
            if epoch == self.cfg.phase3_start:
                self._save_checkpoint("phase3_start")

            # Convergence check
            if (epoch > 0 and epoch % self.cfg.convergence_check_interval == 0
                    and phase >= 2 and not converged):
                if self._check_convergence():
                    converged = True
                    convergence_epoch = epoch
                    logger.info(f"Converged at epoch {epoch}")

            # Progress logging
            if epoch % 500 == 0 or epoch == self.cfg.max_epochs - 1:
                off_str = f"  RMSE_OFF={rmse_phys_off:.2f}" if lambdas["phys_off"] > 0 else ""
                logger.info(
                    f"Epoch {epoch}/{self.cfg.max_epochs} | Phase {phase} | "
                    f"RMSE_NN={rmse_nn:.2f}  RMSE_JC={rmse_jc:.2f}  RMSE_PHYS={rmse_phys:.2f}{off_str} MPa | "
                    f"A={jc_params['A']:.1f} B={jc_params['B']:.1f} "
                    f"n={jc_params['n']:.3f} C={jc_params['C']:.4f} m={jc_params['m']:.3f}"
                )

        # Final checkpoint
        self._save_checkpoint("final")
        self.logger.close()

        return TrainingResult(
            network=self.network,
            jc_layer=self.jc_layer,
            jc_params=self.jc_layer.get_params(),
            sigmoid_values=self.jc_layer.get_sigmoid_values(),
            final_epoch=self.cfg.max_epochs - 1,
            converged=converged,
            convergence_epoch=convergence_epoch,
            best_data_loss=self._best_data_loss,
            best_phys_loss=self._best_phys_loss,
            output_dir=self.output_dir,
        )

    # ------------------------------------------------------------------
    # Phase / lambda helpers
    # ------------------------------------------------------------------

    def _get_phase(self, epoch: int) -> int:
        if epoch < self.cfg.phase1_epochs:
            return 1
        if epoch < self.cfg.phase3_start:
            return 2
        return 3

    def _get_lambdas(self, epoch: int, phase: int) -> Dict[str, float]:
        lam = {"data": 1.0, "phys": 0.0, "jc_direct": 0.0,
               "phys_off": 0.0, "bound": 0.0}
        if phase >= 2:
            # Linear ramp from 0 → λ_max across Phase 2
            progress = min(
                (epoch - self.cfg.phase2_start) / max(self.cfg.phase3_start - self.cfg.phase2_start, 1),
                1.0,
            )
            lam["phys"] = progress * self.cfg.lambda_phys
            lam["jc_direct"] = progress * self.cfg.lambda_jc_direct
            lam["phys_off"] = progress * self.cfg.lambda_phys_off
            # Soft-wall bound penalty (active from Phase 2)
            lam["bound"] = self.cfg.lambda_bound
        if phase >= 3:
            lam["phys"] = self.cfg.lambda_phys
            lam["jc_direct"] = self.cfg.lambda_jc_direct
            lam["phys_off"] = self.cfg.lambda_phys_off
        return lam

    def _get_lr(self, epoch: int, phase: int) -> float:
        if phase < 3:
            return self.cfg.lr_initial
        # Cosine annealing in Phase 3
        phase3_epoch = epoch - self.cfg.phase3_start
        phase3_total = self.cfg.max_epochs - self.cfg.phase3_start
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * phase3_epoch / max(phase3_total, 1)))
        return self.cfg.lr_final + (self.cfg.lr_initial - self.cfg.lr_final) * cosine_decay

    def _get_jc_lr(self, epoch: int, phase: int) -> float:
        if phase < 3:
            return self.cfg.jc_lr
        phase3_epoch = epoch - self.cfg.phase3_start
        phase3_total = self.cfg.max_epochs - self.cfg.phase3_start
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * phase3_epoch / max(phase3_total, 1)))
        return self.cfg.jc_lr_final + (self.cfg.jc_lr - self.cfg.jc_lr_final) * cosine_decay

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def _prepare_data(self):
        """Convert CalibrationDataset tests to GPU tensors."""
        self._test_tensors = []
        self._total_data_points = 0

        for test in self.dataset.tests:
            w = test.w_point.copy()

            # Zero out Tukey weight where stress is below threshold
            if self.cfg.min_stress_threshold > 0:
                below = np.abs(test.stress) < self.cfg.min_stress_threshold
                w[below] = 0.0

            # Zero out Tukey weight in elastic regime (ε < min_strain_threshold)
            if self.cfg.min_strain_threshold > 0:
                w[test.strain < self.cfg.min_strain_threshold] = 0.0

            # Specimen volume (for energy loss V_s scaling)
            V_s = test.specimen_volume_m3 if test.specimen_volume_m3 else 1.0

            # Energy balance gating weight: g(E_bal) = exp(-((E_bal - 1) / 0.03)^2)
            g_ebal = math.exp(-((test.E_bal - 1.0) / 0.03) ** 2)

            td = {
                "stress": torch.tensor(test.stress, dtype=torch.float32, device=self.device),
                "strain": torch.tensor(test.strain, dtype=torch.float32, device=self.device),
                "strain_rate": torch.tensor(test.strain_rate, dtype=torch.float32, device=self.device),
                "T_star": torch.tensor(test.T_star, dtype=torch.float32, device=self.device),
                "time": torch.tensor(test.time, dtype=torch.float32, device=self.device),
                "w_point": torch.tensor(w, dtype=torch.float32, device=self.device),
                "w_test": test.w_test,
                "W_spec": torch.tensor(test.W_spec, dtype=torch.float32, device=self.device),
                "V_s": V_s,
                "g_ebal": g_ebal,
            }
            self._test_tensors.append(td)
            self._total_data_points += len(test.stress)

        # Build batched tensors for vectorized forward pass (1 call instead of N)
        self._batch_strain = torch.cat([td["strain"] for td in self._test_tensors])
        self._batch_strain_rate = torch.cat([td["strain_rate"] for td in self._test_tensors])
        self._batch_T_star = torch.cat([td["T_star"] for td in self._test_tensors])
        self._batch_stress = torch.cat([td["stress"] for td in self._test_tensors])

        # Per-test slice boundaries for energy loss (Phase 3)
        offset = 0
        self._test_slices = []
        for td in self._test_tensors:
            n = td["strain"].shape[0]
            self._test_slices.append((offset, offset + n))
            offset += n

        # Pre-compute normalized weights for fully vectorized data loss:
        # w_norm_j = w_j * w_test / (denom * N_tests) so that
        # L_data_mean = sum(residual² * w_norm)  — single dot product, no loop
        n_tests = len(self._test_tensors)
        batch_w_parts = []
        for td in self._test_tensors:
            denom = torch.clamp(td["w_point"].sum(), min=1.0)
            batch_w_parts.append(td["w_point"] * td["w_test"] / (denom * n_tests))
        self._batch_w_norm = torch.cat(batch_w_parts)

        # Valid-window data tensors for L_jc_direct — uses loading window
        # (w_point > 0 marks the loading window set by the loader)
        vw_strain, vw_rate, vw_Tstar, vw_stress = [], [], [], []
        for td in self._test_tensors:
            mask = td["w_point"] > 0
            vw_strain.append(td["strain"][mask])
            vw_rate.append(td["strain_rate"][mask])
            vw_Tstar.append(td["T_star"][mask])
            vw_stress.append(td["stress"][mask])
        self._vw_strain = torch.cat(vw_strain)
        self._vw_rate = torch.cat(vw_rate)
        self._vw_Tstar = torch.cat(vw_Tstar)
        self._vw_stress = torch.cat(vw_stress)

        logger.info(f"Valid-window data for L_jc_direct: {len(self._vw_strain)} points")

        # On-trajectory collocation — initial draw.
        self._sample_on_trajectory(log=True)

        # Off-trajectory collocation: independent (ε, ε̇, T*) draws for
        # NN surface regularization. Sampled uniformly within the data
        # bounding box but NOT along test trajectories.
        # Bounding box computed once; (re)sampling happens via _sample_off_trajectory.
        all_eps = np.concatenate([t.strain[t.w_point > 0] for t in self.dataset.tests])
        all_edot = np.concatenate([t.strain_rate[t.w_point > 0] for t in self.dataset.tests])
        all_Ts = np.concatenate([t.T_star[t.w_point > 0] for t in self.dataset.tests])

        self._off_eps_range = (float(all_eps.min()), float(all_eps.max()))
        self._off_log_edot_range = (
            float(np.log(max(np.abs(all_edot[all_edot != 0]).min(), 1.0))),
            float(np.log(max(np.abs(all_edot).max(), 1.0 + 1e-8))),
        )
        self._off_Tstar_range = (float(all_Ts.min()), float(all_Ts.max()))

        self._sample_off_trajectory(log=True)

    def _sample_on_trajectory(self, log: bool = False):
        """Draw a fresh batch of on-trajectory collocation points.

        Interpolates along each test's loading window (time → ε, ε̇, T*) with
        skewed early sampling (uniform in early region, normal-centered later).
        Tensors are assigned to self._col_eps/edot/Tstar.

        Args:
            log: If True, emit an INFO log line (used at init only).
        """
        all_col_eps, all_col_edot, all_col_Tstar = [], [], []
        early_strain = self.cfg.collocation_early_strain
        early_frac = self.cfg.collocation_early_frac

        for i, td in enumerate(self._test_tensors):
            test = self.dataset.tests[i]
            n_col = max(1, int(self.cfg.collocation_ratio * td["strain"].shape[0]))

            strain_np = td["strain"].cpu().numpy()
            time_np = td["time"].cpu().numpy()
            edot_np = td["strain_rate"].cpu().numpy()
            Tstar_np = td["T_star"].cpu().numpy()

            i_start = test.loading_start
            i_end = test.loading_end
            if i_end - i_start < 2:
                continue
            t_start = time_np[i_start]
            t_end = time_np[i_end]

            eps_in_window = strain_np[i_start:i_end + 1]
            early_target = min(early_strain, eps_in_window.max())
            early_idx = np.where(strain_np >= early_target)[0]
            if len(early_idx) > 0 and time_np[early_idx[0]] > t_start:
                t_early = min(time_np[early_idx[0]], t_end)
            else:
                t_early = t_start + (t_end - t_start) * 0.3

            n_early = max(1, int(early_frac * n_col))
            n_later = max(1, n_col - n_early)
            t_early_samples = np.random.uniform(t_start, t_early, n_early)

            t_mid = (t_early + t_end) / 2
            t_std = max((t_end - t_early) / 3, 1e-10)
            t_later_samples = np.clip(
                np.random.normal(t_mid, t_std, n_later), t_early, t_end,
            )

            t_samples = np.concatenate([t_early_samples, t_later_samples])

            col_eps = np.interp(t_samples, time_np, strain_np)
            col_edot = np.interp(t_samples, time_np, edot_np)
            col_Tstar = np.interp(t_samples, time_np, Tstar_np)

            all_col_eps.append(torch.tensor(col_eps, dtype=torch.float32, device=self.device))
            all_col_edot.append(torch.tensor(col_edot, dtype=torch.float32, device=self.device))
            all_col_Tstar.append(torch.tensor(col_Tstar, dtype=torch.float32, device=self.device))

        self._col_eps = torch.cat(all_col_eps)
        self._col_edot = torch.cat(all_col_edot)
        self._col_Tstar = torch.cat(all_col_Tstar)

        if log:
            interval = self.cfg.on_trajectory_resample_interval
            mode = f"resample every {interval} epochs" if interval > 0 else "fixed"
            logger.info(
                f"On-trajectory collocation: {len(self._col_eps)} points, "
                f"loading window, "
                f"early [0–{early_strain}] {early_frac:.0%}, "
                f"{len(self._test_tensors)} tests, mode={mode}"
            )

    def _sample_off_trajectory(self, log: bool = False):
        """Draw a fresh batch of off-trajectory collocation points.

        Uses the bounding box stored during prepare() — uniform in ε and T*,
        log-uniform in ε̇. Tensors are assigned to self._off_eps/edot/Tstar.

        Args:
            log: If True, emit an INFO log line (used at init only).
        """
        n_off = self.cfg.off_trajectory_n_points
        eps_lo, eps_hi = self._off_eps_range
        log_lo, log_hi = self._off_log_edot_range
        T_lo, T_hi = self._off_Tstar_range

        eps_off = np.random.uniform(eps_lo, eps_hi, n_off)
        edot_off = np.exp(np.random.uniform(log_lo, log_hi, n_off))
        Ts_off = np.random.uniform(T_lo, T_hi, n_off)

        self._off_eps = torch.tensor(eps_off, dtype=torch.float32, device=self.device)
        self._off_edot = torch.tensor(edot_off, dtype=torch.float32, device=self.device)
        self._off_Tstar = torch.tensor(Ts_off, dtype=torch.float32, device=self.device)

        if log:
            interval = self.cfg.off_trajectory_resample_interval
            mode = f"resample every {interval} epochs" if interval > 0 else "fixed"
            logger.info(
                f"Off-trajectory collocation: {n_off} points, "
                f"ε∈[{eps_lo:.4f},{eps_hi:.4f}], "
                f"ε̇∈[{np.exp(log_lo):.0f},{np.exp(log_hi):.0f}], "
                f"mode={mode}"
            )

    def _set_normalization(self):
        """Compute global bounding box from data and set NN normalization."""
        all_eps = np.concatenate([t.strain for t in self.dataset.tests])
        all_edot = np.concatenate([t.strain_rate for t in self.dataset.tests])
        all_Ts = np.concatenate([t.T_star for t in self.dataset.tests])

        self.network.set_normalization(
            eps_range=(float(all_eps.min()), float(all_eps.max())),
            edot_range=(float(all_edot.min()), float(all_edot.max())),
            Tstar_range=(float(all_Ts.min()), float(all_Ts.max())),
        )

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def _save_checkpoint(self, tag: str):
        """Save model checkpoint."""
        path = self.output_dir / f"checkpoint_{tag}.pt"
        torch.save({
            "network_state": self.network.state_dict(),
            "jc_layer_state": self.jc_layer.state_dict(),
            "opt_nn_state": self.opt_nn.state_dict(),
            "opt_jc_state": self.opt_jc.state_dict(),
            "jc_params": self.jc_layer.get_params(),
            "sigmoid_values": self.jc_layer.get_sigmoid_values(),
            "tag": tag,
            # Network architecture metadata for checkpoint loading
            "activation": self.cfg.activation,
            "output_activation": self.cfg.output_activation,
            "branch_dims": self.cfg.branch_dims,
            "coupling_dims": self.cfg.coupling_dims,
            # JC reference rate (attribute, not buffer — not in state_dict)
            "edot_ref": self.jc_layer.edot_ref,
        }, path)

    # ------------------------------------------------------------------
    # Convergence
    # ------------------------------------------------------------------

    def _check_convergence(self) -> bool:
        """Check if training has converged (stable losses and params)."""
        N = self.cfg.convergence_check_interval
        if len(self._history) < 2 * N:
            return False

        recent = self._history[-N:]
        prev = self._history[-2 * N:-N]

        # Data loss relative change
        dl_recent = np.mean([h["L_data_raw"] for h in recent])
        dl_prev = np.mean([h["L_data_raw"] for h in prev])
        if dl_prev > 0:
            dl_change = abs(dl_recent - dl_prev) / (dl_prev + 1e-10)
            if dl_change > self.cfg.data_loss_rel_tol:
                return False

        # Physics loss relative change
        pl_recent = np.mean([h["L_phys_raw"] for h in recent])
        pl_prev = np.mean([h["L_phys_raw"] for h in prev])
        if pl_prev > 0:
            pl_change = abs(pl_recent - pl_prev) / (pl_prev + 1e-10)
            if pl_change > self.cfg.phys_loss_rel_tol:
                return False

        # Parameter stability
        for p in ("A", "B", "n", "C", "m"):
            p_recent = np.mean([h[p] for h in recent])
            p_prev = np.mean([h[p] for h in prev])
            if abs(p_prev) > 1e-10:
                p_change = abs(p_recent - p_prev) / (abs(p_prev) + 1e-10)
                if p_change > self.cfg.param_rel_tol:
                    return False

        # Sigmoid health: all params must be away from bounds
        sig = self.jc_layer.get_sigmoid_values()
        for name, val in sig.items():
            if val < self.cfg.sigmoid_healthy_min or val > self.cfg.sigmoid_healthy_max:
                return False

        return True

    # ------------------------------------------------------------------
    # Gradient / weight utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _grad_norm(params) -> float:
        total = 0.0
        for p in params:
            if p.grad is not None:
                total += p.grad.data.norm(2).item() ** 2
        return total ** 0.5

    @staticmethod
    def _grad_max(params) -> float:
        mx = 0.0
        for p in params:
            if p.grad is not None:
                mx = max(mx, p.grad.data.abs().max().item())
        return mx

    def _per_layer_grad_norms(self) -> Dict[str, float]:
        """Per-layer gradient norms for Linear layers (Gap #2).

        Returns dict with keys grad_W1, grad_W2, grad_W3, grad_Wout.
        """
        linears = self.network.get_linear_layers()
        result = {}
        names = [f"grad_W{i+1}" for i in range(len(linears) - 1)] + ["grad_Wout"]
        for name, layer in zip(names, linears):
            if layer.weight.grad is not None:
                result[name] = layer.weight.grad.data.norm(2).item()
            else:
                result[name] = 0.0
        return result

    def _compute_diagnostic_gradients(
        self,
        L_data: torch.Tensor,
        L_phys: torch.Tensor,
        lambdas: Dict[str, float],
    ) -> Dict[str, float]:
        """Per-loss gradient decomposition (periodic diagnostic).

        Requires separate backward passes per loss component. Called only at
        convergence_check_interval epochs to avoid paying extra backward cost
        every epoch.
        """
        result = {}

        def _nn_grad_norm_from(loss_tensor):
            self.opt_nn.zero_grad()
            self.opt_jc.zero_grad()
            if loss_tensor.requires_grad and loss_tensor.item() != 0.0:
                loss_tensor.backward(retain_graph=True)
                return self._grad_norm(self.network.parameters())
            return 0.0

        def _jc_grad_norm_from(loss_tensor):
            self.opt_nn.zero_grad()
            self.opt_jc.zero_grad()
            if loss_tensor.requires_grad and loss_tensor.item() != 0.0:
                loss_tensor.backward(retain_graph=True)
                return self._grad_norm(self.jc_layer.parameters())
            return 0.0

        # grad_L_data_phi — data loss gradient on NN
        result["grad_L_data_phi"] = _nn_grad_norm_from(L_data)

        # grad_L_phys_phi — physics loss gradient on NN
        result["grad_L_phys_phi"] = _nn_grad_norm_from(L_phys)

        # grad_L_phys_delta — physics loss gradient on JC params
        result["grad_L_phys_delta"] = _jc_grad_norm_from(L_phys)

        # Clean up — zero grads so the next epoch starts fresh
        self.opt_nn.zero_grad()
        self.opt_jc.zero_grad()
        return result

    # ------------------------------------------------------------------
    # Network health utilities (Gap #3)
    # ------------------------------------------------------------------

    def _snapshot_weight_norms(self) -> Dict[int, float]:
        """Snapshot ||W|| for each Linear layer (for update-ratio)."""
        return {
            i: layer.weight.data.norm(2).item()
            for i, layer in enumerate(self.network.get_linear_layers())
        }

    def _build_health_rows(self, epoch: int) -> List[Dict]:
        """Build per-layer health rows from activation stats and weights."""
        linears = self.network.get_linear_layers()
        act_stats = self.network.get_activation_stats()

        # Compute weight update ratios against previous snapshot
        current_norms = self._snapshot_weight_norms()

        rows = []
        # Layer names: W1, W2, W3, Wout
        layer_names = [f"W{i+1}" for i in range(len(linears) - 1)] + ["Wout"]

        for i, (name, layer) in enumerate(zip(layer_names, linears)):
            w_norm = layer.weight.data.norm(2).item()
            prev_norm = self._prev_weight_norms.get(i, w_norm)
            if prev_norm > 0:
                update_ratio = abs(w_norm - prev_norm) / prev_norm
            else:
                update_ratio = 0.0

            row = {
                "epoch": epoch,
                "layer": name,
                "weight_norm": w_norm,
                "weight_update_ratio": update_ratio,
            }

            # Match activation stats to this layer's activation
            # act_stats list has one entry per activation layer (3 hidden),
            # no entry for output Linear.
            if i < len(act_stats):
                row["act_mean"] = act_stats[i].get("act_mean", "")
                row["act_std"] = act_stats[i].get("act_std", "")
                row["frac_saturated"] = act_stats[i].get("frac_saturated", "")

            rows.append(row)

        # Update snapshot for next epoch
        self._prev_weight_norms = current_norms

        return rows
