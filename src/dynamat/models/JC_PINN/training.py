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
from .network import JCPINNNetwork
from .jc_layer import JCParameterLayer
from .losses import compute_data_loss, compute_physics_loss, compute_energy_loss, compute_reg_loss
from .ema_normalizer import EMANormalizer
from .collocation import CollocationSampler
from .logger import TrainingLogger

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Result returned by JCPINNTrainer.train()."""

    network: JCPINNNetwork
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
    Phase 2 (phase2_start–phase2_end): λ_phys ramps 0→1 linearly.
    Phase 3 (phase2_end–max_epochs): All losses active, cosine LR annealing.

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
        self.network = JCPINNNetwork(
            hidden_dims=config.hidden_dims,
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

        # Collocation sampler
        self.collocation = CollocationSampler(
            strain_range=self._global_range("strain"),
            strain_rate_range=self._global_range("strain_rate"),
            T_star_range=self._global_range("T_star"),
            ratio=config.collocation_ratio,
        )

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

        # EMA normalizer
        self.ema = EMANormalizer(n_losses=4, alpha=config.ema_alpha)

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

    def train(self) -> TrainingResult:
        """Run the full training loop.

        Returns:
            TrainingResult with trained models and metadata.
        """
        converged = False
        convergence_epoch = None

        for epoch in range(self.cfg.max_epochs):
            phase = self._get_phase(epoch)
            lambdas = self._get_lambdas(epoch, phase)
            lr = self._get_lr(epoch, phase)

            # Update LR (independent schedules for NN and JC)
            for pg in self.opt_nn.param_groups:
                pg["lr"] = lr
            jc_lr = self._get_jc_lr(epoch, phase)
            for pg in self.opt_jc.param_groups:
                pg["lr"] = jc_lr

            # Shuffle test order
            test_indices = np.random.permutation(len(self._test_tensors))

            # Clear activation stats before the forward passes for this epoch
            self.network.clear_activation_stats()

            total_loss = torch.tensor(0.0, device=self.device)
            L_data_acc = torch.tensor(0.0, device=self.device)
            L_phys_acc = torch.tensor(0.0, device=self.device)
            L_energy_acc = torch.tensor(0.0, device=self.device)

            # --- Per-test data loss ---
            for idx in test_indices:
                td = self._test_tensors[idx]
                sigma_nn = self.network(td["strain"], td["strain_rate"], td["T_star"])
                L_data = compute_data_loss(sigma_nn, td["stress"], td["w_point"], td["w_test"])
                L_data_acc = L_data_acc + L_data

                # Energy loss
                if phase >= 3 and lambdas["energy"] > 0:
                    L_e = compute_energy_loss(
                        sigma_nn, td["strain_rate"], td["time"], td["W_spec"],
                        g_ebal=td["g_ebal"], V_s=td["V_s"],
                    )
                    L_energy_acc = L_energy_acc + L_e

            L_data_mean = L_data_acc / len(self._test_tensors)
            L_energy_mean = L_energy_acc / max(len(self._test_tensors), 1)

            # --- Collocation physics loss ---
            L_phys = torch.tensor(0.0, device=self.device)
            if lambdas["phys"] > 0:
                eps_col, edot_col, Tstar_col = self.collocation.sample(
                    self._total_data_points, self.device
                )
                sigma_nn_col = self.network(eps_col, edot_col, Tstar_col)
                sigma_jc_col = self.jc_layer(eps_col, edot_col, Tstar_col)
                L_phys = compute_physics_loss(sigma_nn_col, sigma_jc_col)

            # --- Regularization ---
            L_reg = compute_reg_loss(self.jc_layer)

            # --- EMA normalization ---
            L_data_norm = self.ema.normalize(0, L_data_mean)
            L_phys_norm = self.ema.normalize(1, L_phys)
            L_energy_norm = self.ema.normalize(2, L_energy_mean)
            L_reg_norm = self.ema.normalize(3, L_reg)

            # --- Weighted total ---
            total_loss = (
                lambdas["data"] * L_data_norm
                + lambdas["phys"] * L_phys_norm
                + lambdas["energy"] * L_energy_norm
                + lambdas["reg"] * L_reg_norm
            )

            # --- Per-loss diagnostic gradients (Gap #2, before main backward) ---
            is_diagnostic = (epoch > 0
                             and epoch % self.cfg.convergence_check_interval == 0)
            diag_grads = {}
            if is_diagnostic:
                diag_grads = self._compute_diagnostic_gradients(
                    L_data_mean, L_phys, L_energy_mean, lambdas,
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

            # Capture gradient norms after backward, before step clears them
            grad_metrics = {
                "epoch": epoch,
                "grad_phi_total": self._grad_norm(self.network.parameters()),
                "grad_delta_total": self._grad_norm(self.jc_layer.parameters()),
                **self._per_layer_grad_norms(),
                **diag_grads,
            }

            self.opt_nn.step()
            self.opt_jc.step()

            # --- Logging ---
            jc_params = self.jc_layer.get_params()
            jc_raw = self.jc_layer.get_raw()
            jc_sig = self.jc_layer.get_sigmoid_values()
            emas = self.ema.get_emas()

            rmse_data = math.sqrt(max(L_data_mean.item(), 0.0))
            rmse_phys = math.sqrt(max(L_phys.item(), 0.0))

            metrics = {
                "epoch": epoch,
                "phase": phase,
                "lr": lr,
                "lambda_data": lambdas["data"],
                "lambda_phys": lambdas["phys"],
                "lambda_energy": lambdas["energy"],
                "lambda_reg": lambdas["reg"],
                "L_data_raw": L_data_mean.item(),
                "L_phys_raw": L_phys.item(),
                "L_energy_raw": L_energy_mean.item(),
                "L_reg_raw": L_reg.item(),
                "RMSE_data": rmse_data,
                "RMSE_phys": rmse_phys,
                "EMA_data": emas[0],
                "EMA_phys": emas[1],
                "EMA_energy": emas[2],
                "EMA_reg": emas[3],
                "L_data_norm": L_data_norm.item(),
                "L_phys_norm": L_phys_norm.item(),
                "L_energy_norm": L_energy_norm.item(),
                "L_reg_norm": L_reg_norm.item(),
                "L_total": total_loss.item(),
                **{k: v for k, v in jc_params.items()},
                **{f"delta_{i}": v for i, (_, v) in enumerate(jc_raw.items())},
                "converged": converged,
            }
            self.logger.log_epoch(metrics)
            self.logger.log_gradients(grad_metrics)

            # --- Network health: per-layer rows (Gap #3) ---
            health_rows = self._build_health_rows(epoch)
            self.logger.log_health(health_rows)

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
            if epoch == (self.cfg.phase2_start + self.cfg.phase2_end) // 2:
                self._save_checkpoint("phase2_mid")
            if epoch == self.cfg.phase2_end:
                self._save_checkpoint("phase2_end")

            # Convergence check
            if (epoch > 0 and epoch % self.cfg.convergence_check_interval == 0
                    and phase >= 2 and not converged):
                if self._check_convergence():
                    converged = True
                    convergence_epoch = epoch
                    logger.info(f"Converged at epoch {epoch}")

            # Progress logging
            if epoch % 500 == 0 or epoch == self.cfg.max_epochs - 1:
                logger.info(
                    f"Epoch {epoch}/{self.cfg.max_epochs} | Phase {phase} | "
                    f"RMSE_data={rmse_data:.2f} MPa  RMSE_phys={rmse_phys:.2f} MPa | "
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
        if epoch < self.cfg.phase2_end:
            return 2
        return 3

    def _get_lambdas(self, epoch: int, phase: int) -> Dict[str, float]:
        lam = {"data": 1.0, "phys": 0.0, "energy": 0.0, "reg": self.cfg.lambda_reg}
        if phase >= 2:
            # Linear ramp from 0 → 1
            progress = min(
                (epoch - self.cfg.phase2_start) / max(self.cfg.phase2_end - self.cfg.phase2_start, 1),
                1.0,
            )
            lam["phys"] = progress
        if phase >= 3:
            lam["phys"] = 1.0
            lam["energy"] = self.cfg.lambda_energy
        return lam

    def _get_lr(self, epoch: int, phase: int) -> float:
        if phase < 3:
            return self.cfg.lr_initial
        # Cosine annealing in Phase 3
        phase3_epoch = epoch - self.cfg.phase2_end
        phase3_total = self.cfg.max_epochs - self.cfg.phase2_end
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * phase3_epoch / max(phase3_total, 1)))
        return self.cfg.lr_final + (self.cfg.lr_initial - self.cfg.lr_final) * cosine_decay

    def _get_jc_lr(self, epoch: int, phase: int) -> float:
        if phase < 3:
            return self.cfg.jc_lr
        phase3_epoch = epoch - self.cfg.phase2_end
        phase3_total = self.cfg.max_epochs - self.cfg.phase2_end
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

    def _global_range(self, field: str):
        """Get (min, max) across all tests for a field."""
        arrays = [getattr(t, field) for t in self.dataset.tests]
        combined = np.concatenate(arrays)
        return (float(combined.min()), float(combined.max()))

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
        L_energy: torch.Tensor,
        lambdas: Dict[str, float],
    ) -> Dict[str, float]:
        """Per-loss gradient decomposition (periodic diagnostic, Gap #2).

        Requires separate backward passes per loss component. Called only at
        convergence_check_interval epochs to avoid paying 4x backward cost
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

        # grad_L_energy_phi — energy loss gradient on NN
        if lambdas["energy"] > 0:
            result["grad_L_energy_phi"] = _nn_grad_norm_from(L_energy)
        else:
            result["grad_L_energy_phi"] = 0.0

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
