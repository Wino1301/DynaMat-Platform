"""TrainingConfig dataclass for JC-PINN hyperparameters."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class TrainingConfig:
    """Hyperparameters for JC-PINN training."""

    # Architecture
    hidden_dims: Tuple[int, ...] = (64, 64, 64)
    activation: str = "tanh"
    output_activation: str = "softplus"

    # Curriculum phases
    phase1_epochs: int = 500        # data-only warm-up
    phase2_start: int = 500         # physics ramp start
    phase2_end: int = 2000          # physics ramp end
    max_epochs: int = 5000          # total epochs

    # Optimizer
    lr_initial: float = 1e-3
    lr_final: float = 1e-5          # for cosine annealing in Phase 3

    # Loss weights
    ema_alpha: float = 0.01
    collocation_ratio: int = 3
    lambda_energy: float = 0.1
    lambda_reg: float = 0.01

    # JC parameter optimizer
    jc_optimizer: str = "sgd"       # "sgd" or "adam"
    jc_lr: float = 1e-2             # JC learning rate (independent of NN lr)
    jc_lr_final: float = 1e-4       # JC LR for cosine annealing in Phase 3
    jc_momentum: float = 0.9        # SGD momentum (ignored if adam)
    jc_grad_clip: float = 10.0      # Max gradient norm for JC delta params

    # Minimum stress threshold (MPa) — points below this are zeroed in w_point
    min_stress_threshold: float = 10.0

    # Convergence criteria (checked every 100 epochs)
    convergence_check_interval: int = 100
    data_loss_rel_tol: float = 0.01       # <1% change over 100 epochs
    phys_loss_rel_tol: float = 0.01
    param_rel_tol: float = 0.005          # <0.5% change over 100 epochs
    sigmoid_healthy_min: float = 0.05
    sigmoid_healthy_max: float = 0.95

    # Reproducibility
    seed: int = 42
