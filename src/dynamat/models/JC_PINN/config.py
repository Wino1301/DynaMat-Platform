"""TrainingConfig dataclass for JC-PINN hyperparameters."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class TrainingConfig:
    """Hyperparameters for JC-PINN training."""

    # Architecture
    network_type: str = "mlp"  # "mlp" (standard MLP) or "separable" (1D branches + coupling)
    hidden_dims: Tuple[int, ...] = (64, 64, 64)           # MLP hidden layers
    activation: str = "tanh"
    output_activation: str = "softplus"
    # Separable backbone (only used when network_type="separable")
    separable_branch_dims: Tuple[int, ...] = (32, 32)     # hidden dims for each 1D branch
    separable_coupling_dims: Tuple[int, ...] = (16, 16)   # hidden dims for coupling network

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
    lambda_phys: float = 0.3        # Physics coupling weight (NN↔JC) — on-trajectory
    lambda_jc_direct: float = 1.0    # Direct JC-to-data loss weight
    lambda_phys_off: float = 0.1     # Off-trajectory NN→JC regularization (Phase 3 only)
    lambda_bound: float = 1.0        # Soft-wall penalty on JC params near bounds (Phase 2+)

    # JC parameter optimizer
    jc_optimizer: str = "sgd"       # "sgd" or "adam"
    jc_lr: float = 1e-1             # JC learning rate (independent of NN lr)
    jc_lr_final: float = 1e-4       # JC LR for cosine annealing in Phase 3
    jc_momentum: float = 0.0        # SGD momentum (0 avoids oscillation from collocation noise)
    jc_grad_clip: float = 10.0      # Max gradient norm for JC delta params

    # On-trajectory collocation — sampling within the loading window
    collocation_ratio: float = 1.0   # Points per test relative to test length
    collocation_early_strain: float = 0.20   # Upper bound of early dense-sampling region
    collocation_early_frac: float = 0.50     # Fraction of points in early region

    # Off-trajectory collocation — independent (ε, ε̇, T*) draws for NN surface
    off_trajectory_n_points: int = 5000  # Number of off-trajectory collocation points

    # Minimum stress threshold (MPa) — points below this are zeroed in w_point
    min_stress_threshold: float = 10.0

    # Elastic regime threshold — points with ε < this value are excluded from
    # training (w_point zeroed) and replaced by σ = E·ε during prediction.
    min_strain_threshold: float = 0.0  # 0.0 = disabled; typical value: 0.007

    # Logging interval — gradient norms, health rows, and CSV flush every N epochs
    log_interval: int = 100

    # Convergence criteria (checked every 100 epochs)
    convergence_check_interval: int = 100
    data_loss_rel_tol: float = 0.01       # <1% change over 100 epochs
    phys_loss_rel_tol: float = 0.01
    param_rel_tol: float = 0.005          # <0.5% change over 100 epochs
    sigmoid_healthy_min: float = 0.05
    sigmoid_healthy_max: float = 0.95

    # Reproducibility
    seed: int = 42
