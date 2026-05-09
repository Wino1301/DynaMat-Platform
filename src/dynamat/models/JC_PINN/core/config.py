"""TrainingConfig dataclass for JC-PINN hyperparameters.

Role
----
Single source of truth for every hyperparameter the JC-PINN trainer
reads.  Consumed by :class:`JCPINNTrainer` (one-to-one), by
:class:`EnsembleConfig` (per-seed/per-sweep override base), and by
:func:`load_constitutive_model` (architecture defaults during
checkpoint reconstruction when the checkpoint omits arch fields).

Parameters are grouped by phase of the 3-phase curriculum:

- **Phase 1** (epochs ``[0, phase1_epochs)``) — data-only warm-up,
  ``lambda_phys = lambda_jc_direct = lambda_phys_off = 0``.  Network
  fits observed stress; JC parameters drift only via the bound
  penalty.
- **Phase 2** (epochs ``[phase2_start, phase3_start)``) — physics
  ramp.  ``lambda_phys`` / ``lambda_jc_direct`` / ``lambda_phys_off``
  ramp linearly from 0 to their ``cfg`` values.  Both NN and JC
  parameters now learn from collocation + valid-window data.
- **Phase 3** (epochs ``[phase3_start, max_epochs)``) — full-weight
  + cosine LR annealing on both the NN and JC optimizers.

Ontology Terms
--------------
None directly used at runtime.  However, **every field in this
dataclass shadows an ontology property** under
:class:`dyn:PINNHyperparameterConfig`; see
:data:`dynamat.models.JC_PINN.io.ttl_writer._PINN_HYPERPARAMETER_MAP`
for the field-name → ontology-property mapping consumed at
serialization time.  Adding a new field here requires a parallel
update to that map AND to the ontology TTL — see the doc pass plan's
"Hyperparameter map → ontology-driven (option I2)" deferred item.

Related Modules
---------------
- :mod:`dynamat.models.JC_PINN.core.training` — primary consumer;
  every field is read at least once in :meth:`JCPINNTrainer.__init__`
  or :meth:`JCPINNTrainer.train`.
- :mod:`dynamat.models.JC_PINN.ensemble.runner` — per-seed override
  via ``dataclasses.replace`` in sweep mode.
- :mod:`dynamat.models.JC_PINN.io.ttl_writer` — serializes a populated
  ``TrainingConfig`` into a :class:`dyn:PINNHyperparameterConfig`
  blank node attached to the calibration activity.
- :mod:`dynamat.models.JC_PINN.forward.checkpoint` — uses the
  architecture fields (``branch_dims``, ``coupling_dims``,
  ``activation``, ``output_activation``) as defaults when the
  checkpoint does not embed its own.

Public API
----------
- :class:`TrainingConfig`
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Hyperparameters for JC-PINN training.

    Defaults reflect the values that produced the SS316 5-seed
    ensemble in April 2026 (see ``project_jcpinn_calibration_progress.md``).

    Attributes
    ----------
    branch_dims : tuple[int, ...]
        Hidden-layer widths for each of the 3 1D branches in
        :class:`SeparableNetwork`.
    coupling_dims : tuple[int, ...] | None
        Hidden-layer widths for the 3→1 coupling network.  ``None``
        disables coupling (pure-separable backbone).
    activation : str
        Hidden-layer activation name; one of ``"tanh"``, ``"relu"``,
        ``"silu"``.
    output_activation : str
        Final positivity-enforcing activation; one of
        ``"softplus"``, ``"relu"``.
    phase1_epochs : int
        End of Phase 1 (data-only warm-up).
    phase2_start : int
        Start of Phase 2 (physics ramp).  Typically equals
        ``phase1_epochs``.
    phase3_start : int
        Start of Phase 3 (full-weight + cosine LR annealing).
    max_epochs : int
        Total epochs to train.
    lr_initial, lr_final : float
        NN learning rate bounds for the cosine annealing in Phase 3.
    ema_alpha : float
        Smoothing factor for the EMA loss normalizer
        (:class:`EMANormalizer`).
    lambda_phys, lambda_jc_direct, lambda_phys_off, lambda_bound : float
        Loss-term weights at full strength (Phase 3).  ``lambda_data``
        is always 1.0 and not configurable.  Phase 2 ramps the first
        three from 0 to these values linearly; ``lambda_bound`` is
        constant from Phase 2 onward.
    jc_optimizer : str
        ``"sgd"`` or ``"adam"`` for the JC-parameter optimizer.  SGD
        is recommended (default) — Adam's moment buffers can explode
        when fed the noisy collocation gradients.
    jc_lr, jc_lr_final : float
        JC parameter learning rate bounds (cosine annealing in Phase 3).
        Independent of NN ``lr_initial`` / ``lr_final``.
    jc_momentum : float
        SGD momentum for the JC optimizer.  Default 0 to avoid
        oscillation amplification from collocation noise.
    jc_grad_clip : float
        Max gradient norm for JC parameters (delta).  Bounds the
        per-step update magnitude even under occasional outlier
        gradients.
    collocation_ratio : float
        On-trajectory collocation points per test, as a fraction of
        the test's loading-window length.  ``1.0`` = one collocation
        point per data point.
    collocation_early_strain : float
        Upper bound of the "early dense-sampling" region in strain
        space.  On-trajectory collocation samples uniformly in time
        within this region.
    collocation_early_frac : float
        Fraction of on-trajectory collocation points placed in the
        early region.  Late-region samples are normal-distributed in
        time.
    on_trajectory_resample_interval : int
        ``0`` = sample once at init and reuse every epoch (fixed,
        recommended for JC parameter stability).  ``N > 0`` =
        resample every N epochs.
    off_trajectory_n_points : int
        Number of off-trajectory (ε, ε̇, T*) draws for the NN→JC
        regularization loss.  Sampled uniformly in ε, T* and
        log-uniformly in ε̇ within the data bounding box.
    off_trajectory_resample_interval : int
        ``0`` = fixed; ``N > 0`` = resample every N epochs.
    log_interval : int
        Epoch interval for gradient norms, health rows, and CSV
        flushes.  Convergence checks reuse this cadence.
    convergence_check_interval : int
        Epoch interval for the convergence check (typically same as
        ``log_interval``).
    data_loss_rel_tol, phys_loss_rel_tol : float
        Relative-change tolerance over ``convergence_check_interval``
        epochs for the convergence-stable test.
    param_rel_tol : float
        Per-parameter relative-change tolerance (more stringent than
        loss tolerances since JC params should plateau before the
        losses fully settle).
    sigmoid_healthy_min, sigmoid_healthy_max : float
        Sigmoid(δ) corridor for the convergence-healthy test.  All 5
        parameters must be inside this band before convergence is
        declared.
    seed : int
        Reproducibility seed for ``torch.manual_seed`` and
        ``numpy.random.seed``.

    Notes
    -----
    The ``lambda_data`` weight is hardcoded to 1.0 in the trainer
    (:meth:`JCPINNTrainer._get_lambdas`) — it is NOT a configurable
    field here.  All other lambdas are scaled relative to it.
    """

    # Architecture (separable backbone: 1D branches + coupling)
    branch_dims: tuple[int, ...] = (32, 32)       # hidden dims for each 1D branch
    coupling_dims: tuple[int, ...] | None = (16, 16)  # None = pure separable (no coupling)
    activation: str = "tanh"
    output_activation: str = "softplus"

    # Curriculum phases
    phase1_epochs: int = 500        # data-only warm-up
    phase2_start: int = 500         # physics ramp start
    phase3_start: int = 2000        # full-weight + cosine LR annealing start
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
    on_trajectory_resample_interval: int = 0  # 0 = fixed at init; N > 0 = resample every N epochs

    # Off-trajectory collocation — independent (ε, ε̇, T*) draws for NN surface
    off_trajectory_n_points: int = 5000  # Number of off-trajectory collocation points
    off_trajectory_resample_interval: int = 0  # 0 = fixed at init; N > 0 = resample every N epochs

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
