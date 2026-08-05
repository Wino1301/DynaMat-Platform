"""TrainingConfig dataclass for PINN hyperparameters.

Role
----
Single source of truth for every hyperparameter the PINN trainer
reads.  Consumed by :class:`PINNTrainer` (one-to-one), by
:class:`EnsembleConfig` (per-seed/per-sweep override base), and by
:func:`load_constitutive_model` (architecture defaults during
checkpoint reconstruction when the checkpoint omits arch fields).

Parameters are grouped by phase of the 3-phase curriculum:

- **Phase 1** (epochs ``[0, phase1_epochs)``) — data-only warm-up,
  ``lambda_phys = lambda_constitutive_direct = lambda_phys_off = 0``.  Network
  fits observed stress; JC parameters drift only via the bound
  penalty.
- **Phase 2** (epochs ``[phase2_start, phase3_start)``) — physics
  ramp.  ``lambda_phys`` / ``lambda_constitutive_direct`` / ``lambda_phys_off``
  ramp linearly from 0 to their ``cfg`` values.  Both NN and JC
  parameters now learn from collocation + valid-window data.
- **Phase 3** (epochs ``[phase3_start, max_epochs)``) — full-weight
  + cosine LR annealing on both the NN and JC optimizers.

Ontology Terms
--------------
None directly used at runtime.  However, **every field in this
dataclass shadows an ontology property** under
:class:`dyn:PINNHyperparameterConfig`.  The field-name → ontology-
property bridge lives in the ontology itself: each property carries
``gui:hasFieldName "<TrainingConfig field>"``, resolved at write time
by :meth:`dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter._load_hyperparameter_schema`.
Adding a new field here requires a parallel update to the ontology
(declare the property + its ``gui:hasFieldName``) — no writer edit
needed unless the new field requires non-default value coercion.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — primary consumer;
  every field is read at least once in :meth:`PINNTrainer.__init__`
  or :meth:`PINNTrainer.train`.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — per-seed override
  via ``dataclasses.replace`` in sweep mode.
- :mod:`dynamat.models.calibration.io.ttl_writer` — serializes a populated
  ``TrainingConfig`` into a :class:`dyn:PINNHyperparameterConfig`
  blank node attached to the calibration activity.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` — uses the
  architecture fields (``branch_dims``, ``coupling_dims``,
  ``activation``, ``output_activation``) as defaults when the
  checkpoint does not embed its own.

Public API
----------
- :class:`TrainingConfig`
- :func:`parse_fixed_params`
- :func:`format_fixed_params`
"""

import math
import re
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Hyperparameters for PINN training.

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
    anchor_branches : bool
        Gauge-fix the separable backbone: ``f_rate`` is divided by its
        value at the dataset's ``edot_ref`` and ``f_temp`` by its value
        at ``T* = 0``, so both read as JC-like factors anchored at 1.0
        and the stress scale lives entirely in ``f_eps``.  Removes the
        scale gauge freedom that otherwise parks every branch near the
        cube root of the stress level (~10).  Default ``False``
        preserves the legacy unanchored forward pass (and every
        pre-existing checkpoint).
    temp_freeze_epochs : int
        Freeze the temperature branch for the first N epochs: its
        final layer is zero-initialised (constant output — exactly 1.0
        under ``anchor_branches``) and all its parameters are excluded
        from gradient updates until epoch N.  Strain hardening is
        thereby forced into ``f_eps`` while T\\* is collinear with
        strain (the §4.5 leakage of ``docs/SS316_PINN_CAMPAIGN.md``);
        after unfreezing, ``f_temp`` can only learn what the strain
        branch does not already explain.  ``0`` (default) disables the
        freeze.  Typical values: ``phase2_start`` (freeze through the
        data-only phase) or ``phase3_start`` (through the ramp).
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
    lambda_phys, lambda_constitutive_direct, lambda_phys_off, lambda_bound : float
        Loss-term weights at full strength (Phase 3).  ``lambda_data``
        is always 1.0 and not configurable.  Phase 2 ramps the first
        three from 0 to these values linearly; ``lambda_bound`` is
        constant from Phase 2 onward.
    lambda_temp_flat : float
        Weight of the flat-temperature prior on the NN's ``f_temp``
        branch (:func:`compute_temp_flat_penalty`).  ``0.0`` (default)
        disables it.  Unlike the physics weights it is **constant from
        epoch 0, unramped** — the T*-impersonates-strain degeneracy it
        exists to prevent forms early, while the physics losses are
        still weak, which is exactly when the ``best_data`` checkpoint
        tends to latch (run JCPINN_SS316_014).  The penalty is
        dimensionless and bypasses EMA normalization, so its
        contribution vanishes as the branch flattens instead of being
        renormalized back to O(1).
    elastic_cap_training : bool
        Apply the platform's elastic-cap rule
        ``sigma = min(E*max(eps, 0), sigma_head)`` **inside training** —
        on the NN prediction entering the data loss and on the
        constitutive prediction entering the direct-to-data loss.
        ``min`` selects branches, so wherever the elastic line wins the
        head receives zero gradient: sub-yield data can no longer drag
        the head (JC is invalid below yield — its toe over-prediction
        biases A/n; run 049's C collapse was toe data reaching the head)
        while under-prediction below the elastic line is still
        penalized.  Aligns the training objective with assessment, which
        already scores capped predictions (``model_assessor``).  The
        physics losses stay uncapped — capping both sides of an NN↔JC
        consistency term only blinds it below the crossover.  Requires
        the material card to carry ``dyn:hasElasticModulus`` (trainer
        construction raises otherwise).  ``False`` (default) preserves
        the historical objective — RMSE/latch values are not comparable
        across the flag.
    constitutive_optimizer : str
        ``"sgd"`` or ``"adam"`` for the JC-parameter optimizer.  SGD
        is recommended (default) — Adam's moment buffers can explode
        when fed the noisy collocation gradients.
    constitutive_lr, constitutive_lr_final : float
        JC parameter learning rate bounds (cosine annealing in Phase 3).
        Independent of NN ``lr_initial`` / ``lr_final``.
    constitutive_momentum : float
        SGD momentum for the JC optimizer.  Default 0 to avoid
        oscillation amplification from collocation noise.
    constitutive_grad_clip : float
        Max gradient norm for JC parameters (delta).  Bounds the
        per-step update magnitude even under occasional outlier
        gradients.
    fixed_params : dict[str, float] | None
        Constitutive parameters held **fixed** at the given physical
        value for the whole run, keyed by parameter name — model-
        agnostic (names are validated against the active model's
        ``param_names`` at trainer construction; values must lie inside
        the bounds card's corridor).  Fixed entries are excluded from
        gradient updates, the bound penalty, and the Hessian SE
        computation (SE reported as 0 with identifiability flag
        ``"fixed"``).  ``None`` (default) = all parameters trainable.
        Serialized to TTL as the semicolon-separated string
        ``"A=575.0;m=1.0"`` (see :func:`format_fixed_params` /
        :func:`parse_fixed_params`).
    collocation_ratio : float
        On-trajectory collocation points per test, as a fraction of the
        test's *full record* length — not the loading window, though the
        points themselves are drawn inside that window (see
        :meth:`PINNTrainer._sample_on_trajectory`, which counts against
        ``td["strain"].shape[0]``).  ``1.0`` = one collocation point per
        record sample, which realises ~1.9 points per in-window sample
        on the SS316 campaign.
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
    metrics_interval : int or None
        Epoch interval between ``logs/epoch_metrics.csv`` rows.  Default
        ``20``; ``None`` follows ``log_interval``.

        A row costs ~19 blocking GPU syncs to assemble (one ``.item()``
        per loss term plus the parameter-vector transfer), so writing
        one per epoch made a 20k-epoch run pay for 20k of them to
        produce a curve that reads the same at a few hundred points.
        Raising the interval thins the CSV and removes the syncs; the
        convergence check is unaffected because it reads the trainer's
        own per-epoch history rather than the file.

        Rows on ``log_interval`` epochs and on phase boundaries are
        always written regardless of this value, so the downstream
        readers that stride the file by epoch (the evaluation page's
        trajectory table, the live progress poll) keep finding the rows
        they look for.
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
    sigmoid_corridor : tuple[float, float]
        Single sigmoid-space corridor consumed by **both** the
        soft-wall bound penalty (:func:`compute_bound_penalty`) and
        the convergence-healthy check
        (:meth:`PINNTrainer._check_convergence`).  Inside the band
        the penalty is zero and the convergence check accepts the
        parameter; outside, the penalty grows quadratically and
        convergence is refused.  Default ``(0.10, 0.90)`` — widen
        toward ``(0.05, 0.95)`` to let parameters settle nearer their
        physical bounds; narrow toward ``(0.20, 0.80)`` for a more
        aggressive midpoint bias.
    random_constitutive_init : bool, default False
        If True, the trainer constructs :class:`ParameterLayer` with
        ``random_init=True`` — JC parameters start at a random point
        uniformly sampled within bounds (``sigmoid(δ) ~ U(0, 1)``).
        Combined with the per-seed ``torch.manual_seed(...)`` already
        applied by the trainer, this gives genuinely independent
        initial conditions across an ensemble of seeds.  Default
        ``False`` preserves the legacy midpoint init.  Mutually
        exclusive with passing ``init_params`` to
        :class:`PINNTrainer` (warm-start workflow).
    seed : int
        Reproducibility seed for ``torch.manual_seed`` and
        ``numpy.random.seed``.

    Notes
    -----
    The ``lambda_data`` weight is hardcoded to 1.0 in the trainer
    (:meth:`PINNTrainer._get_lambdas`) — it is NOT a configurable
    field here.  All other lambdas are scaled relative to it.
    """

    # Architecture (separable backbone: 1D branches + coupling).
    # Defaults match the canonical calibration notebook configuration
    # (notebooks/JC-PINN/JC_PINN_Calibration.ipynb) and the SeparableNetwork
    # / EMANormalizer constructor defaults, so direct construction in
    # notebooks and tests yields identical behaviour to the config-driven
    # trainer.
    branch_dims: tuple[int, ...] = (16, 16)       # hidden dims for each 1D branch
    coupling_dims: tuple[int, ...] | None = (16, 16)  # None = pure separable (no coupling)
    activation: str = "silu"
    output_activation: str = "softplus"
    anchor_branches: bool = False    # gauge-fix: f_rate(edot_ref) = f_temp(0) = 1
    temp_freeze_epochs: int = 0      # freeze f_temp (constant) for the first N epochs; 0 = off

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
    lambda_constitutive_direct: float = 1.0    # Direct JC-to-data loss weight
    lambda_phys_off: float = 0.1     # Off-trajectory NN→JC regularization (ramps in Phase 2)
    lambda_bound: float = 1.0        # Soft-wall penalty on JC params near bounds (Phase 2+)
    lambda_temp_flat: float = 0.0    # Flat-T* prior on the NN temperature branch (0 = off)
    elastic_cap_training: bool = False  # cap sigma at E*eps inside L_data / L_model_direct (opt-in)

    # JC parameter optimizer
    constitutive_optimizer: str = "sgd"       # "sgd" or "adam"
    constitutive_lr: float = 1e-1             # JC learning rate (independent of NN lr)
    constitutive_lr_final: float = 1e-4       # JC LR for cosine annealing in Phase 3
    constitutive_momentum: float = 0.0        # SGD momentum (0 avoids oscillation from collocation noise)
    constitutive_grad_clip: float = 10.0      # Max gradient norm for JC delta params
    fixed_params: dict[str, float] | None = None  # {name: value} held fixed (excluded from training); None = all trainable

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

    # Epoch-metrics CSV row cadence.  20 keeps the loss curve visually
    # indistinguishable from a per-epoch log at ~1/20th the rows; None
    # follows log_interval.  Log epochs and phase boundaries are always
    # written on top of this.
    metrics_interval: int | None = 20

    # Convergence criteria (checked every 100 epochs)
    convergence_check_interval: int = 100
    data_loss_rel_tol: float = 0.01       # <1% change over 100 epochs
    phys_loss_rel_tol: float = 0.01
    param_rel_tol: float = 0.005          # <0.5% change over 100 epochs
    sigmoid_corridor: tuple[float, float] = (0.10, 0.90)

    # JC parameter initialisation strategy (mutually exclusive with
    # PINNTrainer's ``init_params`` warm-start kwarg)
    random_constitutive_init: bool = False

    # Reproducibility
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate field constraints; raise ``ValueError`` on violation.

        Catches the most common authoring mistakes — degenerate phase
        ordering (which would silently collide phase-boundary
        checkpoints in ``PINNTrainer._save_checkpoint``), inverted
        LR ranges, out-of-band ``ema_alpha``, empty ``branch_dims``,
        and out-of-band collocation fractions.  Runs once at
        construction; the dataclass itself remains immutable in
        spirit (no validation on subsequent field assignment).
        """
        if not (0 <= self.phase1_epochs <= self.phase2_start
                < self.phase3_start <= self.max_epochs):
            raise ValueError(
                "Phase boundaries must satisfy "
                "0 <= phase1_epochs <= phase2_start < phase3_start <= max_epochs; "
                f"got phase1_epochs={self.phase1_epochs}, "
                f"phase2_start={self.phase2_start}, "
                f"phase3_start={self.phase3_start}, "
                f"max_epochs={self.max_epochs}"
            )
        if self.lr_initial < self.lr_final:
            raise ValueError(
                f"lr_initial ({self.lr_initial}) must be >= lr_final "
                f"({self.lr_final}) for cosine annealing to make sense"
            )
        if self.constitutive_lr < self.constitutive_lr_final:
            raise ValueError(
                f"constitutive_lr ({self.constitutive_lr}) must be >= constitutive_lr_final "
                f"({self.constitutive_lr_final}) for cosine annealing to make sense"
            )
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(
                f"ema_alpha must be in (0, 1]; got {self.ema_alpha}"
            )
        # ``0`` is rejected rather than treated as "never": a run with no
        # epoch_metrics rows has no loss curve, and the evaluation page is
        # the only view of the log once a run is reloaded.  Use ``None``
        # (follow log_interval) or a positive stride.
        if self.metrics_interval is not None and self.metrics_interval < 1:
            raise ValueError(
                "metrics_interval must be >= 1 or None (follow log_interval); "
                f"got {self.metrics_interval}"
            )
        if not self.branch_dims:
            raise ValueError("branch_dims must be a non-empty tuple")
        if self.coupling_dims is not None and not self.coupling_dims:
            raise ValueError(
                "coupling_dims must be non-empty when set; pass None to disable coupling"
            )
        if self.temp_freeze_epochs < 0:
            raise ValueError(
                f"temp_freeze_epochs must be >= 0; got {self.temp_freeze_epochs}"
            )
        if self.fixed_params is not None:
            # Names are validated against the active model's param set by
            # ParameterLayer (the config is model-agnostic); here only the
            # shape and finiteness are checked.
            if not isinstance(self.fixed_params, dict):
                raise ValueError(
                    "fixed_params must be a dict of {name: value}; "
                    f"got {type(self.fixed_params).__name__}"
                )
            for name, value in self.fixed_params.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        f"fixed_params keys must be non-empty parameter "
                        f"names; got {name!r}"
                    )
                try:
                    fv = float(value)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"fixed_params[{name!r}]={value!r} is not numeric"
                    ) from None
                if not math.isfinite(fv):
                    raise ValueError(
                        f"fixed_params[{name!r}]={fv} must be finite"
                    )
        if not (0.0 <= self.collocation_early_frac <= 1.0):
            raise ValueError(
                f"collocation_early_frac must be in [0, 1]; "
                f"got {self.collocation_early_frac}"
            )
        if self.constitutive_optimizer not in ("sgd", "adam"):
            raise ValueError(
                f"constitutive_optimizer must be 'sgd' or 'adam'; got {self.constitutive_optimizer!r}"
            )
        if (not isinstance(self.sigmoid_corridor, tuple)
                or len(self.sigmoid_corridor) != 2):
            raise ValueError(
                "sigmoid_corridor must be a 2-tuple (low, high); "
                f"got {self.sigmoid_corridor!r}"
            )
        low, high = self.sigmoid_corridor
        if not (0.0 < low < high < 1.0):
            raise ValueError(
                "sigmoid_corridor must satisfy 0 < low < high < 1; "
                f"got {self.sigmoid_corridor}"
            )


def format_fixed_params(fixed: dict[str, float] | None) -> str:
    """Serialize a fixed-parameter dict to its TTL string form.

    ``{"A": 575.0, "m": 1.0}`` → ``"A=575.0;m=1.0"``.  Values are
    rendered with ``repr`` so the full float precision survives the
    round-trip.  ``None`` or an empty dict serialize to the empty
    string (the writer skips ``None`` fields entirely; an empty string
    parses back to ``None``).

    Parameters
    ----------
    fixed : dict[str, float] or None
        Fixed-parameter mapping (:attr:`TrainingConfig.fixed_params`).

    Returns
    -------
    str
        Semicolon-separated ``name=value`` entries; ``""`` when
        nothing is fixed.
    """
    if not fixed:
        return ""
    return ";".join(f"{name}={float(value)!r}" for name, value in fixed.items())


def parse_fixed_params(text: str | None) -> dict[str, float] | None:
    """Parse the TTL / form string form back into a fixed-parameter dict.

    Inverse of :func:`format_fixed_params`.  Accepts ``;`` or ``,`` as
    entry separators and tolerates whitespace, so hand-typed GUI input
    like ``"A = 575, m = 1"`` parses.  Empty / whitespace-only input
    and the literal ``"none"`` return ``None`` (all trainable).

    Parameters
    ----------
    text : str or None
        Serialized fixed-parameter string, e.g. ``"A=575.0;m=1.0"``.

    Returns
    -------
    dict[str, float] or None
        Parsed mapping, or ``None`` when nothing is fixed.

    Raises
    ------
    ValueError
        On a malformed entry (missing ``=``, empty name, or a value
        that does not parse as a float).
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s or s.lower() == "none":
        return None
    fixed: dict[str, float] = {}
    for entry in re.split(r"[;,]", s):
        entry = entry.strip()
        if not entry:
            continue
        name, sep, value = entry.partition("=")
        name = name.strip()
        if not sep or not name:
            raise ValueError(
                f"fixed-params entry {entry!r} is not of the form "
                "'name=value'"
            )
        fixed[name] = float(value.strip())
    return fixed or None
