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
- :func:`spawn_seeds` / :func:`sequential_seeds`
- :data:`SEED_MAX` / :data:`MIN_ENSEMBLE_MEMBERS` /
  :data:`MIN_CAMPAIGN_SIZE`
- :data:`PHASE1_THERMAL_RATIO_LIMIT` (re-exported by ``training``)
"""

import math
import re
from dataclasses import dataclass

#: Accepted ``TrainingConfig.off_trajectory_form`` values: ``"value"``
#: matches the model's stress, ``"scaling"`` its rate/T* scaling.
_OFF_TRAJECTORY_FORMS = ("value", "scaling")

# ----------------------------------------------------------------------
# Checkpoint-selection rules — the defaults of the TrainingConfig fields
# of the same names.  Each run records the values it used, so changing a
# default here leaves older records saying what they were judged by.
# The trainer re-exports these names; the surface gate shares the three
# it reads (strain floor, spread strain, minimum spread).
# ----------------------------------------------------------------------

# Clean-surface probe geometry: strain levels x geomspaced rates the
# phase-3 monotonicity probe evaluates (48 points, one no_grad forward
# per probe — negligible against an epoch's batched pass).
_CLEAN_PROBE_STRAINS = 6
_CLEAN_PROBE_RATES = 8

# Probe strains start here rather than at the window's min_strain: the
# elastic toe below ~0.02 is covered by the export-side elastic cap, so
# requiring monotonicity there would gate the latch on a region the
# deliverable never reads raw.  0.02 keeps most of the corrupted
# low-strain band in scope (run 051 showed cleanliness there is
# reachable).
_CLEAN_PROBE_STRAIN_FLOOR = 0.02

# Stress decrease (MPa) across adjacent probe rates below which the drop
# is numerical noise, not an inversion — same magnitude as the
# assessment battery's monotone tolerance (run_battery._MONOTONE_TOL_MPA).
_CLEAN_MONO_TOL_MPA = 1e-3

# Minimum relative rate spread sigma(rate_hi)/sigma(rate_lo) - 1 at the
# reference strain for a snapshot to count as clean.  Rejects rate-flat
# degenerate surfaces (runs 025/035), which are trivially monotone: SS316
# data shows 5-10% over the tested decade, so 2% separates "weak but
# real" from "dead rate response".
_CLEAN_MIN_SPREAD = 0.02

# Strain at which the spread floor is read — the campaign's canonical
# probe strain (mid-window, clear of both the corrupted toe and the
# high-strain rollover).
_CLEAN_SPREAD_STRAIN = 0.10

#: Phase-1 temperature-branch ratio above which a run is flagged: the
#: network ended the data-only phase with its temperature branch carrying
#: the hardening (:meth:`SeparableNetwork.temperature_branch_ratio`).
#: Set 2026-12-15 on Al7075-T6, campaign 5 (250 runs) and Arm 3 (50).
#: Above 3, 79 of 83 runs failed the surface gate on delta dominance or
#: the f_T ratio, and the other 4 failed it too.  No passer read above
#: 2.69.  Phase 1 is identical across off-trajectory forms for a given
#: seed, so no later setting changes the reading.  The T* there is the
#: adiabatic estimate, which rises with strain; re-check the limit on
#: data with measured or independently varied temperatures.
PHASE1_THERMAL_RATIO_LIMIT = 3.0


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
    on_trajectory_n_points : int
        Number of on-trajectory collocation points for the whole
        campaign, split evenly across its tests and drawn inside each
        test's loading window (see
        :meth:`PINNTrainer._sample_on_trajectory`).  A total, like
        ``off_trajectory_n_points``: adding tests thins each test's share
        instead of growing the physics-loss cost, and a test's record
        length never buys it more points.  The default gives each of the
        22 SS316 baseline tests 25,000.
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
    off_trajectory_form : str
        What the off-trajectory loss asks of the NN (GUI: *Off-Trajectory
        Physics Form*).  ``"value"`` (default; *Model Shape Matching*):
        the NN's stress must equal the model's at every off-trajectory
        point, the behaviour of every run before this field existed.
        ``"scaling"`` (*Model Rate Matching (w Temperature Scaling)*):
        the points are drawn in ``off_trajectory_n_points // 2`` pairs
        that share a strain, and the NN's log-stress difference across
        each pair must equal the model's, so the model sets how stress
        scales with rate and T* while the data set its level and strain
        shape.  A pair whose strain falls outside the data's strain
        range has its second member at that range's nearest edge, with
        the same rate and T*, so the model's strain shape continues the
        NN's curve from the edge.  See
        :func:`~dynamat.models.calibration.pinn.core.losses.compute_scaling_loss`.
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
    stop_at_phase1_swap : bool, default False
        Whether a seed campaign stops members the Phase-1 check flags
        (GUI: *Stop at Phase-1 Swap*).  Recorded, not acted on here: the
        campaign worker reads it off the wizard state.
    phase1_thermal_ratio_limit : float or None, default 3.0
        Temperature-branch ratio above which the Phase-1 check flags the
        run.  ``None`` means the run was not checked.  Not on the form.
    clean_probe_strains, clean_probe_rates : int, default 6, 8
        Mesh of the phase-3 clean-surface probe behind ``best_clean``.
        Not on the form, like the four below.
    clean_probe_strain_floor : float, default 0.02
        Lowest probe strain.
    clean_mono_tol_mpa : float, default 1e-3
        Stress drop (MPa) across adjacent probe rates tolerated as noise.
    clean_min_spread : float, default 0.02
        Minimum relative rate spread at ``clean_spread_strain``.
    clean_spread_strain : float, default 0.10
        Strain at which the spread is read (nearest probe strain).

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
    elastic_cap_training: bool = False  # cap sigma at E*eps inside L_data / L_model_direct (opt-in)

    # JC parameter optimizer
    constitutive_optimizer: str = "sgd"       # "sgd" or "adam"
    constitutive_lr: float = 1e-1             # JC learning rate (independent of NN lr)
    constitutive_lr_final: float = 1e-4       # JC LR for cosine annealing in Phase 3
    constitutive_momentum: float = 0.0        # SGD momentum (0 avoids oscillation from collocation noise)
    constitutive_grad_clip: float = 10.0      # Max gradient norm for JC delta params
    fixed_params: dict[str, float] | None = None  # {name: value} held fixed (excluded from training); None = all trainable

    # On-trajectory collocation — sampling within the loading window
    on_trajectory_n_points: int = 550_000    # Campaign total, split evenly across the tests
    collocation_early_strain: float = 0.20   # Upper bound of early dense-sampling region
    collocation_early_frac: float = 0.50     # Fraction of points in early region
    on_trajectory_resample_interval: int = 0  # 0 = fixed at init; N > 0 = resample every N epochs

    # Input domain — the (ε, ε̇, T*) box the run is defined over.  One box
    # serves two consumers that must agree: the network's three 1D branches
    # are scaled across it (PINNTrainer._set_normalization) and the
    # off-trajectory collocation sampler draws from it (_prepare_data).
    # Keeping them identical is the point — a branch scaled over a span the
    # physics loss does not cover resolves the supervised region at a
    # fraction of its capacity and runs free over the rest.
    #
    # Every edge is an override: ``None`` (the default) derives it from the
    # loaded campaign, which is what every historical run did, so an
    # untouched config trains exactly as it did before these existed.
    # Derived edges come from in-window points — the rate floor from the
    # sustained-rate envelope (see ``_sustained_rate_box``), the rest from
    # the pooled min/max.  Widening an edge extends off-trajectory physics
    # supervision past the data, which is what a run needs when its
    # deliverable is read outside its own support.
    #
    # The reference strain rate is deliberately absent: it belongs to the
    # bounds card (``dyn:hasReferenceStrainRate``), because a C corridor is
    # authored *for* a reference rate and the two are inseparable.  The run
    # records which card it used via ``dyn:usedJCBounds`` / ``usedZABounds``.
    eps_box_min: float | None = None
    eps_box_max: float | None = None
    rate_box_min: float | None = None
    rate_box_max: float | None = None
    tstar_box_min: float | None = None
    tstar_box_max: float | None = None

    # Off-trajectory collocation — independent (ε, ε̇, T*) draws for NN surface
    off_trajectory_n_points: int = 5000  # Number of off-trajectory collocation points
    off_trajectory_resample_interval: int = 0  # 0 = fixed at init; N > 0 = resample every N epochs
    off_trajectory_form: str = "value"  # "value" (match model stress) | "scaling" (match model rate/T* scaling)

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
    #
    # ``root_seed`` is the one number the operator authors, and the only
    # one the GUI exposes.  It is the run's entropy source:
    #
    # - single-seed run — the trainer's seed, copied onto ``seed``.
    # - ensemble run — the entropy the member seeds are *spawned* from
    #   (:func:`spawn_seeds`), so one integer reproduces the whole
    #   ensemble rather than N integers.
    #
    # ``seed`` is what *this* trainer actually seeds torch and numpy with.
    # One trainer, one seed.  In an ensemble the runner replaces it per
    # member, so each member's card records the seed it really ran on
    # while every member's config records the shared root.
    root_seed: int = 42
    seed: int = 42

    # Ensemble shape.  A single trainer does not act on either of these —
    # they describe the *run* that owns it, and ``EnsembleRunner`` is what
    # reads them.  They live here because this dataclass is what the
    # hyperparameter TTL is written from and read back into: leaving them
    # on the wizard page (where they were until 2026-08-06) meant the
    # ensemble shape never round-tripped, and the run-folder loader had to
    # re-derive the member count by counting seed directories on disk.
    ensemble_enabled: bool = False
    ensemble_size: int = 5
    #: Whether the campaign refused to export gate-failing members
    #: (``dyn:hasDiscardFailingMembers``).  Recorded rather than acted
    #: on here: the campaign worker reads it off the wizard state, and
    #: this copy is what makes a run's card say whether the seeds that
    #: are MISSING from a campaign's numbering were discarded or never
    #: existed.
    discard_failing_members: bool = False
    #: Whether the campaign stopped members the Phase-1 check flagged
    #: (``dyn:hasStopAtPhase1Swap``).  Recorded rather than acted on here,
    #: like ``discard_failing_members``: the campaign worker reads it off
    #: the wizard state and arms the trainer's ``abort_on_phase1_swap``.
    stop_at_phase1_swap: bool = False

    # Checkpoint-selection rules.  Not on the form: the trainer reads them
    # from here, so the values a run records are the values it used.
    #: ``None`` = not checked.  A run recorded before the check existed
    #: reads back as ``None``; the run-folder loader sees to that.
    phase1_thermal_ratio_limit: float | None = PHASE1_THERMAL_RATIO_LIMIT
    clean_probe_strains: int = _CLEAN_PROBE_STRAINS
    clean_probe_rates: int = _CLEAN_PROBE_RATES
    clean_probe_strain_floor: float = _CLEAN_PROBE_STRAIN_FLOOR
    clean_mono_tol_mpa: float = _CLEAN_MONO_TOL_MPA
    clean_min_spread: float = _CLEAN_MIN_SPREAD
    clean_spread_strain: float = _CLEAN_SPREAD_STRAIN

    def __post_init__(self) -> None:
        """Validate field constraints; raise ``ValueError`` on violation.

        Catches the most common authoring mistakes — degenerate phase
        ordering (which would silently collide phase-boundary
        checkpoints in ``PINNTrainer._save_checkpoint``), inverted
        LR ranges, out-of-band ``ema_alpha``, empty ``branch_dims``,
        empty collocation sets and out-of-band collocation fractions.  Runs once at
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
        # Zero points is rejected, not read as "term off": the physics loss
        # is a mean over the points, so an empty set makes it NaN.  A
        # lambda of 0 is what turns a term off.
        for _name in ("on_trajectory_n_points", "off_trajectory_n_points"):
            _v = getattr(self, _name)
            if not isinstance(_v, int) or isinstance(_v, bool) or _v < 1:
                raise ValueError(f"{_name} must be an int >= 1; got {_v!r}")
        if self.off_trajectory_form not in _OFF_TRAJECTORY_FORMS:
            raise ValueError(
                f"off_trajectory_form must be one of {_OFF_TRAJECTORY_FORMS}; "
                f"got {self.off_trajectory_form!r}"
            )
        # The scaling form compares points in pairs; one point is no pair.
        if self.off_trajectory_form == "scaling" and self.off_trajectory_n_points < 2:
            raise ValueError(
                "off_trajectory_n_points must be >= 2 under the scaling form "
                f"(its points come in pairs); got {self.off_trajectory_n_points}"
            )
        if not (0.0 <= self.collocation_early_frac <= 1.0):
            raise ValueError(
                f"collocation_early_frac must be in [0, 1]; "
                f"got {self.collocation_early_frac}"
            )
        # Input-domain overrides.  Each edge is independently optional, so
        # only a pair that is actually present can be ordered against
        # itself.  Strain and T* are dimensionless and may sit at exactly 0
        # (a T* floor of 0 is the room-temperature start of every SHPB
        # pulse); a rate of 0 has no logarithm and the rate box is sampled
        # log-uniformly, so its edges must be strictly positive.
        for _name, _floor_ok in (
            ("eps_box_min", True), ("eps_box_max", False),
            ("rate_box_min", False), ("rate_box_max", False),
            ("tstar_box_min", True), ("tstar_box_max", False),
        ):
            _v = getattr(self, _name)
            if _v is None:
                continue
            if not math.isfinite(_v) or _v < 0.0 or (_v == 0.0 and not _floor_ok):
                raise ValueError(
                    f"{_name} must be a finite "
                    f"{'non-negative' if _floor_ok else 'positive'} value or "
                    f"None to derive it from the dataset; got {_v}"
                )
        for _lo_name, _hi_name in (
            ("eps_box_min", "eps_box_max"),
            ("rate_box_min", "rate_box_max"),
            ("tstar_box_min", "tstar_box_max"),
        ):
            _lo, _hi = getattr(self, _lo_name), getattr(self, _hi_name)
            if _lo is not None and _hi is not None and _lo >= _hi:
                raise ValueError(
                    f"{_lo_name} ({_lo}) must be < {_hi_name} ({_hi}); the "
                    "off-trajectory sampler draws between them"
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
        for _name in ("root_seed", "seed"):
            _v = getattr(self, _name)
            if not isinstance(_v, int) or isinstance(_v, bool) or not (
                0 <= _v <= SEED_MAX
            ):
                raise ValueError(
                    f"{_name} must be an int in [0, {SEED_MAX}]; got {_v!r}"
                )
        # Only checked when it will actually be used — a single-seed run
        # carries whatever the field last held, and rejecting that would
        # make toggling campaign mode off a validation error.  Floor is
        # the CAMPAIGN's (2), not the ensemble's (3), since 2026-08-10:
        # ensemble_enabled now means "seed campaign" and a small campaign
        # legitimately tops up an existing pool of gate-passers; the
        # 3-member rule bites at merge time (ensemble_merge.MIN_MEMBERS).
        if self.ensemble_enabled and self.ensemble_size < MIN_CAMPAIGN_SIZE:
            raise ValueError(
                f"ensemble_size must be >= {MIN_CAMPAIGN_SIZE} when "
                f"ensemble_enabled; got {self.ensemble_size}. A campaign "
                "of one is a single run — turn the toggle off instead."
            )
        _limit = self.phase1_thermal_ratio_limit
        if _limit is not None and not (math.isfinite(_limit) and _limit > 0.0):
            raise ValueError(
                "phase1_thermal_ratio_limit must be a finite positive value "
                f"or None (not checked); got {_limit}"
            )
        # The probe needs two rates to see an inversion or a spread.
        for _name, _floor in (("clean_probe_strains", 1), ("clean_probe_rates", 2)):
            _v = getattr(self, _name)
            if not isinstance(_v, int) or isinstance(_v, bool) or _v < _floor:
                raise ValueError(f"{_name} must be an int >= {_floor}; got {_v!r}")
        for _name in (
            "clean_probe_strain_floor", "clean_mono_tol_mpa",
            "clean_min_spread", "clean_spread_strain",
        ):
            _v = getattr(self, _name)
            if not math.isfinite(_v) or _v < 0.0:
                raise ValueError(
                    f"{_name} must be a finite non-negative value; got {_v}"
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


#: Upper bound on a seed.  Signed 32-bit, which both torch and numpy RNG
#: seeders accept without a platform-dependent warning.
SEED_MAX: int = 2**31 - 1

#: Floor on an ensemble's member count.  A median and an
#: IQR over fewer members describe nothing, and the ensemble parameter card
#: quotes both as its consensus and its uncertainty.  Enforced at merge
#: time (``ensemble_merge.MIN_MEMBERS`` mirrors it) and by the legacy
#: inline-ensemble config validation.
MIN_ENSEMBLE_MEMBERS: int = 3

#: Floor on a seed campaign's size, mirrored by the SHACL
#: ``sh:minInclusive`` on ``dyn:hasEnsembleMemberCount`` (2026-08-10
#: campaign semantics).  Deliberately BELOW :data:`MIN_ENSEMBLE_MEMBERS`:
#: a campaign produces *candidate* members, and a small one legitimately
#: tops up an existing pool of gate-passers — the 3-member rule bites
#: where it belongs, when the ensemble is merged.
MIN_CAMPAIGN_SIZE: int = 2


def spawn_seeds(root_seed: int, n: int) -> list[int]:
    """Derive ``n`` decorrelated member seeds from one root seed.

    This is what makes an ensemble reproducible from a single integer.
    Before 2026-08-06 the members came from :func:`secrets.randbelow`,
    which is deliberately unreproducible from any input — the seeds were
    *recorded* on each member's card but could never be regenerated, so
    re-running a published ensemble meant reading N cards and re-entering
    them by hand.

    Uses :class:`numpy.random.SeedSequence`, which exists for exactly this
    and guarantees the children are statistically independent.  Sequential
    seeds (``root + i``) are NOT equivalent — nearby seeds can produce
    correlated streams in some generators, which would quietly shrink the
    across-seed spread the ensemble's IQR is measuring.

    Parameters
    ----------
    root_seed : int
        Entropy source, in ``[0, SEED_MAX]``.
    n : int
        Number of members to derive.  Must be positive.

    Returns
    -------
    list[int]
        ``n`` distinct seeds in ``[0, SEED_MAX]``, deterministic in
        ``(root_seed, n)``.

    Raises
    ------
    ValueError
        If ``root_seed`` is out of range or ``n`` is not positive.
    """
    import numpy as np

    if not (0 <= root_seed <= SEED_MAX):
        raise ValueError(
            f"root_seed must be in [0, {SEED_MAX}]; got {root_seed}"
        )
    if n < 1:
        raise ValueError(f"n must be positive; got {n}")

    # Draw from a wider pool and take the first n distinct.  The >> 1
    # folds uint32 into the signed range torch wants; that fold can in
    # principle collide (~n^2 / 2^32, so ~1e-7 at n=20), and a collision
    # would trip EnsembleConfig's repeat guard mid-run.  Over-drawing
    # costs nothing and removes the failure mode entirely.
    seeds: list[int] = []
    pool = np.random.SeedSequence(root_seed).generate_state(
        n + 8, dtype=np.uint32,
    )
    for raw in pool:
        candidate = int(raw) >> 1
        if candidate not in seeds:
            seeds.append(candidate)
        if len(seeds) == n:
            return seeds
    raise ValueError(  # pragma: no cover — needs 9 collisions in a row
        f"could not derive {n} distinct seeds from root_seed={root_seed}"
    )


def sequential_seeds(start_seed: int, n: int) -> list[int]:
    """The seed campaign's member seeds: ``start, start+1, ..., start+n-1``.

    The campaign's contract (decided 2026-08-10) is operator
    simplicity: the first member trains on the seed the form shows and
    every subsequent member on the previous seed plus one, so two
    numbers reproduce the whole campaign and the operator can predict
    every member's seed without running anything.

    This is a different trade-off from :func:`spawn_seeds`, which
    derives decorrelated seeds via :class:`numpy.random.SeedSequence`
    precisely because nearby integer seeds can, in principle, produce
    correlated streams.  For the campaign that risk is accepted
    knowingly: the seed feeds ``torch.manual_seed`` for weight init
    and collocation draws, where consecutive integers are empirically
    as diverse as spawned ones, and each member's actual seed is
    recorded on its exported card either way.  Use :func:`spawn_seeds`
    when decorrelation must be guaranteed by construction.

    Parameters
    ----------
    start_seed : int
        First member's seed, in ``[0, SEED_MAX]``.
    n : int
        Number of members, at least 1.  The campaign form enforces its
        own floor (:data:`MIN_CAMPAIGN_SIZE`); this helper does not,
        so a single-seed caller can reuse it.

    Returns
    -------
    list[int]
        ``[start_seed, start_seed + 1, ..., start_seed + n - 1]``.

    Raises
    ------
    ValueError
        If ``start_seed`` is out of range, ``n`` is not positive, or
        the last seed would exceed :data:`SEED_MAX`.
    """
    if not (0 <= start_seed <= SEED_MAX):
        raise ValueError(
            f"start_seed must be in [0, {SEED_MAX}]; got {start_seed}"
        )
    if n < 1:
        raise ValueError(f"n must be positive; got {n}")
    if start_seed + n - 1 > SEED_MAX:
        raise ValueError(
            f"campaign would overflow SEED_MAX: start_seed={start_seed} "
            f"with n={n} reaches {start_seed + n - 1} > {SEED_MAX}"
        )
    return list(range(start_seed, start_seed + n))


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
