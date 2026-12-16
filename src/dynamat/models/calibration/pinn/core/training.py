"""PINN training loop with 3-phase curriculum.

Role
----
The orchestration layer of PINN calibration.  Wires together the
five core building blocks — :class:`SeparableNetwork`,
:class:`ParameterLayer`, the four loss functions in :mod:`losses`,
:class:`EMANormalizer`, :class:`TrainingLogger` — into a single
:class:`PINNTrainer` that drives the 3-phase curriculum end-to-end.

Curriculum phases (controlled by lambda schedules in
:meth:`PINNTrainer._get_lambdas`):

- **Phase 1** ``[0, phase1_epochs)`` — data-only warm-up; only
  ``L_data`` is active.  Network learns to fit observed stress; JC
  parameters drift only via the bound penalty (which itself is
  inactive in Phase 1).  At its end the trainer reads the temperature
  branch's ratio over the T* box (``_check_phase1_swap``).  Above
  ``PHASE1_THERMAL_RATIO_LIMIT`` it logs a warning, and it stops when
  built with ``abort_on_phase1_swap``.
- **Phase 2** ``[phase2_start, phase3_start)`` — physics ramp.
  ``L_phys``, ``L_jc_direct``, ``L_phys_off`` ramp linearly from 0
  to their full ``cfg`` values.  ``L_bound`` becomes active at
  constant strength.
- **Phase 3** ``[phase3_start, max_epochs)`` — full-weight + cosine
  LR annealing on both NN (``lr_initial → lr_final``) and
  constitutive parameters (``constitutive_lr → constitutive_lr_final``)
  optimizers.

Two separate optimizers run in parallel — Adam on the NN weights, SGD
(default) or Adam on the JC delta parameters — to keep momentum
buffers from coupling across the very different gradient magnitudes
of the two parameter sets.

Ontology Terms
--------------
None directly — outputs (CSV logs, .pt checkpoints) are referenced as
:class:`dyn:AnalysisFile` by downstream RDF writers in
:mod:`dynamat.models.calibration.io.ttl_writer`.  The ``cfg`` dataclass
shadows :class:`dyn:PINNHyperparameterConfig` properties — see
``config.py`` for the binding.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.config` — :class:`TrainingConfig`.
- :mod:`dynamat.models.calibration.pinn.core.network` — :class:`SeparableNetwork`.
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` — :class:`ParameterLayer`.
- :mod:`dynamat.models.calibration.pinn.core.losses` — 4 loss primitives.
- :mod:`dynamat.models.calibration.pinn.core.ema_normalizer` — loss balancing.
- :mod:`dynamat.models.calibration.pinn.core.logger` — CSV outputs.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — wraps this trainer
  for N-seed ensemble runs.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker`
  — GUI worker that drives the trainer in a background thread.

Public API
----------
- :class:`PINNTrainer`
- :class:`TrainingResult`

Notes
-----
Mixed concerns by design — training is fundamentally stateful pipeline
code; ``_prepare_data`` produces 12+ instance attributes consumed by
the train loop and collocation samplers.  Reader-friendly substructure:

- ``__init__`` — model + optimizer + EMA + logger + hooks.
- :meth:`train` — main loop.
- ``_get_phase`` / ``_get_lambdas`` / ``_get_lr`` / ``_get_model_lr`` —
  thin delegators to the pure-function curriculum schedules in
  :mod:`_schedules`.
- ``_prepare_data`` / ``_sample_on_trajectory`` /
  ``_sample_off_trajectory`` — data prep + collocation sampling.
- ``_save_checkpoint`` / ``_check_convergence`` — checkpointing +
  convergence test.
- ``_compute_diagnostic_gradients`` + network-health helpers
  (``_snapshot_weight_norms`` / ``_build_health_rows``) — diagnostic
  gradient decomposition + per-layer activation/weight health rows.
- ``_grad_norm`` / ``_grad_max`` / ``_per_layer_grad_norms`` —
  delegators to :mod:`_grad_utils`.

A deeper refactor that extracts data prep + collocation + diagnostics
into separate modules (and turns the trainer into pure orchestration)
is plausible but warrants a separate validation pass — it changes the
data-layout contract and the trainer's instance-state surface.
"""

import dataclasses
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

from dynamat.file_moves import replace_when_free
from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ConstitutiveModel,
    context_from_dataset,
)
from .config import TrainingConfig
from .network import SeparableNetwork
from .parameter_layer import ParameterLayer
from .losses import (
    build_window_weights, compute_data_loss, compute_physics_loss,
    compute_scaling_loss,
    compute_model_direct_loss, compute_bound_penalty,
)
from .ema_normalizer import EMANormalizer
from .logger import TrainingLogger
from . import _grad_utils, _schedules

logger = logging.getLogger(__name__)

# Pure numerical guard on the off-trajectory rate box (/s) — mirrors the
# johnson_cook._EDOT_FLOOR magnitude.  NOT a physical floor: the box's
# lower edge is the campaign's sustained-rate envelope (per-test median
# in-window |rate|), so quasi-static tests lower it naturally.
_OFF_RATE_NUMERICAL_FLOOR = 1e-3

# Minimum share of a test's loading-window *duration* that the later
# collocation region must occupy before the early/later split is used.
# Below this the later draw — a normal of std ``later_span / 3`` — piles
# ``1 - collocation_early_frac`` of the budget onto a sliver at the window
# end.  0.25 caps the resulting later-vs-early point-density ratio at
# ~4.5x (ratio = (1 - f)/f * (1 - lf)/lf at f = 0.4).
_MIN_LATER_WINDOW_FRAC = 0.25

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


def _sustained_rate_box(
    tests,
    box_min: float | None = None,
    box_max: float | None = None,
) -> tuple[float, float]:
    """Campaign rate envelope ``(lo, hi)`` in /s over in-window points.

    The derived lower edge is the smallest per-test *sustained* rate — the
    median in-window ``|strain_rate|`` — not the pooled minimum.  Every test
    ramps through near-zero rate on its way into the loading window, so a
    pooled minimum collapses to the numerical floor and describes a regime no
    test ever held.  The median is robust to that ramp-through tail, so the
    edge tracks the slowest condition the campaign actually sustained and a
    quasi-static test lowers it naturally.  The derived upper edge is the
    pooled in-window maximum.

    Shared by :meth:`PINNTrainer._set_normalization` (the network's f_rate
    input axis) and :meth:`PINNTrainer._prepare_data` (the off-trajectory
    collocation box) so the branch is scaled over exactly the span the
    physics loss supervises — see the class Notes on gauge fixing.

    Parameters
    ----------
    tests : sequence of TestData
        Campaign tests; each must carry ``strain_rate`` and the binary
        ``w_point`` loading-window mask.
    box_min, box_max : float or None, optional
        Explicit edges (/s) from :attr:`TrainingConfig.rate_box_min` /
        :attr:`~TrainingConfig.rate_box_max`.  ``None`` (default) derives
        that edge from the data as described above.  An override is taken
        as authored — it may sit **outside** the campaign's envelope, which
        is the point: widening the floor extends off-trajectory physics
        supervision below the slowest test, so a surface that is exported
        or plotted under its own data support is still constrained there.

    Returns
    -------
    tuple[float, float]
        ``(lo, hi)``, with ``lo`` floored at ``_OFF_RATE_NUMERICAL_FLOOR``
        and ``hi`` forced strictly above it.

    Raises
    ------
    ValueError
        If both edges are supplied and ``box_min >= box_max``.  Config-level
        validation catches this first; the guard is here because notebook and
        test callers reach the helper directly.
    """
    if (box_min is not None and box_max is not None and box_min >= box_max):
        raise ValueError(
            f"rate box minimum ({box_min}) must be < maximum ({box_max})"
        )
    if box_min is None or box_max is None:
        sustained = np.array([
            float(np.median(np.abs(t.strain_rate[t.w_point > 0])))
            for t in tests
        ])
        pooled_hi = max(
            float(np.abs(t.strain_rate[t.w_point > 0]).max()) for t in tests
        )
    lo = float(box_min) if box_min is not None else float(sustained.min())
    hi = float(box_max) if box_max is not None else float(pooled_hi)
    lo = max(lo, _OFF_RATE_NUMERICAL_FLOOR)
    return lo, max(hi, lo * (1.0 + 1e-8))


def _window_means(window, keys) -> dict[str, float]:
    """Mean of each key in ``keys`` over the history rows in ``window``.

    One traversal for all keys, rather than the per-key
    ``np.mean([h[k] for h in window])`` this replaces — that built a
    fresh intermediate list and paid numpy's dispatch overhead once per
    key per window, so a 7-key check over two windows walked the history
    fourteen times to compute fourteen averages of a hundred floats.
    Plain float accumulation is the cheaper tool at this size.
    """
    sums = dict.fromkeys(keys, 0.0)
    for row in window:
        for key in keys:
            sums[key] += row[key]
    n = len(window) or 1
    return {key: total / n for key, total in sums.items()}


@dataclass
class TrainingResult:
    """Result returned by :meth:`PINNTrainer.train`.

    Carries trained models + final parameter values + convergence
    metadata; consumed by :class:`ModelAssessor`,
    :class:`HessianUncertainty`, :class:`SurfaceGenerator`,
    :class:`CalibrationTTLWriter`, and the GUI results page.

    Attributes
    ----------
    network : SeparableNetwork
        Trained network in eval mode.
    parameter_layer : ParameterLayer
        Trained JC layer in eval mode.
    jc_params : dict[str, float]
        Final bounded parameter values keyed by ``A``, ``B``, ``n``,
        ``C``, ``m``.
    sigmoid_values : dict[str, float]
        Final ``sigmoid(δ)`` values — useful for the bound-corridor
        health check.
    final_epoch : int
        The last epoch executed (may be less than ``max_epochs`` if
        ``stop_event`` was triggered early).
    converged : bool
        Whether the trainer's stable-loss + parameter-stability +
        sigmoid-corridor convergence test passed **at the end of the
        run** — a state, not a latch.  A run that satisfied the test
        mid-training and then drifted back out reports ``False``.
    convergence_epoch : int or None
        Epoch at which the *current* uninterrupted converged stretch
        began, so ``(converged, convergence_epoch)`` reads as "still
        converged, since epoch K".  ``None`` when ``converged`` is
        ``False`` — including when an earlier stretch was left behind.
    best_data_loss, best_phys_loss : float
        Lowest loss values seen across the run; used to choose
        ``best_data`` and ``best_phys`` checkpoints.
    output_dir : pathlib.Path
        Root directory for this training run's artifacts (checkpoints,
        CSV logs, residuals, surfaces).
    best_clean_loss : float
        Lowest data loss among phase-3 snapshots whose clean-surface
        probe passed (rate-monotone + non-degenerate spread); drives the
        ``best_clean`` checkpoint.  ``inf`` when no phase-3 snapshot
        ever probed clean — the checkpoint is then absent.
    phase1_thermal_ratio : float
        :meth:`SeparableNetwork.temperature_branch_ratio` at the end of
        Phase 1.  NaN when the run never reached that epoch (a warm
        start past it, an earlier stop) or the ratio was undefined.
    phase1_aborted : bool
        The run stopped at the end of Phase 1 because the ratio was
        above :data:`PHASE1_THERMAL_RATIO_LIMIT` and the trainer was
        built with ``abort_on_phase1_swap=True``.  Nothing was trained
        past that epoch.
    """

    network: SeparableNetwork
    parameter_layer: ParameterLayer
    jc_params: dict[str, float]
    sigmoid_values: dict[str, float]
    final_epoch: int
    converged: bool
    convergence_epoch: int | None
    best_data_loss: float
    best_phys_loss: float
    output_dir: Path
    best_clean_loss: float = float("inf")
    phase1_thermal_ratio: float = float("nan")
    phase1_aborted: bool = False


class PINNTrainer:
    """Trains a PINN model with the 3-phase curriculum.

    See the module docstring for the curriculum overview.

    Parameters
    ----------
    dataset : CalibrationDataset
        Loaded calibration dataset (returned by
        :meth:`CalibrationExperimentLoader.load`).  Trainer reads
        ``dataset.tests``, ``dataset.jc_bounds``, ``dataset.edot_ref``.
    config : TrainingConfig
        Hyperparameters; see :class:`TrainingConfig` for every field's
        meaning and default rationale.
    output_dir : pathlib.Path or str
        Root directory for checkpoints + CSV logs.  Subdirectory
        layout (``logs/``, ``assessment/``, ``surfaces/``) is created
        by :class:`TrainingLogger`.
    device : str, default "cpu"
        Torch device identifier; passed to :class:`torch.device`.
    seed : int or None, default None
        Reproducibility seed for ``torch.manual_seed`` and
        ``numpy.random.seed``.  If ``None``, falls back to
        ``config.seed``.
    stop_event : threading.Event or None, default None
        Optional cancellation hook.  When set (e.g. by the GUI worker
        on a stop button), the train loop breaks cleanly at the next
        epoch boundary and ``train()`` returns the partial result.
    init_params : dict[str, float] or None, default None
        Optional warm-start: ``{"A": ..., "B": ..., "n": ..., "C": ...,
        "m": ...}`` of physical θ values used to initialise the JC
        layer's δ via inverse sigmoid mapping.  Partial dicts are
        accepted — missing keys fall back to midpoint
        (``sigmoid(δ)=0.5``).  Values must be inside
        ``dataset.jc_bounds``.  Mutually exclusive with
        ``config.random_constitutive_init``.
    model : ConstitutiveModel, default JOHNSON_COOK
        The constitutive model to calibrate.  Drives the bounded-parameter
        layer's parameter set + stress backend.  Defaults to Johnson-Cook;
        pass a Zerilli-Armstrong FCC/BCC descriptor (resolved from the
        material's crystal structure) for the ZA branches — the layer then
        reconstructs absolute temperature from ``dataset.T_room`` /
        ``dataset.melting_point`` via the built ``ModelContext``.
    abort_on_phase1_swap : bool, default False
        At the end of Phase 1 the trainer reads
        :meth:`SeparableNetwork.temperature_branch_ratio`.  Above
        :data:`PHASE1_THERMAL_RATIO_LIMIT` it always logs a warning;
        with this set it also stops there and reports
        ``phase1_aborted``.  A seed campaign sets it from "Discard Gate
        Failures", whose flagged members would be discarded anyway, so
        it saves the remaining epochs.  An undefined (NaN) ratio never
        aborts.

    Attributes
    ----------
    network : SeparableNetwork
        The data-driven half of the PINN.
    parameter_layer : ParameterLayer
        The differentiable JC equation with sigmoid-bounded parameters.
    cfg : TrainingConfig
        Stored config (alias for the constructor argument).
    opt_nn, opt_jc : torch.optim.Optimizer
        Separate optimizers for NN weights (Adam) and JC delta
        (SGD or Adam, controlled by ``config.constitutive_optimizer``).
    ema : EMANormalizer
        5-loss EMA loss balancer (data, phys, jc_direct, phys_off, bound).
    logger : TrainingLogger
        CSV writer; opens 4 files in ``output_dir/logs/``
        (``epoch_metrics``, ``gradient_norms``,
        ``per_layer_gradient_norms``, ``network_health``).

    Notes
    -----
    The trainer deliberately keeps NN and JC parameters on separate
    optimizers because their gradient magnitudes differ by orders of
    magnitude and their loss-coupling pattern requires different
    momentum / step-size strategies.  Adam on NN is standard.  SGD
    (no momentum by default) on JC avoids buffer explosion under the
    noisy collocation gradients.

    Cancellation: pass a :class:`threading.Event` as ``stop_event`` to
    the constructor; the train loop polls ``stop_event.is_set()``
    between epochs and breaks cleanly when set, returning a partial
    :class:`TrainingResult`.

    JC initialisation: by default the JC layer's δ starts at zero
    (midpoint of every bound).  Two opt-in alternatives:

    - ``config.random_constitutive_init=True`` — sample within bounds
      (``sigmoid(δ) ~ U(0, 1)``); per-seed deterministic.  Enables
      genuine per-seed init variability in ensemble runs.
    - ``init_params={"A": ..., ...}`` constructor kwarg — warm-start
      from a known parameter set (e.g., a literature JC fit or a
      prior calibration).  Partial dicts allowed; missing keys
      default to midpoint.

    The two are mutually exclusive — passing both raises
    ``ValueError`` at construction.
    """

    def __init__(
        self,
        dataset: "CalibrationDataset",
        config: TrainingConfig,
        output_dir: Path | str,
        device: str = "cpu",
        seed: int | None = None,
        stop_event: threading.Event | None = None,
        init_params: dict[str, float] | None = None,
        model: ConstitutiveModel = JOHNSON_COOK,
        abort_on_phase1_swap: bool = False,
    ) -> None:
        if init_params is not None and config.random_constitutive_init:
            raise ValueError(
                "init_params (warm-start) and config.random_constitutive_init "
                "(random within bounds) are mutually exclusive — choose one"
            )

        self.dataset = dataset
        self.cfg = config
        self.model = model
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)
        self.seed = seed if seed is not None else config.seed
        self.stop_event = stop_event
        self.abort_on_phase1_swap = bool(abort_on_phase1_swap)
        self._phase1_thermal_ratio = float("nan")

        # Set seeds
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Reference rate comes from the dataset — i.e. the bounds card's
        # dyn:hasReferenceStrainRate, else the loader fallback.  It is
        # deliberately NOT a per-run config field: a C corridor is authored
        # *for* a reference rate, so the two must travel together, and the
        # run records which card it used via dyn:usedJCBounds.  Read once
        # here so the gauge anchor and the constitutive rate term cannot
        # disagree.
        self.edot_ref = float(getattr(dataset, "edot_ref", 1.0))

        # Build models
        self.network = SeparableNetwork(
            branch_dims=config.branch_dims,
            coupling_dims=config.coupling_dims,
            activation=config.activation,
            output_activation=config.output_activation,
            anchor_branches=config.anchor_branches,
            anchor_edot_ref=(
                self.edot_ref if config.anchor_branches else None
            ),
        ).to(self.device)

        # Build the bounds dict by iterating the resolved model's parameter
        # names against the dict-backed ParameterBounds, so Johnson-Cook and
        # Zerilli-Armstrong (FCC/BCC) need no change here.
        bounds_dict = {
            name: dataset.jc_bounds[name]
            for name in model.param_names
        }
        # Scalar context: edot_ref for all models; ZA additionally reconstructs
        # absolute T from T_room/T_melt (mu_coeffs stays the T-independent
        # default until the mu(T) handbook coefficients are plumbed through).
        # Shared builder, so a trainer, a reloaded run and the fit branch
        # cannot drift on which fields the context carries.
        ctx = context_from_dataset(dataset)
        # Init: warm-start (init_params) > random (cfg flag) > midpoint.
        # Mutual exclusion is enforced above; both paths default to midpoint
        # via the ParameterLayer's own defaults when neither is active.
        self.parameter_layer = ParameterLayer(
            bounds_dict,
            init_params=init_params,
            random_init=config.random_constitutive_init,
            model=model,
            ctx=ctx,
            fixed_params=config.fixed_params,
        ).to(self.device)

        # Set input normalization from data bounding box
        self._set_normalization()

        # Prepare test-level data tensors
        self._prepare_data()

        # Fixed (eps, edot, T*) mesh for the phase-3 clean-surface probe
        self._prepare_clean_probe()

        # Elastic cap inside the data-facing losses (opt-in).  min()
        # selects branches, so wherever the elastic line E*eps is below
        # the head's prediction the head receives zero gradient —
        # sub-yield data stops dragging the heads while under-prediction
        # below the elastic line is still penalized.  Fail loud rather
        # than silently training uncapped: an absent modulus means the
        # material card can't support the requested objective.
        self._cap_E: float | None = None
        if config.elastic_cap_training:
            E = getattr(dataset, "elastic_modulus", None)
            if E is None or not math.isfinite(float(E)) or float(E) <= 0.0:
                raise ValueError(
                    "elastic_cap_training=True requires a positive elastic "
                    "modulus on the material card (dyn:hasElasticModulus); "
                    f"dataset.elastic_modulus = {E!r}"
                )
            self._cap_E = float(E)

        # Separate optimizers for NN and JC layer. Adam's step is invariant to gradient
        # rescaling (Kingma & Ba 2015, sec 2.1), so how far a parameter moves is set by the
        # learning rate, not by the gradient's magnitude. That is fine for network weights
        # and wrong for bounded physical constants: an all-Adam design was tried and the JC
        # params ran away when losses were high, or collapsed to zero and stopped learning.
        self.opt_nn = torch.optim.Adam(
            self.network.parameters(), lr=config.lr_initial,
        )
        if config.constitutive_optimizer == "sgd":
            self.opt_jc = torch.optim.SGD(
                self.parameter_layer.parameters(), lr=config.constitutive_lr,
                momentum=config.constitutive_momentum,
            )
        else:
            self.opt_jc = torch.optim.Adam(
                self.parameter_layer.parameters(), lr=config.constitutive_lr,
            )

        # Cosine LR annealing in Phase 3 is applied manually inside the
        # train loop via ``_get_lr`` / ``_get_model_lr`` writes into
        # ``pg["lr"]`` — no torch ``LRScheduler`` object is constructed.

        # EMA normalizer (5 losses: data, phys_on, jc_direct, phys_off, bound)
        self.ema = EMANormalizer(n_losses=5, alpha=config.ema_alpha)

        # Logger.  Pass the model abbreviation so the five model-branch
        # epoch columns are keyed to the active model (RMSE_JC / RMSE_ZA …);
        # the metrics dict below keeps the agnostic keys (RMSE_MODEL …).
        self.logger = TrainingLogger(
            self.output_dir,
            param_names=model.param_names,
            model_abbrev=getattr(model, "abbrev", "") or "JC",
        )

        # Activation hooks for network health
        self.network.register_activation_hooks()

        # Snapshot of weight norms for update-ratio computation
        self._prev_weight_norms = self._snapshot_weight_norms()

        # Convergence tracking
        self._history: list[dict] = []
        self._best_data_loss = float("inf")
        self._best_phys_loss = float("inf")
        # Lowest data loss among phase-3 snapshots whose clean-surface
        # probe passed (rate-monotone + non-degenerate spread).  Drives
        # the ``best_clean`` checkpoint — the phase-3 sweet spot where
        # the NN has acquired monotonicity but not yet collapsed onto
        # the constitutive surface (run 051's 18300-19300 window).
        self._best_clean_loss = float("inf")

        # Cumulative-epoch resume marker.  Bumped to the next epoch by
        # ``from_checkpoint`` so :meth:`train` iterates
        # ``range(self._start_epoch, cfg.max_epochs)`` — the curriculum
        # phase / lambda / LR schedules all see the global epoch index.
        # Fresh-start trainers always begin at 0.
        self._start_epoch = 0

        # Epoch-metrics CSV cadence.  ``metrics_interval`` thins the file;
        # log epochs and phase boundaries are always written on top of it
        # so the readers that stride the CSV by epoch (the evaluation
        # page's trajectory table, which also labels phase starts, and the
        # live progress poll) still find every row they look for.
        self._metrics_interval = self.cfg.metrics_interval or self.cfg.log_interval
        self._phase_boundary_epochs = frozenset({
            self.cfg.phase1_epochs, self.cfg.phase2_start, self.cfg.phase3_start,
        })

        # Epochs that happened before the retained ``_history`` window.
        # Checkpoints carry only a bounded tail of the history (see
        # ``_ckpt_payload``), so ``len(self._history)`` is no longer the
        # cumulative epoch count after a warm start — that count is
        # ``_history_offset + len(_history)``.
        self._history_offset = 0

        # Best-checkpoint write coalescing.  ``best_data`` / ``best_phys``
        # improve on a large fraction of early epochs; writing the full
        # payload on each one dominated the run's disk traffic.  The
        # payload is snapshotted in memory here and flushed to disk on the
        # ``log_interval`` cadence (and unconditionally at the end of
        # ``train``), so the *selected* epoch is still exact while the
        # write count drops by ~``log_interval``x.
        self._pending_ckpts: dict[str, dict] = {}

        # `self.stop_event` set in the body above from the constructor arg.
        # The train() loop polls `self.stop_event.is_set()` between epochs.

    def train(self) -> TrainingResult:
        """Run the full training loop.

        Iterates ``cfg.max_epochs`` times, checking ``self.stop_event``
        at the top of each iteration so the GUI worker can request
        early termination.  Per epoch:

        1. Determine current phase + lambda + LR schedules.
        2. Optionally resample collocation points (per ``cfg`` interval).
        3. Forward pass on batched data + collocation tensors.
        4. Compute the 5 raw losses.
        5. EMA-normalize and weight-sum into total loss.
        6. Backprop, clip JC gradients, step both optimizers.
        7. Log epoch metrics; on ``log_interval`` epochs also log
           aggregate gradient norms, per-layer gradient norms (long
           format), and per-layer network-health rows.
        8. Save best-data / best-phys / best-clean / phase-boundary /
           final checkpoints.
        9. On convergence-check epochs (Phase 3+), test for
           convergence.

        Returns
        -------
        TrainingResult
            Trained models + final parameters + convergence metadata.
            See :class:`TrainingResult` for full attribute breakdown.
        """
        converged = False
        convergence_epoch = None
        phase1_aborted = False

        # If a warm-started trainer has nothing to do (max_epochs already
        # reached), surface the previous-final epoch so the result
        # dataclass stays well-defined.
        epoch = max(self._start_epoch - 1, 0)

        for epoch in range(self._start_epoch, self.cfg.max_epochs):
            if self.stop_event is not None and self.stop_event.is_set():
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
            jc_lr = self._get_model_lr(epoch, phase)
            for pg in self.opt_jc.param_groups:
                pg["lr"] = jc_lr

            is_log_epoch = (epoch % self.cfg.log_interval == 0
                            or epoch == self.cfg.max_epochs - 1)

            # Activation stats are read only on log epochs, and each
            # captured layer costs three blocking GPU syncs inside the
            # forward pass.  Capture only when the numbers will actually
            # be logged; the rest of the time the hooks return on a
            # predicate check.
            self.network.clear_activation_stats()
            self.network.set_activation_capture(is_log_epoch)

            # --- Batched data loss (single forward pass for all tests) ---
            sigma_nn_all = self.network(
                self._batch_strain, self._batch_strain_rate, self._batch_T_star
            )
            sigma_nn_all = self._apply_train_cap(sigma_nn_all, self._batch_strain)
            L_data_mean = compute_data_loss(
                sigma_nn_all, self._batch_stress, self._batch_w_norm,
            )

            # --- Collocation physics loss (on-trajectory, pre-computed) ---
            L_phys = torch.tensor(0.0, device=self.device)
            if lambdas["phys"] > 0:
                sigma_nn_col = self.network(self._col_eps, self._col_edot, self._col_Tstar)
                sigma_model_col = self.parameter_layer(self._col_eps, self._col_edot, self._col_Tstar)
                # Detach NN: only JC receives gradient from L_phys (NN stays data-driven)
                L_phys = compute_physics_loss(sigma_nn_col.detach(), sigma_model_col)

            # --- Direct JC-to-data loss (valid window only) ---
            L_jc_direct = torch.tensor(0.0, device=self.device)
            if lambdas["jc_direct"] > 0:
                sigma_model_vw = self.parameter_layer(self._vw_strain, self._vw_rate, self._vw_Tstar)
                sigma_model_vw = self._apply_train_cap(sigma_model_vw, self._vw_strain)
                L_jc_direct = compute_model_direct_loss(sigma_model_vw, self._vw_stress)

            # --- Off-trajectory NN→JC regularization (Phase 2 ramp onward) ---
            # Grads flow to NN only (JC detached) — NN learns to match JC
            # where data doesn't constrain it, improving surface predictions.
            # The "value" form matches the model's stress; the "scaling"
            # form matches how it scales across paired points and leaves
            # the stress level to the data.  Either way RMSE_PHYS_OFF logs
            # the NN-to-model stress gap in MPa, so campaigns stay
            # comparable across forms.
            L_phys_off = torch.tensor(0.0, device=self.device)
            off_gap_sq = None
            if lambdas["phys_off"] > 0:
                sigma_nn_off = self.network(
                    self._off_eps, self._off_edot, self._off_Tstar,
                )
                sigma_model_off = self.parameter_layer(
                    self._off_eps, self._off_edot, self._off_Tstar,
                )
                if self.cfg.off_trajectory_form == "scaling":
                    L_phys_off = compute_scaling_loss(sigma_nn_off, sigma_model_off.detach())
                    off_gap_sq = torch.mean(
                        (sigma_nn_off.detach() - sigma_model_off.detach()) ** 2
                    )
                else:
                    L_phys_off = compute_physics_loss(sigma_nn_off, sigma_model_off.detach())

            # --- Soft-wall bound penalty (Phase 2+) ---
            L_bound = torch.tensor(0.0, device=self.device)
            if lambdas["bound"] > 0:
                low, high = self.cfg.sigmoid_corridor
                # free_delta excludes fixed parameters — a value fixed
                # near a bound must not contribute a constant penalty
                # (the gradient hook already guarantees it cannot move).
                L_bound = compute_bound_penalty(
                    self.parameter_layer.free_delta,
                    inner_low=low, inner_high=high,
                )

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

            # Clip JC parameter gradients: rescale back to the threshold when the norm
            # exceeds it, leaving the direction untouched (Pascanu et al. 2013, alg 1), so
            # the tail is bounded without turning the step. Note opt_jc is momentum-free
            # SGD by default and carries no moment buffers; this caps the gradient itself.
            if self.cfg.constitutive_grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.parameter_layer.parameters(), self.cfg.constitutive_grad_clip,
                )

            # Gradient norms + health only on log epochs (saves ~15ms/epoch)
            if is_log_epoch:
                grad_metrics = {
                    "epoch": epoch,
                    "grad_phi_total": self._grad_norm(self.network.parameters()),
                    "grad_delta_total": self._grad_norm(self.parameter_layer.parameters()),
                    **diag_grads,
                }
                self.logger.log_gradients(grad_metrics)

                # Per-layer gradient norms — long format, one row per
                # Linear layer.  Separate file scales to any arch
                # without column-schema drift (see logger.py).
                self.logger.log_per_layer_grad_norms(
                    epoch, self._per_layer_grad_norms(),
                )

                health_rows = self._build_health_rows(epoch)
                self.logger.log_health(health_rows)

            self.opt_nn.step()
            self.opt_jc.step()

            # --- Logging ---
            # These three cross the GPU boundary on *every* epoch and are
            # the only ones that have to.  ``dl`` / ``pl`` latch the best
            # checkpoints below, and ``_check_convergence`` averages them
            # and every constitutive parameter over its window — so the
            # per-epoch history needs exactly this much and no more.
            # Everything else in the CSV row is assembled only on metrics
            # epochs, which is where the remaining ~16 syncs went.
            dl = L_data_mean.item()
            pl = L_phys.item()
            jc_params = self.parameter_layer.get_params()

            is_metrics_epoch = (
                is_log_epoch
                or epoch % self._metrics_interval == 0
                or epoch in self._phase_boundary_epochs
            )

            if is_metrics_epoch:
                jc_raw = self.parameter_layer.get_raw()
                emas = self.ema.get_emas()

                rmse_nn = math.sqrt(max(dl, 0.0))
                rmse_phys = math.sqrt(max(pl, 0.0))
                rmse_jc = math.sqrt(max(L_jc_direct.item(), 0.0))
                rmse_phys_off = math.sqrt(max(
                    (L_phys_off if off_gap_sq is None else off_gap_sq).item(), 0.0,
                ))

                metrics = {
                    "epoch": epoch,
                    "phase": phase,
                    "lr": lr,
                    "lambda_data": lambdas["data"],
                    "lambda_phys": lambdas["phys"],
                    "lambda_model_direct": lambdas["jc_direct"],
                    "lambda_phys_off": lambdas["phys_off"],
                    "lambda_bound": lambdas["bound"],
                    "L_data_raw": dl,
                    "L_phys_raw": pl,
                    "L_model_direct_raw": L_jc_direct.item(),
                    "L_phys_off_raw": L_phys_off.item(),
                    "L_bound_raw": L_bound.item(),
                    "RMSE_NN": rmse_nn,
                    "RMSE_PHYS": rmse_phys,
                    "RMSE_MODEL": rmse_jc,
                    "RMSE_PHYS_OFF": rmse_phys_off,
                    "EMA_data": emas[0],
                    "EMA_phys": emas[1],
                    "EMA_model_direct": emas[2],
                    "EMA_phys_off": emas[3],
                    "EMA_bound": emas[4],
                    "L_data_norm": L_data_norm.item(),
                    "L_phys_norm": L_phys_norm.item(),
                    "L_model_direct_norm": L_jc_direct_norm.item(),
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

            # Convergence history — one entry per epoch regardless of the
            # CSV cadence, so ``convergence_check_interval`` keeps meaning
            # epochs rather than logged rows.
            self._history.append({
                "epoch": epoch,
                "L_data_raw": dl,
                "L_phys_raw": pl,
                # The ramp weight, not the loss, is what says whether the
                # physics term was live this epoch — ``L_phys`` logs a
                # structural 0.0 whenever the weight is 0, which
                # ``_check_convergence`` must not read as "stable".
                "lambda_phys": lambdas["phys"],
                **jc_params,
            })

            # Track best losses
            if dl < self._best_data_loss:
                self._best_data_loss = dl
                self._stage_checkpoint("best_data", epoch)
            # `lambdas["phys"] > 0` matters: at exactly `phase2_start`
            # the ramp weight is still 0, L_phys is never computed, and
            # a bare phase guard latches best_phys on that trivial 0.0
            # forever (every SS316 run 019-031 carries best_phys ==
            # phase1_end because of this).
            if (pl < self._best_phys_loss and phase >= 2
                    and lambdas["phys"] > 0):
                self._best_phys_loss = pl
                self._stage_checkpoint("best_phys", epoch)

            # Clean-surface latch: lowest data loss among phase-3
            # snapshots whose probe reports a rate-monotone,
            # non-degenerate surface.  Phase 3 is a monotonization-by-
            # collapse trajectory (RMSE_NN rises toward RMSE_model as
            # the surface cleans up — run 051), so ``final`` overshoots
            # and ``best_data`` predates the cleanliness; this captures
            # the crossing.  Guard order keeps the probe off the hot
            # path: it runs only on metrics epochs that would actually
            # improve the latch.
            if (phase >= 3 and is_metrics_epoch
                    and dl < self._best_clean_loss and self._probe_clean()):
                self._best_clean_loss = dl
                self._stage_checkpoint("best_clean", epoch)

            # Publish staged bests on the same cadence as the CSV flush.
            if is_log_epoch:
                self._flush_checkpoints()

            # Checkpoints at phase boundaries
            if epoch == self.cfg.phase1_epochs:
                self._save_checkpoint("phase1_end", epoch)
                if self._check_phase1_swap(epoch):
                    phase1_aborted = True
                    break
            if epoch == (self.cfg.phase2_start + self.cfg.phase3_start) // 2:
                self._save_checkpoint("phase2_mid", epoch)
            if epoch == self.cfg.phase3_start:
                self._save_checkpoint("phase3_start", epoch)

            # Convergence check.  Re-evaluated on every check epoch rather
            # than latching on the first pass: the old ``not converged``
            # guard meant one early True was never revisited, so a run that
            # drifted back out — run 007 latched at 7601 and ``C`` moved for
            # the remaining 10,400 epochs — still reported that epoch as its
            # convergence point.  ``converged`` is now the state at the end
            # of training and ``convergence_epoch`` marks where the current
            # uninterrupted stretch began, so the pair reads as "still
            # converged, since epoch K".
            if (epoch > 0 and epoch % self.cfg.convergence_check_interval == 0
                    and phase >= 2):
                now_converged = self._check_convergence()
                if now_converged and not converged:
                    convergence_epoch = epoch
                    logger.info(f"Converged at epoch {epoch}")
                elif converged and not now_converged:
                    logger.info(
                        "Left the convergence corridor at epoch %d "
                        "(had held since %s)", epoch, convergence_epoch,
                    )
                    convergence_epoch = None
                converged = now_converged

            # Progress logging — gated by `is_log_epoch` so the cadence
            # matches `cfg.log_interval` (and the trainer's other
            # log_interval-gated work).  Was hardcoded to every 500
            # epochs, which silently ignored the configured knob.
            #
            # Shows all 5 losses: 4 stress-domain RMSEs (in MPa,
            # comparable across phases) plus L_bound as a raw value
            # (soft-wall penalty, dimensionless — no sqrt(L)
            # interpretation).  Even when phys_off is inactive its RMSE
            # is rendered as 0.0000 so the column structure stays
            # constant for downstream parsers / log scraping.
            if is_log_epoch:
                params_str = " ".join(
                    f"{name}={jc_params[name]:.4f}"
                    for name in self.model.param_names
                )
                # Model-keyed RMSE label (RMSE_JC / RMSE_ZA) so the
                # progress line matches the model-keyed CSV column.
                rmse_model_label = f"RMSE_{(getattr(self.model, 'abbrev', '') or 'JC').upper()}"
                logger.info(
                    f"Epoch {epoch}/{self.cfg.max_epochs} | Phase {phase} | "
                    f"RMSE_NN={rmse_nn:.4f}  {rmse_model_label}={rmse_jc:.4f}  "
                    f"RMSE_PHYS={rmse_phys:.4f}  RMSE_OFF={rmse_phys_off:.4f} MPa  |  "
                    f"L_bound={L_bound.item():.4f}  |  {params_str}"
                )

        # Publish any best staged since the last log epoch.  Unconditional
        # so an early stop (``stop_event``, convergence) still lands the
        # bests it found in its final partial interval.
        self._flush_checkpoints()

        # Final checkpoint.  ``epoch`` is the last value bound by the
        # ``for`` loop above — either ``cfg.max_epochs - 1`` (normal
        # completion) or the iteration where ``stop_event`` fired
        # (early-stop).  ``__post_init__`` guarantees ``max_epochs >= 1``
        # so ``epoch`` is always defined here.
        self._save_checkpoint("final", epoch)
        self.logger.close()

        return TrainingResult(
            network=self.network,
            parameter_layer=self.parameter_layer,
            jc_params=self.parameter_layer.get_params(),
            sigmoid_values=self.parameter_layer.get_sigmoid_values(),
            final_epoch=epoch,
            converged=converged,
            convergence_epoch=convergence_epoch,
            best_data_loss=self._best_data_loss,
            best_phys_loss=self._best_phys_loss,
            output_dir=self.output_dir,
            best_clean_loss=self._best_clean_loss,
            phase1_thermal_ratio=self._phase1_thermal_ratio,
            phase1_aborted=phase1_aborted,
        )

    # ------------------------------------------------------------------
    # Phase / lambda helpers — delegators to module-scope pure functions
    # in ``_schedules.py`` (Tier-C F2 extraction).
    # ------------------------------------------------------------------

    def _get_phase(self, epoch: int) -> int:
        return _schedules.get_phase(epoch, self.cfg)

    def _get_lambdas(self, epoch: int, phase: int) -> dict[str, float]:
        return _schedules.get_lambdas(epoch, phase, self.cfg)

    def _get_lr(self, epoch: int, phase: int) -> float:
        return _schedules.get_lr(epoch, phase, self.cfg)

    def _get_model_lr(self, epoch: int, phase: int) -> float:
        return _schedules.get_model_lr(epoch, phase, self.cfg)

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def _prepare_data(self):
        """Convert CalibrationDataset tests to GPU tensors."""
        self._test_tensors = []
        self._total_data_points = 0

        for test in self.dataset.tests:
            # w_point is authored by the loader from the CalibrationConfig
            # data-window gates (stress_drop_fraction, min_stress_threshold,
            # min_strain_threshold).  Consumed as-is here — no re-gating.
            w = test.w_point.copy()

            td = {
                "stress": torch.tensor(test.stress, dtype=torch.float32, device=self.device),
                "strain": torch.tensor(test.strain, dtype=torch.float32, device=self.device),
                "strain_rate": torch.tensor(test.strain_rate, dtype=torch.float32, device=self.device),
                "T_star": torch.tensor(test.T_star, dtype=torch.float32, device=self.device),
                "time": torch.tensor(test.time, dtype=torch.float32, device=self.device),
                "w_point": torch.tensor(w, dtype=torch.float32, device=self.device),
                "w_test": test.w_test,
            }
            self._test_tensors.append(td)
            self._total_data_points += len(test.stress)

        # Points the data loss can actually see.  compute_data_loss is
        # sum(w_norm * residual^2) and w_norm is zero outside each test's
        # loading window, so a masked point contributes nothing to the loss
        # and nothing to any gradient — yet it used to buy a full network
        # forward AND backward every epoch, and backward is ~86% of a step.
        # On SS316 that was 293,170 of 550,000 rows (53%) computed and
        # multiplied by zero, 20,000 times per run.
        #
        # Dropping them is exact, not an approximation.  The surviving
        # weights are unchanged: build_window_weights normalizes each test
        # by its own w.sum(), which the zeros do not contribute to.  Only
        # exact zeros are dropped, so a tapered (non-binary) w_point keeps
        # every point it actually weights.
        keep = [td["w_point"] > 0 for td in self._test_tensors]

        # Build batched tensors for vectorized forward pass (1 call instead of N)
        self._batch_strain = torch.cat(
            [td["strain"][m] for td, m in zip(self._test_tensors, keep)])
        self._batch_strain_rate = torch.cat(
            [td["strain_rate"][m] for td, m in zip(self._test_tensors, keep)])
        self._batch_T_star = torch.cat(
            [td["T_star"][m] for td, m in zip(self._test_tensors, keep)])
        self._batch_stress = torch.cat(
            [td["stress"][m] for td, m in zip(self._test_tensors, keep)])

        # Pre-compute normalized weights for the fully vectorized data
        # loss.  The formula lives in losses.build_window_weights so the
        # weight and the loss that consumes it have one definition.  Fed
        # the same filtered points as the tensors above, so index order
        # matches and every entry is now nonzero.
        self._batch_w_norm = build_window_weights(
            [td["w_point"][m] for td, m in zip(self._test_tensors, keep)],
            [td["w_test"] for td in self._test_tensors],
        )

        # Valid-window data tensors for L_jc_direct — uses loading window
        # (w_point > 0 marks the loading window set by the loader).  Same
        # mask as the data batch above; kept as separate tensors because
        # the two losses are independent — a future change to either
        # window must not silently retarget the other.
        vw_strain, vw_rate, vw_Tstar, vw_stress = [], [], [], []
        for td, mask in zip(self._test_tensors, keep):
            vw_strain.append(td["strain"][mask])
            vw_rate.append(td["strain_rate"][mask])
            vw_Tstar.append(td["T_star"][mask])
            vw_stress.append(td["stress"][mask])
        self._vw_strain = torch.cat(vw_strain)
        self._vw_rate = torch.cat(vw_rate)
        self._vw_Tstar = torch.cat(vw_Tstar)
        self._vw_stress = torch.cat(vw_stress)

        logger.info(
            f"Data batch: {len(self._batch_strain)} weighted points "
            f"({self._total_data_points} recorded, "
            f"{self._total_data_points - len(self._batch_strain)} outside "
            f"every loading window and dropped)"
        )

        logger.info(f"Valid-window data for L_jc_direct: {len(self._vw_strain)} points")

        # On-trajectory collocation — initial draw.
        self._sample_on_trajectory(log=True)

        # Off-trajectory collocation: independent (ε, ε̇, T*) draws for NN
        # surface regularization — inside the box but NOT along test
        # trajectories.  The box is _input_box(), the same one the network's
        # three branches are scaled over; sharing it is what keeps a branch
        # from resolving a span nothing supervises.  Computed once here;
        # (re)sampling happens via _sample_off_trajectory.
        eps_box, rate_box, tstar_box = self._input_box()
        self._off_eps_range = eps_box
        self._off_Tstar_range = tstar_box
        # The data's own strain range (pooled in-window strains), before
        # an Input Domain override widens the box.  The scaling form
        # pairs an off-trajectory strain outside it with its nearest edge.
        eps_data = np.concatenate(
            [t.strain[t.w_point > 0] for t in self.dataset.tests])
        self._data_eps_range = (float(eps_data.min()), float(eps_data.max()))
        self._off_log_edot_range = (
            float(np.log(rate_box[0])),
            float(np.log(rate_box[1])),
        )

        self._sample_off_trajectory(log=True)

    def _sample_on_trajectory(self, log: bool = False):
        """Draw a fresh batch of on-trajectory collocation points.

        Interpolates along each test's loading window (time → ε, ε̇, T*) with
        skewed early sampling (uniform in early region, normal-centered later).
        Tensors are assigned to self._col_eps/edot/Tstar.

        ``cfg.on_trajectory_n_points`` is the campaign's total.  Every test
        with a usable window gets an equal share, the first tests taking one
        extra point each when the total does not divide evenly, so the tensors
        hold exactly that many points.

        A test whose later region is too thin to carry its share of the budget
        is drawn uniformly across its whole window instead of being split.  The
        guard is on the later region's *duration* — it must be at least
        :data:`_MIN_LATER_WINDOW_FRAC` of the window — which covers two cases:

        - the window peaks *below* ``cfg.collocation_early_strain``, so
          ``early_target`` is the window maximum and ``t_early`` lands on
          ``t_end``.  The later draw would collapse to ``N(t_end, 0)`` and
          stack ``1 - collocation_early_frac`` of the points on the final
          state.  On SS316 this degenerated 7 of 24 tests (the low-rate
          striker group) and piled 18% of all on-trajectory points onto their
          window maxima.
        - the window clears that strain only just before it ends, leaving a
          later region a few percent of the window wide.  Measured on the
          SS316 campaign with ``collocation_early_strain = 0.15``: test 0031
          peaks at ε = 0.151 and its later region is **2.3%** of the window
          duration, test 0032 at ε = 0.153 gives **5.0%** — each still
          receiving 60% of its budget, a ~64x and ~29x density spike against
          the early region.  A binary "peaks below" test misses both.

        Args:
            log: If True, emit an INFO log line (used at init only).

        Raises:
            ValueError: If the total gives a test less than one point.
        """
        all_col_eps, all_col_edot, all_col_Tstar = [], [], []
        early_strain = self.cfg.collocation_early_strain
        early_frac = self.cfg.collocation_early_frac
        n_whole_window = 0  # tests whose window never reaches early_strain

        # Draw from the mask the losses actually use, not the raw
        # loading window.  The loader's amplitude gates
        # (min_stress_threshold / min_strain_threshold) zero the
        # sub-yield head of the window in w_point but leave
        # loading_start / loading_end untouched, so sampling from the
        # raw bounds places collocation points in a band where L_data
        # supplies no supervision — the network is unconstrained
        # there and the JC head would be pulled toward it by L_phys.
        # With the gates disabled the two are identical.
        windows = []
        for td in self._test_tensors:
            in_window = np.flatnonzero(td["w_point"].cpu().numpy() > 0)
            if len(in_window) >= 3:
                windows.append((td, int(in_window[0]), int(in_window[-1])))

        n_total = self.cfg.on_trajectory_n_points
        if n_total < len(windows):
            raise ValueError(
                f"on_trajectory_n_points ({n_total}) is the total for the "
                f"campaign and must give each of its {len(windows)} tests at "
                "least one point"
            )
        share, n_extra = divmod(n_total, len(windows))

        for k, (td, i_start, i_end) in enumerate(windows):
            n_col = share + (k < n_extra)

            strain_np = td["strain"].cpu().numpy()
            time_np = td["time"].cpu().numpy()
            edot_np = td["strain_rate"].cpu().numpy()
            Tstar_np = td["T_star"].cpu().numpy()

            t_start = time_np[i_start]
            t_end = time_np[i_end]

            eps_in_window = strain_np[i_start:i_end + 1]
            early_target = min(early_strain, eps_in_window.max())
            early_idx = np.where(strain_np >= early_target)[0]
            if len(early_idx) > 0 and time_np[early_idx[0]] > t_start:
                t_early = min(time_np[early_idx[0]], t_end)
            else:
                t_early = t_start + (t_end - t_start) * 0.3

            later_span = t_end - t_early
            if later_span < _MIN_LATER_WINDOW_FRAC * (t_end - t_start):
                # Two cases, one remedy.  Either the loading window never
                # leaves the early region (the test peaks below
                # collocation_early_strain, so early_target is the window
                # maximum and t_early lands on t_end), or it clears that
                # strain so late that the later region is a sliver.  In both
                # the split branch would centre a near-zero-width normal near
                # t_end and stack the "later" points on the final state.
                # Draw the whole budget uniformly across the window instead.
                n_whole_window += 1
                t_samples = np.random.uniform(t_start, t_end, n_col)
            else:
                # At least one point in each region, never more than n_col.
                n_early = min(max(1, int(early_frac * n_col)), n_col - 1)
                n_later = n_col - n_early
                t_early_samples = np.random.uniform(t_start, t_early, n_early)

                t_mid = (t_early + t_end) / 2
                t_std = (t_end - t_early) / 3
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
            whole = (
                f", {n_whole_window} test(s) with a later region under "
                f"{_MIN_LATER_WINDOW_FRAC:.0%} of the window "
                f"(uniform draw, no split)" if n_whole_window else ""
            )
            logger.info(
                f"On-trajectory collocation: {len(self._col_eps)} points, "
                f"gated learning window (w_point > 0), "
                f"early [0–{early_strain}] {early_frac:.0%}, "
                f"~{share} for each of {len(windows)} tests, mode={mode}{whole}"
            )

    def _sample_off_trajectory(self, log: bool = False):
        """Draw a fresh batch of off-trajectory collocation points.

        Uses the bounding box stored during prepare() — uniform in ε and T*,
        log-uniform in ε̇. Tensors are assigned to self._off_eps/edot/Tstar.
        Under ``off_trajectory_form == "scaling"`` the points come in
        pairs instead (:meth:`_draw_scaling_pairs`); the ``"value"`` draw
        is unchanged, so its runs reproduce draw for draw.

        Args:
            log: If True, emit an INFO log line (used at init only).
        """
        n_off = self.cfg.off_trajectory_n_points
        eps_lo, eps_hi = self._off_eps_range
        log_lo, log_hi = self._off_log_edot_range
        T_lo, T_hi = self._off_Tstar_range

        n_edge = 0
        if self.cfg.off_trajectory_form == "scaling":
            eps_off, edot_off, Ts_off, n_edge = self._draw_scaling_pairs(n_off // 2)
        else:
            eps_off = np.random.uniform(eps_lo, eps_hi, n_off)
            edot_off = np.exp(np.random.uniform(log_lo, log_hi, n_off))
            Ts_off = np.random.uniform(T_lo, T_hi, n_off)

        self._off_eps = torch.tensor(eps_off, dtype=torch.float32, device=self.device)
        self._off_edot = torch.tensor(edot_off, dtype=torch.float32, device=self.device)
        self._off_Tstar = torch.tensor(Ts_off, dtype=torch.float32, device=self.device)

        if log:
            interval = self.cfg.off_trajectory_resample_interval
            mode = f"resample every {interval} epochs" if interval > 0 else "fixed"
            form = self.cfg.off_trajectory_form
            if form == "scaling":
                form += (f", {len(eps_off) // 2} pairs, {n_edge} at the data's "
                         f"strain edge ε∈[{self._data_eps_range[0]:.4f},"
                         f"{self._data_eps_range[1]:.4f}]")
            logger.info(
                f"Off-trajectory collocation: {len(eps_off)} points, "
                f"ε∈[{eps_lo:.4f},{eps_hi:.4f}], "
                f"ε̇∈[{np.exp(log_lo):.0f},{np.exp(log_hi):.0f}], "
                f"mode={mode}, form={form}"
            )

    def _draw_scaling_pairs(
        self, n_pairs: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Paired off-trajectory draws for the scaling form.

        Member ``a`` of each pair is drawn like a value-form point
        (uniform ε and T*, log-uniform ε̇ in the box).  Member ``b``:

        - **cross pair** — ``a``'s strain, its own rate and T*, so the
          pair compares how stress scales with rate and temperature;
        - **edge pair** — when ``a``'s strain lies outside the data's
          strain range, the nearest edge of that range with ``a``'s rate
          and T*, so the pair carries the model's strain shape from the
          edge outward.

        Returns ``(eps, edot, T*, n_edge)``: the arrays hold the ``a``
        members, then the ``b`` members in the same order (the layout
        :func:`~.losses.compute_scaling_loss` expects); ``n_edge`` counts
        edge pairs.
        """
        eps_lo, eps_hi = self._off_eps_range
        log_lo, log_hi = self._off_log_edot_range
        T_lo, T_hi = self._off_Tstar_range
        d_lo, d_hi = self._data_eps_range

        eps_a = np.random.uniform(eps_lo, eps_hi, n_pairs)
        edot_a = np.exp(np.random.uniform(log_lo, log_hi, n_pairs))
        Ts_a = np.random.uniform(T_lo, T_hi, n_pairs)
        edot_b = np.exp(np.random.uniform(log_lo, log_hi, n_pairs))
        Ts_b = np.random.uniform(T_lo, T_hi, n_pairs)

        eps_b = np.clip(eps_a, d_lo, d_hi)
        edge = eps_b != eps_a
        edot_b[edge] = edot_a[edge]
        Ts_b[edge] = Ts_a[edge]
        return (np.concatenate([eps_a, eps_b]),
                np.concatenate([edot_a, edot_b]),
                np.concatenate([Ts_a, Ts_b]),
                int(edge.sum()))

    def _input_box(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Resolved ``((eps_lo, eps_hi), (rate_lo, rate_hi), (T_lo, T_hi))``.

        The single source of truth for the run's input domain.  Both
        :meth:`_set_normalization` (which scales the three 1D branches) and
        :meth:`_prepare_data` (which sizes the off-trajectory collocation
        sampler) read it, so an override moves them together.  They must
        agree: a branch scaled over a span the physics loss does not cover
        resolves the supervised region at a fraction of its capacity and
        runs free over the rest.

        Derived edges come from in-window points (``w_point > 0``) — the
        rate floor from :func:`_sustained_rate_box`, everything else from
        the pooled min/max.  Any edge the config pins replaces its derived
        counterpart and may sit outside the campaign envelope on purpose.

        See Also
        --------
        _sustained_rate_box : Derives the rate edges the overrides replace.
        """
        tests = self.dataset.tests
        eps = np.concatenate([t.strain[t.w_point > 0] for t in tests])
        tst = np.concatenate([t.T_star[t.w_point > 0] for t in tests])
        cfg = self.cfg

        def _edge(override, derived):
            return float(derived) if override is None else float(override)

        eps_box = (_edge(cfg.eps_box_min, eps.min()),
                   _edge(cfg.eps_box_max, eps.max()))
        tstar_box = (_edge(cfg.tstar_box_min, tst.min()),
                     _edge(cfg.tstar_box_max, tst.max()))
        rate_box = _sustained_rate_box(
            tests, box_min=cfg.rate_box_min, box_max=cfg.rate_box_max,
        )
        return eps_box, rate_box, tstar_box

    def _set_normalization(self):
        """Scale the network's input axes over the supervised data box.

        The box comes from :meth:`_input_box` — **in-window points only**
        (``w_point > 0``), rate axis from the sustained-rate envelope,
        every edge overridable from the config.  It is the same box
        :meth:`_prepare_data` gives the off-trajectory collocation
        sampler.  Each branch therefore spends its whole ``[0, 1]``
        input axis on the region some loss term actually supervises.

        Taking the box over the raw traces instead — the pre-2026-08
        behaviour — pulled the rate minimum down to the ramp-through-zero
        of the slowest test, which
        :func:`~..network._compute_norm_buffers` then clamps to 1 /s.
        On the SS316 campaign that parked all 22-24 tests in the top
        19-25% of the ``f_rate`` input axis: the branch resolved the
        supervised decade at a quarter of its available resolution and
        ran free over the remaining 75%+, which is where the run-002
        surface went non-monotonic (383-795 /s) and where the anchor
        divisor collapsed 220x against run 001.  The strain and T* axes
        moved for the same reason — an out-of-window point is not a
        condition the network is asked to reproduce.

        Notes
        -----
        Only called from :meth:`__init__`.  A network restored by
        :func:`~..forward.checkpoint.load_constitutive_model` recovers
        its box from the checkpoint buffers, so runs trained under the
        old box keep it and stay reproducible.
        """
        eps_box, rate_box, tstar_box = self._input_box()
        self.network.set_normalization(
            eps_range=eps_box, edot_range=rate_box, Tstar_range=tstar_box,
        )
        cfg = self.cfg
        pinned = [
            n for n, v in (
                ("eps_min", cfg.eps_box_min), ("eps_max", cfg.eps_box_max),
                ("rate_min", cfg.rate_box_min), ("rate_max", cfg.rate_box_max),
                ("T*_min", cfg.tstar_box_min), ("T*_max", cfg.tstar_box_max),
            ) if v is not None
        ]
        logger.info(
            "Input box: eps [%.4g, %.4g], rate [%.4g, %.4g] /s, "
            "T* [%.4g, %.4g] — derived from in-window points; "
            "configured edges: %s",
            *eps_box, *rate_box, *tstar_box,
            ", ".join(pinned) if pinned else "none",
        )

    def _apply_train_cap(self, sigma: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Elastic-cap a head prediction inside a data-facing loss.

        Torch mirror of :func:`.._elastic.elastic_cap_array` —
        ``min(E * max(eps, 0), sigma)`` — used only when
        ``cfg.elastic_cap_training`` armed ``self._cap_E`` at
        construction; a no-op passthrough otherwise.  ``torch.minimum``
        routes the gradient through the selected branch only, which is
        the mechanism: data points below the elastic crossover stop
        reaching the head.  Applied to ``L_data`` (NN) and
        ``L_model_direct`` (constitutive head); the physics losses stay
        uncapped — capping both sides of an NN↔JC consistency term only
        blinds it below the crossover.
        """
        if self._cap_E is None:
            return sigma
        return torch.minimum(self._cap_E * torch.clamp(eps, min=0.0), sigma)

    def _prepare_clean_probe(self):
        """Precompute the (eps, edot, T*) mesh for the clean-surface probe.

        Builds three flat float32 tensors of
        ``_CLEAN_PROBE_STRAINS x _CLEAN_PROBE_RATES`` points spanning the
        loading-window data envelope: strains linspaced from
        :data:`_CLEAN_PROBE_STRAIN_FLOOR` to the windowed maximum, rates
        geomspaced across the run's rate box (:meth:`_input_box` — the
        sustained-rate floor, not the pooled in-window minimum), and T* read off
        the pooled (strain, T*) trajectory — on this data T* is over 99%
        explained by strain alone (campaign §4.5), so each strain level
        carries one trajectory-faithful T* shared across its rate sweep.

        Must run after :meth:`_prepare_data` (consumes the windowed test
        tensors).  The mesh is fixed for the whole run so every probe
        compares the same points.
        """
        eps_l, ts_l = [], []
        for td in self._test_tensors:
            mask = td["w_point"] > 0
            eps_l.append(td["strain"][mask])
            ts_l.append(td["T_star"][mask])
        eps_all = torch.cat(eps_l) if eps_l else torch.empty(0)
        if eps_all.numel() == 0:
            # No windowed data (degenerate dataset) — probe disabled.
            self._probe_eps = None
            return
        ts_all = torch.cat(ts_l)

        eps_np = eps_all.cpu().numpy()
        ts_np = ts_all.cpu().numpy()
        order = np.argsort(eps_np)
        strains = np.linspace(
            max(float(eps_np.min()), _CLEAN_PROBE_STRAIN_FLOOR),
            float(eps_np.max()), _CLEAN_PROBE_STRAINS,
        )
        tstars = np.interp(strains, eps_np[order], ts_np[order])
        # Rate sweep over the run's own rate box — the span the network's
        # f_rate axis is scaled over and the off-trajectory physics
        # supervises — not the pooled in-window minimum.  Every test ramps
        # up through low rate inside its loading window, so the pooled
        # minimum sits far below any sustained condition (98/s against a
        # 601/s sustained floor on the Al7075-T6 campaign, min strain
        # 0.002).  Probing there judges monotonicity in a regime no loss
        # term constrains: every seed of that campaign was monotone from
        # 809/s up yet inverted by 13-150 MPa below 477/s, so the latch
        # could never fire.  Sharing _input_box also keeps an explicit
        # rate_box_min override (which extends physics supervision below
        # the slowest test) inside the probe, as it should be.
        _, (rate_lo, rate_hi), _ = self._input_box()
        rates = np.geomspace(
            max(rate_lo, 1.0), max(rate_hi, rate_lo * (1.0 + 1e-6)),
            _CLEAN_PROBE_RATES,
        )

        def _t(values):
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        self._probe_eps = _t(strains).repeat_interleave(_CLEAN_PROBE_RATES)
        self._probe_tstar = _t(tstars).repeat_interleave(_CLEAN_PROBE_RATES)
        self._probe_edot = _t(rates).repeat(_CLEAN_PROBE_STRAINS)
        self._probe_spread_row = int(
            np.argmin(np.abs(strains - _CLEAN_SPREAD_STRAIN))
        )

    def _check_phase1_swap(self, epoch: int) -> bool:
        """Read the Phase-1 temperature-branch ratio; True means stop here.

        Called once, right after the ``phase1_end`` checkpoint, so the
        reading describes that checkpoint exactly.  Above
        :data:`PHASE1_THERMAL_RATIO_LIMIT` the run is logged as a
        warning whether or not it stops.  The value is kept for
        :class:`TrainingResult`; the card's copy is re-read from the
        checkpoint by the assessor, so a re-assessment reproduces it.
        """
        try:
            ratio = self.network.temperature_branch_ratio()
        except Exception:  # noqa: BLE001 — a diagnostic must not sink training
            logger.warning(
                "Phase-1 check at epoch %d: temperature-branch ratio could "
                "not be read; not checked.", epoch, exc_info=True,
            )
            return False
        self._phase1_thermal_ratio = ratio
        limit = PHASE1_THERMAL_RATIO_LIMIT
        if not math.isfinite(ratio):
            logger.warning(
                "Phase-1 check at epoch %d: temperature-branch ratio is "
                "undefined (f_T not positive at the bottom of the T* box); "
                "not checked.", epoch,
            )
            return False
        if ratio <= limit:
            logger.info(
                "Phase-1 check at epoch %d: temperature-branch ratio %.2f "
                "(limit %.1f).", epoch, ratio, limit,
            )
            return False
        action = (
            "stopping here: abort_on_phase1_swap is set"
            if self.abort_on_phase1_swap
            else "training continues: abort_on_phase1_swap is off, and "
                 "the ratio is recorded on the run's card"
        )
        logger.warning(
            "Phase-1 check at epoch %d: temperature-branch ratio %.2f is "
            "above %.1f.  The temperature branch carries the hardening; "
            "on Al7075-T6 every such run failed the surface gate.  %s.",
            epoch, ratio, limit, action[0].upper() + action[1:],
        )
        return self.abort_on_phase1_swap

    def _probe_clean(self) -> bool:
        """One clean-surface probe: is the NN rate-monotone and non-degenerate?

        Evaluates the network on the precomputed mesh and requires both

        - **monotonicity** — at every probe strain, stress never drops by
          more than :data:`_CLEAN_MONO_TOL_MPA` across the rate sweep;
        - **a live rate response** — relative spread at the reference
          strain of at least :data:`_CLEAN_MIN_SPREAD`, so a rate-flat
          degenerate surface (trivially monotone, runs 025/035) never
          latches.

        Cost is one ``no_grad`` forward on 48 points; callers gate it to
        phase-3 metrics epochs that would improve the latch, so it runs
        a handful of times per run.
        """
        if self._probe_eps is None:
            return False
        with torch.no_grad():
            sigma = self.network(
                self._probe_eps, self._probe_edot, self._probe_tstar,
            )
        grid = sigma.view(_CLEAN_PROBE_STRAINS, _CLEAN_PROBE_RATES)
        diffs = grid[:, 1:] - grid[:, :-1]
        if bool((diffs < -_CLEAN_MONO_TOL_MPA).any()):
            return False
        row = grid[self._probe_spread_row]
        lo = float(row[0])
        if lo <= 0.0:
            return False
        return (float(row[-1]) / lo - 1.0) >= _CLEAN_MIN_SPREAD

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    @staticmethod
    def _clone_state(obj):
        """Deep-copy a state-dict tree, cloning tensors and sharing scalars.

        ``copy.deepcopy`` handles this correctly but spends most of its time
        on machinery this data does not need — memo bookkeeping and
        ``_keep_alive`` across the ~175 tensors in an optimizer state, which
        profiled as over a million Python calls per run.  A state dict is
        only ever nested dicts / lists / tuples of tensors and immutable
        scalars, so walking it directly is equivalent and far cheaper.

        Tensor aliasing is not preserved (``deepcopy`` would collapse two
        references to one tensor into one copy).  Optimizer, EMA and module
        state dicts do not share tensors between entries, and cloning
        separately is still correct where they did.
        """
        if torch.is_tensor(obj):
            return obj.detach().clone()
        if isinstance(obj, dict):
            return {k: PINNTrainer._clone_state(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(PINNTrainer._clone_state(v) for v in obj)
        return obj  # ints / floats / str / None — immutable, safe to share

    # Keys whose values alias live training tensors.  A staged (deferred)
    # checkpoint must deep-copy exactly these or the snapshot would track
    # the model forward to whatever state it holds at flush time — the
    # payload would no longer describe the epoch it is tagged with.  Every
    # other key is a scalar, a freshly-built dict, or an already-copied
    # RNG blob.
    _CKPT_LIVE_KEYS = (
        "network_state", "jc_layer_state",
        "opt_nn_state", "opt_jc_state", "ema_state",
    )

    def _ckpt_payload(self, tag: str, epoch: int) -> dict:
        """Build the checkpoint dict for ``tag`` at ``epoch``.

        The dict contains everything required to either (a) reconstruct a
        forward-only model (network + parameter_layer state + architecture
        metadata) or (b) resume training bit-for-bit via
        :meth:`from_checkpoint` — both optimizers' states, the EMA
        normaliser's running averages, the torch / CUDA / numpy RNG
        states, a per-epoch history tail, the seed, and the config as a
        plain dict.

        Only a bounded *tail* of ``_history`` is serialised.  The full
        history was 98% of the on-disk payload and grew every epoch, so
        rewriting it on each new best made a run's total write volume
        quadratic in epoch count.  Nothing outside :meth:`from_checkpoint`
        reads the key, and the only consumer there is
        :meth:`_check_convergence`, which looks at the last
        ``2 * convergence_check_interval`` entries; ``history_len`` carries
        the cumulative count that ``_start_epoch`` needs.  The complete
        per-epoch record remains on disk in ``logs/epoch_metrics.csv``.

        History entries are appended once and never mutated, so the tail
        is taken as a shallow slice even for staged checkpoints.
        """
        tail = max(2 * self.cfg.convergence_check_interval, 0)
        return {
            "network_state": self.network.state_dict(),
            "jc_layer_state": self.parameter_layer.state_dict(),
            "jc_params": self.parameter_layer.get_params(),
            "sigmoid_values": self.parameter_layer.get_sigmoid_values(),
            "tag": tag,
            "epoch": epoch,
            # Network architecture metadata for checkpoint loading
            "activation": self.cfg.activation,
            "output_activation": self.cfg.output_activation,
            "branch_dims": self.cfg.branch_dims,
            "coupling_dims": self.cfg.coupling_dims,
            # Branch anchoring (attributes, not buffers — absent from
            # state_dict; old checkpoints lack these keys and reload
            # with anchoring off)
            "anchor_branches": self.network.anchor_branches,
            "anchor_edot_ref": self.network.anchor_edot_ref,
            # JC reference rate (attribute, not buffer — not in state_dict)
            "edot_ref": self.parameter_layer.edot_ref,
            # Fixed constitutive parameters (attribute, not buffer — the
            # mask/value buffers are non-persistent; reapplied on load
            # via ParameterLayer.set_fixed_params).  None when nothing
            # is fixed, so old and unfixed checkpoints look identical.
            "fixed_params": dict(self.parameter_layer.fixed_params) or None,
            # ---- Warm-start payload (consumed by from_checkpoint) ----
            "opt_nn_state": self.opt_nn.state_dict(),
            "opt_jc_state": self.opt_jc.state_dict(),
            "ema_state": self.ema.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state() if torch.cuda.is_available() else None
            ),
            "numpy_rng": np.random.get_state(),
            "history": list(self._history[-tail:]) if tail else [],
            "history_len": self._history_offset + len(self._history),
            "seed": self.seed,
            "config": dataclasses.asdict(self.cfg),
            "best_data_loss": self._best_data_loss,
            "best_phys_loss": self._best_phys_loss,
            "best_clean_loss": self._best_clean_loss,
        }

    def _save_checkpoint(self, tag: str, epoch: int) -> None:
        """Write ``checkpoint_{tag}.pt`` to disk immediately.

        Used for the one-shot checkpoints — the phase boundaries and
        ``final`` — which fire at most once per run each.  The
        every-improvement ``best_*`` tags go through
        :meth:`_stage_checkpoint` instead.

        Parameters
        ----------
        tag : str
            Filename suffix (``checkpoint_{tag}.pt``).  Standard tags:
            ``best_data`` / ``best_phys`` / ``best_clean`` /
            ``phase1_end`` / ``phase2_mid`` / ``phase3_start`` /
            ``final``.
        epoch : int
            Current training epoch.  Stored under ``"epoch"`` so
            downstream consumers (notably the Evaluation notebook's
            :class:`TrainingResult` stub) can report when the
            checkpoint was taken.
        """
        self._write_ckpt(tag, self._ckpt_payload(tag, epoch))

    def _write_ckpt(self, tag: str, payload: dict) -> None:
        """Serialise ``payload`` to ``checkpoint_{tag}.pt``.

        Writes to a sibling ``.tmp`` first and then renames.  ``torch.save``
        truncates in place, so a reader that opens the file mid-write (a
        parallel run's model browser, an aborted process) would otherwise
        see a truncated pickle; the rename makes each publish atomic.
        """
        path = self.output_dir / f"checkpoint_{tag}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        replace_when_free(tmp, path)

    def _stage_checkpoint(self, tag: str, epoch: int) -> None:
        """Snapshot the checkpoint for ``tag`` in memory, deferring the write.

        Deep-copies the live-tensor entries so the snapshot describes
        ``epoch`` exactly even though it lands on disk later.  A newer best
        simply replaces the pending snapshot — only the last one before
        each flush reaches disk, which is the one that matters.
        """
        payload = self._ckpt_payload(tag, epoch)
        for key in self._CKPT_LIVE_KEYS:
            payload[key] = self._clone_state(payload[key])
        self._pending_ckpts[tag] = payload

    def _flush_checkpoints(self) -> None:
        """Write every staged checkpoint to disk and clear the staging area."""
        if not self._pending_ckpts:
            return
        for tag, payload in self._pending_ckpts.items():
            self._write_ckpt(tag, payload)
        self._pending_ckpts.clear()

    # ------------------------------------------------------------------
    # Warm-start factory
    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path | str,
        dataset: "CalibrationDataset",
        *,
        output_dir: Path | str | None = None,
        device: str = "cpu",
        stop_event: threading.Event | None = None,
        model: ConstitutiveModel = JOHNSON_COOK,
    ) -> "PINNTrainer":
        """Reconstruct a trainer ready to continue training.

        Loads the warm-start payload written by :meth:`_save_checkpoint`
        and restores **every** piece of state needed for bit-for-bit
        reproducible continuation (modulo CUDA non-determinism): the
        network + JC-layer weights, both optimizer states, the EMA
        running averages, the torch / CUDA / numpy RNG states, the
        per-epoch ``_history`` tail plus its cumulative length (so the
        cumulative-timeline convergence check sees the prior run), the
        best-loss markers, and the original seed.

        The :class:`TrainingConfig` is reconstructed from the
        checkpoint's ``config`` dict, so calling code does **not** need
        to keep the original config around.

        **Always pass ``output_dir``** when continuing a run that has to
        survive.  :class:`TrainingLogger` opens its four CSVs with mode
        ``"w"``, so the trainer built here truncates the log directory it
        points at — and the historical default, the checkpoint's own
        parent, is the *parent run's* folder.  Continuing from
        ``JCPINN_SS316_005`` that way emptied all four of that run's logs
        to bare headers (recovered from LFS; see the data repo's
        ``1bf2f42``).  The GUI worker used to redirect the logger after
        construction, which was too late — the files were already
        truncated.  ``None`` keeps the old parent-directory behaviour for
        notebook callers that genuinely want to append checkpoints beside
        the resume point, and logs a warning naming the directory at risk.

        Curriculum boundary semantics
        -----------------------------
        ``phase1_epochs`` / ``phase2_start`` / ``phase3_start`` /
        ``max_epochs`` refer to **cumulative epochs** across the
        original + continued sessions, not new-session-only.  When the
        continued :meth:`train` runs its ``for epoch in
        range(cfg.max_epochs)`` loop the curriculum phase, lambda
        schedule and cosine-LR position are all evaluated against the
        same global epoch index used in the original run — meaning a
        warm-start that begins inside Phase 3 keeps the cosine LR
        annealing on its original trajectory.  To extend training
        beyond the original ``max_epochs``, bump ``max_epochs`` on the
        restored ``trainer.cfg`` before calling :meth:`train` again.

        Convergence behaviour on warm-start
        -----------------------------------
        The restored ``_history`` is fed straight into
        :meth:`_check_convergence`, so convergence is judged against
        the unified timeline (not the continued-session window in
        isolation).  This gives free post-convergence-drift detection:
        a model that converged at epoch K and is then pushed outside
        tolerance at K+N by the continued run will be re-flagged as
        non-converged.  The checkpointed tail is sized to the
        ``2 * convergence_check_interval`` window that check reads, so
        carrying less than the full history costs it nothing — unless the
        continued session *raises* ``convergence_check_interval``, in which
        case the check simply abstains until enough new epochs accumulate.

        Parameters
        ----------
        checkpoint_path : pathlib.Path or str
            Path to a ``.pt`` file written by :meth:`_save_checkpoint`.
        dataset : CalibrationDataset
            Calibration dataset to train against.  Must be compatible
            with the network's input normalisation (the easiest
            guarantee is to pass the same dataset used in the prior
            session).
        output_dir : pathlib.Path or str or None, default None
            Destination for the continued session's logs, checkpoints and
            artefacts.  ``None`` falls back to ``checkpoint_path.parent``
            — the parent run's own folder — whose ``logs/`` the new
            trainer's :class:`TrainingLogger` will truncate on
            construction.  Pass a fresh directory unless that is what you
            want.
        device : str, default "cpu"
            Torch device identifier for the restored trainer.
        stop_event : threading.Event or None, default None
            Optional cancellation hook for the continued
            :meth:`train` call.
        model : ConstitutiveModel, default JOHNSON_COOK
            The model the checkpoint was trained with.  Must match the
            saved ``jc_layer_state`` parameter count (Johnson-Cook = 5,
            ZA-FCC = 6, ZA-BCC = 7); pass the ZA descriptor when resuming a
            Zerilli-Armstrong run.

        Returns
        -------
        PINNTrainer
            Trainer instance with every piece of state restored;
            calling :meth:`train` resumes the curriculum from the
            checkpoint's cumulative epoch position.
        """
        path = Path(checkpoint_path)
        # ``weights_only=False`` is required for the numpy RNG state
        # (it's a tuple containing a numpy.ndarray that the safe loader
        # does not allow) and for the config dict.  This call site
        # only ever loads our own checkpoints, never untrusted ones.
        ckpt = torch.load(path, map_location=device, weights_only=False)

        cfg = TrainingConfig(**ckpt["config"])
        seed = ckpt.get("seed", cfg.seed)
        if output_dir is None:
            output_dir = path.parent
            logger.warning(
                "from_checkpoint() called without output_dir; the continued "
                "trainer will write into the checkpoint's own folder (%s) and "
                "TrainingLogger will TRUNCATE its logs/ CSVs on construction. "
                "Pass output_dir=<fresh run folder> to keep the parent run's "
                "logs.", output_dir,
            )

        # Build a fresh trainer (this seeds RNGs to ``seed`` and
        # initialises optimisers / EMA / history fresh).  We override
        # every piece of mutable state below.
        trainer = cls(
            dataset=dataset,
            config=cfg,
            output_dir=output_dir,
            device=device,
            seed=seed,
            stop_event=stop_event,
            init_params=None,
            model=model,
        )

        # Model weights
        trainer.network.load_state_dict(ckpt["network_state"])
        trainer.parameter_layer.load_state_dict(ckpt["jc_layer_state"])

        # Optimisers — these carry Adam/SGD momentum buffers that are
        # essential for bit-for-bit reproducible continuation.
        trainer.opt_nn.load_state_dict(ckpt["opt_nn_state"])
        trainer.opt_jc.load_state_dict(ckpt["opt_jc_state"])

        # EMA loss balancer
        trainer.ema.load_state_dict(ckpt["ema_state"])

        # Per-epoch history (drives convergence checks on the unified
        # cumulative timeline) + best-loss markers (drive best_data /
        # best_phys checkpointing across the resume).
        #
        # ``history`` is a bounded tail, long enough for
        # ``_check_convergence`` (which reads the last
        # ``2 * convergence_check_interval`` entries) but not the whole
        # run; ``history_len`` carries the cumulative epoch count the tail
        # no longer implies.  Checkpoints written before that split have
        # no ``history_len`` and carry the full history, so falling back to
        # ``len(history)`` reproduces the old behaviour exactly.
        trainer._history = list(ckpt.get("history", []))
        history_len = int(ckpt.get("history_len", len(trainer._history)))
        trainer._history_offset = max(0, history_len - len(trainer._history))
        trainer._best_data_loss = ckpt.get("best_data_loss", float("inf"))
        trainer._best_phys_loss = ckpt.get("best_phys_loss", float("inf"))
        # Absent in pre-best_clean checkpoints — resume with a fresh latch.
        trainer._best_clean_loss = ckpt.get("best_clean_loss", float("inf"))

        # Cumulative-epoch resume marker — train() iterates
        # ``range(_start_epoch, cfg.max_epochs)`` so phase / lambda /
        # LR schedules see the global epoch index.
        #
        # Use the cumulative history length rather than ``ckpt["epoch"] + 1``
        # so an early-stop checkpoint (stop_event fired at the TOP of epoch
        # K, before its body ran) resumes at epoch K rather than
        # K+1.  Normal-completion checkpoints write ``epoch=K-1``
        # with ``history_len=K`` — same start point either way.
        trainer._start_epoch = history_len

        # RNG states — restored LAST so the trainer's own constructor
        # seeding above does not overwrite them.  Numpy / on-trajectory
        # / off-trajectory resampling all rely on this for exact
        # reproducibility of the continued session.
        torch.set_rng_state(ckpt["torch_rng"])
        if ckpt.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt["cuda_rng"])
        np.random.set_state(ckpt["numpy_rng"])

        return trainer

    # ------------------------------------------------------------------
    # Convergence
    # ------------------------------------------------------------------

    def _check_convergence(self) -> bool:
        """Check if training has converged (stable losses and params).

        Judges the mean of the last ``convergence_check_interval`` epochs
        against the mean of the ``interval`` before it.  Every test is a
        veto: any one of them failing means "not converged".

        A test that has *no signal to read* is also a veto.  It previously
        was not — the loss comparisons were wrapped in ``if prev > 0``,
        which turned an absent signal into a silent pass — and that is how
        a run latched "converged" at exactly ``phase2_start``.  Across
        phase 1 the physics term is never computed (the ramp weight is 0,
        so ``L_phys`` logs a structural 0.0) and the constitutive
        parameters receive no gradient at all, so the physics test was
        skipped and the parameter test compared frozen values against
        themselves.  The only live test was the data loss, which by the
        end of a long data-only warm-up has plateaued by construction.
        Three of the four SS316 runs on disk latched at epoch 4001 with
        ``phase2_start=4000``.  Same trivial-zero trap as the ``best_phys``
        latch fixed in 213d42d.
        """
        N = self.cfg.convergence_check_interval
        if len(self._history) < 2 * N:
            return False

        window = self._history[-2 * N:]
        prev, recent = window[:N], window[N:]

        # The physics term must have been weighted across the WHOLE
        # comparison span, else there is nothing to judge stability of.
        # Read the ramp weight rather than the loss: a 0.0 loss is
        # ambiguous between "inactive" and "perfectly satisfied", the
        # weight is not.  Histories restored from checkpoints written
        # before this key existed report 0.0 and simply re-earn the
        # verdict over the next 2N epochs.
        if any(h.get("lambda_phys", 0.0) <= 0.0 for h in window):
            return False

        keys = ("L_data_raw", "L_phys_raw", *self.model.param_names)
        prev_mean = _window_means(prev, keys)
        recent_mean = _window_means(recent, keys)

        # Loss stability.  A non-positive baseline is degenerate, not
        # stable — refuse rather than fall through.
        for key, tol in (
            ("L_data_raw", self.cfg.data_loss_rel_tol),
            ("L_phys_raw", self.cfg.phys_loss_rel_tol),
        ):
            base = prev_mean[key]
            if base <= 0.0:
                return False
            if abs(recent_mean[key] - base) / (base + 1e-10) > tol:
                return False

        # Parameter stability — iterate the active model's parameter names
        # (JC's A/B/n/C/m or ZA's C1..C6/m) so ZA's 6th/7th parameters are
        # not silently skipped, which would let a run converge before they
        # stabilise.  A parameter whose mean sits at 0 has no meaningful
        # relative change (ZA's C5 pinned to 0 is the real case), so it is
        # exempt rather than a veto.
        for p in self.model.param_names:
            base = prev_mean[p]
            if abs(base) > 1e-10:
                if abs(recent_mean[p] - base) / (abs(base) + 1e-10) > self.cfg.param_rel_tol:
                    return False

        # Sigmoid health: all params must be inside the configured
        # corridor.  Same band the soft-wall penalty uses — see
        # ``TrainingConfig.sigmoid_corridor`` for the unified design.
        # Fixed parameters are exempt: their position was authored by
        # the user, not drifted to a bound, so a value pinned near a
        # bound must not refuse convergence forever.
        sig = self.parameter_layer.get_sigmoid_values()
        low, high = self.cfg.sigmoid_corridor
        fixed_names = self.parameter_layer.fixed_params
        for name, val in sig.items():
            if name in fixed_names:
                continue
            if val < low or val > high:
                return False

        return True

    # ------------------------------------------------------------------
    # Gradient / weight utilities — delegators to module-scope pure
    # functions in ``_grad_utils.py`` (Tier-C F2 extraction).
    # ------------------------------------------------------------------

    @staticmethod
    def _grad_norm(params) -> float:
        return _grad_utils.grad_norm(params)

    @staticmethod
    def _grad_max(params) -> float:
        return _grad_utils.grad_max(params)

    def _per_layer_grad_norms(self) -> list[dict[str, str | float]]:
        """Per-layer gradient norms for the Linear layers in ``self.network``.

        Returns a long-format list of dicts — one per Linear layer,
        with keys ``sub_network``, ``layer``, ``grad_norm``.  Consumed
        directly by :meth:`TrainingLogger.log_per_layer_grad_norms`.
        Delegates to :func:`_grad_utils.per_layer_grad_norms`.
        """
        return _grad_utils.per_layer_grad_norms(self.network)

    def _compute_diagnostic_gradients(
        self,
        L_data: torch.Tensor,
        L_phys: torch.Tensor,
        lambdas: dict[str, float],
    ) -> dict[str, float]:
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
                return self._grad_norm(self.parameter_layer.parameters())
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
    # Network health utilities
    # ------------------------------------------------------------------

    def _snapshot_weight_norms(self) -> dict[int, float]:
        """Snapshot ||W|| for each Linear layer (for update-ratio)."""
        return {
            i: layer.weight.data.norm(2).item()
            for i, layer in enumerate(self.network.get_linear_layers())
        }

    def _build_health_rows(self, epoch: int) -> list[dict]:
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
