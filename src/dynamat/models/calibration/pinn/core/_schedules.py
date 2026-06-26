"""Per-epoch scheduling functions for the JC-PINN 3-phase curriculum.

Role
----
Pure-function family extracted from ``training.py`` (Tier-C F2).  Given
``(epoch, config)`` or ``(epoch, phase, config)`` these compute the
per-epoch phase tag, lambda weights, and learning rates that drive the
curriculum.  Living in their own module so:

- The curriculum logic is the first thing a reader looks at when
  asking "what's the lambda ramp formula?" — instead of grep'ing
  through 800 lines of trainer state.
- Sweep / ensemble work that wants alternative schedules can swap
  this module for an experimental variant without subclassing
  :class:`PINNTrainer`.

All four functions are stateless — they read the dataclass-frozen
``TrainingConfig`` and return new values.

Ontology Terms
--------------
None.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.config` — :class:`TrainingConfig`
  shape consumed by every function here.
- :mod:`dynamat.models.calibration.pinn.core.training` — sole consumer; the
  trainer's ``_get_phase`` / ``_get_lambdas`` / ``_get_lr`` /
  ``_get_model_lr`` methods are 2-line delegators to these functions.

Public API
----------
- :func:`get_phase`
- :func:`get_lambdas`
- :func:`get_lr`
- :func:`get_model_lr`
"""

import math

from .config import TrainingConfig


def get_phase(epoch: int, config: TrainingConfig) -> int:
    """Return the curriculum phase (1, 2, or 3) for the given epoch.

    Boundaries are read from ``config.phase1_epochs`` and
    ``config.phase3_start``.

    Parameters
    ----------
    epoch : int
        Current epoch index (0-based).
    config : TrainingConfig
        Stores the phase boundaries.

    Returns
    -------
    int
        Phase tag: ``1`` (data warm-up), ``2`` (physics ramp), or
        ``3`` (full-weight + cosine LR annealing).
    """
    if epoch < config.phase1_epochs:
        return 1
    if epoch < config.phase3_start:
        return 2
    return 3


def get_lambdas(epoch: int, phase: int, config: TrainingConfig) -> dict[str, float]:
    """Compute the 5 loss weights for the given epoch + phase.

    Phase 1: only ``data`` is active (``lambda_data = 1.0``).
    Phase 2: linear ramp 0 → ``cfg.lambda_*`` for phys / jc_direct /
    phys_off across ``[phase2_start, phase3_start)``; ``lambda_bound``
    becomes constant at ``cfg.lambda_bound``.
    Phase 3: all four configurable lambdas at full strength.

    Parameters
    ----------
    epoch : int
        Current epoch index.
    phase : int
        Curriculum phase tag from :func:`get_phase`.
    config : TrainingConfig
        Provides the ``lambda_*`` full-strength values + the
        ``phase2_start`` / ``phase3_start`` ramp boundaries.

    Returns
    -------
    dict[str, float]
        Keys ``data``, ``phys``, ``jc_direct``, ``phys_off``,
        ``bound`` mapping to current weights.

    Notes
    -----
    ``lambda_data`` is always 1.0 (not configurable) — see the
    :class:`TrainingConfig` Notes section.
    """
    lam = {"data": 1.0, "phys": 0.0, "jc_direct": 0.0,
           "phys_off": 0.0, "bound": 0.0}
    if phase >= 2:
        # Linear ramp from 0 → λ_max across Phase 2
        progress = min(
            (epoch - config.phase2_start) / max(config.phase3_start - config.phase2_start, 1),
            1.0,
        )
        lam["phys"] = progress * config.lambda_phys
        lam["jc_direct"] = progress * config.lambda_constitutive_direct
        lam["phys_off"] = progress * config.lambda_phys_off
        # Soft-wall bound penalty (active from Phase 2)
        lam["bound"] = config.lambda_bound
    if phase >= 3:
        lam["phys"] = config.lambda_phys
        lam["jc_direct"] = config.lambda_constitutive_direct
        lam["phys_off"] = config.lambda_phys_off
    return lam


def get_lr(epoch: int, phase: int, config: TrainingConfig) -> float:
    """Return the NN learning rate for the given epoch + phase.

    Constant ``cfg.lr_initial`` in Phases 1-2; cosine annealing from
    ``lr_initial`` to ``lr_final`` across Phase 3 (epochs
    ``[phase3_start, max_epochs)``).

    Parameters
    ----------
    epoch : int
        Current epoch index.
    phase : int
        Curriculum phase tag.
    config : TrainingConfig
        Provides ``lr_initial`` / ``lr_final`` / ``phase3_start`` /
        ``max_epochs``.

    Returns
    -------
    float
        Learning rate to apply on this epoch.
    """
    if phase < 3:
        return config.lr_initial
    # Cosine annealing in Phase 3
    phase3_epoch = epoch - config.phase3_start
    phase3_total = config.max_epochs - config.phase3_start
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * phase3_epoch / max(phase3_total, 1)))
    return config.lr_final + (config.lr_initial - config.lr_final) * cosine_decay


def get_model_lr(epoch: int, phase: int, config: TrainingConfig) -> float:
    """Return the JC-parameter learning rate for the given epoch + phase.

    Mirrors :func:`get_lr` but with the JC LR bounds
    (``cfg.constitutive_lr`` → ``cfg.constitutive_lr_final``).  Independent schedule from
    the NN LR — different optimizer (typically SGD vs Adam), different
    gradient magnitudes.

    Parameters
    ----------
    epoch : int
        Current epoch index.
    phase : int
        Curriculum phase tag.
    config : TrainingConfig
        Provides ``constitutive_lr`` / ``constitutive_lr_final`` / ``phase3_start`` /
        ``max_epochs``.

    Returns
    -------
    float
        JC learning rate to apply on this epoch.
    """
    if phase < 3:
        return config.constitutive_lr
    phase3_epoch = epoch - config.phase3_start
    phase3_total = config.max_epochs - config.phase3_start
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * phase3_epoch / max(phase3_total, 1)))
    return config.constitutive_lr_final + (config.constitutive_lr - config.constitutive_lr_final) * cosine_decay
