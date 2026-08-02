"""PINN core training primitives.

Role
----
The numerical + orchestration core of the Johnson-Cook PINN
calibration pipeline.  Owns the network, the differentiable JC
constitutive layer, the four loss primitives, EMA-based loss
balancing, the CSV logger, the curriculum schedule functions, and
the :class:`PINNTrainer` that wires the rest together.

The trainer drives a 3-phase curriculum:

1. **Phase 1** ``[0, phase1_epochs)`` — data-only warm-up; only
   ``L_data`` is active.  The network fits observed stress; JC
   parameters drift only via the bound penalty (itself zero in
   Phase 1).
2. **Phase 2** ``[phase2_start, phase3_start)`` — physics ramp.
   ``L_phys``, ``L_jc_direct``, ``L_phys_off`` ramp linearly from 0
   to their full ``cfg`` values.  ``L_bound`` switches on at full
   strength.
3. **Phase 3** ``[phase3_start, max_epochs)`` — full-weight + cosine
   LR annealing on both NN (Adam) and JC (SGD or Adam) optimizers.

Eight modules:

- :mod:`.config` — :class:`TrainingConfig` dataclass, the single
  source of truth for every hyperparameter.
- :mod:`.network` — :class:`SeparableNetwork` separable-backbone
  ``(ε, ε̇, T*) → σ̂`` regressor with optional coupling head.
- :mod:`.parameter_layer` — :class:`ParameterLayer` differentiable JC
  flow-stress equation with sigmoid-bounded δ parameters.
- :mod:`.losses` — four pure-function loss primitives
  (``data`` / ``physics`` / ``jc_direct`` / ``bound``).
- :mod:`.ema_normalizer` — :class:`EMANormalizer` balances loss
  magnitudes across the five objectives.
- :mod:`.logger` — :class:`TrainingLogger` writes four CSVs:
  per-epoch metrics (wide), aggregate gradient norms (wide), per-layer
  gradient norms (long format, scales to any arch), per-layer
  network-health snapshots (long).
- :mod:`.training` — :class:`PINNTrainer` + :class:`TrainingResult`
  orchestrate the curriculum end-to-end.
- :mod:`._schedules`, :mod:`._grad_utils` — pure-function helpers
  extracted from ``training.py`` (Tier-C F2) for readability +
  reuse.

Torch-dependent symbols are imported lazily so callers that only
need :class:`TrainingConfig` or :class:`TrainingLogger` (e.g. the
TTL / JSON writers, ensemble bootstrap code) can import this
package without pulling in PyTorch.  Mirrors the lazy-import
pattern in :mod:`dynamat.models.calibration.pinn`'s root ``__init__``.

Ontology Terms
--------------
None directly read or written by this package.  However, every
field of :class:`TrainingConfig` shadows an ontology property
under ``dyn:PINNHyperparameterConfig``; the serialization is
driven by the ontology's ``gui:hasFieldName`` annotations,
resolved at write time by
:meth:`dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter._load_hyperparameter_schema`.
Trained δ values and curriculum metadata are emitted as
``qudt:QuantityValue`` BNodes by the writers in
:mod:`dynamat.models.calibration.io`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.assessment` — consumes
  :class:`TrainingResult` for residuals / Hessian SE / surface CSVs.
- :mod:`dynamat.models.calibration.pinn.forward` — reconstructs the trained
  :class:`SeparableNetwork` + :class:`ParameterLayer` from
  checkpoints for ODE-based forward prediction.
- :mod:`dynamat.models.calibration.pinn.ensemble` — wraps
  :class:`PINNTrainer` for multi-seed runs; aggregates per-seed
  :class:`TrainingResult` via ``ensemble._aggregation``.
- :mod:`dynamat.models.calibration.io` — serializes
  :class:`TrainingConfig` + final JC parameters to TTL / JSON.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  upstream loader that produces the :class:`CalibrationDataset`
  consumed by :class:`PINNTrainer`.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker`
  — GUI worker that drives the trainer in a background thread,
  passing a ``threading.Event`` for cooperative cancellation and an
  ``on_seed_start`` callback for the ensemble runner.

Public API
----------
Non-torch (eager):

- :class:`TrainingConfig`
- :class:`TrainingLogger`
- :func:`get_phase`
- :func:`get_lambdas`
- :func:`get_lr`
- :func:`get_model_lr`

Torch-dependent (lazy):

- :class:`SeparableNetwork`
- :class:`ParameterLayer`
- :class:`EMANormalizer`
- :class:`PINNTrainer`
- :class:`TrainingResult`
- :func:`build_window_weights`
- :func:`compute_data_loss`
- :func:`compute_physics_loss`
- :func:`compute_model_direct_loss`
- :func:`compute_bound_penalty`
- :func:`compute_temp_flat_penalty`
- :func:`grad_norm`
- :func:`grad_max`
- :func:`per_layer_grad_norms`
"""

from ._schedules import get_model_lr, get_lambdas, get_lr, get_phase
from .config import TrainingConfig
from .logger import TrainingLogger

__all__ = [
    # Non-torch (eager)
    "TrainingConfig",
    "TrainingLogger",
    "get_phase",
    "get_lambdas",
    "get_lr",
    "get_model_lr",
    # Torch-dependent (lazy via __getattr__)
    "SeparableNetwork",
    "ParameterLayer",
    "EMANormalizer",
    "PINNTrainer",
    "TrainingResult",
    "build_window_weights",
    "compute_data_loss",
    "compute_physics_loss",
    "compute_model_direct_loss",
    "compute_bound_penalty",
    "compute_temp_flat_penalty",
    "grad_norm",
    "grad_max",
    "per_layer_grad_norms",
]


_LAZY = {
    "SeparableNetwork": ".network",
    "ParameterLayer": ".parameter_layer",
    "EMANormalizer": ".ema_normalizer",
    "PINNTrainer": ".training",
    "TrainingResult": ".training",
    "build_window_weights": ".losses",
    "compute_data_loss": ".losses",
    "compute_physics_loss": ".losses",
    "compute_model_direct_loss": ".losses",
    "compute_bound_penalty": ".losses",
    "compute_temp_flat_penalty": ".losses",
    "grad_norm": "._grad_utils",
    "grad_max": "._grad_utils",
    "per_layer_grad_norms": "._grad_utils",
}


def __getattr__(name: str):
    """Lazy import for torch-dependent classes and functions."""
    if name in _LAZY:
        import importlib

        mod = importlib.import_module(_LAZY[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
