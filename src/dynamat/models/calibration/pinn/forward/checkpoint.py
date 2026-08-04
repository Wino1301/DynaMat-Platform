"""Checkpoint loading + dataset adapter for the PINN forward solver.

Role
----
Two functions:

- :func:`load_constitutive_model` — reconstruct a trained
  :class:`~dynamat.models.calibration.pinn.core.network.SeparableNetwork` +
  :class:`~dynamat.models.calibration.pinn.core.parameter_layer.ParameterLayer`
  from a ``.pt`` checkpoint produced by
  :meth:`PINNTrainer._save_checkpoint`.
- :func:`material_from_dataset` — adapt a
  :class:`CalibrationDataset` into a :class:`MaterialProperties`
  instance for the solver.

Torch is imported lazily inside :func:`load_constitutive_model` so
the module remains importable without a PyTorch installation
(matches the package facade's design intent — config + writers work
without torch).

Ontology Terms
--------------
None directly.  Loaded models flow into downstream consumers
(:class:`ModelAssessor` / :class:`SurfaceGenerator` / forward solver)
that may emit RDF on their results, but this module sits below that
layer.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — produces the
  ``.pt`` checkpoint format consumed by :func:`load_constitutive_model`.
- :mod:`dynamat.models.calibration.pinn.core.network` — :class:`SeparableNetwork`
  reconstructed from ``checkpoint["network_state"]``.
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` — :class:`ParameterLayer`
  reconstructed from ``checkpoint["jc_layer_state"]``.
- :mod:`dynamat.models.calibration.pinn.forward.inputs` —
  :class:`MaterialProperties` returned by
  :func:`material_from_dataset`.
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` —
  :class:`EnsemblePredictor` calls :func:`load_constitutive_model`
  N times for multi-checkpoint inference.

Public API
----------
- :func:`load_constitutive_model`
- :func:`material_from_dataset`
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dynamat.models.constitutive import JOHNSON_COOK, ConstitutiveModel, ModelContext

from .inputs import MaterialProperties

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.core.config import TrainingConfig
    from dynamat.models.calibration.pinn.core.parameter_layer import ParameterLayer
    from dynamat.models.calibration.pinn.core.network import SeparableNetwork
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)


def _resolve_field(
    checkpoint: dict,
    config: "TrainingConfig | None",
    field: str,
    default: Any,
) -> Any:
    """Resolve an architecture field across (checkpoint, config, default).

    Three-source precedence with explicit-None preservation:

    1. If ``field`` is a key in ``checkpoint``, return its value
       (which may be ``None`` — that's intentional, e.g.
       ``coupling_dims=None`` means "pure separable, no coupling").
    2. Else if ``config`` is provided, return ``getattr(config, field)``.
    3. Else return ``default``.

    Note the use of ``in`` (not ``checkpoint.get(...)``) — that's
    what preserves the explicit-``None`` semantics: a checkpoint key
    set to ``None`` is treated as "this field was authored as None"
    rather than "this field is absent".
    """
    if field in checkpoint:
        return checkpoint[field]
    if config is not None:
        return getattr(config, field)
    return default


def load_constitutive_model(
    checkpoint_path: Path | str,
    config: "TrainingConfig | None" = None,
    device: str = "cpu",
    model: ConstitutiveModel = JOHNSON_COOK,
    ctx: ModelContext | None = None,
) -> tuple["SeparableNetwork", "ParameterLayer"]:
    """Load a trained PINN model from a checkpoint.

    Reconstructs both the :class:`SeparableNetwork` and the
    :class:`ParameterLayer` from a ``.pt`` checkpoint, returns
    them in eval mode.  Architecture parameters are resolved with
    a three-source precedence (checkpoint → config → defaults) via
    :func:`_resolve_field`; the dummy normalization + dummy bounds
    used at construction time are immediately overwritten by
    ``load_state_dict``.

    Parameters
    ----------
    checkpoint_path : pathlib.Path or str
        Path to a ``.pt`` checkpoint produced by
        :meth:`PINNTrainer._save_checkpoint`.
    config : TrainingConfig or None, default None
        Optional :class:`TrainingConfig` whose architecture fields
        (``branch_dims`` / ``coupling_dims`` / ``activation`` /
        ``output_activation``) seed the reconstruction when the
        checkpoint omits them.  When neither checkpoint nor config
        carries a field, the last-resort fallback defaults match
        the canonical calibration-notebook arch:
        ``(16, 16)`` / ``(16, 16)`` / ``"silu"`` / ``"softplus"``.
    device : str, default "cpu"
        Torch device string for ``map_location`` and ``.to(device)``.
    model : ConstitutiveModel, default JOHNSON_COOK
        The constitutive model the checkpoint was trained with.  Its
        ``param_names`` drive the :class:`ParameterLayer` δ length, so
        a Zerilli-Armstrong checkpoint (6/7 params) reconstructs into a
        matching layer rather than failing ``load_state_dict`` against a
        5-param Johnson-Cook default.
    ctx : ModelContext or None, default None
        Scalar evaluation context for the reconstructed layer's
        ``forward`` (``edot_ref`` plus, for Zerilli-Armstrong,
        ``T_room`` / ``T_melt`` / ``mu_coeffs``).  When ``None`` the
        layer builds a Johnson-Cook ``ModelContext(edot_ref=...)`` from
        the checkpoint's ``edot_ref``; ZA callers must pass a ``ctx``
        carrying ``T_melt`` or the layer's flow-stress evaluation raises.

    Returns
    -------
    tuple[SeparableNetwork, ParameterLayer]
        Both in eval mode and on the requested device.

    Raises
    ------
    FileNotFoundError
        If ``checkpoint_path`` doesn't exist.
    RuntimeError
        If the checkpoint's ``state_dict`` shape disagrees with the
        reconstructed network arch (e.g. checkpoint trained with
        ``branch_dims=(32, 32)`` loaded into a default-constructed
        network with ``branch_dims=(16, 16)``).  ``load_state_dict``
        surfaces the mismatch as a ``RuntimeError`` with the
        offending parameter name.

    Notes
    -----
    The dummy ``set_normalization((0.0, 1.0), (1.0, 10.0), (0.0,
    1.0))`` and dummy bounds passed to the constructors are
    placeholders — ``load_state_dict`` immediately overwrites the
    normalization buffers and ``theta_min`` / ``theta_max``
    /``delta``.  They exist only to make those buffers tensor-typed
    so ``load_state_dict`` can assign into them.

    ``edot_ref`` is a Python attribute (not a buffer), so it isn't
    part of ``state_dict``; read it from the checkpoint with a
    fallback to ``1.0`` (the constructor default).
    """
    import torch
    from ..core.network import SeparableNetwork
    from ..core.parameter_layer import ParameterLayer

    checkpoint_path = Path(checkpoint_path)
    # ``weights_only=False`` mirrors ``PINNTrainer.from_checkpoint``: the
    # checkpoint payload includes the numpy RNG state and the config dict,
    # neither of which the safe loader allows. Only our own trainer writes
    # these files (see ``core.training.PINNTrainer._save_checkpoint``).
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Architecture resolution: checkpoint → config → defaults.
    # `_resolve_field` preserves explicit-None for `coupling_dims`
    # (None means "pure separable, no coupling network").
    # Last-resort defaults match TrainingConfig + SeparableNetwork
    # constructor defaults — used only when both the checkpoint AND a
    # caller-supplied config are silent on the field.
    branch_dims = _resolve_field(checkpoint, config, "branch_dims", (16, 16))
    coupling_dims = _resolve_field(checkpoint, config, "coupling_dims", (16, 16))
    activation = _resolve_field(checkpoint, config, "activation", "silu")
    output_activation = _resolve_field(checkpoint, config, "output_activation", "softplus")
    # Branch anchoring: attributes, not state_dict entries — pre-anchoring
    # checkpoints lack both keys and reconstruct with anchoring off.
    anchor_branches = bool(_resolve_field(
        checkpoint, config, "anchor_branches", False,
    ))
    anchor_edot_ref = checkpoint.get("anchor_edot_ref")

    # Ensure tuples (checkpoint may store lists); None stays None
    branch_dims = tuple(branch_dims)
    if coupling_dims is not None:
        coupling_dims = tuple(coupling_dims)

    # Reconstruct network.  Normalization buffers must exist (as tensors,
    # not None) before load_state_dict can assign to them; use dummy ranges
    # that will be overwritten by the checkpoint's saved buffers.
    network = SeparableNetwork(
        branch_dims=branch_dims,
        coupling_dims=coupling_dims,
        activation=activation,
        output_activation=output_activation,
        anchor_branches=anchor_branches,
        anchor_edot_ref=anchor_edot_ref,
    )
    network.set_normalization((0.0, 1.0), (1.0, 10.0), (0.0, 1.0))
    network.load_state_dict(checkpoint["network_state"])
    network.to(device)
    network.eval()

    # Reconstruct ParameterLayer with dummy bounds, then load_state_dict
    # which restores theta_min, theta_max, and delta buffers/params.
    # edot_ref is a Python attribute (not a buffer) — read from checkpoint
    # if present, else fall back to 1.0 (the constructor default).
    edot_ref = float(checkpoint.get("edot_ref", 1.0))
    dummy_bounds = {p: (0.0, 1.0) for p in model.param_names}
    parameter_layer = ParameterLayer(
        dummy_bounds, edot_ref=edot_ref, model=model, ctx=ctx,
    )
    parameter_layer.load_state_dict(checkpoint["jc_layer_state"])
    # Fixed constitutive parameters: payload attribute, not state_dict
    # (mirrors edot_ref / anchor_branches).  Applied AFTER load_state_dict
    # — the constructor above ran with dummy (0, 1) bounds, so in-bounds
    # validation must see the restored theta_min/theta_max.  Pre-feature
    # checkpoints lack the key and reconstruct fully trainable.
    fixed = _resolve_field(checkpoint, config, "fixed_params", None)
    if fixed:
        parameter_layer.set_fixed_params(fixed)
    parameter_layer.to(device)
    parameter_layer.eval()

    logger.info(
        f"Loaded model from {checkpoint_path.name}: "
        f"tag={checkpoint.get('tag', '?')}, "
        f"params={checkpoint.get('jc_params', {})}"
    )
    return network, parameter_layer


def material_from_dataset(dataset: "CalibrationDataset") -> MaterialProperties:
    """Adapt a :class:`CalibrationDataset` into a :class:`MaterialProperties`.

    Parameters
    ----------
    dataset : CalibrationDataset
        Must expose ``density`` (kg/m³), ``specific_heat`` (J/kg·K),
        ``melting_point`` (K), and ``T_room`` (K) attributes.
        ``elastic_modulus`` (MPa) is read via ``getattr`` with a
        ``None`` fallback — datasets that don't carry an elastic
        modulus produce a :class:`MaterialProperties` with
        ``elastic_modulus=None`` and the solver skips the elastic
        cap accordingly.

    Returns
    -------
    MaterialProperties
        SI-units dataclass ready for the solver.

    Raises
    ------
    AttributeError
        If ``dataset`` is missing any of the four required attributes
        (``density``, ``specific_heat``, ``melting_point``,
        ``T_room``).  The loader is expected to populate all four
        from the material's ontology QV BNodes; a missing attribute
        signals an upstream loader or ontology gap, not a per-call
        error to handle here.
    """
    return MaterialProperties(
        density=dataset.density,
        specific_heat=dataset.specific_heat,
        melting_point=dataset.melting_point,
        T_room=dataset.T_room,
        elastic_modulus=getattr(dataset, 'elastic_modulus', None),
    )
