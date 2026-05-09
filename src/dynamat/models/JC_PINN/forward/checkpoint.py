"""Checkpoint loading + dataset adapter (split from former model_io.py).

Two functions move here:

- :func:`load_constitutive_model` — reconstruct a trained
  :class:`~dynamat.models.JC_PINN.core.network.SeparableNetwork` +
  :class:`~dynamat.models.JC_PINN.core.jc_layer.JCParameterLayer` from a
  ``.pt`` checkpoint produced by ``training.py``.
- :func:`material_from_dataset` — adapt a :class:`CalibrationDataset`
  into a :class:`MaterialProperties` instance.

Torch is imported lazily inside :func:`load_constitutive_model` so the
module remains importable without a PyTorch installation (matches the
package facade's design intent).
"""

import logging
from pathlib import Path

from .inputs import MaterialProperties

logger = logging.getLogger(__name__)


def load_constitutive_model(
    checkpoint_path,
    config=None,
    device="cpu",
):
    """Load a trained JC-PINN model from a checkpoint.

    Args:
        checkpoint_path: Path to .pt checkpoint (format from training.py:_save_checkpoint).
        config: Optional TrainingConfig for architecture params.
            Defaults to (32,32)/(16,16)/tanh/softplus.
        device: Torch device string.

    Returns:
        (network, jc_layer) tuple, both in eval mode.
    """
    import torch
    from ..core.network import SeparableNetwork
    from ..core.jc_layer import JCParameterLayer

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Architecture from checkpoint, config, or defaults.
    # Use sentinel to distinguish "key absent" from "key explicitly None"
    # (coupling_dims=None means pure separable, no coupling network).
    _ABSENT = object()
    branch_dims = checkpoint.get("branch_dims", _ABSENT)
    coupling_dims = checkpoint.get("coupling_dims", _ABSENT)
    activation = checkpoint.get("activation", _ABSENT)
    output_activation = checkpoint.get("output_activation", _ABSENT)

    if config is not None:
        if branch_dims is _ABSENT:
            branch_dims = config.branch_dims
        if coupling_dims is _ABSENT:
            coupling_dims = config.coupling_dims
        if activation is _ABSENT:
            activation = config.activation
        if output_activation is _ABSENT:
            output_activation = config.output_activation

    if branch_dims is _ABSENT:
        branch_dims = (32, 32)
    if coupling_dims is _ABSENT:
        coupling_dims = (16, 16)
    if activation is _ABSENT:
        activation = "tanh"
    if output_activation is _ABSENT:
        output_activation = "softplus"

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
    )
    network.set_normalization((0.0, 1.0), (1.0, 10.0), (0.0, 1.0))
    network.load_state_dict(checkpoint["network_state"])
    network.to(device)
    network.eval()

    # Reconstruct JCParameterLayer with dummy bounds, then load_state_dict
    # which restores theta_min, theta_max, and delta buffers/params.
    # edot_ref is a Python attribute (not a buffer) — read from checkpoint
    # if present, else fall back to 1.0 (the constructor default).
    edot_ref = float(checkpoint.get("edot_ref", 1.0))
    dummy_bounds = {p: (0.0, 1.0) for p in JCParameterLayer.PARAM_NAMES}
    jc_layer = JCParameterLayer(dummy_bounds, edot_ref=edot_ref)
    jc_layer.load_state_dict(checkpoint["jc_layer_state"])
    jc_layer.to(device)
    jc_layer.eval()

    logger.info(
        f"Loaded model from {checkpoint_path.name}: "
        f"tag={checkpoint.get('tag', '?')}, "
        f"params={checkpoint.get('jc_params', {})}"
    )
    return network, jc_layer


def material_from_dataset(dataset) -> MaterialProperties:
    """Extract MaterialProperties from a CalibrationDataset.

    Args:
        dataset: CalibrationDataset with density, specific_heat, melting_point, T_room.

    Returns:
        MaterialProperties instance.
    """
    return MaterialProperties(
        density=dataset.density,
        specific_heat=dataset.specific_heat,
        melting_point=dataset.melting_point,
        T_room=dataset.T_room,
        elastic_modulus=getattr(dataset, 'elastic_modulus', None),
    )
