"""Model I/O: dataclasses for forward solver + checkpoint loading."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class MaterialProperties:
    """Material thermal/physical properties in SI units."""

    density: float          # kg/m^3
    specific_heat: float    # J/(kg*K)
    melting_point: float    # K
    T_room: float = 293.0   # K
    beta: float = 0.9       # Taylor-Quinney coefficient
    elastic_modulus: Optional[float] = None  # MPa (for elastic regime)


@dataclass
class BarConfig:
    """SHPB bar configuration in SI units."""

    wave_speed: float       # m/s
    elastic_modulus: float  # Pa
    area: float             # m^2
    density: float          # kg/m^3


@dataclass
class SpecimenGeometry:
    """Specimen geometry in SI units."""

    height: float           # m
    area: float             # m^2


@dataclass
class PulseShaperConfig:
    """Pulse shaper configuration for incident wave.

    Supported types:
        "none"        — flat top (ideal rectangular pulse)
        "linear"      — linear ramp to peak over *rise_time*
        "exponential"  — exponential rise (1 - e^{-t/rise_time})
        "cosine"      — half-cosine bell (smooth, no sharp edges)
    """

    type: str = "cosine"      # "cosine" | "linear" | "exponential" | "none"
    rise_time: float = 30e-6  # seconds (used by linear/exponential)


@dataclass
class MeasuredPulse:
    """Measured incident pulse from experimental data.

    Provides the actual incident strain time series for post-test
    forward comparison. The solver interpolates this at ODE evaluation
    times.
    """

    time: np.ndarray     # (N,) seconds — must start at or before 0
    strain: np.ndarray   # (N,) incident strain (dimensionless)


# ------------------------------------------------------------------
# Checkpoint loading
# ------------------------------------------------------------------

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
    from .network import SeparableNetwork
    from .jc_layer import JCParameterLayer

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Architecture from checkpoint, config, or defaults
    branch_dims = checkpoint.get("branch_dims")
    coupling_dims = checkpoint.get("coupling_dims")
    activation = checkpoint.get("activation")
    output_activation = checkpoint.get("output_activation")

    if config is not None:
        branch_dims = branch_dims or config.branch_dims
        coupling_dims = coupling_dims or config.coupling_dims
        activation = activation or config.activation
        output_activation = output_activation or config.output_activation

    branch_dims = branch_dims or (32, 32)
    coupling_dims = coupling_dims or (16, 16)
    activation = activation or "tanh"
    output_activation = output_activation or "softplus"

    # Ensure tuples (checkpoint may store lists)
    branch_dims = tuple(branch_dims)
    coupling_dims = tuple(coupling_dims)

    # Reconstruct network
    network = SeparableNetwork(
        branch_dims=branch_dims,
        coupling_dims=coupling_dims,
        activation=activation,
        output_activation=output_activation,
    )
    network.load_state_dict(checkpoint["network_state"])
    network.to(device)
    network.eval()

    # Reconstruct JCParameterLayer with dummy bounds, then load_state_dict
    # which restores theta_min, theta_max, and delta buffers/params.
    dummy_bounds = {p: (0.0, 1.0) for p in JCParameterLayer.PARAM_NAMES}
    jc_layer = JCParameterLayer(dummy_bounds)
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
