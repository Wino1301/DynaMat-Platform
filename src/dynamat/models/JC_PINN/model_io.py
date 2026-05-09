"""Model I/O: dataclasses for forward solver + checkpoint loading."""

import logging
import math
from dataclasses import dataclass, field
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
class StrikerPulse:
    """Trapezoidal incident pulse with cosine rise/fall transitions.

    Models the incident strain pulse from a striker bar impact.  The
    envelope is flat-topped (duration ``T_pulse = 2L/c``) with smooth
    cosine transitions whose widths are set by *rise_time* and
    *fall_time*.

    **Time convention**: t = 0 corresponds to the moment the pulse
    reaches 0.08% of ``eps_max`` (the practical detection threshold).
    The cosine rise occurs at t < 0, the plateau spans
    ``[0, T_plateau]``, and the cosine fall follows.  This matches
    standard SHPB testing practice where data acquisition triggers at
    the leading-edge threshold.

    Parameters
    ----------
    v_striker : float
        Striker velocity (m/s).
    L_striker : float
        Striker length (m).
    bar_wave_speed : float
        Elastic wave speed in bar material (m/s).
    rise_time : float, default 30e-6
        Rise-time of the cosine transition (s).  Set to 0 for a
        rectangular pulse (no shaper).
    fall_time : float or None
        Fall-time of the cosine transition (s).  Defaults to
        *rise_time* (symmetric transitions).
    rise_threshold : float, default 0.0008
        Fraction of ``eps_max`` that defines t = 0 (default 0.08%).
    """

    v_striker: float
    L_striker: float
    bar_wave_speed: float
    rise_time: float = 30e-6
    fall_time: Optional[float] = None
    rise_threshold: float = 0.0008

    # Derived (computed in __post_init__)
    eps_max: float = field(init=False, repr=False)
    T_pulse: float = field(init=False, repr=False)
    T_plateau: float = field(init=False, repr=False)
    _t_offset: float = field(init=False, repr=False)

    def __post_init__(self):
        self.eps_max = self.v_striker / (2.0 * self.bar_wave_speed)
        self.T_pulse = 2.0 * self.L_striker / self.bar_wave_speed
        if self.fall_time is None:
            self.fall_time = self.rise_time
        # Clamp so rise + fall cannot exceed total pulse duration
        total_transition = self.rise_time + self.fall_time
        if total_transition > self.T_pulse:
            scale = self.T_pulse / total_transition
            self.rise_time *= scale
            self.fall_time *= scale
        self.T_plateau = self.T_pulse - self.rise_time - self.fall_time

        # Time offset: shift so t=0 is where the cosine rise reaches
        # rise_threshold * eps_max.  Solve: 0.5*(1 - cos(pi*t/rise)) = frac
        # → t_thr = rise_time * arccos(1 - 2*frac) / pi
        frac = max(min(self.rise_threshold, 1.0), 0.0)
        if self.rise_time > 0 and frac > 0:
            self._t_offset = self.rise_time * math.acos(1.0 - 2.0 * frac) / math.pi
        else:
            self._t_offset = 0.0

    def __call__(self, t: float) -> float:
        """Return incident strain at time *t* (positive for compression).

        t = 0 is at the rise threshold; negative *t* is the early rise.
        """
        # Map caller time to internal pulse time (rise starts at 0)
        t_int = t + self._t_offset
        if t_int < 0.0 or t_int > self.T_pulse:
            return 0.0
        # Cosine rise: 0 → eps_max
        if t_int < self.rise_time:
            return self.eps_max * 0.5 * (1.0 - math.cos(math.pi * t_int / self.rise_time))
        # Cosine fall: eps_max → 0
        t_fall_start = self.rise_time + self.T_plateau
        if t_int > t_fall_start:
            dt = t_int - t_fall_start
            return self.eps_max * 0.5 * (1.0 + math.cos(math.pi * dt / self.fall_time))
        # Plateau
        return self.eps_max

    @property
    def duration(self) -> float:
        """Total pulse duration from t=0 to end of fall (s)."""
        return self.T_pulse - self._t_offset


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
    from .core.network import SeparableNetwork
    from .core.jc_layer import JCParameterLayer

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
