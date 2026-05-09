"""Forward-solver input dataclasses (split from former model_io.py).

Six SI-unit dataclasses consumed by the forward solver:

- :class:`MaterialProperties` — thermal/physical material properties.
- :class:`BarConfig` — SHPB bar configuration (length / wave speed / area / density).
- :class:`SpecimenGeometry` — specimen height + cross-section.
- :class:`PulseShaperConfig` — pulse shaper type + rise time.
- :class:`StrikerPulse` — trapezoidal pulse with cosine rise/fall transitions.
- :class:`MeasuredPulse` — measured incident strain time series for post-test comparison.

Pure dataclass module — no torch, no scipy, no RDF coupling.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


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
