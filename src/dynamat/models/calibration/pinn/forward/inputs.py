"""Forward-solver input dataclasses.

Role
----
Five SI-unit dataclasses that describe the experimental setup for the
forward-solver ODE integrators in :mod:`solver`:

- :class:`MaterialProperties` — thermal + physical specimen properties
  (density, specific heat, melting point, Taylor-Quinney coefficient,
  optional elastic modulus).
- :class:`BarConfig` — SHPB bar configuration (wave speed, elastic
  modulus, cross-section area, density).
- :class:`SpecimenGeometry` — specimen height + cross-section area.
- :class:`StrikerPulse` — trapezoidal incident pulse with cosine
  rise/fall transitions; planning mode (synthetic from striker
  parameters).
- :class:`MeasuredPulse` — measured incident strain time series;
  post-test mode (interpolated from real test data).

Pure dataclass module — no torch, no scipy, no RDF coupling.  Stdlib
imports only: :mod:`math` (for ``StrikerPulse.__post_init__``
trigonometry), :mod:`logging` (for the rise+fall-clamp warning), plus
:mod:`numpy` (for the ``MeasuredPulse`` array fields).

Ontology Terms
--------------
None directly read or written here — these dataclasses describe the
in-memory shape consumed by the solver.  Their values originate from
the :class:`CalibrationDataset` (material properties + specimen
geometry) and from caller-supplied SHPB bar / striker parameters.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.forward.solver` — sole consumer of
  every dataclass here; both :func:`constitutive_predict` (Level 1)
  and :func:`shpb_predict` (Level 2) take these as arguments.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`material_from_dataset` constructs a
  :class:`MaterialProperties` from a dataset.
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` — uses
  ``material_from_dataset`` (via ``forward.checkpoint``) when running
  Mode 2 rate-indexed forward predictions.

Public API
----------
- :class:`MaterialProperties`
- :class:`BarConfig`
- :class:`SpecimenGeometry`
- :class:`StrikerPulse`
- :class:`MeasuredPulse`
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class MaterialProperties:
    """Material thermal / physical properties in SI units.

    Attributes
    ----------
    density : float
        Mass density, kg/m³.
    specific_heat : float
        Specific heat capacity at constant pressure, J/(kg·K).
    melting_point : float
        Melting point, K.
    T_room : float, default 293.0
        Room temperature reference, K.  Used by both ``T*`` mapping
        in the solver and by :func:`material_from_dataset`.
    beta : float, default 0.9
        Taylor-Quinney coefficient (fraction of plastic work
        converted to heat).  ``0.9`` is the canonical metals value.
    elastic_modulus : float or None, default None
        Specimen elastic modulus, MPa.  Optional — when provided,
        the solver caps the stress response to ``E·ε`` while below
        yield (sub-elastic regime); when None, the elastic cap is
        skipped and the model surface alone determines stress.
    """

    density: float          # kg/m^3
    specific_heat: float    # J/(kg*K)
    melting_point: float    # K
    T_room: float = 293.0   # K
    beta: float = 0.9       # Taylor-Quinney coefficient
    elastic_modulus: float | None = None  # MPa (for elastic regime)

    @classmethod
    def unheated(cls, elastic_modulus: float | None = None) -> MaterialProperties:
        """Return a material that stays at room temperature.

        For a flow stress without temperature, whose material may have no
        thermal data.  The specific heat is infinite; the density and
        melting point are placeholders that then have no effect.
        """
        return cls(density=1.0, specific_heat=math.inf, melting_point=1000.0,
                   elastic_modulus=elastic_modulus)


@dataclass
class BarConfig:
    """SHPB bar configuration in SI units.

    Attributes
    ----------
    wave_speed : float
        Elastic wave speed in the bar material, m/s.
    elastic_modulus : float
        Bar elastic modulus, Pa.
    area : float
        Bar cross-section area, m².
    density : float
        Bar mass density, kg/m³.
    """

    wave_speed: float       # m/s
    elastic_modulus: float  # Pa
    area: float             # m^2
    density: float          # kg/m^3


@dataclass
class SpecimenGeometry:
    """Specimen geometry in SI units.

    Attributes
    ----------
    height : float
        Specimen height, m.
    area : float
        Specimen cross-section area, m².
    """

    height: float           # m
    area: float             # m^2


@dataclass
class StrikerPulse:
    """Trapezoidal incident pulse with cosine rise/fall transitions.

    Models the incident strain pulse from a striker bar impact.  The
    pulse is ``T_pulse = 2 L / c`` wide at half height, with smooth
    cosine transitions whose widths are set by ``rise_time`` and
    ``fall_time``.  A pulse shaper or dispersion stretches the edges
    without changing the striker's momentum, so the transitions are
    centred on the edges of the ``2 L / c`` rectangle: the area under the
    pulse does not depend on them.

    **Time convention**: ``t = 0`` corresponds to the moment the
    pulse reaches ``rise_threshold * eps_max`` (default 0.08% of
    peak strain — the practical detection threshold).  The cosine
    rise occurs at ``t < 0``, the plateau spans ``[0, T_plateau]``,
    and the cosine fall follows.  This matches standard SHPB testing
    practice where data acquisition triggers at the leading-edge
    threshold.

    Parameters
    ----------
    v_striker : float
        Striker velocity, m/s.
    L_striker : float
        Striker length, m.
    bar_wave_speed : float
        Elastic wave speed in bar material, m/s.
    rise_time : float, default 30e-6
        Rise-time of the whole cosine transition (0 to 100 %), s.  Set
        to 0 for a rectangular pulse.  ``dyn:hasPulseRiseTime`` is the
        10-85 % time, about 0.54 of this one.
    fall_time : float or None
        Fall-time of the cosine transition, s.  Defaults to
        ``rise_time`` (symmetric transitions).
    rise_threshold : float, default 0.0008
        Fraction of ``eps_max`` that defines ``t = 0`` (default 0.08%).

    Attributes
    ----------
    eps_max : float
        Peak compressive strain ``v_striker / (2 c_bar)``.
    T_pulse : float
        Width at half height ``2 L / c``.
    T_plateau : float
        Flat-top duration ``T_pulse − (rise_time + fall_time) / 2``.

    Notes
    -----
    If the transitions leave no plateau (their mean exceeds
    ``T_pulse``), both are scaled down proportionally to fit; the pulse
    then just reaches ``eps_max``.

    Up to v0.1.0 both transitions were cut out of ``2 L / c``, which lost
    impulse.  Against 359 recorded pulses of two bar systems, each solved
    on one Johnson-Cook specimen at the recorded plateau, rise and fall,
    this shape gives the peak strain 1 % high (median; 90 % of the pulses
    within 7 %).

    The instance is callable: ``pulse(t)`` returns ε_i(t) (positive
    for compression).  Outside the pulse window returns 0.
    """

    v_striker: float
    L_striker: float
    bar_wave_speed: float
    rise_time: float = 30e-6
    fall_time: float | None = None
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
        # Clamp so the plateau cannot go negative: the transitions are
        # scaled down proportionally — log a warning so the condition
        # surfaces in test runs (otherwise a degenerate plateau looks
        # like a tuning issue rather than a config mistake).
        mean_transition = (self.rise_time + self.fall_time) / 2.0
        if mean_transition > self.T_pulse:
            scale = self.T_pulse / mean_transition
            orig_rise, orig_fall = self.rise_time, self.fall_time
            self.rise_time *= scale
            self.fall_time *= scale
            logger.warning(
                "StrikerPulse: mean transition (%.1f µs) > T_pulse (%.1f µs); "
                "scaling transitions by %.3f (rise %.1f→%.1f µs, "
                "fall %.1f→%.1f µs).  Plateau collapses toward zero.",
                mean_transition * 1e6, self.T_pulse * 1e6, scale,
                orig_rise * 1e6, self.rise_time * 1e6,
                orig_fall * 1e6, self.fall_time * 1e6,
            )
        self.T_plateau = self.T_pulse - (self.rise_time + self.fall_time) / 2.0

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

        ``t = 0`` is at the rise threshold; negative *t* is the early
        rise.  Returns ``0.0`` outside the pulse window.
        """
        # Map caller time to internal pulse time (rise starts at 0)
        t_int = t + self._t_offset
        if t_int < 0.0 or t_int > self._t_total:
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
        """Total pulse duration from ``t=0`` to end of fall, seconds."""
        return self._t_total - self._t_offset

    @property
    def _t_total(self) -> float:
        """Start of the rise to the end of the fall, seconds."""
        return self.rise_time + self.T_plateau + self.fall_time


@dataclass
class MeasuredPulse:
    """Measured incident pulse from experimental data.

    Provides the actual incident strain time series for post-test
    forward comparison.  The solver builds an interpolator over
    ``(time, strain)`` and queries it at every ODE evaluation time.

    Attributes
    ----------
    time : np.ndarray
        Sample times, seconds, shape ``(N,)``.  Must start at or
        before 0 in the solver's time convention.
    strain : np.ndarray
        Incident strain (dimensionless), shape ``(N,)``.  Sign is
        normalized inside the solver via ``np.abs`` — the
        positive-compressive convention is enforced regardless of
        the sign convention used in the experimental data.
    """

    time: np.ndarray     # (N,) seconds — must start at or before 0
    strain: np.ndarray   # (N,) incident strain (dimensionless)
