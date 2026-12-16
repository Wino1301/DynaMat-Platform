"""Pulse characteristics calculator for SHPB analysis.

Role
----
Computes theoretical pulse properties (duration, length, speed,
strain amplitude, stress amplitude, sample count) from striker
geometry and bar-material properties using the standard 1-D wave
relations (T = 2L/C, ε_i = V/2C, σ_i = ρCV/2).  Callers feed the
results into the wizard's pulse-detection page (``pulse_points`` →
``PulseDetector``) and into the test-equipment write-out (every
characteristic becomes a ``qudt:QuantityValue`` triple on the
``SHPBCompression`` instance).

Also provides :func:`segment_arrival`, a pulse's arrival measured on
its segment (the peak, walked back to 10 % of it), and
:func:`calculate_measured_wave_speed`, the bar wave speed from the
incident and transmitted segments' arrivals -- used on elastic
bar-on-bar runs to verify the catalog material's nominal value against
the actual gauge geometry.  Arrivals are read on the **segment**, not
on the window or the whole trace: a detected window can sit mid-pulse
(a pulse-shaper ramp ahead of it), and the whole trace holds later
waves (the transmitted bar's far-end reflection) that can carry its
peak (ruled 2026-10-23).

All inputs and outputs are in SI base units.  Callers are
responsible for converting to/from display units (e.g. via
:meth:`DomainQueries.convert_property_to_si`).  Uncertainty
propagation is internalised: callers pass absolute standard
uncertainties on the inputs, the calculator converts to relative
form once in the constructor, then propagates via standard RSS for
the products and quotients in the wave equations.

Pure analytical computation — no RDF / ontology coupling, no Qt,
no I/O.

Ontology Terms
--------------
The class outputs map onto these properties on the SHPB test
instance (written by :class:`InstanceWriter`, not this module):

- ``dyn:hasPulseDuration`` ← :attr:`PulseCharacteristicsResult.pulse_duration`
- ``dyn:hasPulseLength`` ← ``pulse_length``
- ``dyn:hasPulseSpeed`` ← ``pulse_speed`` (also used by
  :func:`calculate_measured_wave_speed`)
- ``dyn:hasPulseStrainAmplitude`` ← ``pulse_strain_amplitude``
- ``dyn:hasPulseStressAmplitude`` ← ``pulse_stress_amplitude``
- ``dyn:hasPulsePoints`` ← ``pulse_points``
- ``dyn:hasMeasuredWaveSpeed`` ← :func:`calculate_measured_wave_speed`
  (return value; stored on a ``dyn:isEchoUnusable`` bar's elastic tests)

Related Modules
---------------
- :mod:`dynamat.ontology.rules.calculation_engine` — primary
  consumer; backs the 5 derived pulse-calc methods on the wizard
  with this calculator.
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` — consumes
  ``pulse_points`` to size the matched-filter template.
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — final
  pipeline consumer; uses ``pulse_speed`` (= ``bar_wave_speed``)
  in the 1-wave / 3-wave relations.

References
----------
Gray, G. T. (2000). Classic Split-Hopkinson Pressure Bar Testing.
ASM Handbook, Vol. 8: Mechanical Testing and Evaluation.

Chen, W. W., & Song, B. (2011). Split Hopkinson (Kolsky) Bar: Design,
Testing and Applications. Springer.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PulseCharacteristicsResult:
    """Computed theoretical pulse characteristics (all SI units).

    All values are derived from striker geometry, bar material properties,
    and striker impact velocity.

    Attributes
    ----------
    pulse_duration : float
        Theoretical pulse duration in seconds (2L/C).
    pulse_length : float
        Physical length of the stress pulse in the bar (2L) in metres.
    pulse_speed : float
        Propagation speed of the stress pulse (bar wave speed C) in m/s.
    pulse_strain_amplitude : float
        Maximum strain amplitude of the incident pulse (V/2C), unitless.
    pulse_stress_amplitude : float
        Maximum stress amplitude of the incident pulse (ρCV/2) in Pa.
    pulse_points : int
        Expected pulse duration in samples (duration / dt).
    pulse_duration_unc : float or None
        Absolute standard uncertainty of pulse duration (s).
    pulse_length_unc : float or None
        Absolute standard uncertainty of pulse length (m).
    pulse_speed_unc : float or None
        Absolute standard uncertainty of pulse speed (m/s).
    pulse_strain_amplitude_unc : float or None
        Absolute standard uncertainty of strain amplitude (unitless).
    pulse_stress_amplitude_unc : float or None
        Absolute standard uncertainty of stress amplitude (Pa).
    """

    pulse_duration: float
    pulse_length: float
    pulse_speed: float
    pulse_strain_amplitude: float
    pulse_stress_amplitude: float
    pulse_points: int
    pulse_duration_unc: float | None = None
    pulse_length_unc: float | None = None
    pulse_speed_unc: float | None = None
    pulse_strain_amplitude_unc: float | None = None
    pulse_stress_amplitude_unc: float | None = None

    def to_dict(self) -> dict:
        """Convert to dictionary for state storage.

        Returns
        -------
        dict
            Keys match attribute names. Uncertainty keys are only included
            when non-None.
        """
        d = {
            'pulse_duration': self.pulse_duration,
            'pulse_length': self.pulse_length,
            'pulse_speed': self.pulse_speed,
            'pulse_strain_amplitude': self.pulse_strain_amplitude,
            'pulse_stress_amplitude': self.pulse_stress_amplitude,
            'pulse_points': self.pulse_points,
        }
        for key in (
            'pulse_duration_unc', 'pulse_length_unc', 'pulse_speed_unc',
            'pulse_strain_amplitude_unc', 'pulse_stress_amplitude_unc',
        ):
            val = getattr(self, key)
            if val is not None:
                d[key] = val
        return d


class PulseCharacteristics:
    """Calculate theoretical pulse properties from striker and bar parameters.

    The stress pulse generated by striker impact has predictable properties
    based on the striker geometry and bar material. These theoretical values
    are used to configure pulse detection (expected window size) and to
    characterize the test conditions.

    All inputs are in SI base units. Uncertainty propagation follows the
    same pattern as :class:`StressStrainCalculator`: absolute uncertainties
    are converted to relative in the constructor, then propagated via
    standard error propagation (quadrature sum of relative uncertainties
    for products/quotients).

    Parameters
    ----------
    striker_length : float
        Length of the striker bar in metres.
    bar_wave_speed : float
        Longitudinal wave speed in the bar material in m/s.
    bar_density : float
        Density of the bar material in kg/m³.
    striker_length_unc : float, optional
        Absolute standard uncertainty of striker length (m). Default 0.
    bar_wave_speed_unc : float, optional
        Absolute standard uncertainty of bar wave speed (m/s). Default 0.
    bar_density_unc : float, optional
        Absolute standard uncertainty of bar density (kg/m³). Default 0.

    Examples
    --------
    >>> calc = PulseCharacteristics(
    ...     striker_length=0.5,
    ...     bar_wave_speed=5000.0,
    ...     bar_density=8050.0,
    ... )
    >>> result = calc.calculate(striker_velocity=20.0, sampling_interval=1e-7)
    >>> print(f"Duration: {result.pulse_duration*1e6:.1f} us")
    Duration: 200.0 us
    >>> print(f"Points: {result.pulse_points}")
    Points: 2000
    """

    def __init__(
        self,
        striker_length: float,
        bar_wave_speed: float,
        bar_density: float,
        striker_length_unc: float = 0.0,
        bar_wave_speed_unc: float = 0.0,
        bar_density_unc: float = 0.0,
    ):
        if striker_length <= 0:
            raise ValueError(f"striker_length must be positive, got {striker_length}")
        if bar_wave_speed <= 0:
            raise ValueError(f"bar_wave_speed must be positive, got {bar_wave_speed}")
        if bar_density <= 0:
            raise ValueError(f"bar_density must be positive, got {bar_density}")

        self.striker_length = striker_length
        self.bar_wave_speed = bar_wave_speed
        self.bar_density = bar_density

        # Convert absolute uncertainties to relative (dimensionless).
        self._L_rel = striker_length_unc / striker_length if striker_length_unc > 0 else 0.0
        self._C_rel = bar_wave_speed_unc / bar_wave_speed if bar_wave_speed_unc > 0 else 0.0
        self._rho_rel = bar_density_unc / bar_density if bar_density_unc > 0 else 0.0

    def calculate(
        self,
        striker_velocity: float,
        sampling_interval: float,
        striker_velocity_unc: float = 0.0,
    ) -> PulseCharacteristicsResult:
        """Compute theoretical pulse characteristics.

        Parameters
        ----------
        striker_velocity : float
            Impact velocity of the striker bar in m/s.
        sampling_interval : float
            Time between consecutive data samples in seconds.
        striker_velocity_unc : float, optional
            Absolute standard uncertainty of striker velocity (m/s).
            Default 0.

        Returns
        -------
        PulseCharacteristicsResult
            Computed pulse properties with uncertainties.

        Raises
        ------
        ValueError
            If striker_velocity or sampling_interval are not positive.
        """
        if striker_velocity <= 0:
            raise ValueError(f"striker_velocity must be positive, got {striker_velocity}")
        if sampling_interval <= 0:
            raise ValueError(f"sampling_interval must be positive, got {sampling_interval}")

        L = self.striker_length
        C = self.bar_wave_speed
        rho = self.bar_density
        V = striker_velocity

        # --- Value computations (all SI) ---

        # Pulse duration: T = 2L / C  [s]
        pulse_duration = (2.0 * L) / C

        # Pulse spatial length: λ = 2L  [m]
        pulse_length = 2.0 * L

        # Pulse speed: C  [m/s]
        pulse_speed = C

        # Strain amplitude: ε_i = V / (2C)  [unitless]
        pulse_strain_amplitude = 0.5 * (V / C)

        # Stress amplitude: σ_i = ρ C V / 2  [Pa]
        pulse_stress_amplitude = 0.5 * rho * C * V

        # Pulse points: T / dt
        pulse_points = int(pulse_duration / sampling_interval)

        # --- Uncertainty propagation ---
        # Relative uncertainties from constructor
        L_rel = self._L_rel
        C_rel = self._C_rel
        rho_rel = self._rho_rel
        V_rel = striker_velocity_unc / V if striker_velocity_unc > 0 else 0.0

        has_unc = (L_rel > 0 or C_rel > 0 or rho_rel > 0 or V_rel > 0)

        if has_unc:
            # T = 2L/C  →  u(T)/T = sqrt( (u_L/L)² + (u_C/C)² )
            dur_unc = pulse_duration * math.sqrt(L_rel**2 + C_rel**2)

            # λ = 2L  →  u(λ)/λ = u_L/L
            len_unc = pulse_length * L_rel

            # speed = C  →  u(speed) = u_C
            spd_unc = pulse_speed * C_rel

            # ε = V/(2C)  →  u(ε)/ε = sqrt( (u_V/V)² + (u_C/C)² )
            strain_unc = pulse_strain_amplitude * math.sqrt(V_rel**2 + C_rel**2)

            # σ = ρCV/2  →  u(σ)/σ = sqrt( (u_ρ/ρ)² + (u_C/C)² + (u_V/V)² )
            stress_unc = pulse_stress_amplitude * math.sqrt(
                rho_rel**2 + C_rel**2 + V_rel**2
            )
        else:
            dur_unc = None
            len_unc = None
            spd_unc = None
            strain_unc = None
            stress_unc = None

        result = PulseCharacteristicsResult(
            pulse_duration=pulse_duration,
            pulse_length=pulse_length,
            pulse_speed=pulse_speed,
            pulse_strain_amplitude=pulse_strain_amplitude,
            pulse_stress_amplitude=pulse_stress_amplitude,
            pulse_points=pulse_points,
            pulse_duration_unc=dur_unc,
            pulse_length_unc=len_unc,
            pulse_speed_unc=spd_unc,
            pulse_strain_amplitude_unc=strain_unc,
            pulse_stress_amplitude_unc=stress_unc,
        )

        logger.info(
            f"Pulse characteristics: duration={pulse_duration*1e3:.4f} ms, "
            f"points={pulse_points}, stress_amp={pulse_stress_amplitude/1e6:.1f} MPa"
        )

        return result

    def __repr__(self) -> str:
        return (
            f"PulseCharacteristics(striker_length={self.striker_length}, "
            f"bar_wave_speed={self.bar_wave_speed}, "
            f"bar_density={self.bar_density})"
        )


# ── Experimental wave speed measurement ──────────────────────────────────────


class SegmentArrival(NamedTuple):
    """A pulse's arrival on its segment, as raw-trace sample indices.

    Attributes
    ----------
    front : int
        First sample at or above :data:`ARRIVAL_FRONT_FRACTION` of the
        peak, walking back from the peak.
    peak : int
        The segment's largest magnitude.
    width : int
        Samples between the :data:`ARRIVAL_WIDTH_FRACTION` crossings
        either side of the peak.
    """

    front: int
    peak: int
    width: int


#: Fraction of the segment's peak that marks a pulse's front.
ARRIVAL_FRONT_FRACTION: float = 0.10
#: Fraction of the segment's peak at which a pulse's width is taken.
ARRIVAL_WIDTH_FRACTION: float = 0.50


def segment_arrival(
    data: np.ndarray,
    raw_start: int,
    front_fraction: float = ARRIVAL_FRONT_FRACTION,
    width_fraction: float = ARRIVAL_WIDTH_FRACTION,
) -> SegmentArrival | None:
    """A pulse's front, peak and width, measured on its segment.

    The peak is the largest magnitude in the segment; the front walks
    back from it to the last sample below ``front_fraction`` of it.
    Indices are mapped to the raw trace through *raw_start*
    (:attr:`~dynamat.mechanical.shpb.core.pulse_windows.Segment.raw_start`),
    so two pulses' fronts subtract into a travel time.

    Parameters
    ----------
    data : np.ndarray
        The segment (:attr:`Segment.data`: centred, noise- and
        sign-masked, zero outside the widened window).
    raw_start : int
        Raw-trace index of ``data[0]``.
    front_fraction : float, optional
        Fraction of the peak marking the front (default 0.10).
    width_fraction : float, optional
        Fraction of the peak at which the width is taken (default 0.50).

    Returns
    -------
    SegmentArrival or None
        ``None`` for an empty or all-zero segment.
    """
    x = np.abs(np.asarray(data, dtype=float))
    if x.size == 0 or not np.any(x > 0):
        return None
    peak = int(np.argmax(x))

    def before(frac: float) -> int:
        below = np.flatnonzero(x[:peak + 1] < frac * x[peak])
        return int(below[-1]) + 1 if below.size else 0

    after = np.flatnonzero(x[peak:] < width_fraction * x[peak])
    half_back = peak + int(after[0]) if after.size else len(x)
    return SegmentArrival(front=int(raw_start) + before(front_fraction), peak=int(raw_start) + peak,
                          width=int(half_back - before(width_fraction)))


def calculate_measured_wave_speed(
    incident: np.ndarray,
    incident_raw_start: int,
    transmitted: np.ndarray,
    transmitted_raw_start: int,
    d_incident: float,
    d_transmitted: float,
    sampling_interval: float,
    d_incident_unc: float = 0.0,
    d_transmitted_unc: float = 0.0,
) -> tuple[float, float]:
    """Measure the bar wave speed from the segmented pulses' arrivals.

    ``(d_incident + d_transmitted) / (t_transmitted - t_incident)``, the
    arrivals from :func:`segment_arrival` on each pulse's segment (the
    peak walked back to 10 %), mapped to the raw trace by the segments'
    raw starts.  Acceptance check 2 of every elastic test, and the stored
    ``dyn:hasMeasuredWaveSpeed`` of one whose transmission bar's echo is
    unusable (``dyn:isEchoUnusable``); any other test stores the echo
    speed (:mod:`~dynamat.mechanical.shpb.core.bar_echo`).

    Parameters
    ----------
    incident, transmitted : np.ndarray
        The incident and transmitted segments
        (:attr:`~dynamat.mechanical.shpb.core.pulse_windows.Segment.data`).
    incident_raw_start, transmitted_raw_start : int
        Raw-trace index of each segment's first sample
        (:attr:`Segment.raw_start`).
    d_incident : float
        Distance from incident gauge to bar-bar interface (metres).
    d_transmitted : float
        Distance from transmitted gauge to bar-bar interface (metres).
    sampling_interval : float
        Time between consecutive samples (seconds).
    d_incident_unc : float, optional
        Standard uncertainty of incident gauge distance (metres).
    d_transmitted_unc : float, optional
        Standard uncertainty of transmitted gauge distance (metres).

    Returns
    -------
    tuple of (float, float)
        (wave_speed_m_s, uncertainty_m_s).

    Raises
    ------
    ValueError
        If a segment is empty, or if the computed travel time is
        non-positive.
    """
    arrival_i = segment_arrival(incident, incident_raw_start)
    arrival_t = segment_arrival(transmitted, transmitted_raw_start)
    if arrival_i is None or arrival_t is None:
        raise ValueError("An empty segment has no arrival")
    t1 = arrival_i.front * sampling_interval
    t2 = arrival_t.front * sampling_interval

    dt = t2 - t1
    if dt <= 0:
        raise ValueError(
            f"Non-positive travel time: t_incident={t1:.6e}, "
            f"t_transmitted={t2:.6e} (dt={dt:.6e})"
        )

    total_distance = d_incident + d_transmitted
    c = total_distance / dt

    # Uncertainty: u(c)/c = sqrt((u_d/d)^2 + (u_t/dt)^2)
    # u_d = sqrt(u_d_inc^2 + u_d_trs^2) for combined distance
    # u_t = sampling_interval (time quantisation is the dominant time error)
    d_unc = math.sqrt(d_incident_unc**2 + d_transmitted_unc**2)
    d_rel = d_unc / total_distance if total_distance > 0 and d_unc > 0 else 0.0
    t_rel = sampling_interval / dt if dt > 0 else 0.0

    c_unc = c * math.sqrt(d_rel**2 + t_rel**2)

    logger.info(
        f"Measured wave speed: {c:.1f} +/- {c_unc:.1f} m/s "
        f"(dt={dt*1e6:.1f} us, d={total_distance*1e3:.1f} mm)"
    )

    return c, c_unc
