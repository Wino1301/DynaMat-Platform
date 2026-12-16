"""What a recorded incident pulse says about the shot: its plateau, its edges and the striker's velocity.

Role
----
:func:`measure_incident_pulse` reads the plateau strain and the ramps of an
incident pulse; :func:`striker_velocity` turns the plateau into the velocity
the striker hit the bar with.  The record writer states that velocity on
every analysed test and the shot planner learns its launch curves from it,
so the two always agree.

Ontology Terms
--------------
- ``dyn:hasStrikerVelocity`` — the pulse gives its ``dyn:DeterminedValue``;
  the laser gate's reading is the ``dyn:MeasuredValue`` beside it
- ``dyn:MomentumTrap_Full`` — the trap state that takes part of the load

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.record_writer` — states the velocity in
  the test record.
- :mod:`dynamat.mechanical.shpb.planning` — launch history, recorded shots.
- :mod:`.pulse_characteristics` — the reverse: the pulse a velocity should
  give, from the striker and bar.

Notes
-----
**Why the pulse and not the gate.**  The laser gate reads the striker some
distance before it reaches the bar, and the striker may still be
accelerating there.  The plateau is what the bar received.

**The closed trap.**  With no gap the striker drives the bar and the trap
together.  For a trap of the bar's impedance the interface then moves at
``V / 3`` instead of ``V / 2``, so the bar gets two thirds of the usual
pulse.  The C350 records agree.  On the 12 in striker ``V² L / (P - P0)``
from the plateau (psi, m, s) is 7.0-7.6 with a gap and 3.4-3.5 with the
trap closed, where ``7.2 * (2/3)²`` is 3.2; the 14 shots of the 9 in
striker, all closed, read 2.9-3.4.  Three of the 20 records marked closed
do not follow (elastic tests of 2026-04-11, -13 and -16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dynamat.ontology.core.namespace_manager import NamespaceManager

#: Local name of the momentum trap individual with no gap.
_CLOSED_TRAP = "MomentumTrap_Full"
#: Share of the pulse the bar gets when an equal trap is in contact.
CLOSED_TRAP_SHARE = 2.0 / 3.0

#: Plateau fractions between which an edge is timed (as ``dyn:hasPulseRiseTime``).
_EDGE_LOW, EDGE_HIGH = 0.10, 0.85

#: Share of a whole cosine ramp that lies between those two fractions.
_EDGE_SHARE = (
    math.acos(1 - 2 * EDGE_HIGH) - math.acos(1 - 2 * _EDGE_LOW)
) / math.pi


def trap_closed(trap: str | None) -> bool:
    """Return whether *trap* is in contact at impact, with no gap.

    Parameters
    ----------
    trap : str or None
        ``dyn:MomentumTrap`` URI, full or prefixed; ``None`` without one.
    """
    return bool(trap) and NamespaceManager.extract_local_name(trap) == _CLOSED_TRAP


def trap_share(trap: str | None) -> float:
    """Return the share of the striker's pulse that enters the bar.

    Parameters
    ----------
    trap : str or None
        ``dyn:MomentumTrap`` URI, full or prefixed; ``None`` without one.
    """
    return CLOSED_TRAP_SHARE if trap_closed(trap) else 1.0


@dataclass(frozen=True)
class IncidentPulse:
    """Plateau and ramps of one recorded incident pulse.

    Attributes
    ----------
    strain : float
        Plateau strain, positive.
    rise_time, fall_time : float
        Whole (0 to 100 %) cosine ramps that match the pulse's edges
        between 10 % and 85 % of the plateau, seconds.
    """

    strain: float
    rise_time: float
    fall_time: float


def _edge_time(time: np.ndarray, level: np.ndarray, start: int) -> float:
    """Whole-ramp time of the edge that crosses half height at *start*.

    *level* is the strain over the plateau, ordered so the edge rises.
    """
    below = np.flatnonzero(level[:start] < _EDGE_LOW)
    above = np.flatnonzero(level[start:] >= EDGE_HIGH)
    first = int(below[-1]) + 1 if below.size else 0
    last = start + int(above[0])
    return abs(float(time[last] - time[first])) / _EDGE_SHARE


def measure_incident_pulse(
    time: np.ndarray, strain: np.ndarray,
) -> IncidentPulse | None:
    """Measure the plateau, rise and fall of a recorded incident pulse.

    The plateau is the median strain over the middle half of the pulse's
    width at half height, so neither the overshoot of an unshaped pulse
    nor its ramps weigh on it.

    Parameters
    ----------
    time : numpy.ndarray
        Sample times, seconds.
    strain : numpy.ndarray
        Incident strain, either sign.

    Returns
    -------
    IncidentPulse or None
        ``None`` when the samples hold no pulse.

    Examples
    --------
    >>> t = np.linspace(0.0, 100e-6, 1001)
    >>> pulse = measure_incident_pulse(t, np.where((t > 2e-5) & (t < 8e-5), -2e-3, 0.0))
    >>> pulse.strain
    0.002
    """
    time = np.asarray(time, dtype=float)
    size = np.abs(np.asarray(strain, dtype=float))
    valid = np.isfinite(time) & np.isfinite(size)
    time, size = time[valid], size[valid]
    if size.size == 0 or size.max() <= 0.0:
        return None
    wide = np.flatnonzero(size >= 0.5 * size.max())
    begin, end = time[wide[0]], time[wide[-1]]
    quarter = 0.25 * (end - begin)
    middle = (time >= begin + quarter) & (time <= end - quarter)
    plateau = float(np.median(size[middle])) if middle.any() else 0.0
    if plateau <= 0.0:
        return None

    level = size / plateau
    wide = np.flatnonzero(level >= 0.5)
    if not (level[wide[0]:] >= EDGE_HIGH).any():
        return None
    return IncidentPulse(
        strain=plateau,
        rise_time=_edge_time(time, level, int(wide[0])),
        fall_time=_edge_time(
            time[::-1], level[::-1], level.size - 1 - int(wide[-1])),
    )


def striker_velocity(strain: float, wave_speed: float, share: float = 1.0) -> float:
    """Return the striker velocity that gives a plateau *strain*, m/s.

    ``V = 2 c strain / share``, for a striker of the bar's impedance (same
    material and diameter): the interface moves at half the striker's
    velocity, and that is the bar's particle velocity ``c strain``.

    Parameters
    ----------
    strain : float
        Plateau strain of the incident pulse, positive.
    wave_speed : float
        Incident bar wave speed, m/s.
    share : float, default 1.0
        Share of the pulse the bar gets (:func:`trap_share`).

    Examples
    --------
    >>> striker_velocity(2e-3, 5000.0)
    20.0
    """
    return 2.0 * wave_speed * strain / share
