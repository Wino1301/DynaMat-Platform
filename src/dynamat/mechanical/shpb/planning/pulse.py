"""The incident pulse: its plateau, rise and fall, and the momentum trap.

Role
----
Reduces a recorded incident pulse to the three numbers a planned pulse
needs.  The plateau strain also gives the striker velocity, for a striker
of the bars' material and section::

    plateau = share * V / (2 c)

``share`` is 1, or :data:`CLOSED_TRAP_SHARE` when the momentum trap is in
contact at impact (:func:`trap_share`).  This module is the one place the
planner takes a velocity from a signal.

:func:`bar_end_travel` gives how far a pulse, planned or recorded, moves
the incident bar's impact end: the gap of a tailored momentum trap.  The
end moves at the particle velocity ``c eps(t)``, so by time ``t`` it has
moved ``u(t) = c * integral of eps``.  Over the whole pulse that is the
striker's momentum over the bar's impedance, ``share V L / c`` for a
striker of the bars' material and section, whatever a pulse shaper does
to the edges.

Ontology Terms
--------------
- ``dyn:MomentumTrap_Full`` — the trap state that takes part of the load
- ``dyn:hasMomentumTrapTailoredDistance`` — the gap between the cap and
  the incident momentum trap, set against the travel (read by
  :mod:`.history`)

Related Modules
---------------
- :mod:`.history` — measures the pulse of every recorded shot.
- :mod:`dynamat.models.calibration.pinn.forward.inputs` — ``StrikerPulse``,
  the planned pulse the ramps go into.

Notes
-----
The velocity comes from the pulse and not from ``dyn:hasStrikerVelocity``:
the laser reading depends on the gate's distance from the bar end, which
the early records do not hold.

**The closed trap.**  With no gap the striker drives the bar and the trap
together.  For a trap of the bar's impedance the interface then moves at
``V / 3`` instead of ``V / 2``, so the bar gets two thirds of the usual
pulse.  The C350 records agree.  On the 12 in striker ``V² L / (P - P0)``
from the plateau (psi, m, s) is 7.0-7.6 with a gap and 3.4-3.5 with the
trap closed, where ``7.2 * (2/3)²`` is 3.2; the 14 shots of the 9 in
striker, all closed, read 2.9-3.4.  Three of the 20 records marked closed
do not follow (elastic tests of 2026-04-11, -13 and -16).

**The tailored gap** closes once the impact end has moved by the gap; from
then on the trap takes part of the load, as the closed trap does from the
start.  A gap up to the whole pulse's travel closes during the pulse; a
wider one does not close at all.  The lab sets the gap so that the trap
closes as the pulse starts to fall, where it last stands at 85 % of its
plateau (the level that times the fall).  Over the 235 recorded tests with
a gap on record (2026-12-10), the gap is 1.03 times the recorded travel up
to there (median; middle half 1.00 to 1.09) and 0.94 times the whole
travel (0.89 to 0.98), six whose gap is far off left out.  One in five
gaps is a little wider than the whole recorded travel, so the travel
measured on a record is not exact enough to tell whether its trap closed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from dynamat.ontology.core.namespace_manager import NamespaceManager

#: Local name of the momentum trap individual with no gap.
_CLOSED_TRAP = "MomentumTrap_Full"
#: Share of the pulse the bar gets when an equal trap is in contact.
CLOSED_TRAP_SHARE = 2.0 / 3.0

#: Plateau fractions between which an edge is timed (as ``dyn:hasPulseRiseTime``).
_EDGE_LOW, _EDGE_HIGH = 0.10, 0.85

#: Share of a whole cosine ramp that lies between those two fractions.
_EDGE_SHARE = (
    math.acos(1 - 2 * _EDGE_HIGH) - math.acos(1 - 2 * _EDGE_LOW)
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
    above = np.flatnonzero(level[start:] >= _EDGE_HIGH)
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
    if not (level[wide[0]:] >= _EDGE_HIGH).any():
        return None
    return IncidentPulse(
        strain=plateau,
        rise_time=_edge_time(time, level, int(wide[0])),
        fall_time=_edge_time(
            time[::-1], level[::-1], level.size - 1 - int(wide[-1])),
    )


@dataclass(frozen=True)
class BarEndTravel:
    """How far a pulse moves the incident bar's impact end, metres.

    Attributes
    ----------
    to_fall : float
        Up to the start of the pulse's fall: the gap that closes a tailored
        momentum trap as the pulse starts to fall.
    whole : float
        Over the whole pulse: the widest gap that still closes.
    """

    to_fall: float
    whole: float


def bar_end_travel(
    time: np.ndarray, strain: np.ndarray, wave_speed: float,
) -> BarEndTravel | None:
    """Return how far an incident pulse moves the bar's impact end.

    Parameters
    ----------
    time : numpy.ndarray
        Sample times, seconds, over the whole pulse.
    strain : numpy.ndarray
        Incident strain, either sign.
    wave_speed : float
        Bar wave speed, m/s.

    Returns
    -------
    BarEndTravel or None
        ``None`` when the samples hold no pulse
        (:func:`measure_incident_pulse`).

    Examples
    --------
    >>> t = np.linspace(0.0, 100e-6, 1001)
    >>> travel = bar_end_travel(t, np.where((t > 2e-5) & (t < 8e-5), 2e-3, 0.0), 5000.0)
    >>> round(travel.whole * 1e3, 2)       # 10 m/s for 60 µs
    0.6
    """
    time = np.asarray(time, dtype=float)
    size = np.abs(np.asarray(strain, dtype=float))
    valid = np.isfinite(time) & np.isfinite(size)
    time, size = time[valid], size[valid]
    pulse = measure_incident_pulse(time, size)
    if pulse is None:
        return None
    travel = wave_speed * cumulative_trapezoid(size, time, initial=0.0)
    fall = int(np.flatnonzero(size >= _EDGE_HIGH * pulse.strain)[-1])
    return BarEndTravel(to_fall=float(travel[fall]), whole=float(travel[-1]))
