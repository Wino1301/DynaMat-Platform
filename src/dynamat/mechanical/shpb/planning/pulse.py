"""How far an incident pulse moves the bar's impact end: the gap of a tailored momentum trap.

Role
----
:func:`bar_end_travel` gives how far a pulse, planned or recorded, moves
the incident bar's impact end: the gap of a tailored momentum trap.  The
end moves at the particle velocity ``c eps(t)``, so by time ``t`` it has
moved ``u(t) = c * integral of eps``.  Over the whole pulse that is the
striker's momentum over the bar's impedance, ``share V L / c`` for a
striker of the bars' material and section, whatever a pulse shaper does
to the edges.

Ontology Terms
--------------
- ``dyn:hasMomentumTrapTailoredDistance`` — the gap between the cap and
  the incident momentum trap, set against the travel (read by
  :mod:`.history`)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.incident_pulse` — the plateau, rise
  and fall of a pulse, and the closed trap's share of it.
- :mod:`.history`, :mod:`.recorded` — the recorded shots.

Notes
-----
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

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid

from dynamat.mechanical.shpb.core.incident_pulse import EDGE_HIGH, measure_incident_pulse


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
    fall = int(np.flatnonzero(size >= EDGE_HIGH * pulse.strain)[-1])
    return BarEndTravel(to_fall=float(travel[fall]), whole=float(travel[-1]))
