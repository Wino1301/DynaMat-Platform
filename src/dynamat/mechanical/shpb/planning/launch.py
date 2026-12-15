"""Launch pressure to striker velocity, learned from the recorded shots.

Role
----
The gas gun gives the striker an energy proportional to the pressure above
the one that just moves it::

    V² = a (P − P0) / L

``L`` is the striker length, so one ``a`` holds for strikers of one
material and diameter (a *family*).  :func:`fit_launch` learns ``a`` and
``P0`` from recorded shots and returns a :class:`LaunchCurve` that goes
both ways.  :func:`typical_ramps` gives the pulse's rise and fall for a
pulse shaper from the same shots.

Ontology Terms
--------------
None.  :mod:`.history` reads the shots from the records.

Related Modules
---------------
- :mod:`.history` — builds the :class:`LaunchShot` list.
- :mod:`.shot` — uses the curve to turn a velocity into a pressure.

Notes
-----
**Why the last shots.**  The gun drifts: at one pressure the 18 in C350
striker is about 6 % slower from October 2026 on than before.  ``P0``
needs a wide pressure range, so it comes from the whole family; ``a``
follows the gun, so it comes from the striker's last :data:`RECENT_SHOTS`.
Predicting every recorded C350 session from the ones before it, the
velocity is within 1.9 % inside the recent pressure range and 2.1 %
outside it (medians of 211 and 19 shots); with ``P0`` from the striker's
own shots the latter is 5.5 %.  A striker without shots of its own is
predicted from its family within about 7 % (the 9 in C350 one: 4 % low).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

#: Shots of a striker that set its curve: its last, or the nearest to a date.
RECENT_SHOTS = 20
#: Fewest shots of a striker for a curve of its own.
MIN_STRIKER_SHOTS = 6
#: Fewest shots of a family for any curve.
MIN_FAMILY_SHOTS = 8
#: Fewest shots of the same striker and shaper for ramps of their own.
MIN_RAMP_SHOTS = 3
#: Median absolute deviation to standard deviation, normal distribution.
_MAD_TO_SIGMA = 1.4826
#: Relative velocity error at which a shot starts to count as an outlier.
_OUTLIER_SCALE = 0.01


@dataclass(frozen=True)
class LaunchShot:
    """One recorded shot, SI units.

    Attributes
    ----------
    test_id : str
        Local name of the test.
    date : str
        ISO test date; orders the shots.
    striker : str
        Striker bar URI.
    shaper : str or None
        Pulse shaper URI; ``None`` for a bare bar.
    pressure : float
        Launch pressure, Pa.
    striker_length : float
        Metres.
    velocity : float
        Striker velocity from the incident pulse, m/s.
    rise_time, fall_time : float
        Whole ramps of the incident pulse, seconds.
    """

    test_id: str
    date: str
    striker: str
    shaper: str | None
    pressure: float
    striker_length: float
    velocity: float
    rise_time: float
    fall_time: float


@dataclass(frozen=True)
class LaunchCurve:
    """Velocity of one striker against launch pressure.

    Attributes
    ----------
    scale : float
        ``a`` of ``V² = a (P − P0) / L``, m³/(s² Pa).
    offset : float
        ``P0``, Pa: the pressure that just moves the striker.
    striker_length : float
        Metres.
    spread : float
        Relative standard deviation of the velocity.
    pressure_range : tuple[float, float]
        Lowest and highest pressure of the shots behind ``scale``, Pa.
    n_shots : int
        Number of those shots.
    basis : {"striker", "family"}
        Whether they are the striker's own or, for a striker with too few,
        those of its family.
    """

    scale: float
    offset: float
    striker_length: float
    spread: float
    pressure_range: tuple[float, float]
    n_shots: int
    basis: Literal["striker", "family"]

    def velocity(self, pressure: float) -> float:
        """Return the striker velocity in m/s at *pressure* (Pa)."""
        return float(_velocity(
            self.scale, self.offset, pressure, self.striker_length))

    def pressure(self, velocity: float) -> float:
        """Return the launch pressure in Pa that gives *velocity* (m/s)."""
        return self.offset + velocity ** 2 * self.striker_length / self.scale

    def covers(self, pressure: float) -> bool:
        """Whether *pressure* lies in the recorded range."""
        low, high = self.pressure_range
        return low <= pressure <= high


@dataclass(frozen=True)
class PulseRamps:
    """Rise and fall of a planned incident pulse, whole ramps in seconds.

    ``n_shots`` is the number of recorded shots behind them, 0 for values
    the user typed.
    """

    rise_time: float
    fall_time: float
    n_shots: int = 0


def _velocity(scale, offset, pressure, length):
    return np.sqrt(np.maximum(scale * (pressure - offset), 0.0) / length)


class _Columns:
    """The numeric columns of a list of shots."""

    def __init__(self, shots: Sequence[LaunchShot]) -> None:
        self.pressure = np.array([s.pressure for s in shots])
        self.length = np.array([s.striker_length for s in shots])
        self.velocity = np.array([s.velocity for s in shots])

    def scales(self, offset: float) -> np.ndarray:
        """Each shot's own ``a`` at *offset*."""
        return self.velocity ** 2 * self.length / (self.pressure - offset)

    def errors(self, scale: float, offset: float) -> np.ndarray:
        """Relative velocity error of a curve at each shot."""
        return _velocity(
            scale, offset, self.pressure, self.length) / self.velocity - 1.0


def _fit_family(shots: Sequence[LaunchShot]) -> tuple[float, float]:
    """Robust ``(a, P0)`` over every shot of a family."""
    columns = _Columns(shots)
    lowest = columns.pressure.min()
    start = float(np.median(columns.scales(0.0)))
    # Solved in units of the start values, so both unknowns are of order 1.
    fit = least_squares(
        lambda q: columns.errors(q[0] * start, q[1] * lowest) / _OUTLIER_SCALE,
        [1.0, 0.1], bounds=([0.0, 0.0], [np.inf, 0.95]), loss="soft_l1",
    )
    return float(fit.x[0]) * start, float(fit.x[1]) * lowest


def _sigma(errors: np.ndarray) -> float:
    """Robust standard deviation about zero: a bias counts as spread."""
    return _MAD_TO_SIGMA * float(np.median(np.abs(errors)))


def _unseen_striker_spread(shots: Sequence[LaunchShot]) -> float:
    """Velocity error when each striker is predicted from the others."""
    errors = []
    for striker in {s.striker for s in shots}:
        others = [s for s in shots if s.striker != striker]
        if len(others) < MIN_FAMILY_SHOTS:
            continue
        held_out = _Columns([s for s in shots if s.striker == striker])
        errors.append(held_out.errors(*_fit_family(others)))
    return _sigma(np.concatenate(errors)) if errors else 0.0


def _nearest(shots: Sequence[LaunchShot], on: str | None) -> list[LaunchShot]:
    """The :data:`RECENT_SHOTS` last of *shots*, or the nearest to a date."""
    ordered = sorted(shots, key=lambda s: (s.date, s.test_id))
    if on is not None:
        day = date.fromisoformat(on[:10])
        dated = [s for s in ordered if s.date]
        ordered = sorted(
            dated, reverse=True,
            key=lambda s: abs((date.fromisoformat(s.date[:10]) - day).days))
    return ordered[-RECENT_SHOTS:]


def fit_launch(
    family: Sequence[LaunchShot], striker: str, striker_length: float,
    on: str | None = None,
) -> LaunchCurve | None:
    """Learn a striker's launch curve from the recorded shots.

    Parameters
    ----------
    family : Sequence[LaunchShot]
        Every recorded shot with a striker of the same material and
        diameter, the striker's own included, in any order.
    striker : str
        Striker bar URI.
    striker_length : float
        Its length in metres (a new striker has no shot to read it from).
    on : str or None, optional
        ISO date: use the striker's shots nearest to it instead of its
        last ones.  For comparing a recorded test with its prediction, on
        the gun as it was then; leave that test out of *family*.

    Returns
    -------
    LaunchCurve or None
        ``None`` when the family has fewer than :data:`MIN_FAMILY_SHOTS`.
    """
    if len(family) < MIN_FAMILY_SHOTS:
        return None
    scale, offset = _fit_family(family)
    own = [s for s in family if s.striker == striker]
    if len(own) >= MIN_STRIKER_SHOTS:
        used, basis = _nearest(own, on), "striker"
        columns = _Columns(used)
        scale = float(np.median(columns.scales(offset)))
        spread = _sigma(columns.errors(scale, offset))
    else:
        used, basis = list(family), "family"
        spread = max(_sigma(_Columns(used).errors(scale, offset)),
                     _unseen_striker_spread(family))
    pressures = [s.pressure for s in used]
    return LaunchCurve(
        scale=scale, offset=offset, striker_length=striker_length,
        spread=spread, pressure_range=(min(pressures), max(pressures)),
        n_shots=len(used), basis=basis,
    )


def typical_ramps(
    family: Sequence[LaunchShot], striker: str, shaper: str | None,
    on: str | None = None,
) -> PulseRamps | None:
    """Median rise and fall of the recorded pulses with a pulse shaper.

    From the striker's last shots with that shaper, or from the family's
    when it has fewer than :data:`MIN_RAMP_SHOTS`.

    Parameters
    ----------
    family : Sequence[LaunchShot]
        Every recorded shot of the striker's family.
    striker : str
        Striker bar URI.
    shaper : str or None
        Pulse shaper URI; ``None`` for a bare bar.
    on : str or None, optional
        ISO date: see :func:`fit_launch`.

    Returns
    -------
    PulseRamps or None
        ``None`` when no shot used that shaper: the user enters the ramps.
    """
    shaped = [s for s in family if s.shaper == shaper]
    own = [s for s in shaped if s.striker == striker]
    used = _nearest(own if len(own) >= MIN_RAMP_SHOTS else shaped, on)
    if not used:
        return None
    return PulseRamps(
        rise_time=float(np.median([s.rise_time for s in used])),
        fall_time=float(np.median([s.fall_time for s in used])),
        n_shots=len(used),
    )
