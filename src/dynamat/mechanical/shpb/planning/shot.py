"""Plan an SHPB shot from whichever quantity the user starts with.

Role
----
:func:`plan_shot` answers the planning questions with one call.  Give it
the bars, striker, specimen and material (:class:`ShotSetup`) and one
target, and it returns the whole :class:`Shot`::

    pressure  <->  velocity  <->  incident stress  <->  applied stress
    (launch curve)    |    \\
                      |     solve -> strain, strain rate, specimen stress
                  trap gap

Pressure, velocity, the two stresses and the trap gap convert in closed
form.  A strain target is the solve run backwards: the velocity is
searched until the predicted peak strain meets it.

The **trap gap** is how far the planned pulse moves the incident bar's
impact end before it starts to fall (:func:`.pulse.bar_end_travel`): the
gap of a tailored momentum trap that closes as the pulse starts to fall.
The pulse's shape does not depend on the velocity, so the gap grows in
proportion to it.

Three stresses are kept apart:

- **incident stress** ``rho c V / 2`` — the amplitude of the pulse in the
  incident bar (``dyn:hasPulseStressAmplitude``); two thirds of it when
  the momentum trap is closed at impact (:func:`~dynamat.mechanical.shpb.core.incident_pulse.trap_share`);
- **applied stress** ``incident * A_bar / A_specimen`` — the same force on
  the specimen's original area, what the pulse could apply to it;
- **specimen stress** — the predicted flow stress, in :attr:`Shot.response`.

**A card is asked only what it was trained on** (2026-12-27).  When the
flow stress is a calibration run's (its card, or the network behind it),
:attr:`ShotSetup.ranges` holds the ranges the card applies over, and a
plan whose predicted strain, strain rate or T* leaves them over the
loading window says so among its warnings (:func:`history_warnings`).  The
window is the one the calibration loader trains on; the tolerance is the
one of :mod:`dynamat.models.calibration.io.applicability`.

Ontology Terms
--------------
None.  :mod:`.catalog` reads the inputs.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.forward.solver` — ``shpb_predict``.
- :mod:`.launch` — :class:`LaunchCurve`, :class:`PulseRamps`.
- :mod:`dynamat.mechanical.shpb.core.pulse_characteristics` — the same
  ``V / 2c`` and ``rho c V / 2`` for a recorded test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from scipy.optimize import brentq

from dynamat.models.calibration.pinn.forward.inputs import (
    BarConfig, MaterialProperties, SpecimenGeometry, StrikerPulse,
)
from dynamat.models.calibration.io.applicability import (
    ApplicabilityRanges, check_history,
)
from dynamat.models.calibration.pinn.forward.solver import (
    SHPBPredictionResult, shpb_predict,
)
from dynamat.models.constitutive import StressSource

from .launch import LaunchCurve, PulseRamps
from .pulse import BarEndTravel, bar_end_travel

#: What a plan can start from.  SI units; ``strain`` is true strain.
Target = Literal[
    "pressure", "velocity", "incident_stress", "applied_stress", "strain",
    "trap_gap",
]

#: Highest striker velocity a strain target is searched to, m/s.
MAX_VELOCITY = 100.0
#: Tolerance of the velocity found for a strain target, m/s.
_VELOCITY_XTOL = 0.01
#: Share of the peak strain rate above which the specimen counts as flowing.
_FLOWING_SHARE = 0.1
#: Samples of a planned pulse its bar-end travel is integrated over.
_TRAVEL_SAMPLES = 4001


def flowing(strain_rate: np.ndarray) -> np.ndarray:
    """Mask of the samples at which a specimen flows."""
    return strain_rate >= _FLOWING_SHARE * strain_rate.max()


def mean_flow_rate(strain_rate: np.ndarray) -> float:
    """Mean of *strain_rate* while the specimen flows."""
    return float(strain_rate[flowing(strain_rate)].mean())


def history_warnings(
    ranges: ApplicabilityRanges | None,
    time: np.ndarray,
    stress: np.ndarray,
    strain: np.ndarray,
    strain_rate: np.ndarray,
    tstar: np.ndarray | None,
) -> tuple[str, ...]:
    """Where a specimen history leaves a card's ranges, as sentences for the user.

    Checked over the loading window the calibration loader would train on
    (:meth:`~dynamat.ontology.query.calibration_experiment_loader.CalibrationExperimentLoader.loading_window_mask`)
    while the specimen flows (:func:`flowing`), with the tolerance of
    :func:`~dynamat.models.calibration.io.applicability.check_history`.
    The loader's window starts at ``t = 0``, which for a planned pulse is
    the foot of its rise; a recorded test's starts later, where its
    operator set ``t = 0`` and, on most cards, where the specimen reaches
    equilibrium.  Without the flowing mask every planned shot warned of
    the rates it passes on the way up (a 25 m/s SS316 shot at a mean
    1600 /s: 3 /s on 7 % of the window).

    Parameters
    ----------
    ranges : ApplicabilityRanges or None
        The card's ranges; ``None`` or empty checks nothing.
    time : numpy.ndarray
        Seconds.
    stress : numpy.ndarray
        Specimen stress, any unit (it only places the window).
    strain, strain_rate : numpy.ndarray
        True strain and true strain rate, 1/s.
    tstar : numpy.ndarray or None
        T*; ``None`` leaves it unchecked.
    """
    if not ranges:
        return ()
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationExperimentLoader,
    )
    window = CalibrationExperimentLoader.loading_window_mask(stress, time)
    window &= flowing(np.abs(np.asarray(strain_rate, dtype=np.float64)))
    return tuple(str(w) for w in check_history(
        ranges, strain=strain, strain_rate=strain_rate, tstar=tstar, window=window))


@dataclass(frozen=True)
class ShotSetup:
    """Everything about a shot except how hard it is fired.

    Attributes
    ----------
    bar : BarConfig
        Incident and transmission bar.
    striker_length : float
        Metres.  The striker is of the bars' material and section.
    specimen : SpecimenGeometry
        Original height and area.
    material : MaterialProperties
        Specimen material.
    source : StressSource
        Its flow stress: a card, a network, any later model.
    ramps : PulseRamps
        Rise and fall of the incident pulse.
    launch : LaunchCurve or None
        Pressure to velocity; ``None`` when the gun has no record for this
        kind of striker, which leaves pressures unknown.
    bar_yield : float or None
        Yield strength of the bars, Pa; ``None`` skips that warning.
    pulse_share : float
        Share of the striker's pulse that enters the bar, from
        :func:`~dynamat.mechanical.shpb.core.incident_pulse.trap_share`.
    ranges : ApplicabilityRanges or None
        The ranges the card behind *source* applies over
        (:attr:`CalibrationRunSummary.applicability`); ``None`` for a
        source without a card, which checks nothing.
    """

    bar: BarConfig
    striker_length: float
    specimen: SpecimenGeometry
    material: MaterialProperties
    source: StressSource
    ramps: PulseRamps
    launch: LaunchCurve | None = None
    bar_yield: float | None = None
    pulse_share: float = 1.0
    ranges: ApplicabilityRanges | None = None

    @property
    def impedance(self) -> float:
        """Incident stress per striker velocity, Pa s/m."""
        return 0.5 * self.pulse_share * self.bar.density * self.bar.wave_speed

    @property
    def area_ratio(self) -> float:
        """Bar area over original specimen area."""
        return self.bar.area / self.specimen.area

    def pulse(self, velocity: float) -> StrikerPulse:
        """Return the planned incident pulse at *velocity* (m/s)."""
        return StrikerPulse(
            v_striker=self.pulse_share * velocity,
            L_striker=self.striker_length,
            bar_wave_speed=self.bar.wave_speed,
            rise_time=self.ramps.rise_time, fall_time=self.ramps.fall_time,
        )

    def travel(self, velocity: float) -> BarEndTravel:
        """Return how far the planned pulse at *velocity* moves the bar end."""
        pulse = self.pulse(velocity)
        # From before the rise starts: t = 0 is a little way up it.
        time = np.linspace(-pulse.rise_time, pulse.duration, _TRAVEL_SAMPLES)
        travel = bar_end_travel(
            time, np.array([pulse(t) for t in time]), self.bar.wave_speed)
        assert travel is not None, "a planned pulse always has a plateau"
        return travel

    def respond(self, velocity: float, n_eval: int = 1000) -> SHPBPredictionResult:
        """Return the predicted response at *velocity* (m/s)."""
        return shpb_predict(
            self.source, self.bar, self.specimen, self.material,
            striker_pulse=self.pulse(velocity), n_eval=n_eval,
        )


@dataclass(frozen=True)
class Shot:
    """A planned shot, SI units.

    Attributes
    ----------
    velocity : float
        Striker velocity, m/s.
    pressure : float or None
        Launch pressure, Pa; ``None`` without a launch curve.
    incident_stress, applied_stress : float
        Pa; see the module docstring.
    response : SHPBPredictionResult
        Predicted specimen response and bar pulses (its ``stress`` is in
        MPa).
    travel : BarEndTravel
        How far the pulse moves the incident bar's impact end, m.
    warnings : tuple[str, ...]
        What makes the plan doubtful, as sentences for the user.
    trap_gap : float or None
        The momentum trap gap the plan started from, m; ``None`` when it
        started from another quantity.
    """

    velocity: float
    pressure: float | None
    incident_stress: float
    applied_stress: float
    response: SHPBPredictionResult
    travel: BarEndTravel
    warnings: tuple[str, ...] = ()
    trap_gap: float | None = None

    @property
    def peak_strain(self) -> float:
        """Predicted peak true strain."""
        return float(self.response.strain.max())

    @property
    def peak_stress(self) -> float:
        """Predicted peak true stress of the specimen, MPa."""
        return float(self.response.stress.max())

    @property
    def strain_rate(self) -> float:
        """Mean true strain rate while the specimen flows, 1/s."""
        return mean_flow_rate(self.response.strain_rate)


def _velocity_for_strain(setup: ShotSetup, strain: float) -> float:
    """The striker velocity whose predicted peak true strain is *strain*."""
    def excess(velocity: float) -> float:
        return float(setup.respond(velocity, n_eval=50).strain.max()) - strain

    # A specimen without strength closes by share * V * 2L/c: less cannot do.
    low = (
        setup.specimen.height * -np.expm1(-strain) * setup.bar.wave_speed
        / (2.0 * setup.striker_length * setup.pulse_share)
    )
    high = 2.0 * low
    while high < MAX_VELOCITY and excess(high) < 0.0:
        low, high = high, 2.0 * high
    high = min(high, MAX_VELOCITY)
    if low >= high or excess(high) < 0.0:
        raise ValueError(
            f"no striker velocity up to {MAX_VELOCITY:g} m/s reaches a true "
            f"strain of {strain:g}"
        )
    return float(brentq(excess, low, high, xtol=_VELOCITY_XTOL))


def _warnings(
    setup: ShotSetup, pressure: float | None, incident_stress: float,
    response: SHPBPredictionResult,
) -> tuple[str, ...]:
    """What makes this plan doubtful."""
    found = []
    launch = setup.launch
    if launch is None:
        found.append(
            "No launch record for this kind of striker: the pressure is unknown.")
    else:
        if launch.basis == "family":
            found.append(
                "This striker has too few shots of its own: the pressure comes "
                "from strikers of the same material and diameter.")
        if not launch.covers(pressure):
            found.append("The pressure is outside the recorded range.")
    duration = 2.0 * setup.striker_length / setup.bar.wave_speed
    if setup.ramps.rise_time + setup.ramps.fall_time > 2.0 * duration:
        found.append(
            "The rise and fall times are too long for this striker's pulse: "
            "they were shortened to fit it.")
    if setup.bar_yield is not None and incident_stress > setup.bar_yield:
        found.append("The incident stress is above the bars' yield strength.")
    strain = float(response.strain.max())
    if setup.specimen.area * np.exp(strain) > setup.bar.area:
        found.append("The specimen grows wider than the bars.")
    modulus = setup.material.elastic_modulus
    if modulus is not None and response.stress.max() >= 0.99 * modulus * strain:
        found.append("The specimen stays elastic.")
    found.extend(history_warnings(
        setup.ranges, response.time, response.stress, response.strain,
        response.strain_rate, response.T_star))
    return tuple(found)


def plan_shot(
    setup: ShotSetup, target: Target, value: float, n_eval: int = 1000,
) -> Shot:
    """Work out a whole shot from one of its quantities.

    Parameters
    ----------
    setup : ShotSetup
        Bars, striker, specimen, material and launch curve.
    target : Target
        Which quantity *value* is.
    value : float
        In SI units (Pa, m/s, m); ``"strain"`` is the peak true strain.
    n_eval : int, default 1000
        Samples of the returned response.

    Returns
    -------
    Shot
        All the other quantities and the predicted response.

    Raises
    ------
    ValueError
        If the target is unknown or not positive, a pressure is given
        without a launch curve or is too low to move the striker, or no
        velocity up to :data:`MAX_VELOCITY` reaches the strain.
    """
    if target not in get_args(Target):
        raise ValueError(f"unknown target {target!r}; one of {get_args(Target)}")
    if not value > 0.0:
        raise ValueError(f"{target} must be positive, got {value}")

    if target == "pressure":
        if setup.launch is None:
            raise ValueError(
                "no launch record for this kind of striker: start from a "
                "velocity, a stress or a strain")
        velocity = setup.launch.velocity(value)
        if velocity <= 0.0:
            raise ValueError("the pressure is too low to move the striker")
    elif target == "velocity":
        velocity = value
    elif target == "incident_stress":
        velocity = value / setup.impedance
    elif target == "applied_stress":
        velocity = value / (setup.impedance * setup.area_ratio)
    elif target == "trap_gap":
        velocity = value / setup.travel(1.0).to_fall
    else:
        velocity = _velocity_for_strain(setup, value)

    incident_stress = setup.impedance * velocity
    pressure = None if setup.launch is None else setup.launch.pressure(velocity)
    response = setup.respond(velocity, n_eval=n_eval)
    return Shot(
        velocity=velocity,
        pressure=pressure,
        incident_stress=incident_stress,
        applied_stress=incident_stress * setup.area_ratio,
        response=response,
        travel=setup.travel(velocity),
        warnings=_warnings(setup, pressure, incident_stress, response),
        trap_gap=value if target == "trap_gap" else None,
    )
