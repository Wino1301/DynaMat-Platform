"""Compare recorded tests with their predictions.

Role
----
:func:`compare_test` predicts one recorded test up to four ways and puts
each next to the measurement:

- ``direct`` — the flow stress read at the measured strain, strain rate and
  temperature.  Tests the material law alone.
- ``constant_rate`` — the law integrated at the test's mean strain rate up
  to its peak strain.  No bars.
- ``measured_pulse`` — the whole experiment solved on the recorded incident
  pulse.  Adds the bars and the specimen's equilibrium.
- ``from_pressure`` — the same solved on the pulse planned from the launch
  pressure alone, with the test itself left out of the launch curve.  What
  the planner would have said.

Where the last one is off and the one before is not, the launch curve or
the pulse shape is to blame, not the material law.  Nothing is written.

Given the ranges of the card behind the flow stress, :func:`compare_test`
also says where the test itself leaves them (:attr:`Comparison.warnings`):
an error on a test the card was not trained for is not the card's.  The
check is the planner's (:func:`.shot.history_warnings`), on the measured
strain, strain rate and T*, T* from the file's adiabatic temperature rise
as the calibration loader reads it.

:func:`read_recorded_shot` gives a recorded test in the terms of a planned
:class:`.shot.Shot` (velocity, incident and applied stress, response, bar
pulses, bar-end travel), to set beside the plans, with the momentum trap
gap it was fired with.

Ontology Terms
--------------
See :mod:`.history` (test records) and :mod:`.specimens`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.forward.solver` — the solves.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` — trains on
  the same three columns.

Notes
-----
All strains, rates and stresses are true ones: ``true_strain_3w``,
``true_strain_rate_3w`` and ``true_stress_1w`` of the processed file, the
basis of every calibration.  A card calibrated on a test cannot be judged
by that test.

**A recorded shot is measured as the launch history measures it**: the
velocity is ``2 c eps / share`` from the plateau of the incident pulse
(:func:`~dynamat.mechanical.shpb.core.incident_pulse.measure_incident_pulse`), the incident stress
``rho c^2 eps``, the same as a plan's ``share rho c V / 2``, its bar-end
travel integrated as a plan's (:func:`.pulse.bar_end_travel`).  Its bar
pulses are turned positive-compressive, the solver's sign.

**A measurement ends at the operator's response end**
(``dyn:hasResponseEndIndex``, :attr:`.history.RecordedTest.response_end`):
the specimen's strain, rate and stress and the three bar pulses stop
there, so do the peaks, the errors and the ``measured_pulse`` solve.  The
incident pulse is the loading and is read whole for the velocity, the
bar-end travel and the ``measured_pulse`` input, as a specimen that fails
mid-pulse does not stop the striker.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, get_args

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from dynamat.mechanical.shpb.core.incident_pulse import (
    measure_incident_pulse, striker_velocity, trap_share,
)
from dynamat.models.calibration.io.applicability import ApplicabilityRanges
from dynamat.models.calibration.pinn._elastic import elastic_cap_array
from dynamat.models.calibration.pinn.forward.inputs import (
    BarConfig, MaterialProperties, MeasuredPulse, SpecimenGeometry,
)
from dynamat.models.calibration.pinn.forward.solver import (
    constitutive_predict, shpb_predict,
)
from dynamat.models.constitutive import StressSource

from .catalog import read_bar
from .history import LaunchHistory, RecordedTest
from .pulse import BarEndTravel, bar_end_travel
from .setup import prepare_setup
from .shot import Shot, flowing, history_warnings, mean_flow_rate, plan_shot
from .specimens import read_specimen

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

#: The ways a recorded test can be predicted, simplest first.
Method = Literal["direct", "constant_rate", "measured_pulse", "from_pressure"]
METHODS: tuple[Method, ...] = get_args(Method)

#: Methods that are given the measured strain, so have no error in it.
STRAIN_GIVEN: frozenset[Method] = frozenset({"direct", "constant_rate"})

_STRAIN, _RATE, _STRESS = "true_strain_3w", "true_strain_rate_3w", "true_stress_1w"
_REFLECTED, _TRANSMITTED = "reflected_windowed", "transmitted_windowed"
#: Lowest strain and strain rate (1/s) a flow stress is read at.
_STRAIN_FLOOR, _RATE_FLOOR = 1e-10, 1.0


class Response(Protocol):
    """What measurements and predictions have in common."""

    time: np.ndarray
    strain: np.ndarray
    strain_rate: np.ndarray
    stress: np.ndarray


@dataclass(frozen=True)
class Trajectory:
    """A specimen's history: seconds, true strain, 1/s, MPa.

    ``incident``, ``reflected`` and ``transmitted`` are the strain pulses on
    the bars, positive-compressive as the solver's (the incident one
    positive), or ``None`` when not read.
    """

    time: np.ndarray
    strain: np.ndarray
    strain_rate: np.ndarray
    stress: np.ndarray
    incident: np.ndarray | None = None
    reflected: np.ndarray | None = None
    transmitted: np.ndarray | None = None


@dataclass(frozen=True)
class Comparison:
    """One recorded test and its predictions.

    Attributes
    ----------
    test : RecordedTest
        The test.
    measured : Trajectory
        What was measured, from the start of loading to the response end.
    velocity : float or None
        Striker velocity from the recorded pulse, m/s.
    predictions : dict[Method, Response]
        The methods that ran.
    shot : Shot or None
        The plan behind ``from_pressure``.
    skipped : dict[Method, str]
        Why a requested method gave nothing, as sentences for the user.
    warnings : tuple[str, ...]
        Where the test leaves the ranges of the card behind the flow
        stress, as sentences for the user; empty without a card.
    """

    test: RecordedTest
    measured: Trajectory
    velocity: float | None = None
    predictions: dict[Method, Response] = field(default_factory=dict)
    shot: Shot | None = None
    skipped: dict[Method, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def strain_error(self, method: Method) -> float | None:
        """Relative error of the peak true strain; ``None`` if not predicted."""
        if method in STRAIN_GIVEN:
            return None
        return self._error(method, "strain")

    def stress_error(self, method: Method) -> float | None:
        """Relative error of the peak true stress; ``None`` if not predicted."""
        return self._error(method, "stress")

    def _error(self, method: Method, quantity: str) -> float | None:
        predicted = self.predictions.get(method)
        if predicted is None:
            return None
        return float(getattr(predicted, quantity).max()
                     / getattr(self.measured, quantity).max() - 1.0)


@dataclass(frozen=True)
class RecordedShot:
    """A recorded test in the terms of a planned :class:`.shot.Shot`, SI units.

    Attributes
    ----------
    test : RecordedTest
        The test; its ``pressure`` is the launch pressure.
    response : Trajectory
        What was measured from the start of loading to the response end,
        with all three bar pulses (its ``stress`` is in MPa).
    bar : BarConfig
        The bars it was fired on.
    specimen : SpecimenGeometry
        The specimen's original size.
    velocity : float or None
        Striker velocity from the incident pulse, m/s; ``None`` when the
        pulse has no plateau.
    incident_stress, applied_stress : float or None
        Pa, as a plan's; ``None`` with the velocity.
    travel : BarEndTravel or None
        How far the whole recorded incident pulse moved the incident bar's
        impact end, m; ``None`` with the velocity.
    warnings : tuple[str, ...]
        What the record lacks, as sentences for the user.
    """

    test: RecordedTest
    response: Trajectory
    bar: BarConfig
    specimen: SpecimenGeometry
    velocity: float | None
    incident_stress: float | None
    applied_stress: float | None
    travel: BarEndTravel | None
    warnings: tuple[str, ...] = ()

    @property
    def pressure(self) -> float | None:
        """Launch pressure on record, Pa."""
        return self.test.pressure

    @property
    def trap_gap(self) -> float | None:
        """Momentum trap gap on record, m."""
        return self.test.trap_gap

    @property
    def peak_strain(self) -> float:
        """Measured peak true strain."""
        return float(self.response.strain.max())

    @property
    def peak_stress(self) -> float:
        """Measured peak true stress of the specimen, MPa."""
        return float(self.response.stress.max())

    @property
    def strain_rate(self) -> float:
        """Mean true strain rate while the specimen flows, 1/s."""
        return mean_flow_rate(self.response.strain_rate)

    def bar_stress(self, strain: np.ndarray) -> np.ndarray:
        """Return the bar stress of a pulse's *strain*, Pa: ``rho c^2 strain``."""
        return self.bar.density * self.bar.wave_speed ** 2 * strain


def read_measured(
    om: "OntologyManager", test: RecordedTest, pulses: bool = False,
) -> Trajectory:
    """Return what *test* measured, from the start of loading to its response end.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology (units).
    test : RecordedTest
        One of :meth:`LaunchHistory.tests`.
    pulses : bool, default False
        Also read the reflected and transmitted pulses.

    Raises
    ------
    ValueError
        If the processed file cannot be read or holds no response.
    """
    return _read_test(om, test, pulses)[0]


def _kept(time: np.ndarray, test: RecordedTest) -> np.ndarray:
    """The samples of a measurement: from ``t = 0`` to the operator's response end (exclusive)."""
    return (time >= 0.0) & (np.arange(time.size) < (test.response_end or time.size))


def _read_test(
    om: "OntologyManager", test: RecordedTest, pulses: bool,
) -> tuple[Trajectory, MeasuredPulse]:
    """:func:`read_measured`, and the whole incident pulse from ``t = 0`` (the loading)."""
    columns = [_STRAIN, _RATE, _STRESS, *((_REFLECTED, _TRANSMITTED) if pulses else ())]
    try:
        time, incident, frame = test.read_signals(om, columns)
    except Exception as exc:
        logger.debug("Cannot read %s: %s", test.processed, exc)
        raise ValueError(
            "The processed file cannot be read or lacks the windowed signals: "
            "analyse the test again.") from exc
    loaded = time >= 0.0
    kept = _kept(time, test)
    strain, rate, stress = (
        np.abs(frame[name].to_numpy()[kept]) for name in (_STRAIN, _RATE, _STRESS))
    if not (strain.size and strain.max() > 0.0 and stress.max() > 0.0):
        raise ValueError("The processed file holds no specimen response.")
    others = {}
    if pulses:
        # The incident pulse is compressive whatever sign the file gives it.
        sign = -1.0 if incident[loaded][np.argmax(np.abs(incident[loaded]))] < 0.0 else 1.0
        others = {"reflected": sign * frame[_REFLECTED].to_numpy()[kept],
                  "transmitted": sign * frame[_TRANSMITTED].to_numpy()[kept]}
    return (Trajectory(time[kept], strain, rate, stress, np.abs(incident[kept]), **others),
            MeasuredPulse(time[loaded], np.abs(incident[loaded])))


def read_recorded_shot(
    om: "OntologyManager", test: RecordedTest,
    specimen_roots: Sequence[Path] | None = None,
) -> RecordedShot:
    """Return *test* as the planner would describe it, to set beside plans.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    test : RecordedTest
        One of :meth:`LaunchHistory.tests`.
    specimen_roots : Sequence of pathlib.Path or None, optional
        Specimen trees.  Default: the configured ones.

    Raises
    ------
    ValueError
        If the processed file cannot be read, or the bar or the specimen
        lacks a value (:class:`.catalog.MissingCatalogValue`).
    """
    measured, loading = _read_test(om, test, pulses=True)
    bar = read_bar(om, test.bar)
    specimen = read_specimen(om, test.specimen, specimen_roots)
    warnings = [] if test.pressure else ["The record has no launch pressure."]
    pulse = measure_incident_pulse(loading.time, loading.strain)
    velocity = stress = applied = travel = None
    if pulse is None:
        warnings.append("The incident pulse has no plateau to read the velocity from.")
    else:
        velocity = striker_velocity(pulse.strain, bar.wave_speed, trap_share(test.trap))
        stress = bar.density * bar.wave_speed ** 2 * pulse.strain
        applied = stress * bar.area / specimen.area
        travel = bar_end_travel(loading.time, loading.strain, bar.wave_speed)
    return RecordedShot(test, measured, bar, specimen, velocity, stress, applied,
                        travel, tuple(warnings))


def read_direct(
    om: "OntologyManager", source: StressSource, material: MaterialProperties,
    measured: Trajectory,
) -> Trajectory:
    """Return the flow stress at each measured state while the specimen flows.

    The temperature follows from the measured work, as in the solver.
    """
    work = cumulative_trapezoid(measured.stress, measured.strain, initial=0.0)
    to_pascal = om.domain_queries.convert_value_to_si(1.0, "unit:MegaPA")
    heat = material.beta * to_pascal * work / (
        material.density * material.specific_heat
        * (material.melting_point - material.T_room))
    on = flowing(measured.strain_rate)
    strain, rate = measured.strain[on], measured.strain_rate[on]
    stress = source.at_points(
        np.maximum(strain, _STRAIN_FLOOR), np.maximum(rate, _RATE_FLOOR),
        np.clip(heat[on], 0.0, 1.0 - 1e-7))
    return Trajectory(
        measured.time[on], strain, rate,
        elastic_cap_array(stress, strain, material.elastic_modulus))


def compare_test(
    om: "OntologyManager", history: LaunchHistory, test: RecordedTest,
    material: MaterialProperties, source: StressSource,
    methods: Collection[Method] = METHODS,
    specimen_roots: Sequence[Path] | None = None,
    ranges: ApplicabilityRanges | None = None,
) -> Comparison:
    """Predict a recorded test and put it next to the measurement.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    history : LaunchHistory
        The recorded shots.
    test : RecordedTest
        One of :meth:`LaunchHistory.tests`.
    material, source
        Specimen material and its flow stress
        (:func:`.catalog.flow_stress`).
    methods : Collection of Method, optional
        Which ways.  Default: all four.
    specimen_roots : Sequence of pathlib.Path or None, optional
        Specimen trees.  Default: the configured ones.
    ranges : ApplicabilityRanges or None, optional
        The ranges of the card behind *source*: where the test leaves them
        is in :attr:`Comparison.warnings`.

    Raises
    ------
    ValueError
        If the test's signals cannot be read.
    """
    measured, loading = _read_test(om, test, pulses=False)
    warnings = history_warnings(
        ranges, measured.time, measured.stress, measured.strain,
        measured.strain_rate, _measured_tstar(om, test, measured, material) if ranges else None)
    predictions: dict[Method, Response] = {}
    skipped: dict[Method, str] = {}
    shot = velocity = None

    if "direct" in methods:
        predictions["direct"] = read_direct(om, source, material, measured)
    if "constant_rate" in methods:
        rate = mean_flow_rate(measured.strain_rate)
        predictions["constant_rate"] = constitutive_predict(
            source, rate, material, (0.0, float(measured.strain.max()) / rate))
    if "measured_pulse" in methods:
        try:
            predictions["measured_pulse"] = shpb_predict(
                source, read_bar(om, test.bar),
                read_specimen(om, test.specimen, specimen_roots), material,
                measured_pulse=loading,
                t_span=(float(loading.time[0]), float(measured.time[-1])))
        except ValueError as exc:
            skipped["measured_pulse"] = str(exc)
    if "from_pressure" in methods:
        try:
            if test.pressure is None:
                raise ValueError("The record has no launch pressure.")
            velocity = next(
                (s.velocity for s in history.family(test.striker)
                 if s.test_id == test.test_id), None)
            shot = plan_shot(prepare_setup(
                om, history, bar=test.bar, striker=test.striker,
                specimen=read_specimen(om, test.specimen, specimen_roots),
                material=material, source=source,
                shaper=test.shaper, trap=test.trap,
                on=test.date or None, without=test.test_id,
            ), "pressure", test.pressure)
            predictions["from_pressure"] = shot.response
        except ValueError as exc:
            skipped["from_pressure"] = str(exc)
    return Comparison(test, measured, velocity, predictions, shot, skipped, warnings)


def _measured_tstar(
    om: "OntologyManager", test: RecordedTest, measured: Trajectory,
    material: MaterialProperties,
) -> np.ndarray | None:
    """T* of *measured*, as the calibration loader reads it; ``None`` when the file has none.

    From the processed file's adiabatic temperature rise
    (:meth:`~dynamat.ontology.query.calibration_experiment_loader.CalibrationExperimentLoader.homologous_temperature_rise`),
    on the samples *measured* kept.  A file without the column (a test
    processed without the material's thermal values) leaves T* unchecked.
    """
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationExperimentLoader as Loader,
    )
    try:
        time, _incident, frame = test.read_signals(om, [Loader.ATR_COL])
    except (KeyError, ValueError, OSError) as exc:
        logger.debug("No temperature rise in %s: %s", test.processed, exc)
        return None
    return Loader.homologous_temperature_rise(
        frame[Loader.ATR_COL].to_numpy()[_kept(time, test)], material.melting_point,
        material.T_room)


def comparison_table(
    om: "OntologyManager", comparisons: Iterable[Comparison],
) -> pd.DataFrame:
    """Return one row per test: what was measured and each method's error.

    Errors are relative, in percent; a cell is empty where a method did not
    run.  Units are in the column names.
    """
    name = om.namespace_manager.extract_local_name
    rows = []
    for c in comparisons:
        row = {
            "test": c.test.test_id,
            "date": c.test.date,
            "striker": name(c.test.striker),
            "pulse_shaper": name(c.test.shaper) if c.test.shaper else "",
            "launch_pressure_psi": None if c.test.pressure is None
            else om.domain_queries.convert_si_to_unit(c.test.pressure, "unit:PSI"),
            "velocity_m_per_s": c.velocity,
            "velocity_from_pressure_m_per_s": c.shot and c.shot.velocity,
            "strain_rate_per_s": mean_flow_rate(c.measured.strain_rate),
            "peak_true_strain": float(c.measured.strain.max()),
            "peak_true_stress_MPa": float(c.measured.stress.max()),
        }
        for method in METHODS:
            if method not in STRAIN_GIVEN:
                row[f"{method}_strain_error_pct"] = _percent(c.strain_error(method))
            row[f"{method}_stress_error_pct"] = _percent(c.stress_error(method))
        rows.append(row)
    return pd.DataFrame(rows)


def _percent(error: float | None) -> float | None:
    return None if error is None else 100.0 * error
