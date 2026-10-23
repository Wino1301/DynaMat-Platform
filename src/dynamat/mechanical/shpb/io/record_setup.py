"""
SHPB test setup values the wizard's equipment page computed: IDs, pulse characteristics.

Role
----
Three things the equipment page worked out inside Qt, lifted so the
headless SHPB service computes them identically:

- **Test IDs.**  A specimen test is ``<specimen id, hyphens to
  underscores>_SHPBTest`` (:func:`specimen_test_id`); an elastic
  bar-on-bar test is the next free ``ELASTIC_SHPB_<YYYYMMDD>_<NNNN>``
  under the elastic root (:func:`next_elastic_test_id`).
- **The test type** (:func:`shpb_test_type`): ``dyn:SpecimenTest``,
  or ``dyn:ElasticTest`` for a bar-on-bar test.
- **Pulse characteristics** (:func:`compute_pulse_characteristics`):
  :class:`PulseCharacteristics` over the striker length, the incident
  bar's wave speed and density, the striker velocity and the sampling
  interval, with the uncertainties the form rules cannot propagate
  through nested equipment inputs.  Its ``pulse_points`` (``2L/C`` in
  samples) seeds every pulse's ``dyn:hasPulsePoints``.  The striker
  velocity sets only the two amplitudes: a test without one (an elastic
  shot whose velocity was not recorded) gets the rest.
- **The computed stamp** on the five rule-computed pulse values
  (:func:`stamp_computed_pulse_values`, finding H9): ``dc:source
  "Computed"`` and ``prov:wasGeneratedBy`` the test.

Ontology Terms
--------------
- ``dyn:hasTestID`` -- the generated ID
- ``dyn:hasTestType`` -- ``dyn:SpecimenTest`` / ``dyn:ElasticTest``
- ``dyn:hasPulseDuration`` / ``dyn:hasPulseLength`` /
  ``dyn:hasPulseSpeed`` / ``dyn:hasPulseStrainAmplitude`` /
  ``dyn:hasPulseStressAmplitude`` -- values from ``gui:shpb_calc_001``-
  ``005``, uncertainties and stamp added here
- ``dyn:hasPulsePoints`` -- ``pulse_points``
- ``dyn:hasStrikerVelocity`` / ``dyn:hasOriginalLength`` /
  ``dyn:hasWaveSpeed`` / ``dyn:hasDensity`` -- the inputs

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.equipment_page` -- the
  page, which calls these
- :mod:`dynamat.mechanical.shpb.core.pulse_characteristics` -- the
  formulas
- :mod:`dynamat.services.shpb_tests` -- the headless caller
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"

#: Suffix of a specimen test's ID.
SHPB_TEST_SUFFIX = "_SHPBTest"

#: Prefix of an elastic (bar-on-bar) test's ID; date and sequence follow.
ELASTIC_TEST_PREFIX = "ELASTIC_SHPB_"

#: ``dyn:hasTestType`` of a specimen test and of an elastic (bar-on-bar) test.
SPECIMEN_TEST_TYPE = _DYN + "SpecimenTest"
ELASTIC_TEST_TYPE = _DYN + "ElasticTest"

#: Placeholder ID of the test node in the wizard's page graphs; the
#: writer renames it to the test URI (subject and object position).
TEST_PLACEHOLDER = "_val_equipment"

#: Pulse characteristics the form rules compute (``gui:shpb_calc_001``-
#: ``005``) from the striker velocity and the striker / incident bars;
#: stamped ``dc:source "Computed"`` + ``prov:wasGeneratedBy`` the test.
COMPUTED_PULSE_PROPERTIES: tuple[str, ...] = (
    "hasPulseDuration",
    "hasPulseLength",
    "hasPulseSpeed",
    "hasPulseStrainAmplitude",
    "hasPulseStressAmplitude",
)


def specimen_test_id(specimen_id: str) -> str:
    """``DYNML-SS316-0040`` -> ``DYNML_SS316_0040_SHPBTest``."""
    return f"{specimen_id.replace('-', '_')}{SHPB_TEST_SUFFIX}"


def shpb_test_type(is_elastic: bool) -> str:
    """
    The ``dyn:hasTestType`` an SHPB test records.

    ``dyn:ElasticTest`` for an elastic bar-on-bar test (no specimen),
    else ``dyn:SpecimenTest``.  The wizard's equipment page and the
    headless service both write it, so a record says what kind of test
    it is whichever route made it (the gate warns "Test type should be
    specified" without one).

    Parameters
    ----------
    is_elastic : bool
        Whether the test is an elastic bar-on-bar test.

    Returns
    -------
    str
        Full URI of the test type individual.
    """
    return ELASTIC_TEST_TYPE if is_elastic else SPECIMEN_TEST_TYPE


def next_elastic_test_id(test_date: str | date | None, elastic_dir: Path) -> str:
    """
    The next free elastic test ID for a date.

    Parameters
    ----------
    test_date : str, datetime.date or None
        ``YYYYMMDD`` (or a date); ``None`` means today.
    elastic_dir : pathlib.Path
        Root holding one folder per elastic test.

    Returns
    -------
    str
        ``ELASTIC_SHPB_<YYYYMMDD>_<NNNN>``, ``NNNN`` one past the highest
        existing sequence for that date (``0001`` when none).
    """
    if test_date is None:
        test_date = date.today()
    if isinstance(test_date, date):
        test_date = test_date.strftime('%Y%m%d')
    prefix = f"{ELASTIC_TEST_PREFIX}{test_date}_"
    seq = 1
    if elastic_dir.exists():
        for folder in elastic_dir.iterdir():
            if folder.is_dir() and folder.name.startswith(prefix):
                try:
                    seq = max(seq, int(folder.name[len(prefix):]) + 1)
                except ValueError:
                    logger.debug("Ignoring non-numeric elastic folder %s", folder.name)
    return f"{prefix}{seq:04d}"


def compute_pulse_characteristics(
    equipment_properties: dict[str, Any] | None,
    equipment_form_data: dict[str, Any] | None,
    sampling_interval_us: float | None,
    ontology_manager: OntologyManager,
) -> dict[str, Any] | None:
    """
    The five pulse characteristics, their uncertainties and the pulse points.

    Every input converts to SI through the properties' ``dyn:hasUnit``,
    :class:`PulseCharacteristics` computes, and the results convert back
    to the storage units of the five pulse properties.

    Parameters
    ----------
    equipment_properties : dict or None
        :func:`~dynamat.mechanical.shpb.io.resolve_equipment` output
        (striker length, incident bar wave speed and density, with
        uncertainties).
    equipment_form_data : dict or None
        The test's form data (``dyn:hasStrikerVelocity``).
    sampling_interval_us : float or None
        Sampling interval in microseconds; ``None`` (a test without raw
        data yet: the headless setup stage) computes everything but
        ``pulse_points``.
    ontology_manager : OntologyManager
        Unit conversion.

    Returns
    -------
    dict or None
        ``pulse_duration`` / ``pulse_length`` / ``pulse_speed`` /
        ``pulse_strain_amplitude`` / ``pulse_stress_amplitude`` (storage
        units), each with ``*_unc`` when known, and ``pulse_points``
        (with a sampling interval); ``None`` when an equipment input is
        missing.  Without a striker velocity the two amplitudes (and
        their uncertainties) are left out: an elastic shot whose velocity
        was not recorded still gets its ``2L/C`` pulse points.
    """
    from dynamat.mechanical.shpb.core.pulse_characteristics import PulseCharacteristics
    from dynamat.ontology.qudt import QUDTConverter
    from dynamat.ontology.query import extract_numeric_value, extract_uncertainty_value

    equipment = equipment_properties or {}
    form_data = equipment_form_data or {}
    striker = equipment.get('striker_bar', {})
    inc_bar = equipment.get('incident_bar', {})
    striker_length = extract_numeric_value(striker.get('length'))
    bar_wave_speed = extract_numeric_value(inc_bar.get('wave_speed'))
    bar_density = extract_numeric_value(inc_bar.get('density'))
    velocity_qv = form_data.get(f"{_DYN}hasStrikerVelocity")
    striker_velocity = extract_numeric_value(velocity_qv)
    if not all((striker_length, bar_wave_speed, bar_density)):
        logger.warning("Missing inputs for pulse characteristics")
        return None

    dq = ontology_manager.domain_queries
    to_si, from_si = dq.convert_property_to_si, dq.convert_property_from_si
    converter = QUDTConverter(ontology_manager.qudt_manager)

    def _unc_si(value, prop):
        return to_si(float(value), prop) if value else 0.0

    calc = PulseCharacteristics(
        striker_length=to_si(float(striker_length), 'dyn:hasOriginalLength'),
        bar_wave_speed=to_si(float(bar_wave_speed), 'dyn:hasWaveSpeed'),
        bar_density=to_si(float(bar_density), 'dyn:hasDensity'),
        striker_length_unc=_unc_si(striker.get('length_unc'), 'dyn:hasOriginalLength'),
        bar_wave_speed_unc=_unc_si(inc_bar.get('wave_speed_unc'), 'dyn:hasWaveSpeed'),
        bar_density_unc=_unc_si(inc_bar.get('density_unc'), 'dyn:hasDensity'),
    )
    # Only pulse_points depends on the sampling interval; without one any
    # positive value computes the rest, and pulse_points is dropped below.
    interval_us = float(sampling_interval_us) if sampling_interval_us else 1.0
    # Likewise only the amplitudes depend on the velocity; without one a
    # unit velocity computes the rest, and the amplitudes are dropped below.
    velocity_si = to_si(float(striker_velocity), 'dyn:hasStrikerVelocity') if striker_velocity else 1.0
    result = calc.calculate(
        striker_velocity=velocity_si,
        sampling_interval=converter.to_si(interval_us, 'unit:MicroSEC'),
        striker_velocity_unc=_unc_si(extract_uncertainty_value(velocity_qv), 'dyn:hasStrikerVelocity'),
    )
    chars: dict[str, Any] = {
        'pulse_duration': from_si(result.pulse_duration, 'dyn:hasPulseDuration'),
        'pulse_length': from_si(result.pulse_length, 'dyn:hasPulseLength'),
        'pulse_speed': from_si(result.pulse_speed, 'dyn:hasPulseSpeed'),
        'pulse_strain_amplitude': result.pulse_strain_amplitude,
        'pulse_stress_amplitude': from_si(result.pulse_stress_amplitude, 'dyn:hasPulseStressAmplitude'),
        'pulse_points': result.pulse_points,
    }
    for key, prop in (('pulse_duration', 'dyn:hasPulseDuration'), ('pulse_length', 'dyn:hasPulseLength'),
                      ('pulse_speed', 'dyn:hasPulseSpeed'),
                      ('pulse_stress_amplitude', 'dyn:hasPulseStressAmplitude')):
        unc = getattr(result, f"{key}_unc")
        if unc is not None:
            chars[f"{key}_unc"] = from_si(unc, prop)
    if result.pulse_strain_amplitude_unc is not None:
        chars['pulse_strain_amplitude_unc'] = result.pulse_strain_amplitude_unc
    if not sampling_interval_us:
        del chars['pulse_points']
    if not striker_velocity:
        for key in ('pulse_strain_amplitude', 'pulse_stress_amplitude'):
            chars.pop(key)
            chars.pop(f"{key}_unc", None)
    return chars


def pulse_uncertainties(chars: dict[str, Any]) -> dict[str, float]:
    """Full property URI -> uncertainty for the five pulse values, positive ones only."""
    out: dict[str, float] = {}
    for key, local in (('pulse_duration', 'hasPulseDuration'), ('pulse_length', 'hasPulseLength'),
                       ('pulse_speed', 'hasPulseSpeed'),
                       ('pulse_strain_amplitude', 'hasPulseStrainAmplitude'),
                       ('pulse_stress_amplitude', 'hasPulseStressAmplitude')):
        unc = chars.get(f"{key}_unc")
        if unc is not None and unc > 0:
            out[f"{_DYN}{local}"] = float(unc)
    return out


def apply_pulse_uncertainties(form_data: dict[str, Any], chars: dict[str, Any]) -> dict[str, float]:
    """
    Write the computed uncertainties into the five pulse QV dicts of *form_data*.

    The form rules cannot propagate uncertainty through nested
    equipment inputs, so the wizard injected these after the rules
    filled the values; the writer then stores ``qudt:standardUncertainty``.

    Returns
    -------
    dict of str to float
        The uncertainties applied (property URI -> value).
    """
    applied: dict[str, float] = {}
    for uri, unc in pulse_uncertainties(chars).items():
        qv = form_data.get(uri)
        if isinstance(qv, dict):
            qv['uncertainty'] = unc
            applied[uri] = unc
    return applied


def stamp_computed_pulse_values(form_data: dict[str, Any], activity: str) -> None:
    """
    Stamp the five rule-computed pulse QV dicts as computed by *activity*.

    Parameters
    ----------
    form_data : dict
        The test's form data; each QV dict present gets
        ``source = COMPUTED_SOURCE`` and ``activity``; mutated in place.
    activity : str
        URI of the test (the wizard passes its ``dyn:_val_equipment``
        placeholder, renamed to the test URI by the writer).
    """
    from dynamat.ontology.types import COMPUTED_SOURCE  # lazy: cycle-free cold import (io README)

    for local in COMPUTED_PULSE_PROPERTIES:
        qv = form_data.get(f"{_DYN}{local}")
        if isinstance(qv, dict):
            qv['source'] = COMPUTED_SOURCE
            qv['activity'] = activity
