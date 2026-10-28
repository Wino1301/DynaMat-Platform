"""
Resolve SHPB bar / gauge / material properties from the ontology.

Role
----
Turns the URI references a test carries — striker, incident and transmission
bars, and the two strain gauges — into the flat ``equipment_properties`` dict
:func:`build_calculator` consumes, pulling each physical property and its
``qudt:standardUncertainty`` out of the ontology via
:class:`SpecimenLoader`.

**This is the single equipment resolver for SHPB.**  It lives here, in the
Qt-free ``mechanical`` layer, rather than on the equipment wizard page so the
GUI path and headless callers resolve equipment identically.  A second copy
would be free to drift, and a drifted bar cross-section or wave speed silently
rescales every derived stress.

Ontology Terms
--------------
- ``dyn:hasStrikerBar`` / ``dyn:hasIncidentBar`` / ``dyn:hasTransmissionBar``
  — bar references read off the test instance
- ``dyn:hasOriginalLength`` / ``dyn:hasOriginalDiameter`` /
  ``dyn:hasOriginalCrossSection`` — bar geometry
- ``dyn:hasMaterial`` → ``dyn:hasWaveSpeed`` / ``dyn:hasElasticModulus`` /
  ``dyn:hasDensity`` / ``dyn:hasSpecificHeat`` — bar material properties
- ``dyn:hasGaugeFactor`` / ``dyn:hasGaugeResistance`` /
  ``dyn:hasCalibrationVoltage`` / ``dyn:hasCalibrationResistance`` /
  ``dyn:hasDistanceFromSpecimen`` — strain-gauge properties
- ``qudt:standardUncertainty`` — read for every property that carries one

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.specimen_loader` — the ontology query
  façade this delegates every read to
- :mod:`dynamat.mechanical.shpb.io.calculator_builder` — consumes the dict
  this returns
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` — supplies
  ``equipment_form_data`` / ``gauge_mapping`` when reloading a saved test
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"

# Bar slot → the test predicate naming it.
_BAR_PREDICATES = {
    'striker_bar': 'hasStrikerBar',
    'incident_bar': 'hasIncidentBar',
    'transmission_bar': 'hasTransmissionBar',
}

# Every bar must be present: the striker sets the pulse duration, and both
# pressure bars carry the impedance the stress calculation divides through.
_REQUIRED_BARS = ('incident_bar', 'transmission_bar', 'striker_bar')

_BAR_GEOMETRY = [
    'hasOriginalLength', 'hasOriginalDiameter',
    'hasOriginalCrossSection', 'hasMaterial',
]
_BAR_GEOMETRY_KEYS = {
    'hasOriginalLength': 'length',
    'hasOriginalDiameter': 'diameter',
    'hasOriginalCrossSection': 'cross_section',
    'hasMaterial': 'material_uri',
}
_BAR_GEOMETRY_UNC = {
    'hasOriginalCrossSection': 'cross_section_unc',
    'hasOriginalLength': 'length_unc',
}

_MATERIAL_PROPS = [
    'hasWaveSpeed', 'hasElasticModulus', 'hasDensity', 'hasSpecificHeat',
]
_MATERIAL_KEYS = {
    'hasWaveSpeed': 'wave_speed',
    'hasElasticModulus': 'elastic_modulus',
    'hasDensity': 'density',
    'hasSpecificHeat': 'specific_heat',
}
_MATERIAL_UNC = {
    'hasElasticModulus': 'elastic_modulus_unc',
    'hasWaveSpeed': 'wave_speed_unc',
    'hasDensity': 'density_unc',
}

# Gauge slot → the `gauge_mapping` channel it is recorded under.
_GAUGE_CHANNELS = {
    'incident_gauge': 'incident',
    'transmission_gauge': 'transmitted',
}
_GAUGE_PROPS = [
    'hasGaugeFactor', 'hasGaugeResistance', 'hasCalibrationVoltage',
    'hasCalibrationResistance', 'hasDistanceFromSpecimen',
]
_GAUGE_KEYS = {
    'hasGaugeFactor': 'gauge_factor',
    'hasGaugeResistance': 'gauge_resistance',
    'hasCalibrationVoltage': 'calibration_voltage',
    'hasCalibrationResistance': 'calibration_resistance',
    'hasDistanceFromSpecimen': 'distance_from_specimen',
}
_GAUGE_UNC = {
    'hasGaugeFactor': 'gauge_factor_unc',
    'hasGaugeResistance': 'gauge_resistance_unc',
    'hasCalibrationVoltage': 'cal_voltage_unc',
    'hasCalibrationResistance': 'cal_resistance_unc',
    # the elastic wave-speed measurement's distance term (storage unit, mm)
    'hasDistanceFromSpecimen': 'distance_unc',
}


def resolve_equipment(
    *,
    equipment_form_data: dict[str, Any] | None,
    gauge_mapping: dict[str, str | None] | None,
    specimen_loader: "SpecimenLoader | None",
    dyn_ns: str = DYN_NS,
) -> dict[str, Any] | None:
    """Resolve bar / gauge / material properties into an equipment dict.

    Parameters
    ----------
    equipment_form_data : dict or None
        URI-keyed properties of the test instance — the shape
        :class:`TestTTLLoader` produces, or the equipment page's live form
        data.  Supplies the bar references.
    gauge_mapping : dict or None
        ``{'incident': gauge_uri, 'transmitted': gauge_uri}``.
    specimen_loader : SpecimenLoader
        Ontology query façade; must expose ``get_multiple_properties`` and
        ``get_property_uncertainty``.
    dyn_ns : str, optional
        Ontology namespace prefix for the bar predicates.

    Returns
    -------
    dict or None
        The ``equipment_properties`` mapping, or ``None`` when the loader is
        missing, there is no form data, or a required bar is unreferenced.
        Callers treat ``None`` as "cannot compute" — it is never partial.
    """
    if specimen_loader is None:
        logger.error("Specimen loader not available")
        return None
    if not equipment_form_data:
        logger.error("No equipment form data available")
        return None

    bar_uris = {
        slot: equipment_form_data.get(f"{dyn_ns}{pred}")
        for slot, pred in _BAR_PREDICATES.items()
    }
    missing = [slot for slot in _REQUIRED_BARS if not bar_uris.get(slot)]
    if missing:
        logger.error(
            "Missing required bars: %s",
            ", ".join(slot.replace('_', ' ').title() for slot in missing),
        )
        return None

    equipment: dict[str, Any] = {}
    for slot, uri in bar_uris.items():
        if not uri:
            continue
        equipment[slot] = _resolve_bar(uri, specimen_loader)

    gauge_mapping = gauge_mapping or {}
    for slot, channel in _GAUGE_CHANNELS.items():
        uri = gauge_mapping.get(channel)
        if uri:
            equipment[slot] = _resolve_gauge(uri, specimen_loader)

    return equipment


def _resolve_bar(uri: str, specimen_loader) -> dict[str, Any]:
    """Geometry + material properties for one bar, uncertainties included."""
    props = specimen_loader.get_multiple_properties(uri, _BAR_GEOMETRY)
    bar: dict[str, Any] = {'uri': uri}
    for prop, key in _BAR_GEOMETRY_KEYS.items():
        bar[key] = props.get(prop)

    _attach_uncertainties(bar, uri, _BAR_GEOMETRY_UNC, specimen_loader)

    material_uri = props.get('hasMaterial')
    if material_uri:
        mat = specimen_loader.get_multiple_properties(material_uri, _MATERIAL_PROPS)
        for prop, key in _MATERIAL_KEYS.items():
            bar[key] = mat.get(prop)
        _attach_uncertainties(bar, material_uri, _MATERIAL_UNC, specimen_loader)

    return bar


def _resolve_gauge(uri: str, specimen_loader) -> dict[str, Any]:
    """Calibration properties for one strain gauge.

    Gauge uncertainties are nested under ``uncertainties`` rather than
    flattened, matching what :func:`build_calculator` expects.
    """
    props = specimen_loader.get_multiple_properties(uri, _GAUGE_PROPS)
    gauge: dict[str, Any] = {'uri': uri}
    for prop, key in _GAUGE_KEYS.items():
        gauge[key] = props.get(prop)

    uncertainties: dict[str, Any] = {}
    _attach_uncertainties(uncertainties, uri, _GAUGE_UNC, specimen_loader)
    gauge['uncertainties'] = uncertainties
    return gauge


def _attach_uncertainties(target, uri: str, mapping, specimen_loader) -> None:
    """Copy each present ``qudt:standardUncertainty`` into *target*.

    Absent uncertainties are left out entirely rather than written as
    ``None`` — downstream treats a missing key as "not quantified".
    """
    for prop, key in mapping.items():
        value = specimen_loader.get_property_uncertainty(uri, prop)
        if value is not None:
            target[key] = value
