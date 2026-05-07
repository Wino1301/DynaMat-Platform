"""
Build a :class:`StressStrainCalculator` from analysis-state inputs.

Role
----
Bridges the SHPB wizard's analysis state — equipment dict (with
QuantityValue blank-node values), specimen data, aligned pulses, time
vector — to a fully-configured :class:`StressStrainCalculator`. Every
numeric input is converted to SI via the
:class:`OntologyManager.domain_queries` façade so the calculator
operates in canonical units regardless of how the data was entered.
The accompanying :class:`QUDTConverter` is returned so the caller can
later convert calculator outputs back to display units.

Pure I/O — no Qt, no logging side-effects beyond what the underlying
unit-conversion layer emits. Errors surface as ``ValueError`` so the
caller (typically the wizard page) can show a user-facing dialog.

Ontology Terms
--------------
- ``dyn:hasOriginalCrossSection`` / ``dyn:hasOriginalHeight`` —
  specimen geometry, read from ``specimen_data`` and SI-converted
- ``dyn:hasMaterial`` — specimen → material link followed for the
  density / specific-heat lookup
- ``dyn:hasWaveSpeed`` / ``dyn:hasElasticModulus`` — incident-bar
  elastic properties consumed from the equipment dict
- ``dyn:hasDensity`` / ``dyn:hasSpecificHeat`` — material thermal
  properties read via
  :meth:`SHPBDomainQueries.get_specimen_material_properties` plus
  :meth:`SHPBDomainQueries.get_property_uncertainty`
- ``unit:MilliSEC`` — default ``time_unit`` value (override via the
  keyword); the converter routes it to SI before handing the time
  vector to the calculator

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — supplies
  :class:`StressStrainCalculator`, the construction target
- :mod:`dynamat.ontology.query.shpb_domain_queries` — supplies
  :class:`SHPBDomainQueries` used for the material density /
  specific-heat batch lookup and their uncertainties
- :mod:`dynamat.ontology.qudt` — supplies
  :class:`QUDTConverter` for direct unit conversions on the time
  vector and the returned converter handle (lazy-imported in
  :func:`build_calculator` to keep the cold-start cycle-free)
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.results_page` —
  primary consumer

Notes
-----
The calculator operates in SI; this builder owns the unit-aware
inbound conversion (every numeric input → SI before construction)
and returns a :class:`QUDTConverter` so the caller can convert
calculator outputs back to display units after the run.

The ``time_vector`` parameter is interpreted in the unit declared
via the ``time_unit`` keyword (default ``"unit:MilliSEC"``).  Pass
the wizard's display unit explicitly when it differs, and the
builder will route the conversion to SI through ``QUDTConverter``
without changing the calculator's SI contract.

The ``specimen_data`` payload is a *flat dict keyed by full
``dyn:`` URI strings* (constructed via the manager's namespace
``DYN``).  This shape is shared with
:attr:`SHPBAnalysisState.specimen_data` and the wizard pages that
populate it.  Distinct from
:meth:`SpecimenLoader.get_specimen_data`'s nested-bucket return
shape — the wizard does the URI-keyed flattening upstream.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

import numpy as np

from ..core import StressStrainCalculator

if TYPE_CHECKING:
    from ....ontology.qudt import QUDTConverter


def _gauge_params(gauge_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the calculator's gauge-params dict or ``None`` when missing.

    Renames the wizard-state field names (``gauge_resistance`` /
    ``calibration_voltage`` / ``calibration_resistance``) to the
    calculator's internal names (``gauge_res`` / ``cal_voltage`` /
    ``cal_resistance``).  ``None`` return is the caller's signal to
    skip voltage-input mode for the corresponding bar.

    Parameters
    ----------
    gauge_dict : dict
        Gauge-properties dict from the wizard's analysis state.

    Returns
    -------
    dict or None
        Renamed sub-dict suitable for passing to
        :class:`StressStrainCalculator`'s
        ``incident_reflected_gauge_params`` /
        ``transmitted_gauge_params`` kwargs.  ``None`` when
        ``gauge_factor`` is missing or falsy.
    """
    if not gauge_dict.get("gauge_factor"):
        return None
    return {
        "gauge_factor": gauge_dict.get("gauge_factor"),
        "gauge_res": gauge_dict.get("gauge_resistance"),
        "cal_voltage": gauge_dict.get("calibration_voltage"),
        "cal_resistance": gauge_dict.get("calibration_resistance"),
    }


def build_calculator(
    *,
    equipment: Optional[Dict[str, Any]],
    specimen_data: Optional[Dict[str, Any]],
    aligned_pulses: Dict[str, Optional[np.ndarray]],
    time_vector: np.ndarray,
    ontology_manager,
    is_elastic: bool,
    time_unit: str = "unit:MilliSEC",
) -> Tuple[
    StressStrainCalculator,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    np.ndarray,
    "QUDTConverter",
]:
    """Construct a :class:`StressStrainCalculator` from wizard state.

    Parameters
    ----------
    equipment : dict
        Equipment-properties dict from
        :attr:`SHPBAnalysisState.equipment_properties`. Must expose
        ``incident_bar`` (with ``cross_section``, ``wave_speed``,
        ``elastic_modulus`` QV-shaped values plus optional
        ``cross_section_unc`` / ``elastic_modulus_unc`` /
        ``wave_speed_unc`` scalars), ``incident_gauge`` /
        ``transmission_gauge`` (with the standard gauge factor /
        resistance / calibration fields plus optional
        ``uncertainties`` dict).
    specimen_data : dict or None
        Specimen properties dict from
        :attr:`SHPBAnalysisState.specimen_data`.  Flat-keyed by full
        ``dyn:`` URI.  Reads ``dyn:hasOriginalCrossSection``,
        ``dyn:hasOriginalHeight``, ``dyn:hasMaterial``.  Ignored for
        elastic bar-on-bar calibration tests.
    aligned_pulses : dict
        ``{'incident', 'transmitted', 'reflected'}`` → numpy array.
        ``reflected`` must be present for non-elastic tests; may be
        ``None`` for elastic.
    time_vector : np.ndarray
        Time samples in the unit declared by *time_unit*.  Converted
        to SEC inside the builder and returned alongside the
        calculator.
    ontology_manager : OntologyManager
        Source of the unit-conversion façade (``domain_queries``),
        the SHPB-specialised query API (``shpb_queries``), and the
        QUDT manager.
    is_elastic : bool
        ``True`` for bar-on-bar calibration; specimen + material
        lookups are skipped.
    time_unit : str, optional
        QUDT unit URI of *time_vector* — defaults to
        ``"unit:MilliSEC"``, which matches the wizard's display
        convention.  Pass an explicit value when the upstream
        pipeline differs (e.g. ``"unit:MicroSEC"``).

    Returns
    -------
    tuple of (StressStrainCalculator, np.ndarray, np.ndarray,
              np.ndarray or None, np.ndarray, QUDTConverter)
        ``(calculator, incident, transmitted, reflected, time_si,
        converter)``. ``reflected`` is ``None`` for elastic tests.

    Raises
    ------
    ValueError
        If equipment / specimen / aligned-pulse data is missing or
        malformed for the requested test mode.
    """
    # Lazy ontology imports — top-level import would close a cycle
    # through ontology/__init__ → gui chain → results_page → this
    # module during io's first-time initialisation.
    from ....ontology.qudt import QUDTConverter
    from ....ontology.query import extract_numeric_value, extract_uncertainty_value

    if not equipment:
        raise ValueError("Equipment properties not available")

    DYN = ontology_manager.namespace_manager.DYN

    bar_area = extract_numeric_value(
        equipment.get("incident_bar", {}).get("cross_section")
    )
    bar_wave_speed = extract_numeric_value(
        equipment.get("incident_bar", {}).get("wave_speed")
    )
    bar_modulus = extract_numeric_value(
        equipment.get("incident_bar", {}).get("elastic_modulus")
    )
    if not all([bar_area, bar_wave_speed, bar_modulus]):
        raise ValueError("Missing bar properties")

    specimen_data = specimen_data or {}
    specimen_area = None
    specimen_height = None
    specimen_area_unc = 0.0
    specimen_height_unc = 0.0
    specimen_density = None
    specimen_density_unc = 0.0
    specimen_cp = None
    specimen_cp_unc = 0.0

    if not is_elastic:
        specimen_area = extract_numeric_value(
            specimen_data.get(str(DYN.hasOriginalCrossSection))
        )
        specimen_height = extract_numeric_value(
            specimen_data.get(str(DYN.hasOriginalHeight))
        )
        if not specimen_area or not specimen_height:
            raise ValueError("Missing specimen dimensions")

        specimen_area_unc = (
            extract_uncertainty_value(
                specimen_data.get(str(DYN.hasOriginalCrossSection))
            )
            or 0.0
        )
        specimen_height_unc = (
            extract_uncertainty_value(
                specimen_data.get(str(DYN.hasOriginalHeight))
            )
            or 0.0
        )

        material_uri = specimen_data.get(str(DYN.hasMaterial))
        if material_uri:
            mat_props = ontology_manager.shpb_queries.get_specimen_material_properties(
                material_uri
            )
            specimen_density = mat_props.get("hasDensity")
            specimen_cp = mat_props.get("hasSpecificHeat")
            if specimen_density is not None:
                unc = ontology_manager.shpb_queries.get_property_uncertainty(
                    material_uri, "hasDensity"
                )
                if unc is not None:
                    specimen_density_unc = unc
            if specimen_cp is not None:
                unc = ontology_manager.shpb_queries.get_property_uncertainty(
                    material_uri, "hasSpecificHeat"
                )
                if unc is not None:
                    specimen_cp_unc = unc

    incident = aligned_pulses.get("incident")
    transmitted = aligned_pulses.get("transmitted")
    reflected = aligned_pulses.get("reflected")
    if incident is None or transmitted is None:
        raise ValueError("Aligned pulses not available")
    if not is_elastic and reflected is None:
        raise ValueError("Reflected aligned pulse not available")

    inc_gauge_unc = equipment.get("incident_gauge", {}).get("uncertainties")
    trs_gauge_unc = equipment.get("transmission_gauge", {}).get("uncertainties")
    inc_gauge_params = _gauge_params(equipment.get("incident_gauge", {}))
    trs_gauge_params = _gauge_params(equipment.get("transmission_gauge", {}))

    inc_bar = equipment.get("incident_bar", {})
    bar_area_unc = inc_bar.get("cross_section_unc", 0.0)
    bar_modulus_unc = inc_bar.get("elastic_modulus_unc", 0.0)
    bar_wave_speed_unc = inc_bar.get("wave_speed_unc", 0.0)

    to_si = ontology_manager.domain_queries.convert_property_to_si
    converter = QUDTConverter(ontology_manager.qudt_manager)

    def _to_si_optional(val, unc, prop):
        if val is None:
            return None, 0.0
        v = to_si(float(val), prop)
        u = to_si(float(unc), prop) if unc > 0 else 0.0
        return v, u

    density_si, density_unc_si = _to_si_optional(
        specimen_density, specimen_density_unc, "dyn:hasDensity"
    )
    cp_si, cp_unc_si = _to_si_optional(
        specimen_cp, specimen_cp_unc, "dyn:hasSpecificHeat"
    )

    def _unc_si(val, prop):
        return to_si(float(val), prop) if val else 0.0

    specimen_area_si = (
        to_si(float(specimen_area), "dyn:hasOriginalCrossSection")
        if specimen_area
        else None
    )
    specimen_height_si = (
        to_si(float(specimen_height), "dyn:hasOriginalHeight")
        if specimen_height
        else None
    )

    calculator = StressStrainCalculator(
        bar_area=to_si(float(bar_area), "dyn:hasOriginalCrossSection"),
        bar_wave_speed=to_si(float(bar_wave_speed), "dyn:hasWaveSpeed"),
        bar_elastic_modulus=to_si(float(bar_modulus), "dyn:hasElasticModulus"),
        specimen_area=specimen_area_si,
        specimen_height=specimen_height_si,
        strain_scale_factor=1.0,
        use_voltage_input=True,
        incident_reflected_gauge_params=inc_gauge_params,
        transmitted_gauge_params=trs_gauge_params,
        incident_reflected_gauge_uncertainties=inc_gauge_unc,
        transmitted_gauge_uncertainties=trs_gauge_unc,
        bar_area_uncertainty=_unc_si(bar_area_unc, "dyn:hasOriginalCrossSection"),
        bar_elastic_modulus_uncertainty=_unc_si(
            bar_modulus_unc, "dyn:hasElasticModulus"
        ),
        bar_wave_speed_uncertainty=_unc_si(bar_wave_speed_unc, "dyn:hasWaveSpeed"),
        specimen_area_uncertainty=_unc_si(
            specimen_area_unc, "dyn:hasOriginalCrossSection"
        )
        if specimen_area
        else 0.0,
        specimen_height_uncertainty=_unc_si(
            specimen_height_unc, "dyn:hasOriginalHeight"
        )
        if specimen_height
        else 0.0,
        specimen_density=density_si,
        specimen_specific_heat=cp_si,
        specimen_density_uncertainty=density_unc_si,
        specimen_specific_heat_uncertainty=cp_unc_si,
    )

    time_si = converter.array_to_si(time_vector, time_unit)
    return calculator, incident, transmitted, reflected, time_si, converter
