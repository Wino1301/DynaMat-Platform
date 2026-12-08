"""Solver inputs read from the catalog and from calibration cards.

Role
----
The ontology side of shot planning: turns a bar, a striker, a specimen
material and a calibration run into the SI dataclasses and the stress
source the forward solver takes.  Units are converted here, through the
properties' own ``dyn:hasUnit``.

Ontology Terms
--------------
- ``dyn:hasMaterial`` — bar or striker to its material
- ``dyn:hasDensity``, ``dyn:hasWaveSpeed``, ``dyn:hasElasticModulus``,
  ``dyn:hasYieldStrength``, ``dyn:hasSpecificHeat``, ``dyn:hasMeltingPoint``,
  ``dyn:hasTaylorQuinneyCoefficient`` — material values
- ``dyn:hasOriginalLength``, ``dyn:hasOriginalDiameter``,
  ``dyn:hasOriginalCrossSection`` — bar and striker geometry
- ``dyn:hasReferenceStrainRate`` — read by the run listing, required here

Related Modules
---------------
- :mod:`dynamat.ontology.query.shpb_domain_queries` — the value reads.
- :mod:`dynamat.ontology.query.calibration_browse_queries` — lists the
  calibration runs (:class:`CalibrationRunSummary`) a card comes from.
- :mod:`.shot` — consumes what this module builds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dynamat.models.calibration.pinn.forward.inputs import (
    BarConfig, MaterialProperties,
)
from dynamat.models.constitutive import FlowLaw, ModelContext, get_model

if TYPE_CHECKING:
    from dynamat.gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
        CalibrationRunSummary,
    )
    from dynamat.ontology.manager import OntologyManager


class MissingCatalogValue(ValueError):
    """A catalog entry lacks a value the plan needs.

    Attributes
    ----------
    uri : str
        The entry.
    properties : tuple[str, ...]
        Local names of the missing properties.
    """

    def __init__(self, uri: str, properties: tuple[str, ...]) -> None:
        self.uri = uri
        self.properties = properties
        super().__init__(f"{uri} has no {', '.join(properties)}")


def read_si(
    om: "OntologyManager", uri: str, *properties: str,
) -> dict[str, float | None]:
    """Return catalog values in SI units, ``None`` where one is absent.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    uri : str
        Catalog entry.
    *properties : str
        Property local names.
    """
    values = om.shpb_queries.get_multiple_properties(uri, properties)
    return {
        name: None if value is None
        else om.domain_queries.convert_property_to_si(float(value), name)
        for name, value in values.items()
    }


def _require(om: "OntologyManager", uri: str, *properties: str) -> dict[str, float]:
    """:func:`read_si`, refusing an entry that lacks any of *properties*."""
    values = read_si(om, uri, *properties)
    missing = tuple(name for name in properties if values[name] is None)
    if missing:
        raise MissingCatalogValue(uri, missing)
    return values


def material_of(om: "OntologyManager", uri: str) -> str:
    """Return the material URI of a bar or striker.

    Raises
    ------
    MissingCatalogValue
        If the entry names no material.
    """
    material = om.shpb_queries.get_property_value(uri, "hasMaterial")
    if not material:
        raise MissingCatalogValue(uri, ("hasMaterial",))
    return str(material)


def read_bar(om: "OntologyManager", bar_uri: str) -> BarConfig:
    """Return a bar's solver inputs.

    Raises
    ------
    MissingCatalogValue
        If the bar or its material lacks a value.
    """
    area = _require(om, bar_uri, "hasOriginalCrossSection")
    material = _require(
        om, material_of(om, bar_uri),
        "hasWaveSpeed", "hasElasticModulus", "hasDensity",
    )
    return BarConfig(
        wave_speed=material["hasWaveSpeed"],
        elastic_modulus=material["hasElasticModulus"],
        area=area["hasOriginalCrossSection"],
        density=material["hasDensity"],
    )


def read_yield_strength(om: "OntologyManager", material_uri: str) -> float | None:
    """Return a material's yield strength in Pa, ``None`` when absent."""
    return read_si(om, material_uri, "hasYieldStrength")["hasYieldStrength"]


def read_material(om: "OntologyManager", material_uri: str) -> MaterialProperties:
    """Return a specimen material's solver inputs.

    The Taylor-Quinney coefficient falls back to the solver's default; the
    elastic modulus may be absent, which drops the elastic part.

    Raises
    ------
    MissingCatalogValue
        If the density, specific heat or melting point is absent.
    """
    thermal = _require(
        om, material_uri, "hasDensity", "hasSpecificHeat", "hasMeltingPoint")
    optional = read_si(
        om, material_uri, "hasElasticModulus", "hasTaylorQuinneyCoefficient")
    modulus = optional["hasElasticModulus"]
    beta = optional["hasTaylorQuinneyCoefficient"]
    return MaterialProperties(
        density=thermal["hasDensity"],
        specific_heat=thermal["hasSpecificHeat"],
        melting_point=thermal["hasMeltingPoint"],
        elastic_modulus=None if modulus is None
        else om.domain_queries.convert_si_to_unit(modulus, "unit:MegaPA"),
        **({} if beta is None else {"beta": beta}),
    )


def card_law(run: "CalibrationRunSummary", material: MaterialProperties) -> FlowLaw:
    """Return a calibration run's parameter card as a stress source.

    Works for any model of the registry and for single-seed, ensemble and
    fit runs alike: the run listing has resolved the model and read its
    parameters.

    Parameters
    ----------
    run : CalibrationRunSummary
        One row of ``CalibrationBrowseQueries.list_runs_for_material``.
    material : MaterialProperties
        The specimen material; gives the temperatures behind ``T*``.

    Raises
    ------
    ValueError
        If the card lacks a parameter or its reference strain rate.  The
        rate has no safe default: at 1 /s instead of 1700 /s the SS316
        Johnson-Cook card reads 50 % high.
    """
    if run.reference_strain_rate is None:
        raise ValueError(f"{run.run_name} has no reference strain rate")
    return FlowLaw(
        get_model(run.model_key), dict(run.jc_params),
        ModelContext(
            edot_ref=run.reference_strain_rate,
            T_room=material.T_room, T_melt=material.melting_point,
        ),
    )
