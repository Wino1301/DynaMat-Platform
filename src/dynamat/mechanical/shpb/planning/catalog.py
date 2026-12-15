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
- ``dyn:hasYieldStrength``, ``dyn:hasHardeningConstant``,
  ``dyn:hasHardeningExponent`` — the power law of a material without a card
- ``dc:source``, ``dc:bibliographicCitation`` — which values of these make
  one power law
- ``dyn:hasValueRole``, ``dyn:hasValueRoleOrder`` — which of several
  values ranks first
- ``dyn:hasOriginalLength``, ``dyn:hasOriginalDiameter``,
  ``dyn:hasOriginalCrossSection`` — bar and striker geometry
- ``dyn:hasReferenceStrainRate`` — read by the run listing, required here

Related Modules
---------------
- :mod:`dynamat.ontology.query.shpb_domain_queries` — the value reads.
- :mod:`dynamat.ontology.query.calibration_browse_queries` — lists the
  calibration runs (:class:`CalibrationRunSummary`) a card comes from.
- :mod:`.shot` — consumes what this module builds.

Notes
-----
**A power law is one reference's values** (:func:`power_laws`).  The other
readers here take each property's best-ranked value on its own, which may
pair a hardening constant of one paper with an exponent of another.  The
power law groups its values by citation instead (the source, without
one); text after a semicolon is a note on one value, such as its range,
and not part of the reference.  K and n must come from one reference; a
reference without its own yield strength takes the material's best-ranked
one, and says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from rdflib import Namespace, URIRef

from dynamat.models.calibration.pinn.forward.inputs import (
    BarConfig, MaterialProperties,
)
from dynamat.models.constitutive import (
    FlowLaw, ModelContext, PowerLaw, StressSource, get_model,
)
from dynamat.ontology.query import extract_quantity_value_dict, is_quantity_value_bnode
from dynamat.ontology.query.quantity_helpers import measurement_rank
from dynamat.ontology.value_roles import entry_role, role_from, role_order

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


#: Material URI and diameter (mm, rounded) of a bar or striker.
Family = tuple[str, float]


def bar_family(om: "OntologyManager", uri: str) -> Family:
    """Return the material and diameter that group bars and strikers.

    Strikers of one family follow one launch law, and a striker's pulse is
    known for bars of its own family.

    Raises
    ------
    MissingCatalogValue
        If the entry lacks either.
    """
    diameter = read_si(om, uri, "hasOriginalDiameter")["hasOriginalDiameter"]
    if diameter is None:
        raise MissingCatalogValue(uri, ("hasOriginalDiameter",))
    return material_of(om, uri), round(
        om.domain_queries.convert_si_to_unit(diameter, "unit:MilliM"), 2)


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


def _modulus(om: "OntologyManager", material_uri: str) -> float | None:
    """Elastic modulus in MPa, the solver's unit for the specimen."""
    modulus = read_si(om, material_uri, "hasElasticModulus")["hasElasticModulus"]
    return None if modulus is None else _to_mpa(om, modulus)


def _to_mpa(om: "OntologyManager", pascals: float) -> float:
    return om.domain_queries.convert_si_to_unit(pascals, "unit:MegaPA")


def read_material(
    om: "OntologyManager", material_uri: str, heating: bool = True,
) -> MaterialProperties:
    """Return a specimen material's solver inputs.

    The Taylor-Quinney coefficient falls back to the solver's default; the
    elastic modulus may be absent, which drops the elastic part.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    material_uri : str
        Specimen material.
    heating : bool, default True
        ``False`` for a flow stress without temperature
        (:func:`power_law`): the specimen stays at room temperature and no
        thermal value is needed.

    Raises
    ------
    MissingCatalogValue
        With *heating*, if the density, specific heat or melting point is
        absent.
    """
    if not heating:
        return MaterialProperties.unheated(_modulus(om, material_uri))
    thermal = _require(
        om, material_uri, "hasDensity", "hasSpecificHeat", "hasMeltingPoint")
    beta = read_si(
        om, material_uri, "hasTaylorQuinneyCoefficient",
    )["hasTaylorQuinneyCoefficient"]
    return MaterialProperties(
        density=thermal["hasDensity"],
        specific_heat=thermal["hasSpecificHeat"],
        melting_point=thermal["hasMeltingPoint"],
        elastic_modulus=_modulus(om, material_uri),
        **({} if beta is None else {"beta": beta}),
    )


_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_POWER_LAW_VALUES = ("hasYieldStrength", "hasHardeningConstant", "hasHardeningExponent")


@dataclass(frozen=True)
class CatalogPowerLaw:
    """One reference's hardening values on a material, as a flow stress.

    Attributes
    ----------
    reference : str
        Citation of the hardening constant and exponent, or their source
        when they have none.
    law : PowerLaw
        MPa.
    yield_reference : str or None
        Reference of the yield strength when it is another one: the
        material's best-ranked, taken because *reference* gives none.
    """

    reference: str
    law: PowerLaw
    yield_reference: str | None = None


@dataclass(frozen=True)
class _Value:
    reference: str
    order: tuple[int, int, int, str]    # measurement_rank: as every reader ranks
    si: float


def _reference(value: dict) -> str:
    """The reference a catalog value belongs to (see the module notes)."""
    citation = value.get("citation", "").split(";")[0].strip()
    return citation or value.get("source") or "no source"


def _catalog_values(om: "OntologyManager", uri: str, prop: str) -> list[_Value]:
    """Every value of *prop* on *uri*, in SI from its own unit, best first.

    Ranked by :func:`~dynamat.ontology.query.quantity_helpers.measurement_rank`
    (the value role in the property's read order, then the source), as
    :meth:`SHPBDomainQueries.get_property_value` ranks them, so the first
    is the value every other reader takes.
    """
    subject = URIRef(str(om.namespace_manager.resolve_prefixed_uri(uri)))
    roles, entry = role_order(om.graph, _DYN[prop]), entry_role(om.graph, _DYN[prop])
    found = []
    for node in om.graph.objects(subject, _DYN[prop]):
        if not is_quantity_value_bnode(om.graph, node):
            continue
        value = extract_quantity_value_dict(om.graph, node)
        if "value" not in value:
            continue
        si = (om.domain_queries.convert_value_to_si(value["value"], value["unit"])
              if value.get("unit")
              else om.domain_queries.convert_property_to_si(value["value"], prop))
        role = role_from(value.get("role"), value.get("source"), entry)
        order = measurement_rank(role, value.get("source"), value["value"], roles)
        found.append(_Value(_reference(value), order, si))
    return sorted(found, key=lambda v: v.order)


def power_laws(om: "OntologyManager", material_uri: str) -> list[CatalogPowerLaw]:
    """Return a material's power laws, one per reference that gives K and n.

    In the order of their hardening constants: best-ranked value first
    (:func:`~dynamat.ontology.query.quantity_helpers.measurement_rank`).

    Raises
    ------
    MissingCatalogValue
        If the material lacks a yield strength, hardening constant or
        exponent altogether.
    ValueError
        If no reference gives both the constant and the exponent, or a
        value is out of the law's range.
    """
    yields, constants, exponents = (
        _catalog_values(om, material_uri, prop) for prop in _POWER_LAW_VALUES)
    missing = tuple(prop for prop, found in zip(
        _POWER_LAW_VALUES, (yields, constants, exponents)) if not found)
    if missing:
        raise MissingCatalogValue(material_uri, missing)

    def own(values: list[_Value], reference: str) -> _Value | None:
        return next((v for v in values if v.reference == reference), None)

    laws = []
    for constant in constants:
        if any(law.reference == constant.reference for law in laws):
            continue                    # a second constant of one reference
        exponent = own(exponents, constant.reference)
        if exponent is None:
            continue
        strength = own(yields, constant.reference)
        borrowed = strength is None
        strength = strength or yields[0]
        laws.append(CatalogPowerLaw(
            reference=constant.reference,
            law=PowerLaw(
                yield_strength=_to_mpa(om, strength.si),
                hardening_constant=_to_mpa(om, constant.si),
                hardening_exponent=exponent.si,
            ),
            yield_reference=strength.reference if borrowed else None,
        ))
    if not laws:
        name = om.namespace_manager.extract_local_name(str(material_uri))
        raise ValueError(
            f"the hardening constant and exponent of {name} come from different "
            f"references: enter both from one")
    return laws


def power_law(
    om: "OntologyManager", material_uri: str, reference: str | None = None,
) -> PowerLaw:
    """Return one of a material's power laws as a stress source.

    For a material without a calibration card.  Read the module notes of
    :mod:`dynamat.models.constitutive.power_law` on which values fit.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    material_uri : str
        Specimen material.
    reference : str or None, optional
        Which one (:attr:`CatalogPowerLaw.reference`).  Default: the first
        of :func:`power_laws`.

    Raises
    ------
    MissingCatalogValue, ValueError
        As :func:`power_laws`; ``ValueError`` too if no law has *reference*.
    """
    laws = power_laws(om, material_uri)
    if reference is None:
        return laws[0].law
    for law in laws:
        if law.reference == reference:
            return law.law
    raise ValueError(f"the catalog holds no power law of {reference}")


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

def flow_stress(
    om: "OntologyManager", material_uri: str,
    run: "CalibrationRunSummary | None" = None, reference: str | None = None,
) -> tuple[MaterialProperties, StressSource]:
    """Return a specimen material and its flow stress, as a matching pair.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    material_uri : str
        Specimen material.
    run : CalibrationRunSummary or None, optional
        The run whose card to use.  Default: the catalog's power law, which
        knows no temperature, so the material needs no thermal values.
    reference : str or None, optional
        Without a run: which power law (:func:`power_law`).

    Raises
    ------
    MissingCatalogValue, ValueError
        As :func:`read_material`, :func:`card_law` and :func:`power_law`.
    """
    if run is None:
        return (read_material(om, material_uri, heating=False),
                power_law(om, material_uri, reference))
    material = read_material(om, material_uri)
    return material, card_law(run, material)
