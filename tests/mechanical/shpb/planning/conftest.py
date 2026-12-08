"""A small catalog for the shot planner, added to the session's ontology.

Materials and bars live in the data tree, which CI does not have.  The
``planner_catalog`` fixture parses its own entries (``dyn:PT_*``) into the
shared graph and removes them afterwards.
"""

from __future__ import annotations

import pytest
from rdflib import Graph

_PREFIXES = """@prefix dc: <http://purl.org/dc/terms/> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

"""


def _qv(value: float, unit: str) -> str:
    return (f'[ a qudt:QuantityValue ; dc:source "Literature" ; '
            f'qudt:numericValue "{value}"^^xsd:double ; qudt:unit unit:{unit} ]')


def _bar(name: str, kind: str, material: str, diameter: float, length: float) -> str:
    return f"""dyn:{name} a dyn:{kind} ;
    dyn:hasMaterial dyn:{material} ;
    dyn:hasOriginalDiameter {_qv(diameter, "MilliM")} ;
    dyn:hasOriginalLength {_qv(length, "MilliM")} ;
    dyn:hasOriginalCrossSection {_qv(71.25, "MilliM2")} .

"""


_CATALOG = _PREFIXES + f"""dyn:PT_Steel a dyn:Material ;
    dyn:hasDensity {_qv(8.0, "GM-PER-CentiM3")} ;
    dyn:hasWaveSpeed {_qv(5000.0, "M-PER-SEC")} ;
    dyn:hasElasticModulus {_qv(200000.0, "MegaPA")} ;
    dyn:hasYieldStrength {_qv(415.0, "MegaPA")} .

dyn:PT_OtherSteel a dyn:Material .

dyn:PT_NoCard a dyn:Material ;
    dyn:hasElasticModulus {_qv(70000.0, "MegaPA")} ;
    dyn:hasYieldStrength {_qv(300.0, "MegaPA")} ;
    dyn:hasHardeningConstant {_qv(1000.0, "MegaPA")} ;
    dyn:hasHardeningExponent {_qv(0.5, "UNITLESS")} .

dyn:PT_Sample a dyn:Material ;
    dyn:hasDensity {_qv(7.944, "GM-PER-CentiM3")} ;
    dyn:hasSpecificHeat {_qv(500.0, "J-PER-KiloGM-K")} ;
    dyn:hasMeltingPoint {_qv(1375.0, "DEG_C")} ;
    dyn:hasElasticModulus {_qv(193000.0, "MegaPA")} .

""" + "".join((
    _bar("PT_IncidentBar", "IncidentBar", "PT_Steel", 9.525, 2438.4),
    _bar("PT_Striker18", "StrikerBar", "PT_Steel", 9.525, 457.2),
    _bar("PT_Striker12", "StrikerBar", "PT_Steel", 9.525, 304.8),
    _bar("PT_StrikerThin", "StrikerBar", "PT_Steel", 6.35, 304.8),
    _bar("PT_StrikerOther", "StrikerBar", "PT_OtherSteel", 9.525, 304.8),
    "dyn:PT_StrikerBare a dyn:StrikerBar .\n",
))


@pytest.fixture
def planner_catalog(ontology_manager):
    """The session's ``OntologyManager`` with the ``dyn:PT_*`` entries in it."""
    added = Graph().parse(data=_CATALOG, format="turtle")
    for triple in added:
        ontology_manager.graph.add(triple)
    yield ontology_manager
    for triple in added:
        ontology_manager.graph.remove(triple)
