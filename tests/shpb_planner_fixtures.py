"""A small SHPB lab for the shot planner's tests: catalog, gun, campaign.

Materials, bars and records live in the data tree, which CI does not have.
``planner_catalog`` adds its own entries (``dyn:PT_*``) to the session's
ontology; ``campaign`` fires ten simulated shots of a known material with a
known gun and writes them to disk as specimens, records and processed
signals.  The conftest of a test package that needs them imports them.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest
from rdflib import Graph

from dynamat.mechanical.shpb.planning import (
    LaunchCurve, LaunchHistory, PulseRamps, ShotSetup, flow_stress, read_bar,
)
from dynamat.models.calibration.pinn.forward.inputs import SpecimenGeometry

PSI = 6894.757293168361
LENGTH, RAMPS = 0.4572, PulseRamps(30e-6, 40e-6)
GUN = LaunchCurve(scale=1.0e-3, offset=3.0e4, striker_length=LENGTH, spread=0.0,
                  pressure_range=(0.0, 1e6), n_shots=0, basis="striker")

_PREFIXES = """@prefix dc: <http://purl.org/dc/terms/> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

"""


def quantity(value: float, unit: str) -> str:
    """A ``qudt:QuantityValue`` in Turtle."""
    return (f'[ a qudt:QuantityValue ; dc:source "Literature" ; '
            f'qudt:numericValue "{value}"^^xsd:double ; qudt:unit unit:{unit} ]')


def _bar(name: str, kind: str, material: str, diameter: float, length: float) -> str:
    return f"""dyn:{name} a dyn:{kind} ;
    dyn:hasMaterial dyn:{material} ;
    dyn:hasOriginalDiameter {quantity(diameter, "MilliM")} ;
    dyn:hasOriginalLength {quantity(length, "MilliM")} ;
    dyn:hasOriginalCrossSection {quantity(71.25, "MilliM2")} .

"""


_CATALOG = _PREFIXES + f"""dyn:PT_Steel a dyn:Material ;
    dyn:hasDensity {quantity(8.0, "GM-PER-CentiM3")} ;
    dyn:hasWaveSpeed {quantity(5000.0, "M-PER-SEC")} ;
    dyn:hasElasticModulus {quantity(200000.0, "MegaPA")} ;
    dyn:hasYieldStrength {quantity(415.0, "MegaPA")} .

dyn:PT_OtherSteel a dyn:Material .

dyn:PT_NoCard a dyn:Material ;
    dyn:hasElasticModulus {quantity(70000.0, "MegaPA")} ;
    dyn:hasYieldStrength {quantity(300.0, "MegaPA")} ;
    dyn:hasHardeningConstant {quantity(1000.0, "MegaPA")} ;
    dyn:hasHardeningExponent {quantity(0.5, "UNITLESS")} .

dyn:PT_Sample a dyn:Material ;
    dyn:hasDensity {quantity(7.944, "GM-PER-CentiM3")} ;
    dyn:hasSpecificHeat {quantity(500.0, "J-PER-KiloGM-K")} ;
    dyn:hasMeltingPoint {quantity(1375.0, "DEG_C")} ;
    dyn:hasElasticModulus {quantity(193000.0, "MegaPA")} .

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
    """The session's ``OntologyManager`` with the ``dyn:PT_*`` entries in it.

    The per-class instance lists are dropped on the way in and out: a list
    another test asked for first has no ``dyn:PT_*`` entry, and one made here
    would offer them to the tests after.
    """
    added = Graph().parse(data=_CATALOG, format="turtle")
    for triple in added:
        ontology_manager.graph.add(triple)
    ontology_manager.domain_queries.clear_caches()
    yield ontology_manager
    for triple in added:
        ontology_manager.graph.remove(triple)
    ontology_manager.domain_queries.clear_caches()


def write_specimen(folder, name, material="PT_NoCard", size=None):
    size = size or (f"    dyn:hasOriginalHeight {quantity(6.35, 'MilliM')} ;\n"
                    f"    dyn:hasOriginalDiameter {quantity(6.35, 'MilliM')} ;\n")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_specimen.ttl").write_text(
        f"{_PREFIXES}dyn:{name} a dyn:Specimen ;\n{size}"
        f"    dyn:hasMaterial dyn:{material} ;\n"
        f'    dyn:hasSpecimenID "{name.replace("_", "-")}"^^xsd:string .\n',
        encoding="utf-8")


def write_test(folder, name, pressure, response, *, striker="PT_Striker18", extra=""):
    pressure = "" if pressure is None else (
        f"    dyn:hasStrikerLaunchPressure {quantity(pressure / PSI, 'PSI')} ;\n")
    (folder / f"{name}_SHPBTest.ttl").write_text(
        f"{_PREFIXES}dyn:{name}_SHPBTest a dyn:SHPBCompression ;\n"
        f"    dyn:hasIncidentBar dyn:PT_IncidentBar ;\n{pressure}{extra}"
        f"    dyn:hasStrikerBar dyn:{striker} ;\n"
        f'    dyn:hasTestDate "2026-10-01"^^xsd:date ;\n'
        f"    dyn:performedOn dyn:{name} .\n", encoding="utf-8")
    (folder / "processed").mkdir(exist_ok=True)
    if response is not None:
        pd.DataFrame({
            "time_windowed": response.time * 1e3,
            "incident_windowed": -response.incident,
            "reflected_windowed": -response.reflected,
            "transmitted_windowed": -response.transmitted,
            "true_strain_3w": response.strain,
            "true_strain_rate_3w": response.strain_rate,
            "true_stress_1w": response.stress,
        }).to_parquet(folder / "processed" / f"{name}_SHPBTest_processed.parquet")


@pytest.fixture
def campaign(planner_catalog, tmp_path):
    """Ten shots of ``PT_NoCard`` at 20 to 65 psi, and their history."""
    om, root = planner_catalog, tmp_path / "specimens"
    material, law = flow_stress(om, "dyn:PT_NoCard")
    setup = ShotSetup(
        bar=read_bar(om, "dyn:PT_IncidentBar"), striker_length=LENGTH,
        specimen=SpecimenGeometry(6.35e-3, math.pi * 3.175e-3 ** 2),
        material=material, source=law, ramps=RAMPS, launch=GUN)
    for i in range(10):
        name, pressure = f"PT_S{i:02d}", (20.0 + 5.0 * i) * PSI
        write_specimen(root / name, name)
        write_test(root / name, name, pressure,
                   setup.respond(GUN.velocity(pressure), n_eval=2000))
    return om, LaunchHistory(om, [root]), root


def choose(combo, name: str) -> None:
    """Select the entry whose URI ends in *name*."""
    for i in range(combo.count()):
        if str(combo.itemData(i) or "").endswith(f"#{name}"):
            combo.setCurrentIndex(i)
            return
    raise AssertionError(f"{name} is not offered")
