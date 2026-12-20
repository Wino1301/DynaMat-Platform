"""
Fixtures for the headless save-service tests: an isolated data tree.

Role
----
Redirects every ``Config`` data root to a temporary tree seeded with a
small synthetic catalog (a user, an open and an export-controlled
material, a batch, a phase description) and builds one
:class:`OntologyManager` over the shipped ontology plus that catalog.
Nothing reads or writes the developer's real data tree.

Ontology Terms
--------------
- ``dyn:User`` -- ``dyn:User_SvcTester``, the saving user, and
  ``dyn:User_ErwinCazares``, the operator the frozen SHPB record names
- ``dyn:Material`` / ``dyn:hasMaterialCode`` / ``dyn:isExportControlled``
  -- ``dyn:SvcAlloy`` (``SVCA``, open), ``dyn:SvcControlled`` (``SVCX``)
- ``dyn:SpecimenBatchID`` -- ``dyn:SvcBatch``, populates the material
- ``dyn:PhaseDescription`` -- ``dyn:SvcPhases`` (``SvcAlloy`` / ``SS316``,
  open) and ``dyn:SvcControlledPhases`` (``SvcAlloy`` / ``SvcControlled``:
  routes a lattice design to the restricted tree)
- SHPB equipment with the URIs the frozen ``tests/fixtures/DYNML-SS316-0040``
  test names (synthetic values, the lab's geometry): ``dyn:C350_Maraging``,
  ``dyn:SS316``, the SC350 striker / incident / transmission bars,
  ``dyn:StrainGauge_SHPB_001`` / ``_002``, ``dyn:PulseShaper_CU101_3mm_381um``
  (:data:`SHPB_CATALOG_TTL`)

Related Modules
---------------
- :mod:`dynamat.services.specimens` -- the code under test.
- ``tests/gui/dependencies/scenarios/conftest.py`` -- the same root
  redirect for the rule scenarios.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import dynamat.config as _cfg

DYN = "https://dynamat.utep.edu/ontology#"
USER = DYN + "User_SvcTester"

# Every Config data root, redirected for one test module's lifetime
# (paths relative to the temp tree).
_DATA_ROOTS: dict[str, str] = {
    "USER_DATA_DIR": "data",
    "SPECIMENS_DIR": "data/specimens",
    "ELASTIC_DIR": "data/shpb_elastic",
    "USER_INDIVIDUALS_DIR": "data/individuals",
    "CALIBRATION_DIR": "data/calibration",
    "LATTICE_DESIGNS_DIR": "data/lattice_designs",
    "BATCHES_DIR": "data/batches",
    "RESTRICTED_DATA_DIR": "restricted",
    "RESTRICTED_SPECIMENS_DIR": "restricted/specimens",
    "RESTRICTED_INDIVIDUALS_DIR": "restricted/individuals",
    "RESTRICTED_CALIBRATION_DIR": "restricted/calibration",
    "RESTRICTED_LATTICE_DESIGNS_DIR": "restricted/lattice_designs",
    "RESTRICTED_BATCHES_DIR": "restricted/batches",
}
_ROOT_ATTRS = set(_DATA_ROOTS) | {"QUDT_UNITS_EXTENSION"}

CATALOG_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:User_SvcTester a owl:NamedIndividual, dyn:User ;
    rdfs:label "Service Tester" ;
    dyn:hasName "Service Tester" .

dyn:User_ErwinCazares a owl:NamedIndividual, dyn:User ;
    rdfs:label "Fixture Operator" ;
    dyn:hasName "Fixture Operator" .

dyn:SvcAlloy a owl:NamedIndividual, dyn:Material ;
    rdfs:label "Service Alloy" ;
    dyn:hasMaterialName "Service Alloy" ;
    dyn:hasMaterialCode "SVCA" ;
    dyn:isExportControlled false .

dyn:SvcControlled a owl:NamedIndividual, dyn:Material ;
    rdfs:label "Service Controlled Alloy" ;
    dyn:hasMaterialName "Service Controlled Alloy" ;
    dyn:hasMaterialCode "SVCX" ;
    dyn:isExportControlled true .

dyn:SvcBatch a owl:NamedIndividual, dyn:SpecimenBatchID ;
    rdfs:label "SVC-BATCH-01" ;
    dyn:hasMaterial dyn:SvcAlloy ;
    dyn:hasManufacturingMethod dyn:Machining ;
    dyn:hasManufacturedDate "2026-02-03"^^xsd:date .

dyn:SvcPhases a owl:NamedIndividual, dyn:PhaseDescription ;
    rdfs:label "Service Alloy (40%) / SS316 (60%)" ;
    dyn:hasPhase1Material dyn:SvcAlloy ;
    dyn:hasPhase1VolumeFraction "0.4"^^xsd:double ;
    dyn:hasPhase2Material dyn:SS316 ;
    dyn:hasPhase2VolumeFraction "0.6"^^xsd:double .

dyn:SvcControlledPhases a owl:NamedIndividual, dyn:PhaseDescription ;
    rdfs:label "Service Alloy (50%) / Service Controlled Alloy (50%)" ;
    dyn:hasPhase1Material dyn:SvcAlloy ;
    dyn:hasPhase1VolumeFraction "0.5"^^xsd:double ;
    dyn:hasPhase2Material dyn:SvcControlled ;
    dyn:hasPhase2VolumeFraction "0.5"^^xsd:double .
"""

_QV = "a qudt:QuantityValue ; qudt:numericValue \"{v}\"^^xsd:double ; qudt:unit unit:{u}"

# SHPB equipment named like the lab's catalog (the frozen SS316-0040 test
# references these URIs); values synthetic but of the lab's order.
SHPB_CATALOG_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:C350_Maraging a owl:NamedIndividual, dyn:Material ;
    rdfs:label "C350" ; dyn:hasMaterialName "C350" ; dyn:hasMaterialCode "SC350" ;
    dyn:isExportControlled false ;
    dyn:hasDensity [ """ + _QV.format(v="8.0825", u="GM-PER-CentiM3") + """ ] ;
    dyn:hasElasticModulus [ """ + _QV.format(v="199990.0", u="MegaPA") + """ ] ;
    dyn:hasPoissonsRatio [ """ + _QV.format(v="0.3", u="NUM") + """ ] ;
    dyn:hasSpecificHeat [ """ + _QV.format(v="450.0", u="J-PER-KiloGM-K") + """ ] ;
    dyn:hasWaveSpeed [ """ + _QV.format(v="4953.321", u="M-PER-SEC") + """ ] .

dyn:SS316 a owl:NamedIndividual, dyn:Material ;
    rdfs:label "SS316" ; dyn:hasMaterialName "SS316" ; dyn:hasMaterialCode "SS316" ;
    dyn:isExportControlled false ;
    dyn:hasDensity [ """ + _QV.format(v="7.99", u="GM-PER-CentiM3") + """ ] ;
    dyn:hasElasticModulus [ """ + _QV.format(v="193000.0", u="MegaPA") + """ ] ;
    dyn:hasPoissonsRatio [ """ + _QV.format(v="0.27", u="NUM") + """ ] ;
    dyn:hasSpecificHeat [ """ + _QV.format(v="500.0", u="J-PER-KiloGM-K") + """ ] ;
    dyn:hasWaveSpeed [ """ + _QV.format(v="5000.0", u="M-PER-SEC") + """ ] .

dyn:StrikerBar_SC350_18in_0375in a owl:NamedIndividual, dyn:StrikerBar ;
    rdfs:label "Striker SC350 18in" ; dyn:hasMaterial dyn:C350_Maraging ;
    dyn:hasOriginalLength [ """ + _QV.format(v="457.2", u="MilliM") + """ ] ;
    dyn:hasOriginalDiameter [ """ + _QV.format(v="9.525", u="MilliM") + """ ] ;
    dyn:hasOriginalCrossSection [ """ + _QV.format(v="71.25574", u="MilliM2") + """ ] .

dyn:IncidentBar_SC350_8ft_0375in a owl:NamedIndividual, dyn:IncidentBar ;
    rdfs:label "Incident SC350 8ft" ; dyn:hasMaterial dyn:C350_Maraging ;
    dyn:hasOriginalLength [ """ + _QV.format(v="2438.4", u="MilliM") + """ ] ;
    dyn:hasOriginalDiameter [ """ + _QV.format(v="9.525", u="MilliM") + """ ] ;
    dyn:hasOriginalCrossSection [ """ + _QV.format(v="71.25574", u="MilliM2") + """ ] .

dyn:TransmissionBar_SC350_6ft_0375in a owl:NamedIndividual, dyn:TransmissionBar ;
    rdfs:label "Transmission SC350 6ft" ; dyn:hasMaterial dyn:C350_Maraging ;
    dyn:hasOriginalLength [ """ + _QV.format(v="1828.8", u="MilliM") + """ ] ;
    dyn:hasOriginalDiameter [ """ + _QV.format(v="9.525", u="MilliM") + """ ] ;
    dyn:hasOriginalCrossSection [ """ + _QV.format(v="71.25574", u="MilliM2") + """ ] .

dyn:StrainGauge_SHPB_001 a owl:NamedIndividual, dyn:StrainGauge ;
    rdfs:label "SG1" ;
    dyn:hasGaugeFactor [ """ + _QV.format(v="2.06", u="NUM") + """ ] ;
    dyn:hasGaugeResistance [ """ + _QV.format(v="120.0", u="OHM") + """ ] ;
    dyn:hasCalibrationVoltage [ """ + _QV.format(v="2.0", u="V") + """ ] ;
    dyn:hasCalibrationResistance [ """ + _QV.format(v="59950.0", u="OHM") + """ ] ;
    dyn:hasDistanceFromSpecimen [ """ + _QV.format(v="1219.2", u="MilliM") + """ ] .

dyn:StrainGauge_SHPB_002 a owl:NamedIndividual, dyn:StrainGauge ;
    rdfs:label "SG2" ;
    dyn:hasGaugeFactor [ """ + _QV.format(v="2.06", u="NUM") + """ ] ;
    dyn:hasGaugeResistance [ """ + _QV.format(v="120.0", u="OHM") + """ ] ;
    dyn:hasCalibrationVoltage [ """ + _QV.format(v="2.0", u="V") + """ ] ;
    dyn:hasCalibrationResistance [ """ + _QV.format(v="59950.0", u="OHM") + """ ] ;
    dyn:hasDistanceFromSpecimen [ """ + _QV.format(v="914.4", u="MilliM") + """ ] .

dyn:PulseShaper_CU101_3mm_381um a owl:NamedIndividual, dyn:PulseShaperDisc ;
    rdfs:label "CU101 3 mm x 381 um" .
"""

# Specimen folders seeded so the allocator has something to count.
SEEDED_FOLDERS: tuple[tuple[str, str], ...] = (
    ("SPECIMENS_DIR", "DYNML-SVCA-0003"),
)


@pytest.fixture(scope="module")
def service_data_tree(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Redirect every data root to a seeded temp tree for one test module.

    Yields
    ------
    pathlib.Path
        Root of the temp tree.
    """
    root = tmp_path_factory.mktemp("service-data")
    # Patch the Config class only (see the rule-scenario conftest).
    assert not _ROOT_ATTRS & set(vars(_cfg.config)), "config carries instance-level roots"
    with pytest.MonkeyPatch.context() as mp:
        for attr, rel in _DATA_ROOTS.items():
            path = root / rel
            path.mkdir(parents=True, exist_ok=True)
            mp.setattr(_cfg.Config, attr, path)
        mp.setattr(
            _cfg.Config, "QUDT_UNITS_EXTENSION",
            root / "data" / "individuals" / "qudt_units_extension.ttl",
        )
        (root / "data" / "individuals" / "service_catalog.ttl").write_text(
            CATALOG_TTL, encoding="utf-8",
        )
        (root / "data" / "individuals" / "shpb_catalog.ttl").write_text(
            SHPB_CATALOG_TTL, encoding="utf-8",
        )
        for attr, folder in SEEDED_FOLDERS:
            (root / _DATA_ROOTS[attr] / folder).mkdir()
        yield root


@pytest.fixture(scope="module")
def service_ontology_manager(service_data_tree: Path) -> Any:
    """One OntologyManager over the shipped ontology + the synthetic catalog."""
    from dynamat.ontology import OntologyManager

    return OntologyManager()


@pytest.fixture
def specimens_dir(service_data_tree: Path) -> Path:
    """The redirected open specimens root."""
    return _cfg.config.SPECIMENS_DIR


@pytest.fixture
def restricted_specimens_dir(service_data_tree: Path) -> Path:
    """The redirected restricted specimens root."""
    return _cfg.config.RESTRICTED_SPECIMENS_DIR
