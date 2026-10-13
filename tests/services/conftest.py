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
- ``dyn:User`` -- ``dyn:User_SvcTester``, the saving user
- ``dyn:Material`` / ``dyn:hasMaterialCode`` / ``dyn:isExportControlled``
  -- ``dyn:SvcAlloy`` (``SVCA``, open), ``dyn:SvcControlled`` (``SVCX``)
- ``dyn:SpecimenBatchID`` -- ``dyn:SvcBatch``, populates the material
- ``dyn:PhaseDescription`` -- ``dyn:SvcPhases``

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
