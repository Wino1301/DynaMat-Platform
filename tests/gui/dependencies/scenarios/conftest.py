"""
Fixtures for the form-rule scenario baseline: isolated data tree + drivers.

Role
----
Gives the scenario tests an ontology they fully control.  Every
``Config`` data root (syncable and restricted: specimens, individuals,
batches, ...) is redirected to a temp tree for the lifetime of each test
module, so neither the ontology load nor the generation
engine's specimen-root scan ever reads the real user data tree.  The
tree holds only the synthetic catalog and seeded specimen folders from
``rule_scenarios``.

The :func:`driver` fixture is the Qt / headless parity check: it is
parametrised over :data:`DRIVERS` (``qt`` and ``headless``), so every
scenario runs once per registered driver with the same expectation.

Ontology Terms
--------------
- ``dyn:Material``, ``dyn:StrikerBar``, ``dyn:IncidentBar``,
  ``dyn:SpecimenBatchID``, ``dyn:PhaseDescription`` -- synthetic catalog
  individuals written into the isolated individuals directory.

Related Modules
---------------
- ``rule_scenario_qt_driver`` -- the Qt driver (real form +
  ``DependencyManager``).
- ``rule_scenario_headless_driver`` -- the headless driver
  (``RuleEvaluator``, the save gate's executor).
- ``rule_scenarios`` -- synthetic catalog TTL, seeded folders, scenarios.
- ``test_specimen_form_id_lock`` -- also uses the isolated tree, to drive
  the real ``SpecimenFormWidget`` (the page that locks a loaded ID).
- :mod:`dynamat.config` -- the roots patched here (precedent:
  ``routed_roots`` in ``tests/integration/test_export_control_boundary.py``).

Notes
-----
Adding a driver: implement ``rule_scenario_spec.RuleDriver`` and add
one entry to :data:`DRIVERS`.  Every scenario, reordering and load-path
check then runs against it with identical expectations, minus what the
driver declares it does not model (``unsupported`` / ``skips``).

The helper modules are imported by bare name, so this directory is put
on ``sys.path`` (the suite runs ``--import-mode=importlib``, which adds
nothing; the root conftest uses the same mechanism for ``tools``).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import dynamat.config as _cfg  # noqa: E402

from rule_scenarios import SEEDED_SPECIMEN_FOLDERS, SYNTHETIC_INDIVIDUALS_TTL  # noqa: E402

# Every Config data root, redirected for one test module's lifetime.
# Module scope, not package: this directory has no __init__.py, so a
# "package" fixture would outlive it and leak the redirect (and a
# synthetic-only session ``ontology_manager``) into later test files.
# Paths are relative to the temp tree.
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


@pytest.fixture(scope="module")
def scenario_data_tree(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Redirect every data root to a seeded temp tree for this test module.

    Yields
    ------
    pathlib.Path
        Root of the temp tree (synthetic individuals + seeded specimen
        folders, nothing else).
    """
    root = tmp_path_factory.mktemp("rule-scenario-data")
    # Patch the Config CLASS only: ``config`` is a plain ``Config()`` with
    # no instance attributes, so it reads the patched class values.
    # Patching the instance after the class would record the already-
    # patched class value as the instance's "old" value, and undo would
    # leave the temp paths on the instance for the rest of the session.
    assert not _ROOT_ATTRS & set(vars(_cfg.config)), "config carries instance-level roots"
    with pytest.MonkeyPatch.context() as mp:
        for attr, rel in _DATA_ROOTS.items():
            path = root / rel
            path.mkdir(parents=True, exist_ok=True)
            mp.setattr(_cfg.Config, attr, path)
        # Derived from USER_INDIVIDUALS_DIR at class creation; absent here.
        mp.setattr(
            _cfg.Config, "QUDT_UNITS_EXTENSION",
            root / "data" / "individuals" / "qudt_units_extension.ttl",
        )

        (root / "data" / "individuals" / "scenario_catalog.ttl").write_text(
            SYNTHETIC_INDIVIDUALS_TTL, encoding="utf-8",
        )
        for attr, folder in SEEDED_SPECIMEN_FOLDERS:
            (root / _DATA_ROOTS[attr] / folder).mkdir()
        yield root


@pytest.fixture(scope="module")
def scenario_ontology_manager(scenario_data_tree: Path) -> Any:
    """One OntologyManager per test module over the shipped ontology + synthetic catalog.

    Module-scoped (one ~1 s load) and separate from the session
    ``ontology_manager``, which loads the developer's real individuals.
    """
    from dynamat.ontology import OntologyManager

    return OntologyManager()


# Driver registry: name -> factory(ontology_manager, qtbot) -> RuleDriver.
def _qt_driver(ontology_manager: Any, qtbot: Any) -> Any:
    from rule_scenario_qt_driver import QtRuleDriver

    return QtRuleDriver(ontology_manager, qtbot.addWidget)


def _headless_driver(ontology_manager: Any, qtbot: Any) -> Any:
    from rule_scenario_headless_driver import HeadlessRuleDriver

    return HeadlessRuleDriver(ontology_manager)


DRIVERS: dict[str, Callable[[Any, Any], Any]] = {
    "qt": _qt_driver,
    "headless": _headless_driver,
}


@pytest.fixture(params=sorted(DRIVERS))
def driver(request: pytest.FixtureRequest, scenario_ontology_manager: Any, qtbot: Any) -> Any:
    """A fresh rule driver per test, once for every entry in :data:`DRIVERS`."""
    return DRIVERS[request.param](scenario_ontology_manager, qtbot)
