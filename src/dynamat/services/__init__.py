"""
Headless services: write records under the same rules the GUI forms enforce.

Role
----
Qt-free entry points for agents, CLIs and scripts that create or edit
platform records without the desktop application.  Each service runs
the ontology's ``gui:`` form rules (:mod:`dynamat.ontology.rules`), the
shared provenance stamps (:mod:`dynamat.ontology.provenance`) and the
save gate (:class:`~dynamat.ontology.input_contract.InputContract`), so
a record written here is the record the form would have written.  The
rule TTLs in ``ontology/constraints/`` stay the single source of truth.

Today: specimens (:mod:`dynamat.services.specimens`), SHPB
compression tests (:mod:`dynamat.services.shpb_tests`, setup and
analysis stages), catalog individuals (:mod:`dynamat.services.catalog`,
every ``gui:allowsUserCreation`` class: the catalog editor's save) and
geometry designs (:mod:`dynamat.services.designs`, lattice and
monolithic).  Other forms follow the same pattern.

Related Modules
---------------
- :mod:`dynamat.services.specimens` -- :func:`save_specimen`,
  :func:`specimen_values`, :class:`SaveResult`
- :mod:`dynamat.services.shpb_tests` -- :func:`save_shpb_test`,
  :class:`RawInput`, :class:`SHPBSaveResult`
- :mod:`dynamat.services.catalog` -- :func:`save_individual`,
  :func:`individual_values`, :class:`CatalogSaveResult`
- :mod:`dynamat.services.designs` -- :func:`save_design`,
  :func:`design_values`, :class:`DesignSaveResult`
- :mod:`dynamat.services._form_values` -- value normalisation and rule
  derivation, shared by all four
- :mod:`dynamat.services.cli` -- the ``dynamat specimen create | update
  | export`` command (dry run by default, ``--apply`` to write)
- :mod:`dynamat.services.shpb_cli` -- ``dynamat shpb setup | analyze``
- :mod:`dynamat.services.catalog_cli` -- ``dynamat catalog create |
  update | export | fields``
- :mod:`dynamat.services.design_cli` -- ``dynamat design create |
  update | export | fields``
"""

from __future__ import annotations

from .catalog import CatalogSaveResult, individual_values, save_individual
from .designs import DesignSaveResult, design_values, save_design
from .shpb_tests import RawInput, SHPBSaveResult, save_shpb_test
from .specimens import SaveResult, save_specimen, specimen_values

__all__ = [
    "CatalogSaveResult", "DesignSaveResult", "RawInput", "SHPBSaveResult", "SaveResult",
    "design_values", "individual_values", "save_design", "save_individual",
    "save_shpb_test", "save_specimen", "specimen_values",
]
