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

Today: specimens (:mod:`dynamat.services.specimens`).  Other forms
follow the same pattern.

Related Modules
---------------
- :mod:`dynamat.services.specimens` -- :func:`save_specimen`,
  :func:`specimen_values`, :class:`SaveResult`
- :mod:`dynamat.services.cli` -- the ``dynamat specimen create | update
  | export`` command (dry run by default, ``--apply`` to write)
"""

from __future__ import annotations

from .specimens import SaveResult, save_specimen, specimen_values

__all__ = ["SaveResult", "save_specimen", "specimen_values"]
