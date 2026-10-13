"""
RDF writers for specimen / test instances and catalog individuals.

Role
----
Persistence layer for every user-authored artefact the GUI produces:
specimen + test TTL files under ``user_data/specimens/`` and catalog
individuals (materials, equipment, users) under
``user_data/individuals/`` and ``src/dynamat/ontology/class_individuals/``.
The two writer classes are thin workflow orchestrators; all RDF
plumbing — URI resolution, scalar → RDF coercion,
``qudt:QuantityValue`` BNode construction, typed-decimal serialisation,
the SHACL save gate (:func:`rdf_core.validate_graph`) — is delegated to
:mod:`rdf_core`.

Ontology Terms
--------------
- ``owl:NamedIndividual`` — canonical type tag added by
  :class:`IndividualWriter`.
- ``qudt:QuantityValue`` — measurement pattern emitted for every
  numeric property through :func:`rdf_core.create_quantity_value`.
- ``sh:Violation``, ``sh:Warning``, ``sh:Info`` — SHACL severities
  surfaced by the writers' shared save gate.
- No specific ``dyn:`` class URIs are hard-coded; both writers are
  class-agnostic and resolve the target class from caller arguments.

Related Modules
---------------
- :mod:`dynamat.ontology.manager.OntologyManager` — upstream; supplies
  the ontology graph, namespace registry, and SHACL shapes.
- :mod:`dynamat.ontology.input_contract` — the SHACL engine behind
  :func:`rdf_core.validate_graph`, the save gate every writer calls
  before writing; blocking violations abort the save.
- :mod:`dynamat.ontology.query.instance_query_builder` — reader
  counterpart; round-tripping is covered by
  ``TestRoundTripWithQueryBuilder`` in
  ``tests/gui/parsers/test_instance_writer.py``.
- :mod:`dynamat.gui.widgets.forms.individual_manager` — sole GUI
  consumer of :class:`IndividualWriter` (class-combo + form flow).
- :mod:`dynamat.gui.widgets.shpb.pages` — primary GUI consumers of
  :class:`InstanceWriter`, composing multi-instance graphs through
  :func:`rdf_core.add_value_to_graph` directly.

Architecture
------------
::

    form data  ──►  InstanceWriter  ──►  in-memory graph
                    IndividualWriter       │
                                           ▼
                                      rdf_core
                                (URI resolve, value dispatch,
                                 QV BNodes, validation graph,
                                 xsd:double-typed serialisation)
                                           │
                                           ▼
                                      TTL on disk

Public API
----------
>>> from dynamat.gui.parsers import InstanceWriter, IndividualWriter, rdf_core

Notes
-----
- :class:`InstanceWriter` overwrites its target file every save and
  validates through SHACL before writing.  :class:`IndividualWriter`
  appends to the target file and refuses to overwrite an existing
  ``owl:NamedIndividual`` with the same URI.
- Both writers serialise through :func:`rdf_core.save_graph`, which
  post-processes bare decimal literals to ``xsd:double`` typed form —
  direct ``Graph.serialize`` would leave them as ``xsd:decimal`` and
  trip downstream numeric shapes.
"""

from __future__ import annotations

import importlib
from typing import Any

#: Re-exported symbol -> the submodule that defines it.  Materialised
#: lazily (:pep:`562`) because the writer stack is heavy: importing the
#: five writers loads ~330 more modules than ``rdf_core`` alone,
#: including the :mod:`dynamat.lattice_generation` pipeline the model
#: writers use (measured 2026-09-30; no PyQt6 since SHACL validation
#: moved out of :mod:`dynamat.gui.core`).  Headless consumers
#: (:mod:`dynamat.models.calibration.io.ttl_writer`,
#: :mod:`dynamat.mechanical.shpb.io.results_graph_builder`,
#: :mod:`dynamat.ontology.query.reference_check`) import only
#: ``rdf_core`` — an eager facade here made them pay for the whole
#: writer stack.
_SYMBOL_MODULES = {
    "InstanceWriter": ".instance_writer",
    "IndividualWriter": ".individual_writer",
    "GeometryDesignWriter": ".geometry_design_writer",
    "ManufacturingModelWriter": ".model_writer",
    "FEAModelWriter": ".model_writer",
    "GenerationResult": ".model_writer",
}

_SUBMODULES = frozenset({"rdf_core", "lattice_writer_helpers"})


def __getattr__(name: str) -> Any:
    """Materialise a writer or submodule on first access."""
    if name in _SYMBOL_MODULES:
        value = getattr(importlib.import_module(_SYMBOL_MODULES[name], __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    'InstanceWriter',
    'IndividualWriter',
    'GeometryDesignWriter',
    'ManufacturingModelWriter',
    'FEAModelWriter',
    'GenerationResult',
    'rdf_core',
    'lattice_writer_helpers',
]
