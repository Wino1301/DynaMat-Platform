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
SHACL validation-graph assembly — is delegated to :mod:`rdf_core`.

Ontology Terms
--------------
- ``owl:NamedIndividual`` — canonical type tag added by
  :class:`IndividualWriter`.
- ``qudt:QuantityValue`` — measurement pattern emitted for every
  numeric property through :func:`rdf_core.create_quantity_value`.
- ``sh:Violation``, ``sh:Warning``, ``sh:Info`` — SHACL severities
  surfaced by the :class:`InstanceWriter` save gate.
- No specific ``dyn:`` class URIs are hard-coded; both writers are
  class-agnostic and resolve the target class from caller arguments.

Related Modules
---------------
- :mod:`dynamat.ontology.manager.OntologyManager` — upstream; supplies
  the ontology graph, namespace registry, and SHACL shapes.
- :mod:`dynamat.gui.core.form_validator.SHACLValidator` — used by
  :class:`InstanceWriter` to gate saves on blocking violations.
- :mod:`dynamat.ontology.query.instance_query_builder` — reader
  counterpart; round-tripping is covered by
  ``tests/ontology/test_instance_writer_qv.py``.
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

from .instance_writer import InstanceWriter
from .individual_writer import IndividualWriter
from .geometry_design_writer import GeometryDesignWriter
from .model_writer import (
    FEAModelWriter,
    GenerationResult,
    ManufacturingModelWriter,
)
from . import rdf_core
from . import lattice_writer_helpers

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
