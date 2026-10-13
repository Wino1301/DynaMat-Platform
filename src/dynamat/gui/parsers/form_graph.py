"""
One instance from form data, as a graph a write-time gate can validate.

Role
----
The analysis wizards build each page's contribution to a record as a
small graph: the instance from its form data (through
:meth:`InstanceWriter.create_single_instance`), plus an ``rdf:type`` on
each object property's target (the property's ``rdfs:range``) so
``sh:class`` constraints resolve without merging the ontology.  This is
that build, Qt-free, shared by ``BaseWizardPage._build_graph_from_form_data``
and the headless SHPB test-record writer
(:mod:`dynamat.mechanical.shpb.io.record_writer`).

Ontology Terms
--------------
- ``rdfs:range`` -- read from the class's form metadata
  (``OntologyManager.get_class_metadata_for_form``) to type each object
  target
- ``rdf:type`` -- the type triple added per object target

Related Modules
---------------
- :mod:`dynamat.gui.parsers.instance_writer` -- the instance itself
- :mod:`dynamat.gui.parsers.rdf_core` -- value conversion, URI resolution
- :mod:`dynamat.gui.widgets.base.base_wizard_page` -- the wizard pages' caller
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- the SHPB writer
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from . import rdf_core
from ...ontology.core.namespace_manager import NamespaceManager

if TYPE_CHECKING:
    from ...ontology.manager import OntologyManager
    from .instance_writer import InstanceWriter

logger = logging.getLogger(__name__)


def graph_from_form_data(
    form_data: dict[str, Any],
    class_uri: str,
    instance_id: str,
    *,
    writer: InstanceWriter,
    ontology_manager: OntologyManager,
    exclude_properties: set[str] | frozenset[str] | None = None,
    extra_triples: list[tuple] | None = None,
    skip_range_types: set[str] | None = None,
) -> Graph:
    """
    One instance from form data, with ``rdf:type`` on its object targets.

    Parameters
    ----------
    form_data : dict
        Property URI -> value (``FormDataHandler`` shape).
    class_uri : str
        Full class URI.
    instance_id : str
        Instance ID (e.g. a page placeholder such as ``_val_equipment``).
    writer : InstanceWriter
        Converts values, resolves URIs and units.
    ontology_manager : OntologyManager
        Supplies the class's form metadata (the range classes).
    exclude_properties : set of str, optional
        Property local names left out.
    extra_triples : list of tuple, optional
        Triples added as they are.
    skip_range_types : set of str, optional
        Property local names whose targets get no ``rdf:type`` (typed
        elsewhere, e.g. ``performedOn``, ``hasUser``).

    Returns
    -------
    rdflib.Graph
    """
    exclude = exclude_properties or set()
    skip = skip_range_types or set()
    filtered = {uri: value for uri, value in form_data.items()
                if NamespaceManager.extract_local_name(uri) not in exclude}
    ns = writer.ns_manager
    graph = Graph()
    rdf_core.setup_namespaces(graph, ns)
    instance_ref = writer.create_single_instance(graph, filtered, class_uri, instance_id)

    ranges = {prop.name: prop.range_class
              for prop in ontology_manager.get_class_metadata_for_form(class_uri).properties
              if prop.range_class}
    for uri, value in filtered.items():
        if value is None or value == "" or isinstance(value, dict):
            continue                           # a measurement is a blank node, typed by the writer
        name = NamespaceManager.extract_local_name(uri)
        if name in skip or not ranges.get(name):
            continue
        rdf_value = rdf_core.convert_to_rdf_value(value, ns)
        if isinstance(rdf_value, URIRef) and rdf_value != instance_ref:
            graph.add((rdf_value, RDF.type, rdf_core.resolve_uri(ranges[name], ns)))
    for triple in extra_triples or ():
        graph.add(triple)
    logger.debug("Built graph from form data: %d triples, class=%s, instance=%s",
                 len(graph), class_uri, instance_id)
    return graph
