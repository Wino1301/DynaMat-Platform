"""
Stage shapes: save a record that is complete only up to an earlier stage.

Role
----
Some records are entered in stages: an SHPB test's conditions and
equipment are written from the lab log (and reviewed) before the signals
are analysed.  The full SHACL shapes describe the finished record, so a
setup-stage record fails them by construction.  A *stage shape* is the
ontology's answer: an untargeted ``sh:NodeShape`` carrying
``dyn:replacesShape`` links to the shapes it stands in for.

- **At write time** a writer names the stage shape
  (``InputContract.validate_graph(stage_shapes=...)``).  This module
  builds the variant shapes graph that validation runs: every replaced
  shape gets ``sh:deactivated true`` and the stage shape inherits the
  replaced shapes' ``sh:targetClass`` objects.
- **On the stored tree** (``dynamat --validate``) no stage shape is ever
  activated, so the replaced shapes still report the record.  The tree
  pass uses :func:`incomplete_records` to label such a record as saved
  at an earlier stage, next to its violations, instead of hiding them.

A record "stopped at" a stage shape is a node of one of the stage
shape's target classes that holds none of the paths the stage shape
forbids (``sh:maxCount 0``), i.e. none of the later stage's outputs.

Ontology Terms
--------------
- ``dyn:replacesShape`` -- stage shape -> replaced shape
  (``core/annotation_vocabulary.ttl``)
- ``dyn:SHPBCompressionSetupShape`` -- the SHPB test setup stage; it
  replaces ``dyn:SHPBCompressionAnalysisShape`` and
  ``dyn:ReflectedDetectionRequiredConstraint``
  (``shapes/shpb_compression_shapes.ttl``)
- ``sh:deactivated`` / ``sh:targetClass`` / ``sh:maxCount`` -- SHACL Core

Related Modules
---------------
- :mod:`dynamat.ontology.input_contract` -- applies the variant graph
  (``validate_graph(stage_shapes=...)``)
- :mod:`dynamat.ontology.tree_validation` -- labels incomplete records
- :mod:`dynamat.services.shpb_tests` -- writes setup records
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS, SH, XSD

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"

#: Annotation linking a stage shape to each shape it replaces.
REPLACES_SHAPE = URIRef(_DYN + "replacesShape")

#: The SHPB test setup stage (conditions and equipment, no analysis).
SHPB_SETUP_SHAPE = URIRef(_DYN + "SHPBCompressionSetupShape")


def replaced_shapes(graph: Graph, stage_shape: str | URIRef) -> set[URIRef]:
    """
    Shapes a stage shape replaces.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the shapes (the ontology graph).
    stage_shape : str or rdflib.URIRef
        The stage shape.

    Returns
    -------
    set of rdflib.URIRef
        Objects of its ``dyn:replacesShape`` triples; empty when it
        declares none (then it is not a stage shape).
    """
    return {o for o in graph.objects(URIRef(stage_shape), REPLACES_SHAPE)
            if isinstance(o, URIRef)}


def stage_target_classes(graph: Graph, stage_shape: str | URIRef) -> set[URIRef]:
    """
    Classes a stage shape targets when active: its replaced shapes' targets.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the shapes.
    stage_shape : str or rdflib.URIRef
        The stage shape.

    Returns
    -------
    set of rdflib.URIRef
        Every ``sh:targetClass`` of every replaced shape.
    """
    return {
        cls for shape in replaced_shapes(graph, stage_shape)
        for cls in graph.objects(shape, SH.targetClass) if isinstance(cls, URIRef)
    }


def stage_forbidden_paths(graph: Graph, stage_shape: str | URIRef) -> set[URIRef]:
    """
    Paths a record at this stage must not hold (``sh:maxCount 0``).

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the shapes.
    stage_shape : str or rdflib.URIRef
        The stage shape.

    Returns
    -------
    set of rdflib.URIRef
        Predicate paths of its property shapes with ``sh:maxCount 0``:
        the outputs of the later stages.
    """
    paths: set[URIRef] = set()
    for prop in graph.objects(URIRef(stage_shape), SH.property):
        max_count = graph.value(prop, SH.maxCount)
        path = graph.value(prop, SH.path)
        if isinstance(path, URIRef) and max_count is not None and int(max_count) == 0:
            paths.add(path)
    return paths


def build_stage_shapes_graph(
    shapes_graph: Graph, stage_shapes: Iterable[str | URIRef],
) -> Graph:
    """
    Copy of *shapes_graph* with the given stage shapes active.

    Each stage shape's replaced shapes get ``sh:deactivated true``; the
    stage shape gets their ``sh:targetClass`` objects.  The input graph
    is not modified.

    Parameters
    ----------
    shapes_graph : rdflib.Graph
        The shapes graph validation normally runs (ontology plus
        generated shapes).
    stage_shapes : iterable of str or rdflib.URIRef
        Stage shapes to activate.

    Returns
    -------
    rdflib.Graph
        The variant graph, with *shapes_graph*'s prefix bindings.

    Raises
    ------
    ValueError
        A named shape declares no ``dyn:replacesShape`` (it is not a
        stage shape, and activating it would silently do nothing).
    """
    variant = Graph(bind_namespaces="none")
    for prefix, namespace in shapes_graph.namespaces():
        variant.bind(prefix, namespace, override=True, replace=True)
    variant += shapes_graph
    for stage in stage_shapes:
        stage_ref = URIRef(stage)
        replaced = replaced_shapes(shapes_graph, stage_ref)
        if not replaced:
            raise ValueError(f"{stage} declares no dyn:replacesShape; it is not a stage shape")
        for shape in replaced:
            variant.add((shape, SH.deactivated, Literal(True, datatype=XSD.boolean)))
            for cls in shapes_graph.objects(shape, SH.targetClass):
                variant.add((stage_ref, SH.targetClass, cls))
        logger.debug("Stage shape %s active; deactivated %s", stage, sorted(replaced))
    return variant


def stage_label(graph: Graph, stage_shape: str | URIRef) -> str:
    """``rdfs:label`` of a stage shape, else its local name."""
    label = graph.value(URIRef(stage_shape), RDFS.label)
    if label is not None:
        return str(label)
    return str(stage_shape).rsplit("#", 1)[-1]


def incomplete_records(data_graph: Graph, ontology_graph: Graph) -> dict[str, URIRef]:
    """
    Records in *data_graph* saved at an earlier stage.

    Parameters
    ----------
    data_graph : rdflib.Graph
        Stored records (one record chunk of the data tree).
    ontology_graph : rdflib.Graph
        Graph holding the stage shapes.

    Returns
    -------
    dict of str to rdflib.URIRef
        Record node (``str`` of its URI) -> the stage shape it stopped
        at: a node of the stage's target classes holding none of the
        paths the stage forbids.
    """
    out: dict[str, URIRef] = {}
    for stage in set(ontology_graph.subjects(REPLACES_SHAPE, None)):
        if not isinstance(stage, URIRef):
            continue
        forbidden = stage_forbidden_paths(ontology_graph, stage)
        if not forbidden:
            continue
        for cls in stage_target_classes(ontology_graph, stage):
            for node in data_graph.subjects(RDF.type, cls):
                if not isinstance(node, URIRef):
                    continue
                if not any((node, path, None) in data_graph for path in forbidden):
                    out[str(node)] = stage
    return out
