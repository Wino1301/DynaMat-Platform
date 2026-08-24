"""Specimen -> SpecimenBatchID predicate inheritance.

Role
----
Single source of truth for the set of predicates owned by
``dyn:SpecimenBatchID`` and inherited by linked specimens via
``dyn:hasSpecimenBatchID``.  The same set is consumed by:

* :meth:`dynamat.gui.widgets.forms.specimen_form.SpecimenFormWidget.save_specimen`
  -- stripped from ``form_data`` before write so the specimen TTL does
  not duplicate values that live on the batch.
* :meth:`dynamat.ontology.query.instance_query_builder.InstanceQueryBuilder.load_full_instance_data`
  -- merged in at read time from the linked batch's triples so wizard
  pages see a complete payload.
* :meth:`dynamat.mechanical.shpb.io.specimen_loader.SpecimenLoader.get_specimen_data`
  -- same merge for the notebook / test consumer surface.

``gui:specimen_c002`` populates nine fields on the form when a batch
is selected; this module's :data:`BATCH_OWNED_PREDICATE_LOCALS` lists
the **eight** that are also stripped from the specimen TTL on save.
``dyn:hasMaterial`` is deliberately **not** in the set: it is
auto-populated from the batch for UX convenience but stored directly
on the specimen instance.  The asymmetry is intentional -- update both
lists together if the policy changes.

We keep this as a hard-coded set rather than reading c002 at runtime
so non-GUI consumers (``SpecimenLoader``) do not need to depend on
:class:`ConstraintManager`.

The Python strip is paired with a graph-level invariant in
``src/dynamat/ontology/shapes/specimen_shapes.ttl`` --
``dyn:BatchInheritanceConstraint`` (Violation severity) fires on any
specimen that carries both ``dyn:hasSpecimenBatchID`` and one of the
eight batch-owned predicates directly.  Legitimate writers strip the
keys before save and pass the SHACL check; hand-authored TTL,
migration tools, and any future non-GUI writer that skips this
helper are caught by the shape.  When updating
:data:`BATCH_OWNED_PREDICATE_LOCALS`, update the shape's SPARQL
``FILTER`` list in the same commit -- the pin is asserted by
``tests/ontology/shapes/test_batch_inheritance_shape.py::TestShapePredicateSetMatchesPython``.

Ontology Terms
--------------
- ``dyn:hasSpecimenBatchID`` -- specimen -> batch link followed by the
  merge helpers
- ``dyn:hasManufacturingMethod`` / ``dyn:hasManufacturedDate`` /
  ``dyn:hasBuildOrientation`` / ``dyn:hasLayerThickness`` /
  ``dyn:hasMachiningTolerance`` / ``dyn:hasMoltenMetalTemperature`` /
  ``dyn:hasMoldTemperature`` / ``dyn:hasCastCoolingDuration`` -- the
  eight batch-owned predicates that inherit through the link

Related Modules
---------------
- :mod:`dynamat.gui.widgets.forms.specimen_form` -- strips the set from
  ``form_data`` before write
- :mod:`dynamat.ontology.query.instance_query_builder` -- merges the set
  back in at read time
- :mod:`dynamat.mechanical.shpb.io.specimen_loader` -- same merge for the
  notebook / test consumer surface
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from ..core.namespace_manager import NamespaceManager

_DYN_NS = "https://dynamat.utep.edu/ontology#"

#: Local names of the predicates owned by ``dyn:SpecimenBatchID`` and
#: inherited by linked specimens via ``dyn:hasSpecimenBatchID``.  Subset
#: of ``gui:specimen_c002``'s ``gui:populateFields``: c002 also populates
#: ``hasMaterial`` from the batch for UX, but the material is **not**
#: stripped from the specimen TTL -- it lives on the specimen instance.
BATCH_OWNED_PREDICATE_LOCALS: frozenset[str] = frozenset({
    "hasManufacturingMethod",
    "hasManufacturedDate",
    "hasBuildOrientation",
    "hasLayerThickness",
    "hasMachiningTolerance",
    "hasMoltenMetalTemperature",
    "hasMoldTemperature",
    "hasCastCoolingDuration",
})

#: Full URIs of :data:`BATCH_OWNED_PREDICATE_LOCALS` -- pre-computed so
#: consumers comparing against full-URI dict keys (the wizard's flat
#: payload, ``InstanceQueryBuilder.load_full_instance_data``'s return
#: shape) do not have to rebuild the strings on every save.
BATCH_OWNED_PREDICATE_URIS: frozenset[str] = frozenset(
    _DYN_NS + local for local in BATCH_OWNED_PREDICATE_LOCALS
)

#: Both prefixed and full URI forms of ``dyn:hasSpecimenBatchID``, used
#: by :func:`strip_batch_owned_for_export` to detect a batch link in any
#: form a form-data dict might carry.
_BATCH_LINK_KEYS: frozenset[str] = frozenset({
    "dyn:hasSpecimenBatchID",
    _DYN_NS + "hasSpecimenBatchID",
})


def strip_batch_owned_for_export(form_data: dict[str, Any]) -> dict[str, Any]:
    """Drop batch-owned keys from *form_data* when a batch link is present.

    No-op when ``dyn:hasSpecimenBatchID`` is absent or empty.  Matches
    both prefixed (``dyn:hasMaterial``) and full-URI key forms so the
    helper works whether the caller built the dict via the form-builder
    or the URI-keyed wizard pathway.

    Parameters
    ----------
    form_data : dict
        Specimen form data, keyed by prefixed or full URIs.  Mutated
        in place AND returned for chaining.

    Returns
    -------
    dict
        The same dict, with the batch-owned keys removed when a batch
        link was found.
    """
    batch_link = next(
        (form_data.get(key) for key in _BATCH_LINK_KEYS if form_data.get(key)),
        None,
    )
    if not batch_link:
        return form_data

    for local in BATCH_OWNED_PREDICATE_LOCALS:
        form_data.pop(f"dyn:{local}", None)
        form_data.pop(f"{_DYN_NS}{local}", None)
    return form_data


def merge_batch_inherited(
    data: dict[str, Any],
    graph: Graph,
    ns_manager: NamespaceManager,
) -> dict[str, Any]:
    """Fill batch-owned keys from the linked batch when missing on *data*.

    Walks ``graph`` for the batch URI's triples and copies any of the
    nine batch-owned predicates into *data* whose key is not already
    present.  Direct-on-specimen values always win (back-compat for
    pre-strip specimens that still carry the duplicated triples).

    No-op when ``dyn:hasSpecimenBatchID`` is absent from *data* or
    when the linked batch is not in *graph*.

    Parameters
    ----------
    data : dict
        Loaded instance payload keyed by full URIs (as returned by
        :meth:`InstanceQueryBuilder.load_full_instance_data`).
        Mutated in place AND returned for chaining.
    graph : rdflib.Graph
        Graph that holds the batch's triples.  Pass the
        ``OntologyManager`` global graph, not a per-file parse --
        batches live in ``user_data/individuals/`` and the merge needs
        the cross-file view.
    ns_manager : NamespaceManager
        Used to resolve QuantityValue BNodes when the batch carries
        them.

    Returns
    -------
    dict
        The same dict, with any missing batch-owned keys filled from
        the linked batch.
    """
    batch_uri = data.get(_DYN_NS + "hasSpecimenBatchID")
    if not batch_uri:
        return data

    # Late import to avoid a circular dependency: instance_query_builder
    # imports from this module via the package __init__ at startup.
    from .instance_query_builder import InstanceQueryBuilder

    batch_ref = URIRef(str(batch_uri))
    if (batch_ref, RDF.type, None) not in graph:
        return data

    inherited: dict[str, list] = defaultdict(list)
    for pred, obj in graph.predicate_objects(batch_ref):
        pred_str = str(pred)
        if pred_str not in BATCH_OWNED_PREDICATE_URIS:
            continue
        if pred_str in data:
            continue

        from rdflib import BNode, Literal
        from rdflib.namespace import Namespace

        QUDT = Namespace("http://qudt.org/schema/qudt/")

        if isinstance(obj, Literal):
            inherited[pred_str].append(obj.toPython())
        elif isinstance(obj, URIRef):
            inherited[pred_str].append(str(obj))
        elif isinstance(obj, BNode) and (obj, RDF.type, QUDT.QuantityValue) in graph:
            inherited[pred_str].append(
                InstanceQueryBuilder._extract_quantity_value(graph, obj)
            )

    for pred_str, values in inherited.items():
        data[pred_str] = values[0] if len(values) == 1 else values

    return data
