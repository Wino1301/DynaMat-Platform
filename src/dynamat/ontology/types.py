"""
Shared TypedDicts that cross ontology-module boundaries.

Role
----
Canonical home for payload shapes used by multiple ontology
sub-packages (and their GUI / mechanical / consensus consumers).  Types
that are *returned by exactly one method* and not re-used elsewhere
stay local to their owning module — see the ``CacheInfo`` in
:mod:`dynamat.ontology.qudt.qudt_manager` and the
``LoaderStatistics`` tree in
:mod:`dynamat.ontology.core.ontology_loader`.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — :class:`QuantityValueDict` is the Python
  representation of this RDF blank-node pattern.
- ``qudt:numericValue``, ``qudt:unit``, ``qudt:hasQuantityKind``,
  ``qudt:standardUncertainty`` — predicates on the QV BNode whose
  literal values populate the dict fields.
- ``rdfs:label``, ``dyn:hasName``, ``dyn:hasMaterialName``,
  ``dyn:hasSpecimenID`` — predicates that back the ``name`` / ``label``
  fields of :class:`InstanceResult`.

Related Modules
---------------
- :mod:`dynamat.ontology.qudt.qudt_converter` — uses
  :class:`QuantityValueDict` as the input/output shape for
  :class:`QVHelper`.
- :mod:`dynamat.ontology.query.quantity_helpers` — tolerant extractors
  that accept :class:`QuantityValueDict` or a bare scalar.
- :mod:`dynamat.ontology.query.instance_query_builder` —
  ``_extract_quantity_value`` produces dicts conforming to
  :class:`QuantityValueDict`.
- :mod:`dynamat.ontology.query.domain_queries` —
  :meth:`DomainQueries.get_instances_of_class` returns
  ``list[InstanceResult]``.
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` —
  ``QuantityValueWidget.getData()`` returns :class:`QuantityValueDict`.
- :mod:`dynamat.gui.core.widget_factory`,
  :mod:`dynamat.gui.dependencies.dependency_manager`,
  :mod:`dynamat.gui.widgets.base.entity_selector` — consume
  :class:`InstanceResult` lists when populating ontology-driven
  dropdowns and selectors.
"""

from typing import NotRequired, TypedDict


class QuantityValueDict(TypedDict):
    """
    Widget/query payload shape for a ``qudt:QuantityValue``.

    Produced by :meth:`QuantityValueWidget.getData` (write path) and
    :meth:`InstanceQueryBuilder._extract_quantity_value` (read path).
    ``value`` and ``unit`` are required; every other key is
    path-dependent:

    - ``unit_symbol`` — write-side only; the short form picked from the
      unit dropdown (``"mm"``).
    - ``quantity_kind`` — either side; ``qkdv:`` URI for dimensional
      filtering.
    - ``pattern`` — either side; literal tag (``'quantity_value'`` vs
      ``'bounds_quantity_value'``) for shape dispatch.
    - ``uncertainty`` — either side; standard uncertainty, consumed by
      the consensus aggregator.
    - ``source`` — read-side only; ``dc:source`` text such as
      ``"Literature"`` or ``"Consensus"``.
    - ``activity`` — read-side only; ``prov:wasGeneratedBy`` URI of
      the test that produced this value.
    - ``reference_unit`` — read-side only; currently a duplicate of
      ``unit``, kept for backwards compatibility.  Flagged for
      investigation / removal in a follow-up.
    """
    value: float
    unit: str
    unit_symbol: NotRequired[str]
    quantity_kind: NotRequired[str]
    pattern: NotRequired[str]
    uncertainty: NotRequired[float]
    source: NotRequired[str]
    activity: NotRequired[str]
    reference_unit: NotRequired[str]


class InstanceResult(TypedDict):
    """
    Display payload for an ontology individual returned by instance queries.

    Produced by
    :meth:`dynamat.ontology.query.domain_queries.DomainQueries.get_instances_of_class`
    and consumed wherever the form / UI layer populates a dropdown or
    selector from ontology individuals (:class:`WidgetFactory` object
    combos, :class:`EntitySelectorWidget`, dependency-manager range
    populations, calibration wizard pages).

    Attributes
    ----------
    uri : str
        Full URI of the individual.  Stored as combo / list-item
        ``UserData`` so downstream extraction round-trips the URI
        directly.
    name : str
        Human-friendly display name.  Resolution priority inside the
        producing SPARQL is ``dyn:hasName`` → ``dyn:hasMaterialName``
        → ``dyn:hasSpecimenID`` → ``rdfs:label`` → local-name fallback
        extracted from the URI.
    label : str
        The raw ``rdfs:label`` literal when present, empty string
        otherwise.  Kept distinct from ``name`` for callers that want
        the machine label separate from the chosen display.
    """
    uri: str
    name: str
    label: str


__all__ = ["QuantityValueDict", "InstanceResult"]
