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
- :mod:`dynamat.gui.widgets.quantity_value_widget` —
  ``QuantityValueWidget.getData()`` returns :class:`QuantityValueDict`.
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


__all__ = ["QuantityValueDict"]
