"""
Shared TypedDicts that cross ontology-module boundaries.

Role
----
Canonical home for payload shapes used by multiple ontology
sub-packages (and their GUI / mechanical / consensus consumers).  Types
that are *returned by exactly one method* and not re-used elsewhere
stay local to their owning module — see the ``LoaderStatistics``
tree in :mod:`dynamat.ontology.core.ontology_loader`.

Also the home of ``COMPUTED_SOURCE``, the ``dc:source`` text of a
QuantityValue that code computed rather than a person typed, shared by
the calculation engine, the measurement widgets, the SHPB wizard
(re-exported by :mod:`dynamat.gui.widgets.analysis.shpb.constants`) and
the H9 provenance backfill.  Public surface (``__all__``):
``COMPUTED_SOURCE``, :class:`QuantityValueDict`, :class:`InstanceResult`.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — :class:`QuantityValueDict` is the Python
  representation of this RDF blank-node pattern.
- ``qudt:numericValue``, ``qudt:unit``, ``qudt:hasQuantityKind``,
  ``qudt:standardUncertainty`` — predicates on the QV BNode whose
  literal values populate the dict fields.
- ``dyn:BoundsQuantityValue`` — class of the corridor BNode;
  ``qudt:lowerBound``, ``qudt:upperBound`` — its predicates behind the
  ``lower_bound`` / ``upper_bound`` fields.
- ``dyn:SpecifiedValue`` / ``dyn:MeasuredValue`` /
  ``dyn:DeterminedValue`` — the value-role class behind the ``role``
  field.
- ``dc:source``, ``prov:wasGeneratedBy``, ``dc:bibliographicCitation``,
  ``dc:contributor``, ``dc:created`` — provenance predicates behind the
  optional provenance fields.
- ``rdfs:label``, ``dyn:hasName``, ``dyn:hasMaterialName``,
  ``dyn:hasSpecimenID`` — predicates that back the ``name`` / ``label``
  fields of :class:`InstanceResult`.

Related Modules
---------------
- :mod:`dynamat.ontology.qudt.qudt_converter` — uses
  :class:`QuantityValueDict` as the input/output shape for
  :class:`QVHelper`.
- :mod:`dynamat.ontology.query.quantity_helpers` — the single graph
  reader (:func:`extract_measurement_dict` and its two halves) that
  produces :class:`QuantityValueDict`, plus tolerant extractors that
  accept it or a bare scalar.
- :mod:`dynamat.ontology.query.domain_queries` —
  :meth:`DomainQueries.get_instances_of_class` returns
  ``list[InstanceResult]``.
- :mod:`dynamat.gui.widgets.base.quantity_value_widget`,
  :mod:`dynamat.gui.widgets.base.bounds_quantity_value_widget` —
  ``getData()`` returns :class:`QuantityValueDict`.
- :mod:`dynamat.gui.widgets.analysis.shared` — re-exports
  :class:`QuantityValueDict` as the measurement member of its
  ``SlotValue`` union.
- :mod:`dynamat.gui.core.widget_factory`,
  :mod:`dynamat.gui.dependencies.dependency_manager`,
  :mod:`dynamat.gui.widgets.base.entity_selector` — consume
  :class:`InstanceResult` lists when populating ontology-driven
  dropdowns and selectors.
"""

# No ``from __future__ import annotations`` here: under postponed
# evaluation Python 3.11 cannot see ``NotRequired`` inside a TypedDict,
# so every key would land in ``__required_keys__``.

from datetime import date
from typing import NotRequired, TypedDict

# dc:source text for a QuantityValue that code computed rather than a
# person typed (SHPB pulse characteristics, calculation-engine targets).
# Sits beside the stored vocabulary "Literature" / "User" / "Experimental"
# (ProvenancedQuantityValueWidget.SOURCE_CATEGORIES) and "Consensus"
# (ontology.consensus); never a user choice, so not in that widget's list.
COMPUTED_SOURCE = "Computed"

# The other side of the same vocabulary: a value a person chose (or a caller
# acting for one).  Stored as dyn:hasWindowSource and as dc:source on each SHPB
# result shift (dyn:hasShiftSource on records written before 2026-10-16) on SHPB
# pulse windows and shift pairs, against COMPUTED_SOURCE for detected /
# searched ones; it is also one of ProvenancedQuantityValueWidget's categories.
USER_SOURCE = "User"


class QuantityValueDict(TypedDict):
    """
    Payload shape for a ``qudt:QuantityValue`` point value or a bounds corridor.

    The one dict shape for a measurement everywhere in the platform: what
    the measurement widgets' ``getData`` return and ``setData`` accept,
    what every graph reader returns (they all delegate to
    :mod:`dynamat.ontology.query.quantity_helpers`), and what
    :func:`dynamat.gui.parsers.rdf_core.add_value_to_graph` writes back.
    Analysis-wizard state slots hold the same shape (re-exported from
    :mod:`dynamat.gui.widgets.analysis.shared`).

    Every key is ``NotRequired`` because which keys are present depends
    on ``pattern`` and on the triples the BNode carries:

    - ``pattern`` -- ``'quantity_value'`` (point value) or ``'bounds'``
      (corridor).  Always set by the readers and widgets; a hand-built
      writer payload may omit it (the writer dispatches on
      ``lower_bound`` / ``value``, not on the tag).
    - ``value`` -- point value only; ``qudt:numericValue``.
    - ``lower_bound`` / ``upper_bound`` -- corridor only;
      ``qudt:lowerBound`` / ``qudt:upperBound``.
    - ``unit`` -- ``qudt:unit`` URI.  The only key carrying the unit;
      no second copy under another name.  Absent on a dimensionless
      corridor.
    - ``unit_symbol`` -- write side only; the short form picked from the
      unit dropdown (``"mm"``).
    - ``quantity_kind`` -- ``qudt:hasQuantityKind`` URI.
    - ``uncertainty`` -- point value only; ``qudt:standardUncertainty``,
      consumed by the consensus aggregator.
    - ``role`` -- ``"Specified"``, ``"Measured"`` or ``"Determined"``
      (:mod:`dynamat.ontology.value_roles`): the role class the node is
      typed with.  The readers set it only for a typed node (a value
      written before roles has none) and only with the provenance; the
      writer derives it when absent (the property's entry role), and
      the widgets carry it through a form load and save.  A
      ``"Computed"`` or ``"Consensus"`` ``source`` makes the value
      Determined whatever ``role`` says.
    - ``source`` -- ``dc:source`` text such as ``"Literature"``,
      ``"Consensus"`` or ``"Computed"`` (a value the SHPB wizard
      computes, never typed).
    - ``activity`` -- ``prov:wasGeneratedBy`` URI of the test that
      produced the value.
    - ``citation`` / ``contributor`` / ``created`` --
      ``dc:bibliographicCitation`` / ``dc:contributor`` / ``dc:created``
      catalog provenance written by ``ProvenancedQuantityValueWidget``.
      ``created`` is a :class:`datetime.date` when read from an
      ``xsd:date`` literal, a string otherwise.
    """
    pattern: NotRequired[str]
    value: NotRequired[float]
    lower_bound: NotRequired[float]
    upper_bound: NotRequired[float]
    unit: NotRequired[str]
    unit_symbol: NotRequired[str]
    quantity_kind: NotRequired[str]
    uncertainty: NotRequired[float]
    role: NotRequired[str]
    source: NotRequired[str]
    activity: NotRequired[str]
    citation: NotRequired[str]
    contributor: NotRequired[str]
    created: NotRequired[str | date]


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


__all__ = ["COMPUTED_SOURCE", "QuantityValueDict", "InstanceResult"]
