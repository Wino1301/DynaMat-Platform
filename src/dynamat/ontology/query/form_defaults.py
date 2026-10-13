"""
Form-field defaults from the ontology (``gui:hasDefaultValue``), Qt-free.

Role
----
The value a form field starts at lives on the property as
``gui:hasDefaultValue``.  The form builder applies it to the widgets it
builds; this module reads the same annotation for code that has no
widget: pages that build a field by hand (the SHPB raw-data page's DAQ
fields) and the headless services, where a field the caller leaves out
takes its default.  One reader, so a default changed in the TTL moves
every path at once.

Two shapes of default:

- **Class level** (:func:`class_defaults`): ``gui:hasDefaultValue`` on
  each form property of a class, typed for its widget (a measurement
  becomes a ``QuantityValueDict`` in the property's ``dyn:hasUnit``).
- **Per link** (:func:`link_defaults`): ``gui:hasDefaultValue`` on an
  object property that links a record to a sub-record of a shared
  class is a blank node of overrides, e.g. the reflected pulse's
  detection parameters default to ``dyn:TensilePolarity`` while the
  class default (incident, transmitted) is ``dyn:CompressivePolarity``.
  :func:`sub_record_defaults` merges the two.

Ontology Terms
--------------
- ``gui:hasDefaultValue`` -- the default (literal, individual IRI, or a
  blank node of per-link overrides)
- ``dyn:hasUnit`` -- unit of a measurement default
- ``dyn:hasReflectedDetectionParams`` -- the per-link example
  (``dyn:hasDetectionPolarity`` -> ``dyn:TensilePolarity``)
- ``dyn:DAQChannelConfig`` -- DAQ defaults (10 V, 16 bit, -300 mV)

Related Modules
---------------
- :mod:`dynamat.ontology.schema.gui_schema_builder` -- reads the
  annotation into ``PropertyMetadata.default_value``
- :mod:`dynamat.ontology.rules.rule_evaluator` -- :func:`widget_kind`,
  which decides how a default is typed
- :mod:`dynamat.gui.core.widget_factory` -- applies the same default to
  a built widget
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from rdflib import BNode, Graph, Literal, URIRef

from dynamat.ontology.query.quantity_helpers import QUANTITY_VALUE_PATTERN

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.schema.metadata import PropertyMetadata

logger = logging.getLogger(__name__)

_GUI_DEFAULT = URIRef("https://dynamat.utep.edu/ontology/gui#hasDefaultValue")


def typed_default(meta: PropertyMetadata, raw: Any) -> Any:
    """
    A ``gui:hasDefaultValue`` value in the shape its field's widget reads back.

    Parameters
    ----------
    meta : PropertyMetadata
        The property's form metadata.
    raw : Any
        The annotation value (a Python scalar, a string, or an rdflib
        term).

    Returns
    -------
    Any
        A ``QuantityValueDict`` (value in ``dyn:hasUnit``) for a
        measurement, ``int`` / ``float`` / ``bool`` for numeric and
        boolean fields, the IRI string for an object field, else the
        text.  ``None`` when *raw* is ``None``.

    Raises
    ------
    ValueError
        The text does not convert to the field's type.
    """
    from dynamat.ontology.rules.rule_evaluator import widget_kind  # lazy: rule engines

    if raw is None:
        return None
    value = raw.toPython() if isinstance(raw, Literal) else raw
    kind = widget_kind(meta)
    if kind == "measurement":
        return {
            "value": float(value),
            "unit": meta.default_unit,
            "quantity_kind": meta.quantity_kind,
            "pattern": QUANTITY_VALUE_PATTERN,
        }
    if kind == "spinbox" or meta.data_type == "integer":
        return int(float(value))
    if kind == "double_spinbox" or meta.data_type in ("double", "float"):
        return float(value)
    if kind == "checkbox" or meta.data_type == "boolean":
        return value if isinstance(value, bool) else str(value).strip().lower() == "true"
    return str(value)


def class_defaults(ontology_manager: OntologyManager, class_uri: str) -> dict[str, Any]:
    """
    Every form property of *class_uri* that declares a default, typed.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology.
    class_uri : str
        Full class URI (``https://dynamat.utep.edu/ontology#DAQChannelConfig``).

    Returns
    -------
    dict of str to Any
        Full property URI -> :func:`typed_default` value.  A default that
        does not convert is logged and left out.
    """
    out: dict[str, Any] = {}
    metadata = ontology_manager.get_class_metadata_for_form(class_uri)
    for meta in metadata.properties:
        if meta.default_value is None:
            continue
        try:
            out[meta.uri] = typed_default(meta, meta.default_value)
        except (TypeError, ValueError) as exc:
            logger.warning("Default of %s (%r) is not usable: %s", meta.uri, meta.default_value, exc)
    return out


def link_defaults(graph: Graph, link_property: str) -> dict[str, Any]:
    """
    Per-link default overrides declared on an object property.

    Parameters
    ----------
    graph : rdflib.Graph
        The ontology graph.
    link_property : str
        Full URI of the link (``dyn:hasReflectedDetectionParams``).

    Returns
    -------
    dict of str to Any
        Full property URI -> override, from the blank-node value of the
        link's ``gui:hasDefaultValue``; an individual is its IRI string,
        a literal its Python value.  Empty when the link declares none.
    """
    out: dict[str, Any] = {}
    for node in graph.objects(URIRef(link_property), _GUI_DEFAULT):
        if not isinstance(node, BNode):
            continue
        for prop, value in graph.predicate_objects(node):
            out[str(prop)] = value.toPython() if isinstance(value, Literal) else str(value)
    return out


def sub_record_defaults(
    ontology_manager: OntologyManager, class_uri: str, link_property: str | None = None,
) -> dict[str, Any]:
    """
    Defaults of a sub-record reached through *link_property*.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology.
    class_uri : str
        Full URI of the sub-record's class (``dyn:PulseDetectionParams``).
    link_property : str or None, optional
        Full URI of the link from the parent record; its per-link
        overrides replace the class defaults.

    Returns
    -------
    dict of str to Any
        :func:`class_defaults` updated with :func:`link_defaults`.
    """
    defaults = class_defaults(ontology_manager, class_uri)
    if link_property:
        defaults.update(link_defaults(ontology_manager.graph, link_property))
    return defaults
