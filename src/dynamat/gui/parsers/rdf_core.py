"""Core RDF plumbing for converting Python/GUI values to RDF triples.

Single source of truth for:
- Namespace setup on graphs
- Prefixed URI resolution (NamespaceManager-driven)
- Python value → RDF Literal/URIRef conversion
- Dict type classification (measurement, bounds, quality, etc.)
- QuantityValue / Bounds / DQV BNode creation
- Graph serialization with numeric datatype post-processing
- SHACL validation graph construction
- Unified value dispatch (add_value_to_graph)
"""

import logging
import re
from datetime import datetime, date
from pathlib import Path
from typing import Any, Optional, Union

from rdflib import Graph, URIRef, Literal, Namespace, BNode
from rdflib.namespace import RDF, RDFS, OWL, XSD

logger = logging.getLogger(__name__)

# Cached QUDTConverter for QuantityValue normalization at write time.
_qv_converter = None


def _get_qv_converter():
    """Return a cached QUDTConverter for QV unit normalization."""
    global _qv_converter
    if _qv_converter is None:
        from dynamat.ontology.qudt import QUDTConverter, QUDTManager
        qm = QUDTManager()
        qm.load()
        _qv_converter = QUDTConverter(qm)
    return _qv_converter


# ──────────────────── Fallback Namespaces ─────────────────────
# Used when no NamespaceManager is available (tests, standalone scripts).
_FALLBACK_NS = {
    'dyn': Namespace("https://dynamat.utep.edu/ontology#"),
    'gui': Namespace("https://dynamat.utep.edu/ontology/gui#"),
    'qudt': Namespace("http://qudt.org/schema/qudt/"),
    'unit': Namespace("http://qudt.org/vocab/unit/"),
    'qkdv': Namespace("http://qudt.org/vocab/quantitykind/"),
    'prov': Namespace("http://www.w3.org/ns/prov#"),
    'dce': Namespace("http://purl.org/dc/elements/1.1/"),
    'dqv': Namespace("http://www.w3.org/ns/dqv#"),
    'oa': Namespace("http://www.w3.org/ns/oa#"),
    'skos': Namespace("http://www.w3.org/2004/02/skos/core#"),
}


def _ns(prefix: str, ns_manager=None) -> Namespace:
    """Return a Namespace for *prefix*, preferring ns_manager when available."""
    if ns_manager is not None:
        try:
            return ns_manager.get_namespace(prefix)
        except KeyError:
            pass
    return _FALLBACK_NS.get(prefix, Namespace("https://dynamat.utep.edu/ontology#"))


# ──────────────────── Namespace Setup ─────────────────────────

def setup_namespaces(graph: Graph, ns_manager=None) -> None:
    """Bind all standard namespaces to *graph*.

    Delegates to ``ns_manager.setup_graph_namespaces()`` when available,
    otherwise binds using the fallback dict.
    """
    if ns_manager is not None and hasattr(ns_manager, 'setup_graph_namespaces'):
        ns_manager.setup_graph_namespaces(graph)
    else:
        for prefix, ns in _FALLBACK_NS.items():
            graph.bind(prefix, ns)
        graph.bind("rdf", RDF)
        graph.bind("rdfs", RDFS)
        graph.bind("owl", OWL)
        graph.bind("xsd", XSD)


# ──────────────────── URI Resolution ──────────────────────────

def resolve_uri(uri_string: str, ns_manager=None) -> URIRef:
    """Resolve a prefixed or full URI string to a URIRef.

    Delegates to ``ns_manager.resolve_prefixed_uri()`` when available,
    otherwise uses the fallback namespace dict.
    """
    if ns_manager is not None and hasattr(ns_manager, 'resolve_prefixed_uri'):
        return ns_manager.resolve_prefixed_uri(uri_string)

    # Fallback resolution
    if uri_string.startswith("http"):
        return URIRef(uri_string)
    if ":" in uri_string:
        prefix, local = uri_string.split(":", 1)
        ns = _FALLBACK_NS.get(prefix)
        if ns is not None:
            return URIRef(ns[local])
        return URIRef(uri_string)
    return URIRef(_FALLBACK_NS['dyn'][uri_string])


def create_instance_uri(instance_id: str, ns_manager=None) -> str:
    """Create full URI string for an instance from its ID.

    Replaces spaces and hyphens with underscores so the local name
    is a valid Turtle identifier.
    """
    clean_id = instance_id.replace(" ", "_").replace("-", "_")
    dyn = _ns('dyn', ns_manager)
    return str(dyn[clean_id])


# ──────────────────── Value Conversion ────────────────────────

def convert_to_rdf_value(value: Any, ns_manager=None) -> Union[URIRef, Literal]:
    """Convert a Python/form value to an RDF URIRef or Literal.

    Measurement dicts (with ``'value'`` key) are NOT handled here;
    use ``create_quantity_value`` for those.
    """
    # Already-typed Literal — pass through
    if isinstance(value, Literal):
        return value

    if isinstance(value, str):
        # URI string
        if value.startswith("http") or value.startswith("dyn:") or \
           value.startswith("unit:") or value.startswith("qkdv:"):
            return resolve_uri(value, ns_manager)
        # ISO datetime string
        if 'T' in value and len(value) > 10:
            try:
                datetime.fromisoformat(value)
                return Literal(value, datatype=XSD.dateTime)
            except (ValueError, AttributeError):
                pass
        # Date string (YYYY-MM-DD)
        if len(value) == 10 and value.count('-') == 2:
            try:
                datetime.strptime(value, "%Y-%m-%d")
                return Literal(value, datatype=XSD.date)
            except ValueError:
                return Literal(value, datatype=XSD.string)
        return Literal(value, datatype=XSD.string)

    if isinstance(value, bool):
        return Literal(value, datatype=XSD.boolean)
    if isinstance(value, int):
        return Literal(value, datatype=XSD.integer)
    if isinstance(value, float):
        return Literal(value, datatype=XSD.double)
    if isinstance(value, datetime):
        return Literal(value.isoformat(), datatype=XSD.dateTime)
    if hasattr(value, 'isoformat'):
        return Literal(value.isoformat(), datatype=XSD.date)

    logger.warning(f"Unknown value type {type(value)}, converting to string")
    return Literal(str(value))


# ──────────────────── Dict Type Checks ────────────────────────

def is_bounds_dict(value: Any) -> bool:
    """Check if *value* is a bounds dictionary for parameter ranges."""
    return isinstance(value, dict) and 'lower_bound' in value


def is_measurement_dict(value: Any) -> bool:
    """Check if *value* is a measurement dict from QuantityValueWidget."""
    return (isinstance(value, dict) and 'value' in value
            and value.get('pattern') != 'quality_measurement')


def is_quality_measurement_dict(value: Any) -> bool:
    """Check if *value* is a DQV QualityMeasurement dict."""
    return isinstance(value, dict) and value.get('pattern') == 'quality_measurement'


def is_quality_annotation_dict(value: Any) -> bool:
    """Check if *value* is a DQV QualityAnnotation dict."""
    return isinstance(value, dict) and value.get('pattern') == 'quality_annotation'


# ──────────────────── Ontology Lookups ────────────────────────

def get_quantity_kind_for_property(
    property_uri: str,
    ontology_graph: Graph,
    ns_manager=None,
) -> Optional[str]:
    """Look up ``qudt:hasQuantityKind`` for a property from the ontology."""
    if ontology_graph is None:
        return None
    try:
        prop_ref = resolve_uri(property_uri, ns_manager)
        qudt = _ns('qudt', ns_manager)
        qk_predicate = qudt.hasQuantityKind
        for _, _, qk in ontology_graph.triples((prop_ref, qk_predicate, None)):
            return str(qk)
    except Exception as e:
        logger.debug(f"Could not look up quantity_kind for {property_uri}: {e}")
    return None


def get_default_unit_for_property(
    property_uri: str,
    ontology_graph: Graph,
    ns_manager=None,
) -> Optional[str]:
    """Look up ``dyn:hasUnit`` for a property from the ontology.

    Returns the property's default unit URI (e.g. ``'unit:MilliM'``),
    which is the canonical storage unit for QuantityValue normalization.
    """
    if ontology_graph is None:
        return None
    try:
        prop_ref = resolve_uri(property_uri, ns_manager)
        dyn = _ns('dyn', ns_manager)
        for _, _, unit_val in ontology_graph.triples((prop_ref, dyn.hasUnit, None)):
            return str(unit_val)
    except Exception as e:
        logger.debug(f"Could not look up default unit for {property_uri}: {e}")
    return None


# ──────────────────── BNode Creators ──────────────────────────

def create_quantity_value(
    graph: Graph,
    value_dict: dict,
    property_uri: str = None,
    ontology_graph: Graph = None,
    ns_manager=None,
) -> BNode:
    """Create a ``qudt:QuantityValue`` blank node from a measurement dict.

    When ``property_uri`` and ``ontology_graph`` are provided, the value is
    **normalized** to the property's default unit (``dyn:hasUnit``) before
    writing.  This ensures all stored QuantityValues use consistent units
    regardless of which unit the user selected in the GUI dropdown.

    Raises ``ValueError`` if required fields (value, unit) are missing.
    """
    stored_value = value_dict['value']
    stored_unit = value_dict.get('unit')
    quantity_kind = value_dict.get('quantity_kind')

    # Fallback: look up quantity_kind from ontology
    if not quantity_kind and property_uri and ontology_graph is not None:
        quantity_kind = get_quantity_kind_for_property(
            property_uri, ontology_graph, ns_manager)

    # Validate before creating the BNode
    numeric_value = float(stored_value)
    if not stored_unit:
        raise ValueError(
            f"QuantityValue for {property_uri} has no unit — "
            "cannot write a conforming qudt:QuantityValue blank node"
        )

    # Normalize to the property's default unit (dyn:hasUnit) when possible.
    # This ensures consistent storage regardless of user's dropdown selection.
    if property_uri and ontology_graph is not None:
        default_unit = get_default_unit_for_property(
            property_uri, ontology_graph, ns_manager)
        if default_unit and default_unit != stored_unit:
            try:
                converter = _get_qv_converter()
                numeric_value = converter.convert(
                    numeric_value, stored_unit, default_unit)
                # Also convert uncertainty if present
                uncertainty = value_dict.get('uncertainty')
                if uncertainty is not None and float(uncertainty) > 0:
                    # Uncertainty scales by the same ratio for ratio-scale units
                    try:
                        factor = converter.get_conversion_factor(
                            stored_unit, default_unit)
                        value_dict = dict(value_dict)  # don't mutate original
                        value_dict['uncertainty'] = float(uncertainty) * abs(factor)
                    except ValueError:
                        pass  # interval-scale: uncertainty doesn't scale simply
                stored_unit = default_unit
                logger.debug(
                    f"Normalized QV for {property_uri}: "
                    f"{value_dict['value']} {value_dict.get('unit')} "
                    f"→ {numeric_value} {default_unit}")
            except Exception as e:
                logger.debug(
                    f"QV normalization skipped for {property_uri}: {e}")

    qudt = _ns('qudt', ns_manager)
    dce = _ns('dce', ns_manager)
    prov = _ns('prov', ns_manager)

    bnode = BNode()
    graph.add((bnode, RDF.type, qudt.QuantityValue))
    graph.add((bnode, qudt.numericValue,
               Literal(numeric_value, datatype=XSD.double)))
    graph.add((bnode, qudt.unit, resolve_uri(stored_unit, ns_manager)))

    if quantity_kind:
        graph.add((bnode, qudt.hasQuantityKind,
                   resolve_uri(quantity_kind, ns_manager)))

    uncertainty = value_dict.get('uncertainty')
    if uncertainty is not None:
        graph.add((bnode, qudt.standardUncertainty,
                   Literal(float(uncertainty), datatype=XSD.double)))

    source = value_dict.get('source')
    if source:
        graph.add((bnode, dce.source,
                   Literal(str(source), datatype=XSD.string)))

    activity = value_dict.get('activity')
    if activity:
        graph.add((bnode, prov.wasGeneratedBy,
                   resolve_uri(activity, ns_manager)))

    return bnode


def create_bounds_quantity_value(
    graph: Graph,
    value_dict: dict,
    property_uri: str = None,
    ontology_graph: Graph = None,
    ns_manager=None,
) -> BNode:
    """Create a bare BNode with ``qudt:lowerBound`` / ``qudt:upperBound``."""
    lower = float(value_dict['lower_bound'])
    upper = float(value_dict['upper_bound'])

    if lower >= upper:
        raise ValueError(
            f"Bounds for {property_uri}: lower_bound ({lower}) must be "
            f"strictly less than upper_bound ({upper})"
        )

    unit = value_dict.get('unit')
    quantity_kind = value_dict.get('quantity_kind')

    if not quantity_kind and property_uri and ontology_graph is not None:
        quantity_kind = get_quantity_kind_for_property(
            property_uri, ontology_graph, ns_manager)

    qudt = _ns('qudt', ns_manager)

    bnode = BNode()
    graph.add((bnode, qudt.lowerBound, Literal(lower, datatype=XSD.double)))
    graph.add((bnode, qudt.upperBound, Literal(upper, datatype=XSD.double)))

    if unit:
        graph.add((bnode, qudt.unit, resolve_uri(unit, ns_manager)))
    if quantity_kind:
        graph.add((bnode, qudt.hasQuantityKind,
                   resolve_uri(quantity_kind, ns_manager)))

    return bnode


def create_quality_measurement(
    graph: Graph, value_dict: dict, ns_manager=None,
) -> BNode:
    """Create a ``dqv:QualityMeasurement`` BNode from a metric dict."""
    dqv = _ns('dqv', ns_manager)
    qudt = _ns('qudt', ns_manager)
    dyn = _ns('dyn', ns_manager)

    bnode = BNode()
    graph.add((bnode, RDF.type, dqv.QualityMeasurement))

    metric_ref = resolve_uri(value_dict['metric'], ns_manager)
    graph.add((bnode, dqv.isMeasurementOf, metric_ref))
    graph.add((metric_ref, RDF.type, dqv.Metric))
    graph.add((bnode, dqv.value,
               Literal(float(value_dict['value']), datatype=XSD.double)))

    if value_dict.get('computed_on'):
        graph.add((bnode, dqv.computedOn,
                   resolve_uri(value_dict['computed_on'], ns_manager)))
    if value_dict.get('unit'):
        graph.add((bnode, qudt.unit,
                   resolve_uri(value_dict['unit'], ns_manager)))
    if value_dict.get('uncertainty') is not None:
        graph.add((bnode, qudt.standardUncertainty,
                   Literal(float(value_dict['uncertainty']), datatype=XSD.double)))
    if value_dict.get('window'):
        graph.add((bnode, dyn.windowSpec,
                   Literal(value_dict['window'], datatype=XSD.string)))
    return bnode


def create_quality_certificate(
    graph: Graph, value_dict: dict, ns_manager=None,
) -> BNode:
    """Create a ``dqv:QualityCertificate`` BNode from a fitness annotation dict."""
    dqv = _ns('dqv', ns_manager)
    oa = _ns('oa', ns_manager)

    bnode = BNode()
    graph.add((bnode, RDF.type, dqv.QualityCertificate))
    graph.add((bnode, oa.hasTarget,
               resolve_uri(value_dict['target'], ns_manager)))
    graph.add((bnode, oa.hasBody,
               resolve_uri(value_dict['body'], ns_manager)))
    motivation = value_dict.get('motivation', 'dqv:qualityAssessment')
    graph.add((bnode, oa.motivatedBy,
               resolve_uri(motivation, ns_manager)))
    return bnode


# ──────────────────── Graph Serialization ─────────────────────

def save_graph(graph: Graph, output_path: Path) -> None:
    """Serialize *graph* to TTL with explicit numeric datatypes."""
    try:
        ttl_content = graph.serialize(format='turtle')

        # Scientific notation → xsd:double
        sci_pat = r'(\s)(-?\d+\.?\d*[eE][+-]?\d+)(\s*[;,.\]])'

        def _add_double_type(match):
            before, number, after = match.groups()
            try:
                fv = float(number)
                if fv == 0:
                    dec = "0.0"
                elif 1e-4 <= abs(fv) < 1e6:
                    dec = f"{fv:.10f}".rstrip('0').rstrip('.')
                    if '.' not in dec:
                        dec += '.0'
                else:
                    dec = number
                return f'{before}"{dec}"^^xsd:double{after}'
            except ValueError:
                return f'{before}"{number}"^^xsd:double{after}'

        ttl_content = re.sub(sci_pat, _add_double_type, ttl_content)

        # Bare decimals → xsd:double
        dec_pat = r'(\s)(-?\d+\.\d+)(?!\^\^)(?!")(\s*[;,.\]])'

        def _add_decimal_type(match):
            before, number, after = match.groups()
            if '^^xsd:' in ttl_content[max(0, match.start() - 100):match.end() + 20]:
                return match.group(0)
            return f'{before}"{number}"^^xsd:double{after}'

        ttl_content = re.sub(dec_pat, _add_decimal_type, ttl_content)

        output_path = Path(output_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(ttl_content)

        logger.info(f"Graph serialized to {output_path}")

    except Exception as e:
        logger.error(f"Failed to save graph to {output_path}: {e}")
        raise


# ──────────────────── Validation Support ──────────────────────

def build_validation_graph(
    data_graph: Graph, ontology_graph: Graph = None,
) -> Graph:
    """Create a copy of *data_graph* with injected ``rdf:type`` triples.

    For every URI that appears as an object in *data_graph*, looks up its
    ``rdf:type`` declarations in *ontology_graph* and adds them to the
    copy.  The original *data_graph* is NOT modified.
    """
    if ontology_graph is None:
        return data_graph

    val_graph = Graph()
    for triple in data_graph:
        val_graph.add(triple)

    for _s, _p, o in data_graph:
        if isinstance(o, URIRef):
            for _, _, type_uri in ontology_graph.triples((o, RDF.type, None)):
                val_graph.add((o, RDF.type, type_uri))

    return val_graph


# ──────────────────── Unified Value Dispatch ──────────────────

def add_value_to_graph(
    graph: Graph,
    instance_ref: URIRef,
    property_uri: str,
    value: Any,
    ontology_graph: Graph = None,
    ns_manager=None,
) -> None:
    """Dispatch a single property value to the graph.

    Handles lists, bounds dicts, measurement dicts, quality measurement/
    annotation dicts, and scalar values.  This is the unified dispatch
    used by both ``create_single_instance`` and ``update_instance``.
    """
    if value is None or value == "":
        return

    property_ref = resolve_uri(property_uri, ns_manager)

    if isinstance(value, list):
        for item in value:
            if item is None or item == "":
                continue
            if is_quality_measurement_dict(item):
                bnode = create_quality_measurement(graph, item, ns_manager)
                graph.add((instance_ref, property_ref, bnode))
            elif is_quality_annotation_dict(item):
                bnode = create_quality_certificate(graph, item, ns_manager)
                graph.add((instance_ref, property_ref, bnode))
            elif is_measurement_dict(item):
                try:
                    bnode = create_quantity_value(
                        graph, item, property_uri, ontology_graph, ns_manager)
                    graph.add((instance_ref, property_ref, bnode))
                except (ValueError, TypeError) as exc:
                    logger.debug(
                        f"Skipping incomplete QuantityValue in list "
                        f"for {property_uri}: {exc}")
            else:
                rdf_value = convert_to_rdf_value(item, ns_manager)
                graph.add((instance_ref, property_ref, rdf_value))
        logger.debug(f"Added {len(value)} values for {property_uri}")

    elif is_bounds_dict(value):
        try:
            bnode = create_bounds_quantity_value(
                graph, value, property_uri, ontology_graph, ns_manager)
            graph.add((instance_ref, property_ref, bnode))
        except (ValueError, TypeError) as exc:
            logger.debug(
                f"Skipping invalid bounds QV for {property_uri}: {exc}")

    elif is_measurement_dict(value):
        try:
            bnode = create_quantity_value(
                graph, value, property_uri, ontology_graph, ns_manager)
            graph.add((instance_ref, property_ref, bnode))
        except (ValueError, TypeError) as exc:
            logger.debug(
                f"Skipping incomplete QuantityValue for {property_uri}: {exc}")

    else:
        rdf_value = convert_to_rdf_value(value, ns_manager)
        graph.add((instance_ref, property_ref, rdf_value))
