"""SHPB-domain SPARQL queries for bar / specimen / material / gauge properties.

Role
----
Hosts the SHPB-specific batch queries that previously lived duplicated
across :mod:`dynamat.mechanical.shpb.metrics.bridge`,
:mod:`dynamat.mechanical.shpb.io.calculator_builder`, and
:mod:`dynamat.mechanical.shpb.io.specimen_loader`.  Bar / specimen /
material / gauge property batch queries return numeric values plus
standard uncertainties in one call, with ``qudt:QuantityValue`` BNode
unwrapping handled inline via SPARQL ``COALESCE``.

Independent of :class:`DomainQueries` — :class:`DomainQueries` hosts
platform-wide infrastructure (materials, specimens, generic tests),
while :class:`SHPBDomainQueries` is specialised to the SHPB
experimental setup (bars, gauges, equipment links, paired
geometry+uncertainty extraction).

The class deliberately does not depend on
:mod:`dynamat.mechanical.shpb.io` — it would invert the layering
(``ontology`` should not consume from ``mechanical``).  All work is
done through :class:`SPARQLExecutor` + :class:`NamespaceManager` +
the shared :func:`extract_numeric_value` /
:func:`extract_uncertainty_value` helpers.

Ontology Terms
--------------
Classes:
- ``dyn:SHPBCompression`` — root class for
  :meth:`SHPBDomainQueries.get_test_equipment_uris` lookups

Properties:
- ``dyn:hasOriginalLength``, ``dyn:hasOriginalDiameter``,
  ``dyn:hasOriginalCrossSection`` — bar geometry
- ``dyn:hasOriginalHeight``, ``dyn:hasFinalHeight``,
  ``dyn:hasFinalDiameter`` — specimen geometry (height-shaped)
- ``dyn:hasMaterial`` — bar/specimen → material link
- ``dyn:hasDensity``, ``dyn:hasWaveSpeed``, ``dyn:hasElasticModulus``,
  ``dyn:hasPoissonsRatio``, ``dyn:hasSpecificHeat`` — material props
- ``dyn:hasGaugeFactor``, ``dyn:hasGaugeResistance``,
  ``dyn:hasCalibrationVoltage``, ``dyn:hasCalibrationResistance``,
  ``dyn:hasDistanceFromSpecimen`` — strain-gauge calibration
- ``dyn:hasStrikerBar``, ``dyn:hasIncidentBar``,
  ``dyn:hasTransmissionBar``, ``dyn:hasIncidentStrainGauge``,
  ``dyn:hasTransmissionStrainGauge``, ``dyn:performedOn`` —
  test → equipment / specimen links
- ``qudt:numericValue``, ``qudt:standardUncertainty`` — QV BNode
  values unwrapped via SPARQL ``COALESCE``
- ``dyn:SpecifiedValue`` / ``dyn:MeasuredValue`` / ``dyn:DeterminedValue``
  and ``dyn:hasValueRoleOrder`` — rank a property's values when it holds
  several, first by role in the property's read order
- ``dc:source`` — then by source (``"Consensus"`` / ``"User"`` /
  ``"Experimental"`` / ``"Literature"``); the value, its uncertainty and
  its metadata come from the same node

SPARQL Bindings
---------------
Every query method routes caller-supplied URIs (individual + property)
through :mod:`dynamat.ontology.query.binding_helpers` and hands the
resulting dict to :meth:`SPARQLExecutor.execute_query` as the
``bindings`` keyword (which forwards to
:func:`rdflib.plugins.sparql.prepareQuery` ``initBindings``).  All
URI inputs first pass through :meth:`NamespaceManager.resolve_prefixed_uri`
to normalise prefixed / bare shapes to full URIs, then bind as
``URIRef``.  Per-method ``SPARQL Bindings`` sections enumerate the
*structural* interpolations (predicate prefixes, internal namespace
constants — no injection surface) and *value bindings* (the
caller-supplied URIs).

Related Modules
---------------
- :mod:`dynamat.ontology.query.sparql_executor` — runs the SPARQL
  strings against the loaded graph
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by every query method
- :mod:`dynamat.ontology.query.quantity_helpers` — supplies
  :func:`extract_numeric_value` and :func:`extract_uncertainty_value`
  for value coercion
- :mod:`dynamat.ontology.core` — supplies :class:`NamespaceManager`
  for URI resolution
- :mod:`dynamat.ontology.manager` — wires up
  :attr:`OntologyManager.shpb_queries` alongside
  :attr:`OntologyManager.domain_queries`
- :mod:`dynamat.mechanical.shpb.metrics.bridge` — primary consumer
  (bar density, specimen-material lookups)
- :mod:`dynamat.mechanical.shpb.io.calculator_builder` — consumer
  (specimen material density + specific heat for the SS calculator)
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

from .binding_helpers import bind_uri, finalize
from ..value_roles import entry_role, role_from, role_of_class, role_order
from .quantity_helpers import extract_numeric_value, extract_uncertainty_value, measurement_rank
from .sparql_executor import SPARQLExecutor
from ..core import NamespaceManager
from ..qudt import QUDTManager

if TYPE_CHECKING:
    from ..manager import OntologyManager

logger = logging.getLogger(__name__)


def _preferred_row(rows: list[dict], order: tuple[str, ...] = (),
                   entry: str | None = None) -> dict | None:
    """The row of the value a reader takes from a property holding several.

    :func:`~dynamat.ontology.query.quantity_helpers.measurement_rank`
    (the role in the property's read *order*, then ``source``, then
    value) for the value, its uncertainty and its metadata alike, so
    the three readers always describe the same ``qudt:QuantityValue``
    node, the one :func:`~dynamat.ontology.query.quantity_helpers.preferred_measurement`
    takes.  A row without ``roleType`` (a value written before roles)
    takes the role its ``source`` fixes, else *entry*.
    """
    if not rows:
        return None
    return min(rows, key=lambda row: measurement_rank(
        role_from(role_of_class(row.get("roleType")), row.get("source"), entry),
        row.get("source"), row.get("value"), order))


class SHPBDomainQueries:
    """High-level SPARQL queries scoped to the SHPB testing domain.

    Wraps :class:`SPARQLExecutor` so callers can read bar / specimen /
    material / gauge properties without writing SPARQL.  Every batch
    method returns a flat dict keyed by the property's ontology local
    name (e.g. ``'hasDensity'``); geometry methods additionally
    return matching ``'<prop>_unc'`` keys for any property carrying
    a ``qudt:standardUncertainty``.

    All URI inputs accept any of the three shapes resolved by
    :meth:`NamespaceManager.resolve_prefixed_uri`: full ``http://``
    URI, prefixed short form (``'dyn:hasFoo'``), or bare local name
    (``'hasFoo'`` — defaults to the ``dyn:`` namespace).

    Parameters
    ----------
    ontology_manager : OntologyManager
        Source of the SPARQL executor, namespace manager, and QUDT
        manager.

    Attributes
    ----------
    sparql : SPARQLExecutor
        Runs the SPARQL strings.
    ns : NamespaceManager
        URI resolver.
    qudt : QUDTManager
        Unit-symbol registry (held for parity with :class:`DomainQueries`;
        not currently consumed by any method here).

    Notes
    -----
    QV BNode unwrapping is handled inline via SPARQL ``COALESCE``
    rather than at the Python layer — the query itself returns the
    scalar value whether the property stores a flat literal or a
    ``qudt:QuantityValue`` blank node.

    Property name groups (e.g. :attr:`SPECIMEN_MATERIAL_PROPS`) are
    class-level constants so consumers can iterate them when
    constructing follow-up queries (e.g. unit conversion via
    :meth:`DomainQueries.convert_property_to_si`).
    """

    BAR_GEOMETRY_PROPS: tuple[str, ...] = (
        "hasOriginalLength",
        "hasOriginalDiameter",
        "hasOriginalCrossSection",
    )
    BAR_MATERIAL_PROPS: tuple[str, ...] = (
        "hasDensity",
        "hasWaveSpeed",
        "hasElasticModulus",
    )
    SPECIMEN_GEOMETRY_PROPS: tuple[str, ...] = (
        "hasOriginalHeight",
        "hasOriginalDiameter",
        "hasOriginalCrossSection",
        "hasFinalHeight",
        "hasFinalDiameter",
    )
    SPECIMEN_MATERIAL_PROPS: tuple[str, ...] = (
        "hasDensity",
        "hasWaveSpeed",
        "hasElasticModulus",
        "hasPoissonsRatio",
        "hasSpecificHeat",
    )
    GAUGE_PROPS: tuple[str, ...] = (
        "hasGaugeFactor",
        "hasGaugeResistance",
        "hasCalibrationVoltage",
        "hasCalibrationResistance",
        "hasDistanceFromSpecimen",
    )

    _TEST_EQUIPMENT_KEYS: tuple[str, ...] = (
        "striker_bar",
        "incident_bar",
        "transmission_bar",
        "incident_gauge",
        "transmission_gauge",
        "specimen",
    )

    def __init__(self, ontology_manager: "OntologyManager"):
        self.ontology = ontology_manager
        self.sparql: SPARQLExecutor = ontology_manager.sparql_executor
        self.ns: NamespaceManager = ontology_manager.namespace_manager
        self.qudt: QUDTManager = ontology_manager.qudt_manager
        logger.info("SHPB domain queries initialized")

    def _role_order(self, prop: str) -> tuple[tuple[str, ...], str | None]:
        """``(read order, entry role)`` of a property, for :func:`_preferred_row`."""
        graph = self.ontology.graph
        return role_order(graph, prop), entry_role(graph, prop)

    # ============================================================================
    # GENERIC PROPERTY QUERIES
    # ============================================================================
    # Single source of truth for the SHPB pipeline's property-extraction
    # primitives.  Used by the batch query methods below
    # (:meth:`get_bar_properties`, :meth:`get_specimen_geometry`, etc.)
    # and consumed directly by SHPB I/O / metrics / wizard pages.
    # :class:`SpecimenLoader`'s same-named methods now delegate here.

    def get_property_value(
        self, individual_uri: str, property_name: str
    ) -> Any:
        """Extract a scalar property value from *individual_uri*.

        Handles ``qudt:QuantityValue`` BNodes via SPARQL ``COALESCE``.
        Returns ``None`` when the property is absent.  A property with
        several values (a catalog entry's Literature value beside its
        Consensus one) yields the value ranked first by its role, then its
        ``dc:source``
        (:func:`~dynamat.ontology.query.quantity_helpers.measurement_rank`);
        :meth:`get_property_uncertainty` and
        :meth:`get_property_with_metadata` pick the same node.

        Parameters
        ----------
        individual_uri : str
            Prefixed, full, or bare-local-name URI of the individual.
        property_name : str
            Same shape options as *individual_uri*.

        Returns
        -------
        Any
            Float for numeric values, str for URI / string values, or
            ``None`` when the triple is missing.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``individual_uri`` → ``URIRef`` in subject position.
        - ``property_name`` → ``URIRef`` in predicate position.
        """
        ind = self.ns.resolve_prefixed_uri(individual_uri)
        prop = self.ns.resolve_prefixed_uri(property_name)

        bindings: dict = {}
        ind_ref = bind_uri(bindings, ind)
        prop_ref = bind_uri(bindings, prop)

        query = f"""
        PREFIX qudt: <http://qudt.org/schema/qudt/>
        PREFIX dc: <http://purl.org/dc/terms/>
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?value ?source ?roleType WHERE {{
            {ind_ref} {prop_ref} ?raw .
            OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
            OPTIONAL {{ ?raw dc:source ?source }}
            OPTIONAL {{ ?raw a ?roleType .
                       FILTER(?roleType IN (dyn:SpecifiedValue, dyn:MeasuredValue, dyn:DeterminedValue)) }}
            BIND(COALESCE(?qvValue, ?raw) AS ?value)
        }}
        """
        row = _preferred_row(self.sparql.execute_query(query, bindings=finalize(bindings)),
                             *self._role_order(prop))
        if row is None:
            return None

        raw = row.get("value")
        if raw is None:
            return None

        # Try numeric coercion first; fall back to str for URIs / labels.
        numeric = extract_numeric_value(raw)
        if numeric is not None:
            return numeric
        return str(raw)

    def get_property_with_metadata(
        self, individual_uri: str, property_name: str
    ) -> dict[str, Any] | None:
        """Extract a property value plus its unit + quantity-kind metadata.

        Companion to :meth:`get_property_value` for callers that need
        the QV BNode's ``qudt:unit`` and ``qudt:hasQuantityKind`` in
        addition to the scalar.  Falls back to the property's
        T-Box annotations (``dyn:hasUnit`` / ``qudt:hasQuantityKind``
        on the property definition) when the BNode does not carry
        those triples directly.

        Parameters
        ----------
        individual_uri : str
            Prefixed, full, or bare-local-name URI of the individual.
        property_name : str
            Same shape options as *individual_uri*.

        Returns
        -------
        dict or None
            ``{'value': scalar, 'unit': local-name str or None,
            'quantity_kind': local-name str or None,
            'raw_value': original RDF term}`` — or ``None`` when
            the property is absent.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``<{self.ns.DYN}hasUnit>`` — platform-controlled namespace
          constant for the T-Box ``dyn:hasUnit`` annotation lookup.

        Value bindings (via ``initBindings``):
        - ``individual_uri`` → ``URIRef`` in subject position (1×).
        - ``property_name`` → ``URIRef`` reused in 3 positions: the
          main triple's predicate and the two T-Box annotation
          subjects (``dyn:hasUnit`` / ``qudt:hasQuantityKind``).
          Bound once; ``initBindings`` substitutes every occurrence.
        """
        ind = self.ns.resolve_prefixed_uri(individual_uri)
        prop = self.ns.resolve_prefixed_uri(property_name)

        bindings: dict = {}
        ind_ref = bind_uri(bindings, ind)
        prop_ref = bind_uri(bindings, prop)

        query = f"""
        PREFIX qudt: <http://qudt.org/schema/qudt/>
        PREFIX dc: <http://purl.org/dc/terms/>
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?value ?unit ?quantityKind ?source ?roleType WHERE {{
            {ind_ref} {prop_ref} ?raw .
            OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
            OPTIONAL {{ ?raw qudt:unit ?qvUnit }}
            OPTIONAL {{ ?raw qudt:hasQuantityKind ?qvQK }}
            OPTIONAL {{ ?raw dc:source ?source }}
            OPTIONAL {{ ?raw a ?roleType .
                       FILTER(?roleType IN (dyn:SpecifiedValue, dyn:MeasuredValue, dyn:DeterminedValue)) }}
            BIND(COALESCE(?qvValue, ?raw) AS ?value)
            OPTIONAL {{ {prop_ref} <{self.ns.DYN}hasUnit> ?annotUnit }}
            OPTIONAL {{ {prop_ref} qudt:hasQuantityKind ?annotQK }}
            BIND(COALESCE(?qvUnit, ?annotUnit) AS ?unit)
            BIND(COALESCE(?qvQK, ?annotQK) AS ?quantityKind)
        }}
        """
        row = _preferred_row(self.sparql.execute_query(query, bindings=finalize(bindings)),
                             *self._role_order(prop))
        if row is None:
            return None

        raw = row.get("value")
        if raw is None:
            return None

        numeric = extract_numeric_value(raw)
        value = numeric if numeric is not None else str(raw)

        unit = row.get("unit")
        qkind = row.get("quantityKind")
        return {
            "value": value,
            "unit": NamespaceManager.extract_local_name(str(unit)) if unit else None,
            "quantity_kind": (
                NamespaceManager.extract_local_name(str(qkind)) if qkind else None
            ),
            "raw_value": raw,
        }

    def get_property_uncertainty(
        self, individual_uri: str, property_name: str
    ) -> float | None:
        """Extract ``qudt:standardUncertainty`` from a QV BNode.

        Returns positive values only — zero / negative / missing
        all yield ``None`` so callers can treat any non-positive
        uncertainty as absent.  Read off the node
        :meth:`get_property_value` takes, never off another value of
        the property (a Literature value never carries a Consensus
        uncertainty).

        Parameters
        ----------
        individual_uri : str
            Prefixed, full, or bare-local-name URI of the individual.
        property_name : str
            Same shape options as *individual_uri*.

        Returns
        -------
        float or None
            The positive uncertainty value, or ``None`` when missing
            or non-positive.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``individual_uri`` → ``URIRef`` in subject position.
        - ``property_name`` → ``URIRef`` in predicate position.
        """
        ind = self.ns.resolve_prefixed_uri(individual_uri)
        prop = self.ns.resolve_prefixed_uri(property_name)

        bindings: dict = {}
        ind_ref = bind_uri(bindings, ind)
        prop_ref = bind_uri(bindings, prop)

        query = f"""
        PREFIX qudt: <http://qudt.org/schema/qudt/>
        PREFIX dc: <http://purl.org/dc/terms/>
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?value ?unc ?source ?roleType WHERE {{
            {ind_ref} {prop_ref} ?raw .
            OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
            OPTIONAL {{ ?raw qudt:standardUncertainty ?unc }}
            OPTIONAL {{ ?raw dc:source ?source }}
            OPTIONAL {{ ?raw a ?roleType .
                       FILTER(?roleType IN (dyn:SpecifiedValue, dyn:MeasuredValue, dyn:DeterminedValue)) }}
            BIND(COALESCE(?qvValue, ?raw) AS ?value)
        }}
        """
        row = _preferred_row(self.sparql.execute_query(query, bindings=finalize(bindings)),
                             *self._role_order(prop))
        if row is None or row.get("unc") is None:
            return None
        return extract_uncertainty_value(row.get("unc"))

    def get_multiple_properties(
        self, individual_uri: str, property_names: tuple[str, ...] | list[str]
    ) -> dict[str, Any]:
        """Batch-call :meth:`get_property_value` over *property_names*.

        N+1 SPARQL round-trips for N properties — acceptable for the
        small fixed property sets the SHPB pipeline reads (typically
        2-5).  Single-query batching is queued under the f-string
        parameterisation pass.

        Parameters
        ----------
        individual_uri : str
            Prefixed, full, or bare-local-name URI of the individual.
        property_names : tuple or list of str
            Property names to extract.

        Returns
        -------
        dict
            ``property_name -> value`` (or ``None`` for missing
            properties).
        """
        return {
            prop: self.get_property_value(individual_uri, prop)
            for prop in property_names
        }

    def _get_multiple_uncertainties(
        self, individual_uri: str, property_names: tuple[str, ...]
    ) -> dict[str, float | None]:
        """Batch-call :meth:`get_property_uncertainty` keyed as ``'<prop>_unc'``."""
        return {
            f"{prop}_unc": self.get_property_uncertainty(individual_uri, prop)
            for prop in property_names
        }

    # ============================================================================
    # PUBLIC SHPB DOMAIN QUERIES
    # ============================================================================

    def get_bar_properties(self, bar_uri: str) -> dict[str, Any]:
        """Return bar geometry plus the resolved material's elastic properties.

        Follows ``dyn:hasMaterial`` to read the bar's density, wave
        speed, and elastic modulus from the linked material individual.

        Parameters
        ----------
        bar_uri : str
            Bar individual URI (prefixed / full / bare).

        Returns
        -------
        dict
            Geometry keys (:attr:`BAR_GEOMETRY_PROPS`), ``'hasMaterial'``
            (the linked material URI as str, or ``None``), and material
            keys (:attr:`BAR_MATERIAL_PROPS`) when ``hasMaterial``
            resolves.  Missing properties yield ``None``.
        """
        result = self.get_multiple_properties(bar_uri, self.BAR_GEOMETRY_PROPS)

        material_uri = self.get_property_value(bar_uri, "hasMaterial")
        result["hasMaterial"] = material_uri

        if material_uri:
            result.update(
                self.get_multiple_properties(
                    str(material_uri), self.BAR_MATERIAL_PROPS
                )
            )

        return result

    def get_bar_density(self, material_uri: str) -> float | None:
        """Return the bar material's density.

        Replaces the silent ``8.0825`` (C350 maraging steel) fallback
        previously hardcoded in
        :func:`dynamat.mechanical.shpb.metrics.bridge._lookup_bar_density`
        — callers must handle ``None`` (or substitute their own
        default) when the material lacks a density triple.

        Parameters
        ----------
        material_uri : str
            Material individual URI.

        Returns
        -------
        float or None
            Density value (in the property's storage unit; convert
            via :meth:`DomainQueries.convert_property_to_si`), or
            ``None`` when missing.
        """
        return self.get_property_value(material_uri, "hasDensity")

    def get_specimen_material_properties(
        self, material_uri: str
    ) -> dict[str, Any]:
        """Return specimen-material elastic + thermal properties.

        Parameters
        ----------
        material_uri : str
            Material individual URI.

        Returns
        -------
        dict
            Keys from :attr:`SPECIMEN_MATERIAL_PROPS`.  Missing
            properties yield ``None``.
        """
        return self.get_multiple_properties(
            material_uri, self.SPECIMEN_MATERIAL_PROPS
        )

    def get_specimen_geometry(self, specimen_uri: str) -> dict[str, Any]:
        """Return specimen geometry (original + final) plus their uncertainties.

        Parameters
        ----------
        specimen_uri : str
            Specimen individual URI.

        Returns
        -------
        dict
            Geometry keys (:attr:`SPECIMEN_GEOMETRY_PROPS`) plus
            matching ``'<prop>_unc'`` keys for any property whose QV
            BNode carries ``qudt:standardUncertainty``.  Missing
            properties / uncertainties yield ``None``.
        """
        result = self.get_multiple_properties(
            specimen_uri, self.SPECIMEN_GEOMETRY_PROPS
        )
        result.update(
            self._get_multiple_uncertainties(
                specimen_uri, self.SPECIMEN_GEOMETRY_PROPS
            )
        )
        return result

    def get_gauge_properties(self, gauge_uri: str) -> dict[str, Any]:
        """Return strain-gauge calibration + position properties.

        Parameters
        ----------
        gauge_uri : str
            Strain-gauge individual URI.

        Returns
        -------
        dict
            Keys from :attr:`GAUGE_PROPS`.  Missing properties yield
            ``None``.
        """
        return self.get_multiple_properties(gauge_uri, self.GAUGE_PROPS)

    def get_test_equipment_uris(
        self, test_uri: str
    ) -> dict[str, str | None]:
        """Return the equipment URIs linked from an SHPB test instance.

        Single-query batch resolution of all equipment links on an
        ``SHPBCompression`` test — replaces a multi-OPTIONAL SPARQL
        block previously inlined in the deleted
        ``shpb.utils.reanalysis`` module.  Headless recomputation now
        lives in :func:`dynamat.mechanical.shpb.reprocess
        .reprocess_specimen`, which resolves equipment through this
        method's sibling batch queries.

        Parameters
        ----------
        test_uri : str
            ``dyn:SHPBCompression`` instance URI.

        Returns
        -------
        dict
            Always returns the six keys
            (:attr:`_TEST_EQUIPMENT_KEYS`); missing links yield
            ``None``.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``dyn_ns`` — platform-controlled namespace URI, declared as
          a ``PREFIX dyn:`` so the OPTIONAL predicates resolve.

        Value bindings (via ``initBindings``):
        - ``test_uri`` → ``URIRef`` reused in 6 OPTIONAL clauses (one
          per equipment link).  Bound once; ``initBindings``
          substitutes every occurrence.
        """
        ind = self.ns.resolve_prefixed_uri(test_uri)
        dyn_ns = str(self.ns.DYN)

        bindings: dict = {}
        ind_ref = bind_uri(bindings, ind)

        query = f"""
        PREFIX dyn: <{dyn_ns}>
        SELECT ?strikerBar ?incidentBar ?transmissionBar
               ?incGauge ?trsGauge ?specimen WHERE {{
            OPTIONAL {{ {ind_ref} dyn:hasStrikerBar ?strikerBar }}
            OPTIONAL {{ {ind_ref} dyn:hasIncidentBar ?incidentBar }}
            OPTIONAL {{ {ind_ref} dyn:hasTransmissionBar ?transmissionBar }}
            OPTIONAL {{ {ind_ref} dyn:hasIncidentStrainGauge ?incGauge }}
            OPTIONAL {{ {ind_ref} dyn:hasTransmissionStrainGauge ?trsGauge }}
            OPTIONAL {{ {ind_ref} dyn:performedOn ?specimen }}
        }}
        LIMIT 1
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if not results:
            return {key: None for key in self._TEST_EQUIPMENT_KEYS}

        row = results[0]

        def _str_or_none(key: str) -> str | None:
            val = row.get(key)
            return str(val) if val is not None else None

        return {
            "striker_bar": _str_or_none("strikerBar"),
            "incident_bar": _str_or_none("incidentBar"),
            "transmission_bar": _str_or_none("transmissionBar"),
            "incident_gauge": _str_or_none("incGauge"),
            "transmission_gauge": _str_or_none("trsGauge"),
            "specimen": _str_or_none("specimen"),
        }
