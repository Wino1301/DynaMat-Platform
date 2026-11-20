"""
High-level domain-specific queries over the DynaMat ontology graph.

Role
----
Wraps :class:`SPARQLExecutor` with query methods that speak in domain
terms — materials, specimens, tests, series types — so callers do not
need to write SPARQL.  Consolidates what previously lived in
``manager.py`` exploration methods and the old ``query_builder.py``.
Also hosts a file-system walker (:func:`discover_elastic_tests`) used
by the SHPB specimen-selection page to surface elastic bar-to-bar
calibration tests without loading them into the ontology graph.

Ontology Terms
--------------
Classes:
- ``dyn:Material`` — returned by :meth:`DomainQueries.get_available_materials`
- ``dyn:Specimen`` — searched by :meth:`DomainQueries.find_specimens`
- ``dyn:MechanicalTest`` — root class for :meth:`DomainQueries.find_tests`
- ``dyn:SHPBCompression`` — filtered by :func:`discover_elastic_tests`
- ``dyn:ElasticTest`` — ``dyn:hasTestType`` value used to pick elastic tests
- ``dyn:SeriesType`` — queried for CSV-to-RDF metadata
- ``dyn:RawSignal``, ``dyn:ProcessedData``, ``dyn:DataSeries`` —
  default series classes surfaced in series-type metadata

Properties:
- ``dyn:hasMaterial``, ``dyn:hasMaterialName``, ``dyn:hasMaterialCode``,
  ``dyn:hasAlloyDesignation``
- ``dyn:hasSpecimenID``, ``dyn:hasShape``, ``dyn:hasSpecimenBatchID``,
  ``dyn:hasManufacturedDate``
- ``dyn:performedOn``, ``dyn:hasUser`` (the test operator, read by
  :meth:`DomainQueries.find_tests`)
- ``dyn:hasTestType``, ``dyn:hasTestID``, ``dyn:hasTestDate``,
  ``dyn:hasIncidentBar``, ``dyn:hasTransmissionBar``
- ``dyn:hasDefaultColumnName``, ``dyn:hasLegendTemplate``,
  ``dyn:hasDefaultSeriesClass``, ``dyn:requiresStrainGauge``
- ``dyn:hasRawSeries``, ``dyn:hasProcessedSeries``, ``dyn:hasUnit``
  (read by :meth:`DomainQueries.get_property_unit` for SI conversion),
  ``dyn:hasPlottingLabel``, ``dyn:hasName``
- ``qudt:hasQuantityKind``, ``qudt:numericValue``, ``qudt:unit``,
  ``qudt:symbol``
- ``gui:hasDisplayName``, ``rdfs:label``, ``rdfs:comment``,
  ``rdfs:subClassOf``, ``rdf:type``, ``owl:Class``

SPARQL Bindings
---------------
Every method below that builds a SPARQL string with caller-supplied
values routes those values through
:mod:`dynamat.ontology.query.binding_helpers` and hands the resulting
dict to :meth:`SPARQLExecutor.execute_query` as the ``bindings``
keyword (which forwards to :func:`rdflib.plugins.sparql.prepareQuery`
``initBindings``).  Per-method ``SPARQL Bindings`` sections enumerate
which interpolations are *structural* (decide which clauses appear; no
injection surface) and which are *value bindings*.  This satisfies the
hardening contract described in
``memory/project_sparql_fstring_hardening.md``.

Related Modules
---------------
- :mod:`dynamat.ontology.query.sparql_executor` — runs the actual
  SPARQL strings against the loaded graph.
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders used by every method that takes caller-supplied filter
  values.
- :mod:`dynamat.ontology.core` — supplies
  :class:`NamespaceManager` for URI resolution.
- :mod:`dynamat.ontology.qudt` — supplies :class:`QUDTManager` for
  unit-symbol lookup; :class:`PropertyUnitResolver` and
  :class:`QUDTConverter` back the unit-resolution façade
  (:meth:`DomainQueries.convert_property_to_si` /
  :meth:`convert_property_from_si`).
- :mod:`dynamat.ontology.manager` — constructs the
  :class:`DomainQueries` instance.
"""

import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF

from ..core import NamespaceManager
from ..qudt import PropertyUnitResolver, QUDTConverter, QUDTManager
from ..types import InstanceResult
from .binding_helpers import (
    bind_uri,
    filter_contains,
    filter_date,
    filter_literal_path_str,
    filter_uri,
    finalize,
)
from .sparql_executor import SPARQLExecutor

logger = logging.getLogger(__name__)


def discover_elastic_tests(elastic_dir: Path) -> List[Dict[str, Any]]:
    """
    Walk *elastic_dir* and return metadata for every elastic SHPB test found.

    Scans subdirectories of *elastic_dir* for TTL files containing
    ``dyn:SHPBCompression`` instances with
    ``dyn:hasTestType dyn:ElasticTest``.  Returns lightweight metadata
    suitable for table display without loading the tests into the main
    ontology graph.

    Parameters
    ----------
    elastic_dir : Path
        Root directory for elastic test data (e.g. ``config.ELASTIC_DIR``).

    Returns
    -------
    list of dict
        One dict per test with keys ``test_id``, ``test_date``,
        ``incident_bar``, ``transmission_bar``, ``file_path``, ``uri``.
        Returns an empty list when the directory does not exist.
    """
    # Local namespace — this function intentionally stays independent of
    # NamespaceManager because it does not have a graph-wide context.
    DYN = Namespace("https://dynamat.utep.edu/ontology#")

    if not elastic_dir.exists():
        return []

    tests: List[Dict[str, Any]] = []

    for folder in sorted(elastic_dir.iterdir()):
        if not folder.is_dir():
            continue

        for ttl_file in folder.glob("*.ttl"):
            try:
                g = Graph()
                g.parse(ttl_file, format="turtle")

                # Find SHPBCompression instances with ElasticTest type
                for subject in g.subjects(RDF.type, DYN.SHPBCompression):
                    test_type = g.value(subject, DYN.hasTestType)
                    if test_type is None or str(test_type) != str(DYN.ElasticTest):
                        continue

                    def _local(uri):
                        s = str(uri)
                        return s.split('#')[-1] if '#' in s else s.split('/')[-1]

                    def _literal(pred):
                        val = g.value(subject, pred)
                        return val.toPython() if isinstance(val, Literal) else (str(val) if val else "")

                    tests.append({
                        'test_id': _literal(DYN.hasTestID),
                        'test_date': str(_literal(DYN.hasTestDate)),
                        'incident_bar': _local(g.value(subject, DYN.hasIncidentBar) or ""),
                        'transmission_bar': _local(g.value(subject, DYN.hasTransmissionBar) or ""),
                        'file_path': str(ttl_file.absolute()),
                        'uri': str(subject),
                    })

            except Exception as e:
                logger.warning(f"Failed to parse elastic test {ttl_file}: {e}")
                continue

    logger.info(f"Discovered {len(tests)} elastic test(s) in {elastic_dir}")
    return tests


class DomainQueries:
    """
    High-level domain-specific query methods.

    Wraps :class:`SPARQLExecutor` so callers can search materials,
    specimens, tests, and series-type metadata without writing SPARQL.
    All URI-handling goes through the injected :class:`NamespaceManager`
    so prefix resolution stays consistent platform-wide, and unit-symbol
    lookups go through the injected :class:`QUDTManager` so new QUDT
    units surface automatically.

    Parameters
    ----------
    sparql_executor : SPARQLExecutor
        Runs the SPARQL strings against the loaded graph.
    namespace_manager : NamespaceManager
        Resolves prefixed URIs against the platform's prefix registry.
    qudt_manager : QUDTManager
        Supplies unit symbols for property-display results.

    Attributes
    ----------
    sparql : SPARQLExecutor
        The injected executor.
    ns : NamespaceManager
        The injected namespace registry.
    qudt : QUDTManager
        The injected QUDT registry.

    Notes
    -----
    Unit-resolution methods (:meth:`get_property_unit`,
    :meth:`convert_property_to_si`, :meth:`convert_property_from_si`)
    are lazy-backed by a :class:`PropertyUnitResolver` constructed on
    first use.  The resolver is cached for the lifetime of this
    instance and emits a one-shot ``logger.warning`` per property URI
    whose ``dyn:hasUnit`` annotation is missing — SHACL does not
    enforce that annotation, so missing units must surface explicitly.
    """

    def __init__(
        self,
        sparql_executor: SPARQLExecutor,
        namespace_manager: NamespaceManager,
        qudt_manager: QUDTManager,
    ):
        self.sparql = sparql_executor
        self.ns = namespace_manager
        self.qudt = qudt_manager

        # Lazy unit resolver — built on first call to
        # get_property_unit / convert_property_to_si / convert_property_from_si
        self._unit_resolver: PropertyUnitResolver | None = None
        # Properties whose missing-unit warning has already fired.
        # Bounded only by the number of distinct ontology properties.
        self._warned_missing_units: set[str] = set()

        # Per-class instance cache for :meth:`get_instances_of_class`.
        # Keyed by ``(class_uri, include_subclasses)`` because the two
        # branches issue different SPARQL queries and yield distinct
        # result sets.  Wiped wholesale on :meth:`clear_caches`; on a
        # full ontology reload the surrounding :class:`OntologyManager`
        # rebuilds this object entirely, so the cache is implicitly
        # fresh after every ``reload_ontology`` call.
        self._instances_cache: dict[tuple[str, bool], list[InstanceResult]] = {}

        logger.info("Domain queries initialized")

    def clear_caches(self) -> None:
        """
        Drop every domain-level cache held on this object.

        Called by :meth:`OntologyManager.clear_caches` to keep the
        invalidation surface in one place.  Currently wipes the
        per-class instance cache populated by
        :meth:`get_instances_of_class`; the lazy unit resolver and the
        warned-missing-unit set are kept because neither depends on
        graph contents that ``clear_caches`` would have invalidated.
        """
        self._instances_cache.clear()

    # ============================================================================
    # UNIT RESOLUTION (PropertyUnitResolver façade)
    # ============================================================================

    def _get_unit_resolver(self) -> PropertyUnitResolver:
        """Return the lazy :class:`PropertyUnitResolver` (constructs on first use)."""
        if self._unit_resolver is None:
            converter = QUDTConverter(self.qudt)
            self._unit_resolver = PropertyUnitResolver(
                self.sparql.graph, converter, namespace_manager=self.ns
            )
        return self._unit_resolver

    def _warn_missing_unit_once(self, property_uri: str) -> None:
        """Emit a one-shot ``logger.warning`` for a property without ``dyn:hasUnit``."""
        if property_uri in self._warned_missing_units:
            return
        self._warned_missing_units.add(property_uri)
        logger.warning(
            f"Property {property_uri} has no dyn:hasUnit annotation; "
            f"SI conversion will pass values through unchanged. "
            f"Add a dyn:hasUnit triple to the property definition to silence this warning."
        )

    def get_property_unit(self, property_uri: str) -> str | None:
        """
        Read ``dyn:hasUnit`` for *property_uri* from the ontology.

        Parameters
        ----------
        property_uri : str
            Prefixed (``'dyn:hasOriginalLength'``) or full URI.

        Returns
        -------
        str or None
            Unit URI (e.g. ``'unit:MilliM'``) or ``None`` when the
            property has no ``dyn:hasUnit`` triple.  A ``None`` result
            also triggers a one-shot warning.
        """
        unit = self._get_unit_resolver().get_property_unit(property_uri)
        if unit is None:
            self._warn_missing_unit_once(property_uri)
        return unit

    def convert_property_to_si(self, value: float, property_uri: str) -> float:
        """
        Convert *value* from the property's storage unit to SI.

        Reads ``dyn:hasUnit`` from the ontology (cached) and delegates
        to :meth:`PropertyUnitResolver.property_value_to_si`.  Returns
        *value* unchanged when no unit is annotated, after emitting a
        one-shot warning for that property.

        Parameters
        ----------
        value : float
            Numeric value in the property's storage unit.
        property_uri : str
            Prefixed or full property URI.

        Returns
        -------
        float
            Value in SI base unit, or *value* unchanged when no unit is
            annotated.
        """
        unit = self._get_unit_resolver().get_property_unit(property_uri)
        if unit is None:
            self._warn_missing_unit_once(property_uri)
            return value
        return self._get_unit_resolver().property_value_to_si(value, property_uri)

    def convert_property_from_si(self, si_value: float, property_uri: str) -> float:
        """
        Convert *si_value* from SI to the property's display unit.

        Mirror of :meth:`convert_property_to_si`.  Returns *si_value*
        unchanged when no unit is annotated, after emitting a one-shot
        warning.

        Parameters
        ----------
        si_value : float
            Numeric value in SI base unit.
        property_uri : str
            Prefixed or full property URI.

        Returns
        -------
        float
            Value in the property's display unit, or *si_value*
            unchanged when no unit is annotated.
        """
        unit = self._get_unit_resolver().get_property_unit(property_uri)
        if unit is None:
            self._warn_missing_unit_once(property_uri)
            return si_value
        return self._get_unit_resolver().property_value_from_si(si_value, property_uri)

    def convert_value_to_si(self, value: float, unit_uri: str) -> float:
        """
        Convert *value* in *unit_uri* directly to SI.

        Mirror of :meth:`convert_property_to_si` for callers that
        already know the source unit URI and need not resolve it from
        a property's ``dyn:hasUnit`` annotation — e.g. when a QV widget
        exposes the user's runtime unit selection.

        Parameters
        ----------
        value : float
            Numeric value in *unit_uri*.
        unit_uri : str
            Source unit URI (full or prefixed).

        Returns
        -------
        float
            Value expressed in the SI base unit of *unit_uri*'s
            quantity kind.
        """
        return self._get_unit_resolver().converter.to_si(value, unit_uri)

    def convert_si_to_unit(self, si_value: float, unit_uri: str) -> float:
        """
        Convert *si_value* directly to *unit_uri*.

        Mirror of :meth:`convert_property_from_si` for cases where the
        display unit is resolved at runtime rather than read from the
        property's static ``dyn:hasUnit`` annotation — e.g.
        compositional unit derivation that picks an Area unit based on
        the input widget's current Length unit.

        Parameters
        ----------
        si_value : float
            Numeric value in SI base unit.
        unit_uri : str
            Target unit URI (full or prefixed).

        Returns
        -------
        float
            *si_value* expressed in *unit_uri*.
        """
        return self._get_unit_resolver().converter.from_si(si_value, unit_uri)

    def find_compositional_unit(
        self,
        base_unit_uri: str,
        target_quantity_kind_uri: str,
        *,
        power: int = 2,
    ) -> str | None:
        """
        Find a unit whose conversion factor equals ``(base unit factor) ** power``.

        Pure QUDT lookup — no compositional URI table.  Given the
        diameter widget's current unit ``unit:IN`` and
        ``qkdv:Area``, returns ``unit:IN2`` because
        ``0.0254 ** 2 ≈ 6.4516e-4`` matches its
        ``conversion_multiplier``.

        Parameters
        ----------
        base_unit_uri : str
            Source unit URI (full or prefixed).  Must be ratio-scale
            (zero offset).
        target_quantity_kind_uri : str
            Quantity kind URI to search within, full or prefixed
            (e.g. ``qkdv:Area``).
        power : int, default ``2``
            Exponent applied to ``base_unit.conversion_multiplier``.
            ``2`` is the only exercised value at present (Length →
            Area); kept as a parameter so the same helper backs future
            cubic-volume or higher-order compositions without further
            edits.

        Returns
        -------
        str or None
            Full unit URI of the matching unit, or ``None`` when
            *base_unit_uri* is unknown, has a non-zero offset, or no
            unit in the target quantity kind matches within QUDT's
            precision.
        """
        base = self.qudt.get_unit_by_uri(self.qudt.normalize_unit_uri(base_unit_uri))
        if base is None or base.conversion_offset != 0.0:
            return None
        target_mult = base.conversion_multiplier ** power
        return self._get_unit_resolver().converter.find_unit_with_multiplier(
            self.qudt.normalize_unit_uri(target_quantity_kind_uri), target_mult
        )

    def get_property_quantity_kind(self, property_uri: str) -> str | None:
        """
        Read ``qudt:hasQuantityKind`` for *property_uri* from the ontology.

        Kind-level counterpart of :meth:`get_property_unit`; delegates
        to :meth:`PropertyUnitResolver.get_property_quantity_kind`
        (memoised per property).  Unlike :meth:`get_property_unit`, a
        missing annotation is silent: most properties (strings, object
        links) legitimately carry no quantity kind.

        Parameters
        ----------
        property_uri : str
            Prefixed (``'dyn:hasOriginalCrossSection'``) or full URI.

        Returns
        -------
        str or None
            Full quantity-kind URI (e.g.
            ``'http://qudt.org/vocab/quantitykind/Area'``), or ``None``
            when the property has no ``qudt:hasQuantityKind`` triple.
        """
        return self._get_unit_resolver().get_property_quantity_kind(property_uri)

    def get_si_unit_for_quantity_kind(self, quantity_kind_uri: str) -> str | None:
        """
        Return the SI unit of a quantity kind.

        Delegates to :meth:`QUDTConverter.find_si_unit_for_quantity_kind`
        (the kind's multiplier-1.0 ratio-scale unit, shortest URI on a
        tie).  Used where a result's display unit cannot follow the
        inputs, e.g. an area computed from lengths entered in different
        units.

        Parameters
        ----------
        quantity_kind_uri : str
            Full or prefixed quantity-kind URI (``'qkdv:Area'``).

        Returns
        -------
        str or None
            Full SI unit URI (``'http://qudt.org/vocab/unit/M2'`` for
            Area), or ``None`` when QUDT has no candidate for the kind.
        """
        return self._get_unit_resolver().converter.find_si_unit_for_quantity_kind(
            self.qudt.normalize_unit_uri(quantity_kind_uri)
        )

    def convert_property_array_to_si(self, array, property_uri: str):
        """
        Convert a numpy array from the property's storage unit to SI.

        Array variant of :meth:`convert_property_to_si` — same lookup,
        same one-shot warning, returns *array* unchanged when no unit
        is annotated.

        Parameters
        ----------
        array : numpy.ndarray
            Input array in the property's storage unit.
        property_uri : str
            Prefixed or full property URI.

        Returns
        -------
        numpy.ndarray
            Array in SI base units, or *array* unchanged on missing
            unit.
        """
        unit = self._get_unit_resolver().get_property_unit(property_uri)
        if unit is None:
            self._warn_missing_unit_once(property_uri)
            return array
        return self._get_unit_resolver().property_array_to_si(array, property_uri)

    def convert_property_array_from_si(self, si_array, property_uri: str):
        """
        Convert a numpy array from SI to the property's display unit.

        Mirror of :meth:`convert_property_array_to_si`.

        Parameters
        ----------
        si_array : numpy.ndarray
            Input array in SI base unit.
        property_uri : str
            Prefixed or full property URI.

        Returns
        -------
        numpy.ndarray
            Array in the property's display unit, or *si_array*
            unchanged on missing unit.
        """
        unit = self._get_unit_resolver().get_property_unit(property_uri)
        if unit is None:
            self._warn_missing_unit_once(property_uri)
            return si_array
        return self._get_unit_resolver().property_array_from_si(si_array, property_uri)

    # ============================================================================
    # ONTOLOGY EXPLORATION - General ontology navigation
    # ============================================================================

    def get_all_classes(self, include_individuals: bool = False) -> List[str]:
        """
        Return every ``owl:Class`` URI in the ontology.

        Parameters
        ----------
        include_individuals : bool, optional
            When ``True``, append the result of
            :meth:`get_all_individuals` before deduplicating.

        Returns
        -------
        list of str
            Sorted, unique URIs.
        """
        query = """
        SELECT DISTINCT ?class WHERE {
            ?class rdf:type owl:Class .
        }
        ORDER BY ?class
        """

        results = self.sparql.execute_query(query)
        classes = [result['class'] for result in results]

        if include_individuals:
            individuals = self.get_all_individuals()
            classes.extend(individuals)

        return sorted(set(classes))

    def get_all_individuals(self) -> List[str]:
        """Return every individual whose ``rdf:type`` is itself an ``owl:Class``."""
        query = """
        SELECT DISTINCT ?individual WHERE {
            ?individual rdf:type ?class .
            ?class rdf:type owl:Class .
        }
        ORDER BY ?individual
        """

        results = self.sparql.execute_query(query)
        return [result['individual'] for result in results]

    def get_class_hierarchy(self, root_class: Optional[str] = None) -> Dict[str, List[str]]:
        """
        Return the subclass hierarchy rooted at *root_class*.

        Parameters
        ----------
        root_class : str, optional
            Root URI.  Defaults to ``dyn:Entity``.

        Returns
        -------
        dict[str, list[str]]
            Parent class URI → list of direct child URIs.
        """
        if root_class is None:
            root_class = str(self.ns.DYN.Entity)

        bindings: dict = {}
        root_ref = bind_uri(bindings, root_class)
        query = f"""
        SELECT ?class ?subclass WHERE {{
            ?subclass rdfs:subClassOf* {root_ref} .
            ?subclass rdfs:subClassOf ?class .
        }}
        """

        results = self.sparql.execute_query(query, bindings=finalize(bindings))

        hierarchy = {}
        for result in results:
            parent = result['class']
            child = result['subclass']

            if parent not in hierarchy:
                hierarchy[parent] = []
            hierarchy[parent].append(child)

        return hierarchy

    def get_instances_of_class(self, class_uri: str, include_subclasses: bool = True) -> List[InstanceResult]:
        """
        Return every instance of *class_uri* with a display name.

        Display-name priority on each instance: ``dyn:hasName``,
        ``dyn:hasMaterialName``, ``dyn:hasSpecimenID``,
        ``rdfs:label``, fallback-from-URI.

        Parameters
        ----------
        class_uri : str
            Class URI: full (``"https://...#Material"``), prefixed
            (``"dyn:Material"``), or a bare local name (``"Material"``,
            defaults to ``dyn:``).  Resolved through
            :meth:`NamespaceManager.resolve_prefixed_uri`.
        include_subclasses : bool, optional
            When ``True`` (default), include instances of all subclasses.

        Returns
        -------
        list[InstanceResult]
            Canonical shape defined in :class:`dynamat.ontology.types.InstanceResult`
            — each element has ``uri`` / ``name`` / ``label`` keys.
            Returns an empty list on SPARQL error.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``class_ref`` — bound URI reference; appears once in either
          branch of the ``include_subclasses`` switch.

        Value bindings (via ``initBindings``):
        - ``class_uri`` → resolved ``URIRef`` in the ``rdfs:subClassOf*`` /
          ``rdf:type`` object position.  An unresolved prefixed string
          would bind as an opaque IRI that matches nothing, so the
          resolution happens before binding.

        Caching
        -------
        Results are memoised per ``(resolved class URI, include_subclasses)``
        pair in ``self._instances_cache``, so the prefixed and full
        spellings of one class share an entry.  The cache is invalidated by
        :meth:`clear_caches` (manual) and replaced wholesale on
        :meth:`OntologyManager.reload_ontology` (the manager rebuilds
        this object).  Empty results from SPARQL errors are *not*
        cached so the next call gets another chance to succeed.
        """
        resolved_class_uri = str(self.ns.resolve_prefixed_uri(class_uri))
        cache_key = (resolved_class_uri, include_subclasses)
        cached = self._instances_cache.get(cache_key)
        if cached is not None:
            return cached

        bindings: dict = {}
        class_ref = bind_uri(bindings, resolved_class_uri)
        if include_subclasses:
            query = f"""
            SELECT DISTINCT ?individual ?label ?name WHERE {{
                ?individual rdf:type ?instanceClass .
                ?instanceClass rdfs:subClassOf* {class_ref} .

                OPTIONAL {{ ?individual rdfs:label ?label }}
                OPTIONAL {{ ?individual dyn:hasName ?name }}
                OPTIONAL {{ ?individual dyn:hasMaterialName ?name }}
                OPTIONAL {{ ?individual dyn:hasSpecimenID ?name }}
            }}
            ORDER BY ?label ?name ?individual
            """
        else:
            query = f"""
            SELECT DISTINCT ?individual ?label ?name WHERE {{
                ?individual rdf:type {class_ref} .

                OPTIONAL {{ ?individual rdfs:label ?label }}
                OPTIONAL {{ ?individual dyn:hasName ?name }}
                OPTIONAL {{ ?individual dyn:hasMaterialName ?name }}
                OPTIONAL {{ ?individual dyn:hasSpecimenID ?name }}
            }}
            ORDER BY ?label ?name ?individual
            """

        try:
            results = self.sparql.execute_query(query, bindings=finalize(bindings))

            instances: List[InstanceResult] = []
            for result in results:
                # Extract display name (prefer name > label > local-name from URI)
                if result.get('name'):
                    display_name = str(result['name'])
                elif result.get('label'):
                    display_name = str(result['label'])
                else:
                    display_name = NamespaceManager.extract_local_name(
                        str(result['individual'])
                    ).replace('_', ' ')

                instances.append({
                    'uri': str(result['individual']),
                    'name': display_name,
                    'label': str(result.get('label', '')),
                })

            logger.debug(f"Found {len(instances)} instances of {class_uri}")
            self._instances_cache[cache_key] = instances
            return instances

        except Exception as e:
            logger.error(f"Failed to get instances of class {class_uri}: {e}")
            return []

    # ============================================================================
    # MATERIAL QUERIES
    # ============================================================================

    def get_available_materials(self) -> List[Dict[str, Any]]:
        """
        Return every ``dyn:Material`` (and subclass) instance with basic properties.

        Returns
        -------
        list of dict
            Raw SPARQL rows with keys ``material``, ``materialName``,
            ``materialCode``, ``alloyDesignation``, ``description``.
        """
        query = """
        SELECT ?material ?materialName ?materialCode ?alloyDesignation ?description WHERE {
            { ?material rdf:type dyn:Material }
            UNION
            { ?material rdf:type ?materialType .
              ?materialType rdfs:subClassOf* dyn:Material }

            OPTIONAL { ?material dyn:hasMaterialName ?materialName }
            OPTIONAL { ?material dyn:hasMaterialCode ?materialCode }
            OPTIONAL { ?material dyn:hasAlloyDesignation ?alloyDesignation }
            OPTIONAL { ?material rdfs:comment ?description }
        }
        ORDER BY ?materialName ?material
        """

        results = self.sparql.execute_query(query)
        return results

    # ============================================================================
    # SPECIMEN QUERIES
    # ============================================================================

    def find_specimens(
        self,
        material_name: Optional[str] = None,
        shape: Optional[str] = None,
        batch_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return specimens matching any combination of filters.

        Parameters
        ----------
        material_name : str, optional
            Filter by ``dyn:hasMaterial/dyn:hasMaterialName``.
        shape : str, optional
            Filter by ``dyn:hasShape``.
        batch_id : str, optional
            Filter by ``dyn:hasSpecimenBatchID``.

        Returns
        -------
        list of dict
            Raw SPARQL rows with ``specimen``, ``specimenId``,
            ``material``, ``shape``, ``batchId``, ``date``.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``filter_clause`` — list of triple patterns whose presence
          depends on which kwargs were supplied.

        Value bindings (via ``initBindings``):
        - ``material_name`` → plain ``Literal``, matched via
          :func:`binding_helpers.filter_literal_path_str` (SPARQL
          ``STR(...)`` coercion) because catalog
          ``dyn:hasMaterialName`` is stored as a language-tagged
          literal (``"A356"@en``).
        - ``shape`` → ``URIRef`` in ``dyn:hasShape`` object position;
          resolved via :meth:`NamespaceManager.resolve_prefixed_uri`,
          so both prefixed (``"dyn:CylindricalShape"``) and full URIs
          work.  Bare local names also resolve via the namespace
          manager's default ``dyn:`` namespace.
        - ``batch_id`` → ``URIRef`` in ``dyn:hasSpecimenBatchID``
          object position; same resolution rules as ``shape``.
        """
        clauses: list = []
        bindings: dict = {}
        if material_name:
            filter_literal_path_str(
                clauses, bindings, "?specimen",
                "dyn:hasMaterial/dyn:hasMaterialName", material_name,
            )
        if shape:
            shape_uri = str(self.ns.resolve_prefixed_uri(shape))
            filter_uri(clauses, bindings, "?specimen", "dyn:hasShape", shape_uri)
        if batch_id:
            batch_uri = str(self.ns.resolve_prefixed_uri(batch_id))
            filter_uri(
                clauses, bindings, "?specimen",
                "dyn:hasSpecimenBatchID", batch_uri,
            )

        filter_clause = " . ".join(clauses) if clauses else ""

        query = f"""
        SELECT ?specimen ?specimenId ?material ?shape ?batchId ?date WHERE {{
            ?specimen rdf:type/rdfs:subClassOf* dyn:Specimen .

            OPTIONAL {{ ?specimen dyn:hasSpecimenID ?specimenId }}
            OPTIONAL {{ ?specimen dyn:hasMaterial ?material }}
            OPTIONAL {{ ?specimen dyn:hasShape ?shape }}
            OPTIONAL {{ ?specimen dyn:hasSpecimenBatchID ?batchId }}
            OPTIONAL {{ ?specimen dyn:hasManufacturedDate ?date }}

            {filter_clause}
        }}
        ORDER BY DESC(?date)
        """

        return self.sparql.execute_query(query, bindings=finalize(bindings))

    # ============================================================================
    # TEST QUERIES
    # ============================================================================

    def find_tests(
        self,
        specimen_id: Optional[str] = None,
        material_name: Optional[str] = None,
        test_type: Optional[str] = None,
        date_from: Optional[Union[str, date]] = None,
        date_to: Optional[Union[str, date]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return mechanical tests matching any combination of filters.

        Parameters
        ----------
        specimen_id : str, optional
            Filter by ``dyn:performedOn/dyn:hasSpecimenID``.
        material_name : str, optional
            Filter by ``dyn:performedOn/dyn:hasMaterial/dyn:hasMaterialName``.
        test_type : str, optional
            Short class name under ``dyn:`` (e.g. ``"SHPBCompression"``).
        date_from, date_to : str or datetime.date, optional
            Inclusive range against ``dyn:hasTestDate``.  Strings are
            used verbatim; date objects are stringified via
            ``.isoformat()``.

        Returns
        -------
        list of dict
            Raw SPARQL rows with ``test``, ``testType``, ``specimen``,
            ``material``, ``date``, ``operator``.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``filter_clause`` — list of triple patterns and FILTERs whose
          presence depends on which kwargs were supplied.

        Value bindings (via ``initBindings``):
        - ``specimen_id`` → plain ``Literal``, matched via
          :func:`binding_helpers.filter_literal_path_str` (SPARQL
          ``STR(...)`` coercion) because catalog
          ``dyn:hasSpecimenID`` is stored as an ``xsd:string``-typed
          literal — plain-bound literals would not match under SPARQL
          term equality.
        - ``material_name`` → plain ``Literal``, same STR-coercion
          path (catalog ``dyn:hasMaterialName`` is stored as a
          language-tagged literal, ``"A356"@en``).
        - ``test_type`` → resolved to a full class URI via
          :meth:`NamespaceManager.resolve_prefixed_uri` then bound as
          ``URIRef`` in the ``rdf:type`` object position.
        - ``date_from`` / ``date_to`` → ``Literal(xsd:date)`` in
          range FILTERs sharing the free variable ``?filterDate``.
        """
        clauses: list = []
        bindings: dict = {}

        if specimen_id:
            filter_literal_path_str(
                clauses, bindings, "?test",
                "dyn:performedOn/dyn:hasSpecimenID", specimen_id,
            )
        if material_name:
            filter_literal_path_str(
                clauses, bindings, "?test",
                "dyn:performedOn/dyn:hasMaterial/dyn:hasMaterialName",
                material_name,
            )
        if test_type:
            class_uri = str(self.ns.resolve_prefixed_uri(f"dyn:{test_type}"))
            type_ref = bind_uri(bindings, class_uri)
            clauses.append(f"?test a {type_ref}")
        if date_from:
            filter_date(clauses, bindings, "?test", "dyn:hasTestDate", date_from, op=">=")
        if date_to:
            filter_date(clauses, bindings, "?test", "dyn:hasTestDate", date_to, op="<=")

        filter_clause = " . ".join(clauses) if clauses else ""

        query = f"""
        SELECT ?test ?testType ?specimen ?material ?date ?operator WHERE {{
            ?test rdf:type ?testType .
            ?testType rdfs:subClassOf* dyn:MechanicalTest .

            OPTIONAL {{ ?test dyn:performedOn ?specimen }}
            OPTIONAL {{ ?test dyn:performedOn/dyn:hasMaterial ?material }}
            OPTIONAL {{ ?test dyn:hasTestDate ?date }}
            OPTIONAL {{ ?test dyn:hasUser ?operator }}

            {filter_clause}
        }}
        ORDER BY DESC(?date)
        """

        return self.sparql.execute_query(query, bindings=finalize(bindings))

    # ============================================================================
    # SERIES TYPE QUERIES (CSV-to-RDF Metadata)
    # ============================================================================

    def get_series_type_metadata(self, column_filter: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Return ``dyn:SeriesType`` individuals keyed by their CSV column name.

        Parameters
        ----------
        column_filter : str, optional
            Substring filter on column names (e.g. ``"_windowed"``).

        Returns
        -------
        dict[str, dict]
            Column name → ``{series_type, quantity_kind, unit,
            legend_template, class_uri, requires_gauge}``.

        Notes
        -----
        Derivation chains (e.g. ``SHPB_DERIVATION_MAP``) are handled by
        module-specific mappings, not stored in the ontology, because
        derivations depend on the analysis method (1-wave vs 3-wave).

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``filter_clause`` — empty string when no ``column_filter`` is
          supplied, otherwise a single ``FILTER(CONTAINS(...))`` line.

        Value bindings (via ``initBindings``):
        - ``column_filter`` → plain ``Literal`` inside
          ``CONTAINS(STR(?columnName), ...)``.
        """
        clauses: list = []
        bindings: dict = {}
        if column_filter:
            filter_contains(clauses, bindings, "?columnName", column_filter)
        filter_clause = " . ".join(clauses) if clauses else ""

        query = f"""
        SELECT ?seriesType ?columnName ?quantityKind ?unit ?legendTemplate
               ?seriesClass ?requiresGauge
        WHERE {{
            ?seriesType rdf:type dyn:SeriesType .
            ?seriesType dyn:hasDefaultColumnName ?columnName .
            {filter_clause}

            OPTIONAL {{ ?seriesType qudt:hasQuantityKind ?quantityKind }}
            OPTIONAL {{ ?seriesType dyn:hasUnit ?unit }}
            OPTIONAL {{ ?seriesType dyn:hasLegendTemplate ?legendTemplate }}
            OPTIONAL {{ ?seriesType dyn:hasDefaultSeriesClass ?seriesClass }}
            OPTIONAL {{ ?seriesType dyn:requiresStrainGauge ?requiresGauge }}
        }}
        ORDER BY ?seriesType
        """

        results = self.sparql.execute_query(query, bindings=finalize(bindings))

        # Process results into a dict keyed by column name
        metadata = {}
        for result in results:
            column_name = result.get('columnName')
            if not column_name:
                continue

            column_name = str(column_name)

            # Skip if already processed (handles duplicate rows)
            if column_name in metadata:
                continue

            series_type_uri = str(result.get('seriesType', ''))
            class_uri = str(result.get('seriesClass', ''))

            # Convert requires_gauge to boolean
            requires_gauge = result.get('requiresGauge')
            if isinstance(requires_gauge, str):
                requires_gauge = requires_gauge.lower() == 'true'
            elif requires_gauge is None:
                requires_gauge = False

            metadata[column_name] = {
                'series_type': series_type_uri,
                'quantity_kind': str(result.get('quantityKind', '')),
                'unit': str(result.get('unit', '')),
                'legend_template': str(result.get('legendTemplate', '')),
                'class_uri': class_uri if class_uri else 'https://dynamat.utep.edu/ontology#DataSeries',
                'requires_gauge': requires_gauge,
            }

        logger.debug(f"Retrieved metadata for {len(metadata)} series types from ontology")
        return metadata

    def get_series_metadata_for_shpb(self) -> Dict[str, Dict[str, Any]]:
        """
        Return SHPB series metadata with ``{analysis_method}`` templates expanded.

        Transforms ontology ``dyn:SeriesType`` metadata into the format
        expected by the SHPB I/O module.  Series whose legend template
        contains ``{analysis_method}`` are expanded into 1-wave and
        3-wave entries (e.g. ``stress → stress_1w, stress_3w``).

        Returns
        -------
        dict[str, dict]
            Column name → ``{series_type, quantity_kind, unit,
            legend_name, analysis_method, class_uri, requires_gauge?}``.

        Notes
        -----
        Derivation chains (``derived_from``) are **not** included here.
        They live in ``SHPB_DERIVATION_MAP`` since derivations depend
        on the analysis method.
        """
        base_metadata = self.get_series_type_metadata()
        expanded = {}

        # Analysis methods with their suffixes
        analysis_methods = [
            ('1-wave', '_1w'),
            ('3-wave', '_3w')
        ]

        for column_name, meta in base_metadata.items():
            legend_template = meta.get('legend_template', '')

            if '{analysis_method}' in legend_template:
                # Expand to method-specific entries (e.g., stress -> stress_1w, stress_3w)
                for method_name, suffix in analysis_methods:
                    new_column = f"{column_name}{suffix}"

                    expanded[new_column] = {
                        'series_type': meta['series_type'],
                        'quantity_kind': meta['quantity_kind'],
                        'unit': meta['unit'],
                        'legend_name': legend_template.format(analysis_method=method_name),
                        'analysis_method': method_name,
                        'class_uri': meta['class_uri'],
                    }
            else:
                # No expansion needed - raw signals or non-method-specific series
                entry = {
                    'series_type': meta['series_type'],
                    'quantity_kind': meta['quantity_kind'],
                    'unit': meta['unit'],
                    'legend_name': legend_template,
                    'class_uri': meta['class_uri'],
                }

                # Add requires_gauge for raw signals
                if meta.get('requires_gauge'):
                    entry['requires_gauge'] = True

                expanded[column_name] = entry

        logger.debug(f"Expanded series metadata to {len(expanded)} entries for SHPB")
        return expanded

    def get_series_for_class(self, class_uri: str, relationship: str) -> List[Dict[str, Any]]:
        """
        Return series linked to *class_uri* via *relationship*.

        Parameters
        ----------
        class_uri : str
            Prefixed or full class URI (e.g. ``"dyn:SHPBCompression"``).
        relationship : str
            Prefixed or full property URI
            (e.g. ``"dyn:hasRawSeries"``).

        Returns
        -------
        list of dict
            Dicts with keys ``series_type_uri``, ``label``,
            ``default_column_name``, ``quantity_kind``, ``unit``.
            Returns an empty list on SPARQL error.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``class_uri`` → ``URIRef`` in subject position.
        - ``relationship`` → ``URIRef`` in predicate position.

        Both URIs are first normalised via
        :meth:`NamespaceManager.resolve_prefixed_uri`, then bound.
        """
        normalized_class = str(self.ns.resolve_prefixed_uri(class_uri))
        normalized_rel = str(self.ns.resolve_prefixed_uri(relationship))

        bindings: dict = {}
        subj_ref = bind_uri(bindings, normalized_class)
        pred_ref = bind_uri(bindings, normalized_rel)

        query = f"""
        SELECT ?seriesType ?label ?columnName ?quantityKind ?unit
        WHERE {{
            {subj_ref} {pred_ref} ?seriesType .
            ?seriesType rdfs:label ?label .
            OPTIONAL {{ ?seriesType dyn:hasDefaultColumnName ?columnName }}
            OPTIONAL {{ ?seriesType qudt:hasQuantityKind ?quantityKind }}
            OPTIONAL {{ ?seriesType dyn:hasUnit ?unit }}
        }}
        ORDER BY ?label
        """

        try:
            results = self.sparql.execute_query(query, bindings=finalize(bindings))

            series_list = []
            for result in results:
                series_list.append({
                    'series_type_uri': str(result.get('seriesType', '')),
                    'label': str(result.get('label', '')),
                    'default_column_name': str(result.get('columnName', '')) if result.get('columnName') else '',
                    'quantity_kind': str(result.get('quantityKind', '')) if result.get('quantityKind') else None,
                    'unit': str(result.get('unit', '')) if result.get('unit') else None,
                })

            logger.debug(f"Found {len(series_list)} series for {class_uri} via {relationship}")
            return series_list

        except Exception as e:
            logger.error(f"Failed to query series for {class_uri} via {relationship}: {e}")
            return []

    def get_raw_series_for_class(self, class_uri: str) -> List[Dict[str, Any]]:
        """Return raw input series required by *class_uri* via ``dyn:hasRawSeries``."""
        return self.get_series_for_class(class_uri, "dyn:hasRawSeries")

    def get_optional_raw_series_for_class(self, class_uri: str) -> List[Dict[str, Any]]:
        """Return raw input series *class_uri* may carry via ``dyn:hasOptionalRawSeries``.

        Same dict shape as :meth:`get_raw_series_for_class`.  A raw file
        without these columns is still complete (e.g. the laser gate
        channel of ``dyn:SHPBCompression``).
        """
        return self.get_series_for_class(class_uri, "dyn:hasOptionalRawSeries")

    def get_windowed_series_metadata(self) -> Dict[str, Dict[str, Any]]:
        """
        Return metadata for ``_windowed`` series types with raw-source mapping.

        Delegates to :meth:`get_series_type_metadata` with a
        ``"_windowed"`` filter, then enriches each entry with a
        ``raw_source`` pointer to the source raw column and a
        ``legend_name`` alias.

        Returns
        -------
        dict[str, dict]
            Windowed column name → ``{series_type, quantity_kind, unit,
            legend_name, raw_source, requires_gauge}``.
        """
        base = self.get_series_type_metadata(column_filter="_windowed")

        # Map windowed column names to raw source names
        raw_source_mapping = {
            'time_windowed': 'time',
            'incident_windowed': 'incident',
            'transmitted_windowed': 'transmitted',
            'reflected_windowed': 'incident',  # Reflected pulse is measured on incident bar
        }

        metadata = {}
        for column_name, meta in base.items():
            metadata[column_name] = {
                'series_type': meta['series_type'],
                'quantity_kind': meta['quantity_kind'],
                'unit': meta['unit'],
                'legend_name': meta.get('legend_template', ''),
                'raw_source': raw_source_mapping.get(column_name, ''),
                'requires_gauge': meta.get('requires_gauge', False),
            }

        return metadata

    # ============================================================================
    # INDIVIDUAL PROPERTY QUERIES (for GUI Property Display)
    # ============================================================================

    def get_individual_properties_with_labels(
        self,
        individual_uri: str,
        property_uris: List[str],
        follow_links: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Return property values annotated with display labels and unit symbols.

        Optimised for GUI display.  When *follow_links* is supplied, the
        named object properties are traversed on the individual and the
        listed nested properties are read from the linked individual
        instead.  Labels use ``gui:hasDisplayName`` → ``rdfs:label`` →
        auto-generated from URI, in priority order.

        Parameters
        ----------
        individual_uri : str
            Prefixed or full URI of the individual to query.
        property_uris : list of str
            Property URIs to retrieve.
        follow_links : dict[str, list[str]], optional
            Object property → nested properties to read on the target.
            e.g. ``{'dyn:hasMaterial': ['dyn:hasWaveSpeed',
            'dyn:hasElasticModulus']}``.

        Returns
        -------
        dict[str, dict]
            Property URI → ``{value, label, unit, unit_symbol}``.

        Examples
        --------
        >>> props = domain_queries.get_individual_properties_with_labels(
        ...     "dyn:IncidentBar_C350",
        ...     ["dyn:hasWaveSpeed", "dyn:hasElasticModulus"],
        ...     follow_links={"dyn:hasMaterial": ["dyn:hasWaveSpeed", "dyn:hasElasticModulus"]}
        ... )
        >>> props["dyn:hasWaveSpeed"]
        {'value': 4953.3, 'label': 'Wave Speed', 'unit': 'unit:M-PER-SEC', 'unit_symbol': 'm/s'}
        """
        result = {}

        # Normalize individual URI
        individual_uri = str(self.ns.resolve_prefixed_uri(individual_uri))

        # Determine which properties to query directly vs via links
        direct_properties = list(property_uris)
        linked_properties = {}

        if follow_links:
            for link_prop, nested_props in follow_links.items():
                # Remove nested properties from direct query
                for np in nested_props:
                    if np in direct_properties:
                        direct_properties.remove(np)
                linked_properties[link_prop] = nested_props

        # Query direct properties
        if direct_properties:
            direct_result = self._query_properties_with_labels(individual_uri, direct_properties)
            result.update(direct_result)

        # Query linked properties (follow object property links)
        if linked_properties:
            for link_prop, nested_props in linked_properties.items():
                # First, get the linked individual URI
                link_uri = str(self.ns.resolve_prefixed_uri(link_prop))
                linked_individual = self._get_linked_individual(individual_uri, link_uri)

                if linked_individual:
                    # Query properties from the linked individual
                    nested_result = self._query_properties_with_labels(linked_individual, nested_props)
                    result.update(nested_result)
                else:
                    logger.debug(f"No linked individual found for {link_prop} on {individual_uri}")

        return result

    def _query_properties_with_labels(
        self,
        individual_uri: str,
        property_uris: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Run the label/unit SPARQL per property and assemble the display dict.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``), re-minted per property
        iteration:
        - ``individual_uri`` → ``URIRef`` in subject position (one
          occurrence).
        - ``normalized_prop`` → ``URIRef``; appears four times in the
          query (predicate of the main triple plus three
          ``gui:hasDisplayName`` / ``rdfs:label`` / ``dyn:hasUnit``
          OPTIONAL annotations).  Bound once; ``initBindings``
          substitutes every occurrence.
        """
        result = {}

        for prop_uri in property_uris:
            # Normalize property URI via NamespaceManager
            normalized_prop = str(self.ns.resolve_prefixed_uri(prop_uri))

            bindings: dict = {}
            subj_ref = bind_uri(bindings, individual_uri)
            prop_ref = bind_uri(bindings, normalized_prop)

            # Query for value, label, unit — handles both plain literals and
            # qudt:QuantityValue blank nodes via COALESCE.
            query = f"""
            SELECT ?value ?displayName ?label ?unit ?unitSymbol ?valueLabel ?valuePlotLabel WHERE {{
                {subj_ref} {prop_ref} ?raw .

                OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
                OPTIONAL {{ ?raw qudt:unit ?qvUnit }}
                BIND(COALESCE(?qvValue, ?raw) AS ?value)

                OPTIONAL {{ {prop_ref} gui:hasDisplayName ?displayName }}
                OPTIONAL {{ {prop_ref} rdfs:label ?label }}
                OPTIONAL {{ {prop_ref} dyn:hasUnit ?annotUnit }}
                BIND(COALESCE(?qvUnit, ?annotUnit) AS ?unit)
                OPTIONAL {{ ?unit qudt:symbol ?unitSymbol }}

                # For object properties, get the label of the linked individual
                OPTIONAL {{ ?value rdfs:label ?valueLabel }}
                OPTIONAL {{ ?value dyn:hasPlottingLabel ?valuePlotLabel }}
            }}
            LIMIT 1
            """

            try:
                results = self.sparql.execute_query(query, bindings=finalize(bindings))

                if results:
                    row = results[0]
                    raw_value = row.get('value')
                    value = raw_value

                    # Check if value is a URI (object property) and resolve its label
                    value_is_uri = False
                    if value is not None:
                        value_str = str(value)
                        if value_str.startswith('http') or '#' in value_str:
                            value_is_uri = True
                            # Use rdfs:label first (descriptive), then plotting label, then formatted URI
                            value_label = row.get('valueLabel')
                            value_plot_label = row.get('valuePlotLabel')
                            if value_label:
                                value = str(value_label)
                            elif value_plot_label:
                                value = str(value_plot_label)
                            else:
                                # Fallback to formatted URI fragment
                                value = self._generate_label_from_uri(value_str)
                        else:
                            # Not a URI, try numeric conversion
                            try:
                                value = float(value)
                            except (ValueError, TypeError):
                                value = str(value)

                    # Determine display label (priority: displayName > label > auto-generated)
                    display_label = (
                        row.get('displayName') or
                        row.get('label') or
                        self._generate_label_from_uri(prop_uri)
                    )

                    # Get unit info (only for datatype properties)
                    unit = row.get('unit') if not value_is_uri else None
                    unit_symbol = row.get('unitSymbol') if not value_is_uri else None

                    # If no symbol from query, fall back to QUDTManager
                    if unit and not unit_symbol:
                        unit_symbol = self._extract_unit_symbol_from_uri(str(unit))

                    result[prop_uri] = {
                        'value': value,
                        'label': str(display_label) if display_label else self._generate_label_from_uri(prop_uri),
                        'unit': str(unit) if unit else None,
                        'unit_symbol': str(unit_symbol) if unit_symbol else None
                    }

            except Exception as e:
                logger.warning(f"Failed to query property {prop_uri}: {e}")

        return result

    def _get_linked_individual(self, individual_uri: str, link_property_uri: str) -> Optional[str]:
        """
        Return the linked-individual URI via *link_property_uri*, or ``None``.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``individual_uri`` → ``URIRef`` in subject position.
        - ``link_property_uri`` → ``URIRef`` in predicate position.
        """
        bindings: dict = {}
        subj_ref = bind_uri(bindings, individual_uri)
        pred_ref = bind_uri(bindings, link_property_uri)

        query = f"""
        SELECT ?linked WHERE {{
            {subj_ref} {pred_ref} ?linked .
        }}
        LIMIT 1
        """

        try:
            results = self.sparql.execute_query(query, bindings=finalize(bindings))
            if results:
                return str(results[0]['linked'])
        except Exception as e:
            logger.warning(f"Failed to get linked individual: {e}")

        return None

    def _generate_label_from_uri(self, uri: str) -> str:
        """Fallback label from a property URI (``'dyn:hasWaveSpeed'`` → ``'Wave Speed'``)."""
        # Extract local name
        if ':' in uri:
            local_name = uri.split(':')[-1]
        elif '/' in uri:
            local_name = uri.split('/')[-1]
        elif '#' in uri:
            local_name = uri.split('#')[-1]
        else:
            local_name = uri

        # Remove 'has' prefix if present
        if local_name.startswith('has'):
            local_name = local_name[3:]

        # Insert spaces before capital letters
        result = []
        for i, char in enumerate(local_name):
            if i > 0 and char.isupper():
                result.append(' ')
            result.append(char)

        return ''.join(result).strip()

    def _extract_unit_symbol_from_uri(self, unit_uri: str) -> str:
        """Look up the unit's short-form symbol via :class:`QUDTManager`; fall back to the URI local name."""
        unit = self.qudt.get_unit_by_uri(unit_uri)
        if unit and unit.symbol:
            return unit.symbol

        # Fallback: strip the URI to its local name
        if '/' in unit_uri:
            return unit_uri.split('/')[-1]
        if '#' in unit_uri:
            return unit_uri.split('#')[-1]
        if ':' in unit_uri:
            return unit_uri.split(':')[-1]
        return unit_uri
