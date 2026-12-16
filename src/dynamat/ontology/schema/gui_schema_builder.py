"""
Turn ontology class + property definitions into :class:`ClassMetadata` bundles for the form builder.

Role
----
Consumes ``dyn:`` class definitions, ``gui:`` annotations, and QUDT unit
metadata, and produces :class:`ClassMetadata` / :class:`PropertyMetadata`
objects (defined in :mod:`~dynamat.ontology.schema.metadata`) that the
form builder turns into PyQt widgets. Sits between the raw SPARQL layer
(:class:`SPARQLExecutor`) and the GUI form builder — callers should
never reach into the ontology directly for form-building data.

Ontology Terms
--------------
- ``rdfs:domain`` / ``rdfs:range`` / ``rdfs:subClassOf`` — class hierarchy
  traversal for property discovery
- ``rdfs:label`` / ``rdfs:comment`` — human-readable labels and descriptions
- ``gui:hasDisplayName`` — widget label
- ``gui:hasFormGroup`` — section a property belongs to (properties without
  this annotation are filtered out of forms)
- ``gui:hasDisplayOrder`` / ``gui:hasGroupOrder`` — widget ordering;
  ``gui:hasGroupOrder`` is required on every property that carries
  ``gui:hasFormGroup``: a class with a form property lacking it raises
  :class:`MissingGroupOrderError` and its form does not build
- ``gui:isReadOnly`` — renders the widget as read-only
- ``gui:requiresProvenance`` — routes the widget factory to the
  ProvenancedQuantityValueWidget for catalog-class measurements
- ``gui:hasDefaultValue`` — initial widget value
- ``gui:hasSelectorRole`` — column / detail / filter role in selector dialogs
- ``dyn:isRequired`` / ``dyn:hasMinValue`` / ``dyn:hasMaxValue`` /
  ``dyn:hasUnit`` / ``dyn:hasWidgetType`` — extra GUI constraints
- ``qudt:hasQuantityKind`` — measurement quantity kind (drives unit combo)
- ``dyn:hasValueRole`` / ``dyn:hasValueRoleOrder`` — a measurement's
  entry role and the roles it holds (``value_role`` /
  ``value_role_order``)
- ``owl:FunctionalProperty`` — marks single-valued properties

Related Modules
---------------
- :mod:`dynamat.ontology.schema.metadata` — dataclasses produced by this
  builder (:class:`UnitInfo`, :class:`PropertyMetadata`,
  :class:`ClassMetadata`)
- :mod:`dynamat.ontology.query` — underlying :class:`SPARQLExecutor`
- :mod:`dynamat.ontology.core` — :class:`NamespaceManager` for URI
  resolution
- :mod:`dynamat.ontology.cache` — :class:`MetadataCache` for memoised
  schema lookups
- :mod:`dynamat.ontology.qudt` — :class:`QUDTManager` for compatible-unit
  expansion
- :mod:`dynamat.gui.builders` — primary consumer that feeds
  :class:`ClassMetadata` into the widget factory
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by every SPARQL-building method

SPARQL Bindings
---------------
All six SPARQL-string-building methods on :class:`GUISchemaBuilder`
(:meth:`_get_basic_class_info`, :meth:`_get_class_properties_for_class`,
:meth:`_get_valid_values_for_property`, :meth:`_is_functional_property`,
:meth:`get_selector_roles`, :meth:`get_display_properties`) route the
caller-supplied ``class_uri`` / ``property_uri`` through
:mod:`dynamat.ontology.query.binding_helpers` and hand the resulting
dict to :meth:`SPARQLExecutor.execute_query` (or
:meth:`execute_ask_query`) as the ``bindings`` keyword — which
forwards to :func:`rdflib.plugins.sparql.prepareQuery` ``initBindings``.
Per-method ``SPARQL Bindings`` sections enumerate the bindings.

Notes
-----
Extracted from ``ontology.manager`` for separation of concerns.
"""

import logging
import re
from typing import Any, Dict, List, TypedDict

from ..cache import MetadataCache
from ..core import NamespaceManager
from ..query import SPARQLExecutor
from ..query.binding_helpers import bind_uri, finalize
from ..qudt import QUDTManager
from ..value_roles import entry_role, literature_role, role_order
from .metadata import ClassMetadata, PropertyMetadata, UnitInfo

logger = logging.getLogger(__name__)

#: dyn:hasWidgetType values that make a property a string form field, whatever
#: its range (the form edits the value as text; dyn:hasKTrials since 2026-10-19).
_TEXT_WIDGET_TYPES = frozenset({"line_edit", "text_area"})


class MissingGroupOrderError(ValueError):
    """
    Form properties of a class lack the required ``gui:hasGroupOrder``.

    Every property that carries ``gui:hasFormGroup`` (and so appears in
    a form) must also carry ``gui:hasGroupOrder``; the form layer
    orders groups by it and cannot order a group whose properties lack
    it.  Raised by :class:`GUISchemaBuilder` while building a class's
    :class:`ClassMetadata`, naming every violating property at once.

    Parameters
    ----------
    class_uri : str
        Class whose metadata was being built (e.g. the expansion of
        ``dyn:Material``).
    property_uris : list of str
        Full URIs of the form properties without ``gui:hasGroupOrder``,
        in query order.

    Attributes
    ----------
    class_uri : str
        See the parameter of the same name.
    property_uris : list[str]
        See the parameter of the same name.
    """

    def __init__(self, class_uri: str, property_uris: List[str]):
        self.class_uri = class_uri
        self.property_uris = list(property_uris)
        names = ", ".join(NamespaceManager.extract_local_name(u) for u in self.property_uris)
        super().__init__(
            f"{NamespaceManager.extract_local_name(class_uri)}: "
            f"{len(self.property_uris)} form properties have gui:hasFormGroup but no "
            f"gui:hasGroupOrder: {names}"
        )


# ---------------------------------------------------------------------------
# Local TypedDicts (single-producer / single-consumer per module convention)
# ---------------------------------------------------------------------------


class BasicClassInfo(TypedDict, total=False):
    """
    Internal bundle returned by :meth:`GUISchemaBuilder._get_basic_class_info`.

    All keys are optional because the class may be missing ``rdfs:label``,
    ``rdfs:comment``, or ``rdfs:subClassOf`` triples.
    """

    name: str
    label: str
    description: str
    parent_classes: List[str]
    is_abstract: bool


class SelectorRoleEntry(TypedDict):
    """One row in the list returned per role by :meth:`GUISchemaBuilder.get_selector_roles`."""

    uri: str
    display_name: str
    display_order: int


class DisplayPropertyEntry(TypedDict):
    """One row in the list returned by :meth:`GUISchemaBuilder.get_display_properties`."""

    uri: str
    display_name: str
    display_order: int


class MetadataBuildStats(TypedDict):
    """Sub-tree of :class:`SchemaBuilderStatistics` — metadata-build counters."""

    by_class: Dict[str, int]
    total_builds: int
    unique_classes: int


class PropertyExtractionStats(TypedDict):
    """Sub-tree of :class:`SchemaBuilderStatistics` — property-extraction counters."""

    by_class: Dict[str, int]
    average_properties_per_class: float


class FormGroupStats(TypedDict):
    """Sub-tree of :class:`SchemaBuilderStatistics` — form-group counters."""

    by_class: Dict[str, int]
    average_groups_per_class: float


class ExecutionStats(TypedDict):
    """Sub-tree of :class:`SchemaBuilderStatistics` — cumulative execution counters."""

    metadata_builds: MetadataBuildStats
    property_extraction: PropertyExtractionStats
    form_groups: FormGroupStats


class UnitLookupCounters(TypedDict):
    """QUDT-unit lookup outcome counters accumulated across the builder's lifetime."""

    success: int
    failed: int
    no_quantity_kind: int


class HealthStats(TypedDict):
    """Sub-tree of :class:`SchemaBuilderStatistics` — unit-lookup health indicators."""

    unit_lookups: UnitLookupCounters
    unit_lookup_success_rate: float


class ConfigurationStats(TypedDict):
    """Sub-tree of :class:`SchemaBuilderStatistics` — injected-component readiness flags."""

    caching_enabled: bool
    sparql_executor_ready: bool
    namespace_manager_ready: bool
    cache_ready: bool
    qudt_manager_ready: bool


class ContentStats(TypedDict):
    """Sub-tree of :class:`SchemaBuilderStatistics` — widget-type inference tallies."""

    widget_type_inferences: Dict[str, Dict[str, int]]


class SchemaBuilderStatistics(TypedDict):
    """Full statistics payload returned by :meth:`GUISchemaBuilder.get_statistics`."""

    configuration: ConfigurationStats
    execution: ExecutionStats
    health: HealthStats
    content: ContentStats


class SchemaBuilderSummary(TypedDict):
    """Condensed summary returned by :meth:`GUISchemaBuilder.get_class_metadata_summary`."""

    classes_processed: List[str]
    total_properties_extracted: int
    total_form_groups: int
    unit_lookup_success_rate: float


class GUISchemaBuilder:
    """
    Build GUI form schemas from ontology class and property definitions.

    Turns raw SPARQL query results into :class:`ClassMetadata` bundles that
    downstream form builders consume directly. Handles property discovery
    (including inherited properties via ``rdfs:subClassOf``), data-type
    resolution, form-group organisation, QUDT unit expansion for
    measurement properties, and widget-type inference. Honours the
    :data:`Config.USE_SCHEMA_CACHE` global flag to memoise results via
    :class:`MetadataCache`; cache invalidation is driven externally by
    :meth:`OntologyManager.reload_ontology`.

    Parameters
    ----------
    sparql_executor : SPARQLExecutor
        Executor used for all metadata queries.
    namespace_manager : NamespaceManager
        Used to resolve prefixed URIs; currently consulted only for the
        ``DYN`` namespace in property queries.
    cache : MetadataCache
        Storage for memoised class metadata; shared with other builders.
    qudt_manager : QUDTManager
        Source of compatible units for measurement properties.

    Attributes
    ----------
    sparql : SPARQLExecutor
        Reference to the injected executor.
    ns : NamespaceManager
        Reference to the injected namespace manager.
    cache : MetadataCache
        Reference to the injected metadata cache.
    qudt_manager : QUDTManager
        Reference to the injected QUDT manager.

    Notes
    -----
    SPARQL queries in this class interpolate URIs via f-strings; this is
    tracked in ``project_sparql_fstring_hardening`` and deferred to a
    dedicated pass. Statistics (``_metadata_build_counts``,
    ``_property_extraction_counts``, ``_unit_lookup_stats``,
    ``_form_group_stats``, ``_widget_type_inferences``) accumulate for the
    lifetime of the instance and are surfaced by :meth:`get_statistics`.
    """

    def __init__(self, sparql_executor: SPARQLExecutor, namespace_manager: NamespaceManager,
                 cache: MetadataCache, qudt_manager: QUDTManager):
        self.sparql = sparql_executor
        self.ns = namespace_manager
        self.cache = cache
        self.qudt_manager = qudt_manager

        # Statistics tracking (always-on)
        self._metadata_build_counts = {}  # class_uri -> count
        self._property_extraction_counts = {}  # class_uri -> property_count
        self._unit_lookup_stats = {
            'success': 0,
            'failed': 0,
            'no_quantity_kind': 0
        }
        self._form_group_stats = {}  # class_uri -> group_count
        self._widget_type_inferences = {}  # data_type -> {widget_type -> count}

        logger.info("GUI schema builder initialized")
    
    def get_class_metadata_for_form(self, class_uri: str) -> ClassMetadata:
        """
        Build the complete :class:`ClassMetadata` bundle for a given class.

        The single public entry point used by ``form_builder``. Consults
        :class:`MetadataCache` first when ``Config.USE_SCHEMA_CACHE`` is
        enabled, otherwise queries the graph, resolves properties into
        form groups, and caches the result.

        Parameters
        ----------
        class_uri : str
            URI of the ontology class (prefixed or full form).

        Returns
        -------
        ClassMetadata
            Fully populated metadata, including properties organised into
            form groups.

        Raises
        ------
        MissingGroupOrderError
            If a property with ``gui:hasFormGroup`` lacks
            ``gui:hasGroupOrder``.  Checked when the metadata is built; a
            cached :class:`ClassMetadata` is returned without re-checking.
        """
        from ...config import Config

        # Check cache first (controlled by global config)
        if Config.USE_SCHEMA_CACHE:
            cached = self.cache.get_cached_class_metadata(class_uri)
            if cached:
                logger.debug(f"Returning cached class metadata for {class_uri}")
                # Track statistics even for cached results
                self._metadata_build_counts[class_uri] = self._metadata_build_counts.get(class_uri, 0) + 1
                self._property_extraction_counts[class_uri] = len(cached.properties)
                self._form_group_stats[class_uri] = len(cached.form_groups)
                return cached

        logger.info(f"Building class metadata for form: {class_uri}")

        # Get basic class info
        class_info = self._get_basic_class_info(class_uri)

        # Get all properties with metadata
        properties = self._get_class_properties_for_class(class_uri)

        # Mark bounds-shaped properties (class-contextual: the SHACL shape
        # for this class decides whether a shared property like
        # dyn:hasYieldStrength is a point value or a lower/upper corridor).
        bounds_uris = self._bounds_property_uris(class_uri)
        if bounds_uris:
            for prop in properties:
                if prop.uri in bounds_uris:
                    prop.is_bounds = True

        # Organize properties into form groups
        form_groups = self._organize_properties_into_groups(properties)

        # Create class metadata
        metadata = ClassMetadata(
            uri=class_uri,
            name=class_info.get('name', ''),
            label=class_info.get('label', ''),
            description=class_info.get('description', ''),
            parent_classes=class_info.get('parent_classes', []),
            properties=properties,
            form_groups=form_groups,
            is_abstract=class_info.get('is_abstract', False)
        )

        # Cache the result (controlled by global config)
        if Config.USE_SCHEMA_CACHE:
            self.cache.cache_class_metadata(class_uri, metadata)

        logger.info(f"Generated metadata for {metadata.name} with {len(properties)} properties in {len(form_groups)} groups")

        # Track statistics
        self._metadata_build_counts[class_uri] = self._metadata_build_counts.get(class_uri, 0) + 1
        self._property_extraction_counts[class_uri] = len(properties)
        self._form_group_stats[class_uri] = len(form_groups)

        return metadata
    
    def _get_basic_class_info(self, class_uri: str) -> BasicClassInfo:
        """
        Query ``rdfs:label``, ``rdfs:comment``, and parent chain for a class.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``class_uri`` → ``URIRef``, reused in 4 positions (3 OPTIONAL
          subject positions + 1 inside ``STRAFTER(STR(...))``).
          Bound once; ``initBindings`` substitutes every occurrence.
        """
        bindings: dict = {}
        class_ref = bind_uri(bindings, class_uri)
        query = f"""
        SELECT ?name ?label ?description ?parent
        WHERE {{
            OPTIONAL {{ {class_ref} rdfs:label ?label . }}
            OPTIONAL {{ {class_ref} rdfs:comment ?description . }}
            OPTIONAL {{ {class_ref} rdfs:subClassOf ?parent . }}
            BIND(STRAFTER(STR({class_ref}), "#") AS ?name)
        }}
        """

        results = self.sparql.execute_query(query, bindings=finalize(bindings))

        if not results:
            # Fallback: extract name from URI
            name = class_uri.split('#')[-1] if '#' in class_uri else class_uri.split('/')[-1]
            return BasicClassInfo(
                name=name,
                label=name,
                description='',
                parent_classes=[],
                is_abstract=False,
            )

        return BasicClassInfo(
            name=results[0].get('name', ''),
            label=results[0].get('label', ''),
            description=results[0].get('description', ''),
            parent_classes=[r['parent'] for r in results if r.get('parent')],
            is_abstract=any(r.get('isAbstract') == 'true' for r in results),
        )
    
    def _bounds_property_uris(self, class_uri: str) -> set[str]:
        """Return property URIs the class's SHACL shape constrains as bounds.

        A :class:`dyn:JCParameterBounds`-style card constrains its JC
        parameter paths with ``sh:node dyn:BoundsQuantityValueShape``
        (a lower/upper corridor) rather than the point
        ``dyn:QuantityValueShape``.  Resolving the set here — per class,
        from the shape — keeps the discrimination class-contextual: the
        same property (e.g. ``dyn:hasYieldStrength``) is a point value on
        ``dyn:Material`` but a bounds corridor on
        ``dyn:JCParameterBounds``.  Returns an empty set for classes with
        no bounds-shaped paths (the overwhelming majority), so the
        caller's per-property loop is a no-op.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``class_uri`` → ``URIRef`` in the ``sh:targetClass`` position.
        """
        if not class_uri.startswith("http"):
            class_uri = f"{self.ns.DYN}{class_uri.split(':')[-1]}"

        bindings: dict = {}
        class_ref = bind_uri(bindings, class_uri)
        query = f"""
        SELECT DISTINCT ?path WHERE {{
            ?shape sh:targetClass {class_ref} ;
                   sh:property ?propShape .
            ?propShape sh:path ?path ;
                       sh:node dyn:BoundsQuantityValueShape .
        }}
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        return {r['path'] for r in results if r.get('path')}

    def _get_class_properties_for_class(self, class_uri: str) -> List[PropertyMetadata]:
        """
        Discover all properties in a class's domain and wrap each as :class:`PropertyMetadata`.

        Properties without ``gui:hasFormGroup`` are dropped.  Every
        remaining (form) property must carry ``gui:hasGroupOrder``;
        violators are collected over the whole class and raised once.

        Raises
        ------
        MissingGroupOrderError
            If any form property of the class lacks ``gui:hasGroupOrder``;
            names every such property.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``class_uri`` → ``URIRef``, reused in 2 positions (direct
          domain match + subclass-traversal subject in the UNION).
          Bound once; ``initBindings`` substitutes both.
        """

        # Make sure class_uri is a proper URI
        if not class_uri.startswith("http"):
            # Remove namespace prefix if present (e.g., "dyn:Specimen" -> "Specimen")
            class_uri = class_uri.split(":")[-1]
            class_uri = f"{self.ns.DYN}{class_uri}"

        bindings: dict = {}
        class_ref = bind_uri(bindings, class_uri)

        # SPARQL QUERY - Extracts all class properties
        query = f"""
        SELECT DISTINCT ?property ?propertyName ?label ?displayName ?description
                        ?formGroup ?range ?displayOrder ?groupOrder ?required ?isReadOnly
                        ?requiresProvenance
                        ?defaultUnit ?quantityKind ?minValue ?maxValue ?widgetType ?defaultValue WHERE {{
            {{
                ?property rdfs:domain {class_ref} .
            }}
            UNION
            {{
                ?property rdfs:domain ?parentClass .
                {class_ref} rdfs:subClassOf* ?parentClass .
            }}
            UNION
            {{
                # ``rdfs:domain [ owl:unionOf ( <ClassA> <ClassB> ... ) ]``
                # — predicate is valid on subjects of any class in the
                # union OR any subclass of a union member (so
                # EnsembleParameterCard, which subclasses JCParameterCard,
                # picks up properties whose domain lists JCParameterCard).
                # Walks the rdf:List via the standard
                # ``rdf:rest*/rdf:first`` traversal plus the
                # ``rdfs:subClassOf*`` chain — precedent on the 5
                # Johnson-Cook parameter predicates (hasJCYieldStrength /
                # hasHardeningConstant / hasJCHardeningExponent /
                # hasStrainRateCoefficient / hasThermalSofteningCoefficient)
                # whose domain lists ``dyn:JCParameterCard`` (A/n are the
                # gray-zone JC subproperties; B/C/m the bare union-domain
                # predicates).
                ?property rdfs:domain ?domainBNode .
                ?domainBNode owl:unionOf ?domainList .
                ?domainList rdf:rest*/rdf:first ?domainMember .
                {class_ref} rdfs:subClassOf* ?domainMember .
            }}

            OPTIONAL {{ ?property rdfs:label ?label . }}
            OPTIONAL {{ ?property rdfs:comment ?description . }}
            OPTIONAL {{ ?property rdfs:range ?range . }}
            OPTIONAL {{ ?property gui:hasDisplayName ?displayName . }}
            OPTIONAL {{ ?property gui:hasFormGroup ?formGroup . }}

            OPTIONAL {{ ?property gui:hasGroupOrder ?groupOrder . }}
            OPTIONAL {{ ?property gui:hasDisplayOrder ?displayOrder . }}
            OPTIONAL {{ ?property dyn:isRequired ?required . }}
            OPTIONAL {{ ?property gui:isReadOnly ?isReadOnly . }}
            OPTIONAL {{ ?property gui:requiresProvenance ?requiresProvenance . }}

            # Measurement properties
            OPTIONAL {{ ?property dyn:hasUnit ?defaultUnit . }}
            OPTIONAL {{ ?property qudt:hasQuantityKind ?quantityKind . }}
            OPTIONAL {{ ?property dyn:hasMinValue ?minValue . }}
            OPTIONAL {{ ?property dyn:hasMaxValue ?maxValue . }}

            # Widget hints
            OPTIONAL {{ ?property dyn:hasWidgetType ?widgetType . }}

            # Default values
            OPTIONAL {{ ?property gui:hasDefaultValue ?defaultValue . }}

        }}
        ORDER BY ?groupOrder ?displayOrder ?propertyName
        """

        results = self.sparql.execute_query(query, bindings=finalize(bindings))

        properties = []
        missing_group_order: List[str] = []
        for result in results:
            # Skip properties without formGroup annotation - they shouldn't appear in forms
            if not result.get('formGroup'):
                logger.debug(f"Skipping property {result.get('property')} - no formGroup annotation")
                continue

            # A form property must say where its group sits (gui:hasGroupOrder).
            # Keep scanning so the error names every violator of the class.
            if result.get('groupOrder') is None:
                if result['property'] not in missing_group_order:
                    missing_group_order.append(result['property'])
                continue

            # Extract property name with fallback
            prop_name = result.get('propertyName', '') or self._extract_name_from_uri(result['property'])

            # Extract display name with fallback chain
            display_name = (
                result.get('displayName') or
                result.get('label') or
                self._convert_name_to_display_name(prop_name)
            )

            # Determine data type properly
            data_type = self._determine_data_type_from_results(result)

            # Create property metadata with all extracted information
            prop_metadata = PropertyMetadata(
                uri=result['property'],
                name=prop_name,
                display_name=display_name,
                form_group=result.get('formGroup'),  # Now guaranteed to be present due to filter above
                display_order=int(result.get('displayOrder', 999)),
                data_type=data_type,
                is_functional=self._is_functional_property(result['property']),
                is_required=bool(result.get('required', False)),
                is_read_only=bool(result.get('isReadOnly', False)),
                requires_provenance=bool(result.get('requiresProvenance', False)),
                valid_values=self._get_valid_values_for_property(result['property']),
                default_unit=result.get('defaultUnit'),
                quantity_kind=result.get('quantityKind'),
                range_class=result.get('range'),
                domain_class=class_uri,
                description=result.get('description', ''),
                widget_type=result.get('widgetType'),
                min_value=float(result['minValue']) if result.get('minValue') else None,
                max_value=float(result['maxValue']) if result.get('maxValue') else None,
                group_order=int(result['groupOrder']),
                default_value=result.get('defaultValue'),
                value_role=entry_role(self.sparql.graph, result['property']),
                value_role_order=role_order(self.sparql.graph, result['property']),
                value_role_literature=literature_role(self.sparql.graph, result['property']),
            )
            
            # Set measurement property flag and units
            if data_type in ['double', 'float', 'integer'] and prop_metadata.default_unit:
                prop_metadata.is_measurement_property = True
                prop_metadata.compatible_units = self._get_compatible_units(
                    prop_metadata.quantity_kind,
                    prop_metadata.default_unit
                )

            # Track widget type inference for statistics
            widget_type = prop_metadata.suggested_widget_type
            if data_type not in self._widget_type_inferences:
                self._widget_type_inferences[data_type] = {}
            self._widget_type_inferences[data_type][widget_type] = self._widget_type_inferences[data_type].get(widget_type, 0) + 1

            properties.append(prop_metadata)

        if missing_group_order:
            raise MissingGroupOrderError(class_uri, missing_group_order)

        return properties

    def _extract_name_from_uri(self, uri: str) -> str:
        """Return the local name (fragment or last path segment) from a URI."""
        if '#' in uri:
            return uri.split('#')[-1]
        elif '/' in uri:
            return uri.split('/')[-1]
        return uri
    
    def _convert_name_to_display_name(self, name: str) -> str:
        """Strip a ``has`` prefix and expand camelCase into a title-cased label."""
        if not name:
            return "Unknown Property"

        # Remove "has" prefix if present
        if name.startswith("has") and len(name) > 3:
            name = name[3:]

        # Insert space before uppercase letters, then title-case
        spaced = re.sub('([a-z0-9])([A-Z])', r'\1 \2', name)
        return spaced.title()
        
    def _determine_data_type_from_results(self, result: Dict[str, Any]) -> str:
        """Resolve the primitive data type of a property from its SPARQL row.

        A property whose ``dyn:hasWidgetType`` names a text widget
        (:data:`_TEXT_WIDGET_TYPES`) is a string field whatever its range:
        the form edits its value as text and the writer builds the stored
        node (``dyn:hasKTrials``: a ``dyn:KTrialsValue`` per source since
        2026-10-19).
        """
        if str(result.get('widgetType') or '') in _TEXT_WIDGET_TYPES:
            return 'string'
         
        # Measurement properties have defaultUnit or quantityKind
        if result.get('defaultUnit') or result.get('quantityKind'):
            return 'double'
        
        # THEN: Check if we have range information
        if result.get('range'):
            range_uri = str(result['range'])
            
            # XSD data types (from W3C XML Schema)
            if 'XMLSchema#string' in range_uri or 'string' in range_uri.lower():
                return 'string'
            elif 'XMLSchema#integer' in range_uri or 'integer' in range_uri.lower():
                return 'integer'
            elif 'XMLSchema#double' in range_uri or 'XMLSchema#float' in range_uri:
                return 'double'
            elif 'XMLSchema#boolean' in range_uri:
                return 'boolean'
            elif 'XMLSchema#date' in range_uri:
                return 'date'
            elif 'XMLSchema#anyURI' in range_uri:
                return 'uri'
            # If range is NOT an XSD type, it's an object property
            elif 'XMLSchema' not in range_uri:
                return 'object'
        
        # Fallback: assume string for data properties without range
        return 'string'

    def _get_valid_values_for_property(self, property_uri: str) -> List[str]:
        """
        List the enumerated values a property may take.

        Two sources, in order:

        1. The labels of individuals whose type matches the property's
           ``rdfs:range`` — how every object property gets its dropdown.
        2. Failing that, the members of a SHACL ``sh:in`` list on a property
           shape whose ``sh:path`` is this property.

        The second case covers string enums. Their range is ``xsd:string``,
        which has no individuals, so step 1 finds nothing and the field used
        to fall through to a free-text ``line_edit`` — see
        :meth:`PropertyMetadata.infer_widget_type`. ``sh:in`` is the single
        source of truth for those vocabularies: it is what SHACL validates
        on save, so a dropdown built from it cannot offer a value the
        validator will reject.

        This deliberately does *not* read ``gui:hasValidValues``. That
        annotation was a second, unvalidated copy of the same lists, and it
        drifted: the flag enums it declared had lost ``"fixed"``, the most
        common value in the data. It was removed 2026-09-22.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``property_uri`` → ``URIRef`` in the ``rdfs:range`` subject
          position, and in the ``sh:path`` object position for the
          ``sh:in`` fallback.
        """
        bindings: dict = {}
        prop_ref = bind_uri(bindings, property_uri)

        # Query for individuals of the range class for object properties.
        # ``FILTER(!isBlank(?individual))`` skips blank nodes — when the
        # range is ``qudt:QuantityValue`` (or any structural BNode shape),
        # this clause otherwise pulls every measurement BNode in the
        # graph into valid_values, producing 100+ rdflib-internal IDs
        # like ``n240f3ec205544a029aae339550dabfa5b1``.  Discovered when
        # ``dyn:hasPoissonsRatio`` was authored without a quantity-kind
        # hint and the editor rendered the leaked BNode list as a combo.
        query = f"""
        SELECT DISTINCT ?individual ?label
        WHERE {{
            {prop_ref} rdfs:range ?rangeClass .
            ?individual rdf:type ?rangeClass .
            FILTER(!isBlank(?individual))
            OPTIONAL {{ ?individual rdfs:label ?label . }}
        }}
        ORDER BY ?label
        """

        try:
            results = self.sparql.execute_query(query, bindings=finalize(bindings))
            values = []
            for result in results:
                label = result.get('label') or self._extract_name_from_uri(result['individual'])
                values.append(label)
            if values:
                return values
        except Exception as exc:
            logger.debug(f"Valid-values lookup failed for {property_uri}: {exc}")
            return []

        return self._get_shacl_enum_for_property(property_uri)

    def _get_shacl_enum_for_property(self, property_uri: str) -> List[str]:
        """
        Members of a SHACL ``sh:in`` list constraining this property.

        The fallback behind :meth:`_get_valid_values_for_property` for string
        enums. Returns ``[]`` when no property shape carries an ``sh:in`` for
        this path, which is the common case.

        List order is preserved — ``sh:in`` is an RDF collection, so the
        ``rdf:rest*/rdf:first`` walk yields the authored order, and that is
        the order the combo box shows. Ordering the query would scramble a
        deliberately ordered vocabulary.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``property_uri`` → ``URIRef`` in the ``sh:path`` object position.
        """
        bindings: dict = {}
        prop_ref = bind_uri(bindings, property_uri)

        query = f"""
        SELECT ?value
        WHERE {{
            ?propertyShape sh:path {prop_ref} ;
                           sh:in/rdf:rest*/rdf:first ?value .
        }}
        """

        try:
            results = self.sparql.execute_query(query, bindings=finalize(bindings))
        except Exception as exc:
            logger.debug(f"SHACL enum lookup failed for {property_uri}: {exc}")
            return []

        values: List[str] = []
        for result in results:
            value = str(result['value'])
            if value not in values:      # a path constrained by two shapes
                values.append(value)
        return values

    def _is_functional_property(self, property_uri: str) -> bool:
        """
        Return ``True`` if the property is typed as ``owl:FunctionalProperty``.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``, forwarded by
        :meth:`SPARQLExecutor.execute_ask_query`):
        - ``property_uri`` → ``URIRef`` in subject position.
        """
        bindings: dict = {}
        prop_ref = bind_uri(bindings, property_uri)
        query = f"""
        ASK {{
            {prop_ref} rdf:type owl:FunctionalProperty .
        }}
        """

        try:
            return self.sparql.execute_ask_query(query, bindings=finalize(bindings))
        except Exception as exc:
            logger.debug(f"Functional-property ASK failed for {property_uri}: {exc}")
            return False
    
    def _get_compatible_units(self, quantity_kind_uri: str, default_unit_uri: str | None = None) -> List[UnitInfo]:
        """
        Expand a ``qudt:hasQuantityKind`` reference into the list of compatible units.

        Parameters
        ----------
        quantity_kind_uri : str
            URI of the quantity kind (e.g. ``qkdv:Length``).
        default_unit_uri : str, optional
            URI of the unit to flag as default on the resulting
            :class:`UnitInfo` entries.

        Returns
        -------
        list of UnitInfo
            Compatible units, one with ``is_default=True`` when
            ``default_unit_uri`` matches. Empty list when no quantity
            kind is given, the QUDT manager is missing, or the lookup
            fails.
        """
        if not quantity_kind_uri:
            logger.warning("No quantity kind URI provided for unit lookup")
            self._unit_lookup_stats['no_quantity_kind'] += 1
            return []

        # Check if QUDT manager is available
        if not self.qudt_manager:
            logger.error("QUDT manager not available, cannot retrieve units")
            return []

        normalized_default = self.qudt_manager.normalize_unit_uri(default_unit_uri) if default_unit_uri else ""
        normalized_qk = self.qudt_manager.normalize_unit_uri(quantity_kind_uri)

        logger.debug(f"Looking for units with quantity kind: {normalized_qk}")
        logger.debug(f"Default unit (normalized): {normalized_default}")

        # Get units from QUDT manager
        try:
            qudt_units = self.qudt_manager.get_units_for_quantity_kind(normalized_qk)

            if not qudt_units:
                logger.warning(f"No QUDT units found for quantity kind {normalized_qk}")
                available_qks = list(self.qudt_manager.units_by_quantity_kind.keys())
                logger.debug(f"Available quantity kinds ({len(available_qks)}): {available_qks[:10]}...")
                return []

            # Convert to UnitInfo objects
            units = []
            for qudt_unit in qudt_units:
                normalized_unit_uri = self.qudt_manager.normalize_unit_uri(qudt_unit.uri)
                is_default = (normalized_unit_uri == normalized_default)

                units.append(UnitInfo(
                    symbol=qudt_unit.symbol,
                    uri=qudt_unit.uri,
                    name=qudt_unit.label,
                    quantity_kind=normalized_qk,
                    is_default=is_default
                ))

                if is_default:
                    logger.debug(f"Marked '{str(qudt_unit.symbol)}' as default unit")

            logger.debug(f"Found {len(units)} units for quantity kind {normalized_qk}")
            self._unit_lookup_stats['success'] += 1
            return units

        except Exception as e:
            logger.error(f"Failed to get units for {normalized_qk}: {e}", exc_info=True)
            self._unit_lookup_stats['failed'] += 1
            return []
    
    def _organize_properties_into_groups(self, properties: List[PropertyMetadata]) -> Dict[str, List[PropertyMetadata]]:
        """Bucket properties by ``gui:hasFormGroup`` and sort each group by display order."""
        groups = {}
        
        for prop in properties:
            group_name = prop.form_group or "General"
            if group_name not in groups:
                groups[group_name] = []
            groups[group_name].append(prop)
        
        # Sort properties within each group by display order
        for group_props in groups.values():
            group_props.sort(key=lambda p: p.display_order)
        
        return groups
    
    def get_selector_roles(self, class_uri: str) -> Dict[str, List[SelectorRoleEntry]]:
        """
        Group properties of a class by their ``gui:hasSelectorRole`` annotation.

        Used to populate selector dialogs that show tabular columns,
        detail panes, and filter controls. Roles are typically
        ``column``, ``detail``, and ``filter``; results within each role
        are sorted by ``gui:hasDisplayOrder``.

        Parameters
        ----------
        class_uri : str
            Full OWL class URI
            (e.g. ``https://dynamat.utep.edu/ontology#Specimen``).

        Returns
        -------
        dict of list of SelectorRoleEntry
            Mapping of role name to property rows. Empty dict on query
            failure.
        """
        # Prefixes (gui:, rdfs:) are prepended by SPARQLExecutor from the
        # NamespaceManager registry — no manual PREFIX block needed.
        #
        # Walks ``rdfs:subClassOf*`` so a concrete subclass (e.g.
        # ``dyn:LatticeManufacturingInstance``) inherits selector-role
        # annotations declared on its abstract parents (e.g.
        # ``dyn:SpecimenModel``). Mirrors the form-builder property query.
        #
        # SPARQL Bindings (local):
        #   - class_uri → URIRef in rdfs:domain object position.
        bindings: dict = {}
        class_ref = bind_uri(bindings, class_uri)
        query = f"""
        SELECT DISTINCT ?property ?role ?displayName ?selectorOrder ?displayOrder WHERE {{
            {{
                ?property rdfs:domain {class_ref} ;
                          gui:hasSelectorRole ?role .
            }}
            UNION
            {{
                ?property rdfs:domain ?parentClass ;
                          gui:hasSelectorRole ?role .
                {class_ref} rdfs:subClassOf* ?parentClass .
            }}
            OPTIONAL {{ ?property gui:hasDisplayName ?displayName }}
            OPTIONAL {{ ?property gui:hasSelectorOrder ?selectorOrder }}
            OPTIONAL {{ ?property gui:hasDisplayOrder ?displayOrder }}
        }}
        """

        try:
            results = self.sparql.execute_query(query, bindings=finalize(bindings))
        except Exception as e:
            logger.warning(f"Failed to query selector roles for {class_uri}: {e}")
            return {}

        roles: Dict[str, List[SelectorRoleEntry]] = {}
        for row in results:
            role = str(row['role'])
            prop_uri = str(row['property'])
            display_name = str(row.get('displayName', '')) if row.get('displayName') else ''
            # Selector order overrides display order; selector ordering is
            # decoupled from in-form ordering because a property's column
            # position in a picker dialog generally has no relation to its
            # row position within a form group.
            if row.get('selectorOrder') is not None:
                order = int(row['selectorOrder'])
            elif row.get('displayOrder') is not None:
                order = int(row['displayOrder'])
            else:
                order = 999

            roles.setdefault(role, []).append(SelectorRoleEntry(
                uri=prop_uri,
                display_name=display_name,
                display_order=order,
            ))

        # Sort each role group by resolved order
        for role_list in roles.values():
            role_list.sort(key=lambda p: p['display_order'])

        logger.debug(
            f"Selector roles for {class_uri}: "
            + ", ".join(f"{r}={len(v)}" for r, v in roles.items())
        )
        return roles

    def get_display_properties(self, class_uri: str) -> List[DisplayPropertyEntry]:
        """
        List properties of a class that carry a ``gui:hasDisplayName`` annotation.

        Consumed by ``PropertyDisplayConfig.from_ontology()`` to render
        read-only property panels. Sorted by ``gui:hasDisplayOrder``.

        Parameters
        ----------
        class_uri : str
            Full OWL class URI.

        Returns
        -------
        list of DisplayPropertyEntry
            Property rows, sorted by ``display_order``. Empty list on
            query failure.
        """
        # Prefixes (gui:, rdfs:) are prepended by SPARQLExecutor from the
        # NamespaceManager registry — no manual PREFIX block needed.
        #
        # SPARQL Bindings (local):
        #   - class_uri → URIRef in rdfs:domain object position.
        bindings: dict = {}
        class_ref = bind_uri(bindings, class_uri)
        query = f"""
        SELECT ?property ?displayName ?displayOrder WHERE {{
            ?property rdfs:domain {class_ref} ;
                      gui:hasDisplayName ?displayName .
            OPTIONAL {{ ?property gui:hasDisplayOrder ?displayOrder }}
        }}
        ORDER BY ?displayOrder
        """

        try:
            results = self.sparql.execute_query(query, bindings=finalize(bindings))
        except Exception as e:
            logger.warning(f"Failed to query display properties for {class_uri}: {e}")
            return []

        props: List[DisplayPropertyEntry] = []
        for row in results:
            props.append(DisplayPropertyEntry(
                uri=str(row['property']),
                display_name=str(row['displayName']),
                display_order=int(row['displayOrder']) if row.get('displayOrder') is not None else 999,
            ))

        props.sort(key=lambda p: p['display_order'])
        logger.debug(f"Display properties for {class_uri}: {len(props)} found")
        return props

    # ============================================================================
    # STATISTICS METHODS
    # ============================================================================

    def get_statistics(self) -> SchemaBuilderStatistics:
        """
        Report accumulated schema-building statistics for tests and diagnostics.

        Returns
        -------
        SchemaBuilderStatistics
            Nested payload with four top-level keys:

            - ``configuration`` — readiness flags for each injected
              component and the caching toggle.
            - ``execution`` — metadata-build counts, per-class property
              extraction totals, and form-group counts.
            - ``health`` — unit-lookup outcomes and their success rate.
            - ``content`` — widget-type inferences keyed by data type.
        """
        from ...config import Config

        unit_attempts = self._unit_lookup_stats['success'] + self._unit_lookup_stats['failed']
        unit_success_rate = (
            self._unit_lookup_stats['success'] / unit_attempts if unit_attempts > 0 else 0.0
        )

        property_counts = self._property_extraction_counts.values()
        property_average = (
            sum(property_counts) / len(self._property_extraction_counts)
            if self._property_extraction_counts else 0.0
        )

        form_group_counts = self._form_group_stats.values()
        form_group_average = (
            sum(form_group_counts) / len(self._form_group_stats)
            if self._form_group_stats else 0.0
        )

        return SchemaBuilderStatistics(
            configuration=ConfigurationStats(
                caching_enabled=Config.USE_SCHEMA_CACHE,
                sparql_executor_ready=self.sparql is not None,
                namespace_manager_ready=self.ns is not None,
                cache_ready=self.cache is not None,
                qudt_manager_ready=self.qudt_manager is not None,
            ),
            execution=ExecutionStats(
                metadata_builds=MetadataBuildStats(
                    by_class=dict(self._metadata_build_counts),
                    total_builds=sum(self._metadata_build_counts.values()),
                    unique_classes=len(self._metadata_build_counts),
                ),
                property_extraction=PropertyExtractionStats(
                    by_class=dict(self._property_extraction_counts),
                    average_properties_per_class=property_average,
                ),
                form_groups=FormGroupStats(
                    by_class=dict(self._form_group_stats),
                    average_groups_per_class=form_group_average,
                ),
            ),
            health=HealthStats(
                unit_lookups=UnitLookupCounters(
                    success=self._unit_lookup_stats['success'],
                    failed=self._unit_lookup_stats['failed'],
                    no_quantity_kind=self._unit_lookup_stats['no_quantity_kind'],
                ),
                unit_lookup_success_rate=unit_success_rate,
            ),
            content=ContentStats(
                widget_type_inferences={
                    data_type: dict(widget_types)
                    for data_type, widget_types in self._widget_type_inferences.items()
                }
            ),
        )

    def get_class_metadata_summary(self) -> SchemaBuilderSummary:
        """
        Condense accumulated statistics into a flat summary dict.

        Returns
        -------
        SchemaBuilderSummary
            Carries keys ``classes_processed``,
            ``total_properties_extracted``, ``total_form_groups``, and
            ``unit_lookup_success_rate``.
        """
        unit_attempts = self._unit_lookup_stats['success'] + self._unit_lookup_stats['failed']
        unit_success_rate = (
            self._unit_lookup_stats['success'] / unit_attempts if unit_attempts > 0 else 0.0
        )

        return SchemaBuilderSummary(
            classes_processed=list(self._metadata_build_counts.keys()),
            total_properties_extracted=sum(self._property_extraction_counts.values()),
            total_form_groups=sum(self._form_group_stats.values()),
            unit_lookup_success_rate=unit_success_rate,
        )


# Public API of this module. The dataclasses (UnitInfo, PropertyMetadata,
# ClassMetadata) live in .metadata and are imported here only as a
# dependency of GUISchemaBuilder — they are NOT re-exported. Import them
# from `dynamat.ontology` or `dynamat.ontology.schema` instead.
__all__ = [
    "GUISchemaBuilder",
    "SelectorRoleEntry",
    "DisplayPropertyEntry",
    "SchemaBuilderStatistics",
    "SchemaBuilderSummary",
]