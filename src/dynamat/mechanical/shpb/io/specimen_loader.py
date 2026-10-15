"""Specimen + equipment-individual queries for the SHPB pipeline.

Role
----
Bridge from the user-data specimen TTL tree into the in-memory RDF
graph held by :class:`OntologyManager`, plus a small generic-property
query layer reused by SHPB consumers (calculator builder, metrics
bridge) for equipment-individual reads (bars, gauges, materials).

Two responsibilities:

1. **Specimen file loading + filtered discovery** —
   :meth:`SpecimenLoader.load_specimen_files` parses every
   ``user_data/specimens/*/specimen.ttl`` into the manager's graph
   (notebooks only: not idempotent, and no SHPB path calls it; see its
   Notes);
   :meth:`SpecimenLoader.find_specimens` runs a SPARQL ``SELECT`` with
   optional material / shape / structure filters;
   :meth:`SpecimenLoader.get_specimen_data` returns one specimen's
   triples categorised into ``material`` / ``dimensions`` /
   ``manufacturing`` / ``metadata`` / ``properties`` buckets.

2. **Generic individual-property queries** —
   :meth:`SpecimenLoader.get_individual_property`,
   :meth:`SpecimenLoader.get_property_uncertainty`, and
   :meth:`SpecimenLoader.get_multiple_properties` extract scalar
   property values + optional uncertainties from any individual in
   the graph.  Handles flat literal values and
   ``qudt:QuantityValue`` BNodes uniformly via SPARQL ``COALESCE``.

Ontology Terms
--------------
- ``dyn:Specimen`` — root class for :meth:`find_specimens` / ``rdf:type``
  filtering
- ``dyn:hasMaterial`` / ``dyn:hasShape`` / ``dyn:hasStructure`` /
  ``dyn:hasSpecimenID`` / ``dyn:hasSpecimenBatchID`` /
  ``dyn:hasManufacturedDate`` — primary filterable triples
- ``dyn:hasMaterialName`` / ``dyn:hasMaterialCode`` /
  ``dyn:hasAlloyDesignation`` — material-detail follow-up reads
- ``dyn:hasOriginal{Height,Diameter,CrossSection}`` /
  ``dyn:hasFinal{Height,Diameter,CrossSection,Length}`` — specimen
  geometry buckets in :meth:`get_specimen_data`
- ``dyn:hasManufacturingMethod`` / ``dyn:hasMoldTemperature`` /
  ``dyn:hasCastCoolingDuration`` — manufacturing buckets
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` /
  ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate`` /
  ``dyn:hasAppVersion`` — provenance metadata buckets
- ``qudt:numericValue`` / ``qudt:standardUncertainty`` /
  ``qudt:unit`` / ``qudt:hasQuantityKind`` — QuantityValue BNode
  contents: flattened by the ``COALESCE`` in
  :meth:`get_specimen_data`'s main ``SELECT`` for values on the
  specimen, read by the shared reader for values inherited from the
  batch, and unwrapped inside :class:`SHPBDomainQueries` for the
  equipment-property delegators
- ``qudt:lowerBound`` — marks a bounds corridor; one on a batch is
  skipped by the batch merge (no scalar to inherit)

Related Modules
---------------
- :mod:`dynamat.ontology.query.shpb_domain_queries` — owns the
  SHPB-specific batch property queries (bar / specimen / material /
  gauge); SpecimenLoader's three equipment-property methods are
  thin delegators to its public API
- :mod:`dynamat.mechanical.shpb.io.calculator_builder` — primary
  consumer (specimen geometry + material density / specific heat)
- :mod:`dynamat.mechanical.shpb.metrics.bridge` — secondary consumer
  (bar / specimen lookups during metrics evaluation)
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by every SPARQL-building method
- :mod:`dynamat.ontology.query.quantity_helpers` — the shared
  measurement-BNode reader; the batch merge decodes blank nodes on the
  batch through it and reduces the result to a scalar
- :mod:`dynamat.ontology.query.batch_inheritance` — owns
  ``BATCH_OWNED_PREDICATE_LOCALS`` and the other merge-on-read
  implementation, :func:`merge_batch_inherited`, which keeps measurement
  dicts where this loader keeps scalars

SPARQL Bindings
---------------
The three SPARQL-building methods (:meth:`find_specimens`,
:meth:`get_specimen_data`, and its nested material follow-up) route
caller-supplied URIs and literals through
:mod:`dynamat.ontology.query.binding_helpers` and hand the resulting
dict to :meth:`SPARQLExecutor.execute_query` as the ``bindings``
keyword (forwarded to :func:`rdflib.plugins.sparql.prepareQuery`
``initBindings``).  Per-method ``SPARQL Bindings`` sections enumerate
which interpolations are structural vs value bindings.
:meth:`find_specimens` dispatches the *material_name* argument on
shape: URI forms bind as ``URIRef`` in ``dyn:hasMaterial`` object
position, plain alloy names bind as plain ``Literal`` in
``dyn:hasMaterial/dyn:hasMaterialName`` object position.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdflib import Literal, URIRef
from rdflib.namespace import RDF

from dynamat.ontology.query.batch_inheritance import BATCH_OWNED_PREDICATE_LOCALS
from dynamat.ontology.query.binding_helpers import (
    bind_uri,
    filter_literal_path_str,
    filter_uri,
    finalize,
)
from dynamat.ontology.query.quantity_helpers import (
    BOUNDS_PATTERN,
    extract_measurement_dict,
    extract_numeric_value,
)

logger = logging.getLogger(__name__)


class SpecimenLoader:
    """High-level reader for specimen TTL files and equipment individuals.

    Wraps an :class:`OntologyManager` to provide three classes of
    operations: file ingestion (loads ``user_data/specimens/`` into
    the manager's graph), filtered specimen discovery, and generic
    individual-property reads (used by the SHPB pipeline for bars,
    gauges, materials).

    Parameters
    ----------
    ontology_manager : OntologyManager
        The application's shared ontology manager.  Used for the
        SPARQL executor, namespace manager, and the ``loader.graph``
        handle that :meth:`load_specimen_files` parses TTL files
        into.

    Attributes
    ----------
    ontology_manager : OntologyManager
        The wrapped manager.
    sparql : SPARQLExecutor
        Direct handle to ``ontology_manager.sparql_executor`` for
        every SELECT this class issues.
    ns : NamespaceManager
        Prefix resolver used to construct ``dyn:`` URIs.

    Examples
    --------
    >>> from dynamat.ontology import OntologyManager
    >>> from dynamat.mechanical.shpb.io import SpecimenLoader
    >>> manager = OntologyManager()
    >>> loader = SpecimenLoader(manager)
    >>> loader.load_specimen_files()
    >>> specimens = loader.find_specimens(material_name="dyn:A356")
    >>> data = loader.get_specimen_data(specimens[0]['uri'])

    See Also
    --------
    dynamat.ontology.query.shpb_domain_queries.SHPBDomainQueries :
        SHPB-specific batch property queries (bars / specimens /
        materials / gauges).
    """

    def __init__(self, ontology_manager):
        self.ontology_manager = ontology_manager
        self.sparql = ontology_manager.sparql_executor
        self.ns = ontology_manager.namespace_manager

        logger.info("SpecimenLoader initialized")

    def load_specimen_files(self, specimens_dir: Optional[Path] = None) -> int:
        """Parse every specimen TTL file into the manager's graph.

        Walks ``specimens_dir`` and parses every ``*.ttl`` inside each
        first-level subfolder into ``ontology_manager.loader.graph``.
        When omitted, walks both specimen roots
        (``config.specimen_roots()`` — the syncable tree plus the
        restricted export-controlled twin) so flagged specimens load
        like any other.  Files that fail to parse are logged but do
        not abort the load.

        Parameters
        ----------
        specimens_dir : pathlib.Path, optional
            Directory containing per-specimen subfolders.  Defaults to
            both roots from
            :meth:`dynamat.config.Config.specimen_roots` when omitted.

        Returns
        -------
        int
            Count of TTL files successfully parsed.  ``0`` when no
            directory exists.

        Notes
        -----
        Not idempotent: every call parses the files again, and rdflib
        gives each re-parsed blank node (every ``qudt:QuantityValue``) a
        new identity, so the shared graph grows by the tree's blank-node
        triples each time (about 63k triples on the 2026-10 tree, after
        ~200k on the first call).  No SHPB path calls it any more: the
        wizard, the headless service and ``--regenerate`` resolve
        equipment from the catalog the graph already holds, read the
        specimen through the instance index
        (:meth:`OntologyManager.get_instance_index`), and the export
        gate types ``dyn:performedOn`` from the specimen's own record.
        Kept for notebooks that query the whole tree with
        :meth:`find_specimens`; call it once per manager.
        """
        from dynamat.config import config

        if specimens_dir is None:
            scan_dirs = config.specimen_roots()
        else:
            scan_dirs = (specimens_dir,)

        files_loaded = 0

        for scan_dir in scan_dirs:
            if not scan_dir.exists():
                logger.warning(f"Specimens directory not found: {scan_dir}")
                continue

            logger.info(f"Loading specimen files from: {scan_dir}")

            for specimen_folder in scan_dir.iterdir():
                if specimen_folder.is_dir():
                    # Each specimen has its own folder with TTL files
                    for ttl_file in specimen_folder.glob("*.ttl"):
                        try:
                            self.ontology_manager.loader.graph.parse(ttl_file, format="turtle")
                            logger.debug(f"Loaded: {ttl_file.name}")
                            files_loaded += 1
                        except (OSError, SyntaxError) as e:
                            # OSError covers I/O failures; SyntaxError is the
                            # base of rdflib.plugins.parsers.notation3.BadSyntax
                            # (raised on malformed Turtle input).
                            logger.error(f"Error loading {ttl_file.name}: {e}")

        logger.info(f"Total specimen files loaded: {files_loaded}")
        return files_loaded

    def find_specimens(self,
                      material_name: Optional[str] = None,
                      shape: Optional[str] = None,
                      structure: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return specimens matching the optional material / shape / structure filters.

        Each filter accepts three forms: a plain material name (queried
        through ``dyn:hasMaterial/dyn:hasMaterialName``), a prefixed
        URI (``dyn:A356``), or a full ``http://`` URI.  Only the
        material filter accepts the plain-name form; ``shape`` /
        ``structure`` are always treated as URIs (a bare local name
        like ``"CubicShape"`` is resolved to ``self.ns.DYN.CubicShape``).

        Parameters
        ----------
        material_name : str, optional
            Plain name (``"A356"``), prefixed URI (``"dyn:A356"``), or
            full URI.  ``None`` skips the filter.
        shape : str, optional
            Shape local name, prefixed URI, or full URI.  ``None``
            skips the filter.
        structure : str, optional
            Structure local name, prefixed URI, or full URI.  ``None``
            skips the filter.

        Returns
        -------
        list of dict
            One dict per matching specimen, ordered by descending
            ``manufactured_date`` then ascending specimen ID.  Keys:
            ``uri``, ``id``, ``material_name``, ``material_uri``,
            ``shape``, ``structure``, ``batch_id``,
            ``manufactured_date``.  Missing properties yield empty
            strings or ``'N/A'``.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``filter_clause`` — list of triple patterns whose presence
          depends on which kwargs were supplied.

        Value bindings (via ``initBindings``):
        - ``material_name`` → either ``URIRef`` (URI / prefixed form,
          via :func:`binding_helpers.filter_uri` in
          ``dyn:hasMaterial`` object position) or plain ``Literal``
          (plain alloy name, via
          :func:`binding_helpers.filter_literal_path_str` — uses
          SPARQL ``STR(...)`` coercion to match language-tagged or
          typed-string storage forms of
          ``dyn:hasMaterial/dyn:hasMaterialName``).
        - ``shape`` → ``URIRef`` after ``self.ns.resolve_prefixed_uri``
          normalisation.
        - ``structure`` → ``URIRef`` after normalisation.
        """
        clauses: list = []
        bindings: dict = {}

        # material_name accepts a third form (plain alloy name) which
        # routes through dyn:hasMaterialName instead of dyn:hasMaterial.
        # The plain-name path uses STR(...) coercion in the FILTER
        # because catalog dyn:hasMaterialName is stored as language-
        # tagged literals ("A356"@en) — plain Literal("A356") binding
        # is non-equal under SPARQL term equality, but STR() strips
        # both datatype and language tag.
        if material_name:
            if material_name.startswith(('http', 'dyn:')):
                uri = str(self.ns.resolve_prefixed_uri(material_name))
                filter_uri(clauses, bindings, '?specimen', 'dyn:hasMaterial', uri)
            else:
                filter_literal_path_str(
                    clauses, bindings, '?specimen',
                    'dyn:hasMaterial/dyn:hasMaterialName', material_name,
                )

        if shape:
            uri = str(self.ns.resolve_prefixed_uri(shape))
            filter_uri(clauses, bindings, '?specimen', 'dyn:hasShape', uri)

        if structure:
            uri = str(self.ns.resolve_prefixed_uri(structure))
            filter_uri(clauses, bindings, '?specimen', 'dyn:hasStructure', uri)

        filter_clause = " . ".join(clauses) if clauses else ""

        query = f"""
        SELECT ?specimen ?specimenId ?material ?materialName ?shape ?structure ?batchId ?date WHERE {{
            ?specimen rdf:type/rdfs:subClassOf* dyn:Specimen .

            OPTIONAL {{ ?specimen dyn:hasSpecimenID ?specimenId }}
            OPTIONAL {{ ?specimen dyn:hasMaterial ?material }}
            OPTIONAL {{ ?specimen dyn:hasMaterial/dyn:hasMaterialName ?materialName }}
            OPTIONAL {{ ?specimen dyn:hasShape ?shape }}
            OPTIONAL {{ ?specimen dyn:hasStructure ?structure }}
            OPTIONAL {{ ?specimen dyn:hasSpecimenBatchID ?batchId }}
            OPTIONAL {{ ?specimen dyn:hasManufacturedDate ?date }}

            {filter_clause}
        }}
        ORDER BY DESC(?date) ?specimenId
        """

        results = self.sparql.execute_query(query, bindings=finalize(bindings))

        # Format results into clean dictionaries
        specimens = []
        for result in results:
            specimen_dict = {
                'uri': str(result.get('specimen', '')),
                'id': str(result.get('specimenId', 'N/A')),
                'material_name': str(result.get('materialName', 'N/A')),
                'material_uri': str(result.get('material', '')),
                'shape': str(result.get('shape', '')),
                'structure': str(result.get('structure', '')),
                'batch_id': str(result.get('batchId', '')),
                'manufactured_date': str(result.get('date', ''))
            }
            specimens.append(specimen_dict)

        logger.info(f"Found {len(specimens)} specimens with filters: material={material_name}, shape={shape}, structure={structure}")
        return specimens

    def get_specimen_data(self, specimen_uri: str) -> Dict[str, Any]:
        """Return one specimen's properties categorised into typed buckets.

        Issues a SPARQL ``SELECT`` against the specimen URI, unwrapping
        ``qudt:QuantityValue`` BNodes via ``COALESCE``, then routes
        each property into one of five named buckets based on its
        local name.  Material URIs trigger a follow-up query that
        attaches ``materialName`` / ``materialCode`` /
        ``alloyDesignation`` to the ``material`` bucket.

        When the specimen carries ``dyn:hasSpecimenBatchID``, the eight
        batch-owned predicates (see
        :data:`dynamat.ontology.query.batch_inheritance.BATCH_OWNED_PREDICATE_LOCALS`)
        are filled from the linked batch for any key not already
        present on the specimen (see
        :meth:`_merge_batch_owned_into_buckets`).  Direct-on-specimen
        values win, so pre-strip specimens that still carry the
        duplicated triples keep their direct values.
        ``dyn:hasMaterial`` is not batch-owned: the material bucket only
        ever holds the specimen's own triple.

        Parameters
        ----------
        specimen_uri : str
            Full ``http://`` URI of the specimen.

        Returns
        -------
        dict
            Top-level keys ``uri``, ``id`` and five property buckets:

            - ``material`` : ``hasMaterial`` / ``hasShape`` /
              ``hasStructure`` plus ``materialName`` / ``materialCode``
              / ``alloyDesignation`` follow-up reads.
            - ``dimensions`` : ``hasOriginal{Height,Diameter,CrossSection}``
              / ``hasFinal{Height,Diameter,CrossSection,Length}``.
            - ``manufacturing`` : ``hasManufacturingMethod`` /
              ``hasManufacturedDate`` / ``hasMoldTemperature`` /
              ``hasCastCoolingDuration``.
            - ``metadata`` : ``hasCreatedBy`` / ``hasCreatedDate`` /
              ``hasModifiedBy`` / ``hasModifiedDate`` /
              ``hasAppVersion``.
            - ``properties`` : every other property (catch-all).

            Numeric values pass through ``Decimal``→``float`` and
            ``int``→``float`` coercion for downstream consistency.

        SPARQL Bindings
        ---------------
        Two queries.  The main property-walk query has:
        - ``specimen_uri`` → ``URIRef`` in subject position.

        The material follow-up (fired only when ``hasMaterial`` was
        seen on this specimen) has:
        - ``material_uri`` → ``URIRef``, reused in 3 subject positions
          (name + code + alloy designation reads).
        """
        # Query handles both direct literal values and QuantityValue BNodes.
        # For BNodes, OPTIONAL patterns extract the numeric value via COALESCE.
        bindings: dict = {}
        spec_ref = bind_uri(bindings, specimen_uri)
        query = f"""
        PREFIX qudt: <http://qudt.org/schema/qudt/>

        SELECT ?property ?value WHERE {{
            {spec_ref} ?property ?raw .
            OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
            BIND(COALESCE(?qvValue, ?raw) AS ?value)
        }}
        """

        results = self.sparql.execute_query(query, bindings=finalize(bindings))

        # Organize properties into categories
        specimen_data = {
            'uri': specimen_uri,
            'id': None,
            'material': {},
            'dimensions': {},
            'manufacturing': {},
            'metadata': {},
            'properties': {}
        }

        # Property categorization
        material_props = ['hasMaterial', 'hasStructure', 'hasShape']
        dimension_props = [
            'hasOriginalHeight', 'hasOriginalDiameter', 'hasOriginalCrossSection',
            'hasFinalHeight', 'hasFinalDiameter', 'hasFinalCrossSection',
            'hasFinalLength',
        ]
        # Includes all SpecimenBatchID-owned manufacturing parameters that
        # can be inherited via dyn:hasSpecimenBatchID -- the merge step
        # below routes these into the manufacturing bucket whether they
        # appear directly on the specimen or come from the linked batch.
        manufacturing_props = [
            'hasManufacturingMethod', 'hasManufacturedDate',
            'hasBuildOrientation', 'hasLayerThickness',
            'hasMachiningTolerance', 'hasMoltenMetalTemperature',
            'hasMoldTemperature', 'hasCastCoolingDuration',
        ]
        metadata_props = [
            'hasCreatedBy', 'hasCreatedDate', 'hasModifiedBy',
            'hasModifiedDate', 'hasAppVersion'
        ]

        for result in results:
            prop = str(result['property'])
            value = result['value']

            # Convert RDFLib types to Python
            if hasattr(value, 'toPython'):
                value = value.toPython()
            if isinstance(value, Decimal):
                value = float(value)
            elif isinstance(value, int) and not isinstance(value, bool):
                value = float(value)

            prop_local = self.ns.extract_local_name(prop)

            # Skip RDF type properties
            if prop_local in ['type']:
                continue

            # Store specimen ID
            if prop_local == 'hasSpecimenID':
                specimen_data['id'] = str(value)

            # Categorize properties
            if prop_local in material_props:
                specimen_data['material'][prop_local] = str(value)
            elif prop_local in dimension_props:
                specimen_data['dimensions'][prop_local] = value
            elif prop_local in manufacturing_props:
                specimen_data['manufacturing'][prop_local] = value
            elif prop_local in metadata_props:
                specimen_data['metadata'][prop_local] = value
            else:
                specimen_data['properties'][prop_local] = value

        # Batch-owned predicates -- when the specimen links a
        # SpecimenBatchID, fall through to the batch for any batch-owned
        # predicate not present directly on the specimen.  Direct values
        # win (back-compat for pre-strip specimens).  hasMaterial is not
        # batch-owned, so the material lookup below reads the specimen's
        # own triple.
        self._merge_batch_owned_into_buckets(specimen_data, manufacturing_props)

        # If material URI is available, get material details
        if 'hasMaterial' in specimen_data['material']:
            material_uri = specimen_data['material']['hasMaterial']
            mat_bindings: dict = {}
            mat_ref = bind_uri(mat_bindings, material_uri)
            material_query = f"""
            SELECT ?materialName ?materialCode ?alloyDesignation WHERE {{
                {mat_ref} dyn:hasMaterialName ?materialName .
                OPTIONAL {{ {mat_ref} dyn:hasMaterialCode ?materialCode }}
                OPTIONAL {{ {mat_ref} dyn:hasAlloyDesignation ?alloyDesignation }}
            }}
            """
            material_results = self.sparql.execute_query(
                material_query, bindings=finalize(mat_bindings)
            )
            if material_results:
                specimen_data['material']['materialName'] = str(material_results[0].get('materialName', ''))
                specimen_data['material']['materialCode'] = str(material_results[0].get('materialCode', ''))
                specimen_data['material']['alloyDesignation'] = str(material_results[0].get('alloyDesignation', ''))

        logger.debug(f"Retrieved data for specimen: {specimen_data.get('id', specimen_uri)}")

        return specimen_data

    def _merge_batch_owned_into_buckets(
        self,
        specimen_data: Dict[str, Any],
        manufacturing_props: List[str],
    ) -> None:
        """Fill batch-owned predicates from the linked SpecimenBatchID.

        Reads ``properties.hasSpecimenBatchID`` from *specimen_data* and,
        when present, copies each of the batch's
        :data:`~dynamat.ontology.query.batch_inheritance.BATCH_OWNED_PREDICATE_LOCALS`
        triples into the ``manufacturing`` bucket (``properties`` for a
        batch-owned local name *manufacturing_props* does not list).
        Direct values on the specimen win -- this only fills gaps
        (``setdefault``).  ``dyn:hasMaterial`` is not batch-owned, so a
        material triple on the batch is never merged.

        Each object is decoded the way the main ``SELECT`` decodes a
        direct value, so an inherited value has the same shape:

        - literal: ``toPython()``, then ``Decimal`` and ``int`` (not
          ``bool``) coerced to ``float``; strings and dates pass through.
        - URI: its string form.
        - blank node: read by the shared reader,
          :func:`~dynamat.ontology.query.quantity_helpers.extract_measurement_dict`
          (``include_provenance=False``), then reduced to its value by
          :func:`~dynamat.ontology.query.quantity_helpers.extract_numeric_value`.
          The bucket stays scalar because the main ``SELECT`` flattens a
          direct ``qudt:QuantityValue`` with ``COALESCE``; keeping the
          dict here would give one key two shapes depending on where
          the value lives.  A bounds corridor (no scalar to inherit), a
          point value without ``qudt:numericValue`` and a blank node of
          neither shape (including an untyped one) are skipped with a
          debug log.

        No-op when no batch is linked or when the batch URI is not in
        the manager's graph.

        Parameters
        ----------
        specimen_data : dict
            Bucketed payload from :meth:`get_specimen_data`.  Mutated
            in place.
        manufacturing_props : list of str
            The manufacturing-bucket local names -- passed through
            rather than re-defined so the bucket policy lives in one
            place (the caller).

        See Also
        --------
        dynamat.ontology.query.batch_inheritance.merge_batch_inherited :
            The other merge-on-read over the same predicate set; it
            fills a full-URI-keyed payload and keeps measurement dicts.
        """
        batch_uri = specimen_data.get('properties', {}).get('hasSpecimenBatchID')
        if not batch_uri:
            return

        graph = self.ontology_manager.graph
        batch_ref = URIRef(str(batch_uri))
        if (batch_ref, RDF.type, None) not in graph:
            return

        for pred, obj in graph.predicate_objects(batch_ref):
            prop_local = self.ns.extract_local_name(str(pred))
            if prop_local not in BATCH_OWNED_PREDICATE_LOCALS:
                continue

            if isinstance(obj, Literal):
                value = obj.toPython()
                if isinstance(value, Decimal):
                    value = float(value)
                elif isinstance(value, int) and not isinstance(value, bool):
                    value = float(value)
            elif isinstance(obj, URIRef):
                value = str(obj)
            else:
                measurement = extract_measurement_dict(
                    graph, obj, include_provenance=False,
                )
                if measurement is None or measurement['pattern'] == BOUNDS_PATTERN:
                    logger.debug(
                        f"Batch {batch_uri}: {prop_local} is not a point "
                        f"QuantityValue; not inherited"
                    )
                    continue
                value = extract_numeric_value(measurement)
                if value is None:
                    logger.debug(
                        f"Batch {batch_uri}: {prop_local} QuantityValue has "
                        f"no numeric value; not inherited"
                    )
                    continue

            if prop_local in manufacturing_props:
                specimen_data['manufacturing'].setdefault(prop_local, value)
            else:
                specimen_data['properties'].setdefault(prop_local, value)

    def get_individual_property(
        self,
        individual_uri: str,
        property_name: str,
    ) -> Any:
        """Return a property value from any individual, unwrapping QV BNodes.

        Thin delegator to
        :meth:`SHPBDomainQueries.get_property_value` — kept on this
        class for the established consumer surface (calculator
        builder, metrics bridge, equipment page, notebooks).

        Parameters
        ----------
        individual_uri : str
            Individual URI in any of three forms: full ``http://``,
            prefixed (``"dyn:StrikerBar_C350_2ft"``), or bare local
            name (defaults to the ``dyn:`` namespace).
        property_name : str
            Property to extract.  Same shape options as
            *individual_uri*.

        Returns
        -------
        Any
            Numeric (Decimal/int → float coerced), string, URI, or
            ``None`` when the property is absent.

        See Also
        --------
        get_individual_property_with_metadata :
            Companion returning the unit + quantity-kind alongside
            the value.
        """
        return self.ontology_manager.shpb_queries.get_property_value(
            individual_uri, property_name
        )

    def get_individual_property_with_metadata(
        self,
        individual_uri: str,
        property_name: str,
    ) -> Optional[Dict[str, Any]]:
        """Return a property value plus its unit + quantity-kind metadata.

        Thin delegator to
        :meth:`SHPBDomainQueries.get_property_with_metadata`.

        Parameters
        ----------
        individual_uri : str
            Individual URI (full / prefixed / bare local name).
        property_name : str
            Property to extract.  Same shape options as
            *individual_uri*.

        Returns
        -------
        dict or None
            ``{'value', 'unit', 'quantity_kind', 'raw_value'}`` —
            or ``None`` when the property is absent.
        """
        return self.ontology_manager.shpb_queries.get_property_with_metadata(
            individual_uri, property_name
        )

    def get_property_uncertainty(
        self,
        individual_uri: str,
        property_name: str
    ) -> Optional[float]:
        """Return ``qudt:standardUncertainty`` from a QuantityValue BNode.

        Reads the standard uncertainty attached to a QuantityValue
        property on *individual_uri*.  Returns ``None`` when the
        property is absent, when its value is a flat literal (no
        BNode), or when ``qudt:standardUncertainty`` is missing.
        Zero or negative values are also reported as ``None`` —
        the SHPB consumers treat any non-positive uncertainty as
        absent.

        Parameters
        ----------
        individual_uri : str
            Individual URI (full / prefixed / bare local name).
        property_name : str
            Property to read uncertainty from.

        Returns
        -------
        float or None
            Positive standard uncertainty, or ``None`` when missing
            / non-positive / property absent.
        """
        return self.ontology_manager.shpb_queries.get_property_uncertainty(
            individual_uri, property_name
        )

    def get_multiple_properties(
        self,
        individual_uri: str,
        property_names: List[str]
    ) -> Dict[str, Any]:
        """Return a batch of property values for one individual.

        Thin delegator to
        :meth:`SHPBDomainQueries.get_multiple_properties`.

        Parameters
        ----------
        individual_uri : str
            Individual URI (full / prefixed / bare local name).
        property_names : list of str
            Property names to extract.

        Returns
        -------
        dict
            Mapping ``property_name -> value`` (or ``None`` for
            missing properties).
        """
        return self.ontology_manager.shpb_queries.get_multiple_properties(
            individual_uri, property_names
        )

