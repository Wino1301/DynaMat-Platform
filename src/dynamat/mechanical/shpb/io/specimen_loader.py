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
   ``user_data/specimens/*/specimen.ttl`` into the manager's graph;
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
  contents unwrapped by :meth:`get_individual_property` and
  :meth:`get_property_uncertainty`

Related Modules
---------------
- :mod:`dynamat.ontology.query.shpb_domain_queries` — owns the
  SHPB-specific batch property queries (bar / specimen / material /
  gauge); SpecimenLoader's three generic-property helpers are slated
  to delegate to it in the queued Tier-C cleanup commit
- :mod:`dynamat.mechanical.shpb.io.calculator_builder` — primary
  consumer (specimen geometry + material density / specific heat)
- :mod:`dynamat.mechanical.shpb.metrics.bridge` — secondary consumer
  (bar / specimen lookups during metrics evaluation)

Notes
-----
:meth:`find_specimens` interpolates ``material_name`` / ``shape`` /
``structure`` directly into the SPARQL string.  Inputs must be
trusted (controlled by the GUI / wizard); SPARQL injection
hardening is queued under the project-wide f-string-parameterisation
pass.
"""

import logging
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    >>> specimens = loader.find_specimens(material_name="A356")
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

        Walks ``specimens_dir`` (defaults to ``config.SPECIMENS_DIR``)
        and parses every ``*.ttl`` inside each first-level subfolder
        into ``ontology_manager.loader.graph``.  Files that fail to
        parse are logged but do not abort the load.

        Parameters
        ----------
        specimens_dir : pathlib.Path, optional
            Directory containing per-specimen subfolders.  Defaults to
            :attr:`dynamat.config.config.SPECIMENS_DIR` when omitted.

        Returns
        -------
        int
            Count of TTL files successfully parsed.  ``0`` when the
            directory is missing.
        """
        from dynamat.config import config

        if specimens_dir is None:
            specimens_dir = config.SPECIMENS_DIR

        if not specimens_dir.exists():
            logger.warning(f"Specimens directory not found: {specimens_dir}")
            return 0

        files_loaded = 0

        logger.info(f"Loading specimen files from: {specimens_dir}")

        for specimen_folder in specimens_dir.iterdir():
            if specimen_folder.is_dir():
                # Each specimen has its own folder with TTL files
                for ttl_file in specimen_folder.glob("*.ttl"):
                    try:
                        self.ontology_manager.loader.graph.parse(ttl_file, format="turtle")
                        logger.debug(f"Loaded: {ttl_file.name}")
                        files_loaded += 1
                    except Exception as e:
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

        Notes
        -----
        Filter values are interpolated directly into the SPARQL
        string.  Callers must pass trusted input (typically driven
        by GUI selectors).  Hardening to ``initBindings`` is queued
        under the project-wide f-string parameterisation pass.
        """
        # Build the SPARQL query with filters
        filters = []

        if material_name:
            # Handle different material name formats
            if material_name.startswith('http'):
                # Full URI
                filters.append(f'?specimen dyn:hasMaterial <{material_name}>')
            elif material_name.startswith('dyn:'):
                # Prefixed URI - extract the local part
                local_part = material_name.split(':')[1]
                material_uri = str(self.ns.DYN[local_part])
                filters.append(f'?specimen dyn:hasMaterial <{material_uri}>')
            else:
                # Material name - query by name
                filters.append(f'?specimen dyn:hasMaterial/dyn:hasMaterialName "{material_name}"')

        if shape:
            # Handle different shape formats
            if shape.startswith('http'):
                filters.append(f'?specimen dyn:hasShape <{shape}>')
            elif shape.startswith('dyn:'):
                local_part = shape.split(':')[1]
                shape_uri = str(self.ns.DYN[local_part])
                filters.append(f'?specimen dyn:hasShape <{shape_uri}>')
            else:
                # Assume it's a local name like "CubicShape"
                shape_uri = str(self.ns.DYN[shape])
                filters.append(f'?specimen dyn:hasShape <{shape_uri}>')

        if structure:
            # Handle different structure formats
            if structure.startswith('http'):
                filters.append(f'?specimen dyn:hasStructure <{structure}>')
            elif structure.startswith('dyn:'):
                local_part = structure.split(':')[1]
                structure_uri = str(self.ns.DYN[local_part])
                filters.append(f'?specimen dyn:hasStructure <{structure_uri}>')
            else:
                # Assume it's a local name like "Monolithic"
                structure_uri = str(self.ns.DYN[structure])
                filters.append(f'?specimen dyn:hasStructure <{structure_uri}>')

        filter_clause = " . ".join(filters) if filters else ""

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

        results = self.sparql.execute_query(query)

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
        """
        # Query handles both direct literal values and QuantityValue BNodes.
        # For BNodes, OPTIONAL patterns extract the numeric value via COALESCE.
        query = f"""
        PREFIX qudt: <http://qudt.org/schema/qudt/>

        SELECT ?property ?value WHERE {{
            <{specimen_uri}> ?property ?raw .
            OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
            BIND(COALESCE(?qvValue, ?raw) AS ?value)
        }}
        """

        results = self.sparql.execute_query(query)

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
        manufacturing_props = [
            'hasManufacturingMethod', 'hasManufacturedDate',
            'hasMoldTemperature', 'hasCastCoolingDuration'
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

            # Extract local name from property URI
            if '#' in prop:
                prop_local = prop.split('#')[-1]
            elif '/' in prop:
                prop_local = prop.split('/')[-1]
            else:
                prop_local = prop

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

        # If material URI is available, get material details
        if 'hasMaterial' in specimen_data['material']:
            material_uri = specimen_data['material']['hasMaterial']
            material_query = f"""
            SELECT ?materialName ?materialCode ?alloyDesignation WHERE {{
                <{material_uri}> dyn:hasMaterialName ?materialName .
                OPTIONAL {{ <{material_uri}> dyn:hasMaterialCode ?materialCode }}
                OPTIONAL {{ <{material_uri}> dyn:hasAlloyDesignation ?alloyDesignation }}
            }}
            """
            material_results = self.sparql.execute_query(material_query)
            if material_results:
                specimen_data['material']['materialName'] = str(material_results[0].get('materialName', ''))
                specimen_data['material']['materialCode'] = str(material_results[0].get('materialCode', ''))
                specimen_data['material']['alloyDesignation'] = str(material_results[0].get('alloyDesignation', ''))

        logger.debug(f"Retrieved data for specimen: {specimen_data.get('id', specimen_uri)}")

        return specimen_data

    def get_individual_property(
        self,
        individual_uri: str,
        property_name: str,
        return_type: str = 'value'
    ) -> Any:
        """Return a property value from any individual, unwrapping QV BNodes.

        Generic single-property reader used across the SHPB pipeline
        for equipment individuals (bars, strain gauges, materials,
        momentum traps, pulse shapers).  Handles both flat literal
        triples and ``qudt:QuantityValue`` blank nodes uniformly via
        SPARQL ``COALESCE``.

        Parameters
        ----------
        individual_uri : str
            Individual URI in any of three forms: full ``http://``,
            prefixed (``"dyn:StrikerBar_C350_2ft"``), or bare local
            name (defaults to the ``dyn:`` namespace).
        property_name : str
            Property to extract.  Same shape options as
            *individual_uri*.
        return_type : {'value', 'all'}, optional
            ``'value'`` (default) returns the scalar.  ``'all'``
            returns a dict with keys ``value`` / ``unit`` /
            ``quantity_kind`` / ``raw_value``.

        Returns
        -------
        Any
            Numeric (Decimal→float coerced), string, URI, dict (for
            ``return_type='all'``), or ``None`` when the property is
            absent.

        Notes
        -----
        The ``return_type`` flag is a known wart — splitting into
        two methods (scalar vs metadata) is queued for the Tier-C
        cleanup commit.

        Examples
        --------
        >>> bar_length = loader.get_individual_property(
        ...     "dyn:IncidentBar_C350_6ft", "hasLength"
        ... )
        >>> details = loader.get_individual_property(
        ...     "dyn:StrainGauge_INC_SG1", "hasGaugeFactor",
        ...     return_type='all',
        ... )
        """
        # Normalize URIs
        if not individual_uri.startswith('http'):
            if individual_uri.startswith('dyn:'):
                individual_uri = f"{self.ns.DYN}{individual_uri.replace('dyn:', '')}"
            else:
                individual_uri = f"{self.ns.DYN}{individual_uri}"

        # Normalize property name
        if not property_name.startswith('dyn:') and not property_name.startswith('http'):
            property_name = f"dyn:{property_name}"

        # Query handles both direct literal values and QuantityValue BNodes.
        # COALESCE picks the BNode numeric value when present, else the raw value.
        query = f"""
        PREFIX dyn: <{self.ns.DYN}>
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
        PREFIX qudt: <http://qudt.org/schema/qudt/>
        PREFIX unit: <http://qudt.org/vocab/unit/>

        SELECT ?value ?unit ?quantityKind WHERE {{
            <{individual_uri}> {property_name} ?raw .

            OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
            OPTIONAL {{ ?raw qudt:unit ?qvUnit }}
            OPTIONAL {{ ?raw qudt:hasQuantityKind ?qvQK }}

            BIND(COALESCE(?qvValue, ?raw) AS ?value)

            OPTIONAL {{ {property_name} dyn:hasUnit ?annotUnit }}
            OPTIONAL {{ {property_name} qudt:hasQuantityKind ?annotQK }}

            BIND(COALESCE(?qvUnit, ?annotUnit) AS ?unit)
            BIND(COALESCE(?qvQK, ?annotQK) AS ?quantityKind)
        }}
        """

        results = self.sparql.execute_query(query)

        if not results:
            logger.warning(f"Property '{property_name}' not found for individual '{individual_uri}'")
            return None

        result = results[0]
        value = result.get('value')

        # Convert value to appropriate Python type
        if hasattr(value, 'toPython'):
            value = value.toPython()

        # Convert Decimal to float for numeric properties
        # RDFLib returns Decimal for xsd:decimal literals, but we want float for consistency
        if isinstance(value, Decimal):
            value = float(value)
        elif isinstance(value, int):
            # Also convert int to float for consistency in numeric calculations
            value = float(value)

        if return_type == 'all':
            # Return full metadata
            return {
                'value': value,
                'unit': str(result.get('unit', '')).split('#')[-1] if result.get('unit') else None,
                'quantity_kind': str(result.get('quantityKind', '')).split('/')[-1] if result.get('quantityKind') else None,
                'raw_value': result.get('value')
            }
        else:
            # Return just the value
            return value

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
        # Normalize URIs
        if not individual_uri.startswith('http'):
            if individual_uri.startswith('dyn:'):
                individual_uri = f"{self.ns.DYN}{individual_uri.replace('dyn:', '')}"
            else:
                individual_uri = f"{self.ns.DYN}{individual_uri}"

        if not property_name.startswith('dyn:') and not property_name.startswith('http'):
            property_name = f"dyn:{property_name}"

        query = f"""
        PREFIX dyn: <{self.ns.DYN}>
        PREFIX qudt: <http://qudt.org/schema/qudt/>

        SELECT ?unc WHERE {{
            <{individual_uri}> {property_name} ?qv .
            ?qv qudt:standardUncertainty ?unc .
        }}
        """

        results = self.sparql.execute_query(query)
        if not results:
            return None

        value = results[0].get('unc')
        if value is not None:
            if hasattr(value, 'toPython'):
                value = value.toPython()
            if isinstance(value, Decimal):
                value = float(value)
            elif isinstance(value, (int, float)):
                value = float(value)
            else:
                return None
            return value if value > 0 else None
        return None

    def get_multiple_properties(
        self,
        individual_uri: str,
        property_names: List[str]
    ) -> Dict[str, Any]:
        """Return a batch of property values for one individual.

        Convenience wrapper that issues one
        :meth:`get_individual_property` call per name.  N+1 SPARQL
        round-trips for N properties — acceptable for the small
        fixed property sets the SHPB pipeline reads (typically 2-5).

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

        Examples
        --------
        >>> bar_props = loader.get_multiple_properties(
        ...     "dyn:IncidentBar_C350_6ft",
        ...     ["hasLength", "hasDiameter", "hasMaterial"],
        ... )
        """
        properties = {}
        for prop_name in property_names:
            properties[prop_name] = self.get_individual_property(individual_uri, prop_name)

        return properties

