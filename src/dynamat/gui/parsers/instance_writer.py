"""Converts GUI form data to TTL files with automatic unit conversion and SHACL validation."""

import logging
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple
from datetime import datetime, date

from rdflib import Graph, URIRef, Literal, Namespace, BNode
from rdflib.namespace import RDF, RDFS, OWL, XSD

from ..core.form_validator import SHACLValidator, ValidationResult

logger = logging.getLogger(__name__)


class InstanceWriter:
    """
    Writes GUI form data to TTL files with QUDT unit conversion and SHACL validation.
    Converts values from user-selected units to ontology-defined storage units.
    """

    def __init__(self, ontology_manager, qudt_manager=None):
        """
        Args:
            ontology_manager: OntologyManager for namespace access
            qudt_manager: QUDTManager for unit conversions (optional)
        """
        self.ontology = ontology_manager
        self.qudt = qudt_manager

        # Get namespace manager
        self.ns_manager = ontology_manager.namespace_manager if hasattr(ontology_manager, 'namespace_manager') else None

        # Standard namespaces
        self.DYN = Namespace("https://dynamat.utep.edu/ontology#")
        self.GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
        self.QUDT = Namespace("http://qudt.org/schema/qudt/")
        self.UNIT = Namespace("http://qudt.org/vocab/unit/")
        self.QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
        self.PROV = Namespace("http://www.w3.org/ns/prov#")
        self.DC_ELEMENTS = Namespace("http://purl.org/dc/elements/1.1/")
        # W3C DQV / OA namespaces (for ScienceTrustCard metrics)
        self.DQV = Namespace("http://www.w3.org/ns/dqv#")
        self.OA = Namespace("http://www.w3.org/ns/oa#")

        # Initialize SHACL validator
        self.validator = SHACLValidator(ontology_manager)

        logger.info("InstanceWriter initialized with QUDT unit conversion and SHACL validation support")

    def write_instance(self,
                      form_data: Dict[str, Any],
                      class_uri: str,
                      instance_id: str,
                      output_path: Path,
                      additional_triples: list = None,
                      skip_validation: bool = False) -> Tuple[Optional[str], ValidationResult]:
        """
        Write form data to a TTL file with unit conversion and SHACL validation.

        Args:
            form_data: Dictionary from FormDataHandler (property_uri -> widget_value)
            class_uri: RDF class URI (e.g., "dyn:Specimen")
            instance_id: Instance identifier (e.g., "DYNML-AL6061-001")
            output_path: Path where TTL file will be saved
            additional_triples: Optional list of (subject, predicate, object) tuples
            skip_validation: If True, skip SHACL validation

        Returns:
            Tuple of (saved_file_path or None if blocked, ValidationResult)
        """
        try:
            # Create RDF graph
            graph = Graph()
            self._setup_namespaces(graph)

            # Create instance using extracted method (DRY principle)
            instance_ref = self.create_single_instance(graph, form_data, class_uri, instance_id)

            # Add any additional triples
            if additional_triples:
                for subject, predicate, obj in additional_triples:
                    graph.add((subject, predicate, obj))

            # Validate RDF graph with SHACL (after unit conversion, before save)
            validation_result = self._validate_instance_graph(graph, skip_validation)

            # Check validation result - return immediately if blocking violations exist
            if validation_result.has_blocking_issues():
                logger.warning(f"Validation failed with {len(validation_result.violations)} violation(s). Save blocked.")
                return None, validation_result

            # If warnings/infos exist, caller can handle showing dialog
            # We continue here, but caller may cancel based on user choice

            # Ensure output directory exists
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Serialize to TTL
            self._save_graph(graph, output_path)

            logger.info(f"Instance {instance_id} written to {output_path}")
            return str(output_path), validation_result

        except Exception as e:
            logger.error(f"Failed to write instance {instance_id}: {e}", exc_info=True)
            raise

    def _validate_instance_graph(self, graph: Graph, skip_validation: bool = False) -> ValidationResult:
        """Validate RDF instance graph with SHACL shapes.

        Builds a temporary validation graph that includes rdf:type triples
        from the ontology for any URIs referenced in the data graph.  This
        lets sh:class constraints (e.g. ``sh:class dqv:Metric``) resolve
        without merging the full ontology (which would trigger shapes on
        every template individual).
        """
        if skip_validation:
            logger.debug("SHACL validation skipped (skip_validation=True)")
            return ValidationResult(conforms=True, raw_report="Validation skipped")

        # Build validation graph with injected type declarations
        validation_graph = self._build_validation_graph(graph)

        logger.info("Running SHACL validation on instance graph...")
        validation_result = self.validator.validate(validation_graph)

        # Log validation summary
        if validation_result.conforms:
            logger.info("SHACL validation passed")
        else:
            logger.warning(f"SHACL validation found issues: {validation_result.get_summary()}")

        return validation_result

    def _build_validation_graph(self, data_graph: Graph) -> Graph:
        """Create a validation-only graph with referenced type declarations.

        Copies data_graph and adds ``?uri rdf:type ?type`` triples from the
        ontology for every URI that appears as an object in the data graph.
        The original data_graph is NOT modified, so saved output stays clean.
        """
        ont_graph = getattr(self.ontology, 'graph', None)
        if not ont_graph:
            return data_graph

        val_graph = Graph()
        for triple in data_graph:
            val_graph.add(triple)

        # Inject rdf:type triples for referenced URIs
        for _s, _p, o in data_graph:
            if isinstance(o, URIRef):
                for _, _, type_uri in ont_graph.triples((o, RDF.type, None)):
                    val_graph.add((o, RDF.type, type_uri))

        return val_graph

    def _convert_to_rdf_value(self, value: Any) -> Union[URIRef, Literal]:
        """Convert Python/form value to RDF value.

        NOTE: Measurement dicts (dict with 'value' key) are handled by
        _create_quantity_value() in create_single_instance(), not here.
        """
        # Pass through already-typed literals unchanged
        if isinstance(value, Literal):
            return value

        # Standard type conversions
        elif isinstance(value, str):
            # Check if it's a URI
            if value.startswith("http") or value.startswith("dyn:") or value.startswith("unit:") or value.startswith("qkdv:"):
                return self._resolve_uri(value)
            # ISO datetime string - store as xsd:dateTime
            elif 'T' in value and len(value) > 10:
                try:
                    # Validate as ISO datetime
                    datetime.fromisoformat(value)
                    return Literal(value, datatype=XSD.dateTime)
                except (ValueError, AttributeError):
                    pass
            # Date string (YYYY-MM-DD format)
            if len(value) == 10 and value.count('-') == 2:
                try:
                    # Validate it's a proper date
                    datetime.strptime(value, "%Y-%m-%d")
                    return Literal(value, datatype=XSD.date)
                except ValueError:
                    return Literal(value, datatype=XSD.string)
            else:
                return Literal(value, datatype=XSD.string)

        elif isinstance(value, bool):
            return Literal(value, datatype=XSD.boolean)

        elif isinstance(value, int):
            return Literal(value, datatype=XSD.integer)

        elif isinstance(value, float):
            return Literal(value, datatype=XSD.double)

        elif isinstance(value, datetime):
            return Literal(value.isoformat(), datatype=XSD.dateTime)

        elif hasattr(value, 'isoformat'):
            return Literal(value.isoformat(), datatype=XSD.date)

        else:
            logger.warning(f"Unknown value type {type(value)}, converting to string")
            return Literal(str(value))

    def _setup_namespaces(self, graph: Graph):
        """Setup standard namespaces for the graph."""
        if self.ns_manager:
            self.ns_manager.setup_graph_namespaces(graph)
        else:
            graph.bind("dyn", self.DYN)
            graph.bind("gui", self.GUI)
            graph.bind("rdf", RDF)
            graph.bind("rdfs", RDFS)
            graph.bind("owl", OWL)
            graph.bind("xsd", XSD)
            graph.bind("qudt", self.QUDT)
            graph.bind("unit", self.UNIT)
            graph.bind("qkdv", self.QKDV)
            graph.bind("prov", self.PROV)
            graph.bind("dce", self.DC_ELEMENTS)
            graph.bind("dqv", self.DQV)
            graph.bind("oa", self.OA)

    def _create_instance_uri(self, instance_id: str) -> str:
        """Create full URI for instance from ID."""
        clean_id = instance_id.replace(" ", "_").replace("-", "_")
        return str(self.DYN[clean_id])

    def _resolve_uri(self, uri_string: str) -> URIRef:
        """Resolve prefixed URI to full URIRef."""
        if uri_string.startswith("http"):
            return URIRef(uri_string)
        elif ":" in uri_string:
            prefix, local = uri_string.split(":", 1)
            if prefix == "dyn":
                return URIRef(self.DYN[local])
            elif prefix == "unit":
                return URIRef(self.UNIT[local])
            elif prefix == "qkdv":
                return URIRef(self.QKDV[local])
            elif prefix == "gui":
                return URIRef(self.GUI[local])
            elif prefix == "dqv":
                return URIRef(self.DQV[local])
            elif prefix == "oa":
                return URIRef(self.OA[local])
            elif prefix == "skos":
                return URIRef(Namespace("http://www.w3.org/2004/02/skos/core#")[local])
            else:
                return URIRef(uri_string)
        else:
            return URIRef(self.DYN[uri_string])

    def _is_bounds_dict(self, value: Any) -> bool:
        """Check if value is a bounds dictionary for parameter ranges."""
        return isinstance(value, dict) and 'lower_bound' in value

    def _is_measurement_dict(self, value: Any) -> bool:
        """Check if value is a measurement dictionary from QuantityValueWidget."""
        return isinstance(value, dict) and 'value' in value and value.get('pattern') != 'quality_measurement'

    def _is_quality_measurement_dict(self, value: Any) -> bool:
        """Check if value is a DQV QualityMeasurement dict from MetricsBridge."""
        return isinstance(value, dict) and value.get('pattern') == 'quality_measurement'

    def _is_quality_annotation_dict(self, value: Any) -> bool:
        """Check if value is a DQV QualityAnnotation dict from MetricsBridge."""
        return isinstance(value, dict) and value.get('pattern') == 'quality_annotation'

    def _create_quality_measurement(self, graph: Graph, value_dict: dict) -> BNode:
        """Create a dqv:QualityMeasurement BNode from a metric dict.

        Dict keys: pattern, metric (URI), value (numeric), computed_on (URI),
                   unit (URI, optional), uncertainty (float, optional),
                   window (str, optional)

        Returns:
            BNode representing the QualityMeasurement
        """
        bnode = BNode()
        graph.add((bnode, RDF.type, self.DQV.QualityMeasurement))
        metric_ref = self._resolve_uri(value_dict['metric'])
        graph.add((bnode, self.DQV.isMeasurementOf, metric_ref))
        # Declare metric individual type so SHACL sh:class dqv:Metric is satisfied
        graph.add((metric_ref, RDF.type, self.DQV.Metric))
        graph.add((bnode, self.DQV.value,
                   Literal(float(value_dict['value']), datatype=XSD.double)))

        if value_dict.get('computed_on'):
            graph.add((bnode, self.DQV.computedOn,
                       self._resolve_uri(value_dict['computed_on'])))
        if value_dict.get('unit'):
            graph.add((bnode, self.QUDT.unit,
                       self._resolve_uri(value_dict['unit'])))
        if value_dict.get('uncertainty') is not None:
            graph.add((bnode, self.QUDT.standardUncertainty,
                       Literal(float(value_dict['uncertainty']), datatype=XSD.double)))
        if value_dict.get('window'):
            graph.add((bnode, self.DYN.windowSpec,
                       Literal(value_dict['window'], datatype=XSD.string)))
        return bnode

    def _create_quality_certificate(self, graph: Graph, value_dict: dict) -> BNode:
        """Create a dqv:QualityCertificate BNode from a fitness annotation dict.

        Dict keys: pattern, target (URI), body (URI),
                   motivation (URI, default dqv:qualityAssessment)

        Returns:
            BNode representing the QualityCertificate
        """
        bnode = BNode()
        graph.add((bnode, RDF.type, self.DQV.QualityCertificate))
        graph.add((bnode, self.OA.hasTarget,
                   self._resolve_uri(value_dict['target'])))
        graph.add((bnode, self.OA.hasBody,
                   self._resolve_uri(value_dict['body'])))
        motivation = value_dict.get('motivation', 'dqv:qualityAssessment')
        graph.add((bnode, self.OA.motivatedBy,
                   self._resolve_uri(motivation)))
        return bnode

    def _create_quantity_value(self, graph: Graph, value_dict: dict,
                               property_uri: str = None) -> BNode:
        """
        Create a qudt:QuantityValue blank node from a measurement dictionary.

        Serializes the value as-is (in the user's selected unit) as a structured
        QuantityValue with numericValue, unit, hasQuantityKind, and optional
        PROV/DC provenance.

        Args:
            graph: RDF graph to add BNode triples to
            value_dict: Measurement dict with keys: value, unit,
                        quantity_kind, uncertainty, source, activity (all optional
                        except value)
            property_uri: Property URI for quantity_kind fallback lookup

        Returns:
            BNode representing the QuantityValue
        """
        stored_value = value_dict['value']
        stored_unit = value_dict.get('unit')
        quantity_kind = value_dict.get('quantity_kind')

        # Fallback: look up quantity_kind from ontology if not in dict
        if not quantity_kind and property_uri:
            quantity_kind = self._get_quantity_kind_for_property(property_uri)

        # Validate required fields BEFORE creating the BNode so that a
        # failed conversion never leaves an orphaned bare qudt:QuantityValue
        # node in the graph (which would trigger QuantityValueShape violations).
        numeric_value = float(stored_value)   # raises if value is None / wrong type
        if not stored_unit:
            raise ValueError(
                f"QuantityValue for {property_uri} has no unit — "
                "cannot write a conforming qudt:QuantityValue blank node"
            )

        # All required fields present — create the blank node
        bnode = BNode()
        graph.add((bnode, RDF.type, self.QUDT.QuantityValue))
        graph.add((bnode, self.QUDT.numericValue,
                   Literal(numeric_value, datatype=XSD.double)))

        if stored_unit:
            unit_ref = self._resolve_uri(stored_unit)
            graph.add((bnode, self.QUDT.unit, unit_ref))

        if quantity_kind:
            qk_ref = self._resolve_uri(quantity_kind)
            graph.add((bnode, self.QUDT.hasQuantityKind, qk_ref))

        # Optional: standard uncertainty
        uncertainty = value_dict.get('uncertainty')
        if uncertainty is not None:
            graph.add((bnode, self.QUDT.standardUncertainty,
                       Literal(float(uncertainty), datatype=XSD.double)))

        # Optional: provenance (dc:source and prov:wasGeneratedBy)
        source = value_dict.get('source')
        if source:
            graph.add((bnode, self.DC_ELEMENTS.source,
                       Literal(str(source), datatype=XSD.string)))

        activity = value_dict.get('activity')
        if activity:
            graph.add((bnode, self.PROV.wasGeneratedBy, self._resolve_uri(activity)))

        return bnode

    def _create_bounds_quantity_value(self, graph: Graph, value_dict: dict,
                                      property_uri: str = None) -> BNode:
        """
        Create a bounds blank node from a bounds dictionary.

        Bounds BNodes are bare (NO rdf:type qudt:QuantityValue) and carry
        qudt:lowerBound + qudt:upperBound, with optional qudt:unit and
        qudt:hasQuantityKind. Validated by BoundsQuantityValueShape.

        Args:
            graph: RDF graph to add BNode triples to
            value_dict: Bounds dict with keys: lower_bound, upper_bound,
                        unit (optional), quantity_kind (optional)
            property_uri: Property URI for quantity_kind fallback lookup

        Returns:
            BNode representing the bounds value

        Raises:
            ValueError: If lower_bound >= upper_bound or values are not numeric
        """
        lower = float(value_dict['lower_bound'])
        upper = float(value_dict['upper_bound'])

        if lower >= upper:
            raise ValueError(
                f"Bounds for {property_uri}: lower_bound ({lower}) must be "
                f"strictly less than upper_bound ({upper})"
            )

        unit = value_dict.get('unit')
        quantity_kind = value_dict.get('quantity_kind')

        # Fallback: look up quantity_kind from ontology if not in dict
        if not quantity_kind and property_uri:
            quantity_kind = self._get_quantity_kind_for_property(property_uri)

        # Create bare BNode (no rdf:type — targeted by sh:targetSubjectsOf)
        bnode = BNode()
        graph.add((bnode, self.QUDT.lowerBound,
                   Literal(lower, datatype=XSD.double)))
        graph.add((bnode, self.QUDT.upperBound,
                   Literal(upper, datatype=XSD.double)))

        if unit:
            graph.add((bnode, self.QUDT.unit, self._resolve_uri(unit)))

        if quantity_kind:
            graph.add((bnode, self.QUDT.hasQuantityKind, self._resolve_uri(quantity_kind)))

        return bnode

    def _get_quantity_kind_for_property(self, property_uri: str) -> Optional[str]:
        """
        Look up qudt:hasQuantityKind annotation for a property from the ontology.

        Used as fallback when the measurement dict doesn't include quantity_kind
        (e.g., programmatic paths without GUI forms).

        Args:
            property_uri: Full or prefixed property URI

        Returns:
            Quantity kind URI string, or None if not found
        """
        if not self.ontology:
            return None

        try:
            prop_ref = self._resolve_uri(property_uri)
            qk_predicate = URIRef("http://qudt.org/schema/qudt/hasQuantityKind")

            for _, _, qk in self.ontology.graph.triples((prop_ref, qk_predicate, None)):
                return str(qk)
        except Exception as e:
            logger.debug(f"Could not look up quantity_kind for {property_uri}: {e}")

        return None

    def _save_graph(self, graph: Graph, output_path: Path):
        """Serialize and save graph to TTL file with explicit datatypes."""
        try:
            import re

            ttl_content = graph.serialize(format='turtle')

            logger.debug("Post-processing TTL to add explicit numeric datatypes...")

            # Scientific notation numbers -> xsd:double
            scientific_pattern = r'(\s)(-?\d+\.?\d*[eE][+-]?\d+)(\s*[;,.\]])'

            def add_double_type(match):
                before, number, after = match.groups()
                try:
                    float_val = float(number)
                    if float_val == 0:
                        decimal_str = "0.0"
                    elif abs(float_val) >= 1e-4 and abs(float_val) < 1e6:
                        decimal_str = f"{float_val:.10f}".rstrip('0').rstrip('.')
                        if '.' not in decimal_str:
                            decimal_str += '.0'
                    else:
                        decimal_str = number
                    result = f'{before}"{decimal_str}"^^xsd:double{after}'
                    logger.debug(f"  Converting scientific notation: {number} -> \"{decimal_str}\"^^xsd:double")
                    return result
                except ValueError:
                    result = f'{before}"{number}"^^xsd:double{after}'
                    return result

            ttl_content = re.sub(scientific_pattern, add_double_type, ttl_content)

            # Decimal numbers -> xsd:double (if not already typed)
            decimal_pattern = r'(\s)(-?\d+\.\d+)(?!\^\^)(?!")(\s*[;,.\]])'

            def add_decimal_type(match):
                before, number, after = match.groups()
                if '^^xsd:' in ttl_content[max(0, match.start()-100):match.end()+20]:
                    return match.group(0)
                result = f'{before}"{number}"^^xsd:double{after}'
                logger.debug(f"  Converting decimal: {number} -> \"{number}\"^^xsd:double")
                return result

            ttl_content = re.sub(decimal_pattern, add_decimal_type, ttl_content)

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(ttl_content)

            logger.info(f"Graph serialized to {output_path} with explicit numeric datatypes")

        except Exception as e:
            logger.error(f"Failed to save graph to {output_path}: {e}")
            raise

    def create_single_instance(self,
                              graph: Graph,
                              form_data: Dict[str, Any],
                              class_uri: str,
                              instance_id: str) -> URIRef:
        """
        Add a single RDF instance to an existing graph.

        Args:
            graph: RDF graph to add instance to
            form_data: Property dictionary (property_uri -> value)
            class_uri: RDF class URI (e.g., "dyn:PulseWindow")
            instance_id: Instance identifier

        Returns:
            URIRef of the created instance
        """
        # Create instance URI
        instance_uri = self._create_instance_uri(instance_id)
        instance_ref = URIRef(instance_uri)

        # Add type assertion
        class_ref = self._resolve_uri(class_uri)
        graph.add((instance_ref, RDF.type, class_ref))

        # Process each property from form data
        for property_uri, value in form_data.items():
            if value is None or value == "":
                continue  # Skip empty values

            property_ref = self._resolve_uri(property_uri)

            # Handle multi-valued properties (lists)
            if isinstance(value, list):
                for item in value:
                    if item is None or item == "":
                        continue
                    if self._is_quality_measurement_dict(item):
                        bnode = self._create_quality_measurement(graph, item)
                        graph.add((instance_ref, property_ref, bnode))
                    elif self._is_quality_annotation_dict(item):
                        bnode = self._create_quality_certificate(graph, item)
                        graph.add((instance_ref, property_ref, bnode))
                    elif self._is_measurement_dict(item):
                        try:
                            bnode = self._create_quantity_value(graph, item, property_uri)
                            graph.add((instance_ref, property_ref, bnode))
                        except (ValueError, TypeError) as exc:
                            logger.debug(f"Skipping incomplete QuantityValue in list for {property_uri}: {exc}")
                    else:
                        rdf_value = self._convert_to_rdf_value(item)
                        graph.add((instance_ref, property_ref, rdf_value))
                logger.debug(f"Added {len(value)} values for multi-valued property {property_uri}")
            elif self._is_bounds_dict(value):
                # Bounds property -> create bare BNode with lowerBound/upperBound.
                try:
                    bnode = self._create_bounds_quantity_value(graph, value, property_uri)
                    graph.add((instance_ref, property_ref, bnode))
                except (ValueError, TypeError) as exc:
                    logger.debug(
                        f"Skipping invalid bounds QV for {property_uri}: {exc}"
                    )
            elif self._is_measurement_dict(value):
                # Measurement property -> create qudt:QuantityValue blank node.
                # Skip (don't add the property at all) if the widget is in its
                # default / empty state — a missing property is valid SHACL;
                # a bare BNode with only rdf:type qudt:QuantityValue is not.
                try:
                    bnode = self._create_quantity_value(graph, value, property_uri)
                    graph.add((instance_ref, property_ref, bnode))
                except (ValueError, TypeError) as exc:
                    logger.debug(
                        f"Skipping incomplete QuantityValue for {property_uri}: {exc}"
                    )
            else:
                # Single-valued property
                rdf_value = self._convert_to_rdf_value(value)
                graph.add((instance_ref, property_ref, rdf_value))

        logger.debug(f"Created instance {instance_id} of type {class_uri}")
        return instance_ref

    def create_instances_batch(self,
                              instances: list,
                              output_graph: Optional[Graph] = None) -> Graph:
        """
        Create multiple RDF instances in a single graph.

        Args:
            instances: List of (form_data, class_uri, instance_id) tuples
            output_graph: Optional existing graph to add to (creates new if None)

        Returns:
            Combined RDF graph with all instances
        """
        if output_graph is None:
            graph = Graph()
            self._setup_namespaces(graph)
        else:
            graph = output_graph

        # Create each instance
        for form_data, class_uri, instance_id in instances:
            self.create_single_instance(graph, form_data, class_uri, instance_id)

        logger.info(f"Created batch of {len(instances)} instances")
        return graph

    def write_multi_instance_file(self,
                                 instances: list,
                                 output_path: Path,
                                 skip_validation: bool = False) -> Tuple[Optional[str], ValidationResult]:
        """
        Write multiple instances to a single TTL file with validation.

        Args:
            instances: List of (form_data, class_uri, instance_id) tuples
            output_path: Path to output TTL file
            skip_validation: Skip SHACL validation if True

        Returns:
            Tuple of (saved_file_path or None if blocked, ValidationResult)
        """
        try:
            # Create batch graph
            graph = self.create_instances_batch(instances)

            # Validate RDF graph with SHACL (after unit conversion, before save)
            validation_result = self._validate_instance_graph(graph, skip_validation)

            # Check validation result - return immediately if blocking violations exist
            if validation_result.has_blocking_issues():
                logger.warning(
                    f"Batch validation failed with {len(validation_result.violations)} violation(s). "
                    f"Save blocked."
                )
                return None, validation_result

            # Ensure output directory exists
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Serialize to TTL
            self._save_graph(graph, output_path)

            logger.info(f"Batch of {len(instances)} instances written to {output_path}")
            return str(output_path), validation_result

        except Exception as e:
            logger.error(f"Failed to write multi-instance file to {output_path}: {e}", exc_info=True)
            raise

    def update_instance(self,
                       instance_uri: str,
                       updates: Dict[str, Any],
                       ttl_file: Path,
                       skip_validation: bool = False) -> Tuple[Optional[str], ValidationResult]:
        """
        Update existing instance by loading TTL, modifying, and re-saving.

        Args:
            instance_uri: URI of instance to update
            updates: Dictionary of property_uri -> new_value
            ttl_file: Path to existing TTL file
            skip_validation: If True, skip SHACL validation

        Returns:
            Tuple of (saved_file_path or None if blocked, ValidationResult)
        """
        try:
            # Load existing graph
            graph = Graph()
            graph.parse(ttl_file, format='turtle')
            self._setup_namespaces(graph)

            instance_ref = self._resolve_uri(instance_uri)

            # Update each property
            for property_uri, new_value in updates.items():
                property_ref = self._resolve_uri(property_uri)

                # Remove old triples (including QuantityValue BNode sub-triples)
                for _, _, old_obj in list(graph.triples((instance_ref, property_ref, None))):
                    if isinstance(old_obj, BNode):
                        # Remove all triples where BNode is the subject
                        graph.remove((old_obj, None, None))
                graph.remove((instance_ref, property_ref, None))

                # Add new value(s)
                if new_value is not None and new_value != "":
                    # Handle multi-valued properties (lists from multi-select widgets)
                    if isinstance(new_value, list):
                        for item in new_value:
                            if item is None or item == "":
                                continue
                            if self._is_quality_measurement_dict(item):
                                bnode = self._create_quality_measurement(graph, item)
                                graph.add((instance_ref, property_ref, bnode))
                            elif self._is_quality_annotation_dict(item):
                                bnode = self._create_quality_certificate(graph, item)
                                graph.add((instance_ref, property_ref, bnode))
                            elif self._is_measurement_dict(item):
                                try:
                                    bnode = self._create_quantity_value(graph, item, property_uri)
                                    graph.add((instance_ref, property_ref, bnode))
                                except (ValueError, TypeError) as exc:
                                    logger.debug(f"Skipping incomplete QuantityValue in list for {property_uri}: {exc}")
                            else:
                                rdf_value = self._convert_to_rdf_value(item)
                                graph.add((instance_ref, property_ref, rdf_value))
                        logger.debug(f"Updated with {len(new_value)} values for multi-valued property {property_uri}")
                    elif self._is_bounds_dict(new_value):
                        # Bounds property -> create bare BNode with lowerBound/upperBound.
                        try:
                            bnode = self._create_bounds_quantity_value(graph, new_value, property_uri)
                            graph.add((instance_ref, property_ref, bnode))
                        except (ValueError, TypeError) as exc:
                            logger.debug(
                                f"Skipping invalid bounds QV for {property_uri}: {exc}"
                            )
                    elif self._is_measurement_dict(new_value):
                        # Measurement property -> create QuantityValue BNode.
                        # Skip if value is incomplete (same guard as create_single_instance).
                        try:
                            bnode = self._create_quantity_value(graph, new_value, property_uri)
                            graph.add((instance_ref, property_ref, bnode))
                        except (ValueError, TypeError) as exc:
                            logger.debug(
                                f"Skipping incomplete QuantityValue for {property_uri}: {exc}"
                            )
                    else:
                        # Single-valued property
                        rdf_value = self._convert_to_rdf_value(new_value)
                        graph.add((instance_ref, property_ref, rdf_value))

            # Validate updated graph with SHACL
            validation_result = self._validate_instance_graph(graph, skip_validation)

            # Check validation result - return immediately if blocking violations exist
            if validation_result.has_blocking_issues():
                logger.warning(f"Validation failed with {len(validation_result.violations)} violation(s). Update blocked.")
                return None, validation_result

            # Save updated graph
            self._save_graph(graph, ttl_file)

            logger.info(f"Instance {instance_uri} updated in {ttl_file}")
            return str(ttl_file), validation_result

        except Exception as e:
            logger.error(f"Failed to update instance {instance_uri}: {e}", exc_info=True)
            raise
