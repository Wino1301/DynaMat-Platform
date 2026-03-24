"""Converts GUI form data to TTL files with automatic unit conversion and SHACL validation.

All RDF plumbing (URI resolution, value conversion, BNode creation,
serialization) is delegated to ``rdf_core``.  This module provides the
workflow layer: build graph → validate → save.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple

from rdflib import Graph, URIRef, Literal, BNode
from rdflib.namespace import RDF

from . import rdf_core
from ..core.form_validator import SHACLValidator, ValidationResult

logger = logging.getLogger(__name__)


class InstanceWriter:
    """Writes GUI form data to TTL files with SHACL validation.

    Thin workflow layer on top of :mod:`rdf_core`.
    """

    def __init__(self, ontology_manager, qudt_manager=None):
        self.ontology = ontology_manager
        self.qudt = qudt_manager
        self.ns_manager = getattr(ontology_manager, 'namespace_manager', None)
        self.validator = SHACLValidator(ontology_manager)
        logger.info("InstanceWriter initialized")

    # ── Private helpers delegating to rdf_core ────────────────

    def _setup_namespaces(self, graph: Graph):
        rdf_core.setup_namespaces(graph, self.ns_manager)

    def _create_instance_uri(self, instance_id: str) -> str:
        return rdf_core.create_instance_uri(instance_id, self.ns_manager)

    def _resolve_uri(self, uri_string: str) -> URIRef:
        return rdf_core.resolve_uri(uri_string, self.ns_manager)

    def _convert_to_rdf_value(self, value: Any) -> Union[URIRef, Literal]:
        return rdf_core.convert_to_rdf_value(value, self.ns_manager)

    def _is_bounds_dict(self, value):
        return rdf_core.is_bounds_dict(value)

    def _is_measurement_dict(self, value):
        return rdf_core.is_measurement_dict(value)

    def _is_quality_measurement_dict(self, value):
        return rdf_core.is_quality_measurement_dict(value)

    def _is_quality_annotation_dict(self, value):
        return rdf_core.is_quality_annotation_dict(value)

    def _create_quantity_value(self, graph, value_dict, property_uri=None):
        return rdf_core.create_quantity_value(
            graph, value_dict, property_uri,
            self._ont_graph, self.ns_manager)

    def _create_bounds_quantity_value(self, graph, value_dict, property_uri=None):
        return rdf_core.create_bounds_quantity_value(
            graph, value_dict, property_uri,
            self._ont_graph, self.ns_manager)

    def _create_quality_measurement(self, graph, value_dict):
        return rdf_core.create_quality_measurement(graph, value_dict, self.ns_manager)

    def _create_quality_certificate(self, graph, value_dict):
        return rdf_core.create_quality_certificate(graph, value_dict, self.ns_manager)

    def _get_quantity_kind_for_property(self, property_uri):
        if self._ont_graph is None:
            return None
        return rdf_core.get_quantity_kind_for_property(
            property_uri, self._ont_graph, self.ns_manager)

    def _save_graph(self, graph, output_path):
        rdf_core.save_graph(graph, output_path)

    def _build_validation_graph(self, data_graph):
        return rdf_core.build_validation_graph(data_graph, self._ont_graph)

    @property
    def _ont_graph(self) -> Optional[Graph]:
        return getattr(self.ontology, 'graph', None)

    # ── Validation ────────────────────────────────────────────

    def _validate_instance_graph(self, graph: Graph,
                                  skip_validation: bool = False) -> ValidationResult:
        """Validate RDF instance graph with SHACL shapes."""
        if skip_validation:
            logger.debug("SHACL validation skipped")
            return ValidationResult(conforms=True, raw_report="Validation skipped")

        validation_graph = self._build_validation_graph(graph)

        logger.info("Running SHACL validation on instance graph...")
        result = self.validator.validate(validation_graph)

        if result.conforms:
            logger.info("SHACL validation passed")
        else:
            logger.warning(f"SHACL validation found issues: {result.get_summary()}")

        return result

    # ── Instance building ─────────────────────────────────────

    def create_single_instance(self,
                               graph: Graph,
                               form_data: Dict[str, Any],
                               class_uri: str,
                               instance_id: str) -> URIRef:
        """Add a single RDF instance to an existing graph.

        Args:
            graph: RDF graph to add instance to.
            form_data: Property dict (property_uri → value).
            class_uri: RDF class URI (e.g. ``"dyn:PulseWindow"``).
            instance_id: Instance identifier.

        Returns:
            URIRef of the created instance.
        """
        instance_uri = rdf_core.create_instance_uri(instance_id, self.ns_manager)
        instance_ref = URIRef(instance_uri)

        class_ref = rdf_core.resolve_uri(class_uri, self.ns_manager)
        graph.add((instance_ref, RDF.type, class_ref))

        ont_graph = self._ont_graph
        for property_uri, value in form_data.items():
            rdf_core.add_value_to_graph(
                graph, instance_ref, property_uri, value,
                ont_graph, self.ns_manager)

        logger.debug(f"Created instance {instance_id} of type {class_uri}")
        return instance_ref

    def create_instances_batch(self,
                               instances: list,
                               output_graph: Optional[Graph] = None) -> Graph:
        """Create multiple RDF instances in a single graph.

        Args:
            instances: List of ``(form_data, class_uri, instance_id)`` tuples.
            output_graph: Optional existing graph to add to.

        Returns:
            Combined RDF graph with all instances.
        """
        if output_graph is None:
            graph = Graph()
            rdf_core.setup_namespaces(graph, self.ns_manager)
        else:
            graph = output_graph

        for form_data, class_uri, instance_id in instances:
            self.create_single_instance(graph, form_data, class_uri, instance_id)

        logger.info(f"Created batch of {len(instances)} instances")
        return graph

    # ── Workflow: write / update ──────────────────────────────

    def write_instance(self,
                       form_data: Dict[str, Any],
                       class_uri: str,
                       instance_id: str,
                       output_path: Path,
                       additional_triples: list = None,
                       skip_validation: bool = False) -> Tuple[Optional[str], ValidationResult]:
        """Write form data to a TTL file with SHACL validation.

        Returns:
            Tuple of ``(saved_file_path or None, ValidationResult)``.
        """
        try:
            graph = Graph()
            rdf_core.setup_namespaces(graph, self.ns_manager)

            self.create_single_instance(graph, form_data, class_uri, instance_id)

            if additional_triples:
                for subject, predicate, obj in additional_triples:
                    graph.add((subject, predicate, obj))

            validation_result = self._validate_instance_graph(graph, skip_validation)
            if validation_result.has_blocking_issues():
                logger.warning(
                    f"Validation failed with {len(validation_result.violations)} "
                    f"violation(s). Save blocked.")
                return None, validation_result

            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            rdf_core.save_graph(graph, output_path)

            logger.info(f"Instance {instance_id} written to {output_path}")
            return str(output_path), validation_result

        except Exception as e:
            logger.error(f"Failed to write instance {instance_id}: {e}", exc_info=True)
            raise

    def write_multi_instance_file(self,
                                  instances: list,
                                  output_path: Path,
                                  skip_validation: bool = False) -> Tuple[Optional[str], ValidationResult]:
        """Write multiple instances to a single TTL file with validation.

        Returns:
            Tuple of ``(saved_file_path or None, ValidationResult)``.
        """
        try:
            graph = self.create_instances_batch(instances)

            validation_result = self._validate_instance_graph(graph, skip_validation)
            if validation_result.has_blocking_issues():
                logger.warning(
                    f"Batch validation failed with "
                    f"{len(validation_result.violations)} violation(s). Save blocked.")
                return None, validation_result

            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            rdf_core.save_graph(graph, output_path)

            logger.info(f"Batch of {len(instances)} instances written to {output_path}")
            return str(output_path), validation_result

        except Exception as e:
            logger.error(f"Failed to write multi-instance file: {e}", exc_info=True)
            raise

    def update_instance(self,
                        instance_uri: str,
                        updates: Dict[str, Any],
                        ttl_file: Path,
                        skip_validation: bool = False) -> Tuple[Optional[str], ValidationResult]:
        """Update existing instance by loading TTL, modifying, and re-saving.

        Returns:
            Tuple of ``(saved_file_path or None, ValidationResult)``.
        """
        try:
            graph = Graph()
            graph.parse(ttl_file, format='turtle')
            rdf_core.setup_namespaces(graph, self.ns_manager)

            instance_ref = rdf_core.resolve_uri(instance_uri, self.ns_manager)
            ont_graph = self._ont_graph

            for property_uri, new_value in updates.items():
                property_ref = rdf_core.resolve_uri(property_uri, self.ns_manager)

                # Remove old triples (including BNode sub-triples)
                for _, _, old_obj in list(graph.triples((instance_ref, property_ref, None))):
                    if isinstance(old_obj, BNode):
                        graph.remove((old_obj, None, None))
                graph.remove((instance_ref, property_ref, None))

                # Add new value via unified dispatch
                rdf_core.add_value_to_graph(
                    graph, instance_ref, property_uri, new_value,
                    ont_graph, self.ns_manager)

            validation_result = self._validate_instance_graph(graph, skip_validation)
            if validation_result.has_blocking_issues():
                logger.warning(
                    f"Validation failed with {len(validation_result.violations)} "
                    f"violation(s). Update blocked.")
                return None, validation_result

            rdf_core.save_graph(graph, ttl_file)

            logger.info(f"Instance {instance_uri} updated in {ttl_file}")
            return str(ttl_file), validation_result

        except Exception as e:
            logger.error(f"Failed to update instance {instance_uri}: {e}", exc_info=True)
            raise
