"""Writes class individuals (User, Material, Equipment, etc.) to TTL files.

All RDF plumbing (URI resolution, value conversion, BNode creation) is
delegated to ``rdf_core``.  This module handles append-mode file
management for NamedIndividuals.
"""

import logging
from pathlib import Path
from typing import Dict, Any

from rdflib import Graph, URIRef, BNode
from rdflib.namespace import RDF, OWL

from . import rdf_core
from ...ontology import OntologyManager

logger = logging.getLogger(__name__)


class IndividualWriter:
    """Writes NamedIndividuals to TTL files in append mode.

    Unlike InstanceWriter (which overwrites), this appends to existing files.
    """

    def __init__(self, ontology_manager: OntologyManager):
        self.ontology_manager = ontology_manager
        self.ns_manager = getattr(ontology_manager, 'namespace_manager', None)

    # ── Backward-compatible thin wrappers ─────────────────────

    def _bind_namespaces(self, graph: Graph):
        rdf_core.setup_namespaces(graph, self.ns_manager)

    def _uri_to_ref(self, uri: str) -> URIRef:
        return rdf_core.resolve_uri(uri, self.ns_manager)

    def _add_property_triple(self, graph, subject, prop_uri, value):
        ont_graph = getattr(self.ontology_manager, 'graph', None)
        rdf_core.add_value_to_graph(
            graph, subject, prop_uri, value, ont_graph, self.ns_manager)

    def _create_quantity_value(self, graph, value_dict, prop_uri=None):
        ont_graph = getattr(self.ontology_manager, 'graph', None)
        return rdf_core.create_quantity_value(
            graph, value_dict, prop_uri, ont_graph, self.ns_manager)

    # ── Workflow methods ──────────────────────────────────────

    def write_individual(
        self,
        class_uri: str,
        individual_uri: str,
        form_data: Dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Write individual to TTL file (append mode).

        Args:
            class_uri: Class URI (e.g. ``"dyn:User"``, ``"dyn:Material"``).
            individual_uri: URI for the individual.
            form_data: Dictionary of property values from form.
            output_path: Path to output file.

        Returns:
            Path to saved file.

        Raises:
            ValueError: If individual already exists in file.
        """
        try:
            logger.info(f"Writing individual {individual_uri} to {output_path}")

            new_graph = Graph()
            rdf_core.setup_namespaces(new_graph, self.ns_manager)

            individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)
            class_ref = rdf_core.resolve_uri(class_uri, self.ns_manager)

            new_graph.add((individual_ref, RDF.type, OWL.NamedIndividual))
            new_graph.add((individual_ref, RDF.type, class_ref))

            ont_graph = getattr(self.ontology_manager, 'graph', None)
            for prop_uri, value in form_data.items():
                if value is None or value == "":
                    continue
                try:
                    rdf_core.add_value_to_graph(
                        new_graph, individual_ref, prop_uri, value,
                        ont_graph, self.ns_manager)
                except Exception as e:
                    logger.warning(f"Failed to add property {prop_uri}: {e}")

            # Load existing file if it exists
            existing_graph = Graph()
            if output_path.exists():
                existing_graph.parse(output_path, format='turtle')
                if (individual_ref, RDF.type, OWL.NamedIndividual) in existing_graph:
                    raise ValueError(
                        f"Individual {individual_uri} already exists in "
                        f"{output_path}. Use a different name or edit the "
                        f"existing individual.")

            # Merge graphs
            for triple in new_graph:
                existing_graph.add(triple)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            existing_graph.serialize(output_path, format='turtle')

            logger.info(f"Successfully wrote individual to {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Failed to write individual: {e}", exc_info=True)
            raise

    def update_individual(
        self,
        individual_uri: str,
        form_data: Dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Update an existing individual by replacing its property triples.

        Returns:
            Path to saved file.
        """
        try:
            logger.info(f"Updating individual {individual_uri}")

            if not output_path.exists():
                raise FileNotFoundError(f"File not found: {output_path}")

            graph = Graph()
            graph.parse(output_path, format='turtle')

            individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)

            # Remove non-type triples (keep rdf:type)
            for s, p, o in list(graph.triples((individual_ref, None, None))):
                if p != RDF.type:
                    if isinstance(o, BNode):
                        _remove_bnode_tree(graph, o)
                    graph.remove((s, p, o))

            # Add new properties
            ont_graph = getattr(self.ontology_manager, 'graph', None)
            for prop_uri, value in form_data.items():
                if value is None or value == "":
                    continue
                try:
                    rdf_core.add_value_to_graph(
                        graph, individual_ref, prop_uri, value,
                        ont_graph, self.ns_manager)
                except Exception as e:
                    logger.warning(f"Failed to add property {prop_uri}: {e}")

            graph.serialize(output_path, format='turtle')

            logger.info(f"Successfully updated individual {individual_uri}")
            return output_path

        except Exception as e:
            logger.error(f"Failed to update individual: {e}", exc_info=True)
            raise

    def delete_individual(
        self,
        individual_uri: str,
        output_path: Path,
    ) -> bool:
        """Delete an individual from the TTL file.

        Returns:
            True if deleted, False if individual not found.
        """
        try:
            logger.info(f"Deleting individual {individual_uri}")

            if not output_path.exists():
                raise FileNotFoundError(f"File not found: {output_path}")

            graph = Graph()
            graph.parse(output_path, format='turtle')

            individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)

            triples_to_remove = list(graph.triples((individual_ref, None, None)))
            if not triples_to_remove:
                logger.warning(f"Individual {individual_uri} not found in file")
                return False

            for s, p, o in triples_to_remove:
                if isinstance(o, BNode):
                    _remove_bnode_tree(graph, o)
                graph.remove((s, p, o))

            graph.serialize(output_path, format='turtle')

            logger.info(f"Successfully deleted individual {individual_uri}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete individual: {e}", exc_info=True)
            raise


def _remove_bnode_tree(graph: Graph, bnode: BNode) -> None:
    """Recursively remove all triples where *bnode* is the subject."""
    for _, _, obj in list(graph.triples((bnode, None, None))):
        if isinstance(obj, BNode):
            _remove_bnode_tree(graph, obj)
    graph.remove((bnode, None, None))
