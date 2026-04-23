"""
Persist reusable catalog individuals to TTL in append mode.

Role
----
Thin workflow layer for writing :class:`owl:NamedIndividual` entries
to the shared catalog TTL files under ``user_data/individuals/`` and
``src/dynamat/ontology/class_individuals/``.  Unlike the specimen /
test flow — which writes one instance per file through
:class:`~dynamat.gui.parsers.instance_writer.InstanceWriter` — catalog
files accumulate many individuals of the same class (users, materials,
equipment) and must be appended, updated, or deleted in place.  Every
RDF primitive is delegated to :mod:`dynamat.gui.parsers.rdf_core`.

Ontology Terms
--------------
- ``owl:NamedIndividual`` — canonical type tag added to every entry
  alongside the caller-supplied class URI.
- Catalog classes handled include ``dyn:User``, ``dyn:Material``,
  ``dyn:Equipment`` (plus any other class the GUI exposes through
  :class:`~dynamat.gui.widgets.forms.individual_manager.IndividualManager`);
  the writer is class-agnostic and resolves the URI from *class_uri*.
- ``qudt:QuantityValue`` — emitted for every measurement property via
  :func:`~dynamat.gui.parsers.rdf_core.add_value_to_graph` when form
  data contains a measurement dict.

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — URI resolution, value dispatch,
  BNode builders, typed-decimal serialisation (:func:`rdf_core.save_graph`),
  recursive BNode purge (:func:`rdf_core.remove_bnode_tree`).
- :mod:`dynamat.gui.parsers.instance_writer` — overwrite-mode sibling
  for per-instance specimen / test files.
- :mod:`dynamat.gui.widgets.forms.individual_manager` — sole GUI
  consumer; owns the class-combo + form flow that feeds this writer.

Notes
-----
- Append semantics diverge from :class:`InstanceWriter`: blank form
  fields (``None`` or empty string) are **silently skipped** instead of
  being passed through to :func:`rdf_core.add_value_to_graph`.  Catalog
  rows are hand-curated and partially-filled forms are the norm, so a
  blank field should mean "not set" rather than "property with empty
  literal".
- :meth:`write_individual` refuses to overwrite an existing
  ``owl:NamedIndividual`` in the target file — callers should route
  through :meth:`update_individual` for edits.
- Every write path serialises through :func:`rdf_core.save_graph` so
  numeric literals receive explicit ``xsd:double`` datatypes; direct
  ``Graph.serialize`` would emit bare decimals that downstream SHACL
  shapes treat as ``xsd:decimal``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rdflib import Graph, BNode
from rdflib.namespace import RDF, OWL

from . import rdf_core
from ...ontology import OntologyManager

logger = logging.getLogger(__name__)


class IndividualWriter:
    """
    Append, update, or delete ``owl:NamedIndividual`` rows in catalog TTL files.

    Workflow orchestrator on top of :mod:`dynamat.gui.parsers.rdf_core`.
    Each public method parses the target file, mutates the graph via
    :func:`rdf_core.add_value_to_graph` / :func:`rdf_core.remove_bnode_tree`,
    and re-serialises through :func:`rdf_core.save_graph` for consistent
    ``xsd:double`` typing on numeric literals.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology instance providing the namespace registry and
        the ontology graph used for QV unit normalisation and
        quantity-kind lookups.

    Attributes
    ----------
    ontology_manager : OntologyManager
        The manager passed at construction.
    ns_manager : NamespaceManager
        Shortcut to ``ontology_manager.namespace_manager``; forwarded
        to every :mod:`rdf_core` call.

    See Also
    --------
    InstanceWriter : Overwrite-mode sibling for specimens and tests.
    rdf_core.add_value_to_graph : Unified value dispatch used on writes.
    rdf_core.remove_bnode_tree : Recursive BNode purge used on
        updates / deletes.
    rdf_core.save_graph : Typed-decimal TTL serialiser.
    """

    def __init__(self, ontology_manager: OntologyManager):
        self.ontology_manager = ontology_manager
        self.ns_manager = ontology_manager.namespace_manager

    # ── Workflow methods ──────────────────────────────────────

    def write_individual(
        self,
        class_uri: str,
        individual_uri: str,
        form_data: dict[str, Any],
        output_path: Path,
    ) -> Path:
        """
        Append a new ``owl:NamedIndividual`` to *output_path*.

        Builds an in-memory graph for the new individual, refuses to
        proceed if an entry with the same URI already exists in the
        target file, merges into the existing graph, and re-serialises
        through :func:`rdf_core.save_graph`.

        Parameters
        ----------
        class_uri : str
            Prefixed or full class URI (e.g. ``'dyn:User'``,
            ``'dyn:Material'``).
        individual_uri : str
            URI for the new individual, prefixed or full.
        form_data : dict
            Property URI → value mapping.  Blank values (``None`` or
            empty string) are skipped per the append-mode convention.
        output_path : pathlib.Path
            Destination TTL file; parent directories are created if
            the file does not yet exist.

        Returns
        -------
        pathlib.Path
            The written path (same as *output_path*).

        Raises
        ------
        ValueError
            If *individual_uri* already appears as an
            ``owl:NamedIndividual`` in *output_path*.
        """
        try:
            logger.info(f"Writing individual {individual_uri} to {output_path}")

            new_graph = Graph()
            rdf_core.setup_namespaces(new_graph, self.ns_manager)

            individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)
            class_ref = rdf_core.resolve_uri(class_uri, self.ns_manager)

            new_graph.add((individual_ref, RDF.type, OWL.NamedIndividual))
            new_graph.add((individual_ref, RDF.type, class_ref))

            ont_graph = self.ontology_manager.graph
            for prop_uri, value in form_data.items():
                if value is None or value == "":
                    continue
                try:
                    rdf_core.add_value_to_graph(
                        new_graph, individual_ref, prop_uri, value,
                        ont_graph, self.ns_manager,
                    )
                except Exception as exc:
                    logger.warning(f"Failed to add property {prop_uri}: {exc}")

            existing_graph = Graph()
            if output_path.exists():
                existing_graph.parse(output_path, format='turtle')
                if (individual_ref, RDF.type, OWL.NamedIndividual) in existing_graph:
                    raise ValueError(
                        f"Individual {individual_uri} already exists in "
                        f"{output_path}. Use a different name or edit the "
                        f"existing individual."
                    )

            for triple in new_graph:
                existing_graph.add(triple)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            rdf_core.save_graph(existing_graph, output_path)

            logger.info(f"Successfully wrote individual to {output_path}")
            return output_path

        except Exception as exc:
            logger.error(f"Failed to write individual: {exc}", exc_info=True)
            raise

    def update_individual(
        self,
        individual_uri: str,
        form_data: dict[str, Any],
        output_path: Path,
    ) -> Path:
        """
        Replace every non-type property on an existing individual.

        Removes all triples subject-anchored on *individual_uri* except
        ``rdf:type`` (recursively purging BNodes via
        :func:`rdf_core.remove_bnode_tree`), then re-adds the properties
        from *form_data* and re-serialises through
        :func:`rdf_core.save_graph`.

        Parameters
        ----------
        individual_uri : str
            Prefixed or full URI of the individual to update.
        form_data : dict
            Property URI → new value.  Blank values (``None`` or empty
            string) are skipped — use a sentinel value if a property
            should be explicitly cleared.
        output_path : pathlib.Path
            Existing TTL file to load, mutate, and overwrite.

        Returns
        -------
        pathlib.Path
            The written path (same as *output_path*).

        Raises
        ------
        FileNotFoundError
            If *output_path* does not exist.
        """
        try:
            logger.info(f"Updating individual {individual_uri}")

            if not output_path.exists():
                raise FileNotFoundError(f"File not found: {output_path}")

            graph = Graph()
            graph.parse(output_path, format='turtle')

            individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)

            for s, p, o in list(graph.triples((individual_ref, None, None))):
                if p != RDF.type:
                    if isinstance(o, BNode):
                        rdf_core.remove_bnode_tree(graph, o)
                    graph.remove((s, p, o))

            ont_graph = self.ontology_manager.graph
            for prop_uri, value in form_data.items():
                if value is None or value == "":
                    continue
                try:
                    rdf_core.add_value_to_graph(
                        graph, individual_ref, prop_uri, value,
                        ont_graph, self.ns_manager,
                    )
                except Exception as exc:
                    logger.warning(f"Failed to add property {prop_uri}: {exc}")

            rdf_core.save_graph(graph, output_path)

            logger.info(f"Successfully updated individual {individual_uri}")
            return output_path

        except Exception as exc:
            logger.error(f"Failed to update individual: {exc}", exc_info=True)
            raise

    def delete_individual(
        self,
        individual_uri: str,
        output_path: Path,
    ) -> bool:
        """
        Remove an individual (and its nested BNodes) from *output_path*.

        Parameters
        ----------
        individual_uri : str
            Prefixed or full URI of the individual to delete.
        output_path : pathlib.Path
            TTL file to load, mutate, and overwrite.

        Returns
        -------
        bool
            ``True`` if the individual was found and removed;
            ``False`` if no triples subject-anchored on
            *individual_uri* were present (no write performed).

        Raises
        ------
        FileNotFoundError
            If *output_path* does not exist — distinct from returning
            ``False``, which signals a present-file / absent-individual
            case.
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
                    rdf_core.remove_bnode_tree(graph, o)
                graph.remove((s, p, o))

            rdf_core.save_graph(graph, output_path)

            logger.info(f"Successfully deleted individual {individual_uri}")
            return True

        except Exception as exc:
            logger.error(f"Failed to delete individual: {exc}", exc_info=True)
            raise
