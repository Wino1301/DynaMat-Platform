"""
Persist GUI form data to TTL with SHACL validation.

Role
----
Thin workflow orchestrator for writing specimens, SHPB tests, analysis
overlays, and science-trust cards to the user-data TTL store.  Every
concrete RDF operation — namespace binding, URI resolution, scalar
coercion, ``qudt:QuantityValue`` BNode construction, typed-decimal
serialisation, the SHACL save gate — is delegated to
:mod:`dynamat.gui.parsers.rdf_core`.  This module contributes three
pieces of workflow on top of that plumbing: batched instance creation,
SHACL validation gating, and blocking-violation-aware save.

Ontology Terms
--------------
- ``dyn:Specimen``, ``dyn:SHPBCompression``, ``dyn:ScienceTrustCard``,
  ``dyn:AnalysisFile`` — representative classes written through this
  writer; the class URI is supplied by the caller.
- ``qudt:QuantityValue`` — measurement pattern emitted for every
  numeric property via :func:`rdf_core.create_quantity_value`.
- ``sh:Violation``, ``sh:Warning``, ``sh:Info`` — SHACL severities
  surfaced through :class:`ValidationResult.has_blocking_issues`.

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — delegated for every RDF
  primitive.
- :mod:`dynamat.gui.parsers.individual_writer` — append-mode sibling
  for reusable catalog :class:`owl:NamedIndividual` entries.
- :mod:`dynamat.ontology.input_contract` — the SHACL engine behind
  :func:`rdf_core.validate_graph`, which gates every save.
- :mod:`dynamat.ontology.validation` — supplies
  :class:`ValidationResult` (the gate's return type).
- :mod:`dynamat.ontology.query.instance_query_builder` — reader
  counterpart; round-tripping is covered by
  ``TestRoundTripWithQueryBuilder`` in
  ``tests/gui/parsers/test_instance_writer.py``.

Notes
-----
- The writer owns **no caches** of its own.  ``ontology_manager`` is
  the single source of truth for the ontology graph and namespace
  registry; the :attr:`InstanceWriter.ns_manager` / :attr:`ontology`
  attributes are exposed as public shortcuts for callers that need to
  call :mod:`rdf_core` helpers directly (see the SHPB page graphs).
- ``skip_validation=True`` is reserved for reanalysis overlays where
  SHACL would flag pre-existing violations in user data unrelated to
  the current save.
- ``dry_run=True`` (:meth:`write_instance`, :meth:`update_instance`)
  runs the same build and gate and writes nothing; the headless save
  service (:mod:`dynamat.services.specimens`) reports what a save would
  write that way.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rdflib import BNode, Graph, URIRef
from rdflib.namespace import RDF

from . import rdf_core
from ...ontology.validation import ValidationResult

logger = logging.getLogger(__name__)


class InstanceWriter:
    """
    Write specimen / test / analysis instances to TTL with SHACL validation.

    Orchestrates three phases for every save: (1) build an in-memory
    :class:`rdflib.Graph` from form data through
    :func:`rdf_core.add_value_to_graph`; (2) run the SHACL save gate,
    :func:`rdf_core.validate_graph`; (3) serialise with
    :func:`rdf_core.save_graph` only when there are no blocking
    violations.  For multi-page wizards the caller may compose the
    graph incrementally by calling :meth:`create_single_instance`
    repeatedly into a shared graph, then hand the final graph to
    :func:`rdf_core.save_graph` directly.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology instance providing the namespace registry,
        SHACL shapes, and the ontology graph used for QV unit
        normalisation and quantity-kind lookups.

    Attributes
    ----------
    ontology : OntologyManager
        The manager passed at construction; its ``.graph`` is the
        ontology graph used for SHACL type-injection and unit
        normalisation.
    ns_manager : NamespaceManager
        Shortcut to ``ontology_manager.namespace_manager``.  Exposed so
        external callers can forward it to :mod:`rdf_core` helpers.

    See Also
    --------
    IndividualWriter : Append-mode sibling for catalog individuals.
    rdf_core.add_value_to_graph : Unified value dispatch.
    rdf_core.save_graph : Typed-decimal TTL serialiser.
    rdf_core.remove_bnode_tree : Recursive BNode purge used by
        :meth:`update_instance`.
    """

    def __init__(self, ontology_manager):
        self.ontology = ontology_manager
        self.ns_manager = ontology_manager.namespace_manager
        logger.info("InstanceWriter initialized")

    # ── Validation ────────────────────────────────────────────

    def _validate_instance_graph(
        self,
        graph: Graph,
        skip_validation: bool = False,
    ) -> ValidationResult:
        """Run SHACL validation against *graph*; return the result.

        Thin wrapper around :func:`rdf_core.validate_graph`, the shared
        save gate (``InputContract`` engine, scoped to the subjects of
        *graph*).
        """
        return rdf_core.validate_graph(
            graph, self.ontology, skip_validation=skip_validation,
        )

    # ── Instance building ─────────────────────────────────────

    def create_single_instance(
        self,
        graph: Graph,
        form_data: dict[str, Any],
        class_uri: str,
        instance_id: str,
    ) -> URIRef:
        """
        Add one instance to *graph* and return its URIRef.

        Parameters
        ----------
        graph : rdflib.Graph
            Target graph; mutated in place.
        form_data : dict
            Mapping of property URI (prefixed or full) to value.
            Values may be scalars, :class:`QuantityValueDict` dicts,
            bounds dicts, DQV dicts, or lists of any of those.
        class_uri : str
            Prefixed or full class URI (e.g. ``'dyn:PulseWindow'``).
        instance_id : str
            Human identifier; ``-`` and spaces become ``_``.

        Returns
        -------
        rdflib.URIRef
            URI of the created instance.
        """
        instance_ref = rdf_core.create_instance_uri(instance_id, self.ns_manager)

        class_ref = rdf_core.resolve_uri(class_uri, self.ns_manager)
        graph.add((instance_ref, RDF.type, class_ref))

        ont_graph = self.ontology.graph
        for property_uri, value in form_data.items():
            rdf_core.add_value_to_graph(
                graph, instance_ref, property_uri, value,
                ont_graph, self.ns_manager,
            )

        logger.debug(f"Created instance {instance_id} of type {class_uri}")
        return instance_ref

    def create_instances_batch(
        self,
        instances: list[tuple[dict[str, Any], str, str]],
        output_graph: Graph | None = None,
    ) -> Graph:
        """
        Create several instances inside one graph.

        Parameters
        ----------
        instances : list of tuple
            Each entry is ``(form_data, class_uri, instance_id)``.
        output_graph : rdflib.Graph, optional
            Target graph.  When ``None`` a fresh graph is created and
            seeded with the platform namespaces.

        Returns
        -------
        rdflib.Graph
            Graph containing every instance.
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

    def write_instance(
        self,
        form_data: dict[str, Any],
        class_uri: str,
        instance_id: str,
        output_path: Path,
        additional_triples: list[tuple] | None = None,
        skip_validation: bool = False,
        dry_run: bool = False,
    ) -> tuple[str | None, ValidationResult]:
        """
        Build a fresh graph for one instance, validate, and save.

        Parameters
        ----------
        form_data : dict
            Property URI → value mapping.
        class_uri : str
            Prefixed or full class URI.
        instance_id : str
            Human identifier for the instance.
        output_path : pathlib.Path
            Destination TTL file; parent directories are created.
        additional_triples : list of tuple, optional
            Extra ``(subject, predicate, object)`` triples to merge
            into the graph before validation.
        skip_validation : bool, optional
            Bypass SHACL; the save always succeeds.  Default ``False``.
        dry_run : bool, optional
            Build and validate the graph exactly as a save would, then
            stop: nothing is written and no folder is created.  Default
            ``False``.

        Returns
        -------
        tuple
            ``(saved_file_path, ValidationResult)``.  ``saved_file_path``
            is ``None`` when blocking violations aborted the save, and
            always on a dry run.

        Raises
        ------
        Exception
            Any I/O or rdflib error is logged with ``exc_info=True``
            then re-raised.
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
                    f"violation(s). Save blocked."
                )
                return None, validation_result
            if dry_run:
                logger.info(f"Dry run: instance {instance_id} not written")
                return None, validation_result

            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            rdf_core.save_graph(graph, output_path)
            self.ontology.bump_disk_reload_count()

            logger.info(f"Instance {instance_id} written to {output_path}")
            return str(output_path), validation_result

        except Exception as exc:
            logger.error(
                f"Failed to write instance {instance_id}: {exc}", exc_info=True,
            )
            raise

    def write_multi_instance_file(
        self,
        instances: list[tuple[dict[str, Any], str, str]],
        output_path: Path,
        skip_validation: bool = False,
    ) -> tuple[str | None, ValidationResult]:
        """
        Write several instances to a single TTL file with validation.

        Parameters
        ----------
        instances : list of tuple
            Each entry is ``(form_data, class_uri, instance_id)``.
        output_path : pathlib.Path
            Destination TTL file.
        skip_validation : bool, optional
            Bypass SHACL.  Default ``False``.

        Returns
        -------
        tuple
            ``(saved_file_path, ValidationResult)`` with the same
            semantics as :meth:`write_instance`.
        """
        try:
            graph = self.create_instances_batch(instances)

            validation_result = self._validate_instance_graph(graph, skip_validation)
            if validation_result.has_blocking_issues():
                logger.warning(
                    f"Batch validation failed with "
                    f"{len(validation_result.violations)} violation(s). Save blocked."
                )
                return None, validation_result

            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            rdf_core.save_graph(graph, output_path)
            self.ontology.bump_disk_reload_count()

            logger.info(
                f"Batch of {len(instances)} instances written to {output_path}"
            )
            return str(output_path), validation_result

        except Exception as exc:
            logger.error(
                f"Failed to write multi-instance file: {exc}", exc_info=True,
            )
            raise

    def update_instance(
        self,
        instance_uri: str,
        updates: dict[str, Any],
        ttl_file: Path,
        skip_validation: bool = False,
        dry_run: bool = False,
    ) -> tuple[str | None, ValidationResult]:
        """
        Replace property values on an existing instance in *ttl_file*.

        Loads the TTL file, removes each updated property's existing
        objects (recursively purging nested BNodes), adds the new
        values via the unified dispatch, validates, and re-saves.

        Parameters
        ----------
        instance_uri : str
            Prefixed or full URI of the instance to update.
        updates : dict
            Property URI → new value.  An empty / ``None`` value
            clears the property (old triples are removed, nothing is
            added in their place).
        ttl_file : pathlib.Path
            Existing TTL file to load, modify, and overwrite.
        skip_validation : bool, optional
            Bypass SHACL.  Default ``False``.
        dry_run : bool, optional
            Apply the updates to the loaded graph and validate it, but
            leave *ttl_file* untouched.  Default ``False``.

        Returns
        -------
        tuple
            ``(saved_file_path, ValidationResult)`` with the same
            semantics as :meth:`write_instance`.
        """
        try:
            graph = Graph()
            graph.parse(ttl_file, format='turtle')
            rdf_core.setup_namespaces(graph, self.ns_manager)

            instance_ref = rdf_core.resolve_uri(instance_uri, self.ns_manager)
            ont_graph = self.ontology.graph

            for property_uri, new_value in updates.items():
                property_ref = rdf_core.resolve_uri(property_uri, self.ns_manager)

                # Remove old triples, recursively purging nested BNodes so
                # no orphan sub-triples remain (e.g. qudt:QuantityValue
                # BNodes whose own triples would otherwise survive).
                for _, _, old_obj in list(
                    graph.triples((instance_ref, property_ref, None))
                ):
                    if isinstance(old_obj, BNode):
                        rdf_core.remove_bnode_tree(graph, old_obj)
                graph.remove((instance_ref, property_ref, None))

                rdf_core.add_value_to_graph(
                    graph, instance_ref, property_uri, new_value,
                    ont_graph, self.ns_manager,
                )

            validation_result = self._validate_instance_graph(graph, skip_validation)
            if validation_result.has_blocking_issues():
                logger.warning(
                    f"Validation failed with {len(validation_result.violations)} "
                    f"violation(s). Update blocked."
                )
                return None, validation_result
            if dry_run:
                logger.info(f"Dry run: instance {instance_uri} not updated")
                return None, validation_result

            rdf_core.save_graph(graph, ttl_file)
            self.ontology.bump_disk_reload_count()

            logger.info(f"Instance {instance_uri} updated in {ttl_file}")
            return str(ttl_file), validation_result

        except Exception as exc:
            logger.error(
                f"Failed to update instance {instance_uri}: {exc}", exc_info=True,
            )
            raise
