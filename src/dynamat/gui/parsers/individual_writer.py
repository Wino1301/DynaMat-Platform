"""
Persist reusable catalog individuals to TTL in append mode.

Role
----
Thin workflow layer for writing :class:`owl:NamedIndividual` entries
to the shared catalog TTL files under ``user_data/individuals/``
(:data:`Config.USER_INDIVIDUALS_DIR`).  Lab-curated catalog data
(users, materials, strain gauges, …) lives in the per-user data
directory; ``src/dynamat/ontology/class_individuals/`` retains only
system-fixture individuals referenced by code paths (data series,
pulse detection, metrics, JC calibration, …).

Unlike the specimen / test flow — which writes one instance per file
through :class:`~dynamat.gui.parsers.instance_writer.InstanceWriter` —
catalog files accumulate many individuals of the same class and must
be appended, updated, or deleted in place.  Alongside the
file-mutating methods this writer exposes three pure helpers that the
:class:`~dynamat.gui.widgets.forms.individual_manager.IndividualManagerWidget`
relies on directly: :meth:`build_individual_graph` (TTL preview +
SHACL candidate construction), :meth:`validate_individual_graph`
(thin :func:`rdf_core.validate_graph` wrapper), and
:meth:`read_individual_data` (load-existing flow; walks the in-memory
ontology graph rather than the per-specimen file index).  Every RDF
primitive is delegated to :mod:`dynamat.gui.parsers.rdf_core`.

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
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from rdflib import Graph, BNode, Literal, URIRef
from rdflib.namespace import RDF, OWL

from rdflib.namespace import Namespace

# QUDT + PROV + DC Terms namespaces — bound here for the QV BNode reader.
# Local binding avoids importing from rdflib.namespace where these aren't
# pre-defined.  ``_DC`` is DCMI Terms (``http://purl.org/dc/terms/``),
# matching the platform's `dc` prefix binding and the @prefix dc: line at
# the top of every catalog TTL — NOT rdflib's `DC` import which resolves
# to the legacy DC Elements 1.1 namespace.
_QUDT = Namespace("http://qudt.org/schema/qudt/")
_PROV = Namespace("http://www.w3.org/ns/prov#")
_DC = Namespace("http://purl.org/dc/terms/")

from . import rdf_core
from ...ontology import OntologyManager

logger = logging.getLogger(__name__)


class IndividualWriter:
    """
    Build, validate, read, append, update, or delete ``owl:NamedIndividual``
    rows in catalog TTL files.

    Workflow orchestrator on top of :mod:`dynamat.gui.parsers.rdf_core`.
    Each file-mutating method parses the target file, mutates the graph
    via :func:`rdf_core.add_value_to_graph` /
    :func:`rdf_core.remove_bnode_tree`, and re-serialises through
    :func:`rdf_core.save_graph` for consistent ``xsd:double`` typing on
    numeric literals.

    The pure-helper trio — :meth:`build_individual_graph`,
    :meth:`validate_individual_graph`, and :meth:`read_individual_data`
    — is shared with the
    :class:`~dynamat.gui.widgets.forms.individual_manager.IndividualManagerWidget`
    so the TTL preview, SHACL pre-save check, and load-existing flow
    all use the same code paths as the eventual disk write.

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

    # ── Validation ────────────────────────────────────────────

    def validate_individual_graph(self, graph: Graph, *, skip_validation: bool = False):
        """
        Run SHACL validation against a candidate individual graph.

        Thin wrapper around :func:`rdf_core.validate_graph` matching the
        pattern in :class:`InstanceWriter`.  Consumers should check
        :meth:`ValidationResult.has_blocking_issues` to decide whether
        to proceed with the write.

        Parameters
        ----------
        graph : rdflib.Graph
            Candidate graph, typically built by
            :meth:`build_individual_graph`.
        skip_validation : bool, optional
            When ``True``, returns a conforming stub without invoking
            pyshacl.  Used by ad-hoc preview / migration flows.

        Returns
        -------
        ValidationResult
            Severity-bucketed outcome with ``violations``, ``warnings``,
            ``infos``, and ``raw_report``.
        """
        return rdf_core.validate_graph(
            graph, self.ontology_manager, skip_validation=skip_validation,
        )

    # ── Graph builder (shared seam) ───────────────────────────

    def build_individual_graph(
        self,
        class_uri: str,
        individual_uri: str,
        form_data: dict[str, Any],
    ) -> Graph:
        """
        Build an in-memory graph for one catalog individual.

        Pure helper with no I/O and no validation.  Shared by
        :meth:`write_individual`, :meth:`update_individual`, and the
        :class:`~dynamat.gui.widgets.forms.individual_manager.IndividualManagerWidget`
        TTL preview button so that what the user previews is byte-for-byte
        what gets written.

        Parameters
        ----------
        class_uri : str
            Prefixed or full class URI.
        individual_uri : str
            Prefixed or full URI for the individual to build.
        form_data : dict
            Property URI → value mapping.  Blank values (``None`` or
            empty string) are skipped per append-mode convention.

        Returns
        -------
        rdflib.Graph
            Graph containing ``rdf:type`` triples and all non-blank
            property values, with namespace bindings applied via
            :func:`rdf_core.setup_namespaces`.
        """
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

        return new_graph

    def read_individual_data(self, individual_uri: str) -> dict[str, Any]:
        """
        Read every property of *individual_uri* from the loaded ontology graph.

        Used by the load-existing flow in the
        :class:`~dynamat.gui.widgets.forms.individual_manager.IndividualManagerWidget`
        to populate the form with an existing catalog entry's values.
        Walks the in-memory ``ontology_manager.graph`` directly rather
        than going through
        :meth:`~dynamat.ontology.query.instance_query_builder.InstanceQueryBuilder.load_full_instance_data`,
        which is keyed on the per-specimen file index and does not see
        catalog individuals under ``user_data/individuals/``.

        Parameters
        ----------
        individual_uri : str
            Prefixed or full URI of the catalog individual to read.

        Returns
        -------
        dict
            Property URI → Python value.  Literals are converted via
            :meth:`rdflib.Literal.toPython`; URI references are returned
            as strings.  ``qudt:QuantityValue`` BNodes are unpacked
            into the ``QuantityValueDict`` shape consumed by
            :class:`QuantityValueWidget` — keys ``value``, ``unit``,
            ``quantity_kind``, optional ``uncertainty``, ``source``,
            ``activity``, tagged ``'pattern': 'quantity_value'``.
            ``rdf:type`` triples are omitted (the form doesn't edit
            them).  Repeated predicates (multi-valued object properties
            such as ``dyn:hasManufacturingMethod`` on Specimen, or
            ``dyn:hasManufacturer``) are collected into lists;
            arity-1 predicates are unwrapped to scalars to preserve
            the historical shape consumed by form widgets.  The
            writer's :func:`rdf_core.add_value_to_graph` accepts both
            shapes.  Bounds BNodes and other non-QV blank-node shapes
            are not yet supported on catalog individuals.
        """
        individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)
        graph = self.ontology_manager.graph
        raw: dict[str, list[Any]] = defaultdict(list)

        for pred, obj in graph.predicate_objects(individual_ref):
            if pred == RDF.type:
                continue
            pred_str = str(pred)
            if isinstance(obj, Literal):
                raw[pred_str].append(obj.toPython())
            elif isinstance(obj, URIRef):
                raw[pred_str].append(str(obj))
            elif isinstance(obj, BNode) and (obj, RDF.type, _QUDT.QuantityValue) in graph:
                raw[pred_str].append(self._extract_quantity_value(graph, obj))
            elif isinstance(obj, BNode) and (obj, _QUDT.lowerBound, None) in graph:
                raw[pred_str].append(self._extract_bounds(graph, obj))
            # Other BNode shapes not yet emitted by catalog writers.

        return {
            pred: values[0] if len(values) == 1 else values
            for pred, values in raw.items()
        }

    @staticmethod
    def _extract_quantity_value(graph: Graph, bnode: BNode) -> dict[str, Any]:
        """Return a ``QuantityValueDict`` from a ``qudt:QuantityValue`` BNode.

        Mirrors :meth:`InstanceQueryBuilder._extract_quantity_value` so the
        widget consumes the same dict shape regardless of whether the
        individual was loaded through the specimen index or the catalog
        editor's direct-graph reader.  Reads ``qudt:numericValue``,
        ``qudt:unit``, ``qudt:hasQuantityKind``, ``qudt:standardUncertainty``,
        ``dc:source``, and ``prov:wasGeneratedBy``.
        """
        result: dict[str, Any] = {'pattern': 'quantity_value'}
        for obj in graph.objects(bnode, _QUDT.numericValue):
            if isinstance(obj, Literal):
                result['value'] = float(obj.toPython())
                break
        for obj in graph.objects(bnode, _QUDT.unit):
            result['unit'] = str(obj)
            result['reference_unit'] = str(obj)
            break
        for obj in graph.objects(bnode, _QUDT.hasQuantityKind):
            result['quantity_kind'] = str(obj)
            break
        for obj in graph.objects(bnode, _QUDT.standardUncertainty):
            if isinstance(obj, Literal):
                result['uncertainty'] = float(obj.toPython())
            break
        for obj in graph.objects(bnode, _DC.source):
            result['source'] = str(obj)
            break
        for obj in graph.objects(bnode, _PROV.wasGeneratedBy):
            result['activity'] = str(obj)
            break
        # Catalog-class provenance fields (Material, StrainGauge, future
        # PhaseDescriptor).  Absent triples leave the corresponding keys
        # out of the dict — symmetric with the writer's optional emit.
        for obj in graph.objects(bnode, _DC.bibliographicCitation):
            if isinstance(obj, Literal):
                result['citation'] = str(obj)
            break
        for obj in graph.objects(bnode, _DC.contributor):
            result['contributor'] = str(obj)
            break
        for obj in graph.objects(bnode, _DC.created):
            if isinstance(obj, Literal):
                result['created'] = obj.toPython()
            else:
                result['created'] = str(obj)
            break
        return result

    @staticmethod
    def _extract_bounds(graph: Graph, bnode: BNode) -> dict[str, Any]:
        """Return a bounds dict from a ``qudt:lowerBound``/``upperBound`` BNode.

        Inverse of :func:`rdf_core.create_bounds_quantity_value`.  The keys
        (``lower_bound``, ``upper_bound``, optional ``unit`` /
        ``quantity_kind``) are exactly what the writer's
        :func:`rdf_core.add_value_to_graph` ``is_bounds_dict`` branch
        consumes, so a :class:`dyn:JCParameterBounds` card round-trips
        load → edit → save without reshaping.  Tagged ``'pattern': 'bounds'``
        for widget-dispatch parity with the ``'quantity_value'`` pattern.
        Unit / quantity-kind are absent for dimensionless corridors
        (``hasHardeningExponent`` and the C / m coefficients).
        """
        result: dict[str, Any] = {'pattern': 'bounds'}
        for obj in graph.objects(bnode, _QUDT.lowerBound):
            if isinstance(obj, Literal):
                result['lower_bound'] = float(obj.toPython())
            break
        for obj in graph.objects(bnode, _QUDT.upperBound):
            if isinstance(obj, Literal):
                result['upper_bound'] = float(obj.toPython())
            break
        for obj in graph.objects(bnode, _QUDT.unit):
            result['unit'] = str(obj)
            result['reference_unit'] = str(obj)
            break
        for obj in graph.objects(bnode, _QUDT.hasQuantityKind):
            result['quantity_kind'] = str(obj)
            break
        return result

    # ── Workflow methods ──────────────────────────────────────

    def write_individual(
        self,
        class_uri: str,
        individual_uri: str,
        form_data: dict[str, Any],
        output_path: Path,
        *,
        extra_triples: Iterable[tuple] | None = None,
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

            new_graph = self.build_individual_graph(
                class_uri, individual_uri, form_data,
            )
            if extra_triples:
                for triple in extra_triples:
                    new_graph.add(triple)
            individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)

            existing_graph = Graph()
            # Bind the platform's canonical prefixes onto the output graph
            # so freshly-created files serialise with dyn:/qudt:/rdfs:
            # rather than rdflib's ns1:/ns2: fallbacks.  Parsing an
            # existing file populates its embedded prefixes too; this
            # call re-asserts the platform registry on top for
            # consistency across both paths.
            rdf_core.setup_namespaces(existing_graph, self.ns_manager)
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
        *,
        extra_triples: Iterable[tuple] | None = None,
        class_uri: str | None = None,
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
        class_uri : str, optional
            When provided, replaces every non-``owl:NamedIndividual``
            ``rdf:type`` triple with one pointing at *class_uri*.  Used
            by the subclass picker so an edit-save can move an
            individual from one concrete subclass to another (e.g.
            ``dyn:Metal`` → ``dyn:AluminiumAlloy``).  When ``None``,
            existing ``rdf:type`` triples are preserved unchanged.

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
            # Re-assert canonical prefixes before parsing so the
            # serialised output stays on dyn:/qudt:/rdfs: even when the
            # source file was historically written with rdflib's
            # ns1:/ns2: fallbacks.
            rdf_core.setup_namespaces(graph, self.ns_manager)
            graph.parse(output_path, format='turtle')

            individual_ref = rdf_core.resolve_uri(individual_uri, self.ns_manager)

            for s, p, o in list(graph.triples((individual_ref, None, None))):
                if p != RDF.type:
                    if isinstance(o, BNode):
                        rdf_core.remove_bnode_tree(graph, o)
                    graph.remove((s, p, o))

            if class_uri is not None:
                # Drop every non-NamedIndividual rdf:type, then re-assert
                # the new concrete class.  owl:NamedIndividual stays as
                # the canonical type marker.
                new_class_ref = rdf_core.resolve_uri(class_uri, self.ns_manager)
                for s, p, o in list(graph.triples((individual_ref, RDF.type, None))):
                    if o != OWL.NamedIndividual:
                        graph.remove((s, p, o))
                graph.add((individual_ref, RDF.type, OWL.NamedIndividual))
                graph.add((individual_ref, RDF.type, new_class_ref))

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

            if extra_triples:
                for triple in extra_triples:
                    graph.add(triple)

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
            # Re-assert canonical prefixes before parsing so the
            # serialised output stays on dyn:/qudt:/rdfs: even when the
            # source file was historically written with rdflib's
            # ns1:/ns2: fallbacks.
            rdf_core.setup_namespaces(graph, self.ns_manager)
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
