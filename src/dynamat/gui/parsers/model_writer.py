"""
Write :class:`dyn:SpecimenModel` instance TTLs — manufacturing and FEA.

Role
----
Two writer classes:

- :class:`ManufacturingModelWriter` — runs a generation pipeline using
  a user-provided runtime config, persists the artifacts (k-file /
  stl / npz), and writes a TTL bundle (Instance + Activity +
  Artifact) at ``batches/{BatchID}/{BatchID}_model_{XXX}.ttl``.

- :class:`FEAModelWriter` — reads a Specimen's measured geometry
  (``dyn:hasOriginalLength`` / ``Width`` / ``Height`` +
  ``dyn:hasShape``) from the ontology, builds a runtime config from
  it + the design + an optional porosity override (or batch-observed
  porosity), runs the pipeline, and writes the same instance+activity+
  artifact bundle at ``specimens/{SpecimenID}/{SpecimenID}_model_{XXX}.ttl``.

Both writers share the TTL-bundle assembly logic (`_write_model_bundle`)
and the artifact / instance / activity URI minting helpers; only the
pre-generation step differs (manufacturing reads user input;
FEA derives from specimen + batch).

Ontology Terms
--------------
- :class:`dyn:LatticeManufacturingInstance`,
  :class:`dyn:LatticeFEAInstance`,
  :class:`dyn:MonolithicManufacturingInstance`,
  :class:`dyn:MonolithicFEAInstance` — written classes
- :class:`dyn:LatticeGenerationActivity` — wraps each run with PROV
  predicates (``prov:used``, ``prov:generated``, ``prov:startedAtTime``,
  ``prov:endedAtTime``)
- :class:`dyn:LatticeRunArtifact` — bundles output paths

Related Modules
---------------
- :mod:`dynamat.gui.parsers.lattice_writer_helpers` — form-data
  builders, URI lookups, model-number discovery
- :mod:`dynamat.gui.parsers.geometry_design_writer` — writes the
  Design TTLs these instances reference
- :mod:`dynamat.lattice_generation.generator`,
  :mod:`dynamat.lattice_generation.monolithic.generator` —
  pipelines invoked from this layer
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from . import rdf_core
from .lattice_writer_helpers import (
    artifact_form_data,
    lattice_instance_form_data,
    model_filename,
    monolithic_instance_form_data,
    next_model_number,
    qv,
    shape_uri_to_pipeline,
)

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Shared private helpers (used by both writer classes via composition)
# ----------------------------------------------------------------------


def _raise_on_blocking(validation_result, *, context: str) -> None:
    """
    Raise ``ValueError`` when *validation_result* carries blocking issues.

    Mirrors the helper in :mod:`geometry_design_writer`. Kept duplicated
    here rather than imported across writer modules — each writer
    module surfaces its own ``context`` strings and the helper has
    zero dependencies, so the duplication is cheaper than the import
    coupling.
    """
    if validation_result.has_blocking_issues():
        bullets = "\n".join(
            f"  - {issue.get_display_message()}"
            for issue in validation_result.violations
        )
        raise ValueError(
            f"SHACL validation blocked save of {context}: "
            f"{validation_result.get_summary()}\n{bullets}"
        )


def _write_model_bundle(
    *,
    ontology_manager,
    instance_class_uri: str,
    instance_form_data: dict[str, Any],
    instance_id: str,
    activity_form_data_extra: dict[str, Any],
    artifact_form_data_dict: dict[str, Any],
    extra_predicates: list[tuple] | None,
    output_ttl_path: Path,
    skip_validation: bool = False,
) -> Path:
    """
    Write the Instance + Activity + Artifact triple-bundle to a single TTL.

    All three named individuals share a base id, with the Activity and
    Artifact getting ``_Activity`` / ``_Artifact`` suffixes. The
    Activity carries ``prov:used`` -> Instance and ``prov:generated``
    -> Artifact; ``prov:startedAtTime`` / ``prov:endedAtTime`` come
    from ``activity_form_data_extra``.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Source of namespaces + the ontology graph (for QV unit
        normalisation).
    instance_class_uri : str
        Prefixed URI for the instance subclass (e.g.
        ``"dyn:LatticeManufacturingInstance"``).
    instance_form_data : dict
        Property → value mapping for the instance.
    instance_id : str
        Local name for the instance URI; the activity / artifact get
        ``_Activity`` / ``_Artifact`` siblings.
    activity_form_data_extra : dict
        Activity-specific fields (duration, max_workers, operator,
        timestamps).
    artifact_form_data_dict : dict
        Property → value mapping for the artifact (paths + formats).
    extra_predicates : list of tuple, optional
        Additional ``(subject, predicate, object)`` triples to merge
        into the graph before save (used e.g. for the FEA writer's
        ``prov:wasInformedBy`` link to a batch).
    output_ttl_path : Path
        Final TTL file path; parent dirs are created.

    Returns
    -------
    Path
        ``output_ttl_path`` after a successful save.
    """
    ns_manager = ontology_manager.namespace_manager
    graph = Graph()
    rdf_core.setup_namespaces(graph, ns_manager)

    # Instance
    instance_ref = rdf_core.create_instance_uri(instance_id, ns_manager)
    graph.add((
        instance_ref, RDF.type,
        rdf_core.resolve_uri(instance_class_uri, ns_manager),
    ))
    for prop, value in instance_form_data.items():
        rdf_core.add_value_to_graph(
            graph, instance_ref, prop, value,
            ontology_manager.graph, ns_manager,
        )

    # Artifact
    artifact_id = f"{instance_id}_Artifact"
    artifact_ref = rdf_core.create_instance_uri(artifact_id, ns_manager)
    graph.add((
        artifact_ref, RDF.type,
        rdf_core.resolve_uri("dyn:LatticeRunArtifact", ns_manager),
    ))
    for prop, value in artifact_form_data_dict.items():
        rdf_core.add_value_to_graph(
            graph, artifact_ref, prop, value,
            ontology_manager.graph, ns_manager,
        )

    # Activity
    activity_id = f"{instance_id}_Activity"
    activity_ref = rdf_core.create_instance_uri(activity_id, ns_manager)
    graph.add((
        activity_ref, RDF.type,
        rdf_core.resolve_uri("dyn:LatticeGenerationActivity", ns_manager),
    ))
    rdf_core.add_value_to_graph(
        graph, activity_ref, "prov:used",
        str(instance_ref), ontology_manager.graph, ns_manager,
    )
    rdf_core.add_value_to_graph(
        graph, activity_ref, "prov:generated",
        str(artifact_ref), ontology_manager.graph, ns_manager,
    )
    for prop, value in activity_form_data_extra.items():
        rdf_core.add_value_to_graph(
            graph, activity_ref, prop, value,
            ontology_manager.graph, ns_manager,
        )

    # Extra cross-instance predicates (e.g. wasInformedBy)
    if extra_predicates:
        for s, p, o in extra_predicates:
            graph.add((s, p, o))

    _raise_on_blocking(
        rdf_core.validate_graph(
            graph, ontology_manager, skip_validation=skip_validation,
        ),
        context=f"{instance_class_uri} {instance_id!r}",
    )

    output_ttl_path = Path(output_ttl_path)
    output_ttl_path.parent.mkdir(parents=True, exist_ok=True)
    rdf_core.save_graph(graph, output_ttl_path)
    logger.info("Wrote model bundle to %s", output_ttl_path)
    return output_ttl_path


def _activity_extra(
    *,
    start_time: datetime,
    end_time: datetime,
    operator_uri: str | None,
    max_workers: int,
) -> dict[str, Any]:
    """Build the activity-specific form-data block (timestamps, duration, ops)."""
    duration_s = max(0.0, (end_time - start_time).total_seconds())
    extra: dict[str, Any] = {
        "prov:startedAtTime": start_time.isoformat(),
        "prov:endedAtTime": end_time.isoformat(),
        "dyn:hasGenerationDuration": qv(duration_s, "unit:SEC", "qkdv:Time"),
        "dyn:hasMaxWorkers": int(max_workers),
    }
    if operator_uri is not None:
        extra["dyn:hasOperator"] = operator_uri
    return extra


# ----------------------------------------------------------------------
# Manufacturing writer
# ----------------------------------------------------------------------


class ManufacturingModelWriter:
    """
    Run a manufacturing generation + persist the result + write the TTL bundle.

    The caller assembles a runtime config in Python (typically from a
    GUI form), and this writer drives the pipeline + TTL emission.
    Batch ttls themselves are written separately (this writer does
    not create the SpecimenBatchID file); the caller passes the
    batch URI for the model bundle to link back via the appropriate
    triple.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Provides namespaces + the ontology graph for QV unit
        normalisation and enum URI lookups.

    See Also
    --------
    FEAModelWriter : sibling for per-specimen FEA model generation.
    GeometryDesignWriter : produces the Design ttls this writer
        references via ``dyn:usedDesign``.
    """

    def __init__(self, ontology_manager):
        self.ontology = ontology_manager
        logger.info("ManufacturingModelWriter initialized")

    def write_lattice_model(
        self,
        *,
        config,
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config,
        batch_folder: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        skip_validation: bool = False,
    ) -> dict[str, Path]:
        """
        Generate and persist a :class:`dyn:LatticeManufacturingInstance`.

        Parameters
        ----------
        config : LatticeConfig
            Runtime config for the generation; geometry + voxel pitch +
            ring features are read; porosity fields are ignored
            (manufacturing forbids porosity per SHACL).
        design_uri : str
            URI of the :class:`dyn:LatticeDesign` this instance
            references.
        batch_id : str
            Local name of the batch (e.g. ``"BATCH-A356-00001"``); used
            as the prefix for the model ttl + artifact filenames.
        batch_uri : str
            URI of the parent :class:`dyn:SpecimenBatchID`. Currently
            embedded only via the instance's ``dyn:usedDesign``
            chain; future passes may add an explicit
            ``isModelOfBatch`` link.
        export_config : ExportConfig
            Export settings; the writer overrides ``output_dir``,
            ``project_name``, and ``specimen_name`` to the
            batch-folder convention.
        batch_folder : Path
            Directory for this batch's artifacts and the model ttl.
        operator_uri : str, optional
            URI of the :class:`dyn:User` running the generation.

        Returns
        -------
        dict[str, Path]
            ``{"ttl": Path, "kfile": Path, ...}`` of every artifact
            written.
        """
        from dynamat.lattice_generation import LatticeGenerator
        from dataclasses import replace as dc_replace

        batch_folder = Path(batch_folder)
        n = next_model_number(batch_folder, batch_id)
        model_id = f"{batch_id}_model_{n:03d}"

        # Pin export filenames + folder to the batch-local convention.
        runtime_export = dc_replace(
            export_config,
            output_dir=str(batch_folder),
            project_name=batch_id,
            specimen_name=f"model_{n:03d}",
        )

        # Run the pipeline.
        start = datetime.now(timezone.utc)
        result = LatticeGenerator(config, export=runtime_export).generate(
            progress_callback=progress_callback,
        )
        end = datetime.now(timezone.utc)

        if progress_callback is not None:
            progress_callback("Writing TTL bundle...")

        # Build form-data dicts.
        instance_form = lattice_instance_form_data(
            config,
            design_uri=design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=True,
        )
        # Make the instance carry its design reference plus its model number,
        # but no explicit batch link yet — the batch's hasModel triple
        # (written by the GUI flow that owns the batch ttl) closes the loop.

        artifact_form = artifact_form_data(result.export_paths, self.ontology.graph)
        activity_extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri=operator_uri, max_workers=config.max_workers,
        )

        output_ttl = batch_folder / model_filename(batch_id, n)
        _write_model_bundle(
            ontology_manager=self.ontology,
            instance_class_uri="dyn:LatticeManufacturingInstance",
            instance_form_data=instance_form,
            instance_id=model_id,
            activity_form_data_extra=activity_extra,
            artifact_form_data_dict=artifact_form,
            extra_predicates=None,
            output_ttl_path=output_ttl,
            skip_validation=skip_validation,
        )

        artifacts: dict[str, Path] = {"ttl": output_ttl}
        for fmt, paths in result.export_paths.items():
            for p in paths:
                artifacts.setdefault(fmt, p)
        return artifacts

    def write_monolithic_model(
        self,
        *,
        config,
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config,
        batch_folder: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        skip_validation: bool = False,
    ) -> dict[str, Path]:
        """
        Generate and persist a :class:`dyn:MonolithicManufacturingInstance`.

        Mirror of :meth:`write_lattice_model` for monolithic configs.
        See that method for parameter docs.
        """
        from dynamat.lattice_generation.monolithic import MonolithicGenerator
        from dataclasses import replace as dc_replace

        batch_folder = Path(batch_folder)
        n = next_model_number(batch_folder, batch_id)
        model_id = f"{batch_id}_model_{n:03d}"

        runtime_export = dc_replace(
            export_config,
            output_dir=str(batch_folder),
            project_name=batch_id,
            specimen_name=f"model_{n:03d}",
        )

        start = datetime.now(timezone.utc)
        result = MonolithicGenerator(config, export=runtime_export).generate(
            progress_callback=progress_callback,
        )
        end = datetime.now(timezone.utc)

        if progress_callback is not None:
            progress_callback("Writing TTL bundle...")

        instance_form = monolithic_instance_form_data(
            config,
            design_uri=design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=True,
        )
        artifact_form = artifact_form_data(result.export_paths, self.ontology.graph)
        activity_extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri=operator_uri, max_workers=config.max_workers,
        )

        output_ttl = batch_folder / model_filename(batch_id, n)
        _write_model_bundle(
            ontology_manager=self.ontology,
            instance_class_uri="dyn:MonolithicManufacturingInstance",
            instance_form_data=instance_form,
            instance_id=model_id,
            activity_form_data_extra=activity_extra,
            artifact_form_data_dict=artifact_form,
            extra_predicates=None,
            output_ttl_path=output_ttl,
            skip_validation=skip_validation,
        )

        artifacts: dict[str, Path] = {"ttl": output_ttl}
        for fmt, paths in result.export_paths.items():
            for p in paths:
                artifacts.setdefault(fmt, p)
        return artifacts


# ----------------------------------------------------------------------
# FEA writer
# ----------------------------------------------------------------------


class FEAModelWriter:
    """
    Derive an FEA runtime config from a Specimen + Design, run gen, persist TTL.

    Reads the Specimen's measured geometry from the ontology and
    feeds it into the runtime config (which the user does not edit
    directly for FEA — the size matches the as-tested specimen).
    Porosity targets come from the caller's explicit config or
    (future hook) from the batch's ``dyn:hasObservedPorosity``.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Provides the graph used both for namespace resolution and
        for reading specimen geometry via direct triple lookup.

    See Also
    --------
    ManufacturingModelWriter : sibling for batch-level writes.
    """

    def __init__(self, ontology_manager):
        self.ontology = ontology_manager
        logger.info("FEAModelWriter initialized")

    # ── Specimen geometry extraction ──────────────────────────

    def _extract_specimen_geometry(
        self,
        specimen_uri: str,
        specimen_ttl: Path | None = None,
    ) -> dict[str, Any]:
        """
        Read ``dyn:hasOriginalLength`` / ``Width`` / ``Height`` + ``hasShape``.

        The specimen's triples live in
        ``user_data/specimens/{SpecimenID}/{SpecimenID}_specimen.ttl``
        rather than the core ontology graph, so when a path is
        supplied the writer parses it into a union graph that includes
        the core ontology (for unit / shape individual lookup) plus
        the specimen ttl (for the per-instance measurements).

        Parameters
        ----------
        specimen_uri : str
            Prefixed or full URI of the specimen.
        specimen_ttl : Path or None
            Specimen ttl file path. When ``None``, only the core
            ontology graph is consulted — useful for tests / specimens
            that have been merged into the manager's graph already.

        Returns
        -------
        dict
            ``{"size": (lx, ly, lz), "shape": "block"|"cylinder",
            "cylinder_radius_mm": float | None,
            "shape_uri": URIRef}``.

        Raises
        ------
        ValueError
            When required size / shape triples are missing on the
            specimen.
        """
        from rdflib import Graph, URIRef
        from rdflib.namespace import RDF

        ns_manager = self.ontology.namespace_manager
        g: Graph
        if specimen_ttl is not None and Path(specimen_ttl).exists():
            g = Graph()
            g += self.ontology.graph
            try:
                g.parse(Path(specimen_ttl), format="turtle")
            except Exception as exc:
                logger.warning(
                    "Could not parse specimen ttl %s: %s — falling back to "
                    "ontology graph only.", specimen_ttl, exc,
                )
                g = self.ontology.graph
        else:
            g = self.ontology.graph
        spec_ref = URIRef(ns_manager.resolve_prefixed_uri(specimen_uri))

        def _read_qv(prop_local: str) -> float | None:
            prop = ns_manager.resolve_prefixed_uri(f"dyn:{prop_local}")
            for _, _, qv_node in g.triples((spec_ref, prop, None)):
                # QV BNode → numericValue
                num_pred = ns_manager.resolve_prefixed_uri("qudt:numericValue")
                for _, _, lit in g.triples((qv_node, num_pred, None)):
                    return float(lit)
                # Scalar literal fallback (legacy)
                return float(qv_node)
            return None

        def _require_qv(prop_local: str) -> float:
            value = _read_qv(prop_local)
            if value is None:
                raise ValueError(
                    f"Specimen {specimen_uri} missing dyn:{prop_local}"
                )
            return value

        shape_pred = ns_manager.resolve_prefixed_uri("dyn:hasShape")
        shape_uri = None
        for _, _, obj in g.triples((spec_ref, shape_pred, None)):
            shape_uri = str(obj)
            break
        if shape_uri is None:
            raise ValueError(f"Specimen {specimen_uri} missing dyn:hasShape")

        pipeline_shape = shape_uri_to_pipeline(shape_uri)

        size_z = _require_qv("hasOriginalHeight")

        # For cylindrical specimens, X/Y bbox comes from the diameter when
        # length/width aren't recorded separately — the writer is happy as
        # long as the bbox encloses the cylinder for clipping.
        diameter = _read_qv("hasOriginalDiameter")
        size_x = _read_qv("hasOriginalLength")
        size_y = _read_qv("hasOriginalWidth")
        if pipeline_shape == "cylinder":
            if size_x is None:
                if diameter is None:
                    raise ValueError(
                        f"Cylindrical specimen {specimen_uri} missing both "
                        f"dyn:hasOriginalLength and dyn:hasOriginalDiameter"
                    )
                size_x = diameter
            if size_y is None:
                if diameter is None:
                    raise ValueError(
                        f"Cylindrical specimen {specimen_uri} missing both "
                        f"dyn:hasOriginalWidth and dyn:hasOriginalDiameter"
                    )
                size_y = diameter
        else:
            if size_x is None:
                raise ValueError(
                    f"Specimen {specimen_uri} missing dyn:hasOriginalLength"
                )
            if size_y is None:
                raise ValueError(
                    f"Specimen {specimen_uri} missing dyn:hasOriginalWidth"
                )

        cylinder_radius: float | None = None
        if pipeline_shape == "cylinder":
            if diameter is not None:
                cylinder_radius = diameter / 2.0
            else:
                # Cylindrical shape but no diameter — fall back to half the
                # smaller XY extent and warn.
                cylinder_radius = min(size_x, size_y) / 2.0
                logger.warning(
                    "Specimen %s has CylindricalShape but no dyn:hasOriginalDiameter; "
                    "using half of min(XY)=%.3f mm as the cylinder radius.",
                    specimen_uri, cylinder_radius,
                )

        return {
            "size": (size_x, size_y, size_z),
            "shape": pipeline_shape,
            "cylinder_radius_mm": cylinder_radius,
            "shape_uri": shape_uri,
        }

    # ── Lattice FEA ───────────────────────────────────────────

    def write_lattice_fea_model(
        self,
        *,
        specimen_uri: str,
        specimen_id: str,
        specimen_folder: Path,
        base_config,
        porosity_config,
        design_uri: str,
        export_config,
        operator_uri: str | None = None,
        wasinformedby_batch_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        skip_validation: bool = False,
    ) -> dict[str, Path]:
        """
        Derive geometry from the specimen, run a lattice FEA generation, write the bundle.

        Parameters
        ----------
        specimen_uri : str
            URI of the :class:`dyn:Specimen` driving this FEA model.
        specimen_id : str
            Filename prefix (e.g. ``"DYNML-A356-00001"``); used by
            :func:`next_model_number` to derive the model counter.
        specimen_folder : Path
            Target folder; the ttl and artifacts land here. Created
            if missing.
        base_config : LatticeConfig
            Template config. ``specimen_size_mm``, ``specimen_shape``,
            ``cylinder_radius_mm`` are overridden from the specimen;
            every other field (topology, voxel pitch, etc.) passes
            through.
        porosity_config : PorosityConfig
            Porosity targets for this FEA realisation. Caller can
            populate from batch's observed porosity or from a manual
            sensitivity-sweep override.
        design_uri : str
            URI of the :class:`dyn:LatticeDesign`.
        export_config : ExportConfig
            Export settings; the writer pins ``output_dir`` /
            filename to the specimen-folder convention.
        operator_uri : str, optional
            URI of the operator who launched the generation.
        wasinformedby_batch_uri : str, optional
            URI of the :class:`dyn:SpecimenBatchID` whose observed
            porosity informed the porosity targets. When provided,
            adds a ``prov:wasInformedBy`` triple from the instance to
            the batch.

        Returns
        -------
        dict[str, Path]
            ``{"ttl": Path, "kfile": Path, ...}``.
        """
        from dynamat.lattice_generation import LatticeGenerator
        from dataclasses import replace as dc_replace

        specimen_folder = Path(specimen_folder)
        n = next_model_number(specimen_folder, specimen_id)
        model_id = f"{specimen_id}_model_{n:03d}"

        # Derive runtime config from the specimen — the per-specimen
        # measurements live in the ttl, not in the core ontology graph,
        # so hand the file path to the extractor so it can union-graph.
        specimen_ttl_path = specimen_folder / f"{specimen_id}_specimen.ttl"
        geom = self._extract_specimen_geometry(specimen_uri, specimen_ttl_path)
        runtime_kwargs: dict[str, Any] = {
            "specimen_size_mm": geom["size"],
            "specimen_shape": geom["shape"],
        }
        if geom["cylinder_radius_mm"] is not None:
            runtime_kwargs["cylinder_radius_mm"] = geom["cylinder_radius_mm"]
        runtime_config = dc_replace(base_config, **runtime_kwargs)

        runtime_export = dc_replace(
            export_config,
            output_dir=str(specimen_folder),
            project_name=specimen_id,
            specimen_name=f"model_{n:03d}",
        )

        # Run the pipeline.
        start = datetime.now(timezone.utc)
        result = LatticeGenerator(
            runtime_config, porosity=porosity_config, export=runtime_export,
        ).generate(progress_callback=progress_callback)
        end = datetime.now(timezone.utc)

        if progress_callback is not None:
            progress_callback("Writing TTL bundle...")

        # Form-data + bundle write
        instance_form = lattice_instance_form_data(
            runtime_config,
            design_uri=design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=False,
            porosity_config=porosity_config,
        )
        instance_form["dyn:wasDerivedFromSpecimen"] = specimen_uri

        artifact_form = artifact_form_data(result.export_paths, self.ontology.graph)
        activity_extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri=operator_uri,
            max_workers=runtime_config.max_workers,
        )

        # prov:wasInformedBy — instance → batch
        extra_predicates = None
        if wasinformedby_batch_uri is not None:
            ns_manager = self.ontology.namespace_manager
            instance_ref = rdf_core.create_instance_uri(model_id, ns_manager)
            informed_pred = rdf_core.resolve_uri("prov:wasInformedBy", ns_manager)
            batch_ref = rdf_core.resolve_uri(wasinformedby_batch_uri, ns_manager)
            extra_predicates = [(instance_ref, informed_pred, batch_ref)]

        output_ttl = specimen_folder / model_filename(specimen_id, n)
        _write_model_bundle(
            ontology_manager=self.ontology,
            instance_class_uri="dyn:LatticeFEAInstance",
            instance_form_data=instance_form,
            instance_id=model_id,
            activity_form_data_extra=activity_extra,
            artifact_form_data_dict=artifact_form,
            extra_predicates=extra_predicates,
            output_ttl_path=output_ttl,
            skip_validation=skip_validation,
        )

        artifacts: dict[str, Path] = {"ttl": output_ttl}
        for fmt, paths in result.export_paths.items():
            for p in paths:
                artifacts.setdefault(fmt, p)
        return artifacts

    # ── Monolithic FEA ────────────────────────────────────────

    def write_monolithic_fea_model(
        self,
        *,
        specimen_uri: str,
        specimen_id: str,
        specimen_folder: Path,
        base_config,
        porosity_config,
        design_uri: str,
        export_config,
        operator_uri: str | None = None,
        wasinformedby_batch_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        skip_validation: bool = False,
    ) -> dict[str, Path]:
        """
        Derive geometry from the specimen, run a monolithic FEA generation, write the bundle.

        See :meth:`write_lattice_fea_model` for parameter docs;
        ``base_config`` is a :class:`MonolithicConfig`,
        ``porosity_config`` is a :class:`MonolithicPorosityConfig`.
        """
        from dynamat.lattice_generation.monolithic import MonolithicGenerator
        from dataclasses import replace as dc_replace

        specimen_folder = Path(specimen_folder)
        n = next_model_number(specimen_folder, specimen_id)
        model_id = f"{specimen_id}_model_{n:03d}"

        specimen_ttl_path = specimen_folder / f"{specimen_id}_specimen.ttl"
        geom = self._extract_specimen_geometry(specimen_uri, specimen_ttl_path)
        runtime_kwargs: dict[str, Any] = {
            "specimen_size_mm": geom["size"],
            "specimen_shape": geom["shape"],
        }
        if geom["cylinder_radius_mm"] is not None:
            runtime_kwargs["cylinder_radius_mm"] = geom["cylinder_radius_mm"]
        runtime_config = dc_replace(base_config, **runtime_kwargs)

        runtime_export = dc_replace(
            export_config,
            output_dir=str(specimen_folder),
            project_name=specimen_id,
            specimen_name=f"model_{n:03d}",
        )

        start = datetime.now(timezone.utc)
        result = MonolithicGenerator(
            runtime_config, porosity=porosity_config, export=runtime_export,
        ).generate(progress_callback=progress_callback)
        end = datetime.now(timezone.utc)

        if progress_callback is not None:
            progress_callback("Writing TTL bundle...")

        instance_form = monolithic_instance_form_data(
            runtime_config,
            design_uri=design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=False,
            porosity_config=porosity_config,
        )
        instance_form["dyn:wasDerivedFromSpecimen"] = specimen_uri

        artifact_form = artifact_form_data(result.export_paths, self.ontology.graph)
        activity_extra = _activity_extra(
            start_time=start, end_time=end,
            operator_uri=operator_uri,
            max_workers=runtime_config.max_workers,
        )

        extra_predicates = None
        if wasinformedby_batch_uri is not None:
            ns_manager = self.ontology.namespace_manager
            instance_ref = rdf_core.create_instance_uri(model_id, ns_manager)
            informed_pred = rdf_core.resolve_uri("prov:wasInformedBy", ns_manager)
            batch_ref = rdf_core.resolve_uri(wasinformedby_batch_uri, ns_manager)
            extra_predicates = [(instance_ref, informed_pred, batch_ref)]

        output_ttl = specimen_folder / model_filename(specimen_id, n)
        _write_model_bundle(
            ontology_manager=self.ontology,
            instance_class_uri="dyn:MonolithicFEAInstance",
            instance_form_data=instance_form,
            instance_id=model_id,
            activity_form_data_extra=activity_extra,
            artifact_form_data_dict=artifact_form,
            extra_predicates=extra_predicates,
            output_ttl_path=output_ttl,
            skip_validation=skip_validation,
        )

        artifacts: dict[str, Path] = {"ttl": output_ttl}
        for fmt, paths in result.export_paths.items():
            for p in paths:
                artifacts.setdefault(fmt, p)
        return artifacts
