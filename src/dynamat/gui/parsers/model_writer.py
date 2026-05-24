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
import shutil
import time
from dataclasses import dataclass, field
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
# Staging dataclass
# ----------------------------------------------------------------------


@dataclass
class GenerationResult:
    """
    Carrier for a staged generation run — outputs that haven't been finalised.

    Returned by :meth:`ManufacturingModelWriter.generate_lattice_artifacts`
    / :meth:`generate_monolithic_artifacts`. Holds the temp-folder
    artifacts plus the metadata needed to compose the TTL bundle at
    save-time without re-running the pipeline. The GUI passes this
    object to :meth:`finalize_lattice_model` /
    :meth:`finalize_monolithic_model` when the user clicks Save —
    SHACL validation + the rename / move into ``user_data/batches/``
    happen there, not at run-time.

    Attributes
    ----------
    family
        ``"lattice"`` or ``"monolithic"`` — drives which form-data
        builder + instance class URI the finalizer uses.
    config
        Source :class:`LatticeConfig` / :class:`MonolithicConfig` for the
        run; re-used by the finalizer to rebuild the instance form-data
        dict against the final paths.
    design_uri
        :class:`dyn:GeometryDesign` URI bound to this instance.
    batch_id
        Local name of the batch the user picked at run-time. The
        finalizer scans ``{user_data}/batches/{batch_id}/`` for the next
        free model number — so re-staging never wins a number until
        Save fires.
    batch_uri
        Full URI of the batch — kept for any downstream relation we add
        in future passes (e.g. ``isModelOfBatch``).
    operator_uri
        Current user URI (provenance) at the time the run was launched.
    temp_dir
        Tempfile directory holding the staged artifacts. The widget
        owns its lifecycle; the finalizer treats it as immutable input.
    export_paths
        ``{format: [Path, ...]}`` of artefact files inside *temp_dir*.
    start_time, end_time
        Wall-clock bounds of the generation run; the finalizer derives
        ``dyn:hasGenerationDuration`` from these.
    """

    family: str
    config: Any
    design_uri: str
    batch_id: str
    batch_uri: str
    operator_uri: str | None
    temp_dir: Path
    export_paths: dict[str, list[Path]]
    start_time: datetime
    end_time: datetime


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


def _build_model_bundle_graph(
    *,
    ontology_manager,
    instance_class_uri: str,
    instance_form_data: dict[str, Any],
    instance_id: str,
    activity_form_data_extra: dict[str, Any],
    artifact_form_data_dict: dict[str, Any],
    extra_predicates: list[tuple] | None,
) -> Graph:
    """
    Build the in-memory Instance + Activity + Artifact bundle graph.

    Same triple-construction logic as :func:`_write_model_bundle` minus
    SHACL validation and on-disk serialisation. Used by the manufacturing
    widget's TTL preview tab so a staged (pre-Save) run can be rendered
    to Turtle without persisting or requiring SHACL conformance.
    """
    ns_manager = ontology_manager.namespace_manager
    graph = Graph()
    rdf_core.setup_namespaces(graph, ns_manager)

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

    if extra_predicates:
        for s, p, o in extra_predicates:
            graph.add((s, p, o))

    return graph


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
    graph = _build_model_bundle_graph(
        ontology_manager=ontology_manager,
        instance_class_uri=instance_class_uri,
        instance_form_data=instance_form_data,
        instance_id=instance_id,
        activity_form_data_extra=activity_form_data_extra,
        artifact_form_data_dict=artifact_form_data_dict,
        extra_predicates=extra_predicates,
    )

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

    # ------------------------------------------------------------------
    # Staged-run public API — Generate (temp) + Finalize (Save)
    # ------------------------------------------------------------------

    def generate_lattice_artifacts(
        self,
        *,
        config,
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config,
        temp_dir: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        """
        Run the lattice pipeline and stage artifacts into *temp_dir*.

        No TTL is written and no SHACL validation runs — this is the
        Run-button flow that lets the user iterate on a design without
        touching ``user_data/batches/`` until they explicitly click
        Save. Pair with :meth:`finalize_lattice_model` to promote a
        staged run into a saved instance.

        Parameters mirror :meth:`write_lattice_model` minus
        ``batch_folder`` (the final folder is decided at finalize-time)
        and ``skip_validation`` (validation is the finalizer's
        responsibility).
        """
        from dataclasses import replace as dc_replace
        from dynamat.lattice_generation import LatticeGenerator

        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

        # Stable temp-side filename — `model_000` makes it obvious the
        # files aren't a saved instance. The finalizer renames to the
        # real `model_{NNN}` when it moves them.
        runtime_export = dc_replace(
            export_config,
            output_dir=str(temp_dir),
            project_name=batch_id,
            specimen_name="model_000",
        )

        start = datetime.now(timezone.utc)
        result = LatticeGenerator(config, export=runtime_export).generate(
            progress_callback=progress_callback,
        )
        end = datetime.now(timezone.utc)

        return GenerationResult(
            family="lattice",
            config=config,
            design_uri=design_uri,
            batch_id=batch_id,
            batch_uri=batch_uri,
            operator_uri=operator_uri,
            temp_dir=temp_dir,
            export_paths=dict(result.export_paths),
            start_time=start,
            end_time=end,
        )

    def generate_monolithic_artifacts(
        self,
        *,
        config,
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config,
        temp_dir: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        """Monolithic counterpart of :meth:`generate_lattice_artifacts`."""
        from dataclasses import replace as dc_replace
        from dynamat.lattice_generation.monolithic import MonolithicGenerator

        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

        runtime_export = dc_replace(
            export_config,
            output_dir=str(temp_dir),
            project_name=batch_id,
            specimen_name="model_000",
        )

        start = datetime.now(timezone.utc)
        result = MonolithicGenerator(config, export=runtime_export).generate(
            progress_callback=progress_callback,
        )
        end = datetime.now(timezone.utc)

        return GenerationResult(
            family="monolithic",
            config=config,
            design_uri=design_uri,
            batch_id=batch_id,
            batch_uri=batch_uri,
            operator_uri=operator_uri,
            temp_dir=temp_dir,
            export_paths=dict(result.export_paths),
            start_time=start,
            end_time=end,
        )

    def finalize_lattice_model(
        self,
        *,
        generation_result: GenerationResult,
        batch_folder: Path,
        skip_validation: bool = False,
        progress_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Path]:
        """
        Promote a staged lattice run into a saved instance.

        SHACL validation fires here; the rename + move from
        :attr:`GenerationResult.temp_dir` to *batch_folder* only happens
        on a valid graph. The finalizer scans *batch_folder* for the
        next free ``_model_{NNN}.ttl`` slot so multiple Saves never
        collide. Raises :class:`ValueError` if validation blocks.
        """
        if generation_result.family != "lattice":
            raise ValueError(
                "finalize_lattice_model requires a lattice GenerationResult"
            )
        return self._finalize(
            generation_result=generation_result,
            batch_folder=Path(batch_folder),
            instance_class_uri="dyn:LatticeManufacturingInstance",
            instance_form_builder=lattice_instance_form_data,
            skip_validation=skip_validation,
            progress_callback=progress_callback,
        )

    def finalize_monolithic_model(
        self,
        *,
        generation_result: GenerationResult,
        batch_folder: Path,
        skip_validation: bool = False,
        progress_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Path]:
        """Monolithic counterpart of :meth:`finalize_lattice_model`."""
        if generation_result.family != "monolithic":
            raise ValueError(
                "finalize_monolithic_model requires a monolithic GenerationResult"
            )
        return self._finalize(
            generation_result=generation_result,
            batch_folder=Path(batch_folder),
            instance_class_uri="dyn:MonolithicManufacturingInstance",
            instance_form_builder=monolithic_instance_form_data,
            skip_validation=skip_validation,
            progress_callback=progress_callback,
        )

    def _finalize(
        self,
        *,
        generation_result: GenerationResult,
        batch_folder: Path,
        instance_class_uri: str,
        instance_form_builder: Callable,
        skip_validation: bool,
        progress_callback: Callable[[str], None] | None,
    ) -> dict[str, Path]:
        """Shared finalize plumbing for both lattice + monolithic flows."""
        batch_folder = Path(batch_folder)
        batch_folder.mkdir(parents=True, exist_ok=True)

        n = next_model_number(batch_folder, generation_result.batch_id)
        model_id = f"{generation_result.batch_id}_model_{n:03d}"

        if progress_callback is not None:
            progress_callback(f"Promoting staged artifacts to model {n:03d}...")

        # Move + rename every staged artifact file from temp_dir into
        # batch_folder, swapping the `model_000` stub for `model_{n:03d}`.
        # Track the final paths so artifact_form_data sees the
        # post-move locations.
        final_export_paths: dict[str, list[Path]] = {}
        old_stem = "model_000"
        new_stem = f"model_{n:03d}"
        for fmt, paths in generation_result.export_paths.items():
            moved: list[Path] = []
            for src in paths:
                src = Path(src)
                new_name = src.name.replace(old_stem, new_stem, 1)
                dst = batch_folder / new_name
                shutil.move(str(src), str(dst))
                moved.append(dst)
            final_export_paths[fmt] = moved

        # Build form-data dicts against the *final* paths.
        instance_form = instance_form_builder(
            generation_result.config,
            design_uri=generation_result.design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=True,
        )
        artifact_form = artifact_form_data(final_export_paths, self.ontology.graph)
        activity_extra = _activity_extra(
            start_time=generation_result.start_time,
            end_time=generation_result.end_time,
            operator_uri=generation_result.operator_uri,
            max_workers=generation_result.config.max_workers,
        )

        output_ttl = batch_folder / model_filename(generation_result.batch_id, n)
        _write_model_bundle(
            ontology_manager=self.ontology,
            instance_class_uri=instance_class_uri,
            instance_form_data=instance_form,
            instance_id=model_id,
            activity_form_data_extra=activity_extra,
            artifact_form_data_dict=artifact_form,
            extra_predicates=None,
            output_ttl_path=output_ttl,
            skip_validation=skip_validation,
        )

        artifacts: dict[str, Path] = {"ttl": output_ttl}
        for fmt, paths in final_export_paths.items():
            for p in paths:
                artifacts.setdefault(fmt, p)
        return artifacts

    def build_preview_graph(
        self,
        generation_result: GenerationResult,
    ) -> Graph:
        """
        Build the in-memory TTL bundle for a staged run — no save, no SHACL.

        Mirrors what :meth:`finalize_lattice_model` /
        :meth:`finalize_monolithic_model` would produce, but with the
        staged ``model_000`` URI prefix so the user can see exactly what
        will land on disk before clicking Save. Used by the
        manufacturing widget's TTL Preview tab to render the staged
        instance + activity + artifact bundle as Turtle.
        """
        if generation_result.family == "lattice":
            instance_form_builder = lattice_instance_form_data
            instance_class_uri = "dyn:LatticeManufacturingInstance"
        else:
            instance_form_builder = monolithic_instance_form_data
            instance_class_uri = "dyn:MonolithicManufacturingInstance"

        instance_id = f"{generation_result.batch_id}_model_000"

        instance_form = instance_form_builder(
            generation_result.config,
            design_uri=generation_result.design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=True,
        )
        artifact_form = artifact_form_data(
            generation_result.export_paths, self.ontology.graph,
        )
        activity_extra = _activity_extra(
            start_time=generation_result.start_time,
            end_time=generation_result.end_time,
            operator_uri=generation_result.operator_uri,
            max_workers=generation_result.config.max_workers,
        )
        return _build_model_bundle_graph(
            ontology_manager=self.ontology,
            instance_class_uri=instance_class_uri,
            instance_form_data=instance_form,
            instance_id=instance_id,
            activity_form_data_extra=activity_extra,
            artifact_form_data_dict=artifact_form,
            extra_predicates=None,
        )

    # ------------------------------------------------------------------
    # Back-compat one-shot API (generate + finalize bundled)
    # ------------------------------------------------------------------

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
        Generate and persist a :class:`dyn:LatticeManufacturingInstance` in one shot.

        Combines :meth:`generate_lattice_artifacts` +
        :meth:`finalize_lattice_model`. Kept for back-compat with the
        FEA writer and any smoke tests that don't need the staged-run
        flow. The manufacturing GUI uses the staged API directly so the
        user can iterate before saving.

        Parameters
        ----------
        config : LatticeConfig
            Runtime config; geometry + voxel pitch + ring features are
            read; porosity fields are ignored (manufacturing forbids
            porosity per SHACL).
        design_uri : str
            URI of the :class:`dyn:LatticeDesign` this instance
            references.
        batch_id : str
            Local name of the batch; used as the prefix for the model
            ttl + artifact filenames.
        batch_uri : str
            URI of the parent :class:`dyn:SpecimenBatchID`.
        export_config : ExportConfig
            Export settings; ``output_dir`` / ``project_name`` /
            ``specimen_name`` are overridden by the staging and
            finalize steps.
        batch_folder : Path
            Final directory for the artifacts + model ttl.
        operator_uri : str, optional
            Provenance.

        Returns
        -------
        dict[str, Path]
            ``{"ttl": Path, "kfile": Path, ...}`` of every artifact
            written to *batch_folder*.
        """
        import tempfile

        with tempfile.TemporaryDirectory(prefix="dynamat_lattice_") as td:
            staged = self.generate_lattice_artifacts(
                config=config,
                design_uri=design_uri,
                batch_id=batch_id,
                batch_uri=batch_uri,
                export_config=export_config,
                temp_dir=Path(td),
                operator_uri=operator_uri,
                progress_callback=progress_callback,
            )
            if progress_callback is not None:
                progress_callback("Writing TTL bundle...")
            return self.finalize_lattice_model(
                generation_result=staged,
                batch_folder=batch_folder,
                skip_validation=skip_validation,
            )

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
        Generate and persist a :class:`dyn:MonolithicManufacturingInstance` in one shot.

        Combines :meth:`generate_monolithic_artifacts` +
        :meth:`finalize_monolithic_model`. Mirror of
        :meth:`write_lattice_model` — see that method for parameter
        docs and the rationale for the staged-vs-bundled API split.
        """
        import tempfile

        with tempfile.TemporaryDirectory(prefix="dynamat_monolithic_") as td:
            staged = self.generate_monolithic_artifacts(
                config=config,
                design_uri=design_uri,
                batch_id=batch_id,
                batch_uri=batch_uri,
                export_config=export_config,
                temp_dir=Path(td),
                operator_uri=operator_uri,
                progress_callback=progress_callback,
            )
            if progress_callback is not None:
                progress_callback("Writing TTL bundle...")
            return self.finalize_monolithic_model(
                generation_result=staged,
                batch_folder=batch_folder,
                skip_validation=skip_validation,
            )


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
