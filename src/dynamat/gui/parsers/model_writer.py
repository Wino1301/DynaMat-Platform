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
  :class:`dyn:MonolithicManufacturingInstance` — batch-side written
  Model classes (split by design family for ring-feature differences)
- :class:`dyn:ModelInstance` — per-specimen written Model class
  (family-agnostic; the design's class carries lattice vs monolithic)
- :class:`dyn:ModelGenerationActivity` — wraps each run with PROV
  predicates (``prov:used`` → design and optional batch,
  ``prov:generated`` → Model,
  ``prov:startedAtTime`` / ``endedAtTime``,
  ``dyn:hasGenerationDuration``, ``dyn:hasUser`` (the operator), and
  the ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` /
  ``dyn:hasAppVersion`` provenance stamps, which the Model node
  carries too, and the code the generation ran with
  (``dyn:hasSoftware`` / ``dyn:hasAppCommit`` /
  ``dyn:hasUncommittedChanges``, activity only: every save follows a
  generation run, an overwrite included).
- :class:`dyn:ModelGenArtifact` (subClassOf :class:`dyn:AnalysisFile`)
  — one node per emitted file; carries ``dyn:hasFilePath`` (relative
  to the activity folder for portability), ``dyn:hasFileFormat``,
  ``dyn:hasFileName``, ``dyn:hasFileSize``, ``dyn:hasChecksum`` /
  ``dyn:hasChecksumAlgorithm`` (SHA-256 of the file as written: a
  simulation records the checksum of the mesh it read, so a mesh
  generated again in place is told apart), optional
  ``dyn:appliesToPhase`` for per-phase STL/OBJ files, and
  ``prov:wasGeneratedBy`` back-link.  Attached to the Activity via
  ``dyn:hasAnalysisFile`` (matches the calibration
  :mod:`dynamat.models.calibration.io.ttl_writer` precedent).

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
from typing import TYPE_CHECKING, Any, Callable

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF

if TYPE_CHECKING:
    from dynamat.lattice_generation.config.export import ExportConfig
    from dynamat.lattice_generation.config.lattice import LatticeConfig
    from dynamat.lattice_generation.config.porosity import PorosityConfig
    from dynamat.lattice_generation.monolithic.config import MonolithicConfig
    from dynamat.ontology import OntologyManager

from ...file_moves import move_when_free
from ...ontology.payload_checksum import digest_file, write_checksum
from ...ontology.provenance import code_stamps, running_code
from . import rdf_core
from .lattice_writer_helpers import (
    ModelGenFile,
    activity_folder_name,
    activity_local_name,
    activity_ttl_filename,
    build_model_gen_files,
    get_phase_uris_for_design,
    lattice_instance_form_data,
    model_local_name,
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

    Returned by the manufacturing writer's
    :meth:`ManufacturingModelWriter.generate_lattice_artifacts` /
    :meth:`generate_monolithic_artifacts` and the FEA writer's
    :meth:`FEAModelWriter.generate_lattice_fea_artifacts` /
    :meth:`generate_monolithic_fea_artifacts`. Holds the temp-folder
    artifacts plus the metadata needed to compose the TTL bundle at
    save-time without re-running the pipeline. The GUI passes this
    object to the matching ``finalize_*`` method when the user clicks
    Save — SHACL validation + the rename / move into ``user_data/`` happen
    there, not at run-time.

    Carries fields for both workflows.  ``batch_id`` / ``batch_uri`` are
    set on manufacturing runs and ``None`` on FEA runs; ``specimen_uri``
    / ``specimen_id`` / ``specimen_folder`` are the inverse.  The
    finalizer keys off whichever pair is populated.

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
        Local name of the batch (manufacturing workflow only).  Drives
        the next-model-number scan against ``{user_data}/batches/{batch_id}/``.
        ``None`` on FEA runs.
    batch_uri
        Full URI of the batch (manufacturing workflow only).  On FEA
        runs, the optional batch link (``prov:used``) is stored here
        instead — ``None`` when no batch was supplied.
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
    specimen_uri
        FEA-only: URI of the :class:`dyn:Specimen` this model belongs to.
        ``None`` on manufacturing runs.
    specimen_id
        FEA-only: local id of the specimen (e.g. ``"DYNML-A356-00001"``);
        drives the FEA finalizer's next-model-number scan against
        ``{user_data}/specimens/{specimen_id}/``.
    specimen_folder
        FEA-only: parent specimen folder (e.g.
        ``user_data/specimens/DYNML-A356-00001/``).  Decided at
        generate-time so finalize doesn't need to recompute it.
    porosity_config
        FEA-only: :class:`PorosityConfig` / :class:`MonolithicPorosityConfig`
        bound to this realisation.  Passed through to the form-data
        builder so the porosity triples land on the instance.
    """

    family: str
    config: Any
    design_uri: str
    batch_id: str | None
    batch_uri: str | None
    operator_uri: str | None
    temp_dir: Path
    export_paths: dict[str, list[Path]]
    start_time: datetime
    end_time: datetime
    # FEA-only — None on manufacturing runs.
    specimen_uri: str | None = None
    specimen_id: str | None = None
    specimen_folder: Path | None = None
    porosity_config: Any = None
    # Per-format MeshStats from solid-element exporters (k-file).
    # Empty when no FEA-style mesh was emitted.  Indexed identically
    # to :attr:`export_paths`; the bundle writer zips them together
    # so each ModelGenArtifact for which stats exist gets a
    # FEAMeshDescriptor BNode in the TTL.
    export_stats: dict[str, list] = field(default_factory=dict)
    # Per-specimen lattice transform — the raw mm values the user
    # entered on the form.  The widget composes the translation into
    # LatticeConfig.origin_offset_frac (so it drives the pipeline), but
    # the raw values are persisted here for round-trip display on the
    # edit-existing flow.  Key: ``translation_mm`` (3-tuple, mm),
    # default ``(0.0, 0.0, 0.0)`` — identity.  Orientation is
    # design-owned (hasOrientationH/K/L); no per-specimen rotation.
    specimen_transform: dict[str, tuple[float, float, float]] = field(
        default_factory=lambda: {
            "translation_mm": (0.0, 0.0, 0.0),
        },
    )
    # Edit-existing provenance — set by the GUI when finalizing an
    # overwrite (force_model_number) of a previously-saved model. When
    # ``modified_by_uri`` is set, the Activity carries dyn:hasModifiedBy
    # + dyn:hasModifiedDate (mirroring the specimen-form edit stamp) and
    # ``preserved_created`` (the original {hasCreatedBy, hasCreatedDate,
    # hasAppVersion} read off the existing bundle) re-emits the creation
    # provenance instead of minting it fresh. Both ``None`` on a new save.
    modified_by_uri: str | None = None
    preserved_created: dict[str, Any] | None = None
    # Free-text user label for the FEA model.  Captured from the form's
    # dyn:hasModelLabel field at save-time and stored on the Model node as
    # rdfs:label (not dyn:hasModelLabel) by :func:`_promote_fea_bundle`, so
    # it feeds the platform name-resolution chain + the exp-vs-sim plot
    # legend.  ``None`` / empty → no label triple (legend falls back to the
    # model local-name).  FEA flows only; unused on manufacturing runs.
    model_label: str | None = None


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


def _emit_mesh_descriptor(
    graph: Graph,
    artifact_ref,
    stats,
    *,
    ontology_manager,
    ns_manager,
) -> None:
    """
    Mint a ``dyn:FEAMeshDescriptor`` BNode under the given artifact.

    Attaches it via ``dyn:hasMeshDescriptor`` and populates whichever
    ``hasElementCount`` / ``hasNodeCount`` / ``hasMeanElementSize`` /
    ``hasElementType`` triples are non-``None`` on the supplied
    :class:`MeshStats` block.  Caller decides which artifacts get a
    descriptor (typically only solid-element k-files).
    """
    descriptor_class = rdf_core.resolve_uri("dyn:FEAMeshDescriptor", ns_manager)
    has_descriptor = rdf_core.resolve_uri("dyn:hasMeshDescriptor", ns_manager)

    descriptor = BNode()
    graph.add((descriptor, RDF.type, descriptor_class))
    graph.add((artifact_ref, has_descriptor, descriptor))

    if stats.element_count is not None:
        rdf_core.add_value_to_graph(
            graph, descriptor, "dyn:hasElementCount",
            int(stats.element_count), ontology_manager.graph, ns_manager,
        )
    if stats.node_count is not None:
        rdf_core.add_value_to_graph(
            graph, descriptor, "dyn:hasNodeCount",
            int(stats.node_count), ontology_manager.graph, ns_manager,
        )
    if stats.mean_element_size_mm is not None:
        rdf_core.add_value_to_graph(
            graph, descriptor, "dyn:hasMeanElementSize",
            qv(stats.mean_element_size_mm, "unit:MilliM", "qkdv:Length"),
            ontology_manager.graph, ns_manager,
        )
    if stats.element_type_uri is not None:
        rdf_core.add_value_to_graph(
            graph, descriptor, "dyn:hasElementType",
            stats.element_type_uri, ontology_manager.graph, ns_manager,
        )


# Provenance stamps copied from the Activity onto the Model node.
_MODEL_PROVENANCE_KEYS = (
    "dyn:hasCreatedBy", "dyn:hasCreatedDate", "dyn:hasAppVersion",
    "dyn:hasModifiedBy", "dyn:hasModifiedDate",
)


def _build_model_bundle_graph(
    *,
    ontology_manager,
    instance_class_uri: str,
    instance_form_data: dict[str, Any],
    activity_local: str,
    model_local: str,
    activity_folder: Path,
    files: list[ModelGenFile],
    design_uri: str,
    batch_uri: str | None,
    activity_form_data_extra: dict[str, Any],
    extra_predicates: list[tuple] | None = None,
    emit_model_batch_link: bool = False,
) -> Graph:
    """
    Build the in-memory Activity + Model + per-file ModelGenArtifact bundle.

    Replaces the prior (Activity + Instance + single LatticeRunArtifact)
    shape. The new bundle is:

    - ``Activity`` (``dyn:ModelGenerationActivity``) — carries
      ``prov:used`` (design, and the batch when there is one),
      ``prov:generated`` (the Model), ``dyn:hasAnalysisFile`` (multi
      → one per emitted file), timestamps, operator (``dyn:hasUser``),
      and the ``dyn:hasCreatedBy`` / ``Date`` / ``AppVersion``
      provenance stamps from ``activity_form_data_extra``.
    - ``Model`` (``dyn:LatticeManufacturingInstance`` / etc.) —
      carries the design / geometry / output-format triples, a
      ``prov:wasGeneratedBy`` back-link to the Activity, and the same
      creation (and, on an edit, modification) stamps as the Activity
      unless ``instance_form_data`` supplies its own. The Model is a
      ``dyn:Entity``, so ``dyn:ProvenanceStampRequiredShape`` requires them.
    - One ``dyn:ModelGenArtifact`` (subClassOf ``dyn:AnalysisFile``)
      per emitted file — ``dyn:hasFilePath`` (POSIX-style, relative
      to *activity_folder*), ``dyn:hasFileFormat``, ``dyn:hasFileName``,
      ``dyn:hasFileSize``, optional ``dyn:appliesToPhase`` for
      per-phase files, and ``prov:wasGeneratedBy`` back-link to
      the Activity.

    Parameters
    ----------
    ontology_manager
        Source of namespaces + ontology graph (for QV unit
        normalisation and design phase resolution).
    instance_class_uri
        Prefixed URI for the model subclass.
    instance_form_data
        Property → value mapping for the Model node.
    activity_local
        URI local-name for the Activity (e.g. ``"BATCH_X_ModelGen_001"``).
    model_local
        URI local-name for the Model (e.g. ``"BATCH_X_Model_001"``).
    activity_folder
        Folder the artifact files live in. ``hasFilePath`` is computed
        relative to this folder (so the bundle is portable across
        machines as long as the folder moves intact).
    files
        Per-file artifact records — typically the output of
        :func:`build_model_gen_files`.
    design_uri
        URI of the :class:`dyn:GeometryDesign` driving the run.
        Written as ``prov:used`` on the Activity.
    batch_uri
        Optional URI of the :class:`dyn:SpecimenBatchID` this run took
        its targets from (``prov:used``); ``None`` for FEA models that
        don't inherit batch porosity.
    activity_form_data_extra
        Additional Activity properties (timestamps, duration, max
        workers, operator, provenance stamps).
    extra_predicates
        Extra ``(s, p, o)`` triples to merge into the bundle —
        deprecated escape hatch; new triples should be modelled as
        first-class fields where possible.
    emit_model_batch_link
        When True, emit a denormalised ``dyn:hasModelBatch`` triple
        on the Model node pointing at ``batch_uri``.  Manufacturing
        callers set this so the entity-selector picker can surface
        the batch as a column without traversing the Activity's
        ``prov:used``.  FEA callers leave it False — the
        FEA-side batch lineage is reachable via
        ``wasDerivedFromSpecimen → isMemberOfBatch`` and an extra
        denormalised edge here would be redundant.
    """
    ns_manager = ontology_manager.namespace_manager
    graph = Graph()
    rdf_core.setup_namespaces(graph, ns_manager)

    activity_ref = rdf_core.create_instance_uri(activity_local, ns_manager)
    model_ref = rdf_core.create_instance_uri(model_local, ns_manager)

    # ── Activity ─────────────────────────────────────────────
    graph.add((
        activity_ref, RDF.type,
        rdf_core.resolve_uri("dyn:ModelGenerationActivity", ns_manager),
    ))
    rdf_core.add_value_to_graph(
        graph, activity_ref, "prov:used",
        design_uri, ontology_manager.graph, ns_manager,
    )
    rdf_core.add_value_to_graph(
        graph, activity_ref, "prov:generated",
        str(model_ref), ontology_manager.graph, ns_manager,
    )
    if batch_uri is not None:
        rdf_core.add_value_to_graph(
            graph, activity_ref, "prov:used",
            batch_uri, ontology_manager.graph, ns_manager,
        )
    for prop, value in activity_form_data_extra.items():
        rdf_core.add_value_to_graph(
            graph, activity_ref, prop, value,
            ontology_manager.graph, ns_manager,
        )

    # ── Model (Instance) ─────────────────────────────────────
    graph.add((
        model_ref, RDF.type,
        rdf_core.resolve_uri(instance_class_uri, ns_manager),
    ))
    rdf_core.add_value_to_graph(
        graph, model_ref, "prov:wasGeneratedBy",
        str(activity_ref), ontology_manager.graph, ns_manager,
    )
    # Denormalised batch link so the entity-selector picker can surface
    # the batch as a column without traversing Activity.prov:used.
    # Manufacturing flows opt in via emit_model_batch_link=True; FEA flows
    # leave it off — the batch is reachable via the specimen's
    # isMemberOfBatch edge, so an extra denormalised hop here would be
    # redundant and would also mint a spurious manufacturing-style link
    # off a per-specimen instance.
    if emit_model_batch_link and batch_uri is not None:
        rdf_core.add_value_to_graph(
            graph, model_ref, "dyn:hasModelBatch",
            batch_uri, ontology_manager.graph, ns_manager,
        )
    for prop, value in instance_form_data.items():
        rdf_core.add_value_to_graph(
            graph, model_ref, prop, value,
            ontology_manager.graph, ns_manager,
        )
    # The Model shares the run's provenance: same creator, date and app
    # version (plus modification stamps on an edit) as the Activity.
    for prop in _MODEL_PROVENANCE_KEYS:
        value = activity_form_data_extra.get(prop)
        if value is not None and prop not in instance_form_data:
            rdf_core.add_value_to_graph(
                graph, model_ref, prop, value,
                ontology_manager.graph, ns_manager,
            )

    # ── Per-file ModelGenArtifact nodes ──────────────────────
    activity_folder = Path(activity_folder)
    artifact_class = rdf_core.resolve_uri("dyn:ModelGenArtifact", ns_manager)
    has_analysis_file = rdf_core.resolve_uri("dyn:hasAnalysisFile", ns_manager)
    for f in files:
        file_local = f"{model_local}_{f.uri_suffix}"
        file_ref = rdf_core.create_instance_uri(file_local, ns_manager)
        graph.add((file_ref, RDF.type, artifact_class))
        graph.add((activity_ref, has_analysis_file, file_ref))

        file_path = Path(f.path)
        # POSIX-style relative path keeps the bundle portable across
        # Windows / *nix once the activity folder is moved intact.
        try:
            rel = file_path.relative_to(activity_folder).as_posix()
        except ValueError:
            # File lives outside activity_folder (e.g. preview-graph with
            # temp dir on a different drive). Fall back to the basename;
            # the user-facing TTL preview is approximate anyway.
            rel = file_path.name

        rdf_core.add_value_to_graph(
            graph, file_ref, "dyn:hasFilePath", rel,
            ontology_manager.graph, ns_manager,
        )
        rdf_core.add_value_to_graph(
            graph, file_ref, "dyn:hasFileFormat", f.file_format,
            ontology_manager.graph, ns_manager,
        )
        rdf_core.add_value_to_graph(
            graph, file_ref, "dyn:hasFileName", file_path.name,
            ontology_manager.graph, ns_manager,
        )
        size = f.size_bytes
        if size is None and file_path.exists():
            size = file_path.stat().st_size
        if size is not None:
            rdf_core.add_value_to_graph(
                graph, file_ref, "dyn:hasFileSize", int(size),
                ontology_manager.graph, ns_manager,
            )
        digest = f.digest
        if digest is None and file_path.exists():
            digest = digest_file(file_path)
        if digest is not None:
            write_checksum(graph, file_ref, digest)
        if f.applies_to_phase is not None:
            rdf_core.add_value_to_graph(
                graph, file_ref, "dyn:appliesToPhase",
                f.applies_to_phase, ontology_manager.graph, ns_manager,
            )
        rdf_core.add_value_to_graph(
            graph, file_ref, "prov:wasGeneratedBy",
            str(activity_ref), ontology_manager.graph, ns_manager,
        )

        # Optional per-artifact mesh stats — emitted as a BNode
        # FEAMeshDescriptor under dyn:hasMeshDescriptor.  Populated only
        # for solid-element artifacts (k-file); STL / OBJ / NPZ skip.
        if f.mesh_stats is not None:
            _emit_mesh_descriptor(
                graph, file_ref, f.mesh_stats,
                ontology_manager=ontology_manager, ns_manager=ns_manager,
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
    activity_local: str,
    model_local: str,
    activity_folder: Path,
    files: list[ModelGenFile],
    design_uri: str,
    batch_uri: str | None,
    activity_form_data_extra: dict[str, Any],
    output_ttl_path: Path,
    extra_predicates: list[tuple] | None = None,
    skip_validation: bool = False,
    emit_model_batch_link: bool = False,
    before_save: Callable[[], None] | None = None,
) -> Path:
    """
    Build the Activity + Model + ModelGenArtifact bundle and save to a single TTL.

    Wraps :func:`_build_model_bundle_graph` with SHACL validation and
    on-disk serialisation. See that function for the produced triple
    shape and the other parameters.

    Parameters
    ----------
    before_save
        Runs after the gate passes and before the TTL is written. The
        finalizers clear the slot and move the staged artifacts into it
        here (:func:`_land_staged_artifacts`), so a blocked save leaves
        both untouched. ``None`` skips the step.

    Returns
    -------
    Path
        ``output_ttl_path`` after a successful save.
    """
    graph = _build_model_bundle_graph(
        ontology_manager=ontology_manager,
        instance_class_uri=instance_class_uri,
        instance_form_data=instance_form_data,
        activity_local=activity_local,
        model_local=model_local,
        activity_folder=activity_folder,
        files=files,
        design_uri=design_uri,
        batch_uri=batch_uri,
        activity_form_data_extra=activity_form_data_extra,
        extra_predicates=extra_predicates,
        emit_model_batch_link=emit_model_batch_link,
    )

    _raise_on_blocking(
        rdf_core.validate_graph(
            graph, ontology_manager, skip_validation=skip_validation,
        ),
        context=f"{instance_class_uri} {model_local!r}",
    )

    if before_save is not None:
        before_save()

    output_ttl_path = Path(output_ttl_path)
    output_ttl_path.parent.mkdir(parents=True, exist_ok=True)
    rdf_core.save_graph(graph, output_ttl_path)
    ontology_manager.bump_disk_reload_count()
    logger.info("Wrote model bundle to %s", output_ttl_path)
    return output_ttl_path


def _staged_model_files(
    export_paths: dict[str, list[Path]],
    activity_dir: Path,
    n: int,
    *,
    phase_uris: tuple[str | None, str | None] = (None, None),
    export_stats: dict[str, list] | None = None,
) -> tuple[list[ModelGenFile], dict[str, list[Path]], list[tuple[Path, Path]]]:
    """
    Plan the promotion of a staged run into slot *n*, without touching the slot.

    Maps each staged artifact to its path in *activity_dir*, swapping the
    ``model_000`` stub for the ``Model_{NNN}`` slug, and builds the
    :class:`ModelGenFile` records against those paths. The files are
    still staged, so each record's ``size_bytes`` comes from its staged
    source, and so does its ``digest``. The moves run in
    :func:`_land_staged_artifacts`, after the save gate passes.

    Parameters
    ----------
    export_paths
        ``{format: [Path, ...]}`` of the staged artifacts
        (:attr:`GenerationResult.export_paths`).
    activity_dir
        The ``{base_id}_ModelGen_{NNN}`` slot folder.
    n
        Model-generation counter of the slot.
    phase_uris, export_stats
        Passed through to :func:`build_model_gen_files`.

    Returns
    -------
    files : list[ModelGenFile]
        Records for the bundle, at their slot paths.
    final_export_paths : dict[str, list[Path]]
        *export_paths* with every path replaced by its slot path.
    moves : list[tuple[Path, Path]]
        ``(staged, slot)`` path pairs for :func:`_land_staged_artifacts`.
    """
    old_stem = "model_000"
    new_stem = f"Model_{n:03d}"
    final_export_paths: dict[str, list[Path]] = {}
    moves: list[tuple[Path, Path]] = []
    for fmt, paths in export_paths.items():
        final: list[Path] = []
        for src in paths:
            src = Path(src)
            dst = activity_dir / src.name.replace(old_stem, new_stem, 1)
            moves.append((src, dst))
            final.append(dst)
        final_export_paths[fmt] = final

    files = build_model_gen_files(
        final_export_paths, phase_uris=phase_uris, export_stats=export_stats,
    )
    staged = {dst: src for src, dst in moves if src.exists()}
    for f in files:
        src = staged.get(f.path)
        if src is not None:
            f.size_bytes, f.digest = src.stat().st_size, digest_file(src)
    return files, final_export_paths, moves


def _land_staged_artifacts(
    activity_dir: Path, moves: list[tuple[Path, Path]],
) -> None:
    """
    Clear slot *activity_dir* and move the staged artifacts into it.

    The ``before_save`` step of both finalize tails, so it runs only once
    the save gate has passed. A forced overwrite lands on an existing
    slot, which is cleared first; a next-free slot never exists
    (:func:`next_model_number` counts folders as well as files).
    """
    if activity_dir.exists():
        shutil.rmtree(activity_dir)
    activity_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in moves:
        move_when_free(src, dst)


def _promote_fea_bundle(
    *,
    ontology,
    generation_result: GenerationResult,
    root_folder: Path,
    base_id: str,
    n: int,
    instance_class_uri: str,
    instance_form_builder: Callable,
    backlink: tuple[str, str] | None,
    emit_model_batch_link: bool,
    skip_validation: bool,
) -> dict[str, Path]:
    """
    Shared promote-and-write tail for both FEA finalize paths.

    Moves the staged artifacts from :attr:`GenerationResult.temp_dir`
    into ``root_folder/{base_id}_ModelGen_{NNN}/`` (renaming the
    ``model_000`` stub to ``Model_{NNN}``), builds the
    :class:`dyn:ModelInstance` form-data, injects the derivation
    back-link + specimen transform, and writes the validated TTL
    bundle.

    The two FEA callers differ only in their *root* + *back-link*:

    - per-specimen override → ``root_folder`` is the specimen folder,
      ``backlink=("dyn:wasDerivedFromSpecimen", specimen_uri)``,
      ``emit_model_batch_link=False``;
    - batch-scoped variant → ``root_folder`` is the batch folder,
      ``backlink=None`` (the batch link is the denormalised
      ``dyn:hasModelBatch`` emitted via ``emit_model_batch_link=True``).

    Both share the ``dyn:ModelInstance`` class, the porosity-bearing
    form-data builders (``is_manufacturing=False``), and the
    specimen-transform injection.  Callers compute the model number
    *n* (next-free or forced-overwrite) and pre-create *root_folder*;
    this helper owns the activity-subfolder lifecycle. Only once the
    save gate passes does it clear an existing slot (the
    forced-overwrite path) and move the staged artifacts in, so a
    blocked save leaves the old slot and the staged run untouched.

    Parameters
    ----------
    ontology
        :class:`OntologyManager` — namespaces + graph for QV
        normalisation, phase resolution, SHACL validation.
    generation_result
        The staged run; supplies config, design URI, porosity config,
        export paths/stats, timestamps, operator, and transform.
    root_folder
        Specimen or batch folder the activity subfolder lands in.
    base_id
        URI/filename prefix (specimen id or batch id).
    n
        Model-generation counter for this bundle.
    instance_class_uri
        Model subclass — ``"dyn:ModelInstance"`` for both FEA flows.
    instance_form_builder
        ``lattice_instance_form_data`` / ``monolithic_instance_form_data``.
    backlink
        ``(predicate, object)`` derivation edge to stamp on the Model,
        or ``None`` when the batch link is carried by
        ``emit_model_batch_link``.
    emit_model_batch_link
        Emit the denormalised ``dyn:hasModelBatch`` edge (batch flow).
    skip_validation
        Bypass SHACL (tests / replay).

    Returns
    -------
    dict[str, Path]
        ``{"ttl": Path, <fmt>: Path, ...}`` of every written artifact.
    """
    activity_local = activity_local_name(base_id, n)
    model_local = model_local_name(base_id, n)

    activity_dir = root_folder / activity_folder_name(base_id, n)

    # Per-file ModelGenArtifact records at their slot paths. Lattice
    # designs carry a PhaseDescription; monolithic does not.
    phase_uris = (
        get_phase_uris_for_design(generation_result.design_uri, ontology.graph)
        if generation_result.family == "lattice"
        else (None, None)
    )
    files, final_export_paths, moves = _staged_model_files(
        generation_result.export_paths, activity_dir, n,
        phase_uris=phase_uris, export_stats=generation_result.export_stats,
    )

    instance_form = instance_form_builder(
        generation_result.config,
        design_uri=generation_result.design_uri,
        ontology_graph=ontology.graph,
        is_manufacturing=False,
        porosity_config=generation_result.porosity_config,
    )
    if backlink is not None:
        pred, obj = backlink
        instance_form[pred] = obj
    # User-facing label → rdfs:label on the Model node (stored predicate is
    # rdfs:label, not the form-facing dyn:hasModelLabel, so it joins the
    # standard name chain + the comparison-plot legend reads it directly).
    if generation_result.model_label and str(generation_result.model_label).strip():
        instance_form["rdfs:label"] = str(generation_result.model_label).strip()
    _inject_specimen_transform(instance_form, generation_result.specimen_transform)

    activity_extra = _activity_extra(
        start_time=generation_result.start_time,
        end_time=generation_result.end_time,
        operator_uri=generation_result.operator_uri,
        max_workers=generation_result.config.max_workers,
        modified_by=generation_result.modified_by_uri,
        preserved_created=generation_result.preserved_created,
    )

    output_ttl = activity_dir / activity_ttl_filename(base_id, n)
    _write_model_bundle(
        ontology_manager=ontology,
        instance_class_uri=instance_class_uri,
        instance_form_data=instance_form,
        activity_local=activity_local,
        model_local=model_local,
        activity_folder=activity_dir,
        files=files,
        design_uri=generation_result.design_uri,
        batch_uri=generation_result.batch_uri,
        activity_form_data_extra=activity_extra,
        output_ttl_path=output_ttl,
        skip_validation=skip_validation,
        emit_model_batch_link=emit_model_batch_link,
        before_save=lambda: _land_staged_artifacts(activity_dir, moves),
    )

    artifacts: dict[str, Path] = {"ttl": output_ttl}
    for fmt, paths in final_export_paths.items():
        for p in paths:
            artifacts.setdefault(fmt, p)
    return artifacts


def _inject_specimen_transform(
    instance_form: dict,
    specimen_transform: dict | None,
) -> None:
    """Inject dyn:hasSpecimenTranslation triples into a form dict.

    Reads the raw mm values the user entered (round-tripped on
    GenerationResult) and writes them under the corresponding
    dyn:hasSpecimenTranslation{X,Y,Z} keys.  Identity transforms (all
    zeros) are skipped so default-aligned specimens don't clutter the
    bundle TTL with redundant ``0.0`` triples.  Translation values are
    wrapped in QuantityValueDicts (mm / qkdv:Length).  Orientation is
    design-owned (hasOrientationH/K/L); no per-specimen rotation.
    """
    if not specimen_transform:
        return
    tx = specimen_transform.get("translation_mm", (0.0, 0.0, 0.0))
    for axis, value in zip(("X", "Y", "Z"), tx):
        if value:
            instance_form[f"dyn:hasSpecimenTranslation{axis}"] = qv(
                float(value), "unit:MilliM", "qkdv:Length",
            )


def _activity_extra(
    *,
    start_time: datetime,
    end_time: datetime,
    operator_uri: str | None,
    max_workers: int,
    app_version: str | None = None,
    created_at: datetime | None = None,
    modified_by: str | None = None,
    modified_at: datetime | None = None,
    preserved_created: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build the activity-specific form-data block.

    Includes the standard ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate``
    / ``dyn:hasAppVersion`` provenance stamps (mirroring the
    specimen-form pattern) so the ModelGenerationActivity ttl is
    self-describing for downstream readers.

    On an edit/overwrite (``modified_by`` set), the creation stamps are
    taken from ``preserved_created`` (read off the existing bundle)
    rather than re-minted, and ``dyn:hasModifiedBy`` /
    ``dyn:hasModifiedDate`` are added — the same preserve-creation /
    add-modification contract :mod:`specimen_form` applies on edit.

    Parameters
    ----------
    operator_uri
        User URI, written as ``dyn:hasUser`` (the operator) and, on a
        fresh save, as ``dyn:hasCreatedBy``. GUI callers block save
        before reaching the writer when no user is selected. ``None``
        omits both, and the save gate then rejects the bundle
        (``dyn:ActivityShape`` / ``dyn:ProvenanceStampRequiredShape``); only
        preview graphs and ``skip_validation`` tests pass ``None``.
    app_version
        Defaults to :data:`dynamat.config.config.VERSION` when
        ``None``; provide explicitly only to override (tests, replay).
    created_at
        TTL authoring timestamp; defaults to the activity's
        ``end_time`` so the stamp coincides with the wall-clock
        moment the run finished.
    modified_by
        User URI for an edit/overwrite; when set, stamps
        ``dyn:hasModifiedBy`` + ``dyn:hasModifiedDate`` and switches
        the creation stamps to *preserved* mode.
    modified_at
        Modification timestamp; defaults to ``end_time``.
    preserved_created
        Original ``{dyn:hasCreatedBy, dyn:hasCreatedDate,
        dyn:hasAppVersion}`` read from the existing bundle. Re-emitted
        verbatim on edit so the creation provenance survives the
        overwrite; a key the old bundle lacks is filled from this save
        (``operator_uri`` / ``end_time`` / the current version).
    """
    from datetime import datetime as _dt
    from ...config import config as _config

    duration_s = max(0.0, (end_time - start_time).total_seconds())
    extra: dict[str, Any] = {
        "prov:startedAtTime": start_time.isoformat(),
        "prov:endedAtTime": end_time.isoformat(),
        "dyn:hasGenerationDuration": qv(duration_s, "unit:SEC", "qkdv:Time"),
        "dyn:hasMaxWorkers": int(max_workers),
    }
    if operator_uri is not None:
        extra["dyn:hasUser"] = operator_uri
    # An overwrite saves a new generation run, so it names the running code
    # too; only the creation stamps are kept from the stored bundle.
    extra.update(code_stamps(running_code()))

    is_edit = modified_by is not None
    if is_edit and preserved_created:
        # Preserve the original creation provenance verbatim.
        for key in ("dyn:hasCreatedBy", "dyn:hasCreatedDate", "dyn:hasAppVersion"):
            if preserved_created.get(key) is not None:
                extra[key] = preserved_created[key]
        # A bundle written before the stamps were required may lack
        # creator / date; dyn:ProvenanceStampRequiredShape requires them, so
        # credit this save (the version falls through to the edit
        # branch's refresh below).
        if operator_uri is not None:
            extra.setdefault("dyn:hasCreatedBy", operator_uri)
        extra.setdefault("dyn:hasCreatedDate", end_time.isoformat())
    else:
        # Fresh save — mint creation provenance.
        if operator_uri is not None:
            extra["dyn:hasCreatedBy"] = operator_uri
        stamp = (created_at if created_at is not None else end_time)
        if not isinstance(stamp, _dt):
            stamp = end_time
        extra["dyn:hasCreatedDate"] = stamp.isoformat()
        extra["dyn:hasAppVersion"] = (
            app_version if app_version is not None else _config.VERSION
        )

    if is_edit:
        extra["dyn:hasModifiedBy"] = modified_by
        mod_stamp = modified_at if isinstance(modified_at, _dt) else end_time
        extra["dyn:hasModifiedDate"] = mod_stamp.isoformat()
        # An edit that lacked a preserved app version still records the
        # version it was last written with.
        extra.setdefault(
            "dyn:hasAppVersion",
            app_version if app_version is not None else _config.VERSION,
        )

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

    def __init__(self, ontology_manager: "OntologyManager") -> None:
        self.ontology = ontology_manager
        logger.info("ManufacturingModelWriter initialized")

    # ------------------------------------------------------------------
    # Staged-run public API — Generate (temp) + Finalize (Save)
    # ------------------------------------------------------------------

    def generate_lattice_artifacts(
        self,
        *,
        config: "LatticeConfig | MonolithicConfig",
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config: "ExportConfig",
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

        Parameters
        ----------
        config : LatticeConfig or MonolithicConfig
            Runtime pipeline configuration, typically built from a GUI form.
        design_uri : str
            ``dyn:GeometryDesign`` URI this model instantiates.
        batch_id : str
            Local name of the owning batch; also the export ``project_name``.
        batch_uri : str
            Full URI of the batch, linked from the model bundle.
        export_config : ExportConfig
            Export settings; ``output_dir`` / ``project_name`` /
            ``specimen_name`` are overridden to stage into *temp_dir* under
            the stable ``model_000`` stem.
        temp_dir : pathlib.Path
            Staging directory, created if absent. The caller owns its
            lifecycle; the finalizer treats it as immutable input.
        operator_uri : str or None, optional
            Current user URI, recorded as run provenance.
        progress_callback : callable, optional
            Called with a status string as the pipeline advances.

        Returns
        -------
        GenerationResult
            Staged artifacts plus the metadata the finalizer needs to
            compose the TTL bundle without re-running the pipeline.

        See Also
        --------
        finalize_lattice_model : Promotes the result into a saved instance.
        write_lattice_model : One-shot generate-and-save equivalent.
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
            export_stats=dict(getattr(result, "export_stats", {}) or {}),
            start_time=start,
            end_time=end,
        )

    def generate_monolithic_artifacts(
        self,
        *,
        config: "LatticeConfig | MonolithicConfig",
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config: "ExportConfig",
        temp_dir: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        """
        Monolithic counterpart of :meth:`generate_lattice_artifacts`.

        Returns
        -------
        GenerationResult
            Staged artifacts with ``family="monolithic"``.

        See Also
        --------
        generate_lattice_artifacts : Full parameter documentation.
        """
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
            export_stats=dict(getattr(result, "export_stats", {}) or {}),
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
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Promote a staged lattice run into a saved instance.

        SHACL validation fires here; the rename + move from
        :attr:`GenerationResult.temp_dir` to *batch_folder* only happens
        on a valid graph. The finalizer scans *batch_folder* for the
        next free ``_model_{NNN}.ttl`` slot so multiple Saves never
        collide. Raises :class:`ValueError` if validation blocks.

        ``force_model_number`` lands the bundle in a specific
        ``_ModelGen_{NNN}`` slot instead of the next free one — the
        edit-existing overwrite path (the writer clears the target
        folder once the gate passes, then re-creates it).

        Parameters
        ----------
        generation_result : GenerationResult
            A staged lattice run from :meth:`generate_lattice_artifacts`.
        batch_folder : pathlib.Path
            Destination batch folder, scanned for the next free slot.
        skip_validation : bool, optional
            Bypass SHACL validation. Defaults to ``False``; the artifacts
            move only on a valid graph unless this is set.
        progress_callback : callable, optional
            Called with a status string as the finalizer advances.
        force_model_number : int or None, optional
            Target a specific ``_ModelGen_{NNN}`` slot, overwriting it,
            instead of taking the next free one.

        Returns
        -------
        dict of str to pathlib.Path
            The written bundle paths, keyed by role.

        Raises
        ------
        ValueError
            If *generation_result* is not a lattice run, or if SHACL
            validation blocks the write.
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
            force_model_number=force_model_number,
        )

    def finalize_monolithic_model(
        self,
        *,
        generation_result: GenerationResult,
        batch_folder: Path,
        skip_validation: bool = False,
        progress_callback: Callable[[str], None] | None = None,
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Monolithic counterpart of :meth:`finalize_lattice_model`.

        Returns
        -------
        dict of str to pathlib.Path
            The written bundle paths, keyed by role.

        Raises
        ------
        ValueError
            If *generation_result* is not a monolithic run, or if SHACL
            validation blocks the write.

        See Also
        --------
        finalize_lattice_model : Full parameter documentation.
        """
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
            force_model_number=force_model_number,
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
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Shared finalize plumbing for both lattice + monolithic manufacturing flows.

        Promotes a staged run into ``batches/{batch_id}/{batch_id}_ModelGen_{NNN}/``:
        scans the batch parent folder for the next free ``_ModelGen_{NNN}``
        slot (or uses ``force_model_number`` — the edit-overwrite path),
        plans the move + rename of the staged artifacts (``model_000`` →
        ``Model_{NNN}``), and writes the activity ttl bundle inside the
        subfolder. The slot is cleared and filled only once the save
        gate passes, so a blocked save leaves the disk untouched.
        """
        batch_folder = Path(batch_folder)
        batch_folder.mkdir(parents=True, exist_ok=True)

        n = (
            force_model_number
            if force_model_number is not None
            else next_model_number(batch_folder, generation_result.batch_id)
        )
        activity_local = activity_local_name(generation_result.batch_id, n)
        model_local = model_local_name(generation_result.batch_id, n)

        if progress_callback is not None:
            if force_model_number is not None:
                progress_callback(f"Overwriting model {n:03d}...")
            else:
                progress_callback(f"Promoting staged artifacts to model {n:03d}...")

        activity_dir = batch_folder / activity_folder_name(
            generation_result.batch_id, n,
        )
        # Per-file ModelGenArtifact records (phase URIs from the design)
        # at their slot paths; the slot is cleared and filled in
        # before_save, after the gate.
        phase_uris = get_phase_uris_for_design(
            generation_result.design_uri, self.ontology.graph,
        )
        files, final_export_paths, moves = _staged_model_files(
            generation_result.export_paths, activity_dir, n,
            phase_uris=phase_uris, export_stats=generation_result.export_stats,
        )

        instance_form = instance_form_builder(
            generation_result.config,
            design_uri=generation_result.design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=True,
        )
        activity_extra = _activity_extra(
            start_time=generation_result.start_time,
            end_time=generation_result.end_time,
            operator_uri=generation_result.operator_uri,
            max_workers=generation_result.config.max_workers,
            modified_by=generation_result.modified_by_uri,
            preserved_created=generation_result.preserved_created,
        )

        output_ttl = activity_dir / activity_ttl_filename(
            generation_result.batch_id, n,
        )
        _write_model_bundle(
            ontology_manager=self.ontology,
            instance_class_uri=instance_class_uri,
            instance_form_data=instance_form,
            activity_local=activity_local,
            model_local=model_local,
            activity_folder=activity_dir,
            files=files,
            design_uri=generation_result.design_uri,
            batch_uri=generation_result.batch_uri,
            activity_form_data_extra=activity_extra,
            output_ttl_path=output_ttl,
            skip_validation=skip_validation,
            emit_model_batch_link=True,
            before_save=lambda: _land_staged_artifacts(activity_dir, moves),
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
        staged ``ModelGen_000`` / ``Model_000`` URI stubs so the user
        can see exactly what will land on disk before clicking Save.
        Used by the manufacturing widget's TTL Preview tab to render
        the staged bundle as Turtle.

        Parameters
        ----------
        generation_result : GenerationResult
            A staged run of either family; ``family`` selects the instance
            class and form-data builder.

        Returns
        -------
        rdflib.Graph
            The assembled bundle, using ``ModelGen_000`` / ``Model_000``
            placeholder URIs rather than the slot it would occupy on save.
        """
        if generation_result.family == "lattice":
            instance_form_builder = lattice_instance_form_data
            instance_class_uri = "dyn:LatticeManufacturingInstance"
        else:
            instance_form_builder = monolithic_instance_form_data
            instance_class_uri = "dyn:MonolithicManufacturingInstance"

        activity_local = activity_local_name(generation_result.batch_id, 0)
        model_local = model_local_name(generation_result.batch_id, 0)

        instance_form = instance_form_builder(
            generation_result.config,
            design_uri=generation_result.design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=True,
        )
        phase_uris = get_phase_uris_for_design(
            generation_result.design_uri, self.ontology.graph,
        )
        files = build_model_gen_files(
            generation_result.export_paths, phase_uris=phase_uris,
            export_stats=generation_result.export_stats,
        )
        activity_extra = _activity_extra(
            start_time=generation_result.start_time,
            end_time=generation_result.end_time,
            operator_uri=generation_result.operator_uri,
            max_workers=generation_result.config.max_workers,
            modified_by=generation_result.modified_by_uri,
            preserved_created=generation_result.preserved_created,
        )
        return _build_model_bundle_graph(
            ontology_manager=self.ontology,
            instance_class_uri=instance_class_uri,
            instance_form_data=instance_form,
            activity_local=activity_local,
            model_local=model_local,
            activity_folder=generation_result.temp_dir,
            files=files,
            design_uri=generation_result.design_uri,
            batch_uri=generation_result.batch_uri,
            activity_form_data_extra=activity_extra,
            emit_model_batch_link=True,
        )

    # ------------------------------------------------------------------
    # Back-compat one-shot API (generate + finalize bundled)
    # ------------------------------------------------------------------

    def write_lattice_model(
        self,
        *,
        config: "LatticeConfig | MonolithicConfig",
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config: "ExportConfig",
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
        config: "LatticeConfig | MonolithicConfig",
        design_uri: str,
        batch_id: str,
        batch_uri: str,
        export_config: "ExportConfig",
        batch_folder: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        skip_validation: bool = False,
    ) -> dict[str, Path]:
        """
        Generate and persist a :class:`dyn:MonolithicManufacturingInstance` in one shot.

        Combines :meth:`generate_monolithic_artifacts` +
        :meth:`finalize_monolithic_model`. Mirror of
        :meth:`write_lattice_model` — see that method for the rationale
        behind the staged-vs-bundled API split.

        Parameters
        ----------
        config : LatticeConfig or MonolithicConfig
            Runtime config; porosity fields are ignored (manufacturing
            forbids porosity per SHACL).
        design_uri : str
            URI of the ``dyn:MonolithicDesign`` this instance references.
        batch_id : str
            Local name of the batch; prefix for the model local names.
        batch_uri : str
            Full URI of the batch, linked from the model bundle.
        export_config : ExportConfig
            Export settings for the generated artifacts.
        batch_folder : pathlib.Path
            Destination batch folder, scanned for the next free slot.
        operator_uri : str or None, optional
            Current user URI, recorded as run provenance.
        progress_callback : callable, optional
            Called with a status string as the run advances.
        skip_validation : bool, optional
            Bypass SHACL validation. Defaults to ``False``.

        Returns
        -------
        dict of str to pathlib.Path
            The written bundle paths, keyed by role.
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

    # ──────────────────────────────────────────────────────────────
    # Staged generate / finalize API (mirrors ManufacturingModelWriter)
    # ──────────────────────────────────────────────────────────────

    def generate_lattice_fea_artifacts(
        self,
        *,
        specimen_uri: str,
        specimen_id: str,
        specimen_folder: Path,
        base_config: "LatticeConfig | MonolithicConfig",
        porosity_config: "PorosityConfig | None",
        design_uri: str,
        export_config: "ExportConfig",
        temp_dir: Path,
        operator_uri: str | None = None,
        source_batch_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        specimen_transform: dict | None = None,
    ) -> GenerationResult:
        """
        Run the lattice-FEA pipeline and stage artifacts into *temp_dir*.

        No TTL is written and no SHACL validation runs — this is the
        Run-button flow that lets the user iterate without touching
        ``user_data/specimens/`` until they explicitly click Save.
        Pair with :meth:`finalize_lattice_fea_model`.

        Geometry is derived from the specimen TTL via
        :meth:`_extract_specimen_geometry`; ``base_config``'s
        ``specimen_size_mm``, ``specimen_shape``, ``cylinder_radius_mm``
        are overridden.  Every other field passes through.

        Parameters
        ----------
        specimen_uri : str
            ``dyn:Specimen`` URI whose measured geometry drives the run.
        specimen_id : str
            Specimen local name; also the export ``project_name``.
        specimen_folder : pathlib.Path
            The specimen's ``user_data`` folder, scanned at finalize-time
            for the next free model slot.
        base_config : LatticeConfig or MonolithicConfig
            Pipeline configuration; its geometry fields are overridden
            from the specimen TTL as described above.
        porosity_config : PorosityConfig or None
            Explicit porosity override. ``None`` falls back to the
            batch-observed porosity.
        design_uri : str
            ``dyn:GeometryDesign`` URI this model instantiates.
        export_config : ExportConfig
            Export settings; staged into *temp_dir*.
        temp_dir : pathlib.Path
            Staging directory, created if absent.
        operator_uri : str or None, optional
            Current user URI, recorded as run provenance.
        source_batch_uri : str or None, optional
            Optional batch URI recorded as ``prov:used``.
        progress_callback : callable, optional
            Called with a status string as the pipeline advances.
        specimen_transform : dict or None, optional
            Optional rotation / translation applied to the specimen
            geometry before voxelisation.

        Returns
        -------
        GenerationResult
            Staged artifacts with ``family="lattice"`` and the specimen
            fields populated (``batch_id`` / ``batch_uri`` stay ``None``
            apart from the optional informing-batch link).

        See Also
        --------
        finalize_lattice_fea_model : Promotes the result into a saved instance.
        """
        from dataclasses import replace as dc_replace
        from dynamat.lattice_generation import LatticeGenerator

        return self._generate_fea(
            family="lattice",
            generator_cls=LatticeGenerator,
            specimen_uri=specimen_uri,
            specimen_id=specimen_id,
            specimen_folder=Path(specimen_folder),
            base_config=base_config,
            porosity_config=porosity_config,
            design_uri=design_uri,
            export_config=export_config,
            temp_dir=Path(temp_dir),
            operator_uri=operator_uri,
            source_batch_uri=source_batch_uri,
            progress_callback=progress_callback,
            specimen_transform=specimen_transform,
        )

    def generate_monolithic_fea_artifacts(
        self,
        *,
        specimen_uri: str,
        specimen_id: str,
        specimen_folder: Path,
        base_config: "LatticeConfig | MonolithicConfig",
        porosity_config: "PorosityConfig | None",
        design_uri: str,
        export_config: "ExportConfig",
        temp_dir: Path,
        operator_uri: str | None = None,
        source_batch_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        specimen_transform: dict | None = None,
    ) -> GenerationResult:
        """
        Monolithic counterpart of :meth:`generate_lattice_fea_artifacts`.

        Returns
        -------
        GenerationResult
            Staged artifacts with ``family="monolithic"``.

        See Also
        --------
        generate_lattice_fea_artifacts : Full parameter documentation.
        """
        from dynamat.lattice_generation.monolithic import MonolithicGenerator

        return self._generate_fea(
            family="monolithic",
            generator_cls=MonolithicGenerator,
            specimen_uri=specimen_uri,
            specimen_id=specimen_id,
            specimen_folder=Path(specimen_folder),
            base_config=base_config,
            porosity_config=porosity_config,
            design_uri=design_uri,
            export_config=export_config,
            temp_dir=Path(temp_dir),
            operator_uri=operator_uri,
            source_batch_uri=source_batch_uri,
            progress_callback=progress_callback,
            specimen_transform=specimen_transform,
        )

    def _generate_fea(
        self,
        *,
        family: str,
        generator_cls,
        specimen_uri: str,
        specimen_id: str,
        specimen_folder: Path,
        base_config: "LatticeConfig | MonolithicConfig",
        porosity_config: "PorosityConfig | None",
        design_uri: str,
        export_config: "ExportConfig",
        temp_dir: Path,
        operator_uri: str | None,
        source_batch_uri: str | None,
        progress_callback: Callable[[str], None] | None,
        specimen_transform: dict | None = None,
    ) -> GenerationResult:
        """Shared lattice + monolithic FEA generate plumbing."""
        from dataclasses import replace as dc_replace

        temp_dir.mkdir(parents=True, exist_ok=True)

        # Derive runtime geometry from the specimen TTL.
        specimen_ttl_path = specimen_folder / f"{specimen_id}_specimen.ttl"
        geom = self._extract_specimen_geometry(specimen_uri, specimen_ttl_path)
        runtime_kwargs: dict[str, Any] = {
            "specimen_size_mm": geom["size"],
            "specimen_shape": geom["shape"],
        }
        if geom["cylinder_radius_mm"] is not None:
            runtime_kwargs["cylinder_radius_mm"] = geom["cylinder_radius_mm"]
        runtime_config = dc_replace(base_config, **runtime_kwargs)

        # Same staged-export convention as the manufacturing path: name
        # the temp artifacts ``model_000`` so the finalizer can spot +
        # rename them when it moves into the real Model_{NNN} slot.
        runtime_export = dc_replace(
            export_config,
            output_dir=str(temp_dir),
            project_name=specimen_id,
            specimen_name="model_000",
        )

        start = datetime.now(timezone.utc)
        result = generator_cls(
            runtime_config, porosity=porosity_config, export=runtime_export,
        ).generate(progress_callback=progress_callback)
        end = datetime.now(timezone.utc)

        gr_kwargs: dict[str, Any] = dict(
            family=family,
            config=runtime_config,
            design_uri=design_uri,
            batch_id=None,
            batch_uri=source_batch_uri,
            operator_uri=operator_uri,
            temp_dir=temp_dir,
            export_paths=dict(result.export_paths),
            export_stats=dict(getattr(result, "export_stats", {}) or {}),
            start_time=start,
            end_time=end,
            specimen_uri=specimen_uri,
            specimen_id=specimen_id,
            specimen_folder=specimen_folder,
            porosity_config=porosity_config,
        )
        if specimen_transform:
            gr_kwargs["specimen_transform"] = specimen_transform
        return GenerationResult(**gr_kwargs)

    def finalize_lattice_fea_model(
        self,
        *,
        generation_result: GenerationResult,
        skip_validation: bool = False,
        progress_callback: Callable[[str], None] | None = None,
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Promote a staged lattice-FEA run into a saved instance.

        SHACL validation fires here; the rename + move from
        :attr:`GenerationResult.temp_dir` to the specimen's activity
        subfolder only happens on a valid graph.  Raises
        :class:`ValueError` if validation blocks.

        ``force_model_number`` lands the bundle in a specific
        ``_ModelGen_{NNN}`` slot instead of the next free one.
        Used by the edit-existing flow to overwrite a previously
        saved model in place — the writer clears the target folder
        once the gate passes, then re-creates it.

        Parameters
        ----------
        generation_result : GenerationResult
            A staged lattice-FEA run from
            :meth:`generate_lattice_fea_artifacts`.
        skip_validation : bool, optional
            Bypass SHACL validation. Defaults to ``False``; the artifacts
            move only on a valid graph unless this is set.
        progress_callback : callable, optional
            Called with a status string as the finalizer advances.
        force_model_number : int or None, optional
            Target a specific ``_ModelGen_{NNN}`` slot, overwriting it,
            instead of taking the next free one.

        Returns
        -------
        dict of str to pathlib.Path
            The written bundle paths, keyed by role.

        Raises
        ------
        ValueError
            If *generation_result* is not a lattice run, or if SHACL
            validation blocks the write.
        """
        if generation_result.family != "lattice":
            raise ValueError(
                "finalize_lattice_fea_model requires a lattice GenerationResult"
            )
        return self._finalize_fea(
            generation_result=generation_result,
            instance_class_uri="dyn:ModelInstance",
            instance_form_builder=lattice_instance_form_data,
            skip_validation=skip_validation,
            progress_callback=progress_callback,
            force_model_number=force_model_number,
        )

    def finalize_monolithic_fea_model(
        self,
        *,
        generation_result: GenerationResult,
        skip_validation: bool = False,
        progress_callback: Callable[[str], None] | None = None,
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Monolithic counterpart of :meth:`finalize_lattice_fea_model`.

        Returns
        -------
        dict of str to pathlib.Path
            The written bundle paths, keyed by role.

        Raises
        ------
        ValueError
            If *generation_result* is not a monolithic run, or if SHACL
            validation blocks the write.

        See Also
        --------
        finalize_lattice_fea_model : Full parameter documentation.
        """
        if generation_result.family != "monolithic":
            raise ValueError(
                "finalize_monolithic_fea_model requires a monolithic GenerationResult"
            )
        return self._finalize_fea(
            generation_result=generation_result,
            instance_class_uri="dyn:ModelInstance",
            instance_form_builder=monolithic_instance_form_data,
            skip_validation=skip_validation,
            progress_callback=progress_callback,
            force_model_number=force_model_number,
        )

    def _finalize_fea(
        self,
        *,
        generation_result: GenerationResult,
        instance_class_uri: str,
        instance_form_builder: Callable,
        skip_validation: bool,
        progress_callback: Callable[[str], None] | None,
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Shared finalize plumbing for both lattice + monolithic FEA flows.

        Promotes a staged run into
        ``specimens/{specimen_id}/{specimen_id}_ModelGen_{NNN}/`` :
        scans the specimen folder for the next free ``_ModelGen_{NNN}``
        slot (or uses ``force_model_number`` when supplied — overwrite
        path), creates the activity subfolder, moves + renames the
        staged artifacts (``model_000`` → ``Model_{NNN}``), and writes
        the activity ttl bundle inside the subfolder. The slot is
        cleared and filled only once the save gate passes
        (:func:`_promote_fea_bundle`).
        """
        if generation_result.specimen_id is None or generation_result.specimen_folder is None:
            raise ValueError(
                "FEA finalize requires specimen_id and specimen_folder on the GenerationResult"
            )

        specimen_id = generation_result.specimen_id
        specimen_folder = Path(generation_result.specimen_folder)
        specimen_folder.mkdir(parents=True, exist_ok=True)

        n = (
            force_model_number
            if force_model_number is not None
            else next_model_number(specimen_folder, specimen_id)
        )
        if progress_callback is not None:
            if force_model_number is not None:
                progress_callback(f"Overwriting model {n:03d}...")
            else:
                progress_callback(f"Promoting staged artifacts to model {n:03d}...")

        # Per-specimen override: rooted at the specimen folder, back-linked
        # by dyn:wasDerivedFromSpecimen (no denormalised batch edge — the
        # batch is reachable via the specimen's isMemberOfBatch).
        return _promote_fea_bundle(
            ontology=self.ontology,
            generation_result=generation_result,
            root_folder=specimen_folder,
            base_id=specimen_id,
            n=n,
            instance_class_uri=instance_class_uri,
            instance_form_builder=instance_form_builder,
            backlink=("dyn:wasDerivedFromSpecimen", generation_result.specimen_uri),
            emit_model_batch_link=False,
            skip_validation=skip_validation,
        )

    # ──────────────────────────────────────────────────────────────
    # Batch-scoped FEA variant API (per-batch mesh-model migration P2)
    #
    # Re-roots the FEA flow from a specimen to a SpecimenBatchID: geometry
    # is user-input (a batch is a collection of specimens, so no single
    # precise size is extractable — the manufacturing instance is also at
    # the wrong scale), the model is back-linked by dyn:hasModelBatch, and
    # the bundle lands under batches/{batch_id}/{batch_id}_ModelGen_{NNN}/.
    # Each variant is finalised independently (one Run→Save per variant).
    # ──────────────────────────────────────────────────────────────

    def generate_lattice_batch_fea_artifacts(
        self,
        *,
        batch_id: str,
        batch_uri: str,
        base_config: "LatticeConfig | MonolithicConfig",
        porosity_config: "PorosityConfig | None",
        design_uri: str,
        export_config: "ExportConfig",
        temp_dir: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        specimen_transform: dict | None = None,
    ) -> GenerationResult:
        """
        Run the lattice-FEA pipeline for a batch variant and stage artifacts.

        Mirrors :meth:`generate_lattice_fea_artifacts` but rooted at a
        batch: geometry comes straight from ``base_config`` (user input),
        not from a specimen TTL.  Pair with
        :meth:`finalize_lattice_batch_fea_model`.

        Parameters
        ----------
        batch_id : str
            Local name of the batch; also the export ``project_name``.
        batch_uri : str
            Full URI of the batch, linked from the model bundle.
        base_config : LatticeConfig or MonolithicConfig
            Pipeline configuration. Unlike the per-specimen variant, its
            geometry fields are used as-is (they are user input, not
            derived from a specimen TTL).
        porosity_config : PorosityConfig or None
            Explicit porosity override, or ``None`` for none.
        design_uri : str
            ``dyn:GeometryDesign`` URI this variant instantiates.
        export_config : ExportConfig
            Export settings; staged into *temp_dir*.
        temp_dir : pathlib.Path
            Staging directory, created if absent.
        operator_uri : str or None, optional
            Current user URI, recorded as run provenance.
        progress_callback : callable, optional
            Called with a status string as the pipeline advances.
        specimen_transform : dict or None, optional
            Optional rotation / translation applied before voxelisation.

        Returns
        -------
        GenerationResult
            Staged artifacts with ``family="lattice"`` and the batch
            fields populated instead of the specimen ones.

        See Also
        --------
        generate_lattice_fea_artifacts : Per-specimen equivalent, which
            derives geometry from the specimen TTL instead.
        """
        from dynamat.lattice_generation import LatticeGenerator

        return self._generate_batch_fea(
            family="lattice",
            generator_cls=LatticeGenerator,
            batch_id=batch_id,
            batch_uri=batch_uri,
            config=base_config,
            porosity_config=porosity_config,
            design_uri=design_uri,
            export_config=export_config,
            temp_dir=Path(temp_dir),
            operator_uri=operator_uri,
            progress_callback=progress_callback,
            specimen_transform=specimen_transform,
        )

    def generate_monolithic_batch_fea_artifacts(
        self,
        *,
        batch_id: str,
        batch_uri: str,
        base_config: "LatticeConfig | MonolithicConfig",
        porosity_config: "PorosityConfig | None",
        design_uri: str,
        export_config: "ExportConfig",
        temp_dir: Path,
        operator_uri: str | None = None,
        progress_callback: Callable[[str], None] | None = None,
        specimen_transform: dict | None = None,
    ) -> GenerationResult:
        """
        Monolithic counterpart of :meth:`generate_lattice_batch_fea_artifacts`.

        Returns
        -------
        GenerationResult
            Staged artifacts with ``family="monolithic"``.

        See Also
        --------
        generate_lattice_batch_fea_artifacts : Full parameter documentation.
        """
        from dynamat.lattice_generation.monolithic import MonolithicGenerator

        return self._generate_batch_fea(
            family="monolithic",
            generator_cls=MonolithicGenerator,
            batch_id=batch_id,
            batch_uri=batch_uri,
            config=base_config,
            porosity_config=porosity_config,
            design_uri=design_uri,
            export_config=export_config,
            temp_dir=Path(temp_dir),
            operator_uri=operator_uri,
            progress_callback=progress_callback,
            specimen_transform=specimen_transform,
        )

    def _generate_batch_fea(
        self,
        *,
        family: str,
        generator_cls,
        batch_id: str,
        batch_uri: str,
        config,
        porosity_config: "PorosityConfig | None",
        design_uri: str,
        export_config: "ExportConfig",
        temp_dir: Path,
        operator_uri: str | None,
        progress_callback: Callable[[str], None] | None,
        specimen_transform: dict | None = None,
    ) -> GenerationResult:
        """
        Shared lattice + monolithic batch-FEA generate plumbing.

        Unlike :meth:`_generate_fea`, geometry is *not* derived from a
        specimen — ``config`` already carries the user-input
        ``specimen_size_mm`` / ``specimen_shape`` / ``cylinder_radius_mm``.
        Sets ``batch_id`` / ``batch_uri`` and leaves the ``specimen_*``
        fields ``None`` so the batch finalizer keys off the batch pair.
        """
        from dataclasses import replace as dc_replace

        temp_dir.mkdir(parents=True, exist_ok=True)

        # Same staged-export convention as every other flow: name the temp
        # artifacts ``model_000`` so the finalizer can spot + rename them.
        runtime_export = dc_replace(
            export_config,
            output_dir=str(temp_dir),
            project_name=batch_id,
            specimen_name="model_000",
        )

        start = datetime.now(timezone.utc)
        result = generator_cls(
            config, porosity=porosity_config, export=runtime_export,
        ).generate(progress_callback=progress_callback)
        end = datetime.now(timezone.utc)

        gr_kwargs: dict[str, Any] = dict(
            family=family,
            config=config,
            design_uri=design_uri,
            batch_id=batch_id,
            batch_uri=batch_uri,
            operator_uri=operator_uri,
            temp_dir=temp_dir,
            export_paths=dict(result.export_paths),
            export_stats=dict(getattr(result, "export_stats", {}) or {}),
            start_time=start,
            end_time=end,
            porosity_config=porosity_config,
        )
        if specimen_transform:
            gr_kwargs["specimen_transform"] = specimen_transform
        return GenerationResult(**gr_kwargs)

    def finalize_lattice_batch_fea_model(
        self,
        *,
        generation_result: GenerationResult,
        batch_folder: Path,
        skip_validation: bool = False,
        progress_callback: Callable[[str], None] | None = None,
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Promote a staged batch lattice-FEA run into a saved variant.

        Lands the bundle under
        ``batches/{batch_id}/{batch_id}_ModelGen_{NNN}/`` and back-links
        the Model to the batch via ``dyn:hasModelBatch``.  See
        :meth:`finalize_lattice_fea_model` for the validation + overwrite
        semantics (``force_model_number``).

        Parameters
        ----------
        generation_result : GenerationResult
            A staged batch lattice-FEA run.
        batch_folder : pathlib.Path
            Destination batch folder, scanned for the next free slot.
        skip_validation : bool, optional
            Bypass SHACL validation. Defaults to ``False``.
        progress_callback : callable, optional
            Called with a status string as the finalizer advances.
        force_model_number : int or None, optional
            Target a specific ``_ModelGen_{NNN}`` slot, overwriting it.

        Returns
        -------
        dict of str to pathlib.Path
            The written bundle paths, keyed by role.

        Raises
        ------
        ValueError
            If *generation_result* is not a lattice run, or if SHACL
            validation blocks the write.
        """
        if generation_result.family != "lattice":
            raise ValueError(
                "finalize_lattice_batch_fea_model requires a lattice GenerationResult"
            )
        return self._finalize_batch_fea(
            generation_result=generation_result,
            batch_folder=Path(batch_folder),
            instance_form_builder=lattice_instance_form_data,
            skip_validation=skip_validation,
            progress_callback=progress_callback,
            force_model_number=force_model_number,
        )

    def finalize_monolithic_batch_fea_model(
        self,
        *,
        generation_result: GenerationResult,
        batch_folder: Path,
        skip_validation: bool = False,
        progress_callback: Callable[[str], None] | None = None,
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Monolithic counterpart of :meth:`finalize_lattice_batch_fea_model`.

        Returns
        -------
        dict of str to pathlib.Path
            The written bundle paths, keyed by role.

        Raises
        ------
        ValueError
            If *generation_result* is not a monolithic run, or if SHACL
            validation blocks the write.

        See Also
        --------
        finalize_lattice_batch_fea_model : Full parameter documentation.
        """
        if generation_result.family != "monolithic":
            raise ValueError(
                "finalize_monolithic_batch_fea_model requires a monolithic GenerationResult"
            )
        return self._finalize_batch_fea(
            generation_result=generation_result,
            batch_folder=Path(batch_folder),
            instance_form_builder=monolithic_instance_form_data,
            skip_validation=skip_validation,
            progress_callback=progress_callback,
            force_model_number=force_model_number,
        )

    def _finalize_batch_fea(
        self,
        *,
        generation_result: GenerationResult,
        batch_folder: Path,
        instance_form_builder: Callable,
        skip_validation: bool,
        progress_callback: Callable[[str], None] | None,
        force_model_number: int | None = None,
    ) -> dict[str, Path]:
        """
        Shared finalize plumbing for both batch lattice + monolithic FEA flows.

        Batch counterpart of :meth:`_finalize_fea`: rooted at
        ``batches/{batch_id}/`` and back-linked by the denormalised
        ``dyn:hasModelBatch`` edge (``emit_model_batch_link=True``)
        rather than ``dyn:wasDerivedFromSpecimen``.
        """
        if generation_result.batch_id is None or generation_result.batch_uri is None:
            raise ValueError(
                "Batch FEA finalize requires batch_id and batch_uri on the GenerationResult"
            )

        batch_id = generation_result.batch_id
        batch_folder = Path(batch_folder)
        batch_folder.mkdir(parents=True, exist_ok=True)

        n = (
            force_model_number
            if force_model_number is not None
            else next_model_number(batch_folder, batch_id)
        )

        if progress_callback is not None:
            if force_model_number is not None:
                progress_callback(f"Overwriting batch model {n:03d}...")
            else:
                progress_callback(f"Promoting staged artifacts to batch model {n:03d}...")

        return _promote_fea_bundle(
            ontology=self.ontology,
            generation_result=generation_result,
            root_folder=batch_folder,
            base_id=batch_id,
            n=n,
            instance_class_uri="dyn:ModelInstance",
            instance_form_builder=instance_form_builder,
            backlink=None,  # batch link carried by emit_model_batch_link
            emit_model_batch_link=True,
            skip_validation=skip_validation,
        )

    def build_batch_fea_preview_graph(
        self,
        generation_result: GenerationResult,
    ) -> Graph:
        """
        Build the in-memory TTL bundle for a staged batch-FEA run — no save.

        Batch counterpart of :meth:`build_fea_preview_graph`: uses the
        batch id for the staged ``ModelGen_000`` / ``Model_000`` URI
        stubs and emits the ``dyn:hasModelBatch`` back-link instead of
        ``dyn:wasDerivedFromSpecimen``.

        Parameters
        ----------
        generation_result : GenerationResult
            A staged batch-FEA run of either family.

        Returns
        -------
        rdflib.Graph
            The assembled bundle, using placeholder URIs rather than the
            slot it would occupy on save.
        """
        if generation_result.batch_id is None:
            raise ValueError(
                "Batch FEA preview graph requires batch_id on the GenerationResult"
            )

        if generation_result.family == "lattice":
            instance_form_builder = lattice_instance_form_data
        else:
            instance_form_builder = monolithic_instance_form_data

        batch_id = generation_result.batch_id
        activity_local = activity_local_name(batch_id, 0)
        model_local = model_local_name(batch_id, 0)

        instance_form = instance_form_builder(
            generation_result.config,
            design_uri=generation_result.design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=False,
            porosity_config=generation_result.porosity_config,
        )
        _inject_specimen_transform(instance_form, generation_result.specimen_transform)

        if generation_result.family == "lattice":
            phase_uris = get_phase_uris_for_design(
                generation_result.design_uri, self.ontology.graph,
            )
            files = build_model_gen_files(
                generation_result.export_paths, phase_uris=phase_uris,
                export_stats=generation_result.export_stats,
            )
        else:
            files = build_model_gen_files(
                generation_result.export_paths,
                export_stats=generation_result.export_stats,
            )

        activity_extra = _activity_extra(
            start_time=generation_result.start_time,
            end_time=generation_result.end_time,
            operator_uri=generation_result.operator_uri,
            max_workers=generation_result.config.max_workers,
            modified_by=generation_result.modified_by_uri,
            preserved_created=generation_result.preserved_created,
        )
        return _build_model_bundle_graph(
            ontology_manager=self.ontology,
            instance_class_uri="dyn:ModelInstance",
            instance_form_data=instance_form,
            activity_local=activity_local,
            model_local=model_local,
            activity_folder=generation_result.temp_dir,
            files=files,
            design_uri=generation_result.design_uri,
            batch_uri=generation_result.batch_uri,
            activity_form_data_extra=activity_extra,
            emit_model_batch_link=True,
        )

    def build_fea_preview_graph(
        self,
        generation_result: GenerationResult,
    ) -> Graph:
        """
        Build the in-memory TTL bundle for a staged FEA run — no save, no SHACL.

        Mirrors what :meth:`finalize_lattice_fea_model` /
        :meth:`finalize_monolithic_fea_model` would produce, but with
        the staged ``ModelGen_000`` / ``Model_000`` URI stubs so the
        user can preview exactly what will land on disk before Save.

        Parameters
        ----------
        generation_result : GenerationResult
            A staged per-specimen FEA run of either family.

        Returns
        -------
        rdflib.Graph
            The assembled bundle, using placeholder URIs rather than the
            slot it would occupy on save.
        """
        if generation_result.specimen_id is None:
            raise ValueError(
                "FEA preview graph requires specimen_id on the GenerationResult"
            )

        if generation_result.family == "lattice":
            instance_form_builder = lattice_instance_form_data
        else:
            instance_form_builder = monolithic_instance_form_data
        instance_class_uri = "dyn:ModelInstance"

        specimen_id = generation_result.specimen_id
        activity_local = activity_local_name(specimen_id, 0)
        model_local = model_local_name(specimen_id, 0)

        instance_form = instance_form_builder(
            generation_result.config,
            design_uri=generation_result.design_uri,
            ontology_graph=self.ontology.graph,
            is_manufacturing=False,
            porosity_config=generation_result.porosity_config,
        )
        instance_form["dyn:wasDerivedFromSpecimen"] = generation_result.specimen_uri
        _inject_specimen_transform(instance_form, generation_result.specimen_transform)

        if generation_result.family == "lattice":
            phase_uris = get_phase_uris_for_design(
                generation_result.design_uri, self.ontology.graph,
            )
            files = build_model_gen_files(
                generation_result.export_paths, phase_uris=phase_uris,
                export_stats=generation_result.export_stats,
            )
        else:
            files = build_model_gen_files(
                generation_result.export_paths,
                export_stats=generation_result.export_stats,
            )

        activity_extra = _activity_extra(
            start_time=generation_result.start_time,
            end_time=generation_result.end_time,
            operator_uri=generation_result.operator_uri,
            max_workers=generation_result.config.max_workers,
            modified_by=generation_result.modified_by_uri,
            preserved_created=generation_result.preserved_created,
        )
        return _build_model_bundle_graph(
            ontology_manager=self.ontology,
            instance_class_uri=instance_class_uri,
            instance_form_data=instance_form,
            activity_local=activity_local,
            model_local=model_local,
            activity_folder=generation_result.temp_dir,
            files=files,
            design_uri=generation_result.design_uri,
            batch_uri=generation_result.batch_uri,
            activity_form_data_extra=activity_extra,
        )
