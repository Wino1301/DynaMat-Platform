"""
Write the on-disk TTL bundle for one SHPB LS-DYNA simulation run.

Role
----
Serializes a completed (or attempted) SHPB simulation into a single
self-contained ``SimRun`` bundle TTL under the specimen folder, mirroring
the ModelGen bundle pattern in :mod:`dynamat.gui.parsers.model_writer`.
The bundle holds three node kinds:

- ``dyn:SHPBSimulationActivity`` — the run record: ``prov:used`` the FEA
  mesh model and its k-file + the JCParameterCard + the processed file the
  incident velocity was read from (+ the SpecimenBatchID), the k-file,
  the card and the processed file each with its checksum as read;
  ``prov:wasInformedBy`` the source SHPB test and the analysis that made
  that file; ``prov:generated`` the result; ``dyn:hasSoftwareModel`` / ``hasMaterialModel`` / solver
  settings / status / timestamps / provenance stamps;
  ``dyn:hasAnalysisFile`` → each emitted artifact.
- ``dyn:SHPBSimulationResult`` — the curated output (present only when the
  solve completed + post-processed); ``prov:wasGeneratedBy`` the
  activity; ``dyn:hasAnalysisFile`` → the processed stress-strain CSV.
- ``dyn:SHPBSimulationArtifact`` (⊑ ``dyn:AnalysisFile``) — with an
  activity-folder-relative ``dyn:hasFilePath`` for portability.

The artifact manifest is a curated set, NOT a folder enumeration: by design
exactly one ``binout``, one ``d3plot`` pointer, the assembled deck k-file,
and the stress-strain CSV. ``binout`` is the canonical re-post-process input
(the dpf reader recomputes stress/strain from it), so the continuation files
(``d3plot01+``, ``d3dump*``), the intermediate text histories
(``nodfor`` / ``nodout``), the solver logs (``messag`` / ``status.out`` /
``lsrun.out.txt``), and the stripped ``mesh.k`` are intentionally left out of
the bundle — they sit in the run folder (gitignored) and are regenerable.

The specimen → activity back-link (``dyn:hasSimulation``) is written onto
the specimen's ``_specimen.ttl`` (not the bundle), mirroring the FEA
``dyn:hasModel`` append: the specimen form's read-only "Simulations" group
discovers it there, and the round-trip pair
:func:`unlink_specimen_simulation` strips it when a run is deleted.

This module is pure RDF serialization — no ``ansys`` / LS-DYNA. The
:mod:`...mechanical.shpb.sim.runner` assembles a :class:`SimRunRecord`
from a solved run and calls :func:`write_sim_run_bundle`.

Folder layout (LOCKED — under the specimen)
-------------------------------------------
``{SpecimenID}/{SpecimenID}_SimRun_{NNN}/{SpecimenID}_SimRun_{NNN}.ttl``
alongside the deck ``{SpecimenID}_Sim_{NNN}.k`` and
``processed/{SpecimenID}_Sim_{NNN}_stress_strain.csv``; ``raw/`` holds the
gitignored binout / d3plot.

Related Modules
---------------
- :mod:`dynamat.gui.parsers.model_writer` — the ModelGen bundle peer
- :mod:`dynamat.gui.parsers.rdf_core` — shared RDF plumbing
- :mod:`dynamat.ontology.query.quantity_helpers` — owns the
  ``"quantity_value"`` tag :func:`_qv` stamps on measurement payloads
- :mod:`dynamat.mechanical.shpb.sim.resolver` — supplies the input URIs

Ontology Terms
--------------
- ``dyn:SHPBSimulationActivity`` / ``dyn:SHPBSimulationResult`` /
  ``dyn:SHPBSimulationArtifact`` — the three bundle node types.
- ``dyn:hasSimulation`` — specimen → activity back-link.
- ``dyn:hasSoftwareModel`` / ``dyn:hasMaterialModel`` /
  ``dyn:hasSimulationStatus`` / ``dyn:hasProcessorCount`` /
  ``dyn:hasMemoryAllocation`` / ``dyn:hasSimRunDuration`` —
  activity settings + status.
- ``dyn:hasSolverVersion`` / ``dyn:hasSolverRevision`` /
  ``dyn:hasSolverPrecision`` — the solver build that ran, as the runner
  read it from the solver's banner; the solver individual
  (``dyn:LSDYNA_Solver``) names the program only.
- ``dyn:hasUser`` — the operator (required on every activity by
  ``dyn:ActivityShape``).
- ``prov:used`` / ``prov:generated`` / ``prov:wasInformedBy`` /
  ``prov:wasGeneratedBy`` / ``prov:startedAtTime`` / ``prov:endedAtTime``.
- ``prov:qualifiedUsage`` with ``dyn:hasChecksum`` — the processed file
  and the mesh k-file as read (``dyn:SHA256_Checksum``,
  :func:`~dynamat.ontology.run_inputs.write_run_inputs`,
  :func:`~dynamat.ontology.payload_checksum.write_used_files`), and the
  card's values as read (``dyn:SHA256_ValueDigest``,
  :func:`~dynamat.ontology.payload_checksum.write_used_values`).
- ``dyn:hasAnalysisFile`` / ``dyn:hasFilePath`` / ``dyn:hasFileFormat`` /
  ``dyn:hasFileName`` / ``dyn:hasFileSize`` — artifact records.
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` / ``dyn:hasAppVersion``.
- ``dyn:hasSoftware`` / ``dyn:hasAppCommit`` / ``dyn:hasUncommittedChanges`` —
  on the activity only: the code the simulation ran with
  (:func:`dynamat.ontology.provenance.add_code_stamps`).
  ``dyn:hasSoftware dyn:DynaMat_Platform`` sits beside the solver's
  ``dyn:hasSoftwareModel``, its sub-property: DynaMat built and
  post-processed the run, LS-DYNA solved it.

Public API
----------
- :class:`SimArtifact`, :class:`SimRunRecord`, :class:`SimRunWriteResult`
- :func:`write_sim_run_bundle`, :func:`build_sim_run_graph`
- :func:`link_specimen_simulation`, :func:`unlink_specimen_simulation`
- :func:`next_simrun_number`, :func:`simrun_local_name`
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF

from ...code_version import CodeState
from ...ontology.kept_analyses import keep_run_inputs
from ...ontology.payload_checksum import write_used_files, write_used_values
from ...ontology.provenance import add_code_stamps
from ...ontology.query.quantity_helpers import QUANTITY_VALUE_PATTERN
from ...ontology.run_inputs import write_run_inputs
from . import rdf_core

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)

#: The solver individual: the program, not its build (each run states that).
_DEFAULT_SOLVER_URI = "dyn:LSDYNA_Solver"
#: Valid dyn:hasSimulationStatus literals (mirrors the SHACL sh:in list).
_VALID_STATUS = ("Planned", "Running", "Completed", "Failed", "Cancelled")

#: File-extension → dyn:hasFileFormat string.
_FORMAT_BY_EXT: dict[str, str] = {
    ".k": "k",
    ".key": "k",
    ".csv": "csv",
    ".binout": "binout",
    ".d3plot": "d3plot",
}

_SIMRUN_PATTERN = re.compile(r"_SimRun_(\d{3})$")


# ----------------------------------------------------------------------
# Naming
# ----------------------------------------------------------------------

def simrun_local_name(base_id: str, n: int) -> str:
    """
    Return the ``{base_id}_SimRun_{NNN}`` activity URI local-name / folder.

    Parameters
    ----------
    base_id : str
        Specimen or batch local name the run belongs to.
    n : int
        Slot number, zero-padded to three digits.

    Returns
    -------
    str
        The local name, also used verbatim as the activity folder name.
    """
    return f"{base_id}_SimRun_{n:03d}"


def sim_result_local_name(base_id: str, n: int) -> str:
    """
    Return the ``{base_id}_SimResult_{NNN}`` result URI local-name.

    Parameters
    ----------
    base_id : str
        Specimen or batch local name the run belongs to.
    n : int
        Slot number, zero-padded to three digits.

    Returns
    -------
    str
        The ``dyn:SHPBSimulationResult`` local name for that slot.
    """
    return f"{base_id}_SimResult_{n:03d}"


def sim_deck_filename(base_id: str, n: int) -> str:
    """
    Return the canonical assembled-deck filename ``{base_id}_Sim_{NNN}.k``.

    Parameters
    ----------
    base_id : str
        Specimen or batch local name the run belongs to.
    n : int
        Slot number, zero-padded to three digits.

    Returns
    -------
    str
        The deck filename, relative to the activity folder.
    """
    return f"{base_id}_Sim_{n:03d}.k"


def result_csv_filename(base_id: str, n: int) -> str:
    """
    Return the processed stress-strain CSV filename.

    Parameters
    ----------
    base_id : str
        Specimen or batch local name the run belongs to.
    n : int
        Slot number, zero-padded to three digits.

    Returns
    -------
    str
        The CSV filename, relative to the activity folder.
    """
    return f"{base_id}_Sim_{n:03d}_stress_strain.csv"


def next_simrun_number(folder: Path, base_id: str) -> int:
    """Lowest free ``SimRun_NNN`` slot for *base_id* in *folder*.

    Mirrors :func:`...lattice_writer_helpers._select_next_model_number`
    for the SimRun namespace. Missing folder returns 1.

    Parameters
    ----------
    folder : pathlib.Path
        Directory scanned for existing ``{base_id}_SimRun_NNN`` entries.
        A missing directory is treated as empty.
    base_id : str
        Specimen or batch local name whose slots are being counted.

    Returns
    -------
    int
        The lowest unused slot number, starting at 1.

    Raises
    ------
    RuntimeError
        When all 999 slots are used.
    """
    folder = Path(folder)
    if not folder.exists():
        return 1
    used: set[int] = set()
    prefix = f"{base_id}_SimRun_"
    for p in folder.iterdir():
        if p.name.startswith(prefix):
            m = _SIMRUN_PATTERN.search(p.name)
            if m:
                used.add(int(m.group(1)))
    for n in range(1, 1000):
        if n not in used:
            return n
    raise RuntimeError(
        f"All 999 SimRun slots used in {folder} for base_id={base_id!r}."
    )


# ----------------------------------------------------------------------
# Record types
# ----------------------------------------------------------------------

@dataclass
class SimArtifact:
    """
    One on-disk output file of a simulation run.

    Attributes
    ----------
    path : pathlib.Path
        Absolute path to the file (used to compute the folder-relative
        ``dyn:hasFilePath`` and read ``dyn:hasFileSize``).
    role : str
        Short tag for the URI suffix + provenance (``"deck"``,
        ``"binout"``, ``"d3plot"``, ``"stress_strain"``).
    file_format : str or None
        ``dyn:hasFileFormat`` value; inferred from the extension (then
        the role) when ``None``.
    attach_to : str
        ``"activity"`` (deck / binout / d3plot) or ``"result"`` (curated
        outputs such as the stress-strain CSV).
    """

    path: Path
    role: str
    file_format: str | None = None
    attach_to: str = "activity"

    def resolved_format(self) -> str:
        """Explicit ``file_format``, else one inferred from the suffix."""
        if self.file_format:
            return self.file_format
        return _FORMAT_BY_EXT.get(Path(self.path).suffix.lower(), self.role)


@dataclass
class SimRunRecord:
    """
    The facts of one SHPB simulation run, ready to serialize.

    The :mod:`...sim.runner` assembles this from a resolved + solved run;
    :func:`write_sim_run_bundle` turns it into the bundle TTL.

    Attributes
    ----------
    specimen_id : str
        Specimen folder id (e.g. ``DYNML-A356-0001``); also the URI
        base for the SimRun / deck / result names.
    specimen_uri : str
        Specimen individual URI — gains a ``dyn:hasSimulation`` link.
    mesh_model_uri : str
        FEA mesh model URI, of any ``dyn:SpecimenModel`` class
        (``prov:used``).
    mesh_files : dict of str to str
        The mesh k-file's node -> its checksum as read (``prov:used`` +
        ``prov:qualifiedUsage``); empty when the bundle does not describe it.
    jc_card_uri : str or None
        Calibrated ``dyn:JCParameterCard`` URI (``prov:used``).
    jc_card_digest : str or None
        The checksum of that card's values as read
        (``prov:qualifiedUsage``, ``dyn:SHA256_ValueDigest``).
    source_test_uri : str or None
        Source SHPB test URI — incident-velocity origin
        (``prov:wasInformedBy``).
    source_files : dict of str to str
        The processed file it was read from -> its checksum as read
        (``prov:used`` + ``prov:qualifiedUsage``).
    source_analysis_uri : str or None
        The analysis that made that file (``prov:wasInformedBy``).
    batch_uri : str or None
        SpecimenBatchID the campaign was launched for (``prov:used``).
    material_model_uri : str or None
        Material-model individual (``dyn:hasMaterialModel``).
    solver_uri : str
        Solver individual (``dyn:hasSoftwareModel``); defaults to
        ``dyn:LSDYNA_Solver``.
    solver_version, solver_revision, solver_precision : str or None
        The build that solved, as the solver printed it
        (``dyn:hasSolverVersion`` / ``hasSolverRevision`` /
        ``hasSolverPrecision``); the runner reads them from the run's logs
        (:func:`~dynamat.mechanical.shpb.sim.runner.read_solver_build`).
        ``None``: not written (no solve, or no log printed the banner).
    status : str
        ``dyn:hasSimulationStatus`` — one of :data:`_VALID_STATUS`.
    ncpu : int or None
        Solver core count (``dyn:hasProcessorCount``).
    memory_gb : float or None
        Solver memory allocation, GB (``dyn:hasMemoryAllocation``).
    run_duration_s : float or None
        Solver wall-clock, seconds (``dyn:hasSimRunDuration``).
    started_at, ended_at : str or None
        ISO-8601 timestamps (``prov:startedAtTime`` / ``endedAtTime``).
    operator_uri : str or None
        The operator, written as ``dyn:hasUser``.
    created_by_uri, created_date, app_version : str or None
        Provenance stamps (``dyn:hasCreatedBy`` / ``hasCreatedDate`` /
        ``hasAppVersion``). The save gate requires the operator and all
        three stamps (``dyn:ActivityShape`` /
        ``dyn:ProvenanceStampRequiredShape``); a ``None`` here is only valid
        with ``skip_validation``. The runner
        (:func:`~dynamat.mechanical.shpb.sim.runner.run_specimen_simulation`)
        fills them from its required ``operator_uri`` and
        ``Config.VERSION``.
    code : CodeState or None
        The code the run was built and post-processed with
        (``dyn:hasAppCommit``); the runner passes the running code.
        ``None``: no commit is recorded.
    artifacts : list of SimArtifact
        Emitted files. Activity-attached artifacts must include at least
        the deck (SHACL ``hasAnalysisFile`` minCount 1).
    """

    specimen_id: str
    specimen_uri: str
    mesh_model_uri: str
    mesh_files: dict[str, str] = field(default_factory=dict)
    jc_card_uri: str | None = None
    jc_card_digest: str | None = None
    source_test_uri: str | None = None
    source_files: dict[str, str] = field(default_factory=dict)
    source_analysis_uri: str | None = None
    batch_uri: str | None = None
    material_model_uri: str | None = None
    solver_uri: str = _DEFAULT_SOLVER_URI
    status: str = "Completed"
    ncpu: int | None = None
    memory_gb: float | None = None
    run_duration_s: float | None = None
    started_at: str | None = None
    ended_at: str | None = None
    operator_uri: str | None = None
    created_by_uri: str | None = None
    created_date: str | None = None
    app_version: str | None = None
    code: CodeState | None = None
    solver_version: str | None = None
    solver_revision: str | None = None
    solver_precision: str | None = None
    artifacts: list[SimArtifact] = field(default_factory=list)


@dataclass(frozen=True)
class SimRunWriteResult:
    """Outcome of a bundle write."""

    ttl_path: Path
    activity_folder: Path
    activity_uri: str
    result_uri: str | None
    run_number: int


def _qv(value: float, unit: str, quantity_kind: str) -> dict[str, Any]:
    """
    Build a QuantityValue payload for :func:`rdf_core.add_value_to_graph`.

    Tagged with the shared
    :data:`~dynamat.ontology.query.quantity_helpers.QUANTITY_VALUE_PATTERN`
    (``"quantity_value"``) so the solver-settings measurements serialise
    through the same :func:`rdf_core.create_quantity_value` branch as a
    form-entered value and read back through the same graph reader.
    """
    return {
        "value": float(value), "unit": unit, "quantity_kind": quantity_kind,
        "pattern": QUANTITY_VALUE_PATTERN,
    }


def build_sim_run_graph(
    ontology_manager: "OntologyManager",
    record: SimRunRecord,
    *,
    activity_local: str,
    result_local: str,
    activity_folder: Path,
) -> Graph:
    """
    Build the in-memory Activity + Result + Artifact bundle graph.

    See the module docstring for the produced triple shape. A
    ``dyn:SHPBSimulationResult`` is emitted only when at least one
    ``attach_to="result"`` artifact is present (a completed, post-processed
    run); failed runs carry the activity + its non-result artifacts alone.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Namespaces + ontology graph for URI / QV resolution.
    record : SimRunRecord
        The run facts.
    activity_local, result_local : str
        URI local-names for the activity / result nodes.
    activity_folder : pathlib.Path
        Folder the artifacts live in; ``dyn:hasFilePath`` is relative to it.

    Returns
    -------
    rdflib.Graph
        The bundle graph (unvalidated).
    """
    if record.status not in _VALID_STATUS:
        raise ValueError(
            f"Invalid simulation status {record.status!r}; "
            f"expected one of {_VALID_STATUS}"
        )

    ns = ontology_manager.namespace_manager
    og = ontology_manager.graph
    graph = Graph()
    rdf_core.setup_namespaces(graph, ns)

    activity_ref = rdf_core.create_instance_uri(activity_local, ns)
    result_artifacts = [a for a in record.artifacts if a.attach_to == "result"]
    activity_artifacts = [a for a in record.artifacts if a.attach_to != "result"]

    def add(subj: URIRef, prop: str, value: object) -> None:
        """Add one triple, resolving *prop* and coercing *value*."""
        rdf_core.add_value_to_graph(graph, subj, prop, value, og, ns)

    # ── Activity ─────────────────────────────────────────────
    graph.add((
        activity_ref, RDF.type,
        rdf_core.resolve_uri("dyn:SHPBSimulationActivity", ns),
    ))
    # prov:used inputs (mesh required; its k-file, card, batch and file
    # when known), each file and the card with its checksum as read;
    # prov:wasInformedBy the test and its analysis: activities, not inputs.
    add(activity_ref, "prov:used", record.mesh_model_uri)
    write_used_files(graph, activity_ref, record.mesh_files)
    if record.jc_card_uri:
        add(activity_ref, "prov:used", record.jc_card_uri)
        if record.jc_card_digest:
            write_used_values(graph, activity_ref, {
                str(rdf_core.resolve_uri(record.jc_card_uri, ns)): record.jc_card_digest})
    if record.batch_uri:
        add(activity_ref, "prov:used", record.batch_uri)
    write_run_inputs(
        graph, activity_ref,
        tests=[rdf_core.resolve_uri(uri, ns) for uri in [record.source_test_uri] if uri],
        files=record.source_files,
        analyses=[record.source_analysis_uri or ""],
    )

    add(activity_ref, "dyn:hasSoftwareModel", record.solver_uri)
    for predicate, text in (("dyn:hasSolverVersion", record.solver_version),
                            ("dyn:hasSolverRevision", record.solver_revision),
                            ("dyn:hasSolverPrecision", record.solver_precision)):
        if text:
            add(activity_ref, predicate, text)
    if record.material_model_uri:
        add(activity_ref, "dyn:hasMaterialModel", record.material_model_uri)
    # Status enum uses PLAIN literals in the SHACL sh:in list — a plain
    # Literal("Completed") is NOT sh:in-equal to "Completed"^^xsd:string,
    # so bypass add_value_to_graph (which always types strings) and emit
    # an untyped literal directly.
    graph.add((
        activity_ref, rdf_core.resolve_uri("dyn:hasSimulationStatus", ns),
        Literal(record.status),
    ))
    if record.ncpu is not None:
        add(activity_ref, "dyn:hasProcessorCount", int(record.ncpu))
    if record.memory_gb is not None:
        add(activity_ref, "dyn:hasMemoryAllocation",
            _qv(record.memory_gb, "unit:GigaBYTE", "qkdv:Information"))
    if record.run_duration_s is not None:
        add(activity_ref, "dyn:hasSimRunDuration",
            _qv(record.run_duration_s, "unit:SEC", "qkdv:Time"))
    if record.operator_uri:
        add(activity_ref, "dyn:hasUser", record.operator_uri)
    if record.started_at:
        add(activity_ref, "prov:startedAtTime", record.started_at)
    if record.ended_at:
        add(activity_ref, "prov:endedAtTime", record.ended_at)
    if record.created_by_uri:
        add(activity_ref, "dyn:hasCreatedBy", record.created_by_uri)
    if record.created_date:
        add(activity_ref, "dyn:hasCreatedDate", record.created_date)
    if record.app_version:
        add(activity_ref, "dyn:hasAppVersion", record.app_version)
    add_code_stamps(graph, activity_ref, record.code)

    # The specimen → activity back-link (dyn:hasSimulation) is NOT emitted
    # here — write_sim_run_bundle appends it onto the specimen TTL via
    # link_specimen_simulation so the specimen form surfaces it.

    # ── Result (only for a post-processed run) ───────────────
    result_ref: URIRef | None = None
    if result_artifacts:
        result_ref = rdf_core.create_instance_uri(result_local, ns)
        graph.add((
            result_ref, RDF.type,
            rdf_core.resolve_uri("dyn:SHPBSimulationResult", ns),
        ))
        add(activity_ref, "prov:generated", str(result_ref))
        add(result_ref, "prov:wasGeneratedBy", str(activity_ref))

    # ── Artifacts ────────────────────────────────────────────
    activity_folder = Path(activity_folder)
    artifact_class = rdf_core.resolve_uri("dyn:SHPBSimulationArtifact", ns)
    has_analysis_file = "dyn:hasAnalysisFile"

    def emit_artifact(art: SimArtifact, owner_ref: URIRef) -> None:
        """Emit one ``dyn:SHPBSimulationArtifact`` node under *owner_ref*."""
        file_local = f"{activity_local}_{art.role}"
        file_ref = rdf_core.create_instance_uri(file_local, ns)
        graph.add((file_ref, RDF.type, artifact_class))
        add(owner_ref, has_analysis_file, str(file_ref))

        p = Path(art.path)
        try:
            rel = p.relative_to(activity_folder).as_posix()
        except ValueError:
            rel = p.name
        add(file_ref, "dyn:hasFilePath", rel)
        add(file_ref, "dyn:hasFileFormat", art.resolved_format())
        add(file_ref, "dyn:hasFileName", p.name)
        if p.exists():
            add(file_ref, "dyn:hasFileSize", int(p.stat().st_size))
        add(file_ref, "prov:wasGeneratedBy", str(activity_ref))

    for art in activity_artifacts:
        emit_artifact(art, activity_ref)
    if result_ref is not None:
        for art in result_artifacts:
            emit_artifact(art, result_ref)

    return graph


# ----------------------------------------------------------------------
# Specimen back-link (lives on the specimen TTL, not the bundle)
# ----------------------------------------------------------------------

#: Specimen → activity link predicate.
_HAS_SIMULATION = "dyn:hasSimulation"


def _specimen_ttl_path(specimen_id: str) -> Path:
    """Absolute path to ``{specimen}/{specimen_id}_specimen.ttl``."""
    from dynamat.config import config

    return config.resolve_specimen_dir(specimen_id) / f"{specimen_id}_specimen.ttl"


def link_specimen_simulation(
    ontology_manager: "OntologyManager",
    specimen_id: str,
    specimen_uri: str,
    activity_uri: str,
) -> bool:
    """Append ``<specimen> dyn:hasSimulation <activity>`` to the specimen TTL.

    Idempotent; written into the specimen file's text by
    :func:`rdf_core.add_triple`, as the FEA ``dyn:hasModel`` append in
    ``SpecimenFEAModelWidget`` is. The triple lives on the specimen TTL (not
    the SimRun bundle) so the specimen form's read-only "Simulations" group
    surfaces it. No-op (warns) when the specimen TTL is absent.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Supplies the namespace manager for URI resolution.
    specimen_id : str
        Specimen folder id (e.g. ``DYNML-A356-0001``).
    specimen_uri : str
        Specimen individual URI (prefixed or full) — the triple subject.
    activity_uri : str
        SimRun activity URI (full) — the triple object.

    Returns
    -------
    bool
        ``True`` when the specimen TTL was modified, ``False`` when the link
        already existed or the specimen TTL was absent.
    """
    ns = ontology_manager.namespace_manager
    specimen_ttl = _specimen_ttl_path(specimen_id)
    if not specimen_ttl.exists():
        logger.warning(
            "Specimen TTL %s absent; skipping dyn:hasSimulation link", specimen_ttl,
        )
        return False
    return rdf_core.add_triple(
        specimen_ttl, specimen_uri, _HAS_SIMULATION, activity_uri, ns,
    )


def unlink_specimen_simulation(
    ontology_manager: "OntologyManager", specimen_id: str, activity_uri: str,
) -> bool:
    """Strip ``<?> dyn:hasSimulation <activity>`` from the specimen TTL.

    The round-trip pair of :func:`link_specimen_simulation`, called when a
    SimRun is deleted (mirrors FEA's ``dyn:hasModel`` strip on delete).
    Removes the link by object regardless of subject, so the caller need not
    know the specimen URI, and cuts it from the file's text
    (:func:`rdf_core.remove_triple`).

    Parameters
    ----------
    ontology_manager : OntologyManager
        Supplies the namespace manager used to resolve the predicate.
    specimen_id : str
        Specimen local name, used to locate its TTL.
    activity_uri : str
        The ``dyn:SHPBSimulationActivity`` URI to unlink.

    Returns
    -------
    bool
        ``True`` when a triple was removed, ``False`` otherwise.
    """
    ns = ontology_manager.namespace_manager
    specimen_ttl = _specimen_ttl_path(specimen_id)
    if not specimen_ttl.exists():
        return False
    return rdf_core.remove_triple(specimen_ttl, None, _HAS_SIMULATION, activity_uri, ns)


def write_sim_run_bundle(
    ontology_manager: "OntologyManager",
    record: SimRunRecord,
    *,
    run_number: int | None = None,
    skip_validation: bool = False,
) -> SimRunWriteResult:
    """
    Build + SHACL-validate + save the SimRun bundle under the specimen folder.

    Resolves the specimen folder, allocates (or uses) a ``SimRun_NNN``
    slot, builds the bundle graph via :func:`build_sim_run_graph`,
    validates it against the platform shapes, and serializes it to
    ``{specimen}/{SpecimenID}_SimRun_NNN/{SpecimenID}_SimRun_NNN.ttl``.
    A copy of the test file the run read is kept beside it
    (:func:`~dynamat.ontology.kept_analyses.keep_run_inputs`).

    Parameters
    ----------
    ontology_manager : OntologyManager
        Ontology access + shapes for validation.
    record : SimRunRecord
        The run facts.
    run_number : int, optional
        Force a specific slot (overwrite flow); defaults to the next free
        slot in the specimen folder.
    skip_validation : bool, optional
        Skip SHACL validation (testing / partial-run escape hatch).

    Returns
    -------
    SimRunWriteResult
        Written paths + minted URIs + run number.

    Raises
    ------
    ValueError
        On invalid status or a blocking SHACL violation.
    """
    from dynamat.config import config

    specimen_dir = config.resolve_specimen_dir(record.specimen_id)
    n = run_number if run_number is not None else next_simrun_number(
        specimen_dir, record.specimen_id,
    )
    activity_local = simrun_local_name(record.specimen_id, n)
    result_local = sim_result_local_name(record.specimen_id, n)
    activity_folder = specimen_dir / activity_local

    graph = build_sim_run_graph(
        ontology_manager, record,
        activity_local=activity_local,
        result_local=result_local,
        activity_folder=activity_folder,
    )

    result = rdf_core.validate_graph(
        graph, ontology_manager, skip_validation=skip_validation,
    )
    if result.has_blocking_issues():
        bullets = "\n".join(
            f"  - {v.get_display_message()}" for v in result.violations
        )
        raise ValueError(
            f"SHACL validation blocked SimRun bundle for {record.specimen_id}: "
            f"{result.get_summary()}\n{bullets}"
        )

    activity_folder.mkdir(parents=True, exist_ok=True)
    ttl_path = activity_folder / f"{activity_local}.ttl"
    rdf_core.save_graph(graph, ttl_path)
    ontology_manager.bump_disk_reload_count()
    keep_run_inputs(activity_folder)
    logger.info("Wrote SimRun bundle to %s", ttl_path)

    ns = ontology_manager.namespace_manager
    activity_uri = str(rdf_core.create_instance_uri(activity_local, ns))
    # Surface the run on the specimen form: link it on the specimen TTL.
    link_specimen_simulation(
        ontology_manager, record.specimen_id, record.specimen_uri, activity_uri,
    )

    return SimRunWriteResult(
        ttl_path=ttl_path,
        activity_folder=activity_folder,
        activity_uri=activity_uri,
        result_uri=(
            str(rdf_core.create_instance_uri(result_local, ns))
            if any(a.attach_to == "result" for a in record.artifacts) else None
        ),
        run_number=n,
    )
