"""
Resolve a specimen's SHPB-simulation inputs and report sim-readiness.

Role
----
The portable, dependency-light front half of the SHPB-sim runner. Given a
specimen id it locates the three deck inputs — the FEA mesh k-file, the
active calibrated material card, and the incident-velocity processed
CSV — pulls the material parameters into a
:class:`~dynamat.mechanical.shpb.sim.material_cards.MaterialCardSpec`, and
returns a :class:`ResolvedSimInputs` carrying a readiness verdict
(blocking ``issues`` + non-blocking ``warnings``). It never touches
``ansys.dyna.core`` or the LS-DYNA executable, so it imports and runs in
any environment and is fully unit-testable; the gated
:mod:`...sim.runner` consumes its output to assemble + solve a deck.

Material resolution
-------------------
The material URI is read from the specimen's own ``dyn:hasMaterial``
triple — the canonical individual URI (which uses underscores, e.g.
``dyn:Al6061_T6``; the hyphenated ``rdfs:label`` is display-only and
drives the on-disk calibration slug). It is never reconstructed from a
label or directory name. The active calibration run is found via
:class:`...ontology.query.calibration_browse_queries.CalibrationBrowseQueries`
(``dyn:isActive`` flag); its A/B/n/C **and** its reference strain rate
both come from that one run summary -- the card TTL is parsed once, by a
card-class-agnostic reader, so a newly added card class cannot silently
drop a field here. Density / elastic
modulus come from the material individual's QuantityValue BNodes, as does
Poisson's ratio; a material carrying no ratio falls back to a default with
a warning.

Card applicability
------------------
The deck asks the card for the strain rate its boundary signal imposes.
That rate is worked out from the signal itself (the deformation velocity
over the specimen's shrinking length, :mod:`.applicability`) and checked,
with the strain and T* of the same file, against the ranges the card
applies over (``dyn:hasApplicable*Range``, read with the run summary).  A
signal out of them is a non-blocking warning (``range_warnings``, also in
``warnings``): the run is still ready.

Mesh readiness
--------------
A sim-ready mesh must carry the boundary sets emitted since the P3
``KFileExporter`` upgrade (``*SET_SEGMENT`` on the loading face). Meshes
exported before that upgrade have only a placeholder ``*MAT`` and no sets;
they are flagged as a blocking issue (regenerate). The placeholder
``*MAT`` itself is not a blocker — the runner strips it at deck-assembly
time so the deck owns the calibrated material card.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.material_cards` — the spec produced
- :mod:`dynamat.mechanical.shpb.sim.ic` — the CSV columns checked
- :mod:`dynamat.lattice_generation.io.kfile` — emits the boundary sets
- :mod:`dynamat.ontology.query.calibration_browse_queries` — active card

Ontology Terms
--------------
- ``dyn:hasMaterial`` — specimen → material individual.
- ``dyn:isActive`` / ``dyn:forMaterial`` — active calibration card.
- ``dyn:hasJCYieldStrength`` / ``dyn:hasHardeningConstant`` /
  ``dyn:hasJCHardeningExponent`` / ``dyn:hasStrainRateCoefficient`` — JC
  parameter QV BNodes (A / B / n / C); A and n are gray-zone subproperties.
- ``dyn:hasReferenceStrainRate`` — JC reference strain rate QV BNode.
- ``dyn:hasApplicableStrainRange`` / ``dyn:hasApplicableStrainRateRange`` /
  ``dyn:hasApplicableTstarRange`` — the active card's ranges, read with the
  run summary (``CalibrationRunSummary.applicability``).
- ``dyn:SpecimenModel`` — a mesh bundle's model is typed with one of its
  subclasses (per-specimen ``dyn:ModelInstance``, batch
  ``dyn:MonolithicManufacturingInstance`` / ``LatticeManufacturingInstance``).
- ``dyn:hasFileName`` — names the k-file's node in the bundle's record.
- ``dyn:hasDensity`` / ``dyn:hasElasticModulus`` /
  ``dyn:hasPoissonsRatio`` — material QV BNodes.
- ``qudt:numericValue`` — scalar extraction from each QV BNode.

Public API
----------
- :class:`ResolvedSimInputs`, :class:`MeshCandidate`, :class:`DeckBinding`
- :func:`resolve_specimen_sim_inputs`
- :func:`resolve_material_card_spec`
- :func:`deck_binding`
- :func:`list_batch_mesh_candidates`, :func:`list_specimen_mesh_candidates`
- :func:`source_file`, :func:`mesh_file`
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypedDict

from rdflib import URIRef
from rdflib.namespace import RDF, RDFS

from dynamat.models.constitutive import get_model
from .material_cards import MODEL_SIMPLIFIED_JC, MaterialCardSpec
from .ic import IC_COLUMNS
from ._rdf import DYN, parse_ttl, qv_numeric
from dynamat.ontology.payload_checksum import (
    SAME,
    check_saved_file,
    digest_file,
    processed_file_name,
)

if TYPE_CHECKING:
    from ....models.calibration.io.applicability import ApplicabilityRanges
    from ....ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

#: g/cm^3 -> kg/m^3 (material individual density unit -> spec unit).
_GCC_TO_KG_M3: float = 1000.0
#: Fallback Poisson's ratio when the material individual carries none.
_DEFAULT_POISSON: float = 0.3
#: Keyword that marks a P3-or-later (sim-ready) mesh k-file.
_BOUNDARY_SET_MARKER: str = "*SET_SEGMENT"


@dataclass(frozen=True)
class ResolvedSimInputs:
    """
    Resolved SHPB-simulation inputs for one specimen + readiness verdict.

    Attributes
    ----------
    specimen_id : str
        The specimen folder id as requested.
    specimen_dir : pathlib.Path
        Resolved specimen folder (may not exist — see ``issues``).
    specimen_uri : str or None
        The specimen individual URI (subject of ``dyn:hasMaterial`` in
        the specimen TTL); used by the SimRun writer for lineage.
    material_uri : str or None
        Canonical material individual URI from ``dyn:hasMaterial``.
    material_name : str or None
        Material display name (``dyn:hasMaterialName`` / local name).
    mesh_kfile : pathlib.Path or None
        FEA mesh k-file inside the chosen ModelGen bundle.
    mesh_npz : pathlib.Path or None
        Companion mesh ``.npz`` when present (enables re-export of a
        material-free, sets-bearing mesh for pre-P3 bundles).
    mesh_source : str or None
        Where the mesh came from: ``"specimen"`` (a per-specimen bundle,
        the override), ``"batch"`` (a shared batch-level mesh, resolved via
        the specimen's ``dyn:hasSpecimenBatchID``), or ``None`` when no
        mesh was found.
    mesh_model_uri : str or None
        The mesh model of the chosen bundle, of any ``dyn:SpecimenModel``
        class (``prov:used`` on the simulation activity).
    mesh_file_uri : str or None
        The node of ``mesh_kfile`` in the bundle's record; the run records
        the file it read under it (:func:`mesh_file`).  ``None`` when the
        record does not describe the file.
    jc_card_uri : str or None
        The active ``dyn:JCParameterCard`` URI (``prov:used``).
    jc_card_digest : str or None
        The checksum of that card's values, as read with them
        (:func:`~dynamat.ontology.card_digest.card_value_digest`).
    card_run_name : str or None
        Run folder name of the active card (e.g. ``PINN_SS316_003``).
        Display-only — the batch runner names the calibration a specimen
        will be solved with instead of only flagging that one exists.
    source_test_uri : str or None
        The source SHPB test URI — incident-velocity origin
        (``prov:wasInformedBy``; the file it is read from: :func:`source_file`).
    mesh_has_boundary_sets : bool
        Whether ``mesh_kfile`` carries the P3 boundary sets.
    material_spec : MaterialCardSpec or None
        Deck-ready material card from the active calibration run.
    processed_csv : pathlib.Path or None
        Processed SHPB CSV holding the incident-velocity IC.
    issues : list of str
        Blocking readiness problems — non-empty means not runnable.
    warnings : list of str
        Non-blocking notes (e.g. defaulted Poisson, missing reference
        strain rate, the range warnings below).
    card_ranges : ApplicabilityRanges or None
        The ranges the active card applies over; ``None`` when it states
        none (or there is no card).  The deck's comment header names them.
    range_warnings : tuple of str
        Where the boundary signal leaves *card_ranges*
        (:func:`~.applicability.boundary_warnings`); empty when in range
        or not checked.  Also in ``warnings``.
    """

    specimen_id: str
    specimen_dir: Path
    specimen_uri: str | None = None
    material_uri: str | None = None
    material_name: str | None = None
    mesh_kfile: Path | None = None
    mesh_npz: Path | None = None
    mesh_source: str | None = None
    mesh_model_uri: str | None = None
    mesh_file_uri: str | None = None
    jc_card_uri: str | None = None
    jc_card_digest: str | None = None
    card_run_name: str | None = None
    source_test_uri: str | None = None
    mesh_has_boundary_sets: bool = False
    material_spec: MaterialCardSpec | None = None
    processed_csv: Path | None = None
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    card_ranges: "ApplicabilityRanges | None" = None
    range_warnings: tuple[str, ...] = ()

    @property
    def is_ready(self) -> bool:
        """True when no blocking issue was recorded."""
        return not self.issues


@dataclass(frozen=True)
class MeshCandidate:
    """
    One FEA mesh bundle a specimen can be solved against.

    Attributes
    ----------
    bundle : pathlib.Path
        The ``*_ModelGen_NNN`` bundle directory.
    model_uri : str or None
        The mesh model inside the bundle, of any ``dyn:SpecimenModel`` class
        (``prov:used`` on the run; lets provenance distinguish batch vs
        specimen origin later).
    source : str
        ``"batch"`` (shared batch-level variant) or ``"specimen"``
        (per-specimen override).
    has_sets : bool
        The mesh k-file carries the P3 boundary sets (sim-ready).
    label : str
        Display / legend label — the mesh model name (k-file stem), or the
        bundle folder name when no k-file is present.
    """

    bundle: Path
    model_uri: str | None
    source: str
    has_sets: bool
    label: str


class SpecimenMaterial(NamedTuple):
    """A specimen's URI and its ``dyn:hasMaterial`` link, read from its TTL.

    Tuple-compatible, so callers may still unpack it positionally. Any field
    is ``None`` when the corresponding triple is absent.
    """

    specimen_uri: str | None
    material_uri: str | None
    material_name: str | None


def _read_specimen_material(
    om: "OntologyManager", specimen_dir: Path, specimen_id: str,
) -> SpecimenMaterial:
    """Read the specimen URI + ``dyn:hasMaterial`` (+ name) from a TTL.

    Parses the specimen's ``*_specimen.ttl`` into a private graph rather
    than the central index — specimens are user data, not catalog
    individuals. Any field of the returned :class:`SpecimenMaterial` may be
    ``None`` when absent.
    """
    _NONE = SpecimenMaterial(None, None, None)
    ttl = next(specimen_dir.glob("*_specimen.ttl"), None)
    if ttl is None:
        return _NONE
    g = parse_ttl(ttl)
    if g is None:
        return _NONE

    specimen_uri: str | None = None
    material_uri: str | None = None
    for subj, _, obj in g.triples((None, DYN.hasMaterial, None)):
        if isinstance(obj, URIRef):
            specimen_uri = str(subj)
            material_uri = str(obj)
            break
    if material_uri is None:
        return _NONE

    name: str | None = None
    for nm in om.graph.objects(URIRef(material_uri), DYN.hasMaterialName):
        name = str(nm)
        break
    if name is None:
        from ....ontology.core.namespace_manager import NamespaceManager
        name = NamespaceManager.extract_local_name(material_uri)
    return SpecimenMaterial(specimen_uri, material_uri, name)


def _mesh_nodes(
    om: "OntologyManager", bundle_ttl: Path | None, kfile: Path | None,
) -> tuple[str | None, str | None]:
    """
    Name the mesh model a ModelGen bundle's record describes, and its k-file's node.

    The model is the subject typed with any ``dyn:SpecimenModel`` class the
    ontology defines: a specimen's ``dyn:ModelInstance`` and a batch's
    manufacturing instance alike.  (Until 2026-12-22 only
    ``dyn:ModelInstance`` was matched, so a simulation on a batch mesh
    recorded no mesh.)  The k-file's node is the subject whose
    ``dyn:hasFileName`` is the k-file's name.

    Returns
    -------
    model_uri, kfile_uri : str or None
        Either is ``None`` when the record is absent or does not say.
    """
    g = parse_ttl(bundle_ttl) if bundle_ttl is not None else None
    if g is None:
        return None, None
    classes = set(om.graph.transitive_subjects(RDFS.subClassOf, DYN.SpecimenModel))
    models = sorted(str(s) for s, cls in g.subject_objects(RDF.type)
                    if cls in classes and isinstance(s, URIRef))
    kfiles = sorted(str(s) for s, name in g.subject_objects(DYN.hasFileName)
                    if kfile is not None and str(name) == kfile.name and isinstance(s, URIRef))
    return (models[0] if models else None), (kfiles[0] if kfiles else None)


def _source_test_uri(specimen_dir: Path) -> str | None:
    """The SHPB test URI from the specimen's ``*_SHPBTest.ttl``.

    Matches the subject whose URI local-name ends with ``SHPBTest`` (the
    naming convention) rather than a specific test class, so elastic /
    compression / tension variants all resolve.
    """
    ttl = next(specimen_dir.glob("*_SHPBTest.ttl"), None)
    if ttl is None:
        return None
    g = parse_ttl(ttl)
    if g is None:
        return None
    from rdflib.namespace import RDF

    for s in g.subjects(RDF.type, None):
        if isinstance(s, URIRef) and str(s).endswith("SHPBTest"):
            return str(s)
    return None


def source_file(resolved: "ResolvedSimInputs") -> tuple[dict[str, str], str | None]:
    """
    Name the processed file a run reads its incident velocity from, and its analysis.

    Call it as the deck is built: the file can be replaced by a new
    analysis while the solver runs.

    Parameters
    ----------
    resolved : ResolvedSimInputs
        The run's inputs.

    Returns
    -------
    files : dict of str to str
        The file's node -> its checksum; empty without a file or a test.
    analysis_uri : str or None
        The analysis that made it; ``None`` when the test's record does not
        describe this version.
    """
    path, test_uri = resolved.processed_csv, resolved.source_test_uri
    if path is None or test_uri is None:
        return {}, None
    test_name = test_uri.rsplit("#", 1)[-1]
    digest = digest_file(path)
    files = {str(DYN[processed_file_name(test_name, "csv", digest)]): digest}
    record = path.parents[1] / f"{path.stem.removesuffix('_processed')}.ttl"
    if check_saved_file(path, record) != SAME:
        return files, None
    analysis = parse_ttl(record).value(DYN[test_name], DYN.hasAnalysis)
    return files, str(analysis) if analysis is not None else None


def mesh_file(resolved: "ResolvedSimInputs") -> dict[str, str]:
    """
    Name the mesh file a run reads, with its checksum.

    Call it as the deck is built, like :func:`source_file`: the mesh can
    be generated again in place.

    Returns
    -------
    dict of str to str
        The k-file's node -> its checksum; empty without a k-file or when
        the bundle's record does not describe it.
    """
    if resolved.mesh_kfile is None or resolved.mesh_file_uri is None:
        return {}
    return {resolved.mesh_file_uri: digest_file(resolved.mesh_kfile)}


class CardProvenance(TypedDict, total=False):
    """Out-param sink for :func:`resolve_material_card_spec` provenance.

    ``card_uri`` is the active calibration card's URI, surfaced for the
    simulation activity's ``prov:used`` link, and ``card_digest`` the
    checksum of its values as they were read for the deck. ``run_name`` is
    that card's run folder name, shown in the batch runner's Card column so
    the table names *which* calibration a specimen will be solved with
    rather than just reporting that one exists. ``applicability`` is the
    ranges the card applies over, absent when it states none. All absent
    when no active card.
    """

    card_uri: str
    card_digest: str
    run_name: str
    applicability: "ApplicabilityRanges"


class DeckBinding(NamedTuple):
    """How a calibration model binds to an FEA deck card.

    Attributes
    ----------
    model : str
        Deck-builder key — :data:`MODEL_SIMPLIFIED_JC` for the
        Johnson-Cook family, otherwise the constitutive model's own
        registry key (Zerilli-Armstrong builds ``*MAT_065``).
    param_keys : tuple of str
        Parameters the builder requires. Johnson-Cook binds to
        ``*MAT_SIMPLIFIED_JOHNSON_COOK``, which has no thermal-softening
        term, so it needs only ``A/B/n/C`` — ``m`` may be absent from the
        card without blocking a deck. Every other family needs its full
        parameter set.
    """

    model: str
    param_keys: tuple[str, ...]


def deck_binding(model_key: str) -> DeckBinding:
    """Deck-builder key + required parameters for a calibration model.

    The single source for "which parameters must a card carry to be
    usable as an FEA material card". :func:`resolve_material_card_spec`
    consults it to decide whether an active card is deck-ready; the
    Model Browser's promote action consults it to refuse promoting a
    card the deck builder would later reject — the two must not drift,
    or the browser shows an active card while the runner reports none.

    Parameters
    ----------
    model_key : str
        Constitutive-registry key (``"johnson_cook"`` /
        ``"zerilli_armstrong_bcc"`` / ...).

    Returns
    -------
    DeckBinding

    Raises
    ------
    KeyError
        When *model_key* is not in the constitutive registry.
    """
    cal_model = get_model(model_key)
    if cal_model.family == "johnson_cook":
        return DeckBinding(MODEL_SIMPLIFIED_JC, ("A", "B", "n", "C"))
    return DeckBinding(cal_model.key, tuple(cal_model.param_names))


def resolve_material_card_spec(
    om: "OntologyManager",
    material_uri: str,
    *,
    mid: int = 1,
    warnings: list[str] | None = None,
    issues: list[str] | None = None,
    provenance: CardProvenance | None = None,
) -> MaterialCardSpec | None:
    """
    Build a deck-ready :class:`MaterialCardSpec` from a material's active card.

    Locates the active calibration run for *material_uri*, reads its JC
    parameters + reference strain rate off the run summary, and pulls
    density / elastic modulus / Poisson from the material individual.
    Non-fatal gaps (missing Poisson) are appended to *warnings* and
    filled with defaults; fatal gaps (no active card, missing JC
    parameters, missing reference strain rate, missing density /
    modulus) append to *issues* and return ``None``.

    A missing reference strain rate is deliberately fatal rather than
    defaulted: it scales the flow stress (MAT_065 feeds
    ``ln(edot/e0)`` straight into the thermal exponent), so substituting
    a placeholder changes the simulated physics instead of degrading a
    cosmetic field.

    Parameters
    ----------
    om : OntologyManager
        Provides the central graph (material props) + namespace + the
        calibration-browse query.
    material_uri : str
        Canonical material individual URI (prefixed or full).
    mid : int, optional
        Material id for the card — must match the mesh ``*PART`` mid.
    warnings : list of str, optional
        Sink for non-blocking notes; created when omitted.
    issues : list of str, optional
        Sink for blocking reasons; created when omitted. Populated
        alongside a ``None`` return so the caller can surface *why* the
        card was unusable rather than a generic message.
    provenance : dict of str, optional
        When given, ``provenance['card_uri']`` is set to the active
        card's URI (for the simulation activity's ``prov:used``).

    Returns
    -------
    MaterialCardSpec or None
        The deck-ready spec, or ``None`` when a blocking input is absent.
    """
    from ....ontology.query.calibration_browse_queries import CalibrationBrowseQueries

    warnings = warnings if warnings is not None else []
    issues = issues if issues is not None else []

    runs = CalibrationBrowseQueries(om).list_runs_for_material(material_uri)
    active = [r for r in runs if r.is_active]
    if not active:
        logger.info("No active calibration card for %s", material_uri)
        return None
    if len(active) > 1:
        warnings.append(
            f"{len(active)} active calibration cards for {material_uri}; "
            f"using {active[0].run_name}"
        )
    run = active[0]
    if provenance is not None:
        if getattr(run, "card_uri", None):
            provenance["card_uri"] = run.card_uri
        if getattr(run, "card_digest", None):
            provenance["card_digest"] = run.card_digest
        if getattr(run, "run_name", None):
            provenance["run_name"] = run.run_name
        if getattr(run, "applicability", None):
            provenance["applicability"] = run.applicability

    # Map the calibration model to the FEA deck card (see deck_binding:
    # Johnson-Cook feeds the simplified-JC card, everything else its own
    # builder key with the full parameter set).
    jc = run.jc_params
    model_key = getattr(run, "model_key", "johnson_cook")
    fea_model, param_keys = deck_binding(model_key)

    missing = [k for k in param_keys if jc.get(k) is None]
    if missing:
        logger.info(
            "Active card %s missing %s params %s",
            run.run_name, model_key, missing,
        )
        return None

    # Read off the run summary -- the one card-class-agnostic reader (see
    # CalibrationBrowseQueries).  Never re-parse the card here: a second
    # reader with its own card-class list is what silently defaulted every
    # dyn:ZAEnsembleParameterCard deck to 1.0 /s.
    ref_rate = run.reference_strain_rate
    if ref_rate is None or ref_rate <= 0.0:
        # Blocking, not a defaulted warning.  The reference rate scales the
        # flow stress (MAT_065 puts ln(edot/e0) straight in the thermal
        # exponent), so a substituted 1.0 silently changes the physics
        # rather than degrading a cosmetic field.
        msg = (
            f"Active card {run.run_name} carries no reference strain rate "
            f"(dyn:hasReferenceStrainRate); refusing to substitute a default"
        )
        logger.info(msg)
        issues.append(msg)
        return None

    resolved = str(om.namespace_manager.resolve_prefixed_uri(material_uri))
    mat = URIRef(resolved)
    density_gcc = qv_numeric(om.graph, mat, DYN.hasDensity)
    e_mpa = qv_numeric(om.graph, mat, DYN.hasElasticModulus)
    poisson = qv_numeric(om.graph, mat, DYN.hasPoissonsRatio)

    if density_gcc is None or e_mpa is None:
        logger.info(
            "Material %s missing density (%s) or modulus (%s)",
            material_uri, density_gcc, e_mpa,
        )
        return None
    if poisson is None:
        warnings.append(
            f"Material {material_uri} has no Poisson's ratio; "
            f"defaulting to {_DEFAULT_POISSON}"
        )
        poisson = _DEFAULT_POISSON

    name = None
    for nm in om.graph.objects(mat, DYN.hasMaterialName):
        name = str(nm)
        break
    title = f"{name or material_uri} ({run.run_name})"

    return MaterialCardSpec(
        mid=mid,
        name=title,
        density_kg_m3=density_gcc * _GCC_TO_KG_M3,
        youngs_modulus_mpa=e_mpa,
        poisson_ratio=poisson,
        params={k: jc[k] for k in param_keys},
        reference_strain_rate=ref_rate,
        model=fea_model,
    )


def _select_model_bundle(
    folder: Path, bundle_name: str | None,
) -> Path | None:
    """Pick a ModelGen bundle directory (named, else highest-numbered)."""
    bundles = sorted(
        p for p in folder.glob("*_ModelGen_*") if p.is_dir()
    )
    if not bundles:
        return None
    if bundle_name is not None:
        for b in bundles:
            if b.name == bundle_name:
                return b
        return None
    return bundles[-1]


def _classify_mesh_source(bundle: Path, specimen_dir: Path) -> str:
    """``"specimen"`` when *bundle* sits under *specimen_dir*, else ``"batch"``."""
    try:
        bundle.resolve().relative_to(specimen_dir.resolve())
        return "specimen"
    except ValueError:
        return "batch"


def _specimen_batch_dir(om: "OntologyManager", specimen_dir: Path) -> Path | None:
    """Resolve the batch folder for a specimen via ``dyn:hasSpecimenBatchID``.

    Reads the batch link from the specimen TTL and maps it to its on-disk
    batch folder (``batches/{BatchLocalName}/``). Returns ``None`` when the
    specimen has no batch link or the batch folder is absent. Used to fall
    back to a shared batch-level mesh when the specimen has no per-specimen
    bundle of its own.
    """
    from dynamat.config import config
    from ....ontology.core.namespace_manager import NamespaceManager

    ttl = next(specimen_dir.glob("*_specimen.ttl"), None)
    if ttl is None:
        return None
    g = parse_ttl(ttl)
    if g is None:
        return None
    batch_uri: str | None = None
    for _, _, obj in g.triples((None, DYN.hasSpecimenBatchID, None)):
        if isinstance(obj, URIRef):
            batch_uri = str(obj)
            break
    if batch_uri is None:
        return None
    batch_local = NamespaceManager.extract_local_name(batch_uri)
    batch_dir = config.resolve_batch_dir(batch_local)
    return batch_dir if batch_dir.exists() else None


def _mesh_candidate(om: "OntologyManager", bundle: Path, source: str) -> MeshCandidate:
    """Build a :class:`MeshCandidate` from a ModelGen bundle directory."""
    kfile = next(bundle.glob("*_Model_*.k"), None)
    has_sets = False
    if kfile is not None:
        try:
            has_sets = _BOUNDARY_SET_MARKER in kfile.read_text(errors="ignore")
        except OSError as exc:
            logger.warning("Could not read mesh k-file %s: %s", kfile, exc)
    model_uri, _ = _mesh_nodes(om, next(bundle.glob("*_ModelGen_*.ttl"), None), kfile)
    label = kfile.stem if kfile is not None else bundle.name
    return MeshCandidate(
        bundle=bundle, model_uri=model_uri, source=source,
        has_sets=has_sets, label=label,
    )


def list_batch_mesh_candidates(
    om: "OntologyManager", batch_uri: str,
) -> list[MeshCandidate]:
    """
    Every ``*_ModelGen_*`` mesh variant of a batch, sorted (source ``"batch"``).

    Populates the FEA Batch Runner's mesh-variant panel — the shared meshes
    that apply to all of the batch's specimens. Empty when the batch folder
    is absent or has no mesh bundles.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology, used to resolve the batch folder.
    batch_uri : str
        URI of the ``dyn:SpecimenBatchID`` whose mesh variants are listed;
        accepted either prefixed or absolute.

    Returns
    -------
    list of MeshCandidate
        Sorted candidates with ``source="batch"``; empty when none exist.
    """
    from dynamat.config import config
    from ....ontology.core.namespace_manager import NamespaceManager

    try:
        resolved = str(om.namespace_manager.resolve_prefixed_uri(batch_uri))
    except Exception:  # noqa: BLE001 - fall back to the raw value
        resolved = batch_uri
    batch_dir = config.resolve_batch_dir(NamespaceManager.extract_local_name(resolved))
    if not batch_dir.exists():
        return []
    return [
        _mesh_candidate(om, b, "batch")
        for b in sorted(batch_dir.glob("*_ModelGen_*")) if b.is_dir()
    ]


def list_specimen_mesh_candidates(
    om: "OntologyManager", specimen_id: str,
) -> list[MeshCandidate]:
    """
    A specimen's run candidates, batch variants first then specimen overrides.

    The batch-level variants (via the specimen's ``dyn:hasSpecimenBatchID``)
    are listed first, then the specimen's own ``*_ModelGen_*`` overrides — the
    order the runner solves them in (assigning SimRun slots first-come). Used
    by the runner to expand a specimen into its (specimen, mesh) run set.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology, used to resolve the specimen and its batch.
    specimen_id : str
        Specimen identifier, e.g. ``"DYNML-SS316A356-0001"``.

    Returns
    -------
    list of MeshCandidate
        Batch variants (``source="batch"``) followed by specimen overrides
        (``source="specimen"``), in the order the runner solves them.
    """
    from dynamat.config import config

    specimen_dir = config.resolve_specimen_dir(specimen_id)
    candidates: list[MeshCandidate] = []
    batch_dir = _specimen_batch_dir(om, specimen_dir)
    if batch_dir is not None:
        candidates += [
            _mesh_candidate(om, b, "batch")
            for b in sorted(batch_dir.glob("*_ModelGen_*")) if b.is_dir()
        ]
    if specimen_dir.exists():
        candidates += [
            _mesh_candidate(om, b, "specimen")
            for b in sorted(specimen_dir.glob("*_ModelGen_*")) if b.is_dir()
        ]
    return candidates


def resolve_specimen_sim_inputs(
    om: "OntologyManager",
    specimen_id: str,
    *,
    bundle_name: str | None = None,
    mesh_bundle: Path | None = None,
    mid: int = 1,
) -> ResolvedSimInputs:
    """
    Resolve every SHPB-sim input for *specimen_id* and verdict readiness.

    Locates the specimen folder, its FEA mesh bundle, the active material
    card, and the incident-velocity CSV, recording each missing or
    not-sim-ready piece as a blocking ``issue`` (or non-blocking
    ``warning``). Pure filesystem + RDF reads — no ``ansys`` / LS-DYNA.

    Parameters
    ----------
    om : OntologyManager
        Ontology access for material resolution.
    specimen_id : str
        Specimen folder id, e.g. ``DYNML-A356-0001``.
    bundle_name : str, optional
        Specific ``*_ModelGen_NNN`` bundle to use; defaults to the
        highest-numbered bundle in the specimen folder.
    mesh_bundle : pathlib.Path, optional
        Exact ModelGen bundle directory to use, bypassing auto-select.
        ``mesh_source`` is derived from the path (under the specimen folder
        → ``"specimen"``, else ``"batch"``). Takes precedence over
        ``bundle_name``; the runner passes one per candidate mesh when a
        specimen is solved against multiple meshes.
    mid : int, optional
        Material id for the card — must match the mesh ``*PART`` mid.

    Returns
    -------
    ResolvedSimInputs
        Resolved paths + spec + readiness verdict (``is_ready`` /
        ``issues`` / ``warnings``).
    """
    from dynamat.config import config

    issues: list[str] = []
    warnings: list[str] = []

    specimen_dir = config.resolve_specimen_dir(specimen_id)
    if not specimen_dir.exists():
        issues.append(f"Specimen folder not found: {specimen_dir}")
        return ResolvedSimInputs(
            specimen_id=specimen_id, specimen_dir=specimen_dir, issues=issues,
        )

    specimen_uri, material_uri, material_name = _read_specimen_material(
        om, specimen_dir, specimen_id,
    )
    if material_uri is None:
        issues.append("Specimen TTL has no dyn:hasMaterial")

    # Mesh bundle. An explicit mesh_bundle wins (the runner targets each
    # candidate); otherwise prefer a per-specimen override, then fall back
    # to the specimen's shared batch-level mesh (via hasSpecimenBatchID).
    mesh_kfile: Path | None = None
    mesh_npz: Path | None = None
    mesh_model_uri: str | None = None
    mesh_file_uri: str | None = None
    mesh_source: str | None = None
    has_sets = False
    bundle: Path | None = None
    if mesh_bundle is not None:
        cand = Path(mesh_bundle)
        if cand.is_dir():
            bundle = cand
            mesh_source = _classify_mesh_source(cand, specimen_dir)
        else:
            issues.append(f"Mesh bundle not found: {cand}")
    else:
        bundle = _select_model_bundle(specimen_dir, bundle_name)
        if bundle is not None:
            mesh_source = "specimen"
        else:
            batch_dir = _specimen_batch_dir(om, specimen_dir)
            if batch_dir is not None:
                bundle = _select_model_bundle(batch_dir, bundle_name)
                if bundle is not None:
                    mesh_source = "batch"
    if bundle is None:
        if mesh_bundle is None:
            issues.append(
                "No FEA mesh bundle (specimen or batch *_ModelGen_NNN) — "
                "generate a mesh first"
                if bundle_name is None
                else f"ModelGen bundle not found: {bundle_name}"
            )
        # An explicit-but-missing mesh_bundle already recorded its own issue.
    else:
        mesh_kfile = next(bundle.glob("*_Model_*.k"), None)
        mesh_npz = next(bundle.glob("*.npz"), None)
        mesh_model_uri, mesh_file_uri = _mesh_nodes(
            om, next(bundle.glob("*_ModelGen_*.ttl"), None), mesh_kfile,
        )
        if mesh_kfile is None:
            issues.append(f"Mesh bundle {bundle.name} has no *_Model_*.k file")
        else:
            try:
                text = mesh_kfile.read_text(errors="ignore")
            except OSError as exc:
                text = ""
                issues.append(f"Could not read mesh k-file {mesh_kfile}: {exc}")
            has_sets = _BOUNDARY_SET_MARKER in text
            if not has_sets:
                issues.append(
                    f"Mesh {mesh_kfile.name} lacks boundary sets "
                    f"({_BOUNDARY_SET_MARKER}); regenerate the mesh (P3+)"
                    + ("" if mesh_npz is None else " — npz present, re-exportable")
                )

    # Material card.
    spec: MaterialCardSpec | None = None
    card_provenance: CardProvenance = {}
    if material_uri is not None:
        before = len(issues)
        spec = resolve_material_card_spec(
            om, material_uri, mid=mid, warnings=warnings, issues=issues,
            provenance=card_provenance,
        )
        if spec is None and len(issues) == before:
            issues.append(
                f"No usable active calibration card for material {material_uri}"
            )

    # Source SHPB test (incident-velocity origin).
    source_test_uri = _source_test_uri(specimen_dir)

    # Incident-velocity CSV.
    processed_csv = next(
        specimen_dir.glob("processed/*_SHPBTest_processed.csv"), None,
    )
    range_warnings: tuple[str, ...] = ()
    card_ranges = card_provenance.get("applicability")
    if processed_csv is None:
        issues.append("No processed SHPB CSV (processed/*_SHPBTest_processed.csv)")
    else:
        missing_cols = _missing_ic_columns(processed_csv)
        if missing_cols:
            issues.append(
                f"{processed_csv.name} missing IC columns {missing_cols}; "
                f"re-process the test"
            )
        elif spec is not None and card_ranges:
            # The strain rate the deck will impose, against the card's ranges.
            from .applicability import boundary_warnings
            from .runner import specimen_geometry

            height_mm, _area = specimen_geometry(specimen_dir)
            range_warnings = boundary_warnings(
                om, card_ranges, processed_csv, height_mm, material_uri)
            warnings.extend(range_warnings)

    return ResolvedSimInputs(
        specimen_id=specimen_id,
        specimen_dir=specimen_dir,
        specimen_uri=specimen_uri,
        material_uri=material_uri,
        material_name=material_name,
        mesh_kfile=mesh_kfile,
        mesh_npz=mesh_npz,
        mesh_source=mesh_source,
        mesh_model_uri=mesh_model_uri,
        mesh_file_uri=mesh_file_uri,
        jc_card_uri=card_provenance.get("card_uri"),
        jc_card_digest=card_provenance.get("card_digest"),
        card_run_name=card_provenance.get("run_name"),
        source_test_uri=source_test_uri,
        mesh_has_boundary_sets=has_sets,
        material_spec=spec,
        processed_csv=processed_csv,
        issues=issues,
        warnings=warnings,
        card_ranges=card_ranges,
        range_warnings=range_warnings,
    )


def _missing_ic_columns(processed_csv: Path) -> list[str]:
    """Return the incident-velocity columns absent from *processed_csv*.

    Reads only the header, so the check stays cheap.  Returns the empty
    list when both required columns are present, or both column names when
    the file cannot be read.
    """
    import pandas as pd

    try:
        names = set(pd.read_csv(processed_csv, nrows=0).columns)
    except (OSError, ValueError) as exc:  # ValueError: an empty or undecodable file
        logger.warning("Could not read the columns of %s: %s", processed_csv, exc)
        names = set()
    return [c for c in IC_COLUMNS if c not in names]
