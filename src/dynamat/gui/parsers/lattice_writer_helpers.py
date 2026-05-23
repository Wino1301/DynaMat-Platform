"""
Shared helpers for the lattice-generation writers.

Role
----
Common plumbing between :class:`GeometryDesignWriter`,
:class:`ManufacturingModelWriter`, and :class:`FEAModelWriter`:

- URI ↔ Python-string mapping via ``dyn:hasCodeName`` on enum
  individuals (LatticeType, StrutRasterizer, SymmetryMode,
  LatticeExportFormat)
- Sequential ``_model_{XXX}.ttl`` discovery for naming new instance
  files inside a specimen / batch folder
- Form-data builders that translate :class:`LatticeConfig` /
  :class:`MonolithicConfig` into the ``{property_uri: value}`` dicts
  consumed by :func:`rdf_core.add_value_to_graph`
- Shape-URI ↔ pipeline string mapping for the FEA writer
  (:class:`dyn:CubicShape` → ``"block"``,
  :class:`dyn:CylindricalShape` → ``"cylinder"``)

Ontology Terms
--------------
- :class:`dyn:LatticeType`, :class:`dyn:StrutRasterizer`,
  :class:`dyn:SymmetryMode`, :class:`dyn:LatticeExportFormat` —
  enum classes whose individuals carry ``dyn:hasCodeName``
- :class:`dyn:Shape` — :class:`dyn:CubicShape` /
  :class:`dyn:CylindricalShape` /
  :class:`dyn:DogboneShape`; mapped to pipeline strings by URI
  rather than ``hasCodeName`` (existing individuals predate the
  annotation property)

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — value dispatcher these helpers
  feed
- :mod:`dynamat.lattice_generation.config` — source configs
- :mod:`dynamat.lattice_generation.monolithic.config` — monolithic
  configs
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdflib import Literal, URIRef
from rdflib.namespace import RDF

logger = logging.getLogger(__name__)

# Local-name suffix for hasCodeName lookup. Used in SPARQL-like
# walks via ontology_manager.graph triples.
_DYN_NS = "https://dynamat.utep.edu/ontology#"

# Shape URI → pipeline string. Existing shape individuals predate the
# dyn:hasCodeName annotation property (see decision D9), so we hard-code
# the mapping here rather than reading it from the ontology.
SHAPE_URI_TO_PIPELINE: dict[str, str] = {
    f"{_DYN_NS}CubicShape": "block",
    f"{_DYN_NS}CylindricalShape": "cylinder",
    # DogboneShape unsupported by the lattice pipeline — raise on lookup.
}

# Inverse: pipeline string → shape URI, for the design / instance writers
# that need to emit `dyn:hasInstanceShape` triples from a Python string.
PIPELINE_TO_SHAPE_URI: dict[str, str] = {v: k for k, v in SHAPE_URI_TO_PIPELINE.items()}


# Topology family membership by full URI.  Mirrors the visibility-constraint
# split in gui_geometry_design_rules.ttl (design_c001 / c002).  Used by the
# GUI writer to decide whether strut-family default fills (e.g. zero node
# radius) belong on the saved design.
TPMS_LATTICE_TYPE_URIS: frozenset[str] = frozenset({
    f"{_DYN_NS}GyroidLattice",
    f"{_DYN_NS}SchwarzPLattice",
    f"{_DYN_NS}BCCLattice",
    f"{_DYN_NS}FCCLattice",
})
STRUT_LATTICE_TYPE_URIS: frozenset[str] = frozenset({
    f"{_DYN_NS}SimpleCubicLattice",
    f"{_DYN_NS}MonoclinicPLattice",
    f"{_DYN_NS}MonoclinicCLattice",
})


# ----------------------------------------------------------------------
# URI lookups via dyn:hasCodeName
# ----------------------------------------------------------------------

def code_name_to_uri(
    code_name: str, enum_class_uri: str, ontology_graph,
) -> URIRef:
    """
    Resolve a Python string literal to its enum-individual URI.

    Walks the ontology graph for an individual of class ``enum_class_uri``
    whose ``dyn:hasCodeName`` literal equals ``code_name``. Used to
    convert pipeline strings (``"gyroid"``, ``"capsule_sdf"``,
    ``"octant"``, ``"kfile"``) to their corresponding ontology
    individuals.

    Parameters
    ----------
    code_name : str
        Pipeline-side literal — the value of ``dyn:hasCodeName`` on
        the target individual.
    enum_class_uri : str
        Full URI of the enum class (e.g. ``"dyn:LatticeType"``
        expanded).
    ontology_graph : rdflib.Graph
        Graph carrying both the class declarations and the individuals
        with ``hasCodeName`` annotations.

    Returns
    -------
    rdflib.URIRef
        URI of the matching individual.

    Raises
    ------
    ValueError
        When no individual of the given class has the given code
        name. The caller is at fault — the pipeline emitted a string
        for which no ontology individual exists.
    """
    code_name_pred = URIRef(_DYN_NS + "hasCodeName")
    class_ref = URIRef(enum_class_uri)
    literal = Literal(code_name)

    for subject, _, _ in ontology_graph.triples((None, code_name_pred, literal)):
        # Confirm the subject is of the requested class
        if (subject, RDF.type, class_ref) in ontology_graph:
            return subject

    raise ValueError(
        f"No individual of class {enum_class_uri} has hasCodeName={code_name!r}. "
        f"Either the ontology is missing the individual or the pipeline "
        f"string is wrong."
    )


def topology_to_uri(topology_type: str, ontology_graph) -> URIRef:
    """Resolve a Python topology string (``"gyroid"`` etc.) to a :class:`dyn:LatticeType` URI."""
    return code_name_to_uri(topology_type, _DYN_NS + "LatticeType", ontology_graph)


def rasterizer_to_uri(rasterizer: str, ontology_graph) -> URIRef:
    """Resolve a Python rasterizer string (``"bresenham"`` etc.) to a :class:`dyn:StrutRasterizer` URI."""
    return code_name_to_uri(rasterizer, _DYN_NS + "StrutRasterizer", ontology_graph)


def symmetry_to_uri(symmetry: str, ontology_graph) -> URIRef:
    """Resolve a Python symmetry string (``"full"`` etc.) to a :class:`dyn:SymmetryMode` URI."""
    return code_name_to_uri(symmetry, _DYN_NS + "SymmetryMode", ontology_graph)


def export_format_to_uri(fmt: str, ontology_graph) -> URIRef:
    """Resolve a Python format string (``"kfile"`` etc.) to a :class:`dyn:LatticeExportFormat` URI."""
    return code_name_to_uri(fmt, _DYN_NS + "LatticeExportFormat", ontology_graph)


def shape_uri_to_pipeline(shape_uri: str, ns_manager=None) -> str:
    """
    Map a :class:`dyn:Shape` URI to the lattice pipeline's specimen-shape string.

    Accepts both full and prefixed URI forms. When *ns_manager* is
    supplied, prefixed inputs (``"dyn:CubicShape"``) are resolved
    through it before lookup; otherwise the input is checked directly
    against the full-URI table and falls back to a textual ``dyn:``
    prefix expansion so callers without an ``ns_manager`` keep working.

    Parameters
    ----------
    shape_uri : str
        Full URI (``"https://dynamat.utep.edu/ontology#CubicShape"``)
        or prefixed form (``"dyn:CubicShape"``).
    ns_manager : NamespaceManager, optional
        Platform namespace registry; when present, used to expand the
        prefixed form.

    Returns
    -------
    str
        Pipeline-side specimen shape (``"block"`` or ``"cylinder"``).

    Raises
    ------
    ValueError
        When *shape_uri* (after resolution) is not in the supported
        mapping. Defaults to flagging ``DogboneShape`` and any
        unrecognised URI.
    """
    # Try the table directly first — handles full-URI inputs.
    if shape_uri in SHAPE_URI_TO_PIPELINE:
        return SHAPE_URI_TO_PIPELINE[shape_uri]

    # Resolve via the namespace registry when available.
    if ns_manager is not None:
        try:
            # Cast to plain str: ``ns_manager.resolve_prefixed_uri`` returns
            # ``rdflib.URIRef``, but ``SHAPE_URI_TO_PIPELINE`` is keyed by
            # str. ``URIRef in dict_of_str`` is False because rdflib
            # overrides ``URIRef.__hash__`` — without the cast the lookup
            # below would silently miss every entry.
            resolved = str(ns_manager.resolve_prefixed_uri(shape_uri))
        except Exception:
            resolved = shape_uri
    elif ":" in shape_uri and not shape_uri.startswith(("http://", "https://")):
        # Fallback for the common dyn: prefix when no ns_manager was
        # supplied; keeps callers in the lattice writers working.
        prefix, _, local = shape_uri.partition(":")
        if prefix == "dyn":
            resolved = _DYN_NS + local
        else:
            resolved = shape_uri
    else:
        resolved = shape_uri

    if resolved in SHAPE_URI_TO_PIPELINE:
        return SHAPE_URI_TO_PIPELINE[resolved]
    raise ValueError(
        f"Shape URI {shape_uri!r} is not supported by the lattice pipeline. "
        f"Supported: {sorted(SHAPE_URI_TO_PIPELINE)}"
    )


def pipeline_to_shape_uri(pipeline_shape: str) -> str:
    """Inverse of :func:`shape_uri_to_pipeline`. Returns a full URI string."""
    try:
        return PIPELINE_TO_SHAPE_URI[pipeline_shape]
    except KeyError:
        raise ValueError(
            f"Pipeline shape {pipeline_shape!r} has no Shape URI mapping. "
            f"Supported: {sorted(PIPELINE_TO_SHAPE_URI)}"
        )


# ----------------------------------------------------------------------
# Sequential model number discovery
# ----------------------------------------------------------------------

_MODEL_PATTERN = re.compile(r"_model_(\d{3})\.ttl$")


def next_model_number(folder: Path, base_id: str) -> int:
    """
    Find the next available ``_model_{XXX}`` counter for ``base_id``.

    Scans ``folder`` for files named ``{base_id}_model_{NNN}.ttl`` and
    returns the smallest unused 3-digit integer >= 1.

    Parameters
    ----------
    folder : Path
        Directory to scan; created if missing (returns 1 in that case).
    base_id : str
        Prefix of the ttl filenames (e.g. ``"DYNML-A356-00001"`` for
        FEA models or ``"BATCH-A356-00001"`` for manufacturing).

    Returns
    -------
    int
        Next sequential model counter, in ``[1, 999]``.

    Raises
    ------
    RuntimeError
        When all 999 slots are used. Hitting this means re-think the
        naming scheme; should not occur in practice.
    """
    folder = Path(folder)
    if not folder.exists():
        return 1

    used = set()
    prefix = f"{base_id}_model_"
    for p in folder.iterdir():
        if not p.is_file() or not p.name.startswith(prefix):
            continue
        match = _MODEL_PATTERN.search(p.name)
        if match:
            used.add(int(match.group(1)))

    for n in range(1, 1000):
        if n not in used:
            return n
    raise RuntimeError(
        f"All 999 model slots used in {folder} for base_id={base_id!r}. "
        f"Re-think the naming scheme."
    )


def model_filename(base_id: str, n: int) -> str:
    """Return the canonical ``{base_id}_model_{NNN}.ttl`` filename."""
    return f"{base_id}_model_{n:03d}.ttl"


# ----------------------------------------------------------------------
# Form-data builders — config → {property_uri: value} dict
# ----------------------------------------------------------------------

def qv(value: float, unit: str, quantity_kind: str | None = None) -> dict[str, Any]:
    """
    Build a :class:`QuantityValueDict` payload for ``add_value_to_graph``.

    Parameters
    ----------
    value : float
        Numeric value (in the unit specified).
    unit : str
        Unit URI (prefixed form like ``"unit:MilliM"``).
    quantity_kind : str, optional
        Quantity kind URI (prefixed form like ``"qkdv:Length"``).
        Helpful for round-trip clarity but :func:`rdf_core.create_quantity_value`
        will resolve it from the property annotation if omitted.

    Returns
    -------
    dict
        QV payload consumable by :func:`rdf_core.add_value_to_graph`.
    """
    payload: dict[str, Any] = {"value": float(value), "unit": unit, "pattern": "quantity_value"}
    if quantity_kind is not None:
        payload["quantity_kind"] = quantity_kind
    return payload


def lattice_design_form_data(config, ontology_graph) -> dict[str, Any]:
    """
    Build the form-data dict for a :class:`dyn:LatticeDesign` instance from a :class:`LatticeConfig`.

    Includes every design-level property defined in
    ``geometry_design_class.ttl``; topology-specific fields (TPMS iso
    offset vs strut thickness fraction) are emitted only when relevant
    so SHACL on the design doesn't see spurious null fields.

    Parameters
    ----------
    config : LatticeConfig
        Source config.
    ontology_graph : rdflib.Graph
        For resolving topology / rasterizer code names to URIs.

    Returns
    -------
    dict
        ``{property_uri: value}`` mapping for
        :class:`InstanceWriter.create_single_instance`. Note that
        ``dyn:hasPhaseDescription`` is *not* included — the caller
        attaches the PhaseDescription URI separately (because it's a
        related instance in the same graph).
    """
    form: dict[str, Any] = {
        "dyn:hasLatticeType": str(topology_to_uri(config.topology_type, ontology_graph)),
        "dyn:hasCellLengthA": qv(config.cell_lengths_mm[0], "unit:MilliM", "qkdv:Length"),
        "dyn:hasCellLengthB": qv(config.cell_lengths_mm[1], "unit:MilliM", "qkdv:Length"),
        "dyn:hasCellLengthC": qv(config.cell_lengths_mm[2], "unit:MilliM", "qkdv:Length"),
    }

    # Optional: monoclinic angle — only meaningful for monoclinic topologies
    if config.topology_type in ("monoclinic_p", "monoclinic_c"):
        form["dyn:hasMonoclinicAngle"] = qv(config.beta_deg, "unit:DEG", "qkdv:Angle")

    # Miller indices — always emitted (downstream consumers need explicit defaults).
    # ``orientation_hkl=None`` is treated as (0, 0, 0) — the canonical "no rotation".
    h, k, l = config.orientation_hkl if config.orientation_hkl is not None else (0, 0, 0)
    form["dyn:hasOrientationH"] = int(h)
    form["dyn:hasOrientationK"] = int(k)
    form["dyn:hasOrientationL"] = int(l)

    # Origin offset — always emitted, defaulting to 0.0 per axis.
    ox, oy, oz = config.origin_offset_frac
    form["dyn:hasOriginOffsetFracX"] = float(ox)
    form["dyn:hasOriginOffsetFracY"] = float(oy)
    form["dyn:hasOriginOffsetFracZ"] = float(oz)

    # Topology-family-specific parameters
    tpms_topologies = {"gyroid", "schwarz_p", "bcc", "fcc"}
    strut_topologies = {"simple_cubic", "monoclinic_p", "monoclinic_c"}
    if config.topology_type in tpms_topologies:
        form["dyn:hasTPMSIsoOffset"] = float(config.thickness)
    elif config.topology_type in strut_topologies:
        form["dyn:hasStrutThicknessFraction"] = float(config.rod_thickness_fraction)
        # Node radius always emitted for strut topologies (default 0) —
        # mirrors the rotation/translation always-emit policy so
        # downstream consumers see an explicit value rather than an
        # ambiguous absent triple.  NOT emitted for TPMS topologies,
        # where the field is semantically inapplicable.
        form["dyn:hasNodeRadiusFraction"] = float(config.node_radius_fraction)
        form["dyn:hasStrutRasterizer"] = str(
            rasterizer_to_uri(config.strut_rasterizer, ontology_graph)
        )

    # interface_depth_mm is per-realisation porosity geometry — written on
    # the LatticeFEAInstance, not the design. See lattice_instance_form_data.

    return form


def monolithic_design_form_data(material_uri: str) -> dict[str, Any]:
    """
    Build the form-data dict for a :class:`dyn:MonolithicDesign` instance.

    Parameters
    ----------
    material_uri : str
        Full or prefixed URI of the design material individual.

    Returns
    -------
    dict
        ``{"dyn:hasDesignMaterial": material_uri}``.
    """
    return {"dyn:hasDesignMaterial": material_uri}


def lattice_instance_form_data(
    config,
    *,
    design_uri: str,
    ontology_graph,
    is_manufacturing: bool,
    porosity_config=None,
) -> dict[str, Any]:
    """
    Build the form-data dict for a lattice instance (Mfg or FEA).

    Emits the shared per-realisation geometry + the purpose-specific
    branches:

    - Manufacturing → ring features (when enabled in config) + no porosity
    - FEA           → porosity fields + no ring features

    Parameters
    ----------
    config : LatticeConfig
        Runtime config used by the orchestrator. ``specimen_size_mm``,
        ``specimen_shape``, ``cylinder_radius_mm``, ``voxel_size_mm`` —
        used directly. For manufacturing, ring fields are also read.
    design_uri : str
        URI of the :class:`dyn:LatticeDesign` this instance realises.
    ontology_graph : rdflib.Graph
        For URI resolution of symmetry mode.
    is_manufacturing : bool
        Selects which branch to emit (rings vs porosity).
    porosity_config : PorosityConfig, optional
        FEA-only — bulk + interface porosity targets. Ignored when
        ``is_manufacturing`` is True.

    Returns
    -------
    dict
        Form-data mapping for an instance subclass.
    """
    form: dict[str, Any] = {
        "dyn:usedDesign": design_uri,
        "dyn:hasInstanceSpecimenSizeX": qv(config.specimen_size_mm[0], "unit:MilliM", "qkdv:Length"),
        "dyn:hasInstanceSpecimenSizeY": qv(config.specimen_size_mm[1], "unit:MilliM", "qkdv:Length"),
        "dyn:hasInstanceSpecimenSizeZ": qv(config.specimen_size_mm[2], "unit:MilliM", "qkdv:Length"),
        "dyn:hasInstanceShape": pipeline_to_shape_uri(config.specimen_shape),
        "dyn:hasVoxelSize": qv(config.voxel_size_mm, "unit:MilliM", "qkdv:Length"),
        "dyn:hasSymmetryMode": str(symmetry_to_uri("full", ontology_graph)),
    }

    if config.specimen_shape == "cylinder":
        form["dyn:hasInstanceCylinderRadius"] = qv(
            config.cylinder_radius_mm, "unit:MilliM", "qkdv:Length"
        )

    if is_manufacturing:
        # Ring features — write the spinbox QVs only when enabled. The
        # legacy hasOuterRing / hasRingExtension booleans are derived
        # (non-zero spinbox = enabled) and omitted from new writes; the
        # presence of the thickness / depth triple is now the source of
        # truth and SHACL maxCount-1 keeps either shape (with or without
        # the booleans) valid.
        if config.add_outer_ring:
            form["dyn:hasLatticeRingThickness"] = qv(
                config.outer_ring_thickness_mm, "unit:MilliM", "qkdv:Length"
            )
        if config.add_ring_extension:
            form["dyn:hasRingExtensionDepth"] = qv(
                config.ring_extension_mm, "unit:MilliM", "qkdv:Length"
            )
    else:
        # FEA porosity — emit every populated field
        if porosity_config is not None:
            if porosity_config.interface_fraction > 0:
                form["dyn:hasInterfaceFraction"] = float(porosity_config.interface_fraction)
                form["dyn:hasInterfaceWidthFraction"] = float(porosity_config.interface_width_pct)
                if porosity_config.interface_cluster_size > 0:
                    form["dyn:hasInterfaceClusterSigma"] = float(porosity_config.interface_cluster_size)
                if porosity_config.interface_seed is not None:
                    form["dyn:hasInterfaceSeed"] = int(porosity_config.interface_seed)
        # Interface shell depth — strut-topology geometric band used by porosity
        # injection. Lives on the FEA instance (per-realisation), not the design.
        if config.interface_depth_mm > 0:
            form["dyn:hasInterfaceShellDepth"] = qv(
                config.interface_depth_mm, "unit:MilliM", "qkdv:Length"
            )
            if porosity_config.bulk_fraction_phase1 > 0:
                form["dyn:hasBulkFractionPhase1"] = float(porosity_config.bulk_fraction_phase1)
            if porosity_config.bulk_fraction_phase2 > 0:
                form["dyn:hasBulkFractionPhase2"] = float(porosity_config.bulk_fraction_phase2)
            if porosity_config.bulk_cluster_size > 0:
                form["dyn:hasBulkClusterSigma"] = float(porosity_config.bulk_cluster_size)
            if porosity_config.bulk_seed_phase1 is not None:
                form["dyn:hasBulkSeedPhase1"] = int(porosity_config.bulk_seed_phase1)
            if porosity_config.bulk_seed_phase2 is not None:
                form["dyn:hasBulkSeedPhase2"] = int(porosity_config.bulk_seed_phase2)
        form["dyn:hasSeed"] = int(config.seed)

    return form


def monolithic_instance_form_data(
    config,
    *,
    design_uri: str,
    ontology_graph,
    is_manufacturing: bool,
    porosity_config=None,
) -> dict[str, Any]:
    """
    Build the form-data dict for a monolithic instance (Mfg or FEA).

    Mirrors :func:`lattice_instance_form_data` but for monolithic:
    no ring features ever, FEA porosity is bulk-phase-1 only (no
    phase 2, no interface).

    Parameters
    ----------
    config : MonolithicConfig
        Runtime config.
    design_uri : str
        URI of the :class:`dyn:MonolithicDesign` this instance realises.
    ontology_graph : rdflib.Graph
        For URI resolution of symmetry mode.
    is_manufacturing : bool
        Selects which branch to emit (no rings ever for monolithic, but
        the FEA branch adds porosity fields).
    porosity_config : MonolithicPorosityConfig, optional
        FEA-only — bulk-phase-1 porosity targets.

    Returns
    -------
    dict
        Form-data mapping for a monolithic instance subclass.
    """
    form: dict[str, Any] = {
        "dyn:usedDesign": design_uri,
        "dyn:hasInstanceSpecimenSizeX": qv(config.specimen_size_mm[0], "unit:MilliM", "qkdv:Length"),
        "dyn:hasInstanceSpecimenSizeY": qv(config.specimen_size_mm[1], "unit:MilliM", "qkdv:Length"),
        "dyn:hasInstanceSpecimenSizeZ": qv(config.specimen_size_mm[2], "unit:MilliM", "qkdv:Length"),
        "dyn:hasInstanceShape": pipeline_to_shape_uri(config.specimen_shape),
        "dyn:hasVoxelSize": qv(config.voxel_size_mm, "unit:MilliM", "qkdv:Length"),
        "dyn:hasSymmetryMode": str(symmetry_to_uri("full", ontology_graph)),
    }

    if config.specimen_shape == "cylinder":
        form["dyn:hasInstanceCylinderRadius"] = qv(
            config.cylinder_radius_mm, "unit:MilliM", "qkdv:Length"
        )

    if not is_manufacturing and porosity_config is not None:
        if porosity_config.bulk_fraction > 0:
            form["dyn:hasBulkFractionPhase1"] = float(porosity_config.bulk_fraction)
        if porosity_config.bulk_cluster_size > 0:
            form["dyn:hasBulkClusterSigma"] = float(porosity_config.bulk_cluster_size)
        if porosity_config.bulk_seed is not None:
            form["dyn:hasBulkSeedPhase1"] = int(porosity_config.bulk_seed)
        form["dyn:hasSeed"] = int(config.seed)

    return form


# ----------------------------------------------------------------------
# Design-loading helpers — read a LatticeDesign / MonolithicDesign ttl
# back into a dict of LatticeConfig / MonolithicConfig fields.
# ----------------------------------------------------------------------

def uri_to_code_name(uri: str, ontology_graph) -> str | None:
    """
    Inverse of :func:`code_name_to_uri` — return the ``dyn:hasCodeName``
    literal for an individual, or ``None`` when no annotation exists.
    """
    pred = URIRef(_DYN_NS + "hasCodeName")
    for _, _, lit in ontology_graph.triples((URIRef(uri), pred, None)):
        return str(lit)
    return None


def _read_qv_numeric(subject: URIRef, predicate: URIRef, graph) -> float | None:
    """Read a ``qudt:numericValue`` off a QV BNode hanging from ``subject``."""
    num_pred = URIRef("http://qudt.org/schema/qudt/numericValue")
    for _, _, qv_node in graph.triples((subject, predicate, None)):
        for _, _, lit in graph.triples((qv_node, num_pred, None)):
            return float(lit)
    return None


def _read_scalar(subject: URIRef, predicate: URIRef, graph) -> Any:
    """Return the first triple object for ``subject predicate`` as Python."""
    for _, _, obj in graph.triples((subject, predicate, None)):
        if hasattr(obj, "toPython"):
            return obj.toPython()
        return str(obj)
    return None


@dataclass
class DesignFileInfo:
    """Metadata about a design ttl file under ``user_data/lattice_designs/``."""
    path: Path
    design_uri: str
    name: str
    class_uri: str  # full URI of LatticeDesign or MonolithicDesign


def scan_design_files(designs_dir: Path) -> list[DesignFileInfo]:
    """
    Scan a directory for design ttl files and return their metadata.

    Each ``.ttl`` is parsed into a temporary graph; the first
    individual typed as :class:`dyn:LatticeDesign` or
    :class:`dyn:MonolithicDesign` is returned. Files without a
    recognised design class are skipped silently.

    Parameters
    ----------
    designs_dir : Path
        Folder to scan; missing or empty folders return ``[]``.

    Returns
    -------
    list[DesignFileInfo]
        One entry per recognised design file.
    """
    from rdflib import Graph as _Graph

    designs_dir = Path(designs_dir)
    if not designs_dir.exists():
        return []

    lattice_class = URIRef(_DYN_NS + "LatticeDesign")
    monolithic_class = URIRef(_DYN_NS + "MonolithicDesign")
    results: list[DesignFileInfo] = []

    for path in sorted(designs_dir.glob("*.ttl")):
        try:
            g = _Graph()
            g.parse(path, format="turtle")
        except Exception as exc:
            logger.warning("Skipping unparsable design ttl %s: %s", path, exc)
            continue

        from rdflib.namespace import RDF as _RDF
        for cls in (lattice_class, monolithic_class):
            inds = list(g.subjects(_RDF.type, cls))
            if inds:
                uri = str(inds[0])
                from dynamat.ontology.core.namespace_manager import NamespaceManager
                name = NamespaceManager.extract_local_name(uri)
                results.append(DesignFileInfo(
                    path=path, design_uri=uri, name=name, class_uri=str(cls),
                ))
                break

    return results


def load_lattice_design_fields(
    design_path: Path, ontology_graph,
) -> dict[str, Any]:
    """
    Read a :class:`dyn:LatticeDesign` ttl and extract LatticeConfig fields.

    Returns a dict ready to splat into ``LatticeConfig(**fields)``. Only
    fields present in the design ttl are returned — the caller supplies
    defaults / runtime overrides for the rest.

    Parameters
    ----------
    design_path : Path
        Path to the design ttl file.
    ontology_graph : rdflib.Graph
        Used only to resolve ``dyn:LatticeType`` and
        ``dyn:StrutRasterizer`` URIs back to their code names via
        :func:`uri_to_code_name`.

    Returns
    -------
    dict
        Fields like ``topology_type``, ``cell_lengths_mm``, ``beta_deg``,
        ``orientation_hkl``, ``thickness`` (TPMS), strut params, etc.
    """
    from rdflib import Graph as _Graph
    from rdflib.namespace import RDF as _RDF

    g = _Graph()
    g.parse(design_path, format="turtle")

    # Find the LatticeDesign individual
    design_uri = next(
        iter(g.subjects(_RDF.type, URIRef(_DYN_NS + "LatticeDesign"))),
        None,
    )
    if design_uri is None:
        raise ValueError(f"No dyn:LatticeDesign found in {design_path}")

    def P(local: str) -> URIRef:
        return URIRef(_DYN_NS + local)

    fields: dict[str, Any] = {}

    # Topology: URI -> code name
    topo_uri = next(g.objects(design_uri, P("hasLatticeType")), None)
    if topo_uri is not None:
        # The ontology graph (passed in) has the hasCodeName annotation,
        # not the design ttl. Combine the two for the lookup.
        combined = _Graph()
        combined += g
        combined += ontology_graph
        code = uri_to_code_name(str(topo_uri), combined)
        if code:
            fields["topology_type"] = code

    # Cell lengths (3 QVs)
    ca = _read_qv_numeric(design_uri, P("hasCellLengthA"), g)
    cb = _read_qv_numeric(design_uri, P("hasCellLengthB"), g)
    cc = _read_qv_numeric(design_uri, P("hasCellLengthC"), g)
    if ca is not None and cb is not None and cc is not None:
        fields["cell_lengths_mm"] = (ca, cb, cc)

    # Monoclinic angle
    beta = _read_qv_numeric(design_uri, P("hasMonoclinicAngle"), g)
    if beta is not None:
        fields["beta_deg"] = beta

    # Orientation hkl — (0,0,0) is the canonical "no rotation" default
    # per the always-emit policy on lattice designs. Skip the field
    # entirely when all three indices are zero so LatticeConfig keeps
    # its ``orientation_hkl=None`` default; the transform layer also
    # treats (0,0,0) as identity, so this is belt-and-suspenders for any
    # caller that bypasses ``build_total_transform``.
    h = _read_scalar(design_uri, P("hasOrientationH"), g)
    k = _read_scalar(design_uri, P("hasOrientationK"), g)
    l = _read_scalar(design_uri, P("hasOrientationL"), g)
    if all(v is not None for v in (h, k, l)):
        hkl = (int(h), int(k), int(l))
        if hkl != (0, 0, 0):
            fields["orientation_hkl"] = hkl

    # Origin offset (default 0,0,0)
    ox = _read_scalar(design_uri, P("hasOriginOffsetFracX"), g) or 0.0
    oy = _read_scalar(design_uri, P("hasOriginOffsetFracY"), g) or 0.0
    oz = _read_scalar(design_uri, P("hasOriginOffsetFracZ"), g) or 0.0
    if (ox, oy, oz) != (0.0, 0.0, 0.0):
        fields["origin_offset_frac"] = (float(ox), float(oy), float(oz))

    # TPMS iso offset
    iso = _read_scalar(design_uri, P("hasTPMSIsoOffset"), g)
    if iso is not None:
        fields["thickness"] = float(iso)

    # Strut params
    rod = _read_scalar(design_uri, P("hasStrutThicknessFraction"), g)
    if rod is not None:
        fields["rod_thickness_fraction"] = float(rod)
    node = _read_scalar(design_uri, P("hasNodeRadiusFraction"), g)
    if node is not None:
        fields["node_radius_fraction"] = float(node)
    rast_uri = next(g.objects(design_uri, P("hasStrutRasterizer")), None)
    if rast_uri is not None:
        combined = _Graph()
        combined += g
        combined += ontology_graph
        code = uri_to_code_name(str(rast_uri), combined)
        if code:
            fields["strut_rasterizer"] = code

    # interface_depth_mm moved off LatticeDesign onto LatticeFEAInstance 2026-05-22 —
    # it's per-realisation porosity geometry, not a topology-pattern parameter.
    # The FEA-dialog form should source it from user input; the writer emits it
    # under the FEA branch of lattice_instance_form_data.

    return fields


def load_monolithic_design_material(
    design_path: Path,
) -> tuple[str, str]:
    """
    Read a :class:`dyn:MonolithicDesign` ttl and return ``(design_uri, material_uri)``.

    Returns
    -------
    tuple[str, str]
        ``(design_uri, material_uri)`` for use by
        :class:`ManufacturingModelWriter.write_monolithic_model`.
        ``material_uri`` is the full URI; the writer / runtime config
        derives the human-readable material name from its local part.

    Raises
    ------
    ValueError
        If no :class:`dyn:MonolithicDesign` individual is found in
        the file.
    """
    from rdflib import Graph as _Graph
    from rdflib.namespace import RDF as _RDF

    g = _Graph()
    g.parse(design_path, format="turtle")

    design_uri = next(
        iter(g.subjects(_RDF.type, URIRef(_DYN_NS + "MonolithicDesign"))),
        None,
    )
    if design_uri is None:
        raise ValueError(f"No dyn:MonolithicDesign found in {design_path}")

    mat_uri = next(
        g.objects(design_uri, URIRef(_DYN_NS + "hasDesignMaterial")),
        None,
    )
    if mat_uri is None:
        raise ValueError(f"MonolithicDesign in {design_path} has no hasDesignMaterial")

    return str(design_uri), str(mat_uri)


def artifact_form_data(
    export_paths: dict[str, list[Path]], ontology_graph,
) -> dict[str, Any]:
    """
    Build the form-data dict for a :class:`dyn:LatticeRunArtifact` from export paths.

    Parameters
    ----------
    export_paths : dict[str, list[Path]]
        Per-format path bundle returned by
        :meth:`LatticeGenerator.export` / :meth:`MonolithicGenerator.export`.
    ontology_graph : rdflib.Graph
        For resolving export-format URIs from code names.

    Returns
    -------
    dict
        Form-data with one ``dyn:hasExportFormat`` per format declared,
        plus path properties (``hasKFilePath``, ``hasSTLPath``,
        ``hasOBJPath``, ``hasNPZPath``) populated only when the format
        actually produced output.
    """
    form: dict[str, Any] = {}

    formats = sorted(export_paths.keys())
    form["dyn:hasExportFormat"] = [
        str(export_format_to_uri(fmt, ontology_graph)) for fmt in formats
    ]

    # Path properties — populated only when the format ran.
    if "kfile" in export_paths and export_paths["kfile"]:
        form["dyn:hasKFilePath"] = str(export_paths["kfile"][0].resolve().as_uri())
    if "npz" in export_paths and export_paths["npz"]:
        form["dyn:hasNPZPath"] = str(export_paths["npz"][0].resolve().as_uri())
    if "stl" in export_paths and export_paths["stl"]:
        form["dyn:hasSTLPath"] = [
            str(p.resolve().as_uri()) for p in export_paths["stl"]
        ]
    if "obj" in export_paths and export_paths["obj"]:
        form["dyn:hasOBJPath"] = [
            str(p.resolve().as_uri()) for p in export_paths["obj"]
        ]
    return form
