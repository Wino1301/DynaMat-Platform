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
- :mod:`dynamat.ontology.query.quantity_helpers` — owns the
  ``"quantity_value"`` tag :func:`qv` stamps on its payloads
- :mod:`dynamat.lattice_generation.config` — source configs
- :mod:`dynamat.lattice_generation.monolithic.config` — monolithic
  configs
"""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF

from ...ontology.query.quantity_helpers import QUANTITY_VALUE_PATTERN

if TYPE_CHECKING:
    from dynamat.lattice_generation.config.lattice import LatticeConfig
    from dynamat.lattice_generation.config.porosity import PorosityConfig
    from dynamat.lattice_generation.monolithic.config import MonolithicConfig
    from dynamat.ontology.core.namespace_manager import NamespaceManager

# Re-exported so existing call sites (tests, model_writer) keep
# `from dynamat.gui.parsers.lattice_writer_helpers import MeshStats`
# working after the dataclass moved to the producer-side module to
# avoid a reverse dependency on the GUI parsers package.
from dynamat.lattice_generation.io.mesh_stats import MeshStats  # noqa: F401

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
# that need to emit `dyn:hasModelShape` triples from a Python string.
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
    code_name: str, enum_class_uri: str, ontology_graph: Graph,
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


def topology_to_uri(topology_type: str, ontology_graph: Graph) -> URIRef:
    """
    Resolve a topology string (``"gyroid"``) to a ``dyn:LatticeType`` URI.

    See Also
    --------
    code_name_to_uri : The generic lookup; full parameter documentation.
    """
    return code_name_to_uri(topology_type, _DYN_NS + "LatticeType", ontology_graph)


def rasterizer_to_uri(rasterizer: str, ontology_graph: Graph) -> URIRef:
    """
    Resolve a rasterizer string (``"bresenham"``) to ``dyn:StrutRasterizer``.

    See Also
    --------
    code_name_to_uri : The generic lookup; full parameter documentation.
    """
    return code_name_to_uri(rasterizer, _DYN_NS + "StrutRasterizer", ontology_graph)


def symmetry_to_uri(symmetry: str, ontology_graph: Graph) -> URIRef:
    """
    Resolve a symmetry string (``"full"``) to a ``dyn:SymmetryMode`` URI.

    See Also
    --------
    code_name_to_uri : The generic lookup; full parameter documentation.
    """
    return code_name_to_uri(symmetry, _DYN_NS + "SymmetryMode", ontology_graph)


def export_format_to_uri(fmt: str, ontology_graph: Graph) -> URIRef:
    """
    Resolve a format string (``"kfile"``) to ``dyn:LatticeExportFormat``.

    See Also
    --------
    code_name_to_uri : The generic lookup; full parameter documentation.
    """
    return code_name_to_uri(fmt, _DYN_NS + "LatticeExportFormat", ontology_graph)


def shape_uri_to_pipeline(
    shape_uri: str, ns_manager: "NamespaceManager | None" = None,
) -> str:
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
# Sequential ModelGen number discovery
#
# Manufacturing flow: each activity owns a subfolder
#   batches/{batch_id}/{batch_id}_ModelGen_{NNN}/
# FEA flow: each activity ttl lives flat alongside the specimen ttl
#   specimens/{specimen_id}/{specimen_id}_ModelGen_{NNN}.ttl
# A single regex matches both shapes (the optional ``.ttl`` suffix).
# ----------------------------------------------------------------------

_MODELGEN_PATTERN = re.compile(r"_ModelGen_(\d{3})(?:\.ttl)?$")


def next_model_number(folder: Path, base_id: str) -> int:
    """
    Find the next available ``_ModelGen_{NNN}`` counter for ``base_id``.

    Scans ``folder`` for entries (files or subdirectories) named
    ``{base_id}_ModelGen_{NNN}`` (subfolder, manufacturing) or
    ``{base_id}_ModelGen_{NNN}.ttl`` (file, FEA) and returns the
    smallest unused 3-digit integer >= 1.

    Parameters
    ----------
    folder : Path
        Directory to scan; missing folders return 1.
    base_id : str
        Prefix of the entry name (e.g. ``"DYNML-A356-00001"`` for
        FEA, ``"BATCH-A356-00001"`` for manufacturing).

    Returns
    -------
    int
        Next sequential ModelGen counter, in ``[1, 999]``.

    Raises
    ------
    RuntimeError
        When all 999 slots are used.
    """
    folder = Path(folder)
    if not folder.exists():
        return 1

    used = set()
    prefix = f"{base_id}_ModelGen_"
    for p in folder.iterdir():
        if not p.name.startswith(prefix):
            continue
        match = _MODELGEN_PATTERN.search(p.name)
        if match:
            used.add(int(match.group(1)))

    for n in range(1, 1000):
        if n not in used:
            return n
    raise RuntimeError(
        f"All 999 ModelGen slots used in {folder} for base_id={base_id!r}. "
        f"Re-think the naming scheme."
    )


def activity_local_name(base_id: str, n: int) -> str:
    """Return the canonical ``{base_id}_ModelGen_{NNN}`` activity URI local-name."""
    return f"{base_id}_ModelGen_{n:03d}"


def model_local_name(base_id: str, n: int) -> str:
    """Return the canonical ``{base_id}_Model_{NNN}`` model URI local-name."""
    return f"{base_id}_Model_{n:03d}"


def activity_ttl_filename(base_id: str, n: int) -> str:
    """Return the canonical ``{base_id}_ModelGen_{NNN}.ttl`` filename."""
    return f"{activity_local_name(base_id, n)}.ttl"


def activity_folder_name(base_id: str, n: int) -> str:
    """Return the canonical ``{base_id}_ModelGen_{NNN}`` subfolder name (manufacturing flow)."""
    return activity_local_name(base_id, n)


# ----------------------------------------------------------------------
# Form-data builders — config → {property_uri: value} dict
# ----------------------------------------------------------------------

def qv(value: float, unit: str, quantity_kind: str | None = None) -> dict[str, Any]:
    """
    Build a :class:`QuantityValueDict` payload for ``add_value_to_graph``.

    The dict is tagged with the shared
    :data:`~dynamat.ontology.query.quantity_helpers.QUANTITY_VALUE_PATTERN`
    (``"quantity_value"``), the same object
    :class:`~dynamat.gui.widgets.base.quantity_value_widget.QuantityValueWidget`
    emits and every graph reader keys on, so a config-built payload and
    a form-built one are indistinguishable to
    :func:`rdf_core.create_quantity_value`.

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
    payload: dict[str, Any] = {"value": float(value), "unit": unit, "pattern": QUANTITY_VALUE_PATTERN}
    if quantity_kind is not None:
        payload["quantity_kind"] = quantity_kind
    return payload


def lattice_design_form_data(
    config: "LatticeConfig", ontology_graph: Graph,
) -> dict[str, Any]:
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
    # the ModelInstance, not the design. See lattice_instance_form_data.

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
    config: "LatticeConfig",
    *,
    design_uri: str,
    ontology_graph: Graph,
    is_manufacturing: bool,
    porosity_config: "PorosityConfig | None" = None,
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
        "dyn:hasModelSizeX": qv(config.specimen_size_mm[0], "unit:MilliM", "qkdv:Length"),
        "dyn:hasModelSizeY": qv(config.specimen_size_mm[1], "unit:MilliM", "qkdv:Length"),
        "dyn:hasModelSizeZ": qv(config.specimen_size_mm[2], "unit:MilliM", "qkdv:Length"),
        "dyn:hasModelShape": pipeline_to_shape_uri(config.specimen_shape),
        "dyn:hasVoxelSize": qv(config.voxel_size_mm, "unit:MilliM", "qkdv:Length"),
        "dyn:hasSymmetryMode": str(symmetry_to_uri("full", ontology_graph)),
    }

    if config.specimen_shape == "cylinder":
        form["dyn:hasModelCylinderRadius"] = qv(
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
            form["dyn:hasRingThickness"] = qv(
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
    config: "MonolithicConfig",
    *,
    design_uri: str,
    ontology_graph: Graph,
    is_manufacturing: bool,
    porosity_config: "PorosityConfig | None" = None,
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
        "dyn:hasModelSizeX": qv(config.specimen_size_mm[0], "unit:MilliM", "qkdv:Length"),
        "dyn:hasModelSizeY": qv(config.specimen_size_mm[1], "unit:MilliM", "qkdv:Length"),
        "dyn:hasModelSizeZ": qv(config.specimen_size_mm[2], "unit:MilliM", "qkdv:Length"),
        "dyn:hasModelShape": pipeline_to_shape_uri(config.specimen_shape),
        "dyn:hasVoxelSize": qv(config.voxel_size_mm, "unit:MilliM", "qkdv:Length"),
        "dyn:hasSymmetryMode": str(symmetry_to_uri("full", ontology_graph)),
    }

    if config.specimen_shape == "cylinder":
        form["dyn:hasModelCylinderRadius"] = qv(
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

def uri_to_code_name(uri: str, ontology_graph: Graph) -> str | None:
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
    design_path: Path, ontology_graph: Graph,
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
        """Expand a local name into a ``dyn:`` predicate URIRef."""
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

    # interface_depth_mm moved off LatticeDesign onto the per-specimen
    # instance class 2026-05-22 — it's per-realisation porosity geometry,
    # not a topology-pattern parameter.  After the 2026-05-26 ModelInstance
    # merge it lives on dyn:ModelInstance.  The FEA form sources it from
    # user input; the writer emits it under the FEA branch of
    # lattice_instance_form_data.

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


# ----------------------------------------------------------------------
# Per-file ModelGenArtifact builder
# ----------------------------------------------------------------------

# Per-format URI-suffix mapping. Index aligns with phase: index 0 → phase 1,
# index 1 → phase 2 for STL/OBJ. KFile/NPZ are single-file formats.
_FILE_FORMAT_LABELS: dict[str, str] = {
    "kfile": "KFile",
    "npz": "NPZ",
    "stl": "STL",
    "obj": "OBJ",
}


@dataclass
class ModelGenFile:
    """
    One on-disk output file from a :class:`dyn:ModelGenerationActivity`.

    Carries enough info for the writer to mint an :class:`dyn:AnalysisFile`
    sub-instance (:class:`dyn:ModelGenArtifact`) with the standard
    ``dyn:hasFilePath`` / ``hasFileFormat`` / ``hasFileName`` /
    ``hasFileSize`` vocabulary.

    Attributes
    ----------
    uri_suffix
        Stable suffix appended to the Model URI to form the file's URI
        local-name. E.g. ``"NPZ"``, ``"STL_Phase1"``, ``"STL_Phase2"``,
        ``"KFile"``, ``"OBJ_Phase1"``.
    path
        Absolute path to the file (in temp_dir for staged runs, in the
        activity folder post-finalize). The writer derives the relative
        ``hasFilePath`` from this, and the ``hasFileSize`` too unless
        ``size_bytes`` is set.
    file_format
        Plain-string format tag for ``dyn:hasFileFormat`` — uppercase
        canonical (``"NPZ"`` / ``"STL"`` / ``"OBJ"`` / ``"KFILE"``).
        Matches the upstream AnalysisFile precedent
        (``"parquet"`` etc. in the SHPB exporter).
    applies_to_phase
        Optional full URI of a :class:`dyn:PhaseDescription` phase
        material — written as ``dyn:appliesToPhase`` for per-phase
        files (STL / OBJ on lattice runs).
    mesh_stats
        Optional :class:`MeshStats` block.  When set, the bundle writer
        mints a :class:`dyn:FEAMeshDescriptor` BNode for this artifact
        under :class:`dyn:hasMeshDescriptor`.  Populated by solid-element
        exporters (k-file); left ``None`` for STL / OBJ / NPZ.
    size_bytes
        Optional ``dyn:hasFileSize``, for a file that is not at ``path``
        yet: the finalizers build the bundle against the slot paths and
        take the sizes from the staged files, because the files move
        only after the save gate passes. ``None`` stats ``path``.
    digest
        Optional ``dyn:hasChecksum`` (SHA-256 of the bytes), for a file
        that is not at ``path`` yet, like ``size_bytes``. ``None`` hashes
        ``path`` when it exists.
    """

    uri_suffix: str
    path: Path
    file_format: str
    applies_to_phase: str | None = None
    mesh_stats: "MeshStats | None" = None
    size_bytes: int | None = None
    digest: str | None = None


def format_run_summary_lines(
    *,
    porosity_config: "PorosityConfig | None" = None,
    mesh_stats: "MeshStats | None" = None,
    specimen_transform: dict | None = None,
) -> list[str]:
    """Build extra-summary text lines for the preview Summary tab.

    Surfaces user-relevant context from a staged GenerationResult that
    the raw VoxelResult stats don't carry: porosity targets the user
    asked for, the realised k-file element + node count (when k-file
    was in the run), and any specimen transform applied.

    Empty sections are skipped — a fresh fully-aligned monolithic run
    with no porosity returns ``[]``, keeping the summary uncluttered.

    Parameters
    ----------
    porosity_config
        :class:`PorosityConfig` / :class:`MonolithicPorosityConfig`
        (FEA runs).  ``None`` for manufacturing or when porosity is
        disabled on this run.
    mesh_stats
        :class:`MeshStats` from the k-file exporter, when k-file was
        in the run's output formats.
    specimen_transform
        ``{"translation_mm": (x, y, z)}`` — surfaces only when
        non-identity.  Orientation is design-owned; no rotation entry.

    Returns
    -------
    list[str]
        Pre-formatted lines; the preview panel writes them verbatim.
    """
    lines: list[str] = []

    if mesh_stats is not None:
        lines.append("K-file mesh (realised):")
        if mesh_stats.element_count is not None:
            lines.append(f"  Elements: {mesh_stats.element_count:,}")
        if mesh_stats.node_count is not None:
            lines.append(f"  Nodes:    {mesh_stats.node_count:,}")
        if mesh_stats.mean_element_size_mm is not None:
            lines.append(
                f"  Mean element size: {mesh_stats.mean_element_size_mm:.4f} mm"
            )
        if mesh_stats.element_type_uri:
            etype = mesh_stats.element_type_uri.split(":")[-1].split("#")[-1]
            lines.append(f"  Element type: {etype}")

    if porosity_config is not None:
        porosity_lines: list[str] = []
        for attr, label in [
            ("interface_fraction", "Interface void target"),
            ("bulk_fraction_phase1", "Phase 1 bulk void target"),
            ("bulk_fraction_phase2", "Phase 2 bulk void target"),
            ("bulk_fraction", "Bulk void target"),  # monolithic
        ]:
            val = getattr(porosity_config, attr, None)
            if val is not None and val > 0:
                porosity_lines.append(f"  {label}: {val:.2%}")
        if porosity_lines:
            if lines:
                lines.append("")
            lines.append("Porosity targets:")
            lines.extend(porosity_lines)

    if specimen_transform:
        tx = specimen_transform.get("translation_mm", (0.0, 0.0, 0.0))
        if any(v for v in tx):
            if lines:
                lines.append("")
            lines.append("Specimen transform:")
            lines.append(
                f"  Translation (mm): "
                f"X={tx[0]:.3f}  Y={tx[1]:.3f}  Z={tx[2]:.3f}"
            )

    return lines


def build_model_gen_files(
    export_paths: dict[str, list[Path]],
    *,
    phase_uris: tuple[str | None, str | None] = (None, None),
    export_stats: dict[str, list] | None = None,
) -> list[ModelGenFile]:
    """
    Translate a generator's ``export_paths`` into :class:`ModelGenFile` records.

    Stable ordering: kfile, npz, then stl / obj per phase (phase 1 first).
    Phase URIs propagate onto per-phase files (STL / OBJ) when supplied.

    Parameters
    ----------
    export_paths
        ``{format: [Path, ...]}`` dict from ``GenerationResult.export_paths``.
    phase_uris
        Optional ``(phase1_uri, phase2_uri)``. For lattice runs, derive
        from the LatticeDesign's PhaseDescription (see
        :func:`get_phase_uris_for_design`). For monolithic runs, only
        the first slot is meaningful; pass ``(material_uri, None)`` or
        leave default.
    export_stats
        Optional ``{format: [MeshStats, ...]}`` dict from
        ``GenerationResult.export_stats`` (populated by solid-element
        exporters — currently k-file).  Each entry zips with the
        matching ``export_paths[format]`` slot; missing slots stay
        ``None`` on the resulting :class:`ModelGenFile`.

    Returns
    -------
    list[ModelGenFile]
        One entry per emitted file, deterministic order.
    """
    out: list[ModelGenFile] = []
    stats_by_fmt = export_stats or {}

    if "kfile" in export_paths:
        kf_stats = stats_by_fmt.get("kfile") or []
        for idx, p in enumerate(export_paths["kfile"]):
            stats = kf_stats[idx] if idx < len(kf_stats) else None
            out.append(ModelGenFile(
                uri_suffix="KFile", path=Path(p), file_format="KFILE",
                mesh_stats=stats,
            ))

    if "npz" in export_paths:
        for p in export_paths["npz"]:
            out.append(ModelGenFile(
                uri_suffix="NPZ", path=Path(p), file_format="NPZ",
            ))

    for fmt_key, fmt_label in (("stl", "STL"), ("obj", "OBJ")):
        if fmt_key not in export_paths:
            continue
        for idx, p in enumerate(export_paths[fmt_key]):
            phase_uri = phase_uris[idx] if idx < len(phase_uris) else None
            out.append(ModelGenFile(
                uri_suffix=f"{fmt_label}_Phase{idx + 1}",
                path=Path(p),
                file_format=fmt_label,
                applies_to_phase=phase_uri,
            ))

    return out


def get_phase_uris_for_design(
    design_uri: str, ontology_graph: Graph,
) -> tuple[str | None, str | None]:
    """
    Resolve a :class:`dyn:LatticeDesign`'s phase materials to ``(phase1, phase2)`` URIs.

    Walks ``design --hasPhaseDescription--> pd --(hasPhase1Material |
    hasPhase2Material)--> material``. Returns ``(None, None)`` on any
    missing link — the writer simply omits the ``dyn:appliesToPhase``
    triple on the corresponding file.

    Parameters
    ----------
    design_uri
        Full URI of the :class:`dyn:LatticeDesign` (or
        :class:`dyn:MonolithicDesign` — returns ``(None, None)``
        because monolithic uses ``hasDesignMaterial`` instead).
    ontology_graph
        Graph holding the design + its PhaseDescription triples. The
        caller is responsible for unioning the design ttl with the
        ontology graph when the design is on disk.

    Returns
    -------
    tuple[str | None, str | None]
        ``(phase1_material_uri, phase2_material_uri)`` — either can be
        ``None`` if the design doesn't carry that phase.
    """
    design_ref = URIRef(design_uri)
    has_phase_desc = URIRef(_DYN_NS + "hasPhaseDescription")
    has_phase1 = URIRef(_DYN_NS + "hasPhase1Material")
    has_phase2 = URIRef(_DYN_NS + "hasPhase2Material")

    pd_uri = next(ontology_graph.objects(design_ref, has_phase_desc), None)
    if pd_uri is None:
        return (None, None)

    phase1 = next(ontology_graph.objects(pd_uri, has_phase1), None)
    phase2 = next(ontology_graph.objects(pd_uri, has_phase2), None)
    return (
        str(phase1) if phase1 is not None else None,
        str(phase2) if phase2 is not None else None,
    )
