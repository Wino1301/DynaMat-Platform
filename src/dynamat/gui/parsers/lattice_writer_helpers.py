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


def shape_uri_to_pipeline(shape_uri: str) -> str:
    """
    Map a :class:`dyn:Shape` URI to the lattice pipeline's specimen-shape string.

    See :data:`SHAPE_URI_TO_PIPELINE`. Raises if the URI isn't
    supported by the lattice / monolithic pipelines.
    """
    try:
        return SHAPE_URI_TO_PIPELINE[shape_uri]
    except KeyError:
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
        ``dyn:hasPhasePair`` is *not* included — the caller attaches
        the PhasePair URI separately (because it's a related instance
        in the same graph).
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

    # Optional: Miller indices — emit when any is non-zero
    if config.orientation_hkl is not None:
        h, k, l = config.orientation_hkl
        if (h, k, l) != (0, 0, 0):
            form["dyn:hasOrientationH"] = int(h)
            form["dyn:hasOrientationK"] = int(k)
            form["dyn:hasOrientationL"] = int(l)

    # Optional: origin offset — emit only when non-zero
    ox, oy, oz = config.origin_offset_frac
    if ox != 0.0:
        form["dyn:hasOriginOffsetFracX"] = float(ox)
    if oy != 0.0:
        form["dyn:hasOriginOffsetFracY"] = float(oy)
    if oz != 0.0:
        form["dyn:hasOriginOffsetFracZ"] = float(oz)

    # Topology-family-specific parameters
    tpms_topologies = {"gyroid", "schwarz_p", "bcc", "fcc"}
    strut_topologies = {"simple_cubic", "monoclinic_p", "monoclinic_c"}
    if config.topology_type in tpms_topologies:
        form["dyn:hasTPMSIsoOffset"] = float(config.thickness)
    elif config.topology_type in strut_topologies:
        form["dyn:hasStrutThicknessFraction"] = float(config.rod_thickness_fraction)
        if config.node_radius_fraction > 0:
            form["dyn:hasNodeRadiusFraction"] = float(config.node_radius_fraction)
        form["dyn:hasStrutRasterizer"] = str(
            rasterizer_to_uri(config.strut_rasterizer, ontology_graph)
        )

    # Optional: interface shell depth
    if config.interface_depth_mm > 0:
        form["dyn:hasInterfaceShellDepth"] = qv(
            config.interface_depth_mm, "unit:MilliM", "qkdv:Length"
        )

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
        # Ring features — only when enabled
        if config.add_outer_ring:
            form["dyn:hasOuterRing"] = True
            form["dyn:hasLatticeRingThickness"] = qv(
                config.outer_ring_thickness_mm, "unit:MilliM", "qkdv:Length"
            )
        else:
            form["dyn:hasOuterRing"] = False
        if config.add_ring_extension:
            form["dyn:hasRingExtension"] = True
            form["dyn:hasRingExtensionDepth"] = qv(
                config.ring_extension_mm, "unit:MilliM", "qkdv:Length"
            )
        else:
            form["dyn:hasRingExtension"] = False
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
