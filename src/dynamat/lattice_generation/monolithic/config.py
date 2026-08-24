"""
Configuration dataclasses for the monolithic single-material pipeline.

Role
----
Monolithic specimens are cast / AM single-material parts where the
voxel grid is a uniform fill of one material — no topology, no
struts, no phase pair. The pipeline still produces a k-file + mesh +
NPZ via the same I/O layer as the lattice pipeline; it just skips
topology evaluation, ring features, and phase-2 logic.

Two configs live here:

- :class:`MonolithicConfig` — primary geometry (voxel pitch, specimen
  size + shape, material name). Designed to be duck-compatible with
  the :class:`VoxelResult` consumers — it exposes
  ``topology_type='monolithic'``, ``cell_lengths_mm`` (= the voxel
  pitch repeated three times for NPZ metadata symmetry),
  ``voxel_to_mm``, ``beta_deg=90``, and ``target_shape_voxels`` so the
  existing :func:`save_voxels` and shared exporters can read it
  without modification.
- :class:`MonolithicPorosityConfig` — bulk-phase-1-only porosity, no
  interface, no phase 2.  The per-specimen :class:`dyn:ModelInstance`
  TTL class itself is family-agnostic, but this Python config only
  exposes the knobs that are meaningful for monolithic runs (the
  pipeline ignores any interface / phase-2 knobs anyway).

Ontology Terms
--------------
- :class:`dyn:MonolithicDesign` — pattern (single material) read by
  the :class:`ManufacturingModelWriter`
- :class:`dyn:MonolithicManufacturingInstance` — per-batch instance,
  no porosity
- :class:`dyn:ModelInstance` — per-specimen instance (family-agnostic;
  monolithic-design runs consult bulk phase-1 porosity only)

Related Modules
---------------
- :mod:`dynamat.lattice_generation.monolithic.generator` — orchestrator
- :mod:`dynamat.lattice_generation.config.export` — reuses
  :class:`ExportConfig` unchanged
- :mod:`dynamat.lattice_generation.voxelization.result` — consumer
  expects duck-typed ``config``
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from math import ceil


_VALID_SPECIMEN_SHAPES: tuple[str, ...] = ("block", "cylinder")
_DIAMETER_TOLERANCE_MM: float = 1e-9


def _round_half_up(value: float) -> int:
    """Round to the nearest integer with half-away-from-zero ties.

    Mirrors :func:`dynamat.lattice_generation.config.lattice._round_half_up`
    so monolithic voxel counts match lattice counts at the same
    voxel pitch + specimen size.
    """
    return int(value + 0.5)


@dataclass
class MonolithicConfig:
    """
    Geometry configuration for a monolithic single-material specimen model.

    All user inputs are in millimetres. The voxel grid is a uniform fill
    of phase 1 at ``target_shape_voxels`` resolution. Bulk porosity
    injection (optional, via :class:`MonolithicPorosityConfig`) carves
    voids in the dense grid. No topology, no struts, no ring features.

    Parameters
    ----------
    voxel_size_mm : float
        Isotropic voxel pitch (sampling density), in mm.
    specimen_size_mm : tuple[float, float, float]
        Bounding-box extent of the specimen, in mm.
    specimen_shape : str
        ``"block"`` keeps the bounding box; ``"cylinder"`` clips XY to
        a disc of radius ``cylinder_radius_mm``. No ring features.
    cylinder_radius_mm : float
        Cylinder radius for ``specimen_shape == "cylinder"``. Ignored
        otherwise.
    material_name : str
        Human-readable label for the single material phase. Used in
        k-file comments and mesh-file suffixes.
    material_properties : tuple[float, float, float] or None
        Optional ``(ro, e, pr)`` for the placeholder ``*MAT_ELASTIC``
        card, in the k-file's mm-tonne-s-MPa units (density tonne/mm^3,
        modulus MPa, Poisson dimensionless). ``None`` (default) leaves the
        exporter's generic placeholder. The SHPB deck assembler replaces
        this card with the calibrated material at run time regardless;
        setting it only makes the *standalone* mesh physically faithful.
    seed : int
        Orchestrator-level seed for any stochastic stage (currently
        only the porosity injector reads it via
        :class:`MonolithicPorosityConfig`).
    max_workers : int
        Worker count for parallelizable stages (none today;
        placeholder for future GPU / multiprocessing pivots).

    Attributes
    ----------
    topology_type : str
        Fixed string ``"monolithic"``. Exposed for duck-compatibility
        with :func:`save_voxels` which reads ``config.topology_type``.
    beta_deg : float
        Fixed at ``90.0``. Exposed for the same NPZ-metadata reason.

    Notes
    -----
    The ``cell_lengths_mm`` / ``voxel_to_mm`` properties are computed
    on-the-fly so the NPZ writer reads back a consistent metadata
    blob. There are no cells per se in a monolithic grid — every voxel
    stands alone — but the round-trip schema expects these fields.

    See Also
    --------
    MonolithicPorosityConfig : optional bulk-phase-1-only porosity.
    LatticeConfig : sibling for lattice designs.
    """

    voxel_size_mm: float = 0.05
    specimen_size_mm: tuple[float, float, float] = (5.0, 5.0, 5.0)
    specimen_shape: str = "block"
    cylinder_radius_mm: float = 3.0
    material_name: str = "Phase1"
    material_properties: tuple[float, float, float] | None = None
    seed: int = 42
    max_workers: int = 1

    # Duck-typed fields for shared infrastructure (save_voxels etc.)
    topology_type: str = "monolithic"
    beta_deg: float = 90.0

    def __post_init__(self) -> None:
        """Validate inputs; raise on positive-number / enum / geometry conflicts."""
        if self.voxel_size_mm <= 0:
            raise ValueError("voxel_size_mm must be > 0")
        if any(s <= 0 for s in self.specimen_size_mm):
            raise ValueError("specimen_size_mm must all be > 0")
        if self.specimen_shape not in _VALID_SPECIMEN_SHAPES:
            raise ValueError(
                f"specimen_shape must be one of {_VALID_SPECIMEN_SHAPES}, "
                f"got {self.specimen_shape!r}"
            )
        if self.specimen_shape == "cylinder":
            if self.cylinder_radius_mm <= 0:
                raise ValueError("cylinder_radius_mm must be > 0 for cylindrical specimens")
            bbox_xy = min(self.specimen_size_mm[0], self.specimen_size_mm[1])
            if 2 * self.cylinder_radius_mm > bbox_xy + _DIAMETER_TOLERANCE_MM:
                warnings.warn(
                    f"cylinder diameter (2*{self.cylinder_radius_mm}="
                    f"{2*self.cylinder_radius_mm} mm) exceeds specimen XY extent "
                    f"({bbox_xy} mm) — cylinder will be cropped.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    # ------------------------------------------------------------------
    # Derived properties — duck-compatible with LatticeConfig consumers
    # ------------------------------------------------------------------

    @property
    def cell_lengths_mm(self) -> tuple[float, float, float]:
        """Voxel pitch tuple-of-3 for NPZ-metadata compatibility.

        Monolithic grids have no cells, so this is just the isotropic
        pitch repeated three times. :func:`save_voxels` reads this
        field directly.
        """
        return (self.voxel_size_mm, self.voxel_size_mm, self.voxel_size_mm)

    @property
    def voxel_to_mm(self) -> tuple[float, float, float]:
        """Per-axis voxel pitch (mm/voxel). Always isotropic for monolithic."""
        return (self.voxel_size_mm, self.voxel_size_mm, self.voxel_size_mm)

    @property
    def target_shape_voxels(self) -> tuple[int, int, int]:
        """Final voxel grid shape — exact integer voxels for ``specimen_size_mm``."""
        return tuple(
            max(1, _round_half_up(s / self.voxel_size_mm))
            for s in self.specimen_size_mm
        )

    def summary(self) -> str:
        """
        Multi-line string describing the config + derived voxel geometry.

        Returns
        -------
        str
            One line per input, ending with ``target_shape_voxels``.
        """
        lines = [
            "MonolithicConfig:",
            f"  material_name:      {self.material_name!r}",
            f"  voxel_size_mm:      {self.voxel_size_mm}",
            f"  specimen_size_mm:   {self.specimen_size_mm}",
            f"  specimen_shape:     {self.specimen_shape}",
            f"  -> target_shape_voxels: {self.target_shape_voxels}",
        ]
        if self.specimen_shape == "cylinder":
            lines.append(f"  cylinder_radius_mm: {self.cylinder_radius_mm}")
        return "\n".join(lines)


@dataclass
class MonolithicPorosityConfig:
    """
    Bulk-phase-1 porosity configuration for the monolithic pipeline.

    Models cast / AM observed porosity as a stochastic void carving
    over the single material phase. Phase 2 and interface porosity
    are not applicable to monolithic grids and are not exposed here;
    the per-specimen :class:`dyn:ModelInstance` class itself is
    family-agnostic and accepts them permissively at the TTL level
    (the monolithic pipeline simply ignores them).

    Parameters
    ----------
    bulk_fraction : float
        Target bulk-void fraction within the monolithic phase, in
        ``[0, 1]``. 0 disables porosity entirely (no-op call).
    bulk_cluster_size : float
        Gaussian-filter sigma (voxels) for clustered selection. 0 =
        uniform random selection; larger values produce
        spatially-correlated void clusters typical of cast/AM
        defects.
    bulk_seed : int or None
        RNG seed. ``None`` selects non-deterministically.

    See Also
    --------
    MonolithicPorosityInjector : the consumer.
    PorosityConfig : sibling with full lattice porosity (interface +
        bulk per phase).
    """

    bulk_fraction: float = 0.0
    bulk_cluster_size: float = 0.0
    bulk_seed: int | None = None

    def __post_init__(self) -> None:
        """Validate fraction in [0,1] and non-negative cluster size."""
        if not 0.0 <= self.bulk_fraction <= 1.0:
            raise ValueError(f"bulk_fraction must be in [0, 1], got {self.bulk_fraction}")
        if self.bulk_cluster_size < 0.0:
            raise ValueError(
                f"bulk_cluster_size must be >= 0, got {self.bulk_cluster_size}"
            )
