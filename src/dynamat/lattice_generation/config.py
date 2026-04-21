"""Configuration dataclasses for lattice generation.

All user-facing parameters are in millimeters (mm) and fractions.
Voxel-space quantities (grid shape, per-axis resolution, integer voxel
counts for clipping) are derived from the physical inputs — the user
never specifies voxel counts directly.

Primary inputs
--------------
- ``cell_lengths_mm``  : unit cell period, per axis (topology periodicity)
- ``voxel_size_mm``    : isotropic voxel pitch (sampling density)
- ``specimen_size_mm`` : final exterior bounding box (after ring extension)

Derived
-------
- ``resolution_per_axis`` : ``ceil(cell_lengths_mm[i] / voxel_size_mm)``
  per axis. Voxels are kept ~isotropic (exactly when the ratio is integer).
- ``n_cells``             : ``ceil(lattice_region_mm[i] / cell_lengths_mm[i])``
  per axis. Tile count before center-cropping to target shape.
- ``lattice_region_mm``   : specimen_size_mm minus ring extension in Z.
- ``target_shape_voxels`` : final grid shape after cropping + ring extension.
"""

from dataclasses import dataclass, field
from math import ceil
from typing import Optional, Tuple
import warnings


@dataclass
class LatticeConfig:
    """Configuration for lattice generation.

    All lengths in millimeters. Voxel-space quantities are derived.
    """

    # --- Topology ---
    topology_type: str = "gyroid"

    # --- Primary physical inputs ---
    cell_lengths_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    voxel_size_mm: float = 0.05
    specimen_size_mm: Tuple[float, float, float] = (5.0, 5.0, 5.0)

    # --- Crystal transforms ---
    beta_deg: float = 90.0
    orientation_hkl: Optional[Tuple[int, int, int]] = None
    origin_offset_frac: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # --- TPMS-specific ---
    thickness: float = 1.5

    # --- Strut-specific ---
    rod_thickness_fraction: float = 0.55
    node_radius_fraction: float = 0.0
    interface_depth_mm: float = 0.0
    # Rasterization method for struts:
    #   "bresenham"    — integer line + axis-aligned cubic dilation (fast, stair-steps off-axis)
    #   "capsule_sdf"  — float endpoints + distance-to-segment with hemispherical endcaps
    #                    (smooth, but joint spheres read as "beads" at nodes)
    #   "cylinder_sdf" — float endpoints + flat-ended cylinders (no endcap sphere);
    #                    pair with node_radius_fraction > 0 for an explicit joint sphere
    strut_rasterizer: str = "bresenham"

    # --- Specimen shape ---
    specimen_shape: str = "block"
    cylinder_radius_mm: float = 3.0

    # --- Outer ring + ring extension (all in mm) ---
    add_outer_ring: bool = False
    outer_ring_thickness_mm: float = 0.2
    add_ring_extension: bool = False
    ring_extension_mm: float = 0.67

    # --- Parallelization / reproducibility ---
    max_workers: int = 1
    seed: int = 42

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        if self.voxel_size_mm <= 0:
            raise ValueError("voxel_size_mm must be > 0")
        if any(c <= 0 for c in self.cell_lengths_mm):
            raise ValueError("cell_lengths_mm must all be > 0")
        if any(s <= 0 for s in self.specimen_size_mm):
            raise ValueError("specimen_size_mm must all be > 0")
        if self.specimen_shape not in ("block", "cylinder"):
            raise ValueError(
                f"specimen_shape must be 'block' or 'cylinder', got {self.specimen_shape!r}"
            )
        if self.strut_rasterizer not in (
            "bresenham", "capsule_sdf", "cylinder_sdf",
        ):
            raise ValueError(
                f"strut_rasterizer must be 'bresenham', 'capsule_sdf', or "
                f"'cylinder_sdf', got {self.strut_rasterizer!r}"
            )
        if self.specimen_shape == "cylinder" and self.cylinder_radius_mm <= 0:
            raise ValueError("cylinder_radius_mm must be > 0 for cylindrical specimens")

        # Normalize origin offset to [0, 1) — the lattice is cell-periodic,
        # so only the fractional part is meaningful. Integer parts are
        # equivalent shifts and would bloat n_build for no visible effect.
        self.origin_offset_frac = tuple(
            float(o) % 1.0 for o in self.origin_offset_frac
        )

        # Sub-voxel warnings — these features would clamp to exactly 1 voxel.
        if self.add_outer_ring and 0 < self.outer_ring_thickness_mm < self.voxel_size_mm:
            warnings.warn(
                f"outer_ring_thickness_mm={self.outer_ring_thickness_mm} is smaller than "
                f"voxel_size_mm={self.voxel_size_mm} — will clamp to 1 voxel "
                f"({self.voxel_size_mm} mm).",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.add_ring_extension and 0 < self.ring_extension_mm < self.voxel_size_mm:
            warnings.warn(
                f"ring_extension_mm={self.ring_extension_mm} is smaller than "
                f"voxel_size_mm={self.voxel_size_mm} — will clamp to 1 voxel "
                f"({self.voxel_size_mm} mm).",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.specimen_shape == "cylinder":
            bbox_xy = min(self.specimen_size_mm[0], self.specimen_size_mm[1])
            if 2 * self.cylinder_radius_mm > bbox_xy + 1e-9:
                # Ring features derive their voxel mask from an annulus at the
                # cylinder radius. If the cylinder exceeds the XY bbox, the
                # annulus lies entirely outside the grid and the mask is
                # empty → no ring is painted and ring_extension pads with void.
                # Block that combination outright.
                if self.add_outer_ring or self.add_ring_extension:
                    raise ValueError(
                        f"cylinder diameter (2*{self.cylinder_radius_mm}="
                        f"{2*self.cylinder_radius_mm} mm) exceeds specimen XY extent "
                        f"({bbox_xy} mm); add_outer_ring / add_ring_extension "
                        f"would produce an empty ring mask. Set "
                        f"cylinder_radius_mm <= {bbox_xy/2} mm or disable the "
                        f"ring features."
                    )
                warnings.warn(
                    f"cylinder diameter (2*{self.cylinder_radius_mm}="
                    f"{2*self.cylinder_radius_mm} mm) exceeds specimen XY extent "
                    f"({bbox_xy} mm) — cylinder will be cropped.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    # ------------------------------------------------------------------
    # Derived: voxel-space geometry
    # ------------------------------------------------------------------

    @property
    def target_shape_voxels(self) -> Tuple[int, int, int]:
        """Final voxel grid shape — exact integer voxels for specimen_size_mm.

        Uses the actual build pitch ``voxel_to_mm`` (not the nominal
        ``voxel_size_mm``) so the reported specimen size matches the
        physical grid. Half-up rounding avoids Python's banker's
        rounding flipping e.g. 62.5 → 62.
        """
        pitch = self.voxel_to_mm
        return tuple(
            max(1, int(s / p + 0.5))
            for s, p in zip(self.specimen_size_mm, pitch)
        )

    @property
    def lattice_region_voxels(self) -> Tuple[int, int, int]:
        """Voxel grid shape of the lattice region (target minus ring extension in Z)."""
        tx, ty, tz = self.target_shape_voxels
        if self.add_ring_extension:
            tz = max(1, tz - 2 * self.ring_extension_voxels)
        return (tx, ty, tz)

    @property
    def lattice_region_mm(self) -> Tuple[float, float, float]:
        """Physical extent of the lattice region (uses build-grid pitch)."""
        return tuple(
            n * p
            for n, p in zip(self.lattice_region_voxels, self.voxel_to_mm)
        )

    @property
    def resolution_per_axis(self) -> Tuple[int, int, int]:
        """Voxels per unit cell edge, per axis.

        Derived as ``ceil(cell_lengths_mm[i] / voxel_size_mm)`` so voxels
        stay ~isotropic (exactly equal to voxel_size_mm when the ratio is
        integer, otherwise slightly finer than requested on that axis).
        """
        return tuple(
            max(1, ceil(c / self.voxel_size_mm)) for c in self.cell_lengths_mm
        )

    @property
    def n_cells(self) -> Tuple[int, int, int]:
        """Number of unit cells to tile, per axis.

        Derived as ``ceil(lattice_region_mm[i] / cell_lengths_mm[i])`` so
        the tiled super-cell fully covers the target region before
        center-cropping.
        """
        return tuple(
            max(1, ceil(L / c))
            for L, c in zip(self.lattice_region_mm, self.cell_lengths_mm)
        )

    @property
    def voxel_to_mm(self) -> Tuple[float, float, float]:
        """Per-axis voxel pitch (mm/voxel).

        Exactly ``voxel_size_mm`` when cell_lengths_mm are integer
        multiples of voxel_size_mm; slightly smaller otherwise (since
        resolution rounds up).
        """
        res = self.resolution_per_axis
        return tuple(c / r for c, r in zip(self.cell_lengths_mm, res))

    @property
    def build_shape_voxels(self) -> Tuple[int, int, int]:
        """Voxel grid shape of the oversized build region (pre-crop)."""
        return tuple(
            n * r for n, r in zip(self.n_cells, self.resolution_per_axis)
        )

    # ------------------------------------------------------------------
    # Derived: strut-specific voxel counts
    # ------------------------------------------------------------------

    @property
    def rod_thickness_voxels(self) -> int:
        """Strut diameter in voxels (uses min per-axis resolution for an
        isotropic-ish thickness in physical mm)."""
        min_res = min(self.resolution_per_axis)
        return max(1, round(min_res * self.rod_thickness_fraction))

    @property
    def node_radius_voxels(self) -> int:
        min_res = min(self.resolution_per_axis)
        return max(0, round(min_res * self.node_radius_fraction))

    @property
    def interface_depth_voxels(self) -> int:
        """Interface shell depth in voxels (uses min build pitch for
        isotropic shell thickness in physical mm)."""
        pitch = min(self.voxel_to_mm)
        return max(1, int(self.interface_depth_mm / pitch + 0.5))

    # ------------------------------------------------------------------
    # Derived: ring / cylinder voxel counts
    # ------------------------------------------------------------------

    @property
    def outer_ring_thickness_voxels(self) -> int:
        """Outer-ring lateral band thickness in voxels (uses x-axis build pitch)."""
        pitch = self.voxel_to_mm[0]
        return max(1, int(self.outer_ring_thickness_mm / pitch + 0.5))

    @property
    def ring_extension_voxels(self) -> int:
        """Ring extension depth in voxels, per side (uses z-axis build pitch)."""
        pitch = self.voxel_to_mm[2]
        return max(1, int(self.ring_extension_mm / pitch + 0.5))

    # ------------------------------------------------------------------
    # Human-readable summary (logged by OnboardingGenerator)
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"LatticeConfig ({self.topology_type}):",
            f"  cell_lengths_mm:    {self.cell_lengths_mm}",
            f"  voxel_size_mm:      {self.voxel_size_mm}",
            f"  specimen_size_mm:   {self.specimen_size_mm}",
            f"  -> resolution_per_axis: {self.resolution_per_axis}",
            f"  -> n_cells:             {self.n_cells}",
            f"  -> voxel_to_mm:         {tuple(round(v, 6) for v in self.voxel_to_mm)}",
            f"  -> build_shape_voxels:  {self.build_shape_voxels}",
            f"  -> lattice_region_mm:   {self.lattice_region_mm}",
            f"  -> target_shape_voxels: {self.target_shape_voxels}",
        ]
        if self.specimen_shape == "cylinder":
            lines.append(
                f"  cylinder_radius_mm: {self.cylinder_radius_mm}"
            )
        if self.add_outer_ring:
            lines.append(
                f"  outer_ring_thickness_mm: {self.outer_ring_thickness_mm} "
                f"(-> {self.outer_ring_thickness_voxels} voxels)"
            )
        if self.add_ring_extension:
            lines.append(
                f"  ring_extension_mm: {self.ring_extension_mm} per side "
                f"(-> {self.ring_extension_voxels} voxels per side)"
            )
        return "\n".join(lines)


@dataclass
class PorosityConfig:
    """Porosity injection configuration. Fully optional -- omit for dense structures."""

    # --- Interface porosity ---
    interface_fraction: float = 0.0
    interface_width_pct: float = 0.05
    interface_cluster_size: float = 0.0
    interface_seed: Optional[int] = None

    # --- Bulk porosity (per phase) ---
    bulk_fraction_phase1: float = 0.0
    bulk_fraction_phase2: float = 0.0
    bulk_cluster_size: float = 0.0
    bulk_seed_phase1: Optional[int] = None
    bulk_seed_phase2: Optional[int] = None


@dataclass
class ExportConfig:
    """Export configuration.

    ``symmetry`` crops the voxel grid to a half / quarter / octant before
    export for FEA symmetry meshes. The kept octant is always the positive
    end of each cropped axis, so symmetry planes sit on the min face
    (x=0 / y=0 / z=0). Geometry-only; BCs are not emitted. Valid values:
    ``"full"``, ``"half_x"``, ``"half_y"``, ``"half_z"``, ``"quarter_xy"``,
    ``"octant"``.

    ``mesh_step_size`` and ``mesh_simplify`` control STL/OBJ face-count
    reduction. ``mesh_step_size`` is the marching-cubes stride (1 = full,
    2 = ~4x fewer faces, ...); ``mesh_simplify`` is the QEM target
    fraction in (0, 1), or ``None`` to skip simplification. The two knobs
    compose.
    """

    formats: Tuple[str, ...] = ("kfile",)
    output_dir: str = "."
    project_name: str = "lattice"
    specimen_name: str = "specimen_001"
    phase_names: Tuple[str, str] = ("Phase1", "Phase2")
    symmetry: str = "full"
    mesh_step_size: int = 1
    mesh_simplify: Optional[float] = None

    def __post_init__(self) -> None:
        valid = ("full", "half_x", "half_y", "half_z", "quarter_xy", "octant")
        if self.symmetry not in valid:
            raise ValueError(
                f"symmetry must be one of {valid}, got {self.symmetry!r}"
            )
        if self.mesh_step_size < 1:
            raise ValueError(
                f"mesh_step_size must be >= 1, got {self.mesh_step_size}"
            )
        if self.mesh_simplify is not None and not (0.0 < self.mesh_simplify < 1.0):
            raise ValueError(
                f"mesh_simplify must be in (0, 1) or None, got {self.mesh_simplify}"
            )
