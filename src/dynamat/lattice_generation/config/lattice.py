"""
Primary geometry configuration for lattice generation.

Role
----
Single dataclass describing every user-facing input that drives the
voxelization, porosity, shaping, and export stages of the pipeline.
All physical inputs are in millimeters or unitless fractions; the
voxel-space geometry (grid shape, per-axis resolution, integer voxel
counts for clipping and rings) is computed lazily via ``@property``
derivations so the user never has to spell out voxel counts.

Read by :class:`VoxelGridBuilder`, :class:`PorosityInjector`,
:class:`SpecimenClipper`, and serialised into NPZ metadata by
:func:`save_voxels`.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. Each field on
:class:`LatticeConfig` is a candidate ``dyn:hasLattice*`` property; the
final URI binding lives with the upcoming ontology discussion.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.porosity` — sibling
  :class:`PorosityConfig`
- :mod:`dynamat.lattice_generation.config.export` — sibling
  :class:`ExportConfig`
- :mod:`dynamat.lattice_generation.voxelization.builder` — primary
  consumer (reads every geometry-related field + derived voxel counts)
- :mod:`dynamat.lattice_generation.shaping.clipper` — reads
  ``specimen_shape`` / ``cylinder_radius_mm`` / ring fields
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from math import ceil

# --- Validation enums (single source of truth — referenced both in
#     __post_init__ and in any future GUI dropdown wiring) ---
_VALID_SPECIMEN_SHAPES: tuple[str, ...] = ("block", "cylinder")
_VALID_STRUT_RASTERIZERS: tuple[str, ...] = (
    "bresenham", "capsule_sdf", "cylinder_sdf",
)

# Floating-point tolerance for the cylinder-fits-bbox check. A bare
# `>` would trip on the exact-fit case (diameter equal to bbox edge)
# due to fp rounding in user inputs.
_DIAMETER_TOLERANCE_MM: float = 1e-9


def _round_half_up(value: float) -> int:
    """Round to the nearest integer with half-away-from-zero ties.

    Python's built-in :func:`round` uses banker's rounding (half to even)
    which flips e.g. ``round(62.5) == 62`` and ``round(63.5) == 64``.
    Voxel counts use half-up rounding so the reported specimen size
    matches the physical grid exactly.

    Parameters
    ----------
    value : float
        Non-negative real number to round.

    Returns
    -------
    int
        ``floor(value + 0.5)`` — equivalent to half-away-from-zero for
        non-negative inputs.
    """
    return int(value + 0.5)


@dataclass
class LatticeConfig:
    """
    Primary geometry + topology configuration for one lattice run.

    All user-facing lengths are in millimeters; orientation and offset
    inputs are unitless (degrees for ``beta_deg``, fractional cell units
    for ``origin_offset_frac``, Miller indices for ``orientation_hkl``).
    Voxel-space quantities (grid shape, per-axis resolution, ring voxel
    counts) are computed lazily via ``@property`` derivations and are
    never set by the caller.

    Attributes
    ----------
    topology_type : str
        Topology selector — passed to :func:`get_topology`. Must be one
        of the TPMS set (``"gyroid"``, ``"schwarz_p"``, ``"bcc"``,
        ``"fcc"``) or the strut set (``"simple_cubic"``,
        ``"monoclinic_p"``, ``"monoclinic_c"``).
    cell_lengths_mm : tuple[float, float, float]
        Unit-cell period along (a, b, c). Sets the topology's spatial
        frequency; smaller cells = finer features.
    voxel_size_mm : float
        Isotropic voxel pitch (sampling density). Per-axis pitch may be
        slightly smaller — see ``voxel_to_mm``.
    specimen_size_mm : tuple[float, float, float]
        Final exterior bounding box, after ring extension is added in Z.
    beta_deg : float
        Monoclinic angle between the a and c axes (degrees). 90° gives
        an orthorhombic cell; other values shear the lattice.
    orientation_hkl : tuple[int, int, int] | None
        Miller indices of the plane normal to align with the build-Z
        axis. ``None`` skips the rotation (lattice axes aligned to
        voxel grid).
    origin_offset_frac : tuple[float, float, float]
        Fractional-cell shift of the lattice origin within the build
        grid, on (0, 1). Normalised to the fractional part in
        ``__post_init__``.
    thickness : float
        TPMS iso-surface offset (controls wall thickness for TPMS
        topologies). Ignored for strut topologies.
    rod_thickness_fraction : float
        Strut diameter as a fraction of cell length. Used by strut
        topologies and ignored for TPMS.
    node_radius_fraction : float
        Strut-joint sphere radius as a fraction of cell length. Set
        ``> 0`` to add explicit joint spheres at strut nodes.
    interface_depth_mm : float
        Depth of the per-phase interface shell (used by
        :class:`PorosityInjector` for interface porosity). 0 disables
        the shell.
    strut_rasterizer : str
        Strut voxelization method. ``"bresenham"`` (integer line + cube
        dilation, fast but stair-stepped), ``"capsule_sdf"`` (smooth
        distance field with hemispherical endcaps — joints read as
        beads), or ``"cylinder_sdf"`` (flat-ended cylinders, pair with
        ``node_radius_fraction > 0`` for explicit joint spheres).
    specimen_shape : str
        ``"block"`` keeps the bounding box; ``"cylinder"`` clips XY to a
        disc of radius ``cylinder_radius_mm``.
    cylinder_radius_mm : float
        Cylinder radius for ``specimen_shape == "cylinder"``. Must be
        less than half the smaller of the XY bbox dimensions when ring
        features are enabled.
    add_outer_ring : bool
        Force the outer cylindrical shell to phase 1 (structural ring).
        Requires ``specimen_shape == "cylinder"``.
    outer_ring_thickness_mm : float
        Lateral thickness of the outer ring (clamped to 1 voxel if
        sub-pitch).
    add_ring_extension : bool
        Extend the outer ring above and below the lattice along Z.
    ring_extension_mm : float
        Per-side ring-extension depth in Z (clamped to 1 voxel if
        sub-pitch).
    max_workers : int
        Worker count for parallelizable topology evaluation.
    seed : int
        Reproducibility seed for any stochastic topology variants
        (currently unused by the live topologies; reserved).

    Notes
    -----
    A ``ValueError`` is raised when a cylindrical specimen with ring
    features would produce an empty annular mask (diameter ≥ XY bbox),
    since the ring extension would pad with void instead of structural
    material — almost always a config mistake.

    See Also
    --------
    PorosityConfig : optional porosity injection configuration.
    ExportConfig : output format / symmetry / decimation settings.
    """

    # --- Topology ---
    topology_type: str = "gyroid"

    # --- Primary physical inputs ---
    cell_lengths_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)
    voxel_size_mm: float = 0.05
    specimen_size_mm: tuple[float, float, float] = (5.0, 5.0, 5.0)

    # --- Crystal transforms ---
    beta_deg: float = 90.0
    orientation_hkl: tuple[int, int, int] | None = None
    origin_offset_frac: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # --- TPMS-specific ---
    thickness: float = 1.5

    # --- Strut-specific ---
    rod_thickness_fraction: float = 0.55
    node_radius_fraction: float = 0.0
    interface_depth_mm: float = 0.0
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
        """Validate inputs, normalise the origin offset, and emit sub-voxel warnings.

        Raises ``ValueError`` on positive-number / enum-membership /
        geometry-conflict failures. Emits ``RuntimeWarning`` for
        sub-pitch ring features (which will silently clamp to one voxel)
        and for cylindrical specimens whose diameter exceeds the XY
        bbox (the cylinder will be cropped).
        """
        if self.voxel_size_mm <= 0:
            raise ValueError("voxel_size_mm must be > 0")
        if any(c <= 0 for c in self.cell_lengths_mm):
            raise ValueError("cell_lengths_mm must all be > 0")
        if any(s <= 0 for s in self.specimen_size_mm):
            raise ValueError("specimen_size_mm must all be > 0")
        if self.specimen_shape not in _VALID_SPECIMEN_SHAPES:
            raise ValueError(
                f"specimen_shape must be one of {_VALID_SPECIMEN_SHAPES}, "
                f"got {self.specimen_shape!r}"
            )
        if self.strut_rasterizer not in _VALID_STRUT_RASTERIZERS:
            raise ValueError(
                f"strut_rasterizer must be one of {_VALID_STRUT_RASTERIZERS}, "
                f"got {self.strut_rasterizer!r}"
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
            if 2 * self.cylinder_radius_mm > bbox_xy + _DIAMETER_TOLERANCE_MM:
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
    def target_shape_voxels(self) -> tuple[int, int, int]:
        """Final voxel grid shape — exact integer voxels for ``specimen_size_mm``.

        Uses the actual build pitch ``voxel_to_mm`` (not the nominal
        ``voxel_size_mm``) so the reported specimen size matches the
        physical grid. Half-up rounding via :func:`_round_half_up`
        avoids Python's banker's rounding flipping e.g. 62.5 → 62.
        """
        pitch = self.voxel_to_mm
        return tuple(
            max(1, _round_half_up(s / p))
            for s, p in zip(self.specimen_size_mm, pitch)
        )

    @property
    def lattice_region_voxels(self) -> tuple[int, int, int]:
        """Voxel grid shape of the lattice region (target minus ring extension in Z)."""
        tx, ty, tz = self.target_shape_voxels
        if self.add_ring_extension:
            tz = max(1, tz - 2 * self.ring_extension_voxels)
        return (tx, ty, tz)

    @property
    def lattice_region_mm(self) -> tuple[float, float, float]:
        """Physical extent of the lattice region (uses build-grid pitch)."""
        return tuple(
            n * p
            for n, p in zip(self.lattice_region_voxels, self.voxel_to_mm)
        )

    @property
    def resolution_per_axis(self) -> tuple[int, int, int]:
        """Voxels per unit cell edge, per axis.

        Derived as ``ceil(cell_lengths_mm[i] / voxel_size_mm)`` so voxels
        stay ~isotropic (exactly equal to ``voxel_size_mm`` when the ratio
        is integer, otherwise slightly finer than requested on that axis).
        """
        return tuple(
            max(1, ceil(c / self.voxel_size_mm)) for c in self.cell_lengths_mm
        )

    @property
    def n_cells(self) -> tuple[int, int, int]:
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
    def voxel_to_mm(self) -> tuple[float, float, float]:
        """Per-axis voxel pitch (mm/voxel).

        Exactly ``voxel_size_mm`` when ``cell_lengths_mm`` are integer
        multiples of ``voxel_size_mm``; slightly smaller otherwise (since
        resolution rounds up).
        """
        res = self.resolution_per_axis
        return tuple(c / r for c, r in zip(self.cell_lengths_mm, res))

    @property
    def build_shape_voxels(self) -> tuple[int, int, int]:
        """Voxel grid shape of the oversized build region (pre-crop)."""
        return tuple(
            n * r for n, r in zip(self.n_cells, self.resolution_per_axis)
        )

    # ------------------------------------------------------------------
    # Derived: strut-specific voxel counts
    # ------------------------------------------------------------------

    @property
    def rod_thickness_voxels(self) -> int:
        """Strut diameter in voxels.

        Uses the min per-axis resolution so the physical thickness is
        isotropic-ish in mm even when ``cell_lengths_mm`` are anisotropic.
        """
        min_res = min(self.resolution_per_axis)
        return max(1, round(min_res * self.rod_thickness_fraction))

    @property
    def node_radius_voxels(self) -> int:
        """Strut-joint sphere radius in voxels (0 when joint spheres are disabled)."""
        min_res = min(self.resolution_per_axis)
        return max(0, round(min_res * self.node_radius_fraction))

    @property
    def interface_depth_voxels(self) -> int:
        """Interface shell depth in voxels.

        Uses the min build pitch so the shell thickness is isotropic
        in physical mm.
        """
        pitch = min(self.voxel_to_mm)
        return max(1, _round_half_up(self.interface_depth_mm / pitch))

    # ------------------------------------------------------------------
    # Derived: ring / cylinder voxel counts
    # ------------------------------------------------------------------

    @property
    def outer_ring_thickness_voxels(self) -> int:
        """Outer-ring lateral band thickness in voxels (uses x-axis build pitch)."""
        pitch = self.voxel_to_mm[0]
        return max(1, _round_half_up(self.outer_ring_thickness_mm / pitch))

    @property
    def ring_extension_voxels(self) -> int:
        """Ring extension depth in voxels, per side (uses z-axis build pitch)."""
        pitch = self.voxel_to_mm[2]
        return max(1, _round_half_up(self.ring_extension_mm / pitch))

    # ------------------------------------------------------------------
    # Human-readable summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a multi-line string describing the config + derived voxel geometry.

        Includes the topology label, primary inputs, every derived
        voxel-space quantity, and any enabled specimen-shape / ring
        features. Used by :class:`LatticeGenerator` logging.

        Returns
        -------
        str
            One line per input and derived quantity, topology label first.
        """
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


