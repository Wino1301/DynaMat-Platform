"""
Strut-based lattice topology (voxelised node-edge graphs).

Role
----
Concrete :class:`TopologyBase` implementation that builds a unit cell
as an explicit set of nodes (fractional coordinates) + connections
(node-pair indices), tiles the cell through a build region, and
rasterises every strut + optional joint sphere into a binary voxel
grid. Three rasterisers are supported via the painter-strategy
dispatch in :data:`_STRUT_PAINTERS`:

- ``bresenham`` — integer line + axis-aligned cubic dilation (fast,
  stair-steps off-axis).
- ``capsule_sdf`` — float endpoints + distance-to-segment with
  hemispherical endcaps (smooth, but joint spheres read as "beads").
- ``cylinder_sdf`` — float endpoints + flat-ended cylinders (no
  endcap sphere); pair with ``node_radius_fraction > 0`` for an
  explicit joint sphere.

Per-axis resolution
-------------------
``resolution`` may be an ``int`` or a 3-tuple; internally normalised
to ``(rx, ry, rz)`` so voxels stay isotropic in physical mm when
``cell_lengths_mm`` are anisotropic.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. Strut cell
names (``simple_cubic``, ``monoclinic_p``, ``monoclinic_c``) will
likely become ``dyn:LatticeTopology`` individuals; rasterizer choices
will be ``dyn:StrutRasterizer`` (or similar) individuals.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.topologies.base` — owns
  :class:`TopologyBase`, :data:`ResolutionLike`,
  :func:`_unpack_topology_config`
- :mod:`dynamat.lattice_generation.topologies.transforms` — crystal
  basis + crop helpers consumed in :meth:`StrutTopology._voxelize`
- :mod:`dynamat.lattice_generation.config.lattice` —
  ``strut_rasterizer``, ``rod_thickness_fraction``,
  ``node_radius_fraction``, ``interface_depth_mm`` source

Notes
-----
The "3-lattice interface trick" referenced by
:meth:`StrutTopology.get_interface_mask` works by rasterising the
strut cell at three thicknesses — the configured ``rod_thickness``,
``rod_thickness + interface_depth`` (outer), and
``rod_thickness - interface_depth`` (inner) — and returning the
boolean difference ``outer AND NOT inner``. This produces a shell of
interface voxels exactly ``interface_depth`` thick centred on the
strut surface, which :class:`PorosityInjector` then uses to carve
interface porosity without touching the core of the strut.
"""
from __future__ import annotations

from itertools import product as _product
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from dynamat.lattice_generation.topologies.base import (
    ResolutionLike,
    TopologyBase,
    _unpack_topology_config,
)
from dynamat.lattice_generation.topologies.transforms import (
    _as_res_tuple,
    build_total_transform,
    compute_build_shape,
    compute_crop_slices,
    compute_n_build,
)

if TYPE_CHECKING:
    from dynamat.lattice_generation.config.lattice import LatticeConfig

#: Squared-length threshold under which a strut segment is treated as
#: degenerate (start ≈ end). Below this, SDF painters short-circuit
#: instead of dividing by a vanishing length.
_SEGMENT_LENGTH_TOLERANCE_SQ: float = 1e-12

#: Fallback rod-thickness fraction used by ``StrutTopology.evaluate``
#: when the caller does not pass an explicit ``rod_thickness`` kwarg
#: and no ``config`` is available. Matches the live default on
#: :class:`LatticeConfig.rod_thickness_fraction`.
_DEFAULT_ROD_THICKNESS_FRACTION: float = 0.55


# ---------------------------------------------------------------------------
# Voxel-level primitives — integer-grid rasterisers consumed by the
# bresenham painter wrappers (_paint_node_bresenham / _paint_strut_bresenham).
# ---------------------------------------------------------------------------

def _bresenham3d(
    x0: int, y0: int, z0: int,
    x1: int, y1: int, z1: int,
) -> list[tuple[int, int, int]]:
    """3D Bresenham line algorithm returning voxel coordinates."""
    voxels: list[tuple[int, int, int]] = []
    dx, dy, dz = abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)
    xs = 1 if x1 > x0 else -1
    ys = 1 if y1 > y0 else -1
    zs = 1 if z1 > z0 else -1

    if dx >= dy and dx >= dz:
        p1, p2 = 2 * dy - dx, 2 * dz - dx
        while x0 != x1:
            voxels.append((x0, y0, z0))
            x0 += xs
            if p1 >= 0:
                y0 += ys
                p1 -= 2 * dx
            if p2 >= 0:
                z0 += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
    elif dy >= dx and dy >= dz:
        p1, p2 = 2 * dx - dy, 2 * dz - dy
        while y0 != y1:
            voxels.append((x0, y0, z0))
            y0 += ys
            if p1 >= 0:
                x0 += xs
                p1 -= 2 * dy
            if p2 >= 0:
                z0 += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
    else:
        p1, p2 = 2 * dy - dz, 2 * dx - dz
        while z0 != z1:
            voxels.append((x0, y0, z0))
            z0 += zs
            if p1 >= 0:
                y0 += ys
                p1 -= 2 * dz
            if p2 >= 0:
                x0 += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx

    voxels.append((x1, y1, z1))
    return voxels


def _add_node_voxels(
    center: tuple[int, int, int],
    radius: int,
    grid_shape: tuple[int, int, int],
) -> list[tuple[int, int, int]]:
    """Return voxel indices for a sphere at *center* with *radius*."""
    if radius <= 0:
        return []
    cx, cy, cz = center
    nx, ny, nz = grid_shape
    x_min, x_max = max(int(cx - radius), 0), min(int(cx + radius) + 1, nx)
    y_min, y_max = max(int(cy - radius), 0), min(int(cy + radius) + 1, ny)
    z_min, z_max = max(int(cz - radius), 0), min(int(cz + radius) + 1, nz)

    xi, yi, zi = np.indices((x_max - x_min, y_max - y_min, z_max - z_min))
    xi += x_min
    yi += y_min
    zi += z_min
    dist = np.sqrt((xi - cx) ** 2 + (yi - cy) ** 2 + (zi - cz) ** 2)
    mask = dist <= radius
    return list(zip(xi[mask].ravel(), yi[mask].ravel(), zi[mask].ravel()))


def _add_rod_voxels(
    start: tuple[int, int, int],
    end: tuple[int, int, int],
    grid_shape: tuple[int, int, int],
    rod_thickness: int,
) -> list[tuple[int, int, int]]:
    """Return voxel indices for a rod between *start* and *end*."""
    nx, ny, nz = grid_shape
    voxels = _bresenham3d(*start, *end)
    result: list[tuple[int, int, int]] = []
    half = rod_thickness // 2
    for xi, yi, zi in voxels:
        for vx in range(max(xi - half, 0), min(xi + half + 1, nx)):
            for vy in range(max(yi - half, 0), min(yi + half + 1, ny)):
                for vz in range(max(zi - half, 0), min(zi + half + 1, nz)):
                    result.append((vx, vy, vz))
    return result


# ---------------------------------------------------------------------------
# Unit cell definitions (fractional coordinates, resolution-independent)
# ---------------------------------------------------------------------------

def _simple_cubic_cell() -> dict[str, Any]:
    return {
        "nodes": [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
            (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        ],
        "connections": [
            (0, 1), (0, 2), (0, 4),
            (1, 3), (1, 5),
            (2, 3), (2, 6),
            (3, 7),
            (4, 5), (4, 6),
            (5, 7),
            (6, 7),
        ],
    }


def _monoclinic_p_cell() -> dict[str, Any]:
    """Placeholder for the primitive monoclinic strut cell.

    Currently delegates to :func:`_simple_cubic_cell` — the
    distinguishing feature of a monoclinic-primitive lattice is the
    shear handled at the transform layer (``beta_deg`` /
    ``orientation_hkl``), not the node-edge graph itself, so the same
    8-node 12-edge topology is reused. Kept as a separate registry
    entry so :func:`get_topology` accepts ``"monoclinic_p"`` and so a
    future variant with distinct internal connections can land without
    breaking the public API.
    """
    return _simple_cubic_cell()


def _monoclinic_c_cell() -> dict[str, Any]:
    return {
        "nodes": [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
            (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
            (0.5, 0.5, 0),
            (0.5, 0.5, 1),
        ],
        "connections": [
            (0, 1), (0, 2), (0, 4),
            (1, 3), (1, 5),
            (2, 3), (2, 6),
            (3, 7),
            (4, 5), (4, 6),
            (5, 7),
            (6, 7),
            (8, 0), (8, 1), (8, 2), (8, 3),
            (9, 4), (9, 5), (9, 6), (9, 7),
            (8, 9),
        ],
    }


UNIT_CELLS: dict[str, Any] = {
    "simple_cubic": _simple_cubic_cell,
    "monoclinic_p": _monoclinic_p_cell,
    "monoclinic_c": _monoclinic_c_cell,
}


# ---------------------------------------------------------------------------
# Transform-based voxelization
# ---------------------------------------------------------------------------

def _frac_to_voxel_coord(
    frac: tuple[float, float, float],
    cell_index: tuple[int, int, int],
    origin_offset: tuple[float, float, float],
    resolution: tuple[int, int, int],
    M_total: np.ndarray,
    grid_offset: np.ndarray,
) -> tuple[float, float, float]:
    """Map a fractional node position to a float voxel coordinate."""
    fx, fy, fz = frac
    ix, iy, iz = cell_index
    ox, oy, oz = origin_offset
    rx, ry, rz = resolution
    crystal = np.array([
        (ix + fx + ox) * rx,
        (iy + fy + oy) * ry,
        (iz + fz + oz) * rz,
    ])
    voxel = M_total @ crystal - grid_offset
    return (float(voxel[0]), float(voxel[1]), float(voxel[2]))


def _frac_to_voxel(
    frac: tuple[float, float, float],
    cell_index: tuple[int, int, int],
    origin_offset: tuple[float, float, float],
    resolution: tuple[int, int, int],
    M_total: np.ndarray,
    grid_offset: np.ndarray,
) -> tuple[int, int, int]:
    """Map a fractional node position to an integer voxel coordinate."""
    x, y, z = _frac_to_voxel_coord(
        frac, cell_index, origin_offset, resolution, M_total, grid_offset,
    )
    return (int(round(x)), int(round(y)), int(round(z)))


# ---------------------------------------------------------------------------
# SDF painters (analytic capsule / sphere rasterization, float endpoints)
# ---------------------------------------------------------------------------

def _paint_sphere(
    grid: np.ndarray,
    center: tuple[float, float, float],
    radius: float,
) -> None:
    """Paint a sphere into *grid* at a float center by SDF test."""
    if radius <= 0.0:
        return
    cx, cy, cz = center
    nx, ny, nz = grid.shape
    x_min = max(int(np.floor(cx - radius)), 0)
    x_max = min(int(np.ceil(cx + radius)) + 1, nx)
    y_min = max(int(np.floor(cy - radius)), 0)
    y_max = min(int(np.ceil(cy + radius)) + 1, ny)
    z_min = max(int(np.floor(cz - radius)), 0)
    z_max = min(int(np.ceil(cz + radius)) + 1, nz)
    if x_min >= x_max or y_min >= y_max or z_min >= z_max:
        return

    xi, yi, zi = np.meshgrid(
        np.arange(x_min, x_max, dtype=np.float32),
        np.arange(y_min, y_max, dtype=np.float32),
        np.arange(z_min, z_max, dtype=np.float32),
        indexing="ij",
    )
    dist_sq = (xi - cx) ** 2 + (yi - cy) ** 2 + (zi - cz) ** 2
    mask = dist_sq <= radius * radius
    grid[x_min:x_max, y_min:y_max, z_min:z_max][mask] = 1


def _paint_cylinder(
    grid: np.ndarray,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
) -> None:
    """Paint a flat-ended cylinder into *grid* via SDF (no endcaps).

    Only voxels whose projection onto the segment falls within
    ``t ∈ [0, 1]`` are painted — struts terminate at node centers with
    flat circular cross-sections. Pair with ``node_radius_fraction > 0``
    if a visible joint sphere is desired.
    """
    if radius <= 0.0:
        return
    sx, sy, sz = start
    ex, ey, ez = end
    nx, ny, nz = grid.shape
    x_min = max(int(np.floor(min(sx, ex) - radius)), 0)
    x_max = min(int(np.ceil(max(sx, ex) + radius)) + 1, nx)
    y_min = max(int(np.floor(min(sy, ey) - radius)), 0)
    y_max = min(int(np.ceil(max(sy, ey) + radius)) + 1, ny)
    z_min = max(int(np.floor(min(sz, ez) - radius)), 0)
    z_max = min(int(np.ceil(max(sz, ez) + radius)) + 1, nz)
    if x_min >= x_max or y_min >= y_max or z_min >= z_max:
        return

    xi, yi, zi = np.meshgrid(
        np.arange(x_min, x_max, dtype=np.float32),
        np.arange(y_min, y_max, dtype=np.float32),
        np.arange(z_min, z_max, dtype=np.float32),
        indexing="ij",
    )
    dx = np.float32(ex - sx)
    dy = np.float32(ey - sy)
    dz = np.float32(ez - sz)
    seg_len_sq = float(dx * dx + dy * dy + dz * dz)
    if seg_len_sq < _SEGMENT_LENGTH_TOLERANCE_SQ:
        return

    # Unclamped projection parameter — outside [0, 1] means the voxel
    # lies past an endpoint → excluded (no endcap).
    t = ((xi - sx) * dx + (yi - sy) * dy + (zi - sz) * dz) / seg_len_sq
    in_segment = (t >= 0.0) & (t <= 1.0)
    cx = sx + t * dx
    cy = sy + t * dy
    cz = sz + t * dz
    dist_sq = (xi - cx) ** 2 + (yi - cy) ** 2 + (zi - cz) ** 2
    mask = in_segment & (dist_sq <= radius * radius)
    grid[x_min:x_max, y_min:y_max, z_min:z_max][mask] = 1


def _paint_capsule(
    grid: np.ndarray,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
) -> None:
    """Paint a capsule (cylinder + hemispherical caps) into *grid* via SDF.

    Uses float endpoints + distance-to-segment test, producing smooth
    isotropic struts regardless of orientation. OOB voxels are clipped
    by the bounding box.
    """
    if radius <= 0.0:
        return
    sx, sy, sz = start
    ex, ey, ez = end
    nx, ny, nz = grid.shape
    x_min = max(int(np.floor(min(sx, ex) - radius)), 0)
    x_max = min(int(np.ceil(max(sx, ex) + radius)) + 1, nx)
    y_min = max(int(np.floor(min(sy, ey) - radius)), 0)
    y_max = min(int(np.ceil(max(sy, ey) + radius)) + 1, ny)
    z_min = max(int(np.floor(min(sz, ez) - radius)), 0)
    z_max = min(int(np.ceil(max(sz, ez) + radius)) + 1, nz)
    if x_min >= x_max or y_min >= y_max or z_min >= z_max:
        return

    xi, yi, zi = np.meshgrid(
        np.arange(x_min, x_max, dtype=np.float32),
        np.arange(y_min, y_max, dtype=np.float32),
        np.arange(z_min, z_max, dtype=np.float32),
        indexing="ij",
    )
    dx = np.float32(ex - sx)
    dy = np.float32(ey - sy)
    dz = np.float32(ez - sz)
    seg_len_sq = float(dx * dx + dy * dy + dz * dz)

    if seg_len_sq < _SEGMENT_LENGTH_TOLERANCE_SQ:
        dist_sq = (xi - sx) ** 2 + (yi - sy) ** 2 + (zi - sz) ** 2
    else:
        t = ((xi - sx) * dx + (yi - sy) * dy + (zi - sz) * dz) / seg_len_sq
        np.clip(t, 0.0, 1.0, out=t)
        cx = sx + t * dx
        cy = sy + t * dy
        cz = sz + t * dz
        dist_sq = (xi - cx) ** 2 + (yi - cy) ** 2 + (zi - cz) ** 2

    mask = dist_sq <= radius * radius
    grid[x_min:x_max, y_min:y_max, z_min:z_max][mask] = 1


# ---------------------------------------------------------------------------
# Painter strategy — every painter has the same float-coord signature so the
# three rasterizers ("bresenham", "capsule_sdf", "cylinder_sdf") share one
# voxelization body. Each rasterizer is identified by a (paint_node,
# paint_strut) pair in _STRUT_PAINTERS below.
# ---------------------------------------------------------------------------

#: Painter signature for nodes. ``radius`` is in voxel units.
PaintNode = Callable[
    [np.ndarray, tuple[float, float, float], float], None
]
#: Painter signature for struts. ``radius`` is half the rod thickness.
PaintStrut = Callable[
    [np.ndarray,
     tuple[float, float, float],
     tuple[float, float, float],
     float],
    None,
]


def _paint_node_bresenham(
    grid: np.ndarray,
    center: tuple[float, float, float],
    radius: float,
) -> None:
    """Bresenham-style node sphere — wraps :func:`_add_node_voxels` with
    the float-coord painter signature."""
    if radius <= 0.0:
        return
    ic = (int(round(center[0])), int(round(center[1])), int(round(center[2])))
    for vx, vy, vz in _add_node_voxels(ic, int(radius), grid.shape):
        grid[vx, vy, vz] = 1


def _paint_strut_bresenham(
    grid: np.ndarray,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
) -> None:
    """Bresenham line + axis-aligned cubic dilation — wraps
    :func:`_add_rod_voxels` with the float-coord painter signature.

    Preserves the historical OOB-gate: paints if *either* endpoint lies
    in-bounds (the SDF painters clip internally, so this gate is
    bresenham-only).
    """
    if radius <= 0.0:
        return
    rod_thickness = max(1, int(round(2.0 * radius)))
    istart = (
        int(round(start[0])), int(round(start[1])), int(round(start[2])),
    )
    iend = (
        int(round(end[0])), int(round(end[1])), int(round(end[2])),
    )
    shape = grid.shape
    in_bounds = (
        all(0 <= p < s for p, s in zip(istart, shape))
        or all(0 <= p < s for p, s in zip(iend, shape))
    )
    if not in_bounds:
        return
    for vx, vy, vz in _add_rod_voxels(istart, iend, shape, rod_thickness):
        grid[vx, vy, vz] = 1


#: Rasterizer dispatch table: name -> (node painter, strut painter).
#: Keys match ``LatticeConfig.strut_rasterizer`` valid values.
_STRUT_PAINTERS: dict[str, tuple[PaintNode, PaintStrut]] = {
    "bresenham":    (_paint_node_bresenham, _paint_strut_bresenham),
    "capsule_sdf":  (_paint_sphere,         _paint_capsule),
    "cylinder_sdf": (_paint_sphere,         _paint_cylinder),
}


def _voxelize_with_transform_generic(
    cell: dict[str, Any],
    n_build: tuple[int, int, int],
    resolution: tuple[int, int, int],
    M_total: np.ndarray,
    build_shape: tuple[int, int, int],
    origin_offset: tuple[float, float, float],
    rod_thickness: int,
    node_radius: int,
    *,
    paint_node: PaintNode,
    paint_strut: PaintStrut,
) -> np.ndarray:
    """Place unit cells via the crystal transform, painting with injected
    node + strut primitives.

    Single voxelization body shared by all three rasterizers — dispatch
    happens in :meth:`StrutTopology._voxelize` via the ``_STRUT_PAINTERS``
    table.
    """
    grid = np.zeros(build_shape, dtype=np.int8)
    nodes_frac = cell["nodes"]
    connections = cell["connections"]

    rx, ry, rz = resolution
    extents = np.array(
        [n_build[0] * rx, n_build[1] * ry, n_build[2] * rz],
        dtype=float,
    )
    corners = np.array(list(_product(*[[0, e] for e in extents])))
    transformed = (M_total @ corners.T).T
    grid_offset = transformed.min(axis=0)

    rod_radius = 0.5 * float(rod_thickness)
    sphere_radius = float(node_radius)

    for ix, iy, iz in _product(
        range(n_build[0]), range(n_build[1]), range(n_build[2]),
    ):
        positions: list[tuple[float, float, float]] = []
        for frac in nodes_frac:
            pos = _frac_to_voxel_coord(
                frac, (ix, iy, iz), origin_offset,
                resolution, M_total, grid_offset,
            )
            positions.append(pos)
            if sphere_radius > 0.0:
                paint_node(grid, pos, sphere_radius)

        for n1, n2 in connections:
            paint_strut(grid, positions[n1], positions[n2], rod_radius)

    return grid


# ---------------------------------------------------------------------------
# StrutTopology
# ---------------------------------------------------------------------------

class StrutTopology(TopologyBase):
    """
    Strut-based lattice topology built from explicit node-edge graphs.

    A unit cell is a dict with two keys: ``"nodes"`` (list of fractional
    cell-coordinate tuples) and ``"connections"`` (list of node-pair
    indices). The cell is tiled through the transformed build region;
    each tile rasterises nodes (optionally as spheres of radius
    ``node_radius``) and struts (as voxel-space primitives selected by
    the rasterizer setting) into the binary voxel grid.

    Three rasterizers are dispatched via :data:`_STRUT_PAINTERS`
    based on ``config.strut_rasterizer``; see the module docstring for
    the trade-offs.

    Parameters
    ----------
    cell_name : str, optional
        Registered cell key from :data:`UNIT_CELLS`. Default
        ``"simple_cubic"``.
    custom_cell : dict or None, optional
        Override providing ``{"nodes": [...], "connections": [...]}``
        directly. When supplied, ``cell_name`` is ignored and
        :attr:`name` reports ``"custom"``.

    Attributes
    ----------
    name : str
        Read-only echo of the active cell name.

    Raises
    ------
    ValueError
        If ``cell_name`` is not in :data:`UNIT_CELLS` and no
        ``custom_cell`` override is supplied.

    See Also
    --------
    TPMSTopology : implicit-surface alternative.
    """

    def __init__(
        self,
        cell_name: str = "simple_cubic",
        custom_cell: dict[str, Any] | None = None,
    ):
        if custom_cell is not None:
            self._cell_factory = None
            self._custom_cell = custom_cell
            self._cell_name = "custom"
        elif cell_name in UNIT_CELLS:
            self._cell_factory = UNIT_CELLS[cell_name]
            self._custom_cell = None
            self._cell_name = cell_name
        else:
            raise ValueError(
                f"Unknown strut unit cell: {cell_name!r}. "
                f"Available: {sorted(UNIT_CELLS)}"
            )

    @property
    def name(self) -> str:
        """The active strut cell name.

        See Also
        --------
        Topology.name : Base contract.
        """
        return self._cell_name

    def _get_cell(self) -> dict[str, Any]:
        """Resolve the active cell dict (custom override or registry factory)."""
        if self._custom_cell is not None:
            return self._custom_cell
        return self._cell_factory()

    def _voxelize(
        self,
        resolution: ResolutionLike,
        n_cells: tuple[float, float, float],
        rod_thickness: int,
        node_radius: int,
        config=None,
    ) -> np.ndarray:
        """
        Internal: drive the transform + tile-and-paint voxelization.

        Builds the total transform, sizes the build region, dispatches
        to the rasterizer's (paint_node, paint_strut) pair via
        :data:`_STRUT_PAINTERS`, runs the shared
        :func:`_voxelize_with_transform_generic` body, and
        center-crops to the target voxel shape.
        """
        cell = self._get_cell()

        cell_lengths, beta_deg, orientation_hkl, origin_offset = (
            _unpack_topology_config(config)
        )
        rasterizer = (
            getattr(config, "strut_rasterizer", "bresenham")
            if config is not None else "bresenham"
        )

        res = _as_res_tuple(resolution)

        M_total = build_total_transform(
            cell_lengths, res, beta_deg, orientation_hkl,
        )

        n_build = compute_n_build(n_cells, M_total, res, origin_offset)
        build_shape = compute_build_shape(M_total, n_build, res)
        target_shape = (
            round(n_cells[0] * res[0]),
            round(n_cells[1] * res[1]),
            round(n_cells[2] * res[2]),
        )

        # Painter selection — unknown rasterizers fall back to bresenham
        # (matches the pre-DRY behaviour where the else-branch caught
        # anything not matching "capsule_sdf" / "cylinder_sdf").
        paint_node, paint_strut = _STRUT_PAINTERS.get(
            rasterizer, _STRUT_PAINTERS["bresenham"],
        )
        grid = _voxelize_with_transform_generic(
            cell, n_build, res, M_total, build_shape,
            origin_offset, rod_thickness, node_radius,
            paint_node=paint_node, paint_strut=paint_strut,
        )

        slices = compute_crop_slices(build_shape, target_shape)
        return grid[slices[0], slices[1], slices[2]]

    def evaluate(
        self,
        resolution: ResolutionLike,
        n_cells: tuple[float, float, float],
        **kwargs,
    ) -> np.ndarray:
        """
        Generate the binary voxel grid (``1 = solid``, ``0 = void``).

        Parameters
        ----------
        resolution : int or tuple[int, int, int]
            Voxels per unit cell edge (scalar broadcasts to all axes).
        n_cells : tuple[float, float, float]
            Cell tile count along each axis.
        **kwargs
            Recognised keys: ``config`` (a ``LatticeConfig`` or
            ``None``), ``rod_thickness`` (voxel-space integer
            diameter), ``node_radius`` (voxel-space integer joint
            radius). Unrecognised keys are ignored.

            When ``rod_thickness`` is absent it defaults to
            ``min(resolution) * _DEFAULT_ROD_THICKNESS_FRACTION``,
            matching the live default on
            :class:`LatticeConfig.rod_thickness_fraction`.

        Returns
        -------
        np.ndarray of dtype int8
            Binary voxel grid shaped to the target voxel region.
        """
        res = _as_res_tuple(resolution)
        # Fallback only when neither kwargs nor config supplied a value;
        # the fraction mirrors LatticeConfig.rod_thickness_fraction.
        default_rod = max(1, int(min(res) * _DEFAULT_ROD_THICKNESS_FRACTION))
        rod_thickness = kwargs.get("rod_thickness", default_rod)
        node_radius = kwargs.get("node_radius", 0)
        config = kwargs.get("config")
        return self._voxelize(
            res, n_cells, rod_thickness, node_radius,
            config=config,
        )

    def assign_phases(
        self, field: np.ndarray, config: LatticeConfig,
    ) -> np.ndarray:
        """
        Map the binary strut field to a two-phase grid.

        Parameters
        ----------
        field : np.ndarray
            Binary grid from :meth:`evaluate` (``1`` = solid, ``0`` =
            void).
        config : LatticeConfig
            Unused — kept for interface compatibility with the abstract
            base method.

        Returns
        -------
        np.ndarray of dtype uint8
            ``1`` for strut voxels, ``2`` for the surrounding
            background (void cell-interior). The ``0`` phase is not
            produced — strut topologies have no third-state region.
        """
        grid = np.zeros(field.shape, dtype=np.uint8)
        grid[field == 1] = 1
        grid[field == 0] = 2
        return grid

    def get_interface_mask(
        self,
        field: np.ndarray,
        config: LatticeConfig,
        interface_width_pct: float = 0.05,
    ) -> np.ndarray:
        """
        Compute the interface shell between thicker and thinner struts.

        Uses the **3-lattice trick** (see module Notes): re-voxelises
        the cell at ``rod_thickness ± interface_depth`` and returns the
        boolean difference. The result is a shell exactly
        ``interface_depth`` thick centred on the strut surface,
        suitable for :class:`PorosityInjector` to carve interface
        porosity without touching the strut core.

        Parameters
        ----------
        field : np.ndarray
            Unused — the mask is derived from re-voxelizations rather
            than from the field itself. Kept for interface
            compatibility with the abstract base method.
        config : LatticeConfig
            Reads ``rod_thickness_voxels``, ``interface_depth_voxels``,
            ``node_radius_voxels``, ``n_cells``, ``resolution_per_axis``.
        interface_width_pct : float, optional
            Unused — kept for interface compatibility. Strut interface
            width is controlled by ``config.interface_depth_mm``.

        Returns
        -------
        np.ndarray of dtype bool
            ``True`` for interface voxels.
        """
        rod_t = config.rod_thickness_voxels
        depth = config.interface_depth_voxels
        outer_t = rod_t + depth
        inner_t = max(1, rod_t - depth)

        res = config.resolution_per_axis

        outer = self._voxelize(
            res,
            config.n_cells,
            rod_thickness=outer_t,
            node_radius=config.node_radius_voxels,
            config=config,
        )
        inner = self._voxelize(
            res,
            config.n_cells,
            rod_thickness=inner_t,
            node_radius=config.node_radius_voxels,
            config=config,
        )
        return (outer == 1) & (inner == 0)
