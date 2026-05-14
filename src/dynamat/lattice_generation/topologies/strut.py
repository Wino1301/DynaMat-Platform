"""Strut-based lattice topology (voxelized node-edge graphs).

Refactored from ref/scripts/sc_structure_gen.py and ref/scripts/svl_functions.py.
The 3-lattice interface trick is encapsulated inside get_interface_mask().

Supports non-cubic cells, monoclinic shear, crystal orientation, and
origin offsets via transform-based cell placement.

Per-axis resolution: ``resolution`` may be an int or a 3-tuple; internally
normalized to ``(rx, ry, rz)`` so voxels stay isotropic in physical mm
when ``cell_lengths_mm`` are anisotropic.
"""

from itertools import product as _product
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from dynamat.lattice_generation.topologies.base import TopologyBase
from dynamat.lattice_generation.topologies.transforms import (
    _as_res_tuple,
    build_total_transform,
    compute_build_shape,
    compute_crop_slices,
    compute_n_build,
)


# ---------------------------------------------------------------------------
# Voxel-level primitives (from svl_functions.py)
# ---------------------------------------------------------------------------

def _bresenham3d(
    x0: int, y0: int, z0: int,
    x1: int, y1: int, z1: int,
) -> List[Tuple[int, int, int]]:
    """3D Bresenham line algorithm returning voxel coordinates."""
    voxels: List[Tuple[int, int, int]] = []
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
    center: Tuple[int, int, int],
    radius: int,
    grid_shape: Tuple[int, int, int],
) -> List[Tuple[int, int, int]]:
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
    start: Tuple[int, int, int],
    end: Tuple[int, int, int],
    grid_shape: Tuple[int, int, int],
    rod_thickness: int,
) -> List[Tuple[int, int, int]]:
    """Return voxel indices for a rod between *start* and *end*."""
    nx, ny, nz = grid_shape
    voxels = _bresenham3d(*start, *end)
    result: List[Tuple[int, int, int]] = []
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

def _simple_cubic_cell() -> Dict[str, Any]:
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


def _monoclinic_p_cell() -> Dict[str, Any]:
    return _simple_cubic_cell()


def _monoclinic_c_cell() -> Dict[str, Any]:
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


UNIT_CELLS: Dict[str, Any] = {
    "simple_cubic": _simple_cubic_cell,
    "monoclinic_p": _monoclinic_p_cell,
    "monoclinic_c": _monoclinic_c_cell,
}


ResolutionLike = Union[int, Tuple[int, int, int]]


# ---------------------------------------------------------------------------
# Transform-based voxelization
# ---------------------------------------------------------------------------

def _frac_to_voxel_coord(
    frac: Tuple[float, float, float],
    cell_index: Tuple[int, int, int],
    origin_offset: Tuple[float, float, float],
    resolution: Tuple[int, int, int],
    M_total: np.ndarray,
    grid_offset: np.ndarray,
) -> Tuple[float, float, float]:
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
    frac: Tuple[float, float, float],
    cell_index: Tuple[int, int, int],
    origin_offset: Tuple[float, float, float],
    resolution: Tuple[int, int, int],
    M_total: np.ndarray,
    grid_offset: np.ndarray,
) -> Tuple[int, int, int]:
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
    center: Tuple[float, float, float],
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
    start: Tuple[float, float, float],
    end: Tuple[float, float, float],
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
    if seg_len_sq < 1e-12:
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
    start: Tuple[float, float, float],
    end: Tuple[float, float, float],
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

    if seg_len_sq < 1e-12:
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


def _voxelize_with_transform_cylinder(
    cell: Dict[str, Any],
    n_build: Tuple[int, int, int],
    resolution: Tuple[int, int, int],
    M_total: np.ndarray,
    build_shape: Tuple[int, int, int],
    origin_offset: Tuple[float, float, float],
    rod_thickness: int,
    node_radius: int,
) -> np.ndarray:
    """SDF-based voxelization with float endpoints and flat-ended cylinders.

    Struts terminate at node centers without hemispherical caps. Use
    ``node_radius > 0`` to add explicit joint spheres.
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

    for ix, iy, iz in _product(range(n_build[0]), range(n_build[1]),
                                range(n_build[2])):
        positions: List[Tuple[float, float, float]] = []
        for frac in nodes_frac:
            pos = _frac_to_voxel_coord(
                frac, (ix, iy, iz), origin_offset,
                resolution, M_total, grid_offset,
            )
            positions.append(pos)
            if sphere_radius > 0.0:
                _paint_sphere(grid, pos, sphere_radius)

        for n1, n2 in connections:
            _paint_cylinder(grid, positions[n1], positions[n2], rod_radius)

    return grid


def _voxelize_with_transform_sdf(
    cell: Dict[str, Any],
    n_build: Tuple[int, int, int],
    resolution: Tuple[int, int, int],
    M_total: np.ndarray,
    build_shape: Tuple[int, int, int],
    origin_offset: Tuple[float, float, float],
    rod_thickness: int,
    node_radius: int,
) -> np.ndarray:
    """SDF-based voxelization with float endpoints and capsule struts."""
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

    # Radius in voxel units (capsule = strut; rod_thickness is the diameter).
    rod_radius = 0.5 * float(rod_thickness)
    sphere_radius = float(node_radius)

    for ix, iy, iz in _product(range(n_build[0]), range(n_build[1]),
                                range(n_build[2])):
        positions: List[Tuple[float, float, float]] = []
        for frac in nodes_frac:
            pos = _frac_to_voxel_coord(
                frac, (ix, iy, iz), origin_offset,
                resolution, M_total, grid_offset,
            )
            positions.append(pos)
            if sphere_radius > 0.0:
                _paint_sphere(grid, pos, sphere_radius)

        for n1, n2 in connections:
            _paint_capsule(grid, positions[n1], positions[n2], rod_radius)

    return grid


def _voxelize_with_transform(
    cell: Dict[str, Any],
    n_build: Tuple[int, int, int],
    resolution: Tuple[int, int, int],
    M_total: np.ndarray,
    build_shape: Tuple[int, int, int],
    origin_offset: Tuple[float, float, float],
    rod_thickness: int,
    node_radius: int,
) -> np.ndarray:
    """Place unit cells via the crystal transform into a voxel grid."""
    grid = np.zeros(build_shape, dtype=np.int8)
    nodes_frac = cell["nodes"]
    connections = cell["connections"]
    shape = grid.shape

    rx, ry, rz = resolution
    extents = np.array(
        [n_build[0] * rx, n_build[1] * ry, n_build[2] * rz],
        dtype=float,
    )
    corners = np.array(list(_product(*[[0, e] for e in extents])))
    transformed = (M_total @ corners.T).T
    grid_offset = transformed.min(axis=0)

    for ix, iy, iz in _product(range(n_build[0]), range(n_build[1]),
                                range(n_build[2])):
        voxel_positions = []
        for frac in nodes_frac:
            pos = _frac_to_voxel(
                frac, (ix, iy, iz), origin_offset,
                resolution, M_total, grid_offset,
            )
            voxel_positions.append(pos)

            if node_radius > 0:
                for vx, vy, vz in _add_node_voxels(pos, node_radius, shape):
                    grid[vx, vy, vz] = 1

        for n1, n2 in connections:
            pos1 = voxel_positions[n1]
            pos2 = voxel_positions[n2]
            if all(0 <= p < s for p, s in zip(pos1, shape)) or \
               all(0 <= p < s for p, s in zip(pos2, shape)):
                for vx, vy, vz in _add_rod_voxels(pos1, pos2, shape,
                                                    rod_thickness):
                    grid[vx, vy, vz] = 1

    return grid


# ---------------------------------------------------------------------------
# StrutTopology
# ---------------------------------------------------------------------------

class StrutTopology(TopologyBase):
    """Strut-based lattice topology (voxelized node-edge graph)."""

    def __init__(
        self,
        cell_name: str = "simple_cubic",
        custom_cell: Optional[Dict[str, Any]] = None,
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
        return self._cell_name

    def _get_cell(self) -> Dict[str, Any]:
        if self._custom_cell is not None:
            return self._custom_cell
        return self._cell_factory()

    def _voxelize(
        self,
        resolution: ResolutionLike,
        n_cells: Tuple[float, float, float],
        rod_thickness: int,
        node_radius: int,
        config=None,
    ) -> np.ndarray:
        """Full voxelization with transform-based cell placement."""
        cell = self._get_cell()

        if config is not None:
            cell_lengths = config.cell_lengths_mm
            beta_deg = config.beta_deg
            orientation_hkl = config.orientation_hkl
            origin_offset = config.origin_offset_frac
            rasterizer = getattr(config, "strut_rasterizer", "bresenham")
        else:
            cell_lengths = (1.0, 1.0, 1.0)
            beta_deg = 90.0
            orientation_hkl = None
            origin_offset = (0.0, 0.0, 0.0)
            rasterizer = "bresenham"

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

        if rasterizer == "capsule_sdf":
            voxelizer = _voxelize_with_transform_sdf
        elif rasterizer == "cylinder_sdf":
            voxelizer = _voxelize_with_transform_cylinder
        else:
            voxelizer = _voxelize_with_transform
        grid = voxelizer(
            cell, n_build, res, M_total, build_shape,
            origin_offset, rod_thickness, node_radius,
        )

        slices = compute_crop_slices(build_shape, target_shape)
        return grid[slices[0], slices[1], slices[2]]

    def evaluate(
        self,
        resolution: ResolutionLike,
        n_cells: Tuple[float, float, float],
        **kwargs,
    ) -> np.ndarray:
        """Generate the binary voxel grid (1=solid, 0=void)."""
        res = _as_res_tuple(resolution)
        # Default rod thickness: 0.55 * min resolution for an isotropic
        # strut thickness in physical mm.
        default_rod = max(1, int(min(res) * 0.55))
        rod_thickness = kwargs.get("rod_thickness", default_rod)
        node_radius = kwargs.get("node_radius", 0)
        config = kwargs.get("config")
        return self._voxelize(
            res, n_cells, rod_thickness, node_radius,
            config=config,
        )

    def assign_phases(self, field: np.ndarray, config) -> np.ndarray:
        """Strut voxels -> Phase 1, background -> Phase 2."""
        grid = np.zeros(field.shape, dtype=np.uint8)
        grid[field == 1] = 1
        grid[field == 0] = 2
        return grid

    def get_interface_mask(
        self,
        field: np.ndarray,
        config,
        interface_width_pct: float = 0.05,
    ) -> np.ndarray:
        """Compute the interface shell between thicker and thinner struts."""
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
