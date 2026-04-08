"""Strut-based lattice topology (voxelized node-edge graphs).

Refactored from ref/scripts/sc_structure_gen.py and ref/scripts/svl_functions.py.
The 3-lattice interface trick is encapsulated inside get_interface_mask().
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dynamat.lattice_generation.topologies.base import TopologyBase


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
# Unit cell definitions
# ---------------------------------------------------------------------------

def _simple_cubic_cell(n: int) -> Dict[str, Any]:
    """Simple cubic unit cell: 8 corner nodes, 12 edges."""
    last = n - 1
    return {
        "nodes": [
            (0, 0, 0), (0, 0, last), (0, last, 0), (0, last, last),
            (last, 0, 0), (last, 0, last), (last, last, 0), (last, last, last),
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


UNIT_CELLS: Dict[str, Any] = {
    "simple_cubic": _simple_cubic_cell,
}


# ---------------------------------------------------------------------------
# Internal voxelization helpers
# ---------------------------------------------------------------------------

def _voxelize_single_cell(
    cell: Dict[str, Any],
    resolution: int,
    rod_thickness: int,
    node_radius: int,
    max_workers: int,
) -> np.ndarray:
    """Voxelize a single unit cell into an (resolution,)*3 grid."""
    grid = np.zeros((resolution, resolution, resolution), dtype=np.int8)
    nodes = cell["nodes"]
    connections = cell["connections"]
    shape = grid.shape

    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            # Nodes
            node_futures = [
                pool.submit(_add_node_voxels, pos, node_radius, shape)
                for pos in nodes
            ]
            for fut in as_completed(node_futures):
                for vx, vy, vz in fut.result():
                    grid[vx, vy, vz] = 1
            # Rods
            rod_futures = [
                pool.submit(
                    _add_rod_voxels,
                    nodes[c[0]], nodes[c[1]], shape, rod_thickness,
                )
                for c in connections
            ]
            for fut in as_completed(rod_futures):
                for vx, vy, vz in fut.result():
                    grid[vx, vy, vz] = 1
    else:
        for pos in nodes:
            for vx, vy, vz in _add_node_voxels(pos, node_radius, shape):
                grid[vx, vy, vz] = 1
        for c in connections:
            for vx, vy, vz in _add_rod_voxels(
                nodes[c[0]], nodes[c[1]], shape, rod_thickness,
            ):
                grid[vx, vy, vz] = 1

    return grid


def _center_clip(
    array: np.ndarray,
    resolution: int,
    n_cells: Tuple[float, float, float],
) -> np.ndarray:
    """Extract a centered sub-block for fractional cell counts."""
    targets = [int(c * resolution) for c in n_cells]
    slices = []
    for dim, target in zip(array.shape, targets):
        start = (dim - target) // 2
        slices.append(slice(start, start + target))
    return array[slices[0], slices[1], slices[2]]


# ---------------------------------------------------------------------------
# StrutTopology
# ---------------------------------------------------------------------------

class StrutTopology(TopologyBase):
    """Strut-based lattice topology (voxelized node-edge graph).

    Supported unit cells: simple_cubic.
    Extensible via *custom_cell* dict with ``"nodes"`` and ``"connections"`` keys.
    """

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

    def _get_cell(self, resolution: int) -> Dict[str, Any]:
        if self._custom_cell is not None:
            return self._custom_cell
        return self._cell_factory(resolution)

    def _voxelize(
        self,
        resolution: int,
        n_cells: Tuple[float, float, float],
        rod_thickness: int,
        node_radius: int,
        max_workers: int = 1,
    ) -> np.ndarray:
        """Full voxelization: single cell -> tile -> center clip."""
        cell = self._get_cell(resolution)
        unit = _voxelize_single_cell(
            cell, resolution, rod_thickness, node_radius, max_workers,
        )
        n_ceil = tuple(int(np.ceil(c)) for c in n_cells)
        tiled = np.tile(unit, n_ceil)
        return _center_clip(tiled, resolution, n_cells)

    def evaluate(
        self,
        resolution: int,
        n_cells: Tuple[float, float, float],
        **kwargs,
    ) -> np.ndarray:
        """Generate the binary voxel grid (1=solid, 0=void).

        Keyword arguments
        -----------------
        rod_thickness : int
            Strut diameter in voxels.
        node_radius : int
            Junction sphere radius in voxels.
        max_workers : int
            Parallel workers for voxelization.
        """
        rod_thickness = kwargs.get("rod_thickness", max(1, int(resolution * 0.55)))
        node_radius = kwargs.get("node_radius", 0)
        max_workers = kwargs.get("max_workers", 1)
        return self._voxelize(
            resolution, n_cells, rod_thickness, node_radius, max_workers,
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
        """Compute the interface shell between thicker and thinner struts.

        Internally generates two extra voxelizations at
        ``rod_thickness +/- interface_depth_voxels`` to define the shell.
        The caller never manages the 3-lattice complexity.
        """
        rod_t = config.rod_thickness_voxels
        depth = config.interface_depth_voxels
        outer_t = rod_t + depth
        inner_t = max(1, rod_t - depth)

        outer = self._voxelize(
            config.resolution,
            config.n_cells,
            rod_thickness=outer_t,
            node_radius=config.node_radius_voxels,
            max_workers=config.max_workers,
        )
        inner = self._voxelize(
            config.resolution,
            config.n_cells,
            rod_thickness=inner_t,
            node_radius=config.node_radius_voxels,
            max_workers=config.max_workers,
        )
        return (outer == 1) & (inner == 0)
