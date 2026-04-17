"""Strut-based lattice topology (voxelized node-edge graphs).

Refactored from ref/scripts/sc_structure_gen.py and ref/scripts/svl_functions.py.
The 3-lattice interface trick is encapsulated inside get_interface_mask().

Supports non-cubic cells, monoclinic shear, crystal orientation, and
origin offsets via transform-based cell placement.
"""

from itertools import product as _product
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dynamat.lattice_generation.topologies.base import TopologyBase
from dynamat.lattice_generation.transforms import (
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
    """Simple cubic: 8 corner nodes, 12 edges."""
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
    """Primitive monoclinic: same topology as simple cubic.

    The shear comes from beta_deg in the basis matrix, not from node
    positions.  Defined separately for clarity and future extensibility.
    """
    return _simple_cubic_cell()


def _monoclinic_c_cell() -> Dict[str, Any]:
    """Base-centered monoclinic: 8 corners + 2 ab-face centers.

    C-centering places additional lattice points at the center of the
    top and bottom ab faces, connected to the four surrounding corners
    and to each other.
    """
    return {
        "nodes": [
            # z=0 face corners
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
            # z=1 face corners
            (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
            # C-center: bottom ab-face
            (0.5, 0.5, 0),
            # C-center: top ab-face
            (0.5, 0.5, 1),
        ],
        "connections": [
            # 12 cube edges
            (0, 1), (0, 2), (0, 4),
            (1, 3), (1, 5),
            (2, 3), (2, 6),
            (3, 7),
            (4, 5), (4, 6),
            (5, 7),
            (6, 7),
            # bottom face-center to 4 corners
            (8, 0), (8, 1), (8, 2), (8, 3),
            # top face-center to 4 corners
            (9, 4), (9, 5), (9, 6), (9, 7),
            # vertical strut connecting face centers
            (8, 9),
        ],
    }


UNIT_CELLS: Dict[str, Any] = {
    "simple_cubic": _simple_cubic_cell,
    "monoclinic_p": _monoclinic_p_cell,
    "monoclinic_c": _monoclinic_c_cell,
}


# ---------------------------------------------------------------------------
# Transform-based voxelization
# ---------------------------------------------------------------------------

def _frac_to_voxel(
    frac: Tuple[float, float, float],
    cell_index: Tuple[int, int, int],
    origin_offset: Tuple[float, float, float],
    resolution: int,
    M_total: np.ndarray,
    grid_offset: np.ndarray,
) -> Tuple[int, int, int]:
    """Map a fractional node position to an integer voxel coordinate."""
    fx, fy, fz = frac
    ix, iy, iz = cell_index
    ox, oy, oz = origin_offset
    crystal = np.array([
        (ix + fx + ox) * resolution,
        (iy + fy + oy) * resolution,
        (iz + fz + oz) * resolution,
    ])
    voxel = M_total @ crystal - grid_offset
    return (int(round(voxel[0])), int(round(voxel[1])), int(round(voxel[2])))


def _voxelize_with_transform(
    cell: Dict[str, Any],
    n_build: Tuple[int, int, int],
    resolution: int,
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

    # Compute grid offset: the minimum corner of the transformed space
    extents = np.array([n * resolution for n in n_build], dtype=float)
    from itertools import product as _prod
    corners = np.array(list(_prod(*[[0, e] for e in extents])))
    transformed = (M_total @ corners.T).T
    grid_offset = transformed.min(axis=0)

    for ix, iy, iz in _product(range(n_build[0]), range(n_build[1]),
                                range(n_build[2])):
        # Compute voxel positions for all nodes in this cell
        voxel_positions = []
        for frac in nodes_frac:
            pos = _frac_to_voxel(
                frac, (ix, iy, iz), origin_offset,
                resolution, M_total, grid_offset,
            )
            voxel_positions.append(pos)

            # Add node sphere
            if node_radius > 0:
                for vx, vy, vz in _add_node_voxels(pos, node_radius, shape):
                    grid[vx, vy, vz] = 1

        # Add rods between connected nodes
        for n1, n2 in connections:
            pos1 = voxel_positions[n1]
            pos2 = voxel_positions[n2]
            # Skip rods that are entirely out of bounds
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
    """Strut-based lattice topology (voxelized node-edge graph).

    Supported unit cells: simple_cubic, monoclinic_p, monoclinic_c.
    Extensible via *custom_cell* dict with ``"nodes"`` and
    ``"connections"`` keys (nodes in fractional [0, 1] coordinates).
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

    def _get_cell(self) -> Dict[str, Any]:
        if self._custom_cell is not None:
            return self._custom_cell
        return self._cell_factory()

    def _voxelize(
        self,
        resolution: int,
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
        else:
            cell_lengths = (1.0, 1.0, 1.0)
            beta_deg = 90.0
            orientation_hkl = None
            origin_offset = (0.0, 0.0, 0.0)

        M_total = build_total_transform(
            cell_lengths, resolution, beta_deg, orientation_hkl,
        )

        n_build = compute_n_build(n_cells, M_total, resolution)
        build_shape = compute_build_shape(M_total, n_build, resolution)
        target_shape = tuple(round(c * resolution) for c in n_cells)

        grid = _voxelize_with_transform(
            cell, n_build, resolution, M_total, build_shape,
            origin_offset, rod_thickness, node_radius,
        )

        slices = compute_crop_slices(build_shape, target_shape)
        return grid[slices[0], slices[1], slices[2]]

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
        config : LatticeConfig, optional
            Full config for transform parameters.
        """
        rod_thickness = kwargs.get("rod_thickness", max(1, int(resolution * 0.55)))
        node_radius = kwargs.get("node_radius", 0)
        config = kwargs.get("config")
        return self._voxelize(
            resolution, n_cells, rod_thickness, node_radius,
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
        """Compute the interface shell between thicker and thinner struts.

        Internally generates two extra voxelizations at
        ``rod_thickness +/- interface_depth_voxels`` to define the shell.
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
            config=config,
        )
        inner = self._voxelize(
            config.resolution,
            config.n_cells,
            rod_thickness=inner_t,
            node_radius=config.node_radius_voxels,
            config=config,
        )
        return (outer == 1) & (inner == 0)
