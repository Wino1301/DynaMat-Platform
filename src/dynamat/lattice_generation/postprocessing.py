"""SpecimenClipper: cylindrical clipping, outer ring, ring extension.

All geometry operates in physical millimeters — voxel indices are
converted to mm via per-axis ``voxel_to_mm`` before distance checks, so
clipping is correct even when voxels are not perfectly isotropic.

SymmetryCropper reduces the grid to a half / quarter / octant for FEA
symmetry meshes. Geometry-only: boundary conditions on the exposed
symmetry planes are left for the downstream keyword writer.
"""

import logging

import numpy as np

from dynamat.lattice_generation.config import LatticeConfig
from dynamat.lattice_generation.voxelizer import VoxelResult

logger = logging.getLogger(__name__)

_SYMMETRY_MODES = ("full", "half_x", "half_y", "half_z", "quarter_xy", "octant")


class SpecimenClipper:
    """Post-process a voxel grid: cylindrical clip, outer ring, ring extension.

    Usage
    -----
    >>> clipper = SpecimenClipper(config)
    >>> result = clipper.clip(voxel_result)
    """

    def __init__(self, config: LatticeConfig):
        self.config = config

    def clip(self, voxel_result: VoxelResult) -> VoxelResult:
        """Apply all enabled post-processing steps. Returns a new VoxelResult."""
        grid = voxel_result.phases.copy()
        voxel_to_mm = voxel_result.voxel_to_mm
        distances_mm = None

        if self.config.specimen_shape == "cylinder":
            grid, distances_mm = self._cylindrical_clip(grid, voxel_to_mm)
            logger.info(
                "Cylindrical clip: radius=%.3f mm",
                self.config.cylinder_radius_mm,
            )

        if self.config.add_outer_ring:
            if distances_mm is None:
                distances_mm = self._compute_distances_mm(grid, voxel_to_mm)
            grid = self._add_outer_ring(grid, distances_mm)
            logger.info(
                "Outer ring: thickness=%.3f mm (%d voxels)",
                self.config.outer_ring_thickness_mm,
                self.config.outer_ring_thickness_voxels,
            )

        if self.config.add_ring_extension:
            if distances_mm is None:
                distances_mm = self._compute_distances_mm(grid, voxel_to_mm)
            grid = self._add_ring_extension(grid, distances_mm)
            logger.info(
                "Ring extension: %.3f mm per side (%d voxels)",
                self.config.ring_extension_mm,
                self.config.ring_extension_voxels,
            )

        return voxel_result.replaced(phases=grid)

    # ------------------------------------------------------------------
    # Private helpers — all distances in physical millimeters.
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_distances_mm(
        grid: np.ndarray,
        voxel_to_mm,
    ) -> np.ndarray:
        """2D radial distance from the XY center of the grid, in mm."""
        nx, ny = grid.shape[0], grid.shape[1]
        vx, vy = voxel_to_mm[0], voxel_to_mm[1]
        x_idx, y_idx = np.meshgrid(
            np.arange(nx), np.arange(ny), indexing="ij",
        )
        cx_mm = (nx - 1) / 2.0 * vx
        cy_mm = (ny - 1) / 2.0 * vy
        x_mm = x_idx * vx
        y_mm = y_idx * vy
        return np.sqrt((x_mm - cx_mm) ** 2 + (y_mm - cy_mm) ** 2)

    def _cylindrical_clip(self, grid: np.ndarray, voxel_to_mm):
        """Zero out voxels outside a cylinder of configured radius."""
        distances_mm = self._compute_distances_mm(grid, voxel_to_mm)
        r_mm = self.config.cylinder_radius_mm
        mask = distances_mm <= r_mm
        nz = grid.shape[2]
        for z in range(nz):
            grid[:, :, z] = np.where(mask, grid[:, :, z], 0)
        return grid, distances_mm

    def _add_outer_ring(
        self, grid: np.ndarray, distances_mm: np.ndarray,
    ) -> np.ndarray:
        """Force Phase 1 along the outer cylindrical shell."""
        r_mm = self.config.cylinder_radius_mm
        t_mm = self.config.outer_ring_thickness_mm
        edge_mask = (distances_mm <= r_mm) & (distances_mm >= (r_mm - t_mm))
        nz = grid.shape[2]
        for z in range(nz):
            grid[:, :, z][edge_mask] = 1
        return grid

    def _add_ring_extension(
        self, grid: np.ndarray, distances_mm: np.ndarray,
    ) -> np.ndarray:
        """Extend the outer ring above and below the lattice along Z."""
        r_mm = self.config.cylinder_radius_mm
        t_mm = self.config.outer_ring_thickness_mm
        edge_mask = (distances_mm <= r_mm) & (distances_mm >= (r_mm - t_mm))
        ext = self.config.ring_extension_voxels

        ring_layer = edge_mask[:, :, np.newaxis].astype(grid.dtype)
        top = np.repeat(ring_layer, ext, axis=2)
        bottom = np.repeat(ring_layer, ext, axis=2)
        grid = np.concatenate((bottom, grid, top), axis=2)
        return grid


class SymmetryCropper:
    """Crop a voxel grid to half / quarter / octant for FEA symmetry meshes.

    The kept octant is always the positive end of each cropped axis, so
    the symmetry planes sit on the min face (index 0) of the cropped grid
    — which is the natural convention for symmetry BCs (x=0, y=0, z=0).
    Geometry-only: no BC keywords are emitted.

    Modes
    -----
    ``full``        — no crop (identity)
    ``half_x``      — keep ``[nx//2:, :, :]`` (symmetry plane at x=0)
    ``half_y``      — keep ``[:, ny//2:, :]``
    ``half_z``      — keep ``[:, :, nz//2:]``
    ``quarter_xy``  — keep ``[nx//2:, ny//2:, :]``
    ``octant``      — keep ``[nx//2:, ny//2:, nz//2:]``
    """

    def __init__(self, mode: str = "full"):
        if mode not in _SYMMETRY_MODES:
            raise ValueError(
                f"symmetry mode must be one of {_SYMMETRY_MODES}, got {mode!r}"
            )
        self.mode = mode

    def crop(self, voxel_result: VoxelResult) -> VoxelResult:
        """Return a new VoxelResult cropped to the configured symmetry octant."""
        if self.mode == "full":
            return voxel_result

        nx, ny, nz = voxel_result.phases.shape
        sx = slice(nx // 2, None) if "x" in self._axes else slice(None)
        sy = slice(ny // 2, None) if "y" in self._axes else slice(None)
        sz = slice(nz // 2, None) if "z" in self._axes else slice(None)

        phases = voxel_result.phases[sx, sy, sz]
        field = voxel_result.raw_field[sx, sy, sz]

        logger.info(
            "Symmetry crop [%s]: %s -> %s voxels",
            self.mode, voxel_result.phases.shape, phases.shape,
        )
        return voxel_result.replaced(phases=phases, raw_field=field)

    @property
    def _axes(self) -> str:
        return {
            "half_x": "x",
            "half_y": "y",
            "half_z": "z",
            "quarter_xy": "xy",
            "octant": "xyz",
        }[self.mode]
