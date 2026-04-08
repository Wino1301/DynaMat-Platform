"""SpecimenClipper: cylindrical clipping, outer ring, ring extension.

Extracted from inline notebook code in Gyroid_Structure_Gen.ipynb cells 5, 8, 9.
All parameters read from LatticeConfig in mm, converted to voxel space internally.
"""

import logging

import numpy as np

from dynamat.lattice_generation.config import LatticeConfig
from dynamat.lattice_generation.voxelizer import VoxelResult

logger = logging.getLogger(__name__)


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
        distances = None

        if self.config.specimen_shape == "cylinder":
            grid, distances = self._cylindrical_clip(grid)
            logger.info(
                "Cylindrical clip: radius=%.2f mm (%d voxels)",
                self.config.cylinder_radius_mm,
                int(self.config.cylinder_radius_voxels),
            )

        if self.config.add_outer_ring:
            if distances is None:
                distances = self._compute_distances(grid)
            grid = self._add_outer_ring(grid, distances)
            logger.info(
                "Outer ring: thickness=%.2f mm (%d voxels)",
                self.config.outer_ring_thickness_mm,
                self.config.outer_ring_thickness_voxels,
            )

        if self.config.add_ring_extension:
            if distances is None:
                distances = self._compute_distances(grid)
            grid = self._add_ring_extension(grid, distances)
            logger.info(
                "Ring extension: %.2f mm (%d voxels per side)",
                self.config.ring_extension_mm,
                self.config.ring_extension_voxels,
            )

        return voxel_result.replaced(phases=grid)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_distances(grid: np.ndarray) -> np.ndarray:
        """Compute 2D radial distance from the XY center of the grid."""
        nx, ny = grid.shape[0], grid.shape[1]
        x_idx, y_idx = np.meshgrid(
            np.arange(nx), np.arange(ny), indexing="ij",
        )
        cx, cy = nx / 2.0, ny / 2.0
        return np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)

    def _cylindrical_clip(self, grid: np.ndarray):
        """Zero out voxels outside a cylinder of configured radius."""
        distances = self._compute_distances(grid)
        r = self.config.cylinder_radius_voxels
        mask = distances <= r
        nz = grid.shape[2]
        for z in range(nz):
            grid[:, :, z] = np.where(mask, grid[:, :, z], 0)
        return grid, distances

    def _add_outer_ring(
        self, grid: np.ndarray, distances: np.ndarray,
    ) -> np.ndarray:
        """Force Phase 1 along the outer cylindrical shell."""
        r = self.config.cylinder_radius_voxels
        t = self.config.outer_ring_thickness_voxels
        edge_mask = (distances <= r) & (distances >= (r - t))
        nz = grid.shape[2]
        for z in range(nz):
            grid[:, :, z][edge_mask] = 1
        return grid

    def _add_ring_extension(
        self, grid: np.ndarray, distances: np.ndarray,
    ) -> np.ndarray:
        """Extend the outer ring above and below the lattice along Z."""
        r = self.config.cylinder_radius_voxels
        t = self.config.outer_ring_thickness_voxels
        edge_mask = (distances <= r) & (distances >= (r - t))
        ext = self.config.ring_extension_voxels

        ring_layer = edge_mask[:, :, np.newaxis].astype(grid.dtype)
        top = np.repeat(ring_layer, ext, axis=2)
        bottom = np.repeat(ring_layer, ext, axis=2)
        grid = np.concatenate((bottom, grid, top), axis=2)
        return grid
