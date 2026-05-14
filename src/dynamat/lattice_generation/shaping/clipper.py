"""SpecimenClipper: cylindrical clipping, outer ring, ring extension.

All geometry operates in physical millimeters — voxel indices are
converted to mm via per-axis ``voxel_to_mm`` before distance checks, so
clipping is correct even when voxels are not perfectly isotropic.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from dynamat.lattice_generation.voxelization import VoxelResult

if TYPE_CHECKING:
    # Annotation-only import. A runtime import would close a cycle:
    # shaping/__init__.py → clipper.py → config/__init__.py →
    # config/export.py → shaping.symmetry (which lives under
    # shaping/__init__.py, mid-load). All accesses on ``LatticeConfig``
    # inside this module are attribute reads — duck-typed at runtime —
    # so the class only needs to be visible to static type checkers.
    from dynamat.lattice_generation.config import LatticeConfig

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


