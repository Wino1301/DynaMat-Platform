"""PorosityInjector: optional porosity injection into voxel grids.

Completely decoupled from phase assignment. Uses np.random.default_rng()
(no global state). Refactored from ref/scripts/add_porosity.py.
"""

import logging
from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter

from dynamat.lattice_generation.config import LatticeConfig, PorosityConfig
from dynamat.lattice_generation.topologies.base import TopologyBase
from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)


class PorosityInjector:
    """Inject interface and/or bulk porosity into an existing voxel grid.

    Dense structures: simply omit PorosityConfig or set all fractions to 0.

    Usage
    -----
    >>> injector = PorosityInjector(porosity_config)
    >>> result = injector.inject(voxel_result, topology)
    """

    def __init__(self, config: PorosityConfig):
        self.config = config

    def inject(
        self,
        voxel_result: VoxelResult,
        topology: TopologyBase,
    ) -> VoxelResult:
        """Apply interface + bulk porosity. Returns a new VoxelResult."""
        grid = voxel_result.phases.copy()

        # Interface porosity
        if self.config.interface_fraction > 0:
            mask = topology.get_interface_mask(
                voxel_result.raw_field,
                voxel_result.config,
                interface_width_pct=self.config.interface_width_pct,
            )
            grid = self._inject_at_mask(
                grid, mask,
                fraction=self.config.interface_fraction,
                cluster_size=self.config.interface_cluster_size,
                seed=self.config.interface_seed,
                label="interface",
            )

        # Bulk porosity per phase
        if self.config.bulk_fraction_phase1 > 0:
            grid = self._inject_bulk(
                grid, phase_id=1,
                fraction=self.config.bulk_fraction_phase1,
                cluster_size=self.config.bulk_cluster_size,
                seed=self.config.bulk_seed_phase1,
            )
        if self.config.bulk_fraction_phase2 > 0:
            grid = self._inject_bulk(
                grid, phase_id=2,
                fraction=self.config.bulk_fraction_phase2,
                cluster_size=self.config.bulk_cluster_size,
                seed=self.config.bulk_seed_phase2,
            )

        return voxel_result.replaced(phases=grid)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _inject_at_mask(
        grid: np.ndarray,
        mask: np.ndarray,
        fraction: float,
        cluster_size: float,
        seed: Optional[int],
        label: str = "region",
    ) -> np.ndarray:
        """Inject voids at masked locations (interface or arbitrary)."""
        rng = np.random.default_rng(seed)
        indices = np.where(mask)
        n_total = len(indices[0])
        if n_total == 0:
            logger.warning("No %s voxels found for porosity injection.", label)
            return grid

        n_voids = int(n_total * fraction)
        if n_voids == 0:
            return grid

        if cluster_size <= 0:
            selection = rng.choice(n_total, size=n_voids, replace=False)
            void_idx = tuple(idx[selection] for idx in indices)
        else:
            random_field = rng.random(grid.shape)
            smoothed = gaussian_filter(random_field, sigma=cluster_size)
            values = smoothed[mask]
            threshold = np.percentile(values, fraction * 100)
            void_mask = values < threshold
            void_idx = tuple(idx[void_mask] for idx in indices)
            n_voids = int(np.sum(void_mask))

        grid[void_idx] = 0
        actual = np.sum(grid[mask] == 0) / n_total if n_total > 0 else 0
        logger.info(
            "%s porosity: %d voids (%.2f%% target, %.2f%% actual)",
            label.capitalize(), n_voids, fraction * 100, actual * 100,
        )
        return grid

    @staticmethod
    def _inject_bulk(
        grid: np.ndarray,
        phase_id: int,
        fraction: float,
        cluster_size: float,
        seed: Optional[int],
    ) -> np.ndarray:
        """Inject voids in the bulk of a single material phase."""
        rng = np.random.default_rng(seed)
        material_mask = grid == phase_id
        n_material = int(np.sum(material_mask))
        if n_material == 0:
            logger.warning("No voxels found for phase %d.", phase_id)
            return grid

        n_voids = int(n_material * fraction)
        if n_voids == 0:
            return grid

        indices = np.where(material_mask)

        if cluster_size <= 0:
            selection = rng.choice(n_material, size=n_voids, replace=False)
            void_idx = tuple(idx[selection] for idx in indices)
        else:
            random_field = rng.random(grid.shape)
            smoothed = gaussian_filter(random_field, sigma=cluster_size)
            values = smoothed[material_mask]
            threshold = np.percentile(values, fraction * 100)
            void_mask = values < threshold
            void_idx = tuple(idx[void_mask] for idx in indices)
            n_voids = int(np.sum(void_mask))

        grid[void_idx] = 0
        actual = 1.0 - np.sum(grid == phase_id) / n_material
        logger.info(
            "Bulk porosity phase %d: %d voids (%.2f%% target, %.2f%% actual)",
            phase_id, n_voids, fraction * 100, actual * 100,
        )
        return grid
