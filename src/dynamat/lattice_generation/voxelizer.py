"""VoxelGridBuilder: topology + config -> phase-assigned voxel grid.

Follows the configure-once, compute-many pattern from SHPB core.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from dynamat.lattice_generation.config import LatticeConfig
from dynamat.lattice_generation.topologies import TopologyBase, get_topology

logger = logging.getLogger(__name__)


@dataclass
class VoxelResult:
    """Result of voxelization (mutable only via replacement)."""

    phases: np.ndarray
    raw_field: np.ndarray
    config: LatticeConfig
    voxel_to_mm: Tuple[float, float, float]

    @property
    def shape_voxels(self) -> Tuple[int, int, int]:
        return self.phases.shape

    @property
    def shape_mm(self) -> Tuple[float, float, float]:
        return tuple(s * v for s, v in zip(self.phases.shape, self.voxel_to_mm))

    @property
    def phase1_count(self) -> int:
        return int(np.sum(self.phases == 1))

    @property
    def phase2_count(self) -> int:
        return int(np.sum(self.phases == 2))

    @property
    def void_count(self) -> int:
        return int(np.sum(self.phases == 0))

    @property
    def volume_fraction(self) -> float:
        """Fraction of non-void voxels."""
        total = self.phases.size
        return (total - self.void_count) / total if total > 0 else 0.0

    def summary(self) -> str:
        sx, sy, sz = self.shape_mm
        return (
            f"VoxelResult: {self.shape_voxels} voxels "
            f"({sx:.2f} x {sy:.2f} x {sz:.2f} mm)\n"
            f"  Phase 1: {self.phase1_count:,} voxels\n"
            f"  Phase 2: {self.phase2_count:,} voxels\n"
            f"  Void:    {self.void_count:,} voxels\n"
            f"  Volume fraction: {self.volume_fraction:.2%}"
        )

    def replaced(self, **kwargs) -> "VoxelResult":
        """Return a copy with selected fields replaced."""
        return VoxelResult(
            phases=kwargs.get("phases", self.phases),
            raw_field=kwargs.get("raw_field", self.raw_field),
            config=kwargs.get("config", self.config),
            voxel_to_mm=kwargs.get("voxel_to_mm", self.voxel_to_mm),
        )


class VoxelGridBuilder:
    """Build a phase-assigned voxel grid from a topology and config.

    Usage
    -----
    >>> builder = VoxelGridBuilder(config)
    >>> result = builder.build()
    >>> print(result.summary())
    """

    def __init__(self, config: LatticeConfig):
        self.config = config
        self.topology: TopologyBase = get_topology(config.topology_type)

    def build(self) -> VoxelResult:
        """Execute topology evaluation and phase assignment."""
        scale = self.config.voxel_to_mm

        logger.info(
            "Building %s lattice: %s cells at resolution %d",
            self.config.topology_type,
            self.config.n_cells,
            self.config.resolution,
        )

        field = self.topology.evaluate(
            self.config.resolution,
            self.config.n_cells,
            config=self.config,
            rod_thickness=self.config.rod_thickness_voxels,
            node_radius=self.config.node_radius_voxels,
            max_workers=self.config.max_workers,
        )
        phases = self.topology.assign_phases(field, self.config)

        result = VoxelResult(
            phases=phases,
            raw_field=field,
            config=self.config,
            voxel_to_mm=scale,
        )
        logger.info(result.summary())
        return result
