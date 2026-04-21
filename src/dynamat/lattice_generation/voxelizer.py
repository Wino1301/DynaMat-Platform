"""VoxelGridBuilder: topology + config -> phase-assigned voxel grid.

Follows the configure-once, compute-many pattern from SHPB core.

After topology evaluation, the oversized grid is center-cropped to
``config.lattice_region_voxels`` — the exact voxel count corresponding
to the physical ``lattice_region_mm`` (``specimen_size_mm`` minus ring
extension in Z). Ring extension is added later in SpecimenClipper so
the final grid matches ``config.target_shape_voxels``.
"""

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from dynamat.lattice_generation.config import LatticeConfig
from dynamat.lattice_generation.topologies import TopologyBase, get_topology
from dynamat.lattice_generation.transforms import compute_crop_slices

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
        return VoxelResult(
            phases=kwargs.get("phases", self.phases),
            raw_field=kwargs.get("raw_field", self.raw_field),
            config=kwargs.get("config", self.config),
            voxel_to_mm=kwargs.get("voxel_to_mm", self.voxel_to_mm),
        )


class VoxelGridBuilder:
    """Build a phase-assigned voxel grid from a topology and config.

    Build steps:
      1. Evaluate the topology field over the full ``n_cells`` super-cell.
      2. Assign phases from the field.
      3. Center-crop to ``config.lattice_region_voxels`` so the output
         matches the requested physical ``lattice_region_mm`` exactly.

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
        """Execute topology evaluation, phase assignment, and crop to target."""
        cfg = self.config
        scale = cfg.voxel_to_mm
        resolution = cfg.resolution_per_axis

        logger.info(
            "Building %s lattice: n_cells=%s resolution_per_axis=%s",
            cfg.topology_type, cfg.n_cells, resolution,
        )

        field = self.topology.evaluate(
            resolution,
            cfg.n_cells,
            config=cfg,
            rod_thickness=cfg.rod_thickness_voxels,
            node_radius=cfg.node_radius_voxels,
            max_workers=cfg.max_workers,
        )
        phases = self.topology.assign_phases(field, cfg)

        # Center-crop to exact physical extent.
        target = cfg.lattice_region_voxels
        if phases.shape != tuple(target):
            slices = compute_crop_slices(phases.shape, target)
            phases = phases[slices[0], slices[1], slices[2]]
            field = field[slices[0], slices[1], slices[2]]

        result = VoxelResult(
            phases=phases,
            raw_field=field,
            config=cfg,
            voxel_to_mm=scale,
        )
        logger.info(result.summary())
        return result
