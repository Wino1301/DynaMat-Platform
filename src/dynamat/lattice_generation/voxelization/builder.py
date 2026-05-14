"""VoxelGridBuilder: topology + config -> phase-assigned voxel grid.

Follows the configure-once, compute-many pattern from SHPB core.

After topology evaluation, the oversized grid is center-cropped to
``config.lattice_region_voxels`` — the exact voxel count corresponding
to the physical ``lattice_region_mm`` (``specimen_size_mm`` minus ring
extension in Z). Ring extension is added later in SpecimenClipper so
the final grid matches ``config.target_shape_voxels``.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from dynamat.lattice_generation.topologies import TopologyBase, get_topology
from dynamat.lattice_generation.topologies.transforms import compute_crop_slices
from dynamat.lattice_generation.voxelization.result import VoxelResult

if TYPE_CHECKING:
    # Annotation-only — runtime usage of LatticeConfig in this module is
    # attribute access only. Avoids a cycle through shaping/clipper.py
    # when imported transitively from config/export.py.
    from dynamat.lattice_generation.config import LatticeConfig

logger = logging.getLogger(__name__)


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
