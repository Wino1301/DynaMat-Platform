"""
``MonolithicVoxelBuilder`` — uniform-fill phase-1 voxel grid.

Role
----
First stage of the monolithic pipeline. Produces a dense grid where
every voxel is phase 1, at ``target_shape_voxels`` resolution. No
topology evaluation, no phase-2 dispersion — the resulting
:class:`VoxelResult` is then optionally void-carved by
:class:`MonolithicPorosityInjector` and shape-clipped by
:class:`MonolithicClipper`.

The output is a standard :class:`VoxelResult` (the same dataclass
used by the lattice pipeline). The downstream consumers
(:class:`SymmetryCropper`, the I/O layer) duck-type on
``voxel_result.phases`` + ``voxel_to_mm``, so no parallel result
type is needed.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.monolithic.config` —
  :class:`MonolithicConfig` source
- :mod:`dynamat.lattice_generation.voxelization.result` —
  :class:`VoxelResult` is the output type
"""
from __future__ import annotations

import logging

import numpy as np

from dynamat.lattice_generation.monolithic.config import MonolithicConfig
from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)


class MonolithicVoxelBuilder:
    """
    Build a dense single-material voxel grid sized to the config.

    Parameters
    ----------
    config : MonolithicConfig
        Geometry inputs. Read for ``target_shape_voxels`` and
        ``voxel_to_mm``.

    Examples
    --------
    >>> builder = MonolithicVoxelBuilder(MonolithicConfig())
    >>> result = builder.build()
    """

    def __init__(self, config: MonolithicConfig):
        self.config = config

    def build(self) -> VoxelResult:
        """
        Produce a uniform-fill phase-1 grid sized to ``config.target_shape_voxels``.

        Returns
        -------
        VoxelResult
            ``phases`` is a uint8 array filled with ``1``; ``raw_field``
            is the same array as float32 (kept for duck-compat with
            lattice-pipeline consumers that look at ``raw_field`` even
            though it has no semantic meaning here).
        """
        nx, ny, nz = self.config.target_shape_voxels
        phases = np.ones((nx, ny, nz), dtype=np.uint8)
        raw_field = phases.astype(np.float32)
        logger.info(
            "Monolithic uniform fill: %s voxels, material=%s",
            (nx, ny, nz), self.config.material_name,
        )
        return VoxelResult(
            phases=phases,
            raw_field=raw_field,
            config=self.config,
            voxel_to_mm=self.config.voxel_to_mm,
        )
