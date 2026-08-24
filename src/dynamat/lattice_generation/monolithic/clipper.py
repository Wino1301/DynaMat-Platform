"""
``MonolithicClipper`` — specimen-shape clip without ring features.

Role
----
Third stage of the monolithic pipeline. Trims the dense fill to the
requested specimen shape (``"block"`` keeps the bounding box,
``"cylinder"`` clips XY to a disc of radius
``cylinder_radius_mm``). Unlike :class:`SpecimenClipper` from the
lattice pipeline, this clipper does **not** apply outer-ring or
ring-extension features — those are manufacturing artefacts specific
to printed lattice specimens and have no analogue in cast / AM
monolithic parts. The SHACL shape on
:class:`dyn:MonolithicManufacturingInstance` mirrors this by
forbidding ring properties altogether.

Ontology Terms
--------------
- ``dyn:MonolithicManufacturingInstance`` — the class whose SHACL shape
  forbids the ring properties this clipper deliberately omits

Related Modules
---------------
- :mod:`dynamat.lattice_generation.shaping.clipper` — sibling
  :class:`SpecimenClipper` for lattice (carries ring features)
- :mod:`dynamat.lattice_generation.monolithic.config` —
  :class:`MonolithicConfig` source
"""
from __future__ import annotations

import logging

import numpy as np

from dynamat.lattice_generation.monolithic.config import MonolithicConfig
from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)


class MonolithicClipper:
    """
    Apply the specimen-shape crop to a monolithic voxel grid.

    Parameters
    ----------
    config : MonolithicConfig
        Read for ``specimen_shape`` and ``cylinder_radius_mm``.

    See Also
    --------
    SpecimenClipper : lattice-pipeline sibling that adds ring features.

    Examples
    --------
    >>> clipper = MonolithicClipper(MonolithicConfig(specimen_shape="cylinder"))
    >>> result = clipper.clip(voxel_result)
    """

    def __init__(self, config: MonolithicConfig):
        self.config = config

    def clip(self, voxel_result: VoxelResult) -> VoxelResult:
        """
        Apply the cylindrical clip (if enabled) and return a new VoxelResult.

        ``specimen_shape == "block"`` is a no-op (the bounding box is
        already the grid extent). ``specimen_shape == "cylinder"``
        zeros voxels outside a disc of radius ``cylinder_radius_mm``.

        Parameters
        ----------
        voxel_result : VoxelResult
            Output of :class:`MonolithicVoxelBuilder` (or
            :class:`MonolithicPorosityInjector` if porosity is
            enabled).

        Returns
        -------
        VoxelResult
            New result with the shape-clipped phase grid.
        """
        if self.config.specimen_shape != "cylinder":
            return voxel_result

        grid = voxel_result.phases.copy()
        voxel_to_mm = voxel_result.voxel_to_mm
        nx, ny = grid.shape[0], grid.shape[1]
        vx, vy = voxel_to_mm[0], voxel_to_mm[1]

        x_idx, y_idx = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        cx_mm = (nx - 1) / 2.0 * vx
        cy_mm = (ny - 1) / 2.0 * vy
        distances_mm = np.sqrt(
            (x_idx * vx - cx_mm) ** 2 + (y_idx * vy - cy_mm) ** 2
        )
        mask = distances_mm <= self.config.cylinder_radius_mm

        for z in range(grid.shape[2]):
            grid[:, :, z] = np.where(mask, grid[:, :, z], 0)

        logger.info(
            "Monolithic cylindrical clip: radius=%.3f mm",
            self.config.cylinder_radius_mm,
        )
        return voxel_result.replaced(phases=grid)
