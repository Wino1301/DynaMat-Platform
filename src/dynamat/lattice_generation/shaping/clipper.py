"""
``SpecimenClipper`` — cylindrical clipping, outer ring, ring extension.

Role
----
Third behaviour-bearing stage of the lattice-generation pipeline,
applied after :class:`VoxelGridBuilder` (and optional
:class:`PorosityInjector`). Trims the lattice region down to the
requested specimen shape and optionally adds a structural outer ring
plus axial ring extension above and below the lattice.

All geometry operates in physical millimetres — voxel indices are
converted to mm via per-axis ``voxel_to_mm`` before distance checks,
so clipping is correct even when voxels are not perfectly isotropic
(e.g. when ``cell_lengths_mm`` are not integer multiples of
``voxel_size_mm`` and per-axis pitch differs slightly).

Distance computation is lazy and cached across the three optional
steps: ``distances_mm`` is initialised to ``None`` and computed on
first need, so the cylindrical clip + outer ring + ring extension
share a single XY radial-distance array per :meth:`clip` call.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The
:class:`LatticeConfig` fields read here (``specimen_shape``,
``cylinder_radius_mm``, ``add_outer_ring``, ``outer_ring_thickness_mm``,
``add_ring_extension``, ``ring_extension_mm``) are candidate
``dyn:hasLattice*`` properties.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.lattice` — ``LatticeConfig``
  source (annotation-only here; TYPE_CHECKING-guarded import to
  avoid a runtime cycle through ``shaping/__init__.py``)
- :mod:`dynamat.lattice_generation.voxelization.result` — consumes
  :class:`VoxelResult` in, returns a copy via
  :meth:`VoxelResult.replaced`
- :mod:`dynamat.lattice_generation.shaping.symmetry` — sibling
  :class:`SymmetryCropper` (applied independently in the export stage)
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
    """
    Specimen shaping — cylindrical clip + outer ring + ring extension.

    All three operations are independently gated on
    :class:`LatticeConfig` fields and skip cleanly when disabled. The
    clipper holds the config by reference; mutate at your own risk.

    Parameters
    ----------
    config : LatticeConfig
        Lattice configuration. Read for ``specimen_shape``,
        ``cylinder_radius_mm``, ``add_outer_ring``,
        ``outer_ring_thickness_mm`` /
        ``outer_ring_thickness_voxels``, ``add_ring_extension``,
        ``ring_extension_mm`` / ``ring_extension_voxels``.

    Attributes
    ----------
    config : LatticeConfig
        The provided configuration.

    See Also
    --------
    SymmetryCropper : sibling stage that crops to a symmetry octant
        for FEA meshes. Applied separately in the export stage rather
        than here, because symmetry cropping is export-format-
        specific while specimen shaping is intrinsic to the geometry.

    Examples
    --------
    >>> clipper = SpecimenClipper(config)
    >>> result = clipper.clip(voxel_result)
    """

    def __init__(self, config: LatticeConfig):
        self.config = config

    def clip(self, voxel_result: VoxelResult) -> VoxelResult:
        """
        Apply all enabled post-processing steps, returning a new VoxelResult.

        The three steps run in fixed order:

        1. **Cylindrical clip** — zeros voxels outside a disc of radius
           ``cylinder_radius_mm``. Gated on
           ``config.specimen_shape == "cylinder"``.
        2. **Outer ring** — overwrites the annular shell at the
           cylinder boundary with phase 1, producing a structural
           ring around the lattice interior. Gated on
           ``config.add_outer_ring``.
        3. **Ring extension** — extends the outer-ring annulus above
           and below the lattice along Z via ``np.concatenate``,
           padding the grid by ``ring_extension_voxels`` on each
           side. Gated on ``config.add_ring_extension``.

        Parameters
        ----------
        voxel_result : VoxelResult
            Input grid produced by :class:`VoxelGridBuilder` (and
            optionally :class:`PorosityInjector`).

        Returns
        -------
        VoxelResult
            New result with the shaped phase grid. ``raw_field``,
            ``config``, and ``voxel_to_mm`` are carried over unchanged
            via :meth:`VoxelResult.replaced`.

        Notes
        -----
        The XY radial-distance array used by all three steps is
        computed lazily on first need and cached on a local
        ``distances_mm`` variable; this avoids recomputing it when
        ring features are enabled alongside the cylindrical clip.
        """
        grid = voxel_result.phases.copy()
        voxel_to_mm = voxel_result.voxel_to_mm
        distances_mm: np.ndarray | None = None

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
        voxel_to_mm: tuple[float, float, float],
    ) -> np.ndarray:
        """2D radial distance from the XY centre of the grid, in millimetres."""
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

    def _outer_ring_mask(self, distances_mm: np.ndarray) -> np.ndarray:
        """XY annular mask covering the outer cylindrical shell.

        Single source of truth for the
        ``(distances_mm <= cylinder_radius_mm) &
        (distances_mm >= cylinder_radius_mm - outer_ring_thickness_mm)``
        expression — shared between :meth:`_add_outer_ring` and
        :meth:`_add_ring_extension`.
        """
        r_mm = self.config.cylinder_radius_mm
        t_mm = self.config.outer_ring_thickness_mm
        return (distances_mm <= r_mm) & (distances_mm >= (r_mm - t_mm))

    def _cylindrical_clip(
        self,
        grid: np.ndarray,
        voxel_to_mm: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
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
        edge_mask = self._outer_ring_mask(distances_mm)
        nz = grid.shape[2]
        for z in range(nz):
            grid[:, :, z][edge_mask] = 1
        return grid

    def _add_ring_extension(
        self, grid: np.ndarray, distances_mm: np.ndarray,
    ) -> np.ndarray:
        """Extend the outer ring above and below the lattice along Z."""
        edge_mask = self._outer_ring_mask(distances_mm)
        ext = self.config.ring_extension_voxels

        ring_layer = edge_mask[:, :, np.newaxis].astype(grid.dtype)
        top = np.repeat(ring_layer, ext, axis=2)
        bottom = np.repeat(ring_layer, ext, axis=2)
        grid = np.concatenate((bottom, grid, top), axis=2)
        return grid
