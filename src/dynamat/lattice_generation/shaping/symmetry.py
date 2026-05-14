"""
``SymmetryCropper`` — half / quarter / octant cropping for FEA symmetry meshes.

Role
----
Optional pre-export crop that reduces the voxel grid to one half /
quarter / octant when the user wants to exploit symmetry in an FEA
analysis (e.g. running only one octant of a centrally-symmetric
specimen). Geometry-only — the boundary conditions on the exposed
symmetry planes are left for the downstream keyword writer to apply.

The kept octant is always the **positive** end of each cropped axis,
so the resulting symmetry planes sit on the min face (``index 0``) of
the cropped grid — which matches the natural LS-DYNA / LS-PrePost
convention for ``SPC`` symmetry boundary conditions on the
``x = 0`` / ``y = 0`` / ``z = 0`` planes.

Applied in the export stage by :meth:`LatticeGenerator._export` rather
than alongside :class:`SpecimenClipper`, because the symmetry crop is
specific to FEA output paths while specimen shaping is intrinsic to
the geometry.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The
:data:`VALID_SYMMETRY_MODES` enumeration values are candidate
``dyn:LatticeSymmetryMode`` individuals.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.export` — ``ExportConfig``
  reads :data:`VALID_SYMMETRY_MODES` for validation of its
  ``symmetry`` field (via the leaf-submodule import path to avoid
  closing a cycle through ``shaping/__init__.py``)
- :mod:`dynamat.lattice_generation.generator` — invokes the cropper
  in the export-format dispatch loop
- :mod:`dynamat.lattice_generation.shaping.clipper` — sibling shaping
  stage (specimen-shape clip, not symmetry crop)
- :mod:`dynamat.lattice_generation.voxelization.result` — consumes
  :class:`VoxelResult` in, returns a cropped copy via
  :meth:`VoxelResult.replaced`
"""
from __future__ import annotations

import logging

from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)

#: Canonical tuple of valid symmetry-crop mode names. Public — also
#: read by ``ExportConfig`` validation (via the submodule path, to
#: avoid an import cycle through ``shaping/__init__.py``).
VALID_SYMMETRY_MODES: tuple[str, ...] = (
    "full", "half_x", "half_y", "half_z", "quarter_xy", "octant",
)


class SymmetryCropper:
    """
    Crop a voxel grid to half / quarter / octant for FEA symmetry meshes.

    The kept octant is always the positive end of each cropped axis,
    so the symmetry planes sit on the min face (index 0) of the
    cropped grid — which is the natural convention for symmetry
    boundary conditions (``x = 0`` / ``y = 0`` / ``z = 0``).
    Geometry-only: no boundary-condition keywords are emitted by this
    class.

    Parameters
    ----------
    mode : str, optional
        Crop mode — must be in :data:`VALID_SYMMETRY_MODES`. Default
        ``"full"`` (no crop).

    Attributes
    ----------
    mode : str
        Echo of the constructed ``mode`` argument.

    Raises
    ------
    ValueError
        If ``mode`` is not in :data:`VALID_SYMMETRY_MODES`.

    Notes
    -----
    Mode semantics:

    - ``"full"``        — no crop (identity).
    - ``"half_x"``      — keep ``[nx//2:, :, :]`` (symmetry plane at x=0).
    - ``"half_y"``      — keep ``[:, ny//2:, :]``.
    - ``"half_z"``      — keep ``[:, :, nz//2:]``.
    - ``"quarter_xy"``  — keep ``[nx//2:, ny//2:, :]``.
    - ``"octant"``      — keep ``[nx//2:, ny//2:, nz//2:]``.
    """

    def __init__(self, mode: str = "full"):
        if mode not in VALID_SYMMETRY_MODES:
            raise ValueError(
                f"symmetry mode must be one of {VALID_SYMMETRY_MODES}, got {mode!r}"
            )
        self.mode = mode

    def crop(self, voxel_result: VoxelResult) -> VoxelResult:
        """
        Return a new ``VoxelResult`` cropped to the configured symmetry region.

        Parameters
        ----------
        voxel_result : VoxelResult
            Input grid.

        Returns
        -------
        VoxelResult
            Cropped result via :meth:`VoxelResult.replaced` — the
            ``phases`` and ``raw_field`` arrays are sliced consistently
            so both line up after cropping. The ``"full"`` mode
            short-circuits and returns the input unchanged.

        Notes
        -----
        The crop shrinks the grid's voxel-space dimensions; physical
        units (mm) are preserved via the unchanged ``voxel_to_mm``,
        so ``shape_mm`` after a half-X crop is roughly half the
        original X extent (off by one voxel in the rounding).
        """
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
        """Concatenated axis-letter string for the active mode (e.g. ``"xyz"`` for octant)."""
        return {
            "half_x": "x",
            "half_y": "y",
            "half_z": "z",
            "quarter_xy": "xy",
            "octant": "xyz",
        }[self.mode]
