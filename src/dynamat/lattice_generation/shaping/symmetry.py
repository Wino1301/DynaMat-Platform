"""SymmetryCropper: half / quarter / octant cropping for FEA symmetry meshes.

Geometry-only: boundary conditions on the exposed symmetry planes are
left for the downstream keyword writer.
"""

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
    """Crop a voxel grid to half / quarter / octant for FEA symmetry meshes.

    The kept octant is always the positive end of each cropped axis, so
    the symmetry planes sit on the min face (index 0) of the cropped grid
    — which is the natural convention for symmetry BCs (x=0, y=0, z=0).
    Geometry-only: no BC keywords are emitted.

    Modes
    -----
    ``full``        — no crop (identity)
    ``half_x``      — keep ``[nx//2:, :, :]`` (symmetry plane at x=0)
    ``half_y``      — keep ``[:, ny//2:, :]``
    ``half_z``      — keep ``[:, :, nz//2:]``
    ``quarter_xy``  — keep ``[nx//2:, ny//2:, :]``
    ``octant``      — keep ``[nx//2:, ny//2:, nz//2:]``
    """

    def __init__(self, mode: str = "full"):
        if mode not in VALID_SYMMETRY_MODES:
            raise ValueError(
                f"symmetry mode must be one of {VALID_SYMMETRY_MODES}, got {mode!r}"
            )
        self.mode = mode

    def crop(self, voxel_result: VoxelResult) -> VoxelResult:
        """Return a new VoxelResult cropped to the configured symmetry octant."""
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
        return {
            "half_x": "x",
            "half_y": "y",
            "half_z": "z",
            "quarter_xy": "xy",
            "octant": "xyz",
        }[self.mode]
