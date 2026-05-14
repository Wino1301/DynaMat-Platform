"""ExportConfig: configuration for the export stage (formats, symmetry, mesh decimation).

``symmetry`` crops the voxel grid to a half / quarter / octant before
export for FEA symmetry meshes. The kept octant is always the positive
end of each cropped axis, so symmetry planes sit on the min face
(x=0 / y=0 / z=0). Geometry-only; BCs are not emitted. Valid values:
``"full"``, ``"half_x"``, ``"half_y"``, ``"half_z"``, ``"quarter_xy"``,
``"octant"``.

``mesh_step_size`` and ``mesh_simplify`` control STL/OBJ face-count
reduction. ``mesh_step_size`` is the marching-cubes stride (1 = full,
2 = ~4x fewer faces, ...); ``mesh_simplify`` is the QEM target
fraction in (0, 1), or ``None`` to skip simplification. The two knobs
compose.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class ExportConfig:
    """Export configuration."""

    formats: Tuple[str, ...] = ("kfile",)
    output_dir: str = "."
    project_name: str = "lattice"
    specimen_name: str = "specimen_001"
    phase_names: Tuple[str, str] = ("Phase1", "Phase2")
    symmetry: str = "full"
    mesh_step_size: int = 1
    mesh_simplify: Optional[float] = None

    def __post_init__(self) -> None:
        valid = ("full", "half_x", "half_y", "half_z", "quarter_xy", "octant")
        if self.symmetry not in valid:
            raise ValueError(
                f"symmetry must be one of {valid}, got {self.symmetry!r}"
            )
        if self.mesh_step_size < 1:
            raise ValueError(
                f"mesh_step_size must be >= 1, got {self.mesh_step_size}"
            )
        if self.mesh_simplify is not None and not (0.0 < self.mesh_simplify < 1.0):
            raise ValueError(
                f"mesh_simplify must be in (0, 1) or None, got {self.mesh_simplify}"
            )
