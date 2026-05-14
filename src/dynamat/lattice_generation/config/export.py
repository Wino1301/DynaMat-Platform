"""
Configuration for the export stage — formats, symmetry crop, mesh decimation.

Role
----
Bundles every knob the export step needs: which formats to write
(``"kfile"`` / ``"stl"`` / ``"obj"`` / ``"npz"``), output filenames,
phase-name labels for K-file comments, an optional symmetry crop applied
before all exports, and STL/OBJ face-count reduction tuning.

Consumed by :class:`LatticeGenerator._export`. Each format dispatches to
its own exporter in :mod:`dynamat.lattice_generation.io`.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. Each field is a
candidate ``dyn:hasLatticeExport*`` property.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.lattice` — sibling
  :class:`LatticeConfig`
- :mod:`dynamat.lattice_generation.shaping.symmetry` — owns
  ``VALID_SYMMETRY_MODES`` (the single source of truth for symmetry
  cropping mode names)
- :mod:`dynamat.lattice_generation.io` — consumes ``formats`` /
  ``output_dir`` / ``phase_names`` / mesh decimation knobs
"""
from __future__ import annotations

from dataclasses import dataclass

# Cycle-safe because shaping/clipper.py uses TYPE_CHECKING for its
# LatticeConfig import — see the comment in shaping/clipper.py.
from dynamat.lattice_generation.shaping.symmetry import VALID_SYMMETRY_MODES


@dataclass
class ExportConfig:
    """
    Output configuration for the export stage.

    Attributes
    ----------
    formats : tuple[str, ...]
        Sequence of export formats to run, in order. Recognised values
        are ``"kfile"`` (LS-DYNA solid-element keyword), ``"stl"`` and
        ``"obj"`` (per-phase surface meshes via marching cubes), and
        ``"npz"`` (compressed voxel round-trip). Unknown values are
        logged and skipped.
    output_dir : str
        Directory to write artefacts into. Created if missing.
    project_name : str
        Filename prefix shared across all formats.
    specimen_name : str
        Filename suffix identifying this specific specimen. The final
        base name is ``{project_name}_{specimen_name}``.
    phase_names : tuple[str, str]
        Human-readable labels for phase 1 and phase 2. Used in
        K-file comments and STL/OBJ filename suffixes.
    symmetry : str
        Symmetry crop applied to the voxel grid before export. One of
        ``VALID_SYMMETRY_MODES`` (``"full"``, ``"half_x"``, ``"half_y"``,
        ``"half_z"``, ``"quarter_xy"``, ``"octant"``). The kept octant
        is always the positive end of each cropped axis, so symmetry
        planes sit on the min face (x=0 / y=0 / z=0). Geometry-only:
        boundary conditions are *not* emitted.
    mesh_step_size : int
        Marching-cubes stride for STL/OBJ export. ``1`` = full
        resolution; ``2`` = every other voxel (≈4× fewer faces,
        blockier surfaces). Cheap face-count reduction.
    mesh_simplify : float | None
        Quadric-error-metric (QEM) target fraction in ``(0, 1)``, or
        ``None`` to skip. ``0.3`` keeps 30% of faces; combines
        multiplicatively with ``mesh_step_size``.

    Notes
    -----
    ``mesh_step_size`` and ``mesh_simplify`` compose: ``step_size=2,
    simplify=0.3`` typically yields ~6% of raw face count. Both are
    ignored for non-mesh formats.
    """

    formats: tuple[str, ...] = ("kfile",)
    output_dir: str = "."
    project_name: str = "lattice"
    specimen_name: str = "specimen_001"
    phase_names: tuple[str, str] = ("Phase1", "Phase2")
    symmetry: str = "full"
    mesh_step_size: int = 1
    mesh_simplify: float | None = None

    def __post_init__(self) -> None:
        """Validate symmetry mode + decimation knobs; raise on bad input."""
        if self.symmetry not in VALID_SYMMETRY_MODES:
            raise ValueError(
                f"symmetry must be one of {VALID_SYMMETRY_MODES}, "
                f"got {self.symmetry!r}"
            )
        if self.mesh_step_size < 1:
            raise ValueError(
                f"mesh_step_size must be >= 1, got {self.mesh_step_size}"
            )
        if self.mesh_simplify is not None and not (0.0 < self.mesh_simplify < 1.0):
            raise ValueError(
                f"mesh_simplify must be in (0, 1) or None, got {self.mesh_simplify}"
            )
