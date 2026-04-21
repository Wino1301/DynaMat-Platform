"""MeshExporter: voxel grid -> per-phase STL/OBJ via marching cubes.

Uses ``skimage.measure.marching_cubes`` directly (rather than
``trimesh.voxel.VoxelGrid``) so the marching-cubes stride is a tunable
knob, and layers optional quadric-error-metric (QEM) simplification on
top via ``trimesh.Trimesh.simplify_quadric_decimation``.

Face-count reduction has two orthogonal knobs:

- ``step_size``  : MC stride. ``1`` = full resolution. ``s`` = every
  ``s``-th voxel along each axis, giving ``~1/s²`` face count. Cheap,
  lossy (blockier surface at higher strides).
- ``simplify``   : QEM target fraction. ``None`` = off. ``0.3`` keeps
  30% of faces, collapsing coplanar regions first (flat areas → few
  triangles; curved areas preserved). Requires ``fast-simplification``
  or ``open3d`` installed.

The two knobs stack: ``step_size=2, simplify=0.3`` gives roughly
``1/4 × 0.3 = 7.5%`` of the raw face count.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _simplify_mesh(mesh, keep_fraction: float):
    """Apply QEM simplification, keeping ``keep_fraction`` of the faces.

    Returns the mesh unchanged on backend miss.

    Note: trimesh's ``simplify_quadric_decimation(percent=X)`` interprets
    ``X`` as the *reduction* fraction, so we pass ``1 - keep_fraction``.
    """
    try:
        return mesh.simplify_quadric_decimation(percent=1.0 - keep_fraction)
    except Exception as exc:
        logger.warning(
            "QEM simplify unavailable (%s); falling back to un-simplified mesh. "
            "Install one of: `pip install fast-simplification`, or `pip install open3d`.",
            exc,
        )
        return mesh


class MeshExporter:
    """Export per-phase surface meshes (STL or OBJ) from a voxel grid.

    Requires ``trimesh`` and ``scikit-image``. ``fast-simplification`` or
    ``open3d`` is required only when ``simplify`` is set.

    Usage
    -----
    >>> exporter = MeshExporter()
    >>> paths = exporter.export(voxel_result, Path("mesh.stl"), fmt="stl")

    Aggressive decimation example::

        paths = exporter.export(
            voxel_result, Path("mesh.stl"), fmt="stl",
            step_size=2, simplify=0.3,
        )
    """

    def export(
        self,
        voxel_result,
        path,
        fmt: str = "stl",
        phase_names: Tuple[str, str] = ("Phase1", "Phase2"),
        step_size: int = 1,
        simplify: Optional[float] = None,
    ) -> List[Path]:
        """Export per-phase meshes via marching cubes + optional simplification.

        Parameters
        ----------
        voxel_result : VoxelResult
            The voxel grid to export.
        path : str or Path
            Output directory or base path (files named ``{base}_{phase}.{fmt}``).
        fmt : str
            Output format: ``"stl"`` or ``"obj"``.
        phase_names : tuple of str
            Names for the two material phases (used in filenames).
        step_size : int
            Marching-cubes stride. 1 = full resolution; 2 = every other voxel
            (~4x fewer faces, blockier); 3 = ~9x fewer. Applied at the MC
            stage — cheaper than post-MC decimation but lossy.
        simplify : float or None
            QEM target fraction in (0, 1). None = off. 0.3 = keep 30% of
            faces. Preserves sharp features; collapses coplanar regions
            first. Requires a fast-simplification / open3d backend.

        Returns
        -------
        list of Path
            Paths to the written mesh files.
        """
        import trimesh
        from skimage.measure import marching_cubes

        if step_size < 1:
            raise ValueError(f"step_size must be >= 1, got {step_size}")
        if simplify is not None and not (0.0 < simplify < 1.0):
            raise ValueError(
                f"simplify must be in (0, 1) or None, got {simplify}"
            )

        path = Path(path)
        if path.suffix:
            output_dir = path.parent
            base_name = path.stem
        else:
            output_dir = path
            base_name = "lattice"
        output_dir.mkdir(parents=True, exist_ok=True)

        scale = voxel_result.voxel_to_mm
        phases = voxel_result.phases
        paths: List[Path] = []

        for phase_id, phase_name in zip([1, 2], phase_names):
            mask = phases == phase_id
            if not np.any(mask):
                logger.warning("Phase %d (%s) has no voxels, skipping.", phase_id, phase_name)
                continue

            # skimage needs a padded float field so MC hits the boundary cleanly.
            padded = np.pad(mask.astype(np.uint8), 1, mode="constant")
            verts, faces, _, _ = marching_cubes(
                padded,
                level=0.5,
                spacing=scale,
                step_size=step_size,
                allow_degenerate=False,
            )
            # Undo the pad offset (one voxel in physical units per axis).
            verts = verts - np.array(scale)

            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            raw_faces = len(mesh.faces)

            if simplify is not None:
                mesh = _simplify_mesh(mesh, simplify)

            out_path = output_dir / f"{base_name}_{phase_name}.{fmt}"
            mesh.export(str(out_path))
            paths.append(out_path)
            logger.info(
                "Exported %s: %d verts, %d faces (raw=%d, step_size=%d, simplify=%s) -> %s",
                phase_name, len(mesh.vertices), len(mesh.faces),
                raw_faces, step_size, simplify, out_path,
            )

        return paths
