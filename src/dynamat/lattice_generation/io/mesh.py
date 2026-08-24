"""
``MeshExporter`` — per-phase STL / OBJ surface meshes via marching cubes.

Role
----
Extracts a triangulated surface mesh per material phase using
``skimage.measure.marching_cubes`` and writes one file per phase via
``trimesh``. Uses ``skimage`` directly (rather than
``trimesh.voxel.VoxelGrid``) so the marching-cubes stride is a
tunable knob; optionally layers quadric-error-metric (QEM)
simplification on top via ``trimesh.Trimesh.simplify_quadric_decimation``.

Face-count reduction has two orthogonal knobs that compose:

- ``step_size`` — marching-cubes stride. ``1`` = full resolution. A
  stride of ``s`` samples every ``s``-th voxel along each axis,
  giving roughly ``1/s²`` faces. Cheap but lossy — surfaces become
  blockier at higher strides.
- ``simplify`` — QEM target fraction in ``(0, 1)``. ``None`` = off.
  ``0.3`` keeps 30% of faces, collapsing coplanar regions first so
  flat areas reduce to few triangles while curved areas are
  preserved. Requires ``fast-simplification`` or ``open3d`` installed
  (the underlying ``trimesh`` simplify backend).

The two stack: ``step_size=2, simplify=0.3`` gives roughly
``(1/4) × 0.3 = 7.5%`` of the raw face count.

Ontology Terms
--------------
None — pure file-format serialiser. STL / OBJ outputs are consumed
by external CAD / mesh tools, not by the DynaMat ontology layer.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.voxelization.result` — input type
- :mod:`dynamat.lattice_generation.generator` —
  :meth:`LatticeGenerator._export` invokes this exporter when
  ``"stl"`` or ``"obj"`` is in ``ExportConfig.formats``
- :mod:`dynamat.lattice_generation.config.export` — provides the
  ``mesh_step_size`` and ``mesh_simplify`` knobs
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dynamat.lattice_generation.voxelization import VoxelResult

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
    """
    Per-phase STL / OBJ surface mesh exporter.

    Requires ``trimesh`` and ``scikit-image`` at export time (imported
    lazily inside :meth:`export`). ``fast-simplification`` or
    ``open3d`` is required only when ``simplify`` is set.

    See Also
    --------
    KFileExporter, AleKFileExporter : LS-DYNA hex-mesh siblings.

    Examples
    --------
    >>> exporter = MeshExporter()
    >>> paths = exporter.export(voxel_result, Path("mesh.stl"), fmt="stl")

    Aggressive decimation:

    >>> paths = exporter.export(
    ...     voxel_result, Path("mesh.stl"), fmt="stl",
    ...     step_size=2, simplify=0.3,
    ... )
    """

    def export(
        self,
        voxel_result: VoxelResult,
        path: str | Path,
        fmt: str = "stl",
        phase_names: tuple[str, str] = ("Phase1", "Phase2"),
        step_size: int = 1,
        simplify: float | None = None,
    ) -> list[Path]:
        """
        Export per-phase surface meshes via marching cubes + optional QEM.

        Parameters
        ----------
        voxel_result : VoxelResult
            The voxel grid to export.
        path : str or Path
            Output directory or base path. If ``path`` has a suffix
            the parent directory is used and the suffix is stripped
            to build a base name; otherwise ``path`` itself is the
            output directory and ``"lattice"`` is the base name.
            Files land at ``{output_dir}/{base}_{phase_name}.{fmt}``.
        fmt : str, optional
            Output format — ``"stl"`` or ``"obj"``. Default ``"stl"``.
        phase_names : tuple[str, str], optional
            Filename suffix per material phase. Default
            ``("Phase1", "Phase2")``.
        step_size : int, optional
            Marching-cubes stride. ``1`` = full resolution (default);
            ``2`` = every other voxel (~4× fewer faces, blockier);
            ``3`` = ~9× fewer. Applied at the marching-cubes stage —
            cheaper than post-MC decimation but lossy.
        simplify : float or None, optional
            QEM target fraction in ``(0, 1)``. ``None`` = off
            (default). ``0.3`` = keep 30% of faces. Preserves sharp
            features; collapses coplanar regions first. Requires a
            fast-simplification or open3d backend; falls back to the
            unsimplified mesh with a warning if neither is available.

        Returns
        -------
        list[Path]
            Paths to the written mesh files. Phases with zero voxels
            are skipped silently (logged at WARNING level).

        Raises
        ------
        ValueError
            If ``step_size < 1`` or ``simplify`` is not in ``(0, 1)``
            and not ``None``.

        Notes
        -----
        The boundary voxels are padded by one cell of zeros before
        marching cubes runs so the iso-surface closes cleanly at the
        grid edge; the resulting vertices are shifted back by one
        voxel in physical units to undo the pad offset.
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
        paths: list[Path] = []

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
