"""MeshExporter: voxel grid -> per-phase STL/OBJ via trimesh marching cubes.

Extracted from inline notebook code in Gyroid_Structure_Gen.ipynb cell 12.
"""

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class MeshExporter:
    """Export per-phase surface meshes (STL or OBJ) from a voxel grid.

    Requires ``trimesh`` to be installed.

    Usage
    -----
    >>> exporter = MeshExporter()
    >>> paths = exporter.export(voxel_result, Path("output"), fmt="stl")
    """

    def export(
        self,
        voxel_result,
        path,
        fmt: str = "stl",
        phase_names: Tuple[str, str] = ("Phase1", "Phase2"),
    ) -> List[Path]:
        """Export per-phase meshes via marching cubes.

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

        Returns
        -------
        list of Path
            Paths to the written mesh files.
        """
        import trimesh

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

            voxel_grid = trimesh.voxel.VoxelGrid(mask)
            mesh = voxel_grid.marching_cubes
            mesh.vertices *= np.array(scale)

            out_path = output_dir / f"{base_name}_{phase_name}.{fmt}"
            mesh.export(str(out_path))
            paths.append(out_path)
            logger.info(
                "Exported %s mesh: %d vertices, %d faces -> %s",
                phase_name, len(mesh.vertices), len(mesh.faces), out_path,
            )

        return paths
