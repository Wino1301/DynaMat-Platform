"""KFileExporter: voxel grid -> LS-DYNA keyword file.

Extracted from inline notebook code in Gyroid_Structure_Gen.ipynb cell 11.
Converts non-void voxels to 8-node hexahedral solid elements with part_id
distinguishing material phases.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class KFileExporter:
    """Export a voxel grid as an LS-DYNA keyword (.k) file.

    Usage
    -----
    >>> exporter = KFileExporter()
    >>> path = exporter.export(voxel_result, Path("mesh.k"))
    """

    # Corner offsets for hex element node numbering
    _HEX_OFFSETS = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ])

    def export(
        self,
        voxel_result,
        path,
        phase_names: Tuple[str, str] = ("Phase1", "Phase2"),
    ) -> Path:
        """Write LS-DYNA keyword file from voxel grid.

        Parameters
        ----------
        voxel_result : VoxelResult
            The voxel grid to export.
        path : str or Path
            Output file path.
        phase_names : tuple of str
            Names for the two material phases (used in comments).

        Returns
        -------
        Path
            The written file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        phases = voxel_result.phases
        scale = voxel_result.voxel_to_mm

        # Collect non-void voxels by phase
        phase1_voxels = np.argwhere(phases == 1)
        phase2_voxels = np.argwhere(phases == 2)

        # Build node dict and element list
        node_dict: Dict[int, Tuple[float, float, float]] = {}
        elements: List[Dict] = []
        grid_to_node: Dict[Tuple[int, int, int], int] = {}
        node_id = 1
        element_id = 1

        for part_id, voxels in [(1, phase1_voxels), (2, phase2_voxels)]:
            for voxel in voxels:
                corner_ids = []
                for offset in self._HEX_OFFSETS:
                    coord = tuple(voxel + offset)
                    if coord not in grid_to_node:
                        grid_to_node[coord] = node_id
                        node_dict[node_id] = (
                            coord[0] * scale[0],
                            coord[1] * scale[1],
                            coord[2] * scale[2],
                        )
                        node_id += 1
                    corner_ids.append(grid_to_node[coord])
                elements.append({
                    "element_id": element_id,
                    "node_ids": corner_ids,
                    "part_id": part_id,
                })
                element_id += 1

        # Write keyword file
        with open(path, "w") as f:
            f.write("*KEYWORD\n")
            f.write(f"$ {phase_names[0]} = Part 1, {phase_names[1]} = Part 2\n")
            f.write("*NODE\n")
            for nid, (x, y, z) in sorted(node_dict.items()):
                f.write(f"{nid:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n")
            f.write("*ELEMENT_SOLID\n")
            for elem in elements:
                nids = elem["node_ids"]
                f.write(
                    f"{elem['element_id']:8d}{elem['part_id']:8d}"
                    + "".join(f"{n:8d}" for n in nids)
                    + "\n"
                )
            f.write("*END\n")

        n_nodes = len(node_dict)
        n_elems = len(elements)
        logger.info(
            "K-file exported: %d nodes, %d elements -> %s",
            n_nodes, n_elems, path,
        )
        return path
