"""KFileExporter: voxel grid -> LS-DYNA keyword file.

Writes a fixed-format ``.k`` file so line lengths stay predictable at any
mesh size (free-format lines grow with ID width and can exceed the
80-column limit, truncating node IDs on large meshes):

- ``*NODE``          : ``nid(8) x(16) y(16) z(16)``            = 56 chars
- ``*ELEMENT_SOLID`` : ``eid(8) pid(8) n1..n8 (8 each)``       = 80 chars

Emits ``*PART`` / ``*SECTION_SOLID`` / ``*MAT_ELASTIC`` placeholder cards
so the file is runnable as-is; material values are expected to be
overridden before a production solve.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# mm-tonne-s-MPa placeholders: steel-ish (phase 1), aluminium-ish (phase 2).
# Override via the ``materials`` parameter of ``export()``.
_DEFAULT_MATERIALS: Tuple[Tuple[float, float, float], ...] = (
    (7.8e-9, 2.0e5, 0.30),
    (2.7e-9, 7.0e4, 0.33),
)

_ID_LIMIT = 99_999_999  # 8-digit fixed-format maximum


class KFileExporter:
    """Export a voxel grid as an LS-DYNA keyword (.k) file.

    Usage
    -----
    >>> exporter = KFileExporter()
    >>> path = exporter.export(voxel_result, Path("mesh.k"))
    """

    _HEX_OFFSETS = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ])

    def export(
        self,
        voxel_result,
        path,
        phase_names: Tuple[str, str] = ("Phase1", "Phase2"),
        materials: Optional[Sequence[Tuple[float, float, float]]] = None,
    ) -> Path:
        """Write LS-DYNA keyword file from voxel grid.

        Parameters
        ----------
        voxel_result : VoxelResult
            The voxel grid to export.
        path : str or Path
            Output file path.
        phase_names : tuple of str
            Part titles for phase 1 and phase 2 (used in ``*PART`` blocks).
        materials : sequence of (ro, e, pr), optional
            One ``*MAT_ELASTIC`` card per phase. Defaults to steel/Al
            placeholders in mm-tonne-s-MPa units.

        Returns
        -------
        Path
            The written file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if materials is None:
            materials = _DEFAULT_MATERIALS
        if len(materials) < 2:
            raise ValueError("materials must provide at least two (ro, e, pr) tuples")

        phases = voxel_result.phases
        scale = voxel_result.voxel_to_mm

        phase1_voxels = np.argwhere(phases == 1)
        phase2_voxels = np.argwhere(phases == 2)

        # Build a conforming mesh: phases share interface nodes via grid_to_node.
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

        n_nodes = len(node_dict)
        n_elems = len(elements)
        max_nid = max(node_dict) if node_dict else 0
        max_eid = elements[-1]["element_id"] if elements else 0
        if max_nid > _ID_LIMIT:
            raise ValueError(
                f"node id {max_nid} exceeds 8-digit fixed-format limit "
                f"({_ID_LIMIT}); reduce mesh size or move to long-format export"
            )
        if max_eid > _ID_LIMIT:
            raise ValueError(
                f"element id {max_eid} exceeds 8-digit fixed-format limit "
                f"({_ID_LIMIT}); reduce mesh size or move to long-format export"
            )

        with open(path, "w") as f:
            f.write("*KEYWORD\n")
            f.write(f"$ {phase_names[0]} = Part 1, {phase_names[1]} = Part 2\n")

            # Parts — pid, secid, mid, eosid, hgid, grav, adpopt, tmid
            for pid, title in enumerate(phase_names[:2], start=1):
                f.write("*PART\n")
                f.write(f"{title}\n")
                f.write(
                    f"{pid:8d}{pid:8d}{pid:8d}"
                    f"{0:8d}{0:8d}{0:8d}{0:8d}{0:8d}\n"
                )

            # Sections — elform=1 (constant-stress solid hex)
            f.write("*SECTION_SOLID\n")
            f.write("$#   secid    elform\n")
            for secid in (1, 2):
                f.write(f"{secid:8d}{1:8d}\n")

            # Materials — mid, ro, e, pr (placeholder values)
            f.write("*MAT_ELASTIC\n")
            f.write("$#     mid              ro               e              pr\n")
            for mid, (ro, e, pr) in enumerate(materials[:2], start=1):
                f.write(f"{mid:8d}{ro:16.4e}{e:16.4e}{pr:16.4f}\n")

            # Nodes — 56 chars/line
            f.write("*NODE\n")
            f.write("$#   nid               x               y               z\n")
            for nid, (x, y, z) in node_dict.items():
                f.write(f"{nid:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n")

            # Elements — 80 chars/line
            f.write("*ELEMENT_SOLID\n")
            f.write(
                "$#   eid     pid      n1      n2      n3      n4"
                "      n5      n6      n7      n8\n"
            )
            for elem in elements:
                nids = elem["node_ids"]
                f.write(
                    f"{elem['element_id']:8d}{elem['part_id']:8d}"
                    + "".join(f"{n:8d}" for n in nids)
                    + "\n"
                )

            f.write("*END\n")

        logger.info(
            "K-file exported: %d nodes, %d elements (max nid=%d, max eid=%d) -> %s",
            n_nodes, n_elems, max_nid, max_eid, path,
        )
        return path
