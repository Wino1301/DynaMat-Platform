"""
``KFileExporter`` — solid-element LS-DYNA keyword file from a voxel grid.

Role
----
Emits a runnable LS-DYNA ``.k`` file where each non-void voxel becomes
a single 8-node solid hex element. Two PARTs (one per material phase)
share interface nodes via a ``grid_to_node`` lookup so the mesh is
**conforming** at the phase boundary — neighbouring elements with
different ``part_id`` reference the same node IDs at their shared
corners.

The file is written in **fixed format** (``I8``, ``F16``) so line
lengths stay predictable at any mesh size — free-format lines grow
with ID digit count and can exceed the 80-column limit on very large
meshes, silently truncating node IDs:

- ``*NODE``          : ``nid(8) x(16) y(16) z(16)``      = 56 chars
- ``*ELEMENT_SOLID`` : ``eid(8) pid(8) n1..n8 (8 each)`` = 80 chars

Placeholder ``*PART`` / ``*SECTION_SOLID`` / ``*MAT_ELASTIC`` cards
are emitted so the file is runnable as-is. Production solves should
override the materials via the ``materials=`` parameter or by
``*INCLUDE`` of a companion keyword file.

For multi-material ALE/Eulerian workflows, see the sibling
:class:`AleKFileExporter` (MMALE, ``ELFORM=11``).

Ontology Terms
--------------
None — pure file-format serialiser. The downstream FEA solve binds
LS-DYNA-specific concepts that live outside the DynaMat ontology.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.io.ale_kfile` — MMALE sibling for
  FSI workflows
- :mod:`dynamat.lattice_generation.voxelization.result` — input type
- :mod:`dynamat.lattice_generation.generator` —
  :meth:`LatticeGenerator._export` invokes this exporter when
  ``"kfile"`` is in ``ExportConfig.formats``
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

#: Default ``*MAT_ELASTIC`` cards used when the ``materials`` parameter
#: of :meth:`KFileExporter.export` is omitted. Values are placeholders
#: in mm-tonne-s-MPa units: steel-ish for phase 1, aluminium-ish for
#: phase 2. Override before any production solve.
_DEFAULT_MATERIALS: tuple[tuple[float, float, float], ...] = (
    (7.8e-9, 2.0e5, 0.30),
    (2.7e-9, 7.0e4, 0.33),
)

#: 8-digit fixed-format maximum for ``*NODE`` IDs and
#: ``*ELEMENT_SOLID`` IDs. Meshes that exceed this limit raise
#: ``ValueError`` rather than silently truncating.
_ID_LIMIT: int = 99_999_999


class KFileExporter:
    """
    Solid-element LS-DYNA keyword exporter.

    Builds a conforming hex mesh from the non-void voxels in a
    :class:`VoxelResult`. Each voxel becomes one
    ``*ELEMENT_SOLID`` with ``part_id`` matching its phase; phase
    boundaries share corner nodes via a coordinate→node-id lookup so
    no duplicate nodes appear at the interface.

    Attributes
    ----------
    _HEX_OFFSETS : np.ndarray
        Per-voxel corner offsets (8 × 3) used to construct hex
        element connectivity from voxel indices.

    See Also
    --------
    AleKFileExporter : MMALE sibling for multi-material ALE workflows.

    Examples
    --------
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
        phase_names: tuple[str, str] = ("Phase1", "Phase2"),
        materials: Sequence[tuple[float, float, float]] | None = None,
    ) -> Path:
        """
        Write an LS-DYNA solid-element keyword file from a voxel grid.

        Parameters
        ----------
        voxel_result : VoxelResult
            The voxel grid to export. Void voxels (phase 0) are
            skipped — no elements are emitted for them.
        path : str or Path
            Output file path. Parent directory is created if missing.
        phase_names : tuple[str, str], optional
            ``*PART`` block titles for phase 1 and phase 2. Default
            ``("Phase1", "Phase2")``.
        materials : sequence of (ro, e, pr), optional
            One ``*MAT_ELASTIC`` card per phase. Defaults to steel /
            aluminium placeholders in mm-tonne-s-MPa units. Must
            provide at least two entries; extras beyond two are
            ignored.

        Returns
        -------
        Path
            The written file path.

        Raises
        ------
        ValueError
            If ``materials`` provides fewer than two entries, or if
            the realised node / element ID exceeds the 8-digit
            fixed-format limit (:data:`_ID_LIMIT` = 99,999,999).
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
        node_dict: dict[int, tuple[float, float, float]] = {}
        elements: list[dict] = []
        grid_to_node: dict[tuple[int, int, int], int] = {}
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
