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

from dynamat.lattice_generation.io.mesh_stats import MeshStats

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
    ) -> tuple[Path, MeshStats]:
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
        tuple[Path, MeshStats]
            The written file path plus a :class:`MeshStats` block
            describing the realised mesh (element count, node count,
            mean element size = voxel pitch, element type =
            ``dyn:HexElement``).  The bundle writer uses the stats
            to mint the per-artifact :class:`dyn:FEAMeshDescriptor`.

        Raises
        ------
        ValueError
            If ``materials`` provides fewer than two entries, or if
            the realised node / element ID exceeds the 8-digit
            fixed-format limit (:data:`_ID_LIMIT` = 99,999,999).

        Notes
        -----
        Vectorised over the entire grid via :func:`numpy.unique`.
        Earlier revisions iterated ``(N, 8)`` corner offsets in
        pure-Python loops, which froze the GUI thread on dense
        meshes (~100M elements ≈ tens of GB of Python-object
        overhead).  The current implementation:

        1. ``corners[N, 8, 3]`` from ``voxels[:, None, :] + _HEX_OFFSETS[None, :, :]``
        2. encode each ``(x, y, z)`` corner as a single ``int64`` hash
           ``z + D·y + D²·x`` (D ≈ max grid extent + margin)
        3. :func:`numpy.unique` over the 1-D hash array yields unique
           node IDs + inverse mapping (the connectivity)
        4. decode hashes back to integer ``(x, y, z)`` then multiply
           by ``voxel_to_mm`` for the mm-coords
        5. write the ``*NODE`` / ``*ELEMENT_SOLID`` blocks via
           :func:`numpy.savetxt` so per-row formatting drops into
           C-level loops
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if materials is None:
            materials = _DEFAULT_MATERIALS
        if len(materials) < 2:
            raise ValueError("materials must provide at least two (ro, e, pr) tuples")

        phases = voxel_result.phases
        scale = np.asarray(voxel_result.voxel_to_mm, dtype=np.float64)

        phase1_voxels = np.argwhere(phases == 1)
        phase2_voxels = np.argwhere(phases == 2)

        if len(phase2_voxels):
            all_voxels = np.concatenate([phase1_voxels, phase2_voxels], axis=0)
        else:
            all_voxels = phase1_voxels
        n_elems = len(all_voxels)

        if n_elems == 0:
            # Empty mesh — write a minimal stub and return zero stats.
            with open(path, "w") as f:
                f.write("*KEYWORD\n*END\n")
            logger.info("K-file exported (empty mesh) -> %s", path)
            return path, MeshStats(
                element_count=0,
                node_count=0,
                mean_element_size_mm=float(scale.mean()),
                element_type_uri="dyn:HexElement",
            )

        # Compute all 8 corner coords per voxel: shape (N, 8, 3) int.
        corners = (
            all_voxels[:, None, :].astype(np.int64)
            + self._HEX_OFFSETS[None, :, :].astype(np.int64)
        )

        # Encode each (x, y, z) corner as a single int64 hash.  Pick
        # D larger than any plausible corner coord so the mapping is
        # collision-free: max corner index is (grid_dim - 1) + 1.
        grid_dim = int(max(phases.shape)) + 2
        flat_corners = corners.reshape(-1, 3)
        hashes = (
            flat_corners[:, 0] * (grid_dim * grid_dim)
            + flat_corners[:, 1] * grid_dim
            + flat_corners[:, 2]
        )

        # Unique node IDs + connectivity in one pass.
        unique_hashes, inverse = np.unique(hashes, return_inverse=True)
        n_nodes = int(len(unique_hashes))
        # 1-based node IDs for LS-DYNA.
        conn = (inverse.reshape(n_elems, 8) + 1).astype(np.int64)

        # Decode unique hashes back to integer (x, y, z) coords.
        ux = unique_hashes // (grid_dim * grid_dim)
        uy = (unique_hashes // grid_dim) % grid_dim
        uz = unique_hashes % grid_dim
        node_coords_mm = np.column_stack([ux, uy, uz]).astype(np.float64) * scale

        # Sequential element / part / node IDs.
        element_ids = np.arange(1, n_elems + 1, dtype=np.int64)
        node_ids = np.arange(1, n_nodes + 1, dtype=np.int64)
        n1 = int(len(phase1_voxels))
        part_ids = np.empty(n_elems, dtype=np.int64)
        part_ids[:n1] = 1
        part_ids[n1:] = 2

        max_nid = n_nodes
        max_eid = n_elems
        if max_nid > _ID_LIMIT:
            raise ValueError(
                f"node count {max_nid} exceeds 8-digit fixed-format limit "
                f"({_ID_LIMIT}); reduce mesh size or move to long-format export"
            )
        if max_eid > _ID_LIMIT:
            raise ValueError(
                f"element count {max_eid} exceeds 8-digit fixed-format limit "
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

            # Nodes — 56 chars/line.  np.savetxt vectorises the row
            # formatting at C speed; the %8d / %16.6f mix is fed as a
            # single fmt string so all four columns share one row.
            f.write("*NODE\n")
            f.write("$#   nid               x               y               z\n")
            node_table = np.column_stack([
                node_ids.astype(np.float64),
                node_coords_mm,
            ])
            np.savetxt(
                f, node_table,
                fmt="%8d%16.6f%16.6f%16.6f",
                delimiter="", comments="",
            )

            # Elements — 80 chars/line.  All ten columns are integer;
            # the single int-column fmt collapses cleanly.
            f.write("*ELEMENT_SOLID\n")
            f.write(
                "$#   eid     pid      n1      n2      n3      n4"
                "      n5      n6      n7      n8\n"
            )
            elem_table = np.column_stack([
                element_ids, part_ids, conn,
            ])
            np.savetxt(
                f, elem_table,
                fmt="%8d" * 10,
                delimiter="", comments="",
            )

            f.write("*END\n")

        # Mean element size = voxel pitch (cubic hex elements; one per
        # voxel).  Average across the three axes if the pitch isn't
        # isotropic; for the standard isotropic case this is just the
        # pitch itself.
        mean_size_mm = float(scale.mean())
        stats = MeshStats(
            element_count=n_elems,
            node_count=n_nodes,
            mean_element_size_mm=mean_size_mm,
            element_type_uri="dyn:HexElement",
        )

        logger.info(
            "K-file exported: %d nodes, %d elements (max nid=%d, max eid=%d) -> %s",
            n_nodes, n_elems, max_nid, max_eid, path,
        )
        return path, stats
