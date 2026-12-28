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

When ``emit_boundary_sets`` is on (the default) the mesh is
**simulation-ready**: a ``*SET_NODE_LIST`` for each of the back (min-Z)
and loading (max-Z) faces plus a ``*SET_SEGMENT`` for the loading-face
quads are appended, with the fixed ID contract in
:data:`SET_NODE_BACK_FACE` / :data:`SET_NODE_LOADING_FACE` /
:data:`SET_SEGMENT_LOADING_FACE`. The loading axis is Z. The SHPB deck
assembler (:mod:`dynamat.mechanical.shpb.sim`) references those IDs from
its ``*BOUNDARY_*`` / ``*DATABASE_*`` cards.

The bytes do not depend on the machine that writes them: every line
ends in LF and the text is UTF-8 on every platform.  The model writer
records the file's SHA-256, and each simulation that reads the mesh
records it again, so the same mesh must give the same checksum on
Windows and on Linux.  A plain ``open(path, "w")`` wrote CRLF on
Windows: the SS316 batch mesh written on 2026-08-07 (Windows) and its
regeneration of 2026-08-28 (Linux) differed in every line end.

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
from typing import Sequence, TYPE_CHECKING

import numpy as np

from dynamat.lattice_generation.io.mesh_stats import MeshStats

if TYPE_CHECKING:
    from dynamat.lattice_generation.voxelization import VoxelResult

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

# Boundary-set ID contract for the SHPB simulation deck. The loading
# axis is Z (locked): the back face is the min-Z plane, the loading face
# is the max-Z plane. These IDs are published so the deck assembler
# (mechanical.shpb.sim) can reference the sets blind — they must match
# the *BOUNDARY_* / *DATABASE_* cards it emits.
#: ``*SET_NODE_LIST`` id for the back (min-Z) face — *BOUNDARY_SPC_SET*
#: (fixed in Z) + *DATABASE_NODAL_FORCE_GROUP* (transmitted force).
SET_NODE_BACK_FACE: int = 1
#: ``*SET_NODE_LIST`` id for the loading (max-Z) face —
#: *DATABASE_HISTORY_NODE_SET* (loading-face displacement).
SET_NODE_LOADING_FACE: int = 2
#: ``*SET_SEGMENT`` id for the loading (max-Z) face —
#: *BOUNDARY_PRESCRIBED_MOTION_SET_SEGMENT* (incident-velocity BC).
SET_SEGMENT_LOADING_FACE: int = 1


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
        voxel_result: VoxelResult,
        path: str | Path,
        phase_names: tuple[str, str] = ("Phase1", "Phase2"),
        materials: Sequence[tuple[float, float, float]] | None = None,
        emit_boundary_sets: bool = True,
        emit_materials: bool = True,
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
            One ``*MAT_ELASTIC`` card per phase present (mm-tonne-s-MPa
            units). Defaults to steel / aluminium placeholders. Must
            provide at least one entry for a monolithic grid (phase 1
            only) and two when phase 2 has voxels; extra entries beyond
            the populated phases are ignored.
        emit_boundary_sets : bool, optional
            When ``True`` (default), append the SHPB boundary sets so the
            mesh is simulation-ready: a ``*SET_NODE_LIST`` for the back
            (min-Z) face (id :data:`SET_NODE_BACK_FACE`) and the loading
            (max-Z) face (id :data:`SET_NODE_LOADING_FACE`), plus a
            ``*SET_SEGMENT`` for the loading-face quads (id
            :data:`SET_SEGMENT_LOADING_FACE`). The loading axis is Z. The
            deck assembler references these IDs blind. Set ``False`` for a
            bare mesh (e.g. when sets are supplied separately).
        emit_materials : bool, optional
            When ``True`` (default) emit placeholder ``*MAT_ELASTIC`` cards
            so the file runs standalone. Set ``False`` for the SHPB-sim
            flow, where the deck assembler ``*INCLUDE``s this mesh and
            supplies the real (calibrated) material per ``mid`` — a
            duplicate ``mid`` in both files would error in LS-DYNA. The
            ``*PART`` / ``*SECTION_SOLID`` cards (which reference the mids)
            are always written.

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
            If ``materials`` provides fewer entries than the number of
            populated phases (one for monolithic, two for a composite /
            lattice), or if the realised node / element ID exceeds the
            8-digit fixed-format limit (:data:`_ID_LIMIT` = 99,999,999).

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

        phases = voxel_result.phases
        scale = np.asarray(voxel_result.voxel_to_mm, dtype=np.float64)

        phase1_voxels = np.argwhere(phases == 1)
        phase2_voxels = np.argwhere(phases == 2)

        if len(phase2_voxels):
            all_voxels = np.concatenate([phase1_voxels, phase2_voxels], axis=0)
        else:
            all_voxels = phase1_voxels
        n_elems = len(all_voxels)

        # Phases actually present: a monolithic grid (no phase-2 voxels) emits
        # a single *PART / *SECTION_SOLID / *MAT, so the SHPB deck's one
        # calibrated mid covers the whole mesh and no dangling mid-2 part is
        # left referencing an undefined material. Composites / lattices with
        # both phases populated emit two.
        n_phases = 2 if len(phase2_voxels) else 1
        if len(materials) < n_phases:
            raise ValueError(
                f"materials must provide at least {n_phases} (ro, e, pr) "
                f"tuple(s); got {len(materials)}"
            )

        if n_elems == 0:
            # Empty mesh — write a minimal stub and return zero stats.
            with open(path, "w", encoding="utf-8", newline="\n") as f:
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

        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("*KEYWORD\n")
            if n_phases == 2:
                f.write(f"$ {phase_names[0]} = Part 1, {phase_names[1]} = Part 2\n")
            else:
                f.write(f"$ {phase_names[0]} = Part 1\n")

            # Parts — pid, secid, mid, eosid, hgid, grav, adpopt, tmid.
            # 8I10, not the I8 used for *ELEMENT_SOLID / *NODE below: an
            # 8-wide card parses only while every field after `mid` is
            # zero, and reads back shifted once one is not (a downstream
            # EOSID stamp would land across fields 4 and 5).
            for pid, title in enumerate(phase_names[:n_phases], start=1):
                f.write("*PART\n")
                f.write(f"{title}\n")
                f.write(
                    f"{pid:10d}{pid:10d}{pid:10d}"
                    f"{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}\n"
                )

            # Sections — elform=1 (constant-stress solid hex)
            f.write("*SECTION_SOLID\n")
            f.write("$#   secid    elform\n")
            for secid in range(1, n_phases + 1):
                f.write(f"{secid:8d}{1:8d}\n")

            # Materials — mid, ro, e, pr (placeholder values). Omitted for
            # the SHPB-sim flow, where the deck assembler supplies the real
            # (calibrated) material card for each mid — a duplicate mid in
            # both the *INCLUDE'd mesh and the deck would error in LS-DYNA.
            if emit_materials:
                f.write("*MAT_ELASTIC\n")
                f.write("$#     mid              ro               e              pr\n")
                for mid, (ro, e, pr) in enumerate(materials[:n_phases], start=1):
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

            if emit_boundary_sets:
                self._write_boundary_sets(f, conn, uz, node_ids)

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

    # ------------------------------------------------------------------
    # Boundary sets (SHPB simulation faces — loading axis = Z)
    # ------------------------------------------------------------------

    def _write_boundary_sets(self, f, conn, uz, node_ids) -> None:
        """Append the back-face / loading-face node + segment sets.

        The loading axis is Z: the back face is the min-Z node plane
        (SPC + force group), the loading face is the max-Z node plane
        (history) and the max-Z element quads (prescribed-motion
        segments). ``uz`` carries the integer grid-Z coordinate per
        unique node, aligned with ``node_ids`` (node ``node_ids[i]`` has
        grid-Z ``uz[i]``); ``conn`` is the 1-based hex connectivity
        ``(n_elems, 8)`` in the standard offset order (corners 4..7 are
        the +Z top face).
        """
        min_z, max_z = int(uz.min()), int(uz.max())
        back_node_ids = node_ids[uz == min_z]
        loading_node_ids = node_ids[uz == max_z]

        # Loading-face segments: the +Z top quad (corners 4..7) of every
        # element whose four top nodes all sit on the max-Z plane.
        top_quads = conn[:, 4:8]
        top_z = uz[top_quads - 1]
        loading_segments = top_quads[np.all(top_z == max_z, axis=1)]

        self._write_node_set(
            f, SET_NODE_BACK_FACE, "BackSurface", back_node_ids,
        )
        self._write_node_set(
            f, SET_NODE_LOADING_FACE, "LoadingSurface", loading_node_ids,
        )
        self._write_segment_set(
            f, SET_SEGMENT_LOADING_FACE, "LoadingSurface", loading_segments,
        )

    @staticmethod
    def _write_node_set(f, sid: int, title: str, node_ids) -> None:
        """Write one ``*SET_NODE_LIST_TITLE`` card (8 I10 node IDs/line)."""
        f.write("*SET_NODE_LIST_TITLE\n")
        f.write(f"{title}\n")
        f.write(
            "$#     sid       da1       da2       da3       da4    "
            "solver       its         -\n"
        )
        f.write(
            f"{sid:10d}       0.0       0.0       0.0       0.0MECH"
            "               1          \n"
        )
        f.write(
            "$#    nid1      nid2      nid3      nid4      nid5      "
            "nid6      nid7      nid8\n"
        )
        for i in range(0, len(node_ids), 8):
            row = node_ids[i:i + 8]
            f.write("".join(f"{int(n):10d}" for n in row) + "\n")

    @staticmethod
    def _write_segment_set(f, sid: int, title: str, segments) -> None:
        """Write one ``*SET_SEGMENT_TITLE`` card (4 I10 nodes + 4 F10.1/line)."""
        f.write("*SET_SEGMENT_TITLE\n")
        f.write(f"{title}\n")
        f.write(
            "$#     sid       da1       da2       da3       da4    "
            "solver       its         -\n"
        )
        f.write(
            f"{sid:10d}       0.0       0.0       0.0       0.0MECH"
            "               0          \n"
        )
        f.write(
            "$#      n1        n2        n3        n4        a1        "
            "a2        a3        a4\n"
        )
        for seg in segments:
            nodes = "".join(f"{int(n):10d}" for n in seg)
            f.write(nodes + "       0.0       0.0       0.0       0.0\n")
