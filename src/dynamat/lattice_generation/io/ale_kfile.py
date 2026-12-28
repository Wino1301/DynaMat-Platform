"""
``AleKFileExporter`` — multi-material ALE LS-DYNA keyword file.

Role
----
Writes a conforming hex mesh spanning the full voxel bounding box for
multi-material ALE (MMALE) workflows. Every voxel becomes one hex
element with ``ELFORM=11`` (1-point ALE multi-material). Elements are
distributed across three PARTs by phase so each region is individually
selectable / colourable in LS-PrePost; all three PARTs share the same
``*SECTION_SOLID`` and one ``*ALE_MULTI-MATERIAL_GROUP`` declaration
per PART keeps the MMALE advection behaviour identical to a
single-part mesh.

Phase → PID / AMMG / MID mapping:

- phase 0 (void)    → PID 3, AMMG 3, MID 3 (low-density air)
- phase 1 (solid 1) → PID 1, AMMG 1, MID 1
- phase 2 (solid 2) → PID 2, AMMG 2, MID 2

Structure written:

- ``*PART`` × 3 (Phase1 / Phase2 / Air) — same SECID, different MID.
- ``*SECTION_SOLID`` (SID 1, ELFORM=11).
- ``*ALE_MULTI-MATERIAL_GROUP`` (3 groups, ``idtype=1`` → PID).
- ``*NODE`` (structured ``(nx+1)(ny+1)(nz+1)`` grid, Fortran order so
  ``nid = 1 + i + j*nxp1 + k*nxp1*nyp1``).
- ``*ELEMENT_SOLID`` (``nx*ny*nz`` hexes; PID per element matches its
  phase).
- ``*INITIAL_VOLUME_FRACTION`` (one card per element, 100 % single
  AMMG).

Empty PARTs are legal — if a phase is absent from the grid, that
PART contains no elements and acts as an AMMG reference slot.

Material and EOS cards are **not** written. The user ``*INCLUDE``s a
companion keyword file providing ``*MAT_*`` / ``*EOS_*`` cards with
MIDs 1, 2, 3, plus ``*CONTROL_*``, ``*DATABASE_*``, flyer geometry,
and coupling cards.

Fixed-format fields (``I8`` / ``F16``) are used so line lengths stay
predictable on large meshes; the 8-digit ID limit caps usable grids
at ~99.9 M nodes / elements.

The file is UTF-8 with LF line ends on every platform, so its SHA-256
does not depend on the machine that wrote it (see
:class:`~dynamat.lattice_generation.io.kfile.KFileExporter`).

For Lagrangian (per-voxel-as-solid-hex) workflows, see the sibling
:class:`KFileExporter` (no AMMG, no INITIAL_VOLUME_FRACTION, void
voxels skipped).

Ontology Terms
--------------
None — pure file-format serialiser. LS-DYNA MMALE concepts (AMMG,
ELFORM, INITIAL_VOLUME_FRACTION) live outside the DynaMat ontology.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.io.kfile` — Lagrangian sibling
- :mod:`dynamat.lattice_generation.voxelization.result` — input type
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)

#: 8-digit fixed-format maximum for node / element IDs.
_ID_LIMIT: int = 99_999_999

#: Phase value in :class:`VoxelResult` → AMMG id (and MID, by
#: construction). Void voxels become AMMG 3 (low-density air);
#: phase 1 / phase 2 keep their natural numbering.
_PHASE_TO_AMMG: dict[int, int] = {0: 3, 1: 1, 2: 2}


class AleKFileExporter:
    """
    MMALE LS-DYNA keyword exporter.

    Builds a full-bounding-box structured hex mesh from the voxel
    grid. Every voxel becomes one element regardless of phase; void
    cells become AMMG 3 (low-density air) so the MMALE advection
    fields are well-defined everywhere.

    See Also
    --------
    KFileExporter : Lagrangian sibling (no AMMG, void voxels skipped).

    Examples
    --------
    >>> exporter = AleKFileExporter()
    >>> path = exporter.export(voxel_result, Path("lattice_ale.k"))
    """

    def export(
        self,
        voxel_result: VoxelResult,
        path: str | Path,
        phase_titles: tuple[str, str] = ("Phase1", "Phase2"),
        air_title: str = "Air",
    ) -> Path:
        """
        Write an LS-DYNA MMALE keyword file from a voxel grid.

        Parameters
        ----------
        voxel_result : VoxelResult
            Voxel grid. All cells are meshed regardless of phase;
            void cells (phase 0) become AMMG 3 (air).
        path : str or Path
            Output file path. Parent directory is created if missing.
        phase_titles : tuple[str, str], optional
            ``*PART`` titles for PART 1 (phase 1 solid) and PART 2
            (phase 2 solid). Default ``("Phase1", "Phase2")``.
        air_title : str, optional
            ``*PART`` title for PART 3 (void / low-density air).
            Default ``"Air"``.

        Returns
        -------
        Path
            The written file path.

        Raises
        ------
        ValueError
            If realised node / element count exceeds
            :data:`_ID_LIMIT` (8-digit fixed-format limit), or if the
            voxel grid contains phase labels outside ``{0, 1, 2}``.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        phases = voxel_result.phases
        sx, sy, sz = voxel_result.voxel_to_mm
        nx, ny, nz = phases.shape

        nxp1, nyp1, nzp1 = nx + 1, ny + 1, nz + 1
        n_nodes = nxp1 * nyp1 * nzp1
        n_elems = nx * ny * nz

        if n_nodes > _ID_LIMIT:
            raise ValueError(
                f"node count {n_nodes} exceeds 8-digit fixed-format limit "
                f"({_ID_LIMIT}); reduce mesh size or move to long-format export"
            )
        if n_elems > _ID_LIMIT:
            raise ValueError(
                f"element count {n_elems} exceeds 8-digit fixed-format limit "
                f"({_ID_LIMIT}); reduce mesh size or move to long-format export"
            )

        unique = np.unique(phases)
        unknown = [int(p) for p in unique if int(p) not in _PHASE_TO_AMMG]
        if unknown:
            raise ValueError(
                f"voxel grid contains unsupported phase labels {unknown}; "
                f"expected subset of {{0, 1, 2}}"
            )

        # --- precompute node coords (Fortran order so nid = 1 + i + j*nxp1 + k*nxp1*nyp1) ---
        xs = np.arange(nxp1, dtype=np.float64) * sx
        ys = np.arange(nyp1, dtype=np.float64) * sy
        zs = np.arange(nzp1, dtype=np.float64) * sz
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        node_x = X.ravel(order="F")
        node_y = Y.ravel(order="F")
        node_z = Z.ravel(order="F")

        # --- precompute element connectivity (Fortran order over voxel grid) ---
        ii, jj, kk = np.meshgrid(
            np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
        )
        ii_f = ii.ravel(order="F")
        jj_f = jj.ravel(order="F")
        kk_f = kk.ravel(order="F")

        # nid(i,j,k) = 1 + i + j*nxp1 + k*nxp1*nyp1  (structured grid, no dedup)
        n1 = 1 + ii_f + jj_f * nxp1 + kk_f * nxp1 * nyp1
        n2 = n1 + 1
        n3 = n2 + nxp1
        n4 = n1 + nxp1
        layer = nxp1 * nyp1
        n5 = n1 + layer
        n6 = n2 + layer
        n7 = n3 + layer
        n8 = n4 + layer

        # --- precompute AMMG per element (same traversal order as connectivity) ---
        phase_flat = phases.ravel(order="F").astype(np.int64)
        ammg_flat = np.where(
            phase_flat == 0, 3, np.where(phase_flat == 1, 1, 2)
        ).astype(np.int64)

        # --- write ---
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("*KEYWORD\n")
            f.write(f"$ AleKFileExporter output\n")
            f.write(
                f"$ grid: {nx} x {ny} x {nz} voxels, "
                f"voxel_to_mm: ({sx}, {sy}, {sz})\n"
            )
            f.write(
                f"$ PART 1 = {phase_titles[0]} (MID 1, AMMG 1), "
                f"PART 2 = {phase_titles[1]} (MID 2, AMMG 2), "
                f"PART 3 = {air_title} (MID 3, AMMG 3)\n"
            )
            f.write(
                "$ Materials and EOS must be supplied via *INCLUDE of a "
                "companion keyword file\n"
            )

            # Parts: pid, secid, mid, eosid, hgid, grav, adpopt, tmid
            # One PART per phase so LS-PrePost can colour/select each region.
            # All three share SECID 1 (ELFORM=11); AMMG declarations below
            # unify them into the MMALE advection.
            # 8I10 — the width LS-DYNA reads *PART card 2 at, unlike the I8
            # used for *ELEMENT_SOLID / *NODE. An 8-wide card parses only
            # while every field after `mid` is zero; a non-zero EOSID would
            # read back merged across fields 4 and 5.
            _part_row = (
                "{pid:10d}{secid:10d}{mid:10d}{eos:10d}"
                "{hg:10d}{gr:10d}{ad:10d}{tm:10d}\n"
            )
            for pid, title in (
                (1, phase_titles[0]),
                (2, phase_titles[1]),
                (3, air_title),
            ):
                f.write("*PART\n")
                f.write(f"{title}\n")
                f.write(_part_row.format(pid=pid, secid=1, mid=pid,
                                         eos=0, hg=0, gr=0, ad=0, tm=0))

            # *SECTION_SOLID with ELFORM=11 (1-point ALE multi-material)
            f.write("*SECTION_SOLID\n")
            f.write("$#   secid    elform\n")
            f.write(f"{1:8d}{11:8d}\n")

            # *ALE_MULTI-MATERIAL_GROUP -- idtype=1 -> sid is a PART ID
            f.write("*ALE_MULTI-MATERIAL_GROUP\n")
            f.write("$#     sid    idtype\n")
            for pid in (1, 2, 3):
                f.write(f"{pid:8d}{1:8d}\n")

            # *NODE
            f.write("*NODE\n")
            f.write(
                "$#   nid               x               y               z\n"
            )
            # batched formatting: build the full block, then write
            node_ids = np.arange(1, n_nodes + 1)
            node_lines = [
                f"{nid:8d}{x:16.6f}{y:16.6f}{z:16.6f}"
                for nid, x, y, z in zip(node_ids, node_x, node_y, node_z)
            ]
            f.write("\n".join(node_lines))
            f.write("\n")

            # *ELEMENT_SOLID -- PID per element matches its phase so each
            # region is its own part in the pre-processor. AMMGs below tie
            # them together into one MMALE advection field.
            f.write("*ELEMENT_SOLID\n")
            f.write(
                "$#   eid     pid      n1      n2      n3      n4"
                "      n5      n6      n7      n8\n"
            )
            eids = np.arange(1, n_elems + 1)
            # By construction PID == AMMG for each element.
            pid_flat = ammg_flat
            elem_lines = [
                f"{e:8d}{int(p):8d}"
                f"{a:8d}{b:8d}{c:8d}{d:8d}"
                f"{ee:8d}{ff:8d}{gg:8d}{hh:8d}"
                for e, p, a, b, c, d, ee, ff, gg, hh in zip(
                    eids, pid_flat, n1, n2, n3, n4, n5, n6, n7, n8
                )
            ]
            f.write("\n".join(elem_lines))
            f.write("\n")

            # *INITIAL_VOLUME_FRACTION -- one card per element, 100% one AMMG
            f.write("*INITIAL_VOLUME_FRACTION\n")
            f.write("$#    eid   nammg  idammg          vfammg\n")
            ivf_lines = [
                f"{e:8d}{1:8d}{int(a):8d}{1.0:16.6f}"
                for e, a in zip(eids, ammg_flat)
            ]
            f.write("\n".join(ivf_lines))
            f.write("\n")

            f.write("*END\n")

        logger.info(
            "ALE k-file exported: %d nodes, %d elements "
            "(phase0=%d, phase1=%d, phase2=%d) -> %s",
            n_nodes, n_elems,
            int(np.sum(phases == 0)),
            int(np.sum(phases == 1)),
            int(np.sum(phases == 2)),
            path,
        )
        return path
