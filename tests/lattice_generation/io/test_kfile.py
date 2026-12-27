"""Vectorised k-file writer correctness tests.

Covers :class:`KFileExporter.export` after the 2026-05-26 vectorisation
rewrite.  The earlier pure-Python loop produced a known-good k-file but
froze on dense meshes; the rewrite uses :func:`numpy.unique` over an
int64 corner hash plus :func:`numpy.savetxt` for the section blocks.
These tests pin the output shape (node count, element count, mesh
connectivity, MeshStats payload) so any regression of the vectorised
path produces a structural failure instead of a silently malformed
keyword file.

Validates:

- Empty grid → minimal ``*KEYWORD\\n*END\\n`` stub + zero-element
  ``MeshStats``.
- Single isolated voxel → 1 element, 8 nodes, hex element type, mean
  size = voxel pitch.
- Two adjacent voxels (face-shared) → 2 elements, 12 nodes (the 4
  shared corner nodes are emitted once, not duplicated) — proves the
  conforming-mesh property survived the rewrite.
- Two phase-distinct voxels at the interface → 2 elements, correct
  *PART* assignment, shared corner nodes (conforming across phases).
- ``MeshStats`` round-trips: ``element_count`` and ``node_count`` agree
  with the lines counted from the on-disk file, ``element_type_uri``
  is the prefixed HexElement URI.
- The bytes are the same on every platform (LF line ends, UTF-8 text),
  so the mesh's SHA-256 does not depend on the machine that wrote it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dynamat.lattice_generation.io.kfile import KFileExporter
from dynamat.lattice_generation.io.mesh_stats import MeshStats


class _FakeVoxelResult:
    """Minimal duck-typed stand-in for :class:`VoxelResult`.

    The k-file writer only consults ``phases`` (3D int array) and
    ``voxel_to_mm`` (3-tuple of floats); this avoids dragging the full
    :class:`LatticeConfig` constructor through every test fixture.
    """

    def __init__(self, phases: np.ndarray, voxel_to_mm: tuple[float, float, float]):
        self.phases = phases
        self.voxel_to_mm = voxel_to_mm


def _count_lines_after(text: str, header: str) -> int:
    """Count data lines after a keyword header up to the next ``*`` card.

    Skips the ``$#`` comment header that LS-DYNA convention places right
    after the keyword line.
    """
    lines = text.splitlines()
    try:
        idx = lines.index(header)
    except ValueError:
        return 0
    n = 0
    for line in lines[idx + 1:]:
        if not line:
            continue
        if line.startswith("*"):
            break
        if line.startswith("$"):
            continue
        n += 1
    return n


def _mono_phases() -> np.ndarray:
    """A small all-phase-1 (monolithic) grid."""
    return np.ones((2, 2, 2), dtype=np.uint8)


def _two_phase() -> np.ndarray:
    """A small grid with both phase 1 and phase 2 populated."""
    p = np.ones((2, 2, 2), dtype=np.uint8)
    p[1] = 2  # half the voxels become phase 2
    return p


class TestPhaseCount:
    """A monolithic grid emits one *PART/*SECTION/*MAT; a composite, two."""

    def test_monolithic_emits_single_part(self, tmp_path: Path):
        voxels = _FakeVoxelResult(_mono_phases(), (0.1, 0.1, 0.1))
        path, _ = KFileExporter().export(
            voxels, tmp_path / "m.k", phase_names=("A356", ""),
        )
        text = path.read_text()
        assert text.count("*PART") == 1
        assert _count_lines_after(text, "*SECTION_SOLID") == 1
        assert _count_lines_after(text, "*MAT_ELASTIC") == 1
        # No dangling empty Part 2 (would reference an undefined mid in the deck)
        assert "Part 2" not in text

    def test_composite_emits_two_parts(self, tmp_path: Path):
        voxels = _FakeVoxelResult(_two_phase(), (0.1, 0.1, 0.1))
        path, _ = KFileExporter().export(
            voxels, tmp_path / "c.k", phase_names=("SS316", "A356"),
        )
        text = path.read_text()
        assert text.count("*PART") == 2
        assert _count_lines_after(text, "*SECTION_SOLID") == 2
        assert _count_lines_after(text, "*MAT_ELASTIC") == 2

    def test_monolithic_accepts_single_material_tuple(self, tmp_path: Path):
        voxels = _FakeVoxelResult(_mono_phases(), (0.1, 0.1, 0.1))
        path, _ = KFileExporter().export(
            voxels, tmp_path / "m.k", materials=[(2.7e-9, 68948.0, 0.33)],
        )
        text = path.read_text()
        assert "2.7000e-09" in text   # A356 density tonne/mm^3
        assert "6.8948e+04" in text   # A356 modulus MPa
        assert _count_lines_after(text, "*MAT_ELASTIC") == 1

    def test_composite_requires_two_materials(self, tmp_path: Path):
        voxels = _FakeVoxelResult(_two_phase(), (0.1, 0.1, 0.1))
        with pytest.raises(ValueError, match="at least 2"):
            KFileExporter().export(
                voxels, tmp_path / "c.k", materials=[(1e-9, 1e5, 0.3)],
            )

    def test_monolithic_emit_materials_false_keeps_single_part(self, tmp_path: Path):
        voxels = _FakeVoxelResult(_mono_phases(), (0.1, 0.1, 0.1))
        path, _ = KFileExporter().export(
            voxels, tmp_path / "m.k", emit_materials=False,
        )
        text = path.read_text()
        assert text.count("*PART") == 1
        assert "*MAT_ELASTIC" not in text


class TestEmptyMesh:
    def test_zero_voxels_writes_stub(self, tmp_path: Path):
        phases = np.zeros((4, 4, 4), dtype=np.uint8)  # all void
        voxels = _FakeVoxelResult(phases, voxel_to_mm=(0.1, 0.1, 0.1))
        out = tmp_path / "empty.k"

        path, stats = KFileExporter().export(voxels, out)

        assert path == out
        assert path.exists()
        text = path.read_text()
        assert "*KEYWORD" in text
        assert "*END" in text
        assert "*NODE" not in text
        assert "*ELEMENT_SOLID" not in text
        assert stats.element_count == 0
        assert stats.node_count == 0
        assert stats.mean_element_size_mm == pytest.approx(0.1)
        assert stats.element_type_uri == "dyn:HexElement"


class TestSingleVoxel:
    def test_one_voxel_yields_one_element_eight_nodes(self, tmp_path: Path):
        phases = np.zeros((3, 3, 3), dtype=np.uint8)
        phases[1, 1, 1] = 1
        voxels = _FakeVoxelResult(phases, voxel_to_mm=(0.05, 0.05, 0.05))

        path, stats = KFileExporter().export(voxels, tmp_path / "single.k")

        assert stats.element_count == 1
        assert stats.node_count == 8
        assert stats.mean_element_size_mm == pytest.approx(0.05)
        assert stats.element_type_uri == "dyn:HexElement"

        text = path.read_text()
        assert _count_lines_after(text, "*NODE") == 8
        assert _count_lines_after(text, "*ELEMENT_SOLID") == 1


class TestAdjacentVoxelsSamePhase:
    def test_face_shared_voxels_share_four_nodes(self, tmp_path: Path):
        """Two phase-1 voxels sharing one face → 12 unique nodes, not 16.

        4 of the 8 corners are shared between the two hex elements, so a
        conforming mesh emits 8 + 8 - 4 = 12 nodes.  This is the key
        invariant the conforming-mesh implementation must preserve.
        """
        phases = np.zeros((4, 4, 4), dtype=np.uint8)
        phases[1, 1, 1] = 1
        phases[2, 1, 1] = 1  # adjacent along X
        voxels = _FakeVoxelResult(phases, voxel_to_mm=(0.1, 0.1, 0.1))

        path, stats = KFileExporter().export(voxels, tmp_path / "pair.k")

        assert stats.element_count == 2
        assert stats.node_count == 12

        text = path.read_text()
        assert _count_lines_after(text, "*NODE") == 12
        assert _count_lines_after(text, "*ELEMENT_SOLID") == 2


class TestAdjacentVoxelsDifferentPhase:
    def test_interface_voxels_emit_correct_part_assignment(self, tmp_path: Path):
        """Phase-1 + phase-2 voxels share interface nodes; PART IDs split."""
        phases = np.zeros((4, 4, 4), dtype=np.uint8)
        phases[1, 1, 1] = 1
        phases[2, 1, 1] = 2  # adjacent along X, different phase
        voxels = _FakeVoxelResult(phases, voxel_to_mm=(0.1, 0.1, 0.1))

        path, stats = KFileExporter().export(voxels, tmp_path / "interface.k")

        assert stats.element_count == 2
        # 12 nodes — conforming across phases, same shared-face arithmetic
        assert stats.node_count == 12

        # Parse *ELEMENT_SOLID block and check part IDs are {1, 2}.
        text = path.read_text()
        lines = text.splitlines()
        idx = lines.index("*ELEMENT_SOLID")
        # Skip header comment + take the next 2 data lines.
        elem_lines = [
            line for line in lines[idx + 1: idx + 5]
            if line and not line.startswith("$") and not line.startswith("*")
        ][:2]
        part_ids = {int(line[8:16].strip()) for line in elem_lines}
        assert part_ids == {1, 2}


class TestSmallBlock:
    def test_3x3x3_block_one_phase(self, tmp_path: Path):
        """3³ block of phase 1 → 27 elements, 64 nodes (4×4×4 corner lattice)."""
        phases = np.zeros((5, 5, 5), dtype=np.uint8)
        phases[1:4, 1:4, 1:4] = 1
        voxels = _FakeVoxelResult(phases, voxel_to_mm=(0.05, 0.05, 0.05))

        path, stats = KFileExporter().export(voxels, tmp_path / "block.k")

        assert stats.element_count == 27
        # For an N×N×N filled block the conforming corner lattice has
        # (N+1)³ unique nodes.
        assert stats.node_count == 64
        assert stats.element_type_uri == "dyn:HexElement"


class TestNodeCoordinatesScaled:
    def test_node_mm_coords_apply_voxel_pitch(self, tmp_path: Path):
        """The 8 corner coords of a (1,1,1) voxel at 0.5 mm pitch span 0.5..1.0 mm."""
        phases = np.zeros((3, 3, 3), dtype=np.uint8)
        phases[1, 1, 1] = 1
        voxels = _FakeVoxelResult(phases, voxel_to_mm=(0.5, 0.5, 0.5))

        path, _ = KFileExporter().export(voxels, tmp_path / "coords.k")
        text = path.read_text()

        lines = text.splitlines()
        idx = lines.index("*NODE")
        node_lines = [
            line for line in lines[idx + 1: idx + 12]
            if line and not line.startswith("$") and not line.startswith("*")
        ][:8]

        xs, ys, zs = [], [], []
        for line in node_lines:
            xs.append(float(line[8:24]))
            ys.append(float(line[24:40]))
            zs.append(float(line[40:56]))
        # Corner indices (1,1,1) + 8 offsets → coords in {1,2} → mm in {0.5, 1.0}.
        assert set(round(v, 6) for v in xs) == {0.5, 1.0}
        assert set(round(v, 6) for v in ys) == {0.5, 1.0}
        assert set(round(v, 6) for v in zs) == {0.5, 1.0}


# ============================================================================
# Boundary sets (SHPB simulation faces — loading axis = Z)
# ============================================================================

from dynamat.lattice_generation.io.kfile import (  # noqa: E402
    SET_NODE_BACK_FACE,
    SET_NODE_LOADING_FACE,
    SET_SEGMENT_LOADING_FACE,
)


def _node_z_map(text: str) -> dict[int, float]:
    """Map nid -> z-coord by parsing the fixed-format ``*NODE`` block."""
    lines = text.splitlines()
    out: dict[int, float] = {}
    mode = False
    for ln in lines:
        if ln.startswith("*NODE"):
            mode = True
            continue
        if ln.startswith("*"):
            mode = False
        if mode and ln and not ln.startswith("$"):
            nid = int(ln[0:8])
            z = float(ln[40:56])  # nid(8) x(16) y(16) z(16)
            out[nid] = round(z, 6)
    return out


def _parse_node_sets(text: str) -> list[tuple[int, str, list[int]]]:
    """Return ``(sid, title, [node_ids])`` for each ``*SET_NODE_LIST_TITLE``."""
    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("*SET_NODE_LIST_TITLE"):
            title = lines[i + 1]
            sid = int(lines[i + 3][0:10])
            j = i + 5
            ids: list[int] = []
            while j < len(lines) and not lines[j].startswith("*"):
                row = lines[j].rstrip()
                ids += [int(row[c:c + 10]) for c in range(0, len(row), 10)]
                j += 1
            out.append((sid, title, ids))
            i = j
        else:
            i += 1
    return out


def _parse_segments(text: str) -> tuple[int, list[list[int]]]:
    """Return ``(sid, [[n1,n2,n3,n4], ...])`` for the ``*SET_SEGMENT_TITLE``."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("*SET_SEGMENT_TITLE"):
            sid = int(lines[i + 3][0:10])
            j = i + 5
            segs = []
            while j < len(lines) and not lines[j].startswith("*"):
                row = lines[j]
                segs.append([int(row[c:c + 10]) for c in range(0, 40, 10)])
                j += 1
            return sid, segs
        i += 1
    return -1, []


class TestBoundarySets:
    """Back (min-Z) + loading (max-Z) node/segment sets, loading axis Z."""

    def test_sets_present_with_locked_ids(self):
        # 2x2 in XY, 3 voxels deep along Z (the loading axis).
        vr = _FakeVoxelResult(np.ones((2, 2, 3), dtype=int), (0.5, 0.5, 0.5))
        text = self._export_text(vr)
        node_sets = {sid: (title, ids) for sid, title, ids in _parse_node_sets(text)}
        assert set(node_sets) == {SET_NODE_BACK_FACE, SET_NODE_LOADING_FACE}
        seg_sid, _ = _parse_segments(text)
        assert seg_sid == SET_SEGMENT_LOADING_FACE

    def test_back_face_is_min_z_loading_is_max_z(self):
        vr = _FakeVoxelResult(np.ones((2, 2, 3), dtype=int), (0.5, 0.5, 0.5))
        text = self._export_text(vr)
        zmap = _node_z_map(text)
        node_sets = {sid: ids for sid, _t, ids in _parse_node_sets(text)}
        back_z = {zmap[n] for n in node_sets[SET_NODE_BACK_FACE]}
        load_z = {zmap[n] for n in node_sets[SET_NODE_LOADING_FACE]}
        assert back_z == {0.0}
        assert load_z == {1.5}  # 3 voxels * 0.5 mm pitch
        # A 2x2 voxel face has a 3x3 node grid.
        assert len(node_sets[SET_NODE_BACK_FACE]) == 9
        assert len(node_sets[SET_NODE_LOADING_FACE]) == 9

    def test_loading_segment_count_matches_top_layer(self):
        vr = _FakeVoxelResult(np.ones((3, 2, 4), dtype=int), (1.0, 1.0, 1.0))
        text = self._export_text(vr)
        _sid, segs = _parse_segments(text)
        # Top voxel layer is the full 3x2 XY footprint -> 6 quads.
        assert len(segs) == 6
        # Each segment is 4 nodes, all on the max-Z plane.
        zmap = _node_z_map(text)
        for seg in segs:
            assert {zmap[n] for n in seg} == {4.0}  # 4 voxels * 1.0

    def test_disabled_emits_no_sets(self):
        vr = _FakeVoxelResult(np.ones((2, 2, 2), dtype=int), (0.5, 0.5, 0.5))
        text = self._export_text(vr, emit_boundary_sets=False)
        assert "*SET_NODE_LIST" not in text
        assert "*SET_SEGMENT" not in text

    def test_sets_precede_end(self):
        vr = _FakeVoxelResult(np.ones((2, 2, 2), dtype=int), (0.5, 0.5, 0.5))
        text = self._export_text(vr)
        assert text.index("*SET_NODE_LIST_TITLE") < text.rindex("*END")
        assert text.index("*SET_SEGMENT_TITLE") < text.rindex("*END")

    @staticmethod
    def _export_text(vr, **kwargs) -> str:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path, _ = KFileExporter().export(vr, Path(td) / "m.k", **kwargs)
            return path.read_text()


class TestSameBytesOnEveryPlatform:
    """The file's bytes, so its SHA-256, do not depend on the writing machine.

    The model writer and every simulation on the mesh record that checksum.
    On Linux the line-end tests pass with or without the fix; on Windows a
    text-mode ``open(path, "w")`` writes CRLF and they fail.  The encoding
    test fails there too unless Python runs in UTF-8 mode.
    """

    def test_lines_end_in_lf(self, tmp_path: Path):
        voxels = _FakeVoxelResult(_two_phase(), voxel_to_mm=(0.5, 0.5, 0.5))
        path, _ = KFileExporter().export(voxels, tmp_path / "m.k")
        data = path.read_bytes()
        assert b"\r" not in data
        assert data.startswith(b"*KEYWORD\n")
        assert data.endswith(b"*END\n")

    def test_empty_stub_is_lf(self, tmp_path: Path):
        voxels = _FakeVoxelResult(np.zeros((2, 2, 2), dtype=np.uint8), voxel_to_mm=(0.1, 0.1, 0.1))
        path, _ = KFileExporter().export(voxels, tmp_path / "empty.k")
        assert path.read_bytes() == b"*KEYWORD\n*END\n"

    def test_phase_name_is_utf8(self, tmp_path: Path):
        name = "Ti\u20136Al4V"  # an en dash: one byte in cp1252, three in UTF-8
        voxels = _FakeVoxelResult(_mono_phases(), voxel_to_mm=(0.5, 0.5, 0.5))
        path, _ = KFileExporter().export(voxels, tmp_path / "u.k", phase_names=(name, "Phase2"))
        assert f"$ {name} = Part 1\n".encode("utf-8") in path.read_bytes()
