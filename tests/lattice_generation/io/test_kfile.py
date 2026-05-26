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
