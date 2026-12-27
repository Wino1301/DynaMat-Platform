"""AleKFileExporter output bytes.

Validates:

- The file is UTF-8 with LF line ends on every platform, so its SHA-256
  does not depend on the machine that wrote it (a text-mode
  ``open(path, "w")`` writes CRLF on Windows; on Linux the test passes
  either way).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dynamat.lattice_generation.io.ale_kfile import AleKFileExporter


class _FakeVoxelResult:
    """The two attributes the writer reads: ``phases`` and ``voxel_to_mm``."""

    def __init__(self, phases: np.ndarray, voxel_to_mm: tuple[float, float, float]):
        self.phases = phases
        self.voxel_to_mm = voxel_to_mm


class TestSameBytesOnEveryPlatform:
    def test_lines_end_in_lf(self, tmp_path: Path):
        phases = np.zeros((2, 2, 2), dtype=np.uint8)
        phases[0] = 1
        phases[1, 0] = 2
        path = AleKFileExporter().export(_FakeVoxelResult(phases, (0.5, 0.5, 0.5)), tmp_path / "ale.k")
        data = Path(path).read_bytes()
        assert b"\r" not in data
        assert data.startswith(b"*KEYWORD\n")
        assert data.endswith(b"*END\n")
