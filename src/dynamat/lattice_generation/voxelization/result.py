"""VoxelResult: dataclass holding a phase-assigned voxel grid + metadata.

Produced by ``VoxelGridBuilder.build()`` and threaded through every
downstream pipeline stage (porosity, shaping, export). Treat as
immutable — use ``.replaced(...)`` to derive a modified copy.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

import numpy as np

if TYPE_CHECKING:
    # Field annotation only — runtime usage is attribute access. Avoids
    # a cycle when result.py is transitively loaded from config/export.py
    # through shaping → voxelization.
    from dynamat.lattice_generation.config import LatticeConfig

logger = logging.getLogger(__name__)


@dataclass
class VoxelResult:
    """Result of voxelization (mutable only via replacement)."""

    phases: np.ndarray
    raw_field: np.ndarray
    config: LatticeConfig
    voxel_to_mm: Tuple[float, float, float]

    @property
    def shape_voxels(self) -> Tuple[int, int, int]:
        return self.phases.shape

    @property
    def shape_mm(self) -> Tuple[float, float, float]:
        return tuple(s * v for s, v in zip(self.phases.shape, self.voxel_to_mm))

    @property
    def phase1_count(self) -> int:
        return int(np.sum(self.phases == 1))

    @property
    def phase2_count(self) -> int:
        return int(np.sum(self.phases == 2))

    @property
    def void_count(self) -> int:
        return int(np.sum(self.phases == 0))

    @property
    def volume_fraction(self) -> float:
        total = self.phases.size
        return (total - self.void_count) / total if total > 0 else 0.0

    def summary(self) -> str:
        sx, sy, sz = self.shape_mm
        return (
            f"VoxelResult: {self.shape_voxels} voxels "
            f"({sx:.2f} x {sy:.2f} x {sz:.2f} mm)\n"
            f"  Phase 1: {self.phase1_count:,} voxels\n"
            f"  Phase 2: {self.phase2_count:,} voxels\n"
            f"  Void:    {self.void_count:,} voxels\n"
            f"  Volume fraction: {self.volume_fraction:.2%}"
        )

    def replaced(self, **kwargs) -> "VoxelResult":
        return VoxelResult(
            phases=kwargs.get("phases", self.phases),
            raw_field=kwargs.get("raw_field", self.raw_field),
            config=kwargs.get("config", self.config),
            voxel_to_mm=kwargs.get("voxel_to_mm", self.voxel_to_mm),
        )
