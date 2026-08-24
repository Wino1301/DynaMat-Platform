"""Tests for dynamat.lattice_generation.monolithic.builder.

Covers :class:`MonolithicVoxelBuilder`, stage one of the monolithic
pipeline: a dense phase-1 fill sized from the config's derived voxel
geometry.

Validates that:
- The emitted grid shape is exactly ``config.target_shape_voxels``, so
  the builder and every downstream stage agree on the array extents.
- Every voxel is phase 1 — a monolithic build has no voids and no second
  phase before porosity injection runs.
- ``phases`` is ``uint8`` and ``raw_field`` is ``float32``; the latter
  carries no meaning here and exists only for duck-compatibility with
  lattice-pipeline consumers that read it.
- ``voxel_to_mm`` is carried from the config onto the result, which is
  what the clipper later uses to convert indices to millimetres.
"""

from __future__ import annotations

import numpy as np

from dynamat.lattice_generation.monolithic.builder import MonolithicVoxelBuilder
from dynamat.lattice_generation.monolithic.config import MonolithicConfig


class TestMonolithicVoxelBuilder:
    """Dense phase-1 fill sized to the config."""

    def test_grid_shape_matches_config_target(self):
        cfg = MonolithicConfig(voxel_size_mm=0.5, specimen_size_mm=(2.0, 3.0, 1.0))
        result = MonolithicVoxelBuilder(cfg).build()
        assert result.phases.shape == cfg.target_shape_voxels

    def test_every_voxel_is_phase_one(self):
        cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(3.0, 3.0, 3.0))
        result = MonolithicVoxelBuilder(cfg).build()
        assert np.all(result.phases == 1)

    def test_no_void_voxels_before_porosity(self):
        cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(2.0, 2.0, 2.0))
        result = MonolithicVoxelBuilder(cfg).build()
        assert not np.any(result.phases == 0)

    def test_phases_dtype_is_uint8(self):
        cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(2.0, 2.0, 2.0))
        assert MonolithicVoxelBuilder(cfg).build().phases.dtype == np.uint8

    def test_raw_field_dtype_is_float32(self):
        cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(2.0, 2.0, 2.0))
        assert MonolithicVoxelBuilder(cfg).build().raw_field.dtype == np.float32

    def test_raw_field_mirrors_phases(self):
        cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(2.0, 2.0, 2.0))
        result = MonolithicVoxelBuilder(cfg).build()
        assert np.array_equal(result.raw_field, result.phases.astype(np.float32))

    def test_voxel_pitch_is_carried_onto_the_result(self):
        cfg = MonolithicConfig(voxel_size_mm=0.25)
        result = MonolithicVoxelBuilder(cfg).build()
        assert result.voxel_to_mm == cfg.voxel_to_mm

    def test_config_is_carried_onto_the_result(self):
        cfg = MonolithicConfig(voxel_size_mm=0.5)
        assert MonolithicVoxelBuilder(cfg).build().config is cfg

    def test_sub_pitch_extent_still_yields_one_voxel(self):
        cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(0.2, 0.2, 0.2))
        result = MonolithicVoxelBuilder(cfg).build()
        assert result.phases.shape == (1, 1, 1)
        assert result.phases[0, 0, 0] == 1
