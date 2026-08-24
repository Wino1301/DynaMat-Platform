"""Tests for dynamat.lattice_generation.monolithic.clipper.

Covers :class:`MonolithicClipper`, stage three of the monolithic
pipeline: the specimen-shape crop.

The clip is deliberately *less* capable than its lattice sibling
:class:`SpecimenClipper` — it applies no outer-ring or ring-extension
features, because those are manufacturing artefacts of printed lattice
specimens with no analogue in cast / AM monolithic parts, and the SHACL
shape on ``dyn:MonolithicManufacturingInstance`` forbids ring properties
outright.  These tests pin that reduced contract: a block is untouched,
a cylinder is a centred disc, and nothing else happens.

Validates that:
- ``specimen_shape == "block"`` returns the input object unchanged, not
  merely an equal copy — the no-op path must not pay for a grid copy.
- A cylindrical clip zeroes voxels outside the disc and keeps those
  inside, measured in millimetres via ``voxel_to_mm`` rather than voxel
  indices.
- The disc is centred on the grid, so an axis-symmetric input stays
  symmetric after clipping.
- The clip is applied identically on every z-slice.
- The input result is not mutated — the clip returns a new object.
"""

from __future__ import annotations

import numpy as np

from dynamat.lattice_generation.monolithic.builder import MonolithicVoxelBuilder
from dynamat.lattice_generation.monolithic.clipper import MonolithicClipper
from dynamat.lattice_generation.monolithic.config import MonolithicConfig


def _built(**kwargs):
    """Build a dense grid from a config built with *kwargs*."""
    cfg = MonolithicConfig(**kwargs)
    return cfg, MonolithicVoxelBuilder(cfg).build()


class TestBlockIsANoOp:
    """A block specimen keeps the full bounding box."""

    def test_block_returns_the_same_object(self):
        cfg, built = _built(specimen_shape="block", voxel_size_mm=1.0,
                            specimen_size_mm=(4.0, 4.0, 2.0))
        assert MonolithicClipper(cfg).clip(built) is built

    def test_block_keeps_every_voxel_filled(self):
        cfg, built = _built(specimen_shape="block", voxel_size_mm=1.0,
                            specimen_size_mm=(3.0, 3.0, 3.0))
        clipped = MonolithicClipper(cfg).clip(built)
        assert np.all(clipped.phases == 1)


class TestCylindricalClip:
    """The centred-disc crop."""

    def test_corners_are_removed(self):
        cfg, built = _built(specimen_shape="cylinder", voxel_size_mm=1.0,
                            specimen_size_mm=(5.0, 5.0, 1.0),
                            cylinder_radius_mm=2.0)
        clipped = MonolithicClipper(cfg).clip(built)
        # Corner of a 5x5 grid sits at distance 2*sqrt(2) ~ 2.83 mm > 2.0.
        assert clipped.phases[0, 0, 0] == 0
        assert clipped.phases[-1, -1, 0] == 0

    def test_centre_is_kept(self):
        cfg, built = _built(specimen_shape="cylinder", voxel_size_mm=1.0,
                            specimen_size_mm=(5.0, 5.0, 1.0),
                            cylinder_radius_mm=2.0)
        clipped = MonolithicClipper(cfg).clip(built)
        assert clipped.phases[2, 2, 0] == 1

    def test_axis_midpoints_within_radius_are_kept(self):
        cfg, built = _built(specimen_shape="cylinder", voxel_size_mm=1.0,
                            specimen_size_mm=(5.0, 5.0, 1.0),
                            cylinder_radius_mm=2.0)
        clipped = MonolithicClipper(cfg).clip(built)
        # (0, 2) is exactly 2.0 mm from centre — on the boundary, kept.
        assert clipped.phases[0, 2, 0] == 1
        assert clipped.phases[2, 0, 0] == 1

    def test_result_is_symmetric_about_the_centre(self):
        cfg, built = _built(specimen_shape="cylinder", voxel_size_mm=1.0,
                            specimen_size_mm=(5.0, 5.0, 1.0),
                            cylinder_radius_mm=2.0)
        phases = MonolithicClipper(cfg).clip(built).phases
        assert np.array_equal(phases, phases[::-1, :, :])
        assert np.array_equal(phases, phases[:, ::-1, :])

    def test_every_z_slice_is_clipped_identically(self):
        cfg, built = _built(specimen_shape="cylinder", voxel_size_mm=1.0,
                            specimen_size_mm=(5.0, 5.0, 4.0),
                            cylinder_radius_mm=2.0)
        phases = MonolithicClipper(cfg).clip(built).phases
        for z in range(1, phases.shape[2]):
            assert np.array_equal(phases[:, :, z], phases[:, :, 0])

    def test_smaller_radius_keeps_fewer_voxels(self):
        _, built = _built(specimen_shape="block", voxel_size_mm=1.0,
                          specimen_size_mm=(9.0, 9.0, 1.0))
        wide = MonolithicConfig(specimen_shape="cylinder", voxel_size_mm=1.0,
                                specimen_size_mm=(9.0, 9.0, 1.0),
                                cylinder_radius_mm=4.0)
        narrow = MonolithicConfig(specimen_shape="cylinder", voxel_size_mm=1.0,
                                  specimen_size_mm=(9.0, 9.0, 1.0),
                                  cylinder_radius_mm=2.0)
        n_wide = int(MonolithicClipper(wide).clip(built).phases.sum())
        n_narrow = int(MonolithicClipper(narrow).clip(built).phases.sum())
        assert n_narrow < n_wide

    def test_input_result_is_not_mutated(self):
        cfg, built = _built(specimen_shape="cylinder", voxel_size_mm=1.0,
                            specimen_size_mm=(5.0, 5.0, 1.0),
                            cylinder_radius_mm=2.0)
        before = built.phases.copy()
        MonolithicClipper(cfg).clip(built)
        assert np.array_equal(built.phases, before)

    def test_pitch_is_read_in_millimetres_not_voxel_indices(self):
        # Same 5-voxel extent at 0.5 mm pitch is only 2.5 mm across, so a
        # 2 mm radius keeps far more of the grid than it would at 1 mm pitch.
        cfg_fine = MonolithicConfig(specimen_shape="cylinder", voxel_size_mm=0.5,
                                    specimen_size_mm=(2.5, 2.5, 0.5),
                                    cylinder_radius_mm=2.0)
        built_fine = MonolithicVoxelBuilder(cfg_fine).build()
        clipped = MonolithicClipper(cfg_fine).clip(built_fine)
        assert np.all(clipped.phases == 1)
