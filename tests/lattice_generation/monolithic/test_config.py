"""Tests for dynamat.lattice_generation.monolithic.config.

Covers :class:`MonolithicConfig` and :class:`MonolithicPorosityConfig` —
the validated inputs to the monolithic pipeline, plus the derived voxel
geometry every downstream stage reads.

The derived properties are the interesting part: ``target_shape_voxels``
is what the builder allocates and what every later stage indexes, so a
rounding change there silently resizes every specimen.

Validates that:
- ``__post_init__`` rejects non-positive pitch / extents, unknown shape
  enums, and a non-positive cylinder radius on a cylindrical specimen.
- An oversized cylinder warns rather than raising — it is croppable, not
  invalid.
- ``target_shape_voxels`` rounds half-up and floors at one voxel per
  axis, so a sub-pitch extent still yields a usable grid.
- ``voxel_to_mm`` and ``cell_lengths_mm`` are the isotropic pitch
  repeated, keeping monolithic grids duck-compatible with the
  lattice-pipeline consumers that read those fields.
- ``MonolithicPorosityConfig`` bounds the fraction to [0, 1] and forbids
  a negative cluster size.
"""

from __future__ import annotations

import warnings

import pytest

from dynamat.lattice_generation.monolithic.config import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)


# ============================================================================
# MonolithicConfig validation
# ============================================================================

class TestMonolithicConfigValidation:
    """__post_init__ guards on pitch, extents, shape enum and radius."""

    def test_defaults_construct(self):
        cfg = MonolithicConfig()
        assert cfg.specimen_shape == "block"
        assert cfg.voxel_size_mm > 0

    @pytest.mark.parametrize("bad", [0.0, -0.05])
    def test_non_positive_voxel_size_raises(self, bad):
        with pytest.raises(ValueError, match="voxel_size_mm"):
            MonolithicConfig(voxel_size_mm=bad)

    @pytest.mark.parametrize(
        "extent",
        [(0.0, 5.0, 5.0), (5.0, -1.0, 5.0), (5.0, 5.0, 0.0)],
    )
    def test_non_positive_extent_raises(self, extent):
        with pytest.raises(ValueError, match="specimen_size_mm"):
            MonolithicConfig(specimen_size_mm=extent)

    def test_unknown_specimen_shape_raises(self):
        with pytest.raises(ValueError, match="specimen_shape"):
            MonolithicConfig(specimen_shape="pyramid")

    def test_non_positive_cylinder_radius_raises_for_cylinder(self):
        with pytest.raises(ValueError, match="cylinder_radius_mm"):
            MonolithicConfig(specimen_shape="cylinder", cylinder_radius_mm=0.0)

    def test_cylinder_radius_is_not_checked_for_a_block(self):
        cfg = MonolithicConfig(specimen_shape="block", cylinder_radius_mm=-1.0)
        assert cfg.specimen_shape == "block"

    def test_oversized_cylinder_warns_but_constructs(self):
        with pytest.warns(RuntimeWarning, match="cropped"):
            cfg = MonolithicConfig(
                specimen_shape="cylinder",
                specimen_size_mm=(5.0, 5.0, 5.0),
                cylinder_radius_mm=4.0,
            )
        assert cfg.cylinder_radius_mm == pytest.approx(4.0)

    def test_exactly_inscribed_cylinder_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            cfg = MonolithicConfig(
                specimen_shape="cylinder",
                specimen_size_mm=(5.0, 5.0, 5.0),
                cylinder_radius_mm=2.5,
            )
        assert cfg.cylinder_radius_mm == pytest.approx(2.5)


# ============================================================================
# Derived voxel geometry
# ============================================================================

class TestDerivedGeometry:
    """target_shape_voxels, voxel_to_mm and cell_lengths_mm."""

    def test_target_shape_is_extent_over_pitch(self):
        cfg = MonolithicConfig(voxel_size_mm=0.5, specimen_size_mm=(5.0, 4.0, 2.0))
        assert cfg.target_shape_voxels == (10, 8, 4)

    def test_rounding_is_half_up(self):
        # 1.25 / 0.5 = 2.5 -> 3 under half-up, 2 under banker's rounding.
        cfg = MonolithicConfig(voxel_size_mm=0.5, specimen_size_mm=(1.25, 1.25, 1.25))
        assert cfg.target_shape_voxels == (3, 3, 3)

    def test_sub_pitch_extent_floors_at_one_voxel(self):
        cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(0.1, 0.1, 0.1))
        assert cfg.target_shape_voxels == (1, 1, 1)

    def test_voxel_to_mm_is_the_isotropic_pitch(self):
        cfg = MonolithicConfig(voxel_size_mm=0.25)
        assert cfg.voxel_to_mm == (0.25, 0.25, 0.25)

    def test_cell_lengths_matches_voxel_to_mm(self):
        cfg = MonolithicConfig(voxel_size_mm=0.3)
        assert cfg.cell_lengths_mm == cfg.voxel_to_mm

    def test_summary_names_the_derived_shape(self):
        cfg = MonolithicConfig(voxel_size_mm=0.5, specimen_size_mm=(2.0, 2.0, 2.0))
        text = cfg.summary()
        assert "target_shape_voxels" in text
        assert str(cfg.target_shape_voxels) in text


# ============================================================================
# MonolithicPorosityConfig
# ============================================================================

class TestMonolithicPorosityConfig:
    """Fraction bounds and cluster-size guard."""

    def test_defaults_are_a_no_op_porosity(self):
        cfg = MonolithicPorosityConfig()
        assert cfg.bulk_fraction == 0.0

    @pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
    def test_fraction_within_unit_interval_is_accepted(self, fraction):
        assert MonolithicPorosityConfig(bulk_fraction=fraction).bulk_fraction == (
            pytest.approx(fraction)
        )

    @pytest.mark.parametrize("fraction", [-0.01, 1.01])
    def test_fraction_outside_unit_interval_raises(self, fraction):
        with pytest.raises(ValueError, match="bulk_fraction"):
            MonolithicPorosityConfig(bulk_fraction=fraction)

    def test_negative_cluster_size_raises(self):
        with pytest.raises(ValueError, match="bulk_cluster_size"):
            MonolithicPorosityConfig(bulk_cluster_size=-1.0)
