"""Tests for dynamat.lattice_generation.monolithic.porosity.

Covers :class:`MonolithicPorosityInjector`, stage two of the monolithic
pipeline: bulk void carving into an otherwise dense phase-1 grid.

Validates that:
- A zero (or negative) fraction short-circuits and returns the input
  object itself, so the common no-porosity path costs nothing.
- A positive fraction carves voids, leaving only phases 0 and 1 — the
  monolithic grid never gains a second material.
- The carved fraction tracks the request, and a larger request carves
  more.
- The same seed reproduces the same grid and different seeds do not,
  which is what makes a porosity run reproducible from its recorded seed.
- ``raw_field`` is carried through unchanged; only ``phases`` is edited.
- The input result is not mutated.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.lattice_generation.monolithic.builder import MonolithicVoxelBuilder
from dynamat.lattice_generation.monolithic.config import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)
from dynamat.lattice_generation.monolithic.porosity import (
    MonolithicPorosityInjector,
)


@pytest.fixture
def dense_grid():
    """A 20x20x20 dense phase-1 grid — big enough for stable fractions."""
    cfg = MonolithicConfig(voxel_size_mm=1.0, specimen_size_mm=(20.0, 20.0, 20.0))
    return MonolithicVoxelBuilder(cfg).build()


def _void_fraction(result) -> float:
    return float(np.mean(result.phases == 0))


class TestNoOpPath:
    """A zero fraction must not touch the grid."""

    def test_zero_fraction_returns_the_same_object(self, dense_grid):
        injector = MonolithicPorosityInjector(MonolithicPorosityConfig())
        assert injector.inject(dense_grid) is dense_grid

    def test_zero_fraction_leaves_the_grid_dense(self, dense_grid):
        injector = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.0)
        )
        assert np.all(injector.inject(dense_grid).phases == 1)


class TestVoidCarving:
    """A positive fraction carves voids into phase 1."""

    def test_voids_appear(self, dense_grid):
        injector = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.10, bulk_seed=42)
        )
        assert _void_fraction(injector.inject(dense_grid)) > 0.0

    def test_only_phase_zero_and_one_are_present(self, dense_grid):
        injector = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.10, bulk_seed=42)
        )
        assert set(np.unique(injector.inject(dense_grid).phases)) <= {0, 1}

    def test_carved_fraction_tracks_the_request(self, dense_grid):
        injector = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.20, bulk_seed=7)
        )
        assert _void_fraction(injector.inject(dense_grid)) == pytest.approx(
            0.20, abs=0.02
        )

    def test_larger_fraction_carves_more(self, dense_grid):
        light = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.05, bulk_seed=3)
        ).inject(dense_grid)
        heavy = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.30, bulk_seed=3)
        ).inject(dense_grid)
        assert _void_fraction(heavy) > _void_fraction(light)

    def test_shape_is_preserved(self, dense_grid):
        injector = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.10, bulk_seed=42)
        )
        assert injector.inject(dense_grid).phases.shape == dense_grid.phases.shape


class TestReproducibility:
    """Seeding is what makes a recorded porosity run replayable."""

    def test_same_seed_reproduces_the_same_grid(self, dense_grid):
        cfg = MonolithicPorosityConfig(bulk_fraction=0.15, bulk_seed=123)
        first = MonolithicPorosityInjector(cfg).inject(dense_grid)
        second = MonolithicPorosityInjector(cfg).inject(dense_grid)
        assert np.array_equal(first.phases, second.phases)

    def test_different_seeds_differ(self, dense_grid):
        a = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.15, bulk_seed=1)
        ).inject(dense_grid)
        b = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.15, bulk_seed=2)
        ).inject(dense_grid)
        assert not np.array_equal(a.phases, b.phases)


class TestImmutability:
    """The injector returns a new result; the input is untouched."""

    def test_input_phases_not_mutated(self, dense_grid):
        before = dense_grid.phases.copy()
        MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.20, bulk_seed=42)
        ).inject(dense_grid)
        assert np.array_equal(dense_grid.phases, before)

    def test_raw_field_is_carried_through_unchanged(self, dense_grid):
        result = MonolithicPorosityInjector(
            MonolithicPorosityConfig(bulk_fraction=0.20, bulk_seed=42)
        ).inject(dense_grid)
        assert np.array_equal(result.raw_field, dense_grid.raw_field)
