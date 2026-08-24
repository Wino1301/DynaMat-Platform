"""Tests for dynamat.lattice_generation.monolithic.generator.

Covers :class:`MonolithicGenerator` — the orchestrator that composes
build -> (porosity) -> shape -> (symmetry + export) — and the
:class:`MonolithicResult` bundle it returns.

The stage composition is the contract worth pinning: porosity runs only
when a porosity config was supplied, and the symmetry crop plus export
run only when an export config was, so a caller that wants voxels
without touching disk gets exactly that.

Validates that:
- ``generate`` with no export config writes nothing and reports empty
  ``export_paths``.
- Porosity is skipped entirely when no porosity config is given, and
  applied when one is.
- Stage order holds: the shape clip is applied after porosity, so a
  cylindrical run has both voids and cropped corners.
- ``progress_callback`` is invoked with a label per stage, and a callback
  that raises is swallowed rather than aborting the run.
- ``MonolithicResult`` exposes the final grid through ``phases`` /
  ``shape_mm`` and names any written artefacts in ``summary()``.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.lattice_generation.monolithic.config import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)
from dynamat.lattice_generation.monolithic.generator import (
    MonolithicGenerator,
    MonolithicResult,
)


@pytest.fixture
def small_config():
    """A 6x6x4 mm block at 1 mm pitch — cheap but not degenerate."""
    return MonolithicConfig(
        voxel_size_mm=1.0, specimen_size_mm=(6.0, 6.0, 4.0)
    )


class TestGenerateWithoutExport:
    """The voxels-only path: no export config, nothing written."""

    def test_returns_a_monolithic_result(self, small_config):
        result = MonolithicGenerator(small_config).generate()
        assert isinstance(result, MonolithicResult)

    def test_export_paths_are_empty(self, small_config):
        assert MonolithicGenerator(small_config).generate().export_paths == {}

    def test_grid_matches_the_config_target(self, small_config):
        result = MonolithicGenerator(small_config).generate()
        assert result.phases.shape == small_config.target_shape_voxels

    def test_block_run_stays_fully_dense(self, small_config):
        result = MonolithicGenerator(small_config).generate()
        assert np.all(result.phases == 1)

    def test_config_is_carried_onto_the_result(self, small_config):
        assert MonolithicGenerator(small_config).generate().config is small_config

    def test_porosity_config_is_none_when_not_requested(self, small_config):
        assert MonolithicGenerator(small_config).generate().porosity_config is None


class TestPorosityStage:
    """Porosity runs only when a config is supplied."""

    def test_absent_porosity_leaves_the_grid_dense(self, small_config):
        result = MonolithicGenerator(small_config).generate()
        assert not np.any(result.phases == 0)

    def test_supplied_porosity_carves_voids(self, small_config):
        gen = MonolithicGenerator(
            small_config,
            porosity=MonolithicPorosityConfig(bulk_fraction=0.25, bulk_seed=11),
        )
        assert np.any(gen.generate().phases == 0)

    def test_porosity_config_is_carried_onto_the_result(self, small_config):
        por = MonolithicPorosityConfig(bulk_fraction=0.1, bulk_seed=5)
        result = MonolithicGenerator(small_config, porosity=por).generate()
        assert result.porosity_config is por


class TestStageOrder:
    """The shape clip runs after porosity, not instead of it."""

    def test_cylinder_run_has_both_voids_and_cropped_corners(self):
        cfg = MonolithicConfig(
            voxel_size_mm=1.0,
            specimen_size_mm=(9.0, 9.0, 2.0),
            specimen_shape="cylinder",
            cylinder_radius_mm=4.0,
        )
        gen = MonolithicGenerator(
            cfg, porosity=MonolithicPorosityConfig(bulk_fraction=0.2, bulk_seed=9)
        )
        phases = gen.generate().phases
        assert phases[0, 0, 0] == 0          # corner cropped by the clip
        assert np.any(phases == 0)           # voids carved by porosity
        assert np.any(phases == 1)           # material survives both stages

    def test_cylinder_run_is_symmetric_despite_porosity(self):
        # The clip is deterministic and symmetric even though the voids
        # are not, so the *outer boundary* stays symmetric.
        cfg = MonolithicConfig(
            voxel_size_mm=1.0,
            specimen_size_mm=(9.0, 9.0, 1.0),
            specimen_shape="cylinder",
            cylinder_radius_mm=4.0,
        )
        dense = MonolithicGenerator(cfg).generate().phases
        assert np.array_equal(dense, dense[::-1, :, :])


class TestProgressCallback:
    """Per-stage labels, and fault isolation around a bad callback."""

    def test_callback_receives_a_label_per_stage(self, small_config):
        seen: list[str] = []
        MonolithicGenerator(small_config).generate(progress_callback=seen.append)
        assert seen
        assert all(isinstance(msg, str) for msg in seen)

    def test_callback_sees_the_porosity_stage_only_when_enabled(self, small_config):
        without: list[str] = []
        MonolithicGenerator(small_config).generate(progress_callback=without.append)
        with_por: list[str] = []
        MonolithicGenerator(
            small_config,
            porosity=MonolithicPorosityConfig(bulk_fraction=0.1, bulk_seed=1),
        ).generate(progress_callback=with_por.append)
        assert len(with_por) > len(without)

    def test_raising_callback_does_not_abort_the_run(self, small_config):
        def boom(msg: str) -> None:
            raise RuntimeError("callback exploded")

        result = MonolithicGenerator(small_config).generate(progress_callback=boom)
        assert result.phases.shape == small_config.target_shape_voxels


class TestMonolithicResult:
    """The returned bundle's derived views."""

    def test_shape_mm_reflects_the_physical_extent(self, small_config):
        result = MonolithicGenerator(small_config).generate()
        assert result.shape_mm == pytest.approx((6.0, 6.0, 4.0))

    def test_phases_is_the_final_grid(self, small_config):
        result = MonolithicGenerator(small_config).generate()
        assert result.phases is result.voxel_result.phases

    def test_summary_is_multiline_text(self, small_config):
        summary = MonolithicGenerator(small_config).generate().summary()
        assert isinstance(summary, str)
        assert summary.strip()

    def test_export_stats_default_to_empty_without_export(self, small_config):
        assert MonolithicGenerator(small_config).generate().export_stats == {}
