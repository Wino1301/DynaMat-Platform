"""Tests for SimplifiedFit ensemble member generation.

The cluster bootstrap resamples whole *tests*, never individual points:
samples within one SHPB loading curve are strongly autocorrelated, so
treating a test's ~10,000 points as independent draws would shrink the
interval by roughly the square root of that count.  The test is the
independent experimental unit.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dynamat.models.constitutive import ParameterBounds
from dynamat.models.calibration.fit.ensemble.resample import (
    ENSEMBLE_MODES,
    MODE_BOOTSTRAP,
    MODE_MULTISTART,
    bootstrap_indices,
    multistart_points,
    resample_dataset,
)

PARAM_NAMES = ("A", "B", "n", "C", "m")


def _bounds():
    return ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 500.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    })


class TestModeConstants:

    def test_both_modes_are_registered(self):
        assert set(ENSEMBLE_MODES) == {MODE_BOOTSTRAP, MODE_MULTISTART}


class TestBootstrapIndices:

    def test_shape_is_n_members_by_n_tests(self):
        draws = bootstrap_indices(10, 5, np.random.default_rng(0))
        assert len(draws) == 5
        assert all(d.shape == (10,) for d in draws)

    def test_indices_are_in_range(self):
        for d in bootstrap_indices(7, 20, np.random.default_rng(1)):
            assert d.min() >= 0
            assert d.max() < 7

    def test_draws_with_replacement(self):
        """Duplicates are the point, not a defect."""
        draws = bootstrap_indices(10, 30, np.random.default_rng(2))
        assert any(len(set(d.tolist())) < 10 for d in draws)

    def test_seeded_generator_reproduces(self):
        a = bootstrap_indices(10, 5, np.random.default_rng(42))
        b = bootstrap_indices(10, 5, np.random.default_rng(42))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_small_campaign_warns_but_still_draws(self, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            draws = bootstrap_indices(3, 5, np.random.default_rng(0))
        assert len(draws) == 5
        assert "recommended minimum" in caplog.text

    @pytest.mark.parametrize("n_tests,n_members", [(0, 5), (-1, 5), (10, 0)])
    def test_non_positive_arguments_raise(self, n_tests, n_members):
        with pytest.raises(ValueError, match="must be positive"):
            bootstrap_indices(n_tests, n_members, np.random.default_rng(0))


class TestMultistartPoints:

    def test_shape_is_n_members_by_n_free_params(self):
        pts = multistart_points(
            _bounds(), PARAM_NAMES, 6, np.random.default_rng(0),
        )
        assert len(pts) == 6
        assert all(p.shape == (5,) for p in pts)

    def test_points_lie_inside_the_corridor(self):
        b = _bounds()
        for p in multistart_points(b, PARAM_NAMES, 25, np.random.default_rng(3)):
            for i, name in enumerate(PARAM_NAMES):
                lo, hi = b[name]
                assert lo <= p[i] <= hi

    def test_fixed_parameters_are_excluded_from_the_vector(self):
        """A start point must line up with the free subset scipy searches."""
        pts = multistart_points(
            _bounds(), PARAM_NAMES, 4, np.random.default_rng(0),
            fixed_params={"C": 0.01, "m": 1.0},
        )
        assert all(p.shape == (3,) for p in pts)

    def test_fixed_exclusion_preserves_param_name_order(self):
        b = _bounds()
        pts = multistart_points(
            b, PARAM_NAMES, 20, np.random.default_rng(5),
            fixed_params={"B": 100.0},
        )
        # Remaining free order is A, n, C, m.
        for p in pts:
            for i, name in enumerate(("A", "n", "C", "m")):
                lo, hi = b[name]
                assert lo <= p[i] <= hi

    def test_seeded_generator_reproduces(self):
        a = multistart_points(_bounds(), PARAM_NAMES, 4, np.random.default_rng(9))
        c = multistart_points(_bounds(), PARAM_NAMES, 4, np.random.default_rng(9))
        for x, y in zip(a, c):
            np.testing.assert_allclose(x, y)

    def test_fixing_everything_raises(self):
        every = dict.fromkeys(PARAM_NAMES, 1.0)
        with pytest.raises(ValueError, match="nothing to vary"):
            multistart_points(
                _bounds(), PARAM_NAMES, 3, np.random.default_rng(0), every,
            )

    def test_non_positive_members_raise(self):
        with pytest.raises(ValueError, match="must be positive"):
            multistart_points(
                _bounds(), PARAM_NAMES, 0, np.random.default_rng(0),
            )


class TestResampleDataset:

    @staticmethod
    def _dataset():
        tests = [SimpleNamespace(tag=i) for i in range(5)]
        return SimpleNamespace(
            tests=tests, jc_bounds=_bounds(), edot_ref=2000.0,
            material_name="SS316",
        )

    def test_selects_the_requested_tests_in_order(self):
        ds = self._dataset()
        out = resample_dataset(ds, np.array([3, 1, 1, 0]))
        assert [t.tag for t in out.tests] == [3, 1, 1, 0]

    def test_source_dataset_is_not_mutated(self):
        ds = self._dataset()
        before = list(ds.tests)
        resample_dataset(ds, np.array([0, 0, 0]))
        assert ds.tests == before

    def test_other_attributes_are_carried_through(self):
        ds = self._dataset()
        out = resample_dataset(ds, np.array([0, 1]))
        assert out.edot_ref == 2000.0
        assert out.material_name == "SS316"
        assert out.jc_bounds is ds.jc_bounds

    def test_duplicate_draw_shares_the_test_object(self):
        """A duplicated test counts twice; copying it would waste memory."""
        ds = self._dataset()
        out = resample_dataset(ds, np.array([2, 2]))
        assert out.tests[0] is out.tests[1]
        assert out.tests[0] is ds.tests[2]
