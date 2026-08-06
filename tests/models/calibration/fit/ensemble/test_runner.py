"""Tests for the SimplifiedFit ensemble runner.

The runner's load-bearing decision is which estimator the parameter
card publishes.  Bootstrap replicate standard deviations supersede the
analytic Jacobian SE; multi-start leaves the analytic SE in place,
because it produces no sampling distribution to estimate one from.
A card that carried a multi-start range where a reader expected a
standard error would be actively misleading, so ``uncertainty_source``
is asserted throughout.

Uses small synthetic datasets — each member is a real scipy fit, so
member counts are kept low deliberately.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dynamat.models.constitutive import ParameterBounds
from dynamat.models.calibration.fit.core.fit import JCFitConfig
from dynamat.models.calibration.fit.core.jc_model import jc_stress
from dynamat.models.calibration.fit.ensemble import (
    MODE_BOOTSTRAP,
    MODE_MULTISTART,
    SOURCE_BOOTSTRAP,
    SOURCE_JACOBIAN,
    FitEnsembleConfig,
    FitEnsembleResult,
    run_fit_ensemble,
)

THETA_TRUE = np.array([250.0, 200.0, 0.3, 0.014, 1.1])


def _node(sigma, eps, edot, T):
    return SimpleNamespace(
        stress=sigma, strain=eps, strain_rate=edot, T_star=T,
        w_point=np.ones_like(sigma), w_test=1.0,
    )


def _dataset(noise=3.0, seed=0):
    rng = np.random.default_rng(seed)
    tests = []
    for edot in (10.0, 100.0, 1000.0, 3000.0, 5000.0):
        for T in (0.0, 0.4):
            eps = np.linspace(0.005, 0.30, 40)
            ea = np.full_like(eps, edot)
            Ta = np.full_like(eps, T)
            s = jc_stress(THETA_TRUE, eps, ea, Ta, eps_dot_0=1.0)
            if noise:
                s = s + rng.normal(0.0, noise, eps.size)
            tests.append(_node(s, eps, ea, Ta))
    return SimpleNamespace(tests=tests, jc_bounds=ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 500.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    }))


class TestConfigValidation:

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="not a known ensemble mode"):
            FitEnsembleConfig(mode="jackknife")

    def test_non_positive_member_count_raises(self):
        with pytest.raises(ValueError, match="n_members must be positive"):
            FitEnsembleConfig(n_members=0)

    def test_defaults_to_bootstrap_with_a_fit_config(self):
        cfg = FitEnsembleConfig()
        assert cfg.mode == MODE_BOOTSTRAP
        assert isinstance(cfg.fit_config, JCFitConfig)


class TestBootstrapMode:

    @pytest.fixture(scope="class")
    def result(self):
        return run_fit_ensemble(
            _dataset(),
            FitEnsembleConfig(mode=MODE_BOOTSTRAP, n_members=25, seed=1),
        )

    def test_returns_the_documented_result(self, result):
        assert isinstance(result, FitEnsembleResult)
        assert result.bootstrap is not None
        assert result.multistart is None

    def test_publishes_the_bootstrap_standard_errors(self, result):
        assert result.uncertainty_source == SOURCE_BOOTSTRAP
        assert (result.published_standard_errors()
                == result.bootstrap.standard_errors)

    def test_keeps_the_analytic_estimate_for_comparison(self, result):
        """Superseded for publication, not discarded."""
        assert result.analytic_uncertainty is not None
        assert set(result.analytic_uncertainty.standard_errors) == {
            "A", "B", "n", "C", "m"
        }

    def test_point_estimate_is_the_full_data_fit(self, result):
        assert result.params == result.full_fit.params

    def test_recovers_the_true_parameters(self, result):
        got = np.array([result.params[p] for p in ("A", "B", "n", "C", "m")])
        np.testing.assert_allclose(got, THETA_TRUE, rtol=0.05)

    def test_all_members_converge_on_clean_data(self, result):
        assert result.n_converged() == 25
        assert result.bootstrap.n_failed == 0

    def test_intervals_bracket_the_point_estimate(self, result):
        for p in ("A", "B", "n", "C", "m"):
            assert result.bootstrap.ci_lower[p] <= result.bootstrap.ci_upper[p]

    def test_is_reproducible_for_a_given_seed(self):
        ds = _dataset()
        a = run_fit_ensemble(
            ds, FitEnsembleConfig(mode=MODE_BOOTSTRAP, n_members=8, seed=99))
        b = run_fit_ensemble(
            ds, FitEnsembleConfig(mode=MODE_BOOTSTRAP, n_members=8, seed=99))
        assert a.bootstrap.standard_errors == b.bootstrap.standard_errors


class TestMultistartMode:

    @pytest.fixture(scope="class")
    def result(self):
        return run_fit_ensemble(
            _dataset(),
            FitEnsembleConfig(mode=MODE_MULTISTART, n_members=12, seed=2),
        )

    def test_returns_a_multistart_summary_only(self, result):
        assert result.multistart is not None
        assert result.bootstrap is None

    def test_keeps_the_analytic_standard_errors(self, result):
        """Multi-start estimates no sampling distribution."""
        assert result.uncertainty_source == SOURCE_JACOBIAN
        assert (result.published_standard_errors()
                == result.analytic_uncertainty.standard_errors)

    def test_a_well_posed_problem_finds_one_optimum(self, result):
        assert result.multistart.distinct_optima == 1
        assert result.multistart.unique_fraction == 1.0

    def test_point_estimate_is_the_best_member(self, result):
        best = int(np.argmin(result.multistart.member_costs))
        assert result.params == result.multistart.member_params[best]


class TestFixedParametersFlowThrough:

    def test_pin_holds_across_every_bootstrap_member(self):
        result = run_fit_ensemble(
            _dataset(),
            FitEnsembleConfig(
                mode=MODE_BOOTSTRAP, n_members=10, seed=3,
                fit_config=JCFitConfig(fixed_params={"m": 1.1}),
            ),
        )
        assert result.params["m"] == 1.1
        assert all(m["m"] == 1.1 for m in result.bootstrap.member_params)
        assert result.bootstrap.standard_errors["m"] == 0.0

    def test_pin_holds_across_every_multistart_member(self):
        result = run_fit_ensemble(
            _dataset(),
            FitEnsembleConfig(
                mode=MODE_MULTISTART, n_members=8, seed=4,
                fit_config=JCFitConfig(fixed_params={"C": 0.014}),
            ),
        )
        assert all(m["C"] == 0.014 for m in result.multistart.member_params)


class TestProgressCallback:

    def test_called_once_per_member(self):
        seen = []
        run_fit_ensemble(
            _dataset(),
            FitEnsembleConfig(mode=MODE_BOOTSTRAP, n_members=5, seed=5),
            progress_cb=lambda done, total: seen.append((done, total)),
        )
        assert seen == [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]

    def test_callback_exception_propagates_as_a_cancel(self):
        class Cancelled(Exception):
            pass

        def cb(done, total):
            raise Cancelled

        with pytest.raises(Cancelled):
            run_fit_ensemble(
                _dataset(),
                FitEnsembleConfig(mode=MODE_BOOTSTRAP, n_members=3, seed=6),
                progress_cb=cb,
            )
