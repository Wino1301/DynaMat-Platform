"""Tests for the SimplifiedFit ensemble summarisers.

The two modes estimate different things and must not be summarised the
same way:

- Bootstrap's point estimate is the ORIGINAL-data fit, never the
  replicate median.  Using the median would discard the original fit
  and fold the bootstrap's own bias into the published parameters.
- Multi-start produces no standard error at all.  Every member fits
  identical data, so its spread describes the objective surface rather
  than a sampling distribution; reporting it as uncertainty would be a
  category error.

Also pins the degeneracy detector, which exists because of a real SS316
observation: ``m`` rests on its upper bound 1.2 in essentially every
replicate, so the percentile interval collapses to ``[1.2, 1.2]`` while
the standard deviation stays small-but-nonzero.  An SE-only test misses
that; the collapsed interval is the reliable signal.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.models.calibration.fit.ensemble._aggregation import (
    BootstrapSummary,
    MultistartSummary,
    summarise_bootstrap,
    summarise_multistart,
)


def _members(values_by_param):
    """Build member dicts from {param: [v1, v2, ...]}."""
    n = len(next(iter(values_by_param.values())))
    return [
        {name: vals[i] for name, vals in values_by_param.items()}
        for i in range(n)
    ]


class TestBootstrapPointEstimate:

    def test_point_estimate_is_the_original_fit_not_the_median(self):
        """The defining property of the bootstrap summary."""
        point = {"A": 100.0}
        members = _members({"A": [200.0, 210.0, 220.0]})

        s = summarise_bootstrap(point, members)

        assert s.point_params["A"] == 100.0

    def test_bias_is_reported_not_subtracted(self):
        point = {"A": 100.0}
        members = _members({"A": [110.0, 110.0, 110.0]})

        s = summarise_bootstrap(point, members)

        assert s.bias["A"] == pytest.approx(10.0)
        # The point estimate is untouched by the bias.
        assert s.point_params["A"] == 100.0

    def test_empty_members_raises(self):
        with pytest.raises(ValueError, match="no converged bootstrap"):
            summarise_bootstrap({"A": 1.0}, [])


class TestBootstrapStandardErrors:

    def test_se_is_the_sample_standard_deviation(self):
        draws = [10.0, 12.0, 14.0, 16.0]
        s = summarise_bootstrap({"A": 13.0}, _members({"A": draws}))

        assert s.standard_errors["A"] == pytest.approx(
            float(np.std(draws, ddof=1))
        )

    def test_single_member_has_zero_se(self):
        s = summarise_bootstrap({"A": 1.0}, _members({"A": [5.0]}))
        assert s.standard_errors["A"] == 0.0

    def test_percentile_interval(self):
        draws = list(np.linspace(0.0, 100.0, 201))
        s = summarise_bootstrap({"A": 50.0}, _members({"A": draws}))

        assert s.ci_lower["A"] == pytest.approx(2.5, abs=0.6)
        assert s.ci_upper["A"] == pytest.approx(97.5, abs=0.6)

    def test_fixed_parameter_has_zero_se_and_a_point_interval(self):
        """A pin is a choice, not an estimate — no sampling variability."""
        point = {"A": 100.0, "C": 0.0355}
        members = _members({"A": [99.0, 101.0], "C": [0.0355, 0.0355]})

        s = summarise_bootstrap(point, members, fixed_params={"C": 0.0355})

        assert s.standard_errors["C"] == 0.0
        assert s.ci_lower["C"] == 0.0355
        assert s.ci_upper["C"] == 0.0355
        assert s.bias["C"] == 0.0
        assert s.standard_errors["A"] > 0.0


class TestBootstrapDegeneracy:
    """A collapsed interval means the bound decides, not the data."""

    def test_collapsed_interval_is_flagged_even_with_nonzero_se(self):
        """The SS316 'm' case, reproduced.

        Nearly every replicate pins at the bound, so both percentiles
        land on it; the handful that escape keep the SE nonzero.  An
        SE-only detector misses exactly this.
        """
        draws = [1.2] * 99 + [1.15]
        s = summarise_bootstrap({"m": 1.2}, _members({"m": draws}))

        assert s.ci_lower["m"] == s.ci_upper["m"] == 1.2
        assert s.standard_errors["m"] > 0.0
        assert "m" in s.degenerate

    def test_healthy_spread_is_not_flagged(self):
        draws = list(np.linspace(0.9, 1.1, 50))
        s = summarise_bootstrap({"m": 1.0}, _members({"m": draws}))
        assert s.degenerate == []

    def test_fixed_parameters_are_not_reported_as_degenerate(self):
        """A pin's interval collapses by construction, not by pathology."""
        s = summarise_bootstrap(
            {"A": 1.0, "C": 0.03},
            _members({"A": [0.9, 1.1], "C": [0.03, 0.03]}),
            fixed_params={"C": 0.03},
        )
        assert "C" not in s.degenerate


class TestBootstrapBookkeeping:

    def test_counts_are_recorded(self):
        s = summarise_bootstrap(
            {"A": 1.0}, _members({"A": [1.0, 2.0, 3.0]}), n_failed=4,
        )
        assert s.n_members == 3
        assert s.n_failed == 4

    def test_members_are_retained_for_plotting(self):
        members = _members({"A": [1.0, 2.0]})
        s = summarise_bootstrap({"A": 1.5}, members)
        assert s.member_params == members

    def test_returns_the_documented_dataclass(self):
        s = summarise_bootstrap({"A": 1.0}, _members({"A": [1.0]}))
        assert isinstance(s, BootstrapSummary)


class TestMultistart:

    def test_point_estimate_is_the_lowest_cost_member(self):
        members = _members({"A": [10.0, 20.0, 30.0]})
        s = summarise_multistart(members, [5.0, 1.0, 9.0])

        assert s.point_params["A"] == 20.0
        assert s.best_cost == 1.0

    def test_unanimous_convergence_reports_one_optimum(self):
        members = _members({"A": [10.0, 10.0, 10.0]})
        s = summarise_multistart(members, [1.0, 1.0, 1.0])

        assert s.unique_fraction == 1.0
        assert s.distinct_optima == 1
        assert s.param_range["A"] == 0.0

    def test_disagreeing_starts_report_multiple_optima(self):
        members = _members({"A": [10.0, 10.0, 50.0]})
        s = summarise_multistart(members, [1.0, 1.0, 2.0])

        assert s.distinct_optima == 2
        assert s.unique_fraction == pytest.approx(2 / 3)
        assert s.param_range["A"] == 40.0

    def test_summary_carries_no_standard_error(self):
        """Multi-start spread is not a sampling distribution.

        Guards the category error: if this dataclass ever grows a
        standard_errors field, a caller will publish it as uncertainty.
        """
        s = summarise_multistart(_members({"A": [1.0]}), [1.0])
        assert not hasattr(s, "standard_errors")
        assert isinstance(s, MultistartSummary)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError, match="same length"):
            summarise_multistart(_members({"A": [1.0, 2.0]}), [1.0])

    def test_empty_members_raises(self):
        with pytest.raises(ValueError, match="no converged multi-start"):
            summarise_multistart([], [])
