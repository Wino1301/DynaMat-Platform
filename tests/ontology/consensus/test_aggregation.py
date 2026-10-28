"""Unit tests for dynamat.ontology.consensus.aggregation.

Pure-math layer of the consensus pipeline (no ontology, no I/O). Tests
exercise the inverse-variance weighted-mean formula against hand-computed
expected values, the ``min_tests`` gate, and the input-filtering rules.

Validates that:
- Equal uncertainties produce the arithmetic mean; the standard error
  is ``σ/√n`` (the classic SEM result).
- The consensus uncertainty is the tests' sample standard deviation,
  floored at the standard error (ruled 2026-10-28: the analysis carries
  the spread one test shows, not the uncertainty of the mean).
- Smaller-uncertainty measurements dominate the weighted mean.
- Entries with non-positive uncertainty are silently skipped before
  the ``min_tests`` gate evaluates.
- Below the ``min_tests`` threshold the function returns ``None``
  rather than producing a low-confidence consensus.
- ``ConsensusResult`` is a frozen dataclass with a per-instance
  ``test_uris`` default (not a shared mutable).
"""

import dataclasses
import math
import statistics

import pytest

from dynamat.ontology.consensus.aggregation import (
    ConsensusResult,
    inverse_variance_weighted_mean,
)


# ============================================================================
# ConsensusResult dataclass contract
# ============================================================================

class TestConsensusResult:

    def test_construction_all_fields(self):
        r = ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=3,
                            test_uris=["a", "b", "c"])
        assert r.value == 1.0
        assert r.uncertainty == 0.1
        assert r.standard_error == 0.05
        assert r.n_tests == 3
        assert r.test_uris == ["a", "b", "c"]

    def test_test_uris_defaults_to_empty_list(self):
        r = ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=3)
        assert r.test_uris == []

    def test_test_uris_default_is_per_instance_not_shared(self):
        """``field(default_factory=list)`` must produce a fresh list per
        instance — otherwise mutations on one would leak to all."""
        r1 = ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=3)
        r2 = ConsensusResult(value=2.0, uncertainty=0.2, standard_error=0.05, n_tests=3)
        assert r1.test_uris is not r2.test_uris

    def test_is_frozen(self):
        r = ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=3)
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.value = 2.0  # type: ignore[misc]

    def test_equality_is_value_based(self):
        a = ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=3,
                            test_uris=["x"])
        b = ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=3,
                            test_uris=["x"])
        assert a == b

    def test_inequality_on_any_field(self):
        a = ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=3)
        assert a != ConsensusResult(value=1.1, uncertainty=0.1, standard_error=0.05, n_tests=3)
        assert a != ConsensusResult(value=1.0, uncertainty=0.2, standard_error=0.05, n_tests=3)
        assert a != ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.05, n_tests=4)
        assert a != ConsensusResult(value=1.0, uncertainty=0.1, standard_error=0.06, n_tests=3)


# ============================================================================
# Numerical correctness — equal uncertainties
# ============================================================================

class TestEqualUncertainties:
    """When every measurement has the same σ, the weighted mean reduces to
    the arithmetic mean and the standard error is ``σ / √n``."""

    def test_three_equal_unc_gives_arithmetic_mean(self):
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "t1"), (20.0, 1.0, "t2"), (30.0, 1.0, "t3")]
        )
        assert result is not None
        assert result.value == pytest.approx(20.0)

    def test_three_equal_unc_standard_error_is_sigma_over_sqrt_n(self):
        result = inverse_variance_weighted_mean(
            [(10.0, 2.0, "t1"), (20.0, 2.0, "t2"), (30.0, 2.0, "t3")]
        )
        assert result is not None
        assert result.standard_error == pytest.approx(2.0 / math.sqrt(3))

    def test_n_tests_reflects_valid_count(self):
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "t1"), (20.0, 1.0, "t2"), (30.0, 1.0, "t3")]
        )
        assert result is not None
        assert result.n_tests == 3

    def test_test_uris_preserved_in_order(self):
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "t1"), (20.0, 1.0, "t2"), (30.0, 1.0, "t3")]
        )
        assert result is not None
        assert result.test_uris == ["t1", "t2", "t3"]


# ============================================================================
# Numerical correctness — unequal uncertainties (weighting matters)
# ============================================================================

class TestUnequalUncertainties:
    """Smaller uncertainty → larger weight (1/σ²) → pulls the mean harder."""

    def test_small_unc_dominates_mean(self):
        """One measurement at σ=0.01 alongside two at σ=10 — the precise
        measurement dominates entirely."""
        result = inverse_variance_weighted_mean(
            [(5.0, 0.01, "precise"),
             (100.0, 10.0, "sloppy1"),
             (200.0, 10.0, "sloppy2")]
        )
        assert result is not None
        # The precise measurement weight is 10000, sloppy weights are 0.01
        # each — mean is essentially the precise value
        assert result.value == pytest.approx(5.0, abs=0.01)

    def test_hand_computed_two_measurements(self):
        """Three measurements [10±1, 20±2, 30±3]:
        weights = [1, 0.25, 0.111...]
        mean = (10·1 + 20·0.25 + 30·0.111) / (1 + 0.25 + 0.111)
             = (10 + 5 + 3.333) / 1.3611
             = 13.4694
        standard error = 1 / √1.3611 = 0.85714
        uncertainty = sample sd of [10, 20, 30] = 10
        """
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "a"), (20.0, 2.0, "b"), (30.0, 3.0, "c")]
        )
        assert result is not None
        # Recompute precisely to avoid rounding artifacts in the docstring
        weights = [1.0, 1.0 / 4.0, 1.0 / 9.0]
        values = [10.0, 20.0, 30.0]
        total_w = sum(weights)
        expected_mean = sum(w * v for w, v in zip(weights, values)) / total_w
        expected_unc = 1.0 / math.sqrt(total_w)
        assert result.value == pytest.approx(expected_mean)
        assert result.standard_error == pytest.approx(expected_unc)
        assert result.uncertainty == pytest.approx(10.0)


# ============================================================================
# min_tests gate
# ============================================================================

class TestMinTestsGate:

    def test_below_default_min_returns_none(self):
        """Default min_tests=3; two measurements is not enough."""
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "t1"), (20.0, 1.0, "t2")]
        )
        assert result is None

    def test_exactly_at_default_min_returns_result(self):
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "t1"), (20.0, 1.0, "t2"), (30.0, 1.0, "t3")]
        )
        assert result is not None
        assert result.n_tests == 3

    def test_above_default_min_returns_result(self):
        measurements = [(float(i), 1.0, f"t{i}") for i in range(10)]
        result = inverse_variance_weighted_mean(measurements)
        assert result is not None
        assert result.n_tests == 10

    def test_custom_min_tests_below_default(self):
        """Lowering min_tests to 1 lets a single measurement through."""
        result = inverse_variance_weighted_mean(
            [(42.0, 1.0, "lone")], min_tests=1
        )
        assert result is not None
        assert result.value == pytest.approx(42.0)
        assert result.n_tests == 1
        assert result.uncertainty == pytest.approx(1.0)   # its own, no spread

    def test_custom_min_tests_above_count(self):
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "t1"), (20.0, 1.0, "t2"), (30.0, 1.0, "t3")],
            min_tests=10,
        )
        assert result is None

    def test_empty_input_returns_none(self):
        assert inverse_variance_weighted_mean([]) is None


# ============================================================================
# Input filtering (non-positive uncertainty silently dropped)
# ============================================================================

class TestInputFiltering:
    """The filter ``u > 0`` runs *before* the ``min_tests`` count, so an
    apparently-sufficient list can fall below the gate after filtering."""

    def test_zero_uncertainty_dropped(self):
        """Zero uncertainty (would make 1/σ² infinite) is silently
        skipped — a measurement with no reported uncertainty can't
        meaningfully contribute to an inverse-variance weighted mean."""
        result = inverse_variance_weighted_mean(
            [(10.0, 0.0, "bad"),
             (20.0, 1.0, "t1"),
             (30.0, 1.0, "t2"),
             (40.0, 1.0, "t3")]
        )
        assert result is not None
        assert result.n_tests == 3
        assert "bad" not in result.test_uris

    def test_negative_uncertainty_dropped(self):
        """Negative uncertainty is nonsensical input — silently filtered."""
        result = inverse_variance_weighted_mean(
            [(10.0, -1.0, "bad"),
             (20.0, 1.0, "t1"),
             (30.0, 1.0, "t2"),
             (40.0, 1.0, "t3")]
        )
        assert result is not None
        assert result.n_tests == 3
        assert "bad" not in result.test_uris

    def test_filtering_can_drop_below_min_tests(self):
        """Three inputs but two have non-positive uncertainty → valid=1,
        below default min_tests=3 → None."""
        result = inverse_variance_weighted_mean(
            [(10.0, 1.0, "t1"),
             (20.0, 0.0, "bad1"),
             (30.0, -1.0, "bad2")]
        )
        assert result is None

    def test_mean_excludes_filtered_entries(self):
        """The filtered entry's value must NOT influence the mean."""
        result = inverse_variance_weighted_mean(
            [(1000.0, 0.0, "outlier_dropped"),
             (10.0, 1.0, "t1"),
             (10.0, 1.0, "t2"),
             (10.0, 1.0, "t3")]
        )
        assert result is not None
        assert result.value == pytest.approx(10.0)


# ============================================================================
# Cross-cutting invariants (combined uncertainty math, weight monotonicity)
# ============================================================================

class TestUncertaintyInvariants:

    def test_uncertainty_is_the_spread_not_the_reported_uncertainties(self):
        """The 10 C350 elastics: each reports ~1.7 m/s, they scatter by
        ~15 m/s; the consensus carries the scatter."""
        values = [4926.22, 4928.73, 4922.68, 4931.61, 4928.06,
                  4944.79, 4945.43, 4967.53, 4950.95, 4960.11]
        result = inverse_variance_weighted_mean(
            [(v, 1.7, f"t{i}") for i, v in enumerate(values)]
        )
        assert result is not None
        assert result.uncertainty == pytest.approx(statistics.stdev(values))
        assert result.uncertainty == pytest.approx(15.49, abs=0.01)
        assert result.standard_error == pytest.approx(1.7 / math.sqrt(10))

    def test_agreeing_tests_floor_at_the_standard_error(self):
        """Identical values have no spread; the uncertainty is then the
        standard error, never zero (a zero reads as "no uncertainty")."""
        result = inverse_variance_weighted_mean(
            [(42.0, 1.5, "t1"), (42.0, 1.5, "t2"), (42.0, 1.5, "t3")]
        )
        assert result is not None
        assert result.uncertainty == pytest.approx(1.5 / math.sqrt(3))
        assert result.uncertainty == result.standard_error

    def test_more_measurements_reduce_standard_error(self):
        """Adding more equal-σ measurements shrinks the standard error
        (σ/√n); the spread does not depend on n."""
        a = inverse_variance_weighted_mean(
            [(10.0, 1.0, f"t{i}") for i in range(3)]
        )
        b = inverse_variance_weighted_mean(
            [(10.0, 1.0, f"t{i}") for i in range(10)]
        )
        assert a is not None and b is not None
        assert b.standard_error < a.standard_error

    def test_standard_error_never_exceeds_smallest_input_unc(self):
        """The weighted mean's standard error is bounded above by the
        smallest contributing σ."""
        result = inverse_variance_weighted_mean(
            [(10.0, 0.5, "t1"), (20.0, 2.0, "t2"), (30.0, 5.0, "t3")]
        )
        assert result is not None
        assert result.standard_error <= 0.5

    def test_identical_measurements_collapse_to_value(self):
        """Three identical (value, σ) inputs: mean = value exactly."""
        result = inverse_variance_weighted_mean(
            [(42.0, 1.5, "t1"), (42.0, 1.5, "t2"), (42.0, 1.5, "t3")]
        )
        assert result is not None
        assert result.value == pytest.approx(42.0)
