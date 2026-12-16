"""Unit tests for dynamat.ontology.consensus.aggregation.

Pure-math layer of the consensus pipeline (no ontology, no I/O). Tests
exercise the median aggregator (ruled 2026-12-10) against hand-computed
values, the ``min_tests`` gate and the input filtering.

Validates that:
- The value is the median (odd and even counts); a far outlier does not
  move it.
- The uncertainty is the scaled MAD (1.4826 x the median absolute
  deviation), also with few tests and a far outlier; the median's
  standard error (1.2533 x SD / sqrt(n)) only when the MAD is zero.
- Non-finite values are dropped before the ``min_tests`` gate; below it
  the function returns ``None``.
- ``test_uris`` keeps the input order of the kept values.
- ``ConsensusResult`` is a frozen dataclass with a per-instance
  ``test_uris`` default (not a shared mutable).
"""

import dataclasses
import math
import statistics

import pytest

from dynamat.ontology.consensus.aggregation import (
    MAD_TO_SD,
    MEDIAN_SE_FACTOR,
    ConsensusResult,
    median_consensus,
)


def _m(*values):
    """Measurements ``(value, "t<i>")`` in order."""
    return [(v, f"t{i}") for i, v in enumerate(values)]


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
# The value: the median
# ============================================================================

class TestMedian:

    def test_odd_count(self):
        assert median_consensus(_m(3.0, 1.0, 2.0)).value == 2.0

    def test_even_count_averages_the_middle_pair(self):
        assert median_consensus(_m(10.0, 11.0, 12.0, 13.0)).value == 11.5

    def test_far_outlier_does_not_move_it(self):
        clean = median_consensus(_m(4918.0, 4919.0, 4920.0, 4921.0, 4922.0))
        dirty = median_consensus(_m(4918.0, 4919.0, 4920.0, 4921.0, 9000.0))
        assert clean.value == dirty.value == 4920.0

    def test_n_tests_and_uris_in_input_order(self):
        r = median_consensus([(2.0, "b"), (1.0, "a"), (3.0, "c")])
        assert r.n_tests == 3
        assert r.test_uris == ["b", "a", "c"]


# ============================================================================
# The uncertainty: scaled MAD, floored at the median's standard error
# ============================================================================

class TestUncertainty:

    def test_constants(self):
        assert MAD_TO_SD == pytest.approx(1.4826)
        assert MEDIAN_SE_FACTOR == pytest.approx(math.sqrt(math.pi / 2))

    def test_scaled_mad_hand_computed(self):
        """10, 11, 12, 13: median 11.5, |deviations| 1.5, 0.5, 0.5, 1.5 -> MAD 1.0."""
        r = median_consensus(_m(10.0, 11.0, 12.0, 13.0))
        se = MEDIAN_SE_FACTOR * statistics.stdev([10.0, 11.0, 12.0, 13.0]) / 2
        assert r.standard_error == pytest.approx(se)
        assert r.uncertainty == pytest.approx(MAD_TO_SD * 1.0)
        assert r.uncertainty > r.standard_error

    def test_mad_ignores_a_far_outlier_with_many_tests(self):
        values = [4900.0 + i for i in range(41)] + [9000.0]
        r = median_consensus(_m(*values))
        mad = MAD_TO_SD * statistics.median(abs(v - statistics.median(values)) for v in values)
        assert r.uncertainty == pytest.approx(mad)
        assert r.uncertainty < statistics.stdev(values) / 10

    def test_few_tests_and_a_far_outlier_keep_the_mad(self):
        """Four tests at 10, 11, 12, 40: the SD-based standard error (9.1) is not a floor."""
        r = median_consensus(_m(10.0, 11.0, 12.0, 40.0))
        assert r.uncertainty == pytest.approx(MAD_TO_SD * 1.0)
        assert r.standard_error > r.uncertainty

    def test_identical_values_collapse(self):
        r = median_consensus(_m(5.0, 5.0, 5.0))
        assert (r.value, r.uncertainty, r.standard_error) == (5.0, 0.0, 0.0)

    def test_zero_mad_falls_back_to_the_standard_error(self):
        """Most values equal (MAD 0) while the others scatter: the standard error is stated."""
        r = median_consensus(_m(5.0, 5.0, 5.0, 6.0, 9.0))
        assert statistics.median(abs(v - 5.0) for v in (5.0, 5.0, 5.0, 6.0, 9.0)) == 0
        assert r.uncertainty == pytest.approx(r.standard_error) and r.uncertainty > 0


# ============================================================================
# Gate and filtering
# ============================================================================

class TestMinTestsGate:

    def test_below_default_min_returns_none(self):
        assert median_consensus(_m(1.0, 2.0)) is None

    def test_exactly_at_default_min_returns_result(self):
        assert median_consensus(_m(1.0, 2.0, 3.0)) is not None

    def test_custom_min_tests(self):
        assert median_consensus(_m(1.0, 2.0), min_tests=2).value == 1.5
        assert median_consensus(_m(1.0, 2.0, 3.0), min_tests=4) is None

    def test_empty_input_returns_none(self):
        assert median_consensus([]) is None


class TestInputFiltering:

    def test_non_finite_values_dropped(self):
        r = median_consensus([(1.0, "a"), (math.nan, "b"), (2.0, "c"), (math.inf, "d"), (3.0, "e")])
        assert (r.n_tests, r.test_uris, r.value) == (3, ["a", "c", "e"], 2.0)

    def test_filtering_can_drop_below_min_tests(self):
        assert median_consensus([(1.0, "a"), (math.nan, "b"), (2.0, "c")]) is None
