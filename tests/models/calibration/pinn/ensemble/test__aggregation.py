"""Tests for dynamat.models.calibration.pinn.ensemble._aggregation.

Cross-seed parameter aggregation: per-parameter median + IQR, and the
canonical "median seed" — the seed minimising the IQR-weighted L1
distance from the median vector.  Shared by ``EnsembleRunner._aggregate``
and ``EnsemblePredictor._extract_jc_params``, so a change here moves both
the ensemble card's consensus parameters and which checkpoint the
predictor treats as representative.

The model-agnostic behaviour is load-bearing for the Zerilli-Armstrong
runs: the helper was migrated off a hardcoded A/B/n/C/m list to reading
parameter names off the per-seed dicts, and nothing exercised that until
these tests.

Validates that:
- Median and IQR are the per-parameter ``np.median`` / ``Q3 - Q1``
  across seeds, keyed by the first seed's parameter names.
- Parameter names and their order come from the seed dicts, so JC's
  five, ZA-FCC's six, and an arbitrary parameter set all flow through
  unchanged.
- The median-seed index minimises ``Σ_p |p_i - median_p| / iqr_safe_p``,
  and the IQR weighting is what makes parameters on different scales
  commensurable — an unweighted L1 would let the largest-magnitude
  parameter decide alone.
- The ``iqr <= 1e-10`` guard substitutes 1.0 for a collapsed IQR and is
  a near-collapse guard, **not** a ``max(iqr, 1.0)`` floor: sub-unit
  IQRs must keep their true value or the small-spread parameters stop
  counting.
- Even seed counts take the interpolated median, and the returned median
  vector need not equal any single seed's parameters.
- Empty input raises ``ValueError`` rather than returning a degenerate
  result.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.models.calibration.pinn.ensemble._aggregation import aggregate_params

JC_NAMES = ("A", "B", "n", "C", "m")
ZA_FCC_NAMES = ("C1", "C2", "C3", "C4", "C5", "m")


def _jc(a, b, n, c, m):
    return {"A": a, "B": b, "n": n, "C": c, "m": m}


def _l1_score(params, median, iqr):
    """Reference implementation of the median-seed score."""
    return sum(
        abs(params[p] - median[p]) / (iqr[p] if iqr[p] > 1e-10 else 1.0)
        for p in params
    )


#: A two-parameter fixture built so the IQR weighting changes the answer.
#: Medians land on A=300 / n=0.38 with IQRs of 20 and 0.05, and:
#:   weighted  -> seed 2 (off A by 5, exact on n)
#:   raw L1    -> seed 1 (exact on A, off n by 0.03)
#:   max(iqr,1) floor -> seed 1 (n de-weighted 20x, so A decides)
#: One fixture therefore discriminates the implementation from both
#: plausible wrong alternatives.
_SCALE_TENSION_SEEDS = [
    {"A": 410.0, "n": 0.42},
    {"A": 300.0, "n": 0.35},
    {"A": 305.0, "n": 0.38},
    {"A": 285.0, "n": 0.31},
    {"A": 275.0, "n": 0.40},
]


# ============================================================================
# Median + IQR
# ============================================================================

class TestMedianAndIqr:

    def test_median_matches_numpy_per_parameter(self):
        seeds = [
            _jc(300.0, 900.0, 0.30, 0.010, 1.00),
            _jc(320.0, 950.0, 0.35, 0.014, 1.05),
            _jc(310.0, 1000.0, 0.40, 0.012, 0.95),
        ]
        median, _iqr, _idx = aggregate_params(seeds)
        for p in JC_NAMES:
            assert median[p] == pytest.approx(
                float(np.median([s[p] for s in seeds])), rel=1e-12,
            )

    def test_iqr_is_q3_minus_q1(self):
        seeds = [_jc(v, 2 * v, 0.3, 0.01, 1.0) for v in (100.0, 200.0, 300.0, 400.0)]
        _median, iqr, _idx = aggregate_params(seeds)
        vals = np.array([s["A"] for s in seeds])
        assert iqr["A"] == pytest.approx(
            float(np.percentile(vals, 75) - np.percentile(vals, 25)), rel=1e-12,
        )

    def test_single_seed_gives_zero_iqr_and_itself(self):
        only = _jc(305.0, 940.0, 0.33, 0.012, 1.02)
        median, iqr, idx = aggregate_params([only])
        assert median == pytest.approx(only)
        assert all(v == 0.0 for v in iqr.values())
        assert idx == 0

    def test_even_seed_count_interpolates_the_median(self):
        # With an even count the median can be a value no seed holds; the
        # median-seed index exists precisely because the median VECTOR is
        # not itself a run.
        seeds = [
            _jc(300.0, 900.0, 0.30, 0.010, 1.00),
            _jc(400.0, 1000.0, 0.40, 0.020, 1.20),
        ]
        median, _iqr, _idx = aggregate_params(seeds)
        assert median["A"] == pytest.approx(350.0)
        assert all(median["A"] != s["A"] for s in seeds)

    def test_identical_seeds_collapse_to_zero_spread(self):
        same = _jc(310.0, 950.0, 0.35, 0.012, 1.00)
        median, iqr, idx = aggregate_params([dict(same) for _ in range(5)])
        assert median == pytest.approx(same)
        assert all(v == 0.0 for v in iqr.values())
        assert idx == 0


# ============================================================================
# Median-seed selection
# ============================================================================

class TestMedianSeed:

    def test_picks_the_seed_closest_to_the_median_vector(self):
        seeds = [
            _jc(300.0, 900.0, 0.30, 0.010, 1.00),
            _jc(310.0, 950.0, 0.35, 0.012, 1.02),   # nearest the middle
            _jc(500.0, 1600.0, 0.80, 0.050, 1.40),  # outlier
        ]
        median, iqr, idx = aggregate_params(seeds)
        scores = [_l1_score(s, median, iqr) for s in seeds]
        assert idx == int(np.argmin(scores))
        assert idx == 1

    def test_index_minimises_the_documented_score(self):
        rng = np.random.default_rng(0)
        seeds = [
            _jc(*(rng.normal([320, 950, 0.35, 0.014, 1.05],
                             [30, 90, 0.05, 0.003, 0.10])))
            for _ in range(7)
        ]
        median, iqr, idx = aggregate_params(seeds)
        scores = [_l1_score(s, median, iqr) for s in seeds]
        assert idx == int(np.argmin(scores))

    def test_iqr_weighting_keeps_small_parameters_in_play(self):
        # A spans tens of MPa, n spans hundredths.  Seed 1 is exact on A
        # but off on n; seed 2 is off on A by a quarter of its IQR and
        # exact on n.  Unweighted L1 sees only A's magnitude and takes
        # seed 1; dividing by each parameter's own IQR makes the two
        # deviations commensurable and takes seed 2.
        median, iqr, idx = aggregate_params(_SCALE_TENSION_SEEDS)
        assert median == pytest.approx({"A": 300.0, "n": 0.38})
        assert iqr["A"] == pytest.approx(20.0)
        assert iqr["n"] == pytest.approx(0.05)
        assert idx == 2

        raw = [
            sum(abs(s[p] - median[p]) for p in s) for s in _SCALE_TENSION_SEEDS
        ]
        assert int(np.argmin(raw)) == 1

    def test_ties_resolve_to_the_first_seed(self):
        # Strict `<` on the running best means the earliest of equally
        # good seeds wins — deterministic given seed ordering.
        mirrored = [
            _jc(300.0, 900.0, 0.30, 0.010, 1.00),
            _jc(320.0, 900.0, 0.30, 0.010, 1.00),
        ]
        median, iqr, idx = aggregate_params(mirrored)
        scores = [_l1_score(s, median, iqr) for s in mirrored]
        assert scores[0] == pytest.approx(scores[1])
        assert idx == 0


# ============================================================================
# Collapsed-IQR guard
# ============================================================================

class TestCollapsedIqrGuard:

    def test_collapsed_parameter_does_not_divide_by_zero(self):
        # Four of five seeds agree on B exactly, so Q1 == Q3 and the IQR is
        # exactly 0.0 — while the fifth still deviates by 1.0.  Without the
        # guard that term is 1.0/0.0 for one seed and 0.0/0.0 (nan) for the
        # rest, and the argmin becomes meaningless.
        seeds = [
            {"A": 300.0, "B": 900.0},
            {"A": 310.0, "B": 900.0},
            {"A": 320.0, "B": 900.0},
            {"A": 330.0, "B": 900.0},
            {"A": 340.0, "B": 901.0},
        ]
        median, iqr, idx = aggregate_params(seeds)
        assert iqr["B"] == 0.0
        scores = [_l1_score(s, median, iqr) for s in seeds]
        assert all(np.isfinite(v) for v in scores)
        assert idx == 2          # chosen on A, the parameter with real spread

    def test_guard_is_not_a_unit_floor(self):
        # The documented distinction.  n's IQR here is 0.05; the guard
        # leaves it alone, a max(iqr, 1.0) floor would inflate it 20x and
        # effectively delete n from the score, handing the choice to A.
        # The two conventions pick different seeds, so this pins which one
        # is implemented rather than merely asserting the code runs.
        median, iqr, idx = aggregate_params(_SCALE_TENSION_SEEDS)
        assert 0.0 < iqr["n"] < 1.0
        assert idx == 2

        floored = {p: max(iqr[p], 1.0) for p in iqr}
        floored_scores = [
            sum(abs(s[p] - median[p]) / floored[p] for p in s)
            for s in _SCALE_TENSION_SEEDS
        ]
        assert int(np.argmin(floored_scores)) == 1


# ============================================================================
# Model-agnostic parameter set
# ============================================================================

class TestModelAgnostic:

    def test_za_fcc_six_parameters_flow_through(self):
        seeds = [
            {"C1": 120.0, "C2": 400.0, "C3": 0.0020,
             "C4": 0.00030, "C5": 80.0, "m": 0.45},
            {"C1": 130.0, "C2": 420.0, "C3": 0.0022,
             "C4": 0.00032, "C5": 85.0, "m": 0.48},
            {"C1": 125.0, "C2": 410.0, "C3": 0.0021,
             "C4": 0.00031, "C5": 82.0, "m": 0.46},
        ]
        median, iqr, idx = aggregate_params(seeds)
        assert tuple(median) == ZA_FCC_NAMES
        assert tuple(iqr) == ZA_FCC_NAMES
        assert median["C3"] == pytest.approx(0.0021)
        assert idx == 2

    def test_key_order_follows_the_seed_dicts(self):
        # Callers build the dicts by iterating model.param_names, so the
        # returned order is the model's canonical order — the ensemble
        # writers rely on it for column ordering.
        seeds = [{"z": 1.0, "a": 2.0, "m": 3.0}, {"z": 2.0, "a": 3.0, "m": 4.0}]
        median, iqr, _idx = aggregate_params(seeds)
        assert tuple(median) == ("z", "a", "m")
        assert tuple(iqr) == ("z", "a", "m")

    def test_arbitrary_parameter_count(self):
        seeds = [{f"p{i}": float(i + k) for i in range(9)} for k in range(4)]
        median, iqr, idx = aggregate_params(seeds)
        assert len(median) == 9 and len(iqr) == 9
        assert 0 <= idx < len(seeds)


# ============================================================================
# Guard rails
# ============================================================================

class TestGuards:

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="per_seed is empty"):
            aggregate_params([])

    def test_returns_plain_floats_not_numpy_scalars(self):
        # The values are JSON-serialised into the ensemble training card;
        # np.float64 round-trips but is not what the writers declare.
        seeds = [_jc(300.0, 900.0, 0.30, 0.010, 1.00),
                 _jc(320.0, 950.0, 0.35, 0.014, 1.05)]
        median, iqr, idx = aggregate_params(seeds)
        assert all(type(v) is float for v in median.values())
        assert all(type(v) is float for v in iqr.values())
        assert type(idx) is int


# ============================================================================
# Stage-filtered aggregation subset
# ============================================================================

class TestSelectAggregationIndices:

    def test_excludes_fallback_seeds_when_enough_latched(self):
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            select_aggregation_indices,
        )
        stages = ["best_clean", "final", "best_clean", "best_clean", "best_clean"]
        agg, excl = select_aggregation_indices(stages, "best_clean")
        assert agg == [0, 2, 3, 4]
        assert excl == [1]

    def test_falls_back_to_all_below_three_latched(self):
        # 2 latched < the 3-seed statistical floor -> aggregate everyone
        # (a median over 1-2 points is meaningless).
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            select_aggregation_indices,
        )
        stages = ["best_clean", "final", "final", "best_clean"]
        agg, excl = select_aggregation_indices(stages, "best_clean")
        assert agg == [0, 1, 2, 3]
        assert excl == []

    def test_uniform_fallback_aggregates_all(self):
        # No seed latched: all describe 'final' -> mutually comparable,
        # nothing to exclude.
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            select_aggregation_indices,
        )
        agg, excl = select_aggregation_indices(["final"] * 4, "best_clean")
        assert agg == [0, 1, 2, 3]
        assert excl == []


# ============================================================================
# Majority identifiability flags
# ============================================================================

class TestMajorityFlags:

    def test_majority_wins(self):
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            majority_flags,
        )
        flags = majority_flags([
            {"A": "identified", "C": "identified"},
            {"A": "identified", "C": "unidentifiable"},
            {"A": "unidentifiable", "C": "identified"},
        ])
        assert flags == {"A": "identified", "C": "identified"}

    def test_tie_resolves_pessimistically(self):
        # A 50/50 split must never upgrade a parameter.
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            majority_flags,
        )
        flags = majority_flags([
            {"A": "identified"},
            {"A": "unidentifiable"},
        ])
        assert flags == {"A": "unidentifiable"}

    def test_none_and_empty_seeds_are_skipped(self):
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            majority_flags,
        )
        assert majority_flags([None, {}, {"m": "fixed"}]) == {"m": "fixed"}
        assert majority_flags([]) == {}


# ============================================================================
# Consensus vector re-assessment (constitutive vs data, no NN)
# ============================================================================

class _FakeTest:
    """Minimal TestData stand-in for assess_consensus."""

    def __init__(self, params, n=64):
        from dynamat.models.constitutive import JOHNSON_COOK
        from dynamat.models.constitutive.base import ModelContext

        self.test_id = "T1"
        self.specimen_id = "S1"
        self.strain = np.linspace(0.01, 0.3, n)
        self.strain_rate = np.full(n, 2000.0)
        self.T_star = np.zeros(n)
        # Stress exactly ON the JC surface at ``params`` — a perfect
        # vector must then assess to RMSE 0 / CCC 1.
        self.stress = JOHNSON_COOK.stress_np(
            params, self.strain, self.strain_rate, self.T_star,
            ModelContext(edot_ref=2000.0),
        )
        self.assessment_mask = np.ones(n, dtype=bool)


class _FakeDataset:
    def __init__(self, params):
        self.tests = [_FakeTest(params)]
        self.edot_ref = 2000.0
        self.model = None  # -> assess_consensus falls back to JOHNSON_COOK


class TestAssessConsensus:

    PARAMS = {"A": 600.0, "B": 1400.0, "n": 0.7, "C": 0.03, "m": 1.0}

    def test_perfect_vector_scores_perfectly(self):
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            assess_consensus,
        )
        result = assess_consensus(self.PARAMS, _FakeDataset(self.PARAMS))
        summary = result["summary"]
        assert summary["n_tests"] == 1
        assert summary["RMSE_median"] == pytest.approx(0.0, abs=1e-9)
        assert summary["CCC_median"] == pytest.approx(1.0)

    def test_wrong_vector_scores_worse(self):
        # The metrics must describe the handed-in vector, not the data
        # generator — an off-surface vector shows a real RMSE.
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            assess_consensus,
        )
        wrong = dict(self.PARAMS, A=700.0)
        result = assess_consensus(wrong, _FakeDataset(self.PARAMS))
        assert result["summary"]["RMSE_median"] > 50.0

    def test_dqv_metrics_reshape_matches_summary(self):
        from dynamat.models.calibration.io.quality_metrics import QUALITY_METRICS
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            assess_consensus,
        )
        result = assess_consensus(self.PARAMS, _FakeDataset(self.PARAMS))
        by_uri = {m["metric_uri"]: m["value"] for m in result["dqv_metrics"]}
        assert len(by_uri) == 6
        for key, uri in QUALITY_METRICS[:6]:
            assert by_uri[uri] == result["summary"][key]

    def test_validation_tests_are_scored_apart(self):
        """The held-out tests get their own rows and summary (H34)."""
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            assess_consensus,
        )
        dataset = _FakeDataset(self.PARAMS)
        held = _FakeTest(self.PARAMS)
        held.test_id = "V1"
        held.stress = held.stress + 10.0
        dataset.validation_tests = [held]
        result = assess_consensus(self.PARAMS, dataset)
        assert [row["test_id"] for row in result["per_test"]] == ["T1"]
        assert result["summary"]["RMSE_median"] == pytest.approx(0.0, abs=1e-9)
        assert [row["test_id"] for row in result["validation_per_test"]] == ["V1"]
        assert result["validation_summary"]["mean_bias_median"] == pytest.approx(-10.0)
        assert len(result["dqv_metrics"]) == 6

    def test_no_validation_set_gives_none(self):
        from dynamat.models.calibration.pinn.ensemble._aggregation import (
            assess_consensus,
        )
        result = assess_consensus(self.PARAMS, _FakeDataset(self.PARAMS))
        assert result["validation_per_test"] == []
        assert result["validation_summary"] is None
