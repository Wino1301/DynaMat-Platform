"""Tests for dynamat.models.calibration.io._metrics.

Six pure-NumPy scalar metrics shared between PINN and Fit
assessors.  Each handles its degenerate case (too few points, zero
variance) without raising — these tests pin both the happy-path
formula and the safe-fallback contract for every degenerate input
the source documents.

Validates that:
- ``rmse`` matches the closed-form ``sqrt(mean((pred-obs)**2))``.
- ``nrmse`` returns ``rmse / (max(obs) - min(obs))`` for non-degenerate
  observed ranges; returns exactly ``0.0`` when the observed range
  collapses below 1e-12.
- ``concordance_correlation`` matches Lin's CCC closed form; returns
  ``0.0`` for fewer than 2 points; returns ``1.0`` when the
  denominator collapses below 1e-12 (both signals constant — perfect
  trivial agreement).
- ``mean_bias`` returns ``mean(pred - obs)`` with correct sign for
  systematic over/underprediction.
- ``max_abs_error`` returns ``max(|pred - obs|)``.
- ``autocorrelation_lag1`` matches
  ``sum(r[:-1] * r[1:]) / sum(r**2)``; returns ``0.0`` for fewer
  than 3 points or when residuals are identically zero.
- Every public function returns a Python ``float``, not a numpy
  scalar (callers expect plain ``float`` for JSON serialisation).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dynamat.models.calibration.io._metrics import (
    FIT_QUALITY_KEYS,
    autocorrelation_lag1,
    concordance_correlation,
    fit_quality_row,
    fit_quality_summary,
    max_abs_error,
    mean_bias,
    nrmse,
    rmse,
)


# ============================================================================
# rmse
# ============================================================================

class TestRMSE:

    def test_zero_when_pred_equals_obs(self):
        pred = np.array([1.0, 2.0, 3.0])
        assert rmse(pred, pred) == pytest.approx(0.0, abs=1e-12)

    def test_closed_form(self):
        pred = np.array([1.0, 2.0, 3.0])
        obs = np.array([1.5, 2.0, 2.5])
        expected = math.sqrt(((0.5) ** 2 + 0.0 + (0.5) ** 2) / 3.0)
        assert rmse(pred, obs) == pytest.approx(expected, rel=1e-9)

    def test_constant_offset_yields_offset(self):
        pred = np.array([1.0, 2.0, 3.0])
        obs = pred + 1.0
        assert rmse(pred, obs) == pytest.approx(1.0, rel=1e-9)

    def test_returns_plain_python_float(self):
        result = rmse(np.array([1.0]), np.array([2.0]))
        assert type(result) is float  # not np.float64


# ============================================================================
# nrmse
# ============================================================================

class TestNRMSE:

    def test_zero_when_pred_equals_obs(self):
        pred = np.array([1.0, 2.0, 3.0])
        assert nrmse(pred, pred) == pytest.approx(0.0, abs=1e-12)

    def test_normalises_by_observed_range(self):
        pred = np.array([1.0, 2.0, 3.0])
        obs = np.array([1.5, 2.0, 2.5])
        observed_range = 1.0  # 2.5 - 1.5
        expected = rmse(pred, obs) / observed_range
        assert nrmse(pred, obs) == pytest.approx(expected, rel=1e-9)

    def test_constant_observed_returns_zero(self):
        # Observed range collapses below 1e-12.
        obs = np.array([2.0, 2.0, 2.0])
        pred = np.array([1.0, 2.0, 3.0])
        assert nrmse(pred, obs) == 0.0

    def test_returns_plain_python_float(self):
        result = nrmse(np.array([1.0, 2.0]), np.array([1.0, 3.0]))
        assert type(result) is float


# ============================================================================
# concordance_correlation
# ============================================================================

class TestConcordanceCorrelation:

    def test_perfect_agreement_is_one(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert concordance_correlation(x, x) == pytest.approx(1.0, rel=1e-9)

    def test_fewer_than_two_points_returns_zero(self):
        assert concordance_correlation(np.array([1.0]), np.array([2.0])) == 0.0

    def test_empty_returns_zero(self):
        assert concordance_correlation(np.array([]), np.array([])) == 0.0

    def test_both_constant_same_mean_returns_one(self):
        # Denominator collapse requires both var terms AND the
        # mean-difference term to be zero — i.e. both constant AND
        # equal.  Documented as perfect trivial agreement.
        x = np.array([2.0, 2.0, 2.0])
        y = np.array([2.0, 2.0, 2.0])
        assert concordance_correlation(x, y) == 1.0

    def test_both_constant_different_mean_returns_zero(self):
        # Numerator is zero (no covariance), denominator is the
        # squared mean difference; CCC = 0.
        x = np.array([2.0, 2.0, 2.0])
        y = np.array([5.0, 5.0, 5.0])
        assert concordance_correlation(x, y) == pytest.approx(0.0, abs=1e-12)

    def test_anticorrelation_is_negative(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = -x
        assert concordance_correlation(x, y) < 0.0

    def test_closed_form_known_case(self):
        # Symmetric mismatch around shared mean -> CCC < 1.
        pred = np.array([1.0, 2.0, 3.0])
        obs = np.array([1.5, 2.0, 2.5])
        mu_p, mu_o = np.mean(pred), np.mean(obs)
        var_p, var_o = np.var(pred), np.var(obs)
        cov = np.mean((pred - mu_p) * (obs - mu_o))
        expected = 2.0 * cov / (var_p + var_o + (mu_p - mu_o) ** 2)
        assert concordance_correlation(pred, obs) == pytest.approx(
            expected, rel=1e-9
        )

    def test_returns_plain_python_float(self):
        result = concordance_correlation(
            np.array([1.0, 2.0]), np.array([1.0, 3.0])
        )
        assert type(result) is float


# ============================================================================
# mean_bias
# ============================================================================

class TestMeanBias:

    def test_zero_when_pred_equals_obs(self):
        pred = np.array([1.0, 2.0, 3.0])
        assert mean_bias(pred, pred) == pytest.approx(0.0, abs=1e-12)

    def test_positive_for_overprediction(self):
        pred = np.array([2.0, 3.0, 4.0])
        obs = np.array([1.0, 2.0, 3.0])
        assert mean_bias(pred, obs) == pytest.approx(1.0, rel=1e-9)

    def test_negative_for_underprediction(self):
        pred = np.array([0.0, 1.0, 2.0])
        obs = np.array([1.0, 2.0, 3.0])
        assert mean_bias(pred, obs) == pytest.approx(-1.0, rel=1e-9)

    def test_returns_plain_python_float(self):
        result = mean_bias(np.array([1.0]), np.array([2.0]))
        assert type(result) is float


# ============================================================================
# max_abs_error
# ============================================================================

class TestMaxAbsError:

    def test_zero_when_pred_equals_obs(self):
        pred = np.array([1.0, 2.0, 3.0])
        assert max_abs_error(pred, pred) == pytest.approx(0.0, abs=1e-12)

    def test_picks_worst_residual(self):
        pred = np.array([1.0, 2.0, 3.0, 100.0])
        obs = np.array([1.0, 2.0, 3.0, 0.0])
        assert max_abs_error(pred, obs) == pytest.approx(100.0, rel=1e-9)

    def test_negative_residual_taken_as_absolute(self):
        pred = np.array([0.0])
        obs = np.array([10.0])
        assert max_abs_error(pred, obs) == pytest.approx(10.0, rel=1e-9)

    def test_returns_plain_python_float(self):
        result = max_abs_error(np.array([1.0]), np.array([2.0]))
        assert type(result) is float


# ============================================================================
# autocorrelation_lag1
# ============================================================================

class TestAutocorrelationLag1:

    def test_fewer_than_three_points_returns_zero(self):
        assert autocorrelation_lag1(np.array([1.0, 2.0])) == 0.0

    def test_empty_returns_zero(self):
        assert autocorrelation_lag1(np.array([])) == 0.0

    def test_identically_zero_returns_zero(self):
        # Denominator collapses below 1e-12.
        assert autocorrelation_lag1(np.array([0.0, 0.0, 0.0, 0.0])) == 0.0

    def test_constant_returns_zero(self):
        # After mean-centring, r is all zeros -> denom collapse.
        assert autocorrelation_lag1(np.array([5.0, 5.0, 5.0, 5.0])) == 0.0

    def test_strong_positive_serial_correlation(self):
        # Strictly monotone residuals -> r[:-1] * r[1:] dominantly positive.
        residuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        rho = autocorrelation_lag1(residuals)
        assert rho > 0.5

    def test_alternating_sign_yields_negative(self):
        residuals = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        rho = autocorrelation_lag1(residuals)
        assert rho < 0.0

    def test_closed_form(self):
        residuals = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
        r = residuals - np.mean(residuals)
        expected = float(np.sum(r[:-1] * r[1:]) / np.sum(r ** 2))
        assert autocorrelation_lag1(residuals) == pytest.approx(
            expected, rel=1e-9
        )

    def test_returns_plain_python_float(self):
        result = autocorrelation_lag1(np.array([1.0, 2.0, 3.0]))
        assert type(result) is float


# ============================================================================
# fit_quality_row / fit_quality_summary
# ============================================================================

class TestFitQualityRow:

    @staticmethod
    def _test():
        from types import SimpleNamespace
        stress = np.array([100.0, 200.0, 300.0, 400.0, 999.0])
        return SimpleNamespace(
            test_id="T1", specimen_id="S1", stress=stress,
            strain_rate=np.array([1000.0, 1000.0, 3000.0, 3000.0, 0.0]),
            assessment_mask=np.array([True, True, True, True, False]),
        )

    def test_reduces_over_the_assessment_window(self):
        test = self._test()
        pred = test.stress + np.array([10.0, 10.0, 10.0, 10.0, 5000.0])
        row = fit_quality_row(test, pred)
        assert row["n_points"] == 4
        assert row["mean_bias"] == pytest.approx(10.0)
        assert row["max_abs_error"] == pytest.approx(10.0)
        assert row["strain_rate_mean"] == pytest.approx(2000.0)

    def test_carries_the_identifiers_and_the_six_metrics(self):
        row = fit_quality_row(self._test(), self._test().stress)
        assert list(row) == [
            "test_id", "specimen_id", "n_points", "strain_rate_mean", *FIT_QUALITY_KEYS,
        ]


class TestFitQualitySummary:

    def test_median_iqr_and_count(self):
        rows = [dict.fromkeys(FIT_QUALITY_KEYS, v) for v in (1.0, 2.0, 3.0)]
        summary = fit_quality_summary(rows)
        assert summary["RMSE_median"] == pytest.approx(2.0)
        assert summary["RMSE_iqr"] == pytest.approx(1.0)
        assert summary["n_tests"] == 3

    def test_no_rows_gives_none(self):
        summary = fit_quality_summary([])
        assert all(summary[f"{k}_median"] is None for k in FIT_QUALITY_KEYS)
        assert summary["n_tests"] == 0
