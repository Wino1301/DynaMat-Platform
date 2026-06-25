"""Tests for dynamat.models.calibration.fit.assessment.uncertainty.

Jacobian-based uncertainty estimation for the JC least-squares fit.
Uses synthetic ``FitResult``-shaped stubs (SimpleNamespace) so the
math is exercised without invoking scipy.

Validates that:
- ``UncertaintyResult`` dataclass exposes the documented attributes.
- ``compute_uncertainty`` returns standard errors keyed by every
  ``PARAM_NAMES`` entry.
- Residual variance equals ``Σ r² / (N - 5)``.
- Standard errors match ``√diag(Cov)`` for non-degenerate Jacobians.
- Correlation matrix diagonal is exactly 1.0 (numerical-noise guard
  documented in the source).
- Identifiability flag for ``m``:
  - ``"identified"`` for a well-conditioned synthetic.
  - ``"poorly_identified"`` when ``SE(m) / |m|`` exceeds 0.5 but no
    correlation exceeds 0.95.
  - ``"unidentifiable"`` when any off-diagonal ``|R_{m,i}|`` exceeds
    0.95.
- Singular ``JᵀJ`` falls back to ``pinv`` and logs a warning rather
  than raising (documented fail-soft contract).
- Negative-variance numerical artefacts on the diagonal are clamped
  to zero by ``np.maximum(diag(Cov), 0.0)`` before the sqrt — never
  yields ``nan`` SEs.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dynamat.models.calibration.fit.assessment.uncertainty import (
    UncertaintyResult,
    compute_uncertainty,
)
from dynamat.models.calibration.fit.core.jc_model import PARAM_NAMES


def _make_fit_result(jacobian, residuals, n_points, params=None):
    return SimpleNamespace(
        jacobian=np.asarray(jacobian, dtype=float),
        residuals=np.asarray(residuals, dtype=float),
        n_points=int(n_points),
        params=(params or {"A": 200.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}),
    )


# ============================================================================
# UncertaintyResult shape
# ============================================================================

class TestUncertaintyResultShape:

    def test_dataclass_exposes_documented_attributes(self):
        jac = np.eye(5)
        residuals = np.zeros(5)
        r = compute_uncertainty(_make_fit_result(jac, residuals, 5))
        assert isinstance(r, UncertaintyResult)
        for attr in ("standard_errors", "covariance_matrix",
                     "correlation_matrix", "residual_variance",
                     "identifiability_flags", "identifiability_flag_m"):
            assert hasattr(r, attr)


class TestPerParamIdentifiability:

    def test_flags_one_entry_per_param_and_m_alias(self):
        # identifiability_flags carries a flag per JC parameter; the legacy
        # _m field aliases the m entry.
        jac = np.eye(5)
        r = compute_uncertainty(_make_fit_result(jac, np.zeros(5), 100))
        assert set(r.identifiability_flags) == {"A", "B", "n", "C", "m"}
        assert r.identifiability_flag_m == r.identifiability_flags["m"]

    def test_model_aware_for_za_shaped_params(self):
        # A ZA-FCC fit (6 params, no "m"-vs-A/B/n/C distinction) keys the
        # flags by the model's parameter names, not the JC A/B/n/C/m set.
        za_params = {
            "C1": 300.0, "C2": 100.0, "C3": 1e-3,
            "C4": 1e-4, "C5": 50.0, "m": 0.5,
        }
        r = compute_uncertainty(
            _make_fit_result(np.eye(6), np.zeros(6), 100, params=za_params)
        )
        assert set(r.identifiability_flags) == set(za_params)
        assert set(r.standard_errors) == set(za_params)


# ============================================================================
# Standard errors + covariance
# ============================================================================

class TestStandardErrors:

    def test_dict_keyed_by_param_names(self):
        # Use a well-conditioned Jacobian (orthogonal columns).
        rng = np.random.default_rng(0)
        N = 100
        # Random orthonormal columns for J.
        J = rng.standard_normal(size=(N, 5))
        residuals = rng.standard_normal(size=N) * 0.01
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        assert set(r.standard_errors.keys()) == set(PARAM_NAMES)

    def test_se_matches_sqrt_diag_cov(self):
        rng = np.random.default_rng(1)
        N = 200
        J = rng.standard_normal(size=(N, 5))
        residuals = rng.standard_normal(size=N) * 0.05
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        for i, name in enumerate(PARAM_NAMES):
            expected = float(np.sqrt(r.covariance_matrix[i, i]))
            assert r.standard_errors[name] == pytest.approx(expected, rel=1e-9)

    def test_residual_variance_formula(self):
        # s² = Σ r² / (N - p) where p = 5.
        rng = np.random.default_rng(2)
        N = 50
        residuals = rng.standard_normal(size=N) * 0.1
        J = rng.standard_normal(size=(N, 5))
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        expected = float(np.sum(residuals ** 2) / (N - 5))
        assert r.residual_variance == pytest.approx(expected, rel=1e-9)


# ============================================================================
# Correlation matrix
# ============================================================================

class TestCorrelationMatrix:

    def test_diagonal_is_exactly_one(self):
        # Source forces diagonal to 1.0 to absorb small-SE numerical noise.
        rng = np.random.default_rng(3)
        N = 50
        J = rng.standard_normal(size=(N, 5))
        residuals = rng.standard_normal(size=N) * 0.05
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        diag = np.diag(r.correlation_matrix)
        np.testing.assert_array_equal(diag, np.ones(5))

    def test_shape_is_5x5(self):
        rng = np.random.default_rng(4)
        N = 50
        J = rng.standard_normal(size=(N, 5))
        residuals = np.zeros(N)
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        assert r.correlation_matrix.shape == (5, 5)

    def test_symmetric(self):
        rng = np.random.default_rng(5)
        N = 100
        J = rng.standard_normal(size=(N, 5))
        residuals = rng.standard_normal(size=N) * 0.05
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        np.testing.assert_allclose(
            r.correlation_matrix, r.correlation_matrix.T, rtol=1e-9,
        )


# ============================================================================
# Identifiability flag for m
# ============================================================================

class TestIdentifiabilityFlagM:

    def test_identified_for_well_conditioned(self):
        # Orthogonal J -> low off-diagonal correlation; small residuals
        # -> small SE.  Should flag as "identified".
        rng = np.random.default_rng(6)
        N = 200
        J = rng.standard_normal(size=(N, 5))
        # Orthogonalize columns to drive correlations toward zero.
        Q, _ = np.linalg.qr(J)
        # Scale to keep SEs reasonable relative to m=1.0.
        residuals = rng.standard_normal(size=N) * 0.001
        r = compute_uncertainty(
            _make_fit_result(Q, residuals, N,
                             params={"A": 200.0, "B": 100.0, "n": 0.3,
                                     "C": 0.014, "m": 1.0}),
        )
        assert r.identifiability_flag_m == "identified"

    def test_unidentifiable_when_m_correlated_above_0p95(self):
        # Construct J so column m (index 4) is ≈ column A (index 0).
        # Then JᵀJ has near-singular structure -> high correlation.
        rng = np.random.default_rng(7)
        N = 100
        J = rng.standard_normal(size=(N, 5))
        J[:, 4] = J[:, 0] + 1e-6 * rng.standard_normal(size=N)
        residuals = rng.standard_normal(size=N) * 0.1
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        # Pin: a correlation coefficient near ±1 means "unidentifiable".
        assert r.identifiability_flag_m == "unidentifiable"

    def test_poorly_identified_for_high_relative_se(self):
        # Orthogonal J -> low correlation; but large residuals + small
        # m drive SE(m) / |m| > 0.5 -> "poorly_identified".
        rng = np.random.default_rng(8)
        N = 50
        J = rng.standard_normal(size=(N, 5))
        Q, _ = np.linalg.qr(J)
        # Large residuals + tiny m -> high relative SE.
        residuals = rng.standard_normal(size=N) * 1.0
        r = compute_uncertainty(
            _make_fit_result(Q, residuals, N,
                             params={"A": 200.0, "B": 100.0, "n": 0.3,
                                     "C": 0.014, "m": 0.01}),
        )
        assert r.identifiability_flag_m == "poorly_identified"

    def test_m_equals_zero_yields_inf_relative_se(self):
        # When |m| < 1e-12 the source guards against div-by-zero by
        # using float("inf").  > 0.5 -> poorly_identified.  But if the
        # correlation also exceeds 0.95 we get unidentifiable first.
        rng = np.random.default_rng(9)
        N = 50
        J = rng.standard_normal(size=(N, 5))
        Q, _ = np.linalg.qr(J)
        residuals = rng.standard_normal(size=N) * 0.001
        r = compute_uncertainty(
            _make_fit_result(Q, residuals, N,
                             params={"A": 200.0, "B": 100.0, "n": 0.3,
                                     "C": 0.014, "m": 0.0}),
        )
        # |m| == 0 -> relative_se = inf -> poorly_identified.
        assert r.identifiability_flag_m == "poorly_identified"


# ============================================================================
# Singular J^T J fallback
# ============================================================================

class TestSingularFallback:

    def test_pinv_fallback_when_jtj_singular(self, caplog):
        # Two identical columns -> JᵀJ is exactly singular.
        import logging
        N = 50
        J = np.tile(np.linspace(1.0, 10.0, N).reshape(-1, 1), (1, 5))
        residuals = np.ones(N) * 0.01
        with caplog.at_level(logging.WARNING):
            r = compute_uncertainty(_make_fit_result(J, residuals, N))
        # Warning about pinv fallback was logged.
        assert any("singular" in rec.message.lower() for rec in caplog.records)
        # Function completed and returned a finite covariance.
        assert np.isfinite(r.covariance_matrix).all()
        assert isinstance(r, UncertaintyResult)


# ============================================================================
# Negative-variance clamp
# ============================================================================

class TestVarianceClamp:

    def test_negative_diag_clamped_to_zero_in_se(self):
        # Synthetic: build a Cov with a slightly-negative diagonal
        # (impossible analytically but possible from numerical noise);
        # source clamps via np.maximum(diag(Cov), 0.0) before sqrt.
        # Construct via residuals that produce an ill-conditioned setup.
        rng = np.random.default_rng(10)
        N = 30
        # Rank-deficient J: one column is exactly zero.
        J = rng.standard_normal(size=(N, 5))
        J[:, 0] = 0.0
        residuals = rng.standard_normal(size=N) * 0.1
        r = compute_uncertainty(_make_fit_result(J, residuals, N))
        # SE values are finite (no nan from sqrt(negative)).
        for name, se in r.standard_errors.items():
            assert np.isfinite(se), f"SE({name}) is not finite"
            assert se >= 0.0
