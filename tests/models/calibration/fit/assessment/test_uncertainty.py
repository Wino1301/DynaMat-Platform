"""Tests for dynamat.models.calibration.fit.assessment.uncertainty.

Jacobian-based uncertainty estimation for the JC least-squares fit.
Uses synthetic ``FitResult``-shaped stubs (SimpleNamespace) so the
math is exercised without invoking scipy.

Validates that:
- ``UncertaintyResult`` dataclass exposes the documented attributes.
- ``compute_uncertainty`` returns standard errors keyed by every
  ``PARAM_NAMES`` entry.
- Residual variance equals ``Σ r² / (N - 5)``.
- ``N`` is ``n_effective`` (in-window points) when the fit supplies it,
  falling back to ``n_points`` when it does not — masked points must
  not inflate the denominator and shrink every SE.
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


def _make_fit_result(jacobian, residuals, n_points, params=None, n_effective=0):
    return SimpleNamespace(
        jacobian=np.asarray(jacobian, dtype=float),
        residuals=np.asarray(residuals, dtype=float),
        n_points=int(n_points),
        # 0 means "not supplied" — compute_uncertainty then falls back to
        # n_points, which is what a pre-n_effective FitResult looks like.
        n_effective=int(n_effective),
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
# Degrees of freedom
# ============================================================================

class TestDegreesOfFreedom:
    """The denominator counts weighted observations, not array length.

    ``w_point`` is a binary loading-window mask, so out-of-window points
    have an identically-zero residual.  Dividing by the full array length
    adds nothing to the numerator while inflating the denominator, which
    deflates s² and shrinks every SE by the square root of the in-window
    fraction.
    """

    def _masked_case(self, n_in_window, n_masked):
        rng = np.random.default_rng(7)
        residuals = np.concatenate([
            rng.standard_normal(size=n_in_window) * 0.1,
            np.zeros(n_masked),                     # outside the window
        ])
        J = np.vstack([
            rng.standard_normal(size=(n_in_window, 5)),
            np.zeros((n_masked, 5)),                # zero weight -> zero row
        ])
        return residuals, J

    def test_masked_points_excluded_from_dof(self):
        residuals, J = self._masked_case(60, 40)
        r = compute_uncertainty(
            _make_fit_result(J, residuals, n_points=100, n_effective=60)
        )
        expected = float(np.sum(residuals ** 2) / (60 - 5))
        assert r.residual_variance == pytest.approx(expected, rel=1e-9)

    def test_falls_back_to_n_points_when_not_supplied(self):
        # A FitResult predating n_effective reports 0; the old behaviour
        # is preserved rather than dividing by max(0 - p, 1).
        residuals, J = self._masked_case(60, 40)
        r = compute_uncertainty(
            _make_fit_result(J, residuals, n_points=100, n_effective=0)
        )
        expected = float(np.sum(residuals ** 2) / (100 - 5))
        assert r.residual_variance == pytest.approx(expected, rel=1e-9)

    def test_counting_masked_points_would_shrink_every_se(self):
        # Pins the direction and size of the bug this replaced: with half
        # the campaign outside the window, the old denominator understated
        # every SE by ~sqrt(0.5).
        residuals, J = self._masked_case(50, 50)
        honest = compute_uncertainty(
            _make_fit_result(J, residuals, n_points=100, n_effective=50)
        )
        inflated = compute_uncertainty(
            _make_fit_result(J, residuals, n_points=100, n_effective=0)
        )
        for name in PARAM_NAMES:
            ratio = inflated.standard_errors[name] / honest.standard_errors[name]
            assert ratio == pytest.approx(np.sqrt((50 - 5) / (100 - 5)), rel=1e-6)
            assert ratio < 1.0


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


# ============================================================================
# Fixed parameters
# ============================================================================

def _make_fixed_fit_result(jacobian, residuals, n_points, fixed,
                           params=None, n_effective=0):
    """A FitResult stand-in carrying a fixed-parameter subset.

    The Jacobian must have one column per *free* parameter — that is
    what ``scipy.optimize.least_squares`` returns once the fixed entries
    are dropped from the optimised vector.
    """
    result = _make_fit_result(
        jacobian, residuals, n_points, params=params, n_effective=n_effective,
    )
    result.fixed_params = dict(fixed)
    return result


class TestFixedParameters:
    """A pinned parameter is not estimated, so it has no uncertainty.

    ``compute_uncertainty`` sizes everything by the FREE subset and pads
    the matrices back out, so callers keep indexing them positionally
    against the model's full parameter order.
    """

    def test_fixed_parameter_has_zero_standard_error(self):
        # 4 free columns: A, B, n, C — m is pinned.
        jac = np.eye(5)[:, :4]
        r = compute_uncertainty(
            _make_fixed_fit_result(jac, np.zeros(5), 5, {"m": 1.0}),
        )
        assert r.standard_errors["m"] == 0.0

    def test_fixed_parameter_is_flagged_fixed(self):
        jac = np.eye(5)[:, :4]
        r = compute_uncertainty(
            _make_fixed_fit_result(jac, np.zeros(5), 5, {"m": 1.0}),
        )
        assert r.identifiability_flags["m"] == "fixed"
        assert r.identifiability_flag_m == "fixed"

    def test_standard_errors_cover_every_parameter_in_order(self):
        jac = np.eye(5)[:, :4]
        r = compute_uncertainty(
            _make_fixed_fit_result(jac, np.zeros(5), 5, {"m": 1.0}),
        )
        assert list(r.standard_errors.keys()) == list(PARAM_NAMES)

    def test_matrices_stay_full_size_despite_a_narrow_jacobian(self):
        """Consumers index these positionally against param_names."""
        jac = np.eye(5)[:, :4]
        r = compute_uncertainty(
            _make_fixed_fit_result(jac, np.zeros(5), 5, {"m": 1.0}),
        )
        assert r.covariance_matrix.shape == (5, 5)
        assert r.correlation_matrix.shape == (5, 5)

    def test_fixed_row_and_column_are_zero_with_unit_correlation(self):
        jac = np.eye(5)[:, :4]
        r = compute_uncertainty(
            _make_fixed_fit_result(jac, np.zeros(5), 5, {"m": 1.0}),
        )
        m_idx = list(PARAM_NAMES).index("m")
        assert np.allclose(r.covariance_matrix[m_idx, :], 0.0)
        assert np.allclose(r.covariance_matrix[:, m_idx], 0.0)
        # A constant correlates perfectly with itself, not at all with
        # anything else.
        assert r.correlation_matrix[m_idx, m_idx] == pytest.approx(1.0)
        off = [j for j in range(5) if j != m_idx]
        assert np.allclose(r.correlation_matrix[m_idx, off], 0.0)

    def test_degrees_of_freedom_count_free_parameters_only(self):
        """s2 = sum(r^2) / (N - p_free), not (N - p_all).

        This is the reason a fix must drop the parameter from the
        optimised vector rather than pin its bounds: an overcounted p
        inflates s2 and therefore every OTHER parameter's SE.
        """
        n = 100
        jac = np.zeros((n, 4))
        jac[:, 0] = 1.0
        jac[:, 1] = np.linspace(0.0, 1.0, n)
        jac[:, 2] = np.linspace(1.0, 2.0, n)
        jac[:, 3] = np.linspace(-1.0, 1.0, n)
        residuals = np.full(n, 0.5)

        r = compute_uncertainty(
            _make_fixed_fit_result(jac, residuals, n, {"m": 1.0}),
        )

        expected = float(np.sum(residuals ** 2) / (n - 4))
        assert r.residual_variance == pytest.approx(expected)
        # The all-free denominator would have been n - 5.
        assert r.residual_variance != pytest.approx(
            float(np.sum(residuals ** 2) / (n - 5))
        )

    def test_two_fixed_parameters(self):
        jac = np.eye(5)[:, :3]
        r = compute_uncertainty(
            _make_fixed_fit_result(jac, np.zeros(5), 5, {"C": 0.02, "m": 1.0}),
        )
        assert r.standard_errors["C"] == 0.0
        assert r.standard_errors["m"] == 0.0
        assert r.identifiability_flags["C"] == "fixed"
        assert r.identifiability_flags["m"] == "fixed"
        assert r.covariance_matrix.shape == (5, 5)

    def test_absent_fixed_params_attribute_is_treated_as_none_fixed(self):
        """Pre-existing FitResult objects predate the attribute."""
        jac = np.eye(5)
        result = _make_fit_result(jac, np.zeros(5), 5)
        assert not hasattr(result, "fixed_params")

        r = compute_uncertainty(result)

        assert r.covariance_matrix.shape == (5, 5)
        assert "fixed" not in set(r.identifiability_flags.values())
