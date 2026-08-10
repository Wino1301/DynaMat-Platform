"""Tests for the fused multi-rate ODE solve.

:func:`constitutive_predict_multi` integrates a whole strain-rate sweep
as one stacked ODE system over a normalised time
:math:`\\tau \\in [0, 1]`, so each right-hand-side evaluation issues a
single batched NN query instead of one query per rate.  At this network
size a batched query costs about what one point costs, so the sweep's
NN cost collapses to roughly that of a single rate — measured 6.7x on
an 8-rate sweep.

Unlike the dense-output batching in
:mod:`test_batched_reconstruction`, this one *is* allowed to move the
numbers: RK45 now picks one step size for the stacked state.  In
practice it moves them toward the truth (the fused trajectory sits
closer to a tight-tolerance reference than the per-rate one does,
because the shared error norm is marginally more conservative), so
these tests assert agreement at a tolerance well inside anything
physically meaningful rather than bit-equality.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scipy.integrate import solve_ivp  # noqa: E402

from dynamat.models.calibration.pinn.core.network import SeparableNetwork  # noqa: E402
from dynamat.models.calibration.pinn.forward import solver as sv  # noqa: E402
from dynamat.models.calibration.pinn.forward.inputs import (  # noqa: E402
    MaterialProperties,
)
from dynamat.models.calibration.pinn.forward.solver import (  # noqa: E402
    constitutive_predict,
    constitutive_predict_multi,
)

RATES = [100.0, 500.0, 1000.0, 2000.0, 5000.0]
TARGET_STRAIN = 0.2


@pytest.fixture
def network():
    torch.manual_seed(1234)
    net = SeparableNetwork(branch_dims=(8, 8), coupling_dims=(8,),
                           activation="silu", output_activation="softplus")
    net.set_normalization(eps_range=(0.0, 0.5), edot_range=(1.0, 5000.0),
                          Tstar_range=(0.0, 0.5))
    return net.eval()


@pytest.fixture
def material():
    """SS316-like, but with the thermal coupling amplified.

    A randomly-initialised network predicts stresses ~1e3 x below a
    trained one, which would leave ``T*`` at ~3e-5 and make the
    thermal coupling — the only nonlinear part of the system, and so
    the only part sensitive to the step sequence — untested.  Dropping
    ``specific_heat`` puts ``T*`` back in the 0.02-0.05 band a real
    SS316 solve reaches.
    """
    return MaterialProperties(
        density=7900.0, specific_heat=0.5, melting_point=1700.0,
        T_room=293.0, beta=0.9, elastic_modulus=193000.0,
    )


def _spans(rates=RATES, target=TARGET_STRAIN):
    return [(0.0, target / r) for r in rates]


class TestAgreesWithPerRateSolves:
    """The fused sweep must reproduce the per-rate solver."""

    def test_matches_rate_by_rate(self, network, material):
        serial = [
            constitutive_predict(network, r, material, s, n_eval=500,
                                 device="cpu")
            for r, s in zip(RATES, _spans())
        ]
        fused = constitutive_predict_multi(
            network, RATES, material, _spans(), n_eval=500, device="cpu",
        )
        assert len(fused) == len(RATES)

        for a, b in zip(serial, fused):
            # Strain is exactly integrable (dε/dt is constant), so it
            # must agree to machine precision regardless of stepping.
            np.testing.assert_allclose(a.strain, b.strain, rtol=1e-12)
            np.testing.assert_allclose(a.time, b.time, rtol=1e-12,
                                       atol=1e-15)
            np.testing.assert_allclose(a.strain_rate, b.strain_rate)
            # T* carries all of the step-sequence sensitivity.  Judge it
            # against the trajectory's own scale, not pointwise: T*
            # starts at zero, so a pointwise rtol is testing the ratio
            # of two near-zeros over the first few samples rather than
            # anything about the solve.
            scale = max(float(np.abs(a.T_star).max()), 1e-12)
            assert np.abs(a.T_star - b.T_star).max() <= 1e-4 * scale
            np.testing.assert_allclose(a.stress, b.stress,
                                       rtol=1e-5, atol=1e-6)

    def test_results_come_back_in_input_order(self, network, material):
        shuffled = [2000.0, 100.0, 5000.0, 500.0]
        fused = constitutive_predict_multi(
            network, shuffled, material, _spans(shuffled), n_eval=200,
            device="cpu",
        )
        for rate, res in zip(shuffled, fused):
            assert res.strain_rate[0] == pytest.approx(rate)
            assert res.t_end == pytest.approx(TARGET_STRAIN / rate)

    def test_each_rate_keeps_its_own_uniform_time_grid(self, network, material):
        """The tau -> t map is affine, so uniform tau is uniform t."""
        fused = constitutive_predict_multi(
            network, RATES, material, _spans(), n_eval=200, device="cpu",
        )
        for rate, res in zip(RATES, fused):
            dt = np.diff(res.time)
            assert np.allclose(dt, dt[0], rtol=1e-10)
            assert res.time[0] == pytest.approx(0.0)
            assert res.time[-1] == pytest.approx(TARGET_STRAIN / rate)


class TestAccuracy:
    """Fusing must not degrade the answer — measurably, it improves it."""

    def test_no_worse_than_per_rate_against_a_tight_reference(
        self, network, material,
    ):
        rate = 1000.0
        span = (0.0, TARGET_STRAIN / rate)

        MPa_to_Pa = sv._resolve_mpa_to_pa(None)
        DT = material.melting_point - material.T_room
        therm = (material.beta * MPa_to_Pa
                 / (material.density * material.specific_heat * DT))

        def rhs(t, y):
            eps, Ts = y[0], min(max(y[1], 0.0), 1.0 - 1e-7)
            sig = sv._query_nn_no_grad(network, max(eps, 1e-10), rate, Ts,
                                       "cpu")
            sig = min(material.elastic_modulus * max(eps, 0.0), sig)
            return [rate, therm * sig * rate]

        # Reference tolerances are set by what this test measures, not by
        # "as tight as possible".  The assertion compares two errors of
        # order 1e-7 (serial) and 1e-8 (fused); the reference only has to
        # be negligible against those.  Measured 2026-08-10, this
        # reference sits within 1.1e-11 of an rtol=1e-12,
        # max_step=span/20000 one -- four orders below the smaller of the
        # two errors, and the err_fused/err_serial ratio the assertion
        # actually reads is identical (0.100) either way.  The tighter
        # reference cost 34.6 s against 3.5 s here, for no change in
        # verdict, and made this the slowest file in the suite.
        ref = solve_ivp(rhs, span, [0.0, 0.0], method="RK45",
                        rtol=1e-10, atol=1e-13, dense_output=True,
                        max_step=(span[1] - span[0]) / 2000.0)
        t_eval = np.linspace(*span, 500)
        T_ref = ref.sol(t_eval)[1]

        serial = constitutive_predict(network, rate, material, span,
                                      n_eval=500, device="cpu")
        fused = constitutive_predict_multi(
            network, RATES, material, _spans(), n_eval=500, device="cpu",
        )[RATES.index(rate)]

        err_serial = np.abs(serial.T_star - T_ref).max()
        err_fused = np.abs(fused.T_star - T_ref).max()
        assert err_fused <= err_serial * 1.5, (
            f"fusing degraded accuracy: {err_fused:.3e} vs {err_serial:.3e}"
        )

    def test_step_floor_is_preserved_under_normalisation(
        self, network, material,
    ):
        """max_step=1e-3 in tau is span/1000 in each rate's own time.

        Both solvers should therefore sit at the same ~6002-evaluation
        floor (1000 steps x 6 RK45 stages + 2), give or take the odd
        step where error control bites.
        """
        serial = constitutive_predict(network, 1000.0, material,
                                      (0.0, TARGET_STRAIN / 1000.0),
                                      n_eval=200, device="cpu")
        fused = constitutive_predict_multi(
            network, RATES, material, _spans(), n_eval=200, device="cpu",
        )
        assert fused[0].n_evaluations == pytest.approx(
            serial.n_evaluations, rel=0.05,
        )
        # Shared across the sweep — it is the cost of the whole solve.
        assert len({f.n_evaluations for f in fused}) == 1


class TestBatchingActuallyHappens:
    """Guard the property the whole function exists for."""

    def test_one_query_per_step_not_one_per_rate(self, network, material):
        calls = {"n": 0, "widths": set()}
        orig = sv._query_nn_batch

        def counting(net, eps, edot, Tstar, device):
            calls["n"] += 1
            calls["widths"].add(np.atleast_1d(eps).size)
            return orig(net, eps, edot, Tstar, device)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sv, "_query_nn_batch", counting)
            fused = constitutive_predict_multi(
                network, RATES, material, _spans(), n_eval=200,
                device="cpu",
            )

        n_rhs = fused[0].n_evaluations
        # One query per RHS evaluation + one for the reconstruction,
        # against len(RATES) * n_rhs for the per-rate loop.
        assert calls["n"] == n_rhs + 1
        # Every RHS query covers all rates at once.
        assert len(RATES) in calls["widths"]


class TestDegenerateAndInvalidInputs:

    def test_empty_sweep(self, network, material):
        assert constitutive_predict_multi(
            network, [], material, [], device="cpu",
        ) == []

    def test_single_rate_delegates_and_is_bit_identical(
        self, network, material,
    ):
        span = (0.0, TARGET_STRAIN / 1000.0)
        one = constitutive_predict_multi(
            network, [1000.0], material, [span], n_eval=200, device="cpu",
        )
        ref = constitutive_predict(network, 1000.0, material, span,
                                   n_eval=200, device="cpu")
        assert len(one) == 1
        np.testing.assert_array_equal(one[0].stress, ref.stress)
        np.testing.assert_array_equal(one[0].T_star, ref.T_star)

    def test_length_mismatch_raises(self, network, material):
        with pytest.raises(ValueError, match="same length"):
            constitutive_predict_multi(
                network, RATES, material, _spans()[:2], device="cpu",
            )

    @pytest.mark.parametrize("span", [(0.0, 0.0), (1e-4, 1e-5)])
    def test_non_positive_span_raises(self, network, material, span):
        with pytest.raises(ValueError, match="t_end > t_start"):
            constitutive_predict_multi(
                network, [1000.0, 2000.0], material,
                [(0.0, 2e-4), span], device="cpu",
            )

    def test_no_cap_when_modulus_is_none(self, network, material):
        import dataclasses
        mat = dataclasses.replace(material, elastic_modulus=None)
        fused = constitutive_predict_multi(
            network, RATES, mat, _spans(), n_eval=100, device="cpu",
        )
        assert all(np.all(np.isfinite(f.stress)) for f in fused)

    def test_elastic_cap_applied_per_rate(self, network, material):
        fused = constitutive_predict_multi(
            network, RATES, material, _spans(), n_eval=200, device="cpu",
        )
        for res in fused:
            limit = material.elastic_modulus * np.maximum(res.strain, 0.0)
            assert np.all(res.stress <= limit + 1e-6)


class TestCallableProfiles:
    """Callables see their own rate's time, never tau."""

    def test_callable_profile_receives_unnormalised_time(
        self, network, material,
    ):
        seen: list[float] = []

        def ramp(t):
            seen.append(t)
            return 1000.0

        span = (0.0, TARGET_STRAIN / 1000.0)
        constitutive_predict_multi(
            network, [ramp, 2000.0], material, [span, (0.0, 1e-4)],
            n_eval=100, device="cpu",
        )
        assert seen, "profile callable was never invoked"
        assert max(seen) <= span[1] * (1.0 + 1e-9)
        # tau would top out at 1.0; this rate's own time tops out at 2e-4.
        assert max(seen) < 1.0

    def test_mixed_scalar_and_callable(self, network, material):
        fused = constitutive_predict_multi(
            network, [lambda t: 1000.0, 2000.0], material,
            [(0.0, 2e-4), (0.0, 1e-4)], n_eval=100, device="cpu",
        )
        assert len(fused) == 2
        assert np.allclose(fused[0].strain_rate, 1000.0)
        assert np.allclose(fused[1].strain_rate, 2000.0)


class TestProgressCallback:

    def test_reports_monotonically_and_is_throttled(self, network, material):
        seen: list[float] = []
        fused = constitutive_predict_multi(
            network, RATES, material, _spans(), n_eval=100, device="cpu",
            progress_cb=seen.append,
        )
        assert seen
        assert seen == sorted(seen), "progress went backwards"
        assert all(0.0 <= t <= 1.0 for t in seen)
        # Throttled to whole percents, not one call per RHS evaluation.
        assert len(seen) <= 101
        assert len(seen) < fused[0].n_evaluations

    def test_raising_from_the_callback_aborts_the_solve(
        self, network, material,
    ):
        class Stop(Exception):
            pass

        def stop_at_half(tau):
            if tau >= 0.5:
                raise Stop

        with pytest.raises(Stop):
            constitutive_predict_multi(
                network, RATES, material, _spans(), n_eval=100,
                device="cpu", progress_cb=stop_at_half,
            )


class TestNonConvergenceFallsBackPerRate:

    def test_failed_fused_solve_falls_back(self, network, material,
                                           monkeypatch, caplog):
        """A non-zero solver status must not lose every rate."""
        real_solve_ivp = sv.solve_ivp
        state = {"first": True}

        def flaky(*args, **kwargs):
            sol = real_solve_ivp(*args, **kwargs)
            if state["first"]:
                state["first"] = False
                sol.status = -1
                sol.message = "synthetic failure"
            return sol

        monkeypatch.setattr(sv, "solve_ivp", flaky)
        with caplog.at_level("WARNING"):
            fused = constitutive_predict_multi(
                network, RATES, material, _spans(), n_eval=100,
                device="cpu",
            )

        assert len(fused) == len(RATES)
        assert all(np.all(np.isfinite(f.stress)) for f in fused)
        assert "falling back to per-rate" in caplog.text
