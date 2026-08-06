"""Unit tests for the forward-predictions sweep worker.

``ForwardPredictionsWorker`` is a :class:`QThread` that runs the Page 10
strain-rate sweep off the GUI thread.  It no longer owns a thread pool:
the rates are handed to :func:`constitutive_predict_multi` as a single
fused ODE system, so there is one solve rather than one per rate.

These tests drive :meth:`_sweep` synchronously.  They deliberately use
:class:`QCoreApplication` rather than pytest-qt's ``qtbot``/``qapp``
fixtures — those construct a :class:`QApplication`, which aborts in a
headless environment.  Nothing here needs a widget stack.

Validates that:
- The sweep returns one prediction per requested rate, keyed by ``int``
  rate, with each rate's own ``t_end = target_strain / rate``.
- ``progress`` tracks the *integration fraction* (a smooth ramp), not a
  count of finished rates, and still ends at ``(n, n)``.
- ``cancel()`` aborts *inside* the integration rather than between
  rates — the behaviour the old ``as_completed`` loop could not offer.
- An empty rate list is a no-op that still emits ``(0, 0)``.
- ``max_workers`` is accepted and ignored (compatibility knob).
- ``run()`` routes failures to ``finished_error`` rather than raising
  into the Qt event loop.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QCoreApplication  # noqa: E402

from dynamat.gui.widgets.analysis.strength_model_calibration.workers.forward_predictions_worker import (  # noqa: E402
    ForwardPredictionsWorker,
)
from dynamat.models.calibration.pinn.core.network import SeparableNetwork  # noqa: E402
from dynamat.models.calibration.pinn.forward.inputs import (  # noqa: E402
    MaterialProperties,
)

RATES = [100, 500, 1000, 2000, 5000]
TARGET_STRAIN = 0.2


@pytest.fixture(scope="module")
def qcore():
    """A bare QCoreApplication — enough for signals, no widgets."""
    app = QCoreApplication.instance() or QCoreApplication([])
    yield app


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
    return MaterialProperties(
        density=7900.0, specific_heat=500.0, melting_point=1700.0,
        T_room=293.0, beta=0.9, elastic_modulus=193000.0,
    )


def _worker(network, material, rates=RATES, **kw):
    return ForwardPredictionsWorker(
        network=network, material=material, rates=rates,
        target_strain=TARGET_STRAIN, T0=293.0, n_eval=kw.pop("n_eval", 200),
        device="cpu", **kw,
    )


class TestSweepResults:

    def test_one_prediction_per_rate_keyed_by_int(self, qcore, network,
                                                  material):
        results = _worker(network, material)._sweep()
        assert sorted(results) == sorted(RATES)
        assert all(isinstance(k, int) for k in results)

    def test_each_rate_keeps_its_own_span(self, qcore, network, material):
        results = _worker(network, material)._sweep()
        for rate, pred in results.items():
            assert pred.t_end == pytest.approx(TARGET_STRAIN / rate)
            assert pred.strain[-1] == pytest.approx(TARGET_STRAIN, rel=1e-6)
            assert np.allclose(pred.strain_rate, rate)

    def test_rates_share_one_fused_solve(self, qcore, network, material):
        """n_evaluations is the shared cost of the single fused solve."""
        results = _worker(network, material)._sweep()
        counts = {p.n_evaluations for p in results.values()}
        assert len(counts) == 1


class TestProgress:

    def test_ramps_smoothly_and_ends_complete(self, qcore, network,
                                              material):
        w = _worker(network, material)
        seen: list[tuple[int, int]] = []
        w.progress.connect(lambda c, t: seen.append((c, t)))
        w._sweep()

        assert seen[-1] == (len(RATES), len(RATES))
        counts = [c for c, _ in seen]
        assert counts == sorted(counts), "progress went backwards"
        assert all(0 <= c <= len(RATES) for c in counts)
        # A smooth fraction of one solve, not one tick per rate.
        assert len(seen) > len(RATES)

    def test_empty_sweep_emits_zero(self, qcore, network, material):
        w = _worker(network, material, rates=[])
        seen: list[tuple[int, int]] = []
        w.progress.connect(lambda c, t: seen.append((c, t)))
        assert w._sweep() == {}
        assert seen == [(0, 0)]


class TestCancellation:

    def test_cancel_aborts_mid_solve(self, qcore, network, material):
        """The pool this replaced could only stop *between* rates."""
        w = _worker(network, material)
        ticks: list[int] = []

        def watch(completed, _total):
            ticks.append(completed)
            if len(ticks) >= 3:
                w.cancel()

        w.progress.connect(watch)
        assert w._sweep() == {}
        # Stopped early — nowhere near the ~101 ticks of a full solve.
        assert len(ticks) < 20

    def test_cancel_before_start_yields_nothing(self, qcore, network,
                                                material):
        w = _worker(network, material)
        w.cancel()
        assert w._sweep() == {}


class TestCompatibility:

    def test_max_workers_is_accepted_and_ignored(self, qcore, network,
                                                 material):
        """The knob is a no-op now; call sites passing it must still work."""
        base = _worker(network, material)._sweep()
        with_knob = _worker(network, material, max_workers=8)._sweep()
        assert sorted(with_knob) == sorted(base)
        for rate in base:
            np.testing.assert_allclose(with_knob[rate].stress,
                                       base[rate].stress)

    def test_run_routes_failure_to_finished_error(self, qcore, network,
                                                  material, monkeypatch):
        w = _worker(network, material)
        monkeypatch.setattr(
            w, "_sweep",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        errors: list[str] = []
        w.finished_error.connect(errors.append)
        w.run()  # synchronous; must not raise
        assert errors and "boom" in errors[0]


class TestEnsembleSweep:
    """Multi-network (ensemble) aggregation contract."""

    @pytest.fixture
    def second_network(self):
        torch.manual_seed(9999)
        net = SeparableNetwork(branch_dims=(8, 8), coupling_dims=(8,),
                               activation="silu",
                               output_activation="softplus")
        net.set_normalization(eps_range=(0.0, 0.5),
                              edot_range=(1.0, 5000.0),
                              Tstar_range=(0.0, 0.5))
        return net.eval()

    def test_single_network_has_no_iqr(self, qcore, network, material):
        """A 1-element sweep preserves the single-network contract."""
        results = _worker([network], material)._sweep()
        assert all(p.stress_iqr is None for p in results.values())

    def test_median_and_iqr_across_networks(self, qcore, network,
                                            second_network, material):
        """The aggregate is the pointwise median of the per-net sweeps."""
        solo_a = _worker(network, material)._sweep()
        solo_b = _worker(second_network, material)._sweep()
        agg = _worker([network, second_network], material)._sweep()

        for rate in RATES:
            stacked = np.stack([solo_a[rate].stress, solo_b[rate].stress])
            np.testing.assert_allclose(
                agg[rate].stress, np.median(stacked, axis=0),
                rtol=1e-6,
            )
            assert agg[rate].stress_iqr is not None
            np.testing.assert_allclose(
                agg[rate].stress_iqr,
                np.percentile(stacked, 75, axis=0)
                - np.percentile(stacked, 25, axis=0),
                rtol=1e-6,
            )
            # Identical solver config -> shared strain axis.
            np.testing.assert_allclose(
                agg[rate].strain, solo_a[rate].strain,
            )

    def test_progress_total_scales_with_networks(self, qcore, network,
                                                 second_network, material):
        w = _worker([network, second_network], material)
        seen: list[tuple[int, int]] = []
        w.progress.connect(lambda c, t: seen.append((c, t)))
        w._sweep()
        assert seen[-1] == (2 * len(RATES), 2 * len(RATES))
        counts = [c for c, _ in seen]
        assert counts == sorted(counts), "progress went backwards"
