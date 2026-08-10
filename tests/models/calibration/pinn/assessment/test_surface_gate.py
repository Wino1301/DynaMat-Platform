"""Tests for models.calibration.pinn.assessment.surface_gate.

The gate is the seed-screening criterion for multi-seed campaigns:
its verdict decides whether a run may enter an ensemble, so each
criterion is pinned against a network *constructed* to fail exactly
that criterion and no other.  Networks are real
:class:`SeparableNetwork` instances with affine branch stubs (the
:mod:`test_run_battery` idiom) so every surface is an exact analytic
function and each verdict has one unambiguous cause.

The two coupling guards (2026-08-11) matter most here: δ
out-carrying the separable backbone, and δ curving against
``ln(ε̇)``, both leave the surface monotone with a live rate
spread — so they are invisible to every earlier criterion, and
their tests deliberately assert that the *other* criteria still
pass while the gate refuses.

Also pins the DQV threading contract:

- :meth:`ModelAssessor.assess` folds the ``surface_`` keys into
  the summary on a decomposable network and *omits* them (without
  raising) on a surrogate the gate cannot decompose.
- The writer-side maps (``_derive_dqv_metrics`` /
  ``_PER_SEED_DQV_METRIC_MAP``) and the read-side maps
  (``_BROWSE_METRIC_MAP``, the loader's ``_read_dqv_metrics``) agree
  on every ``dyn:Surface*Metric`` URI, so a value written by one
  end is always readable by the other.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from dynamat.models.calibration.pinn.assessment.surface_gate import (  # noqa: E402
    SurfaceGateResult,
    evaluate_surface_gate,
)
from dynamat.models.calibration.pinn.core.network import (  # noqa: E402
    SeparableNetwork,
)

EPS_RANGE = (0.0, 0.5)
RATE_RANGE = (100.0, 4000.0)
TSTAR_RANGE = (0.0, 1.0)

#: The ten keys every gate result carries.
_GATE_KEYS = (
    "rate_inversions", "max_inversion_depth_mpa", "rate_spread_frac",
    "f_eps_monotone", "f_temp_ratio", "delta_swing_mpa",
    "delta_dominance", "delta_nonlinearity", "delta_rate_order",
    "gate_passed",
)


class _Affine(nn.Module):
    """``x -> intercept + slope * x`` on the normalized scalar input."""

    def __init__(self, intercept: float, slope: float):
        super().__init__()
        self.intercept = float(intercept)
        self.slope = float(slope)

    def forward(self, x):
        return self.intercept + self.slope * x


class _RateCoupling(nn.Module):
    """``(eps, rate, T*) -> intercept + slope * rate_norm`` coupling stub.

    Linear in the *normalised log* rate, which is exactly the shape
    the nonlinearity guard treats as clean — so this stub drives
    dominance without contaminating the nonlinearity reading.
    """

    def __init__(self, intercept: float, slope: float):
        super().__init__()
        self.intercept = float(intercept)
        self.slope = float(slope)

    def forward(self, x):
        return self.intercept + self.slope * x[..., 1:2]


class _CurvedCoupling(nn.Module):
    """``-> amp * rate_norm**2`` — monotone in rate but *not* linear.

    Isolates the nonlinearity guard: the quadratic still rises with
    rate (no inversions, live spread) while deviating from any
    straight line in ``ln(edot)`` by ``amp/8`` at the mid point.
    """

    def __init__(self, amp: float):
        super().__init__()
        self.amp = float(amp)

    def forward(self, x):
        return self.amp * x[..., 1:2] ** 2


def _network(
    *,
    f_eps=(1.0, 3.0),
    f_rate=(1.0, 0.5),
    f_temp=(1.0, -0.2),
    coupling=None,
) -> SeparableNetwork:
    """A network whose components are exact affine functions.

    The defaults describe a *clean* surface: hardening carried by a
    rising ``f_eps``, a live monotone ``f_rate``, and a softening
    ``f_temp``.  Each failure-mode test overrides exactly one branch.
    """
    net = SeparableNetwork(
        branch_dims=(2,), coupling_dims=None, activation="tanh",
    )
    net.set_normalization(EPS_RANGE, RATE_RANGE, TSTAR_RANGE)
    net.branch_eps = _Affine(*f_eps)
    net.branch_edot = _Affine(*f_rate)
    net.branch_Tstar = _Affine(*f_temp)
    net.coupling = coupling
    net.eval()
    return net


def _test_stub(rate: float, n: int = 30, windowed: bool = True):
    """One trace: strain ramp, constant rate, T* rising with strain."""
    return type("_T", (), {
        "strain": np.linspace(0.005, 0.4, n),
        "strain_rate": np.full(n, rate),
        "T_star": np.linspace(0.0, 0.08, n),
        "w_point": np.ones(n) if windowed else np.zeros(n),
    })()


def _dataset(*tests):
    """Rate span 1000-4000 /s unless the caller passes its own tests."""
    if not tests:
        tests = (_test_stub(1000.0), _test_stub(4000.0))
    return type("_DS", (), {"tests": list(tests), "elastic_modulus": None})()


# ============================================================================
# Verdicts — one constructed failure per gated criterion
# ============================================================================

class TestCleanSurfacePasses:

    @pytest.fixture(scope="class")
    def result(self) -> SurfaceGateResult:
        return evaluate_surface_gate(_network(), _dataset())

    def test_gate_passes(self, result):
        assert result["gate_passed"] == 1.0

    def test_no_inversions_and_zero_depth(self, result):
        assert result["rate_inversions"] == 0.0
        assert result["max_inversion_depth_mpa"] == 0.0

    def test_rate_spread_is_live(self, result):
        assert result["rate_spread_frac"] >= 0.02

    def test_branch_criteria(self, result):
        assert result["f_eps_monotone"] == 1.0
        assert result["f_temp_ratio"] <= 1.0

    def test_all_keys_are_floats(self, result):
        assert set(result) == set(_GATE_KEYS)
        assert all(isinstance(result[k], float) for k in _GATE_KEYS)


class TestFailureModes:

    def test_rate_inversion_fails_with_count_and_depth(self):
        """A falling f_rate is the classic inverted surface."""
        result = evaluate_surface_gate(
            _network(f_rate=(1.0, -0.5)), _dataset(),
        )
        assert result["gate_passed"] == 0.0
        assert result["rate_inversions"] > 0
        assert result["max_inversion_depth_mpa"] > 0.0

    def test_rate_flat_degenerate_fails_via_spread(self):
        """Trivially monotone is not clean — the run-025/035 mode.

        A dead rate branch has zero inversions, so only the spread
        criterion rejects it; this is the probe rationale the gate
        inherits from the trainer's latch.
        """
        result = evaluate_surface_gate(
            _network(f_rate=(1.0, 0.0)), _dataset(),
        )
        assert result["rate_inversions"] == 0.0
        assert result["rate_spread_frac"] < 0.02
        assert result["gate_passed"] == 0.0

    def test_rising_f_temp_fails_via_ratio(self):
        """T*-leakage: the thermal branch must not carry hardening."""
        result = evaluate_surface_gate(
            _network(f_temp=(1.0, 2.0)), _dataset(),
        )
        assert result["f_temp_ratio"] > 1.0
        assert result["gate_passed"] == 0.0

    def test_delta_swing_reported_but_never_gated(self):
        """Swing is magnitude-only: a modest coupling still passes.

        The gated coupling criteria are its *role* (dominance) and its
        *shape* (nonlinearity), not how far it travels.
        """
        result = evaluate_surface_gate(
            _network(coupling=_RateCoupling(0.0, 2.0)), _dataset(),
        )
        assert result["delta_swing_mpa"] > 0.0
        assert result["gate_passed"] == 1.0

    def test_delta_that_out_carries_the_backbone_fails(self):
        """Guard A — delta must stay a correction (SS316 run 005).

        A coupling far larger than the separable backbone still rises
        with rate, so the surface is monotone with a live spread and
        every pre-2026-08-11 criterion passes; only dominance
        objects.
        """
        result = evaluate_surface_gate(
            _network(coupling=_RateCoupling(500.0, 500.0)), _dataset(),
        )
        assert result["delta_dominance"] > 1.0
        assert result["rate_inversions"] == 0.0
        assert result["rate_spread_frac"] >= 0.02
        assert result["gate_passed"] == 0.0

    def test_curved_delta_fails_while_staying_monotone(self):
        """Guard B — delta must be smooth in ln(rate).

        The quadratic coupling never inverts the surface, so this is
        the failure mode the monotonicity criterion cannot see.
        """
        # Amplitude under the backbone median keeps dominance inside
        # its gate, so this test fails on ONE axis.  The dataset spans
        # the full normalisation range (a curve only looks curved over
        # a wide enough span: the quadratic's departure from its
        # best-fit line goes as ``amp * span**2 / 8``, and the default
        # 1000-4000 /s stub covers too little of the log-rate axis to
        # register).
        result = evaluate_surface_gate(
            _network(coupling=_CurvedCoupling(2.0)),
            _dataset(_test_stub(100.0), _test_stub(4000.0)),
        )
        assert result["delta_nonlinearity"] > 0.03
        assert result["rate_inversions"] == 0.0
        assert result["delta_dominance"] <= 1.0
        assert result["gate_passed"] == 0.0

    def test_delta_that_corrects_less_at_higher_rate_fails(self):
        """Guard C — a higher rate must correct MORE (SS316 run 007).

        The coupling shrinks as the rate rises, so the per-rate delta
        curves cross.  Stress stays monotone throughout because the
        separable backbone carries the rate response — which is why
        the inversion criterion, and every other one, passes here.
        """
        # The fall must stay smaller than the backbone's own rise
        # across the sweep, or sigma inverts and the test would be
        # failing on two axes instead of isolating this one.
        result = evaluate_surface_gate(
            _network(coupling=_RateCoupling(0.8, -0.5)), _dataset(),
        )
        assert result["delta_rate_order"] > 0.003
        assert result["rate_inversions"] == 0.0
        assert result["delta_dominance"] <= 1.0
        assert result["delta_nonlinearity"] <= 0.03
        assert result["gate_passed"] == 0.0

    def test_ordering_is_judged_on_magnitude_not_sign(self):
        """A negative delta growing MORE negative is correcting harder.

        Signed monotonicity would read this as a violation; the
        criterion is |delta|, so it passes.
        """
        result = evaluate_surface_gate(
            _network(coupling=_RateCoupling(-0.2, -0.3)), _dataset(),
        )
        assert result["delta_rate_order"] == 0.0

    def test_pure_separable_network_scores_zero_on_every_guard(self):
        """No coupling means the backbone carries everything."""
        result = evaluate_surface_gate(_network(), _dataset())
        assert result["delta_dominance"] == 0.0
        assert result["delta_nonlinearity"] == 0.0
        assert result["delta_rate_order"] == 0.0
        assert result["gate_passed"] == 1.0

    def test_no_windowed_data_raises(self):
        with pytest.raises(ValueError, match="windowed"):
            evaluate_surface_gate(
                _network(),
                _dataset(
                    _test_stub(1000.0, windowed=False),
                    _test_stub(4000.0, windowed=False),
                ),
            )


# ============================================================================
# ModelAssessor folding
# ============================================================================

class TestAssessorFolding:

    def _calib_test(self, rate: float, test_id: str):
        from dynamat.ontology.query.calibration_experiment_loader import (
            TestData,
        )
        n = 30
        return TestData(
            test_uri=f"u/{test_id}", specimen_uri=f"u/s/{test_id}",
            test_id=test_id, specimen_id=f"S-{test_id}",
            time=np.linspace(0.0, 1e-4, n),
            stress=np.linspace(100.0, 600.0, n),
            strain=np.linspace(0.005, 0.4, n),
            strain_rate=np.full(n, rate),
            T_star=np.linspace(0.0, 0.08, n),
            w_point=np.ones(n),
            loading_start=0, loading_end=n,
            assessment_start=0, assessment_end=n,
            w_test=1.0,
        )

    def test_summary_carries_all_surface_keys(self, tmp_path):
        from dynamat.models.calibration.pinn.assessment import ModelAssessor
        net = _network()
        dataset = type("_DS", (), {
            "tests": [
                self._calib_test(1000.0, "T1"),
                self._calib_test(4000.0, "T2"),
            ],
            "elastic_modulus": None,
        })()
        result = ModelAssessor(net, net, dataset, tmp_path).assess()
        for key in _GATE_KEYS:
            assert f"surface_{key}" in result["summary"], key
        assert result["summary"]["surface_gate_passed"] == 1.0

    def test_undecomposable_network_omits_keys_without_raising(self, tmp_path):
        """A surrogate the gate cannot decompose = gate unknown, not failed."""
        from dynamat.models.calibration.pinn.assessment import ModelAssessor

        class _Opaque:
            def eval(self):
                return self

            def __call__(self, eps, edot, Tstar):
                return torch.full_like(eps, 500.0)

        dataset = type("_DS", (), {
            "tests": [self._calib_test(2000.0, "T1")],
            "elastic_modulus": None,
        })()
        result = ModelAssessor(_Opaque(), _Opaque(), dataset, tmp_path).assess()
        assert not any(k.startswith("surface_") for k in result["summary"])


# ============================================================================
# DQV threading — writer and reader maps agree on the seven URIs
# ============================================================================

_SURFACE_URIS = (
    "dyn:SurfaceRateInversionMetric",
    "dyn:SurfaceInversionDepthMetric",
    "dyn:SurfaceRateSpreadMetric",
    "dyn:SurfaceFEpsMonotoneMetric",
    "dyn:SurfaceFTempDirectionMetric",
    "dyn:SurfaceDeltaSwingMetric",
    "dyn:SurfaceDeltaDominanceMetric",
    "dyn:SurfaceDeltaNonlinearityMetric",
    "dyn:SurfaceDeltaRateOrderMetric",
    "dyn:SurfaceGateMetric",
)


class TestDqvThreading:

    def test_wizard_writer_emits_every_surface_metric(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
            _derive_dqv_metrics,
        )
        summary = {
            "surface_rate_inversions": 0.0,
            "surface_max_inversion_depth_mpa": 0.0,
            "surface_rate_spread_frac": 0.11,
            "surface_f_eps_monotone": 1.0,
            "surface_f_temp_ratio": 0.98,
            "surface_delta_swing_mpa": 3.2,
            "surface_delta_dominance": 0.14,
            "surface_delta_nonlinearity": 0.001,
            "surface_delta_rate_order": 0.0005,
            "surface_gate_passed": 1.0,
        }
        uris = {m["metric_uri"] for m in _derive_dqv_metrics(summary)}
        assert set(_SURFACE_URIS) <= uris

    def test_wizard_writer_skips_absent_gate(self):
        """A pre-gate summary emits no surface measurement at all."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
            _derive_dqv_metrics,
        )
        uris = {m["metric_uri"] for m in _derive_dqv_metrics({"RMSE_median": 50.0})}
        assert not (set(_SURFACE_URIS) & uris)

    def test_ensemble_runner_map_matches_wizard_map(self):
        from dynamat.models.calibration.pinn.ensemble.runner import (
            _PER_SEED_DQV_METRIC_MAP,
        )
        assert set(_SURFACE_URIS) <= {u for _k, u in _PER_SEED_DQV_METRIC_MAP}

    def test_browse_map_reads_every_written_uri(self):
        """Round-trip contract: written URIs are readable by local name."""
        from dynamat.ontology.query.calibration_browse_queries import (
            _BROWSE_METRIC_MAP,
        )
        for uri in _SURFACE_URIS:
            assert uri.split(":", 1)[1] in _BROWSE_METRIC_MAP, uri

    def test_graph_round_trip_yields_surface_gate(self):
        """A card measurement written 1.0 reads back as surface_gate."""
        from rdflib import BNode, Graph, Literal, Namespace, URIRef

        from dynamat.ontology.query.calibration_browse_queries import (
            _read_dqv_metrics,
        )
        DQV = Namespace("http://www.w3.org/ns/dqv#")
        DYN = Namespace("https://dynamat.utep.edu/ontology#")
        g = Graph()
        card = URIRef(DYN["JCPINN_SS316_001_CalibCard"])
        meas = BNode()
        g.add((card, DQV.hasQualityMeasurement, meas))
        g.add((meas, DQV.isMeasurementOf, DYN.SurfaceGateMetric))
        g.add((meas, DQV.value, Literal(1.0)))
        assert _read_dqv_metrics(g, card).get("surface_gate") == 1.0
