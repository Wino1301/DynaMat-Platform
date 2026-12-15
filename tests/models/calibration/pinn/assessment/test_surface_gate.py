"""Tests for models.calibration.pinn.assessment.surface_gate.

The gate is the seed-screening criterion for multi-seed campaigns:
its verdict decides whether a run may enter an ensemble, so each
criterion is pinned against a network *constructed* to fail exactly
that criterion and no other.  Networks are real
:class:`SeparableNetwork` instances with affine branch stubs (the
:mod:`test_run_battery` idiom) so every surface is an exact analytic
function and each verdict has one unambiguous cause.

The decomposition criteria (2026-08-11) matter most here — δ
out-carrying the separable backbone, δ curving against ``ln(ε̇)``,
δ correcting *less* at higher rate, and the backbone failing to
carry the rate response or the hardening.  All five leave the
surface monotone with a live rate spread, so they are invisible to
every criterion that reads σ (which is ``backbone + δ`` together),
and their tests deliberately assert that the *other* criteria
still pass while the gate refuses.

The shape criteria added later the same day, after the operator
reviewed all 18 runs a 174-run campaign had passed and rejected 6 of
them, follow the same rule and are harder to isolate: a folding
``f_rate`` drags σ down with it unless a coupling masks it, and a
mask big enough to restore σ hands over the rate response and trips
attribution instead — so the stub has to carry a *local* fold on a
large rise, which is what run 066 actually had.  Likewise the curling
``f_temp`` stub must end below where it started, or it fails the
endpoint ratio and stops testing the rebound.

Also pins the DQV threading contract:

- :meth:`ModelAssessor.assess` folds the ``surface_`` keys into
  the summary on a decomposable network and *omits* them (without
  raising) on a surrogate the gate cannot decompose.
- The writers' table (``io.quality_metrics.QUALITY_METRICS``) and the
  read-side maps (``_BROWSE_METRIC_MAP``, the loader's
  ``_read_dqv_metrics``) agree on every ``dyn:Surface*Metric`` URI, so a
  value written by one end is always readable by the other.
- :func:`profile_from_individual_uri` reverses
  :func:`profile_individual_uri` over the ontology's profile individuals.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from dynamat.models.calibration.pinn.assessment.surface_gate import (  # noqa: E402
    JC_SURFACE_PROFILE,
    ZA_SURFACE_PROFILE,
    SurfaceGateResult,
    evaluate_surface_gate,
    profile_for_model,
    profile_from_individual_uri,
    profile_individual_uri,
)
from dynamat.models.calibration.pinn.core.network import (  # noqa: E402
    SeparableNetwork,
)
from dynamat.models.constitutive.johnson_cook import JOHNSON_COOK  # noqa: E402
from dynamat.models.constitutive.zerilli_armstrong import (  # noqa: E402
    ZERILLI_ARMSTRONG_BCC,
    ZERILLI_ARMSTRONG_FCC,
)

EPS_RANGE = (0.0, 0.5)
RATE_RANGE = (100.0, 4000.0)
TSTAR_RANGE = (0.0, 1.0)

#: The twenty-three keys every gate result carries.
_GATE_KEYS = (
    "rate_inversions", "max_inversion_depth_mpa", "rate_spread_frac",
    "f_eps_monotone", "f_rate_fall", "f_temp_ratio", "f_temp_rebound",
    "delta_swing_mpa",
    "delta_dominance", "delta_nonlinearity", "delta_rate_order",
    "delta_strain_reversal", "delta_band_crossings", "delta_knee_share",
    "backbone_rate_share", "backbone_strain_share",
    "forward_bias_share", "forward_bias_mpa",
    "solver_rmse_mpa", "solver_fast_rmse_ratio",
    "solver_early_rate_trend", "solver_late_rate_trend",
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


class _StrainCoupling(nn.Module):
    """``-> intercept + slope * eps_norm`` coupling stub.

    Constant across the rate sweep, so it drives the *strain*
    attribution reading without touching rate ordering, rate
    nonlinearity, or the inversion count.
    """

    def __init__(self, intercept: float, slope: float):
        super().__init__()
        self.intercept = float(intercept)
        self.slope = float(slope)

    def forward(self, x):
        return self.intercept + self.slope * x[..., 0:1]


class _KneeCoupling(nn.Module):
    """``-> -amp * exp(-eps / scale)`` — a coupling that patches the knee.

    The Al7075-T6 shape (runs 063/016): a large correction at the
    window's first strains that has decayed to nothing by the gate
    mesh's 0.02 floor, so every mesh-based delta criterion reads a
    near-zero coupling.  ``eps`` is recovered from the normalised input
    over :data:`EPS_RANGE`.
    """

    def __init__(self, amp: float, scale: float = 0.002):
        super().__init__()
        self.amp, self.scale = float(amp), float(scale)

    def forward(self, x):
        eps = EPS_RANGE[0] + x[..., 0:1] * (EPS_RANGE[1] - EPS_RANGE[0])
        return -self.amp * torch.exp(-eps / self.scale)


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


class _Wiggly(nn.Module):
    """``x -> base + slope * x + amp * sin(freq * x)`` branch stub.

    A strongly rising branch carrying a small local fold-back.  The
    fold has to be *local* — a branch that falls globally drags σ down
    with it and trips the inversion criterion instead, and one masked
    by a coupling large enough to restore σ hands the rate response to
    δ and trips attribution instead.  Only a small notch on a large
    rise isolates the branch-monotonicity criterion, which is also
    exactly the shape SS316 run 066 carried.
    """

    def __init__(self, base: float, slope: float, amp: float, freq: float):
        super().__init__()
        self.base, self.slope = float(base), float(slope)
        self.amp, self.freq = float(amp), float(freq)

    def forward(self, x):
        return self.base + self.slope * x + self.amp * torch.sin(self.freq * x)


class _Parabolic(nn.Module):
    """``x -> 1 - a * x + b * x**2`` branch stub — dips, then curls up.

    Tuned by its callers so the *endpoints* still satisfy the ratio
    criterion (ends at or below where it started) while the interior
    turns around, which is the only shape that isolates the rebound
    criterion from the direction one.
    """

    def __init__(self, a: float, b: float):
        super().__init__()
        self.a, self.b = float(a), float(b)

    def forward(self, x):
        return 1.0 - self.a * x + self.b * x ** 2


class _EarlyBump(nn.Module):
    """Falling branch carrying one narrow rise near ``x = 0``.

    Models the shape the 16-level T* sweep used to step over: a thermal
    branch that softens overall but inverts briefly at the very start of
    the range.  The bump is a Gaussian at ``centre`` whose width is a
    small fraction of the sweep, so it is only visible to a grid fine
    enough to place a sample inside it.

    Parameters
    ----------
    slope : float
        Downward slope of the underlying monotone branch.
    amp : float
        Height of the bump, in branch units.
    centre, width : float
        Position and standard deviation of the bump along ``x``.
    """

    def __init__(self, slope: float, amp: float, centre: float, width: float):
        super().__init__()
        self.slope, self.amp = float(slope), float(amp)
        self.centre, self.width = float(centre), float(width)

    def forward(self, x):
        bump = self.amp * torch.exp(-(((x - self.centre) / self.width) ** 2))
        return 1.0 - self.slope * x + bump


class _ArchCoupling(nn.Module):
    """``-> amp * eps * (2 * peak - eps)`` — δ rises then falls on strain.

    Constant across the rate sweep, so it drives the strain-reversal
    reading without touching rate ordering, band crossings, or the
    inversion count.  The operator's "inverse parabola".
    """

    def __init__(self, amp: float, peak: float):
        super().__init__()
        self.amp, self.peak = float(amp), float(peak)

    def forward(self, x):
        eps = x[..., 0:1]
        return self.amp * eps * (2.0 * self.peak - eps)


class _CrossingCoupling(nn.Module):
    """``-> amp * (eps - pivot) * rate`` — δ bands fan out through zero.

    Linear on both axes, and ``|δ|`` grows with rate everywhere, so
    nonlinearity, strain reversal and rate ordering all stay clean.
    What it does do is flip the sign of the gap between any two rate
    levels at ``eps == pivot``: every pair of per-rate δ curves crosses
    there, and nothing but the crossing count sees it.
    """

    def __init__(self, amp: float, pivot: float):
        super().__init__()
        self.amp, self.pivot = float(amp), float(pivot)

    def forward(self, x):
        return self.amp * (x[..., 0:1] - self.pivot) * x[..., 1:2]


def _network(
    *,
    f_eps=(1.0, 3.0),
    f_rate=(1.0, 0.5),
    f_temp=(1.0, -0.2),
    coupling=None,
    rate_box=RATE_RANGE,
) -> SeparableNetwork:
    """A network whose components are exact analytic functions.

    The defaults describe a *clean* surface: hardening carried by a
    rising ``f_eps``, a live monotone ``f_rate``, and a softening
    ``f_temp``.  Each failure-mode test overrides exactly one branch.

    A branch argument is either an ``(intercept, slope)`` pair, built
    into an :class:`_Affine`, or a ready-made module for the shape
    tests that need something an affine cannot express.
    """
    def _branch(spec):
        return _Affine(*spec) if isinstance(spec, tuple) else spec

    net = SeparableNetwork(
        branch_dims=(2,), coupling_dims=None, activation="tanh",
    )
    net.set_normalization(EPS_RANGE, rate_box, TSTAR_RANGE)
    net.branch_eps = _branch(f_eps)
    net.branch_edot = _branch(f_rate)
    net.branch_Tstar = _branch(f_temp)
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
        assert result["f_rate_fall"] == 0.0
        assert result["f_temp_ratio"] <= 1.0
        assert result["f_temp_rebound"] == 0.0

    def test_coupling_shape_criteria_are_zero_without_a_coupling(self, result):
        """No coupling means nothing for the δ shape guards to object to."""
        assert result["delta_strain_reversal"] == 0.0
        assert result["delta_band_crossings"] == 0.0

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

    def test_folding_f_rate_fails_while_sigma_stays_ordered(self):
        """Guard D — the rate branch must not fold back (SS316 run 066).

        ``branch_profiles`` has always computed this verdict and the
        gate never read it, so the criterion's whole value is the case
        where something else restores σ's ordering: here a rising
        coupling absorbs the branch's local dip, leaving the surface
        monotone with a live spread.

        The masking coupling is deliberately small enough that the
        backbone still carries 70% of the rate response — a mask large
        enough to take the rate response over would fail attribution
        instead and this test would no longer be about ``f_rate``.
        """
        result = evaluate_surface_gate(
            _network(f_rate=_Wiggly(1.0, 3.0, 0.2, 20.0),
                     coupling=_RateCoupling(0.0, 3.4)),
            _dataset(),
        )
        assert result["f_rate_fall"] > 0.01
        assert result["rate_inversions"] == 0.0
        assert result["rate_spread_frac"] >= 0.02
        assert result["backbone_rate_share"] >= 0.5
        assert result["gate_passed"] == 0.0

    def test_curling_f_temp_fails_rebound_while_endpoints_pass(self):
        """Guard E — softening must hold across the whole envelope.

        The parabola ends *below* where it started, so the endpoint
        ratio is satisfied and the pre-2026-08-11 gate saw nothing;
        what it hides is a thermal branch that turns around and rises
        over the upper half of the T* range.  SS316 runs 029, 092 and
        148 all failed the operator's review on exactly this and all
        three carried a ratio under 1.
        """
        result = evaluate_surface_gate(
            _network(f_temp=_Parabolic(0.4, 4.5)), _dataset(),
        )
        assert result["f_temp_ratio"] <= 1.0
        assert result["f_temp_rebound"] > 0.05
        assert result["rate_inversions"] == 0.0
        assert result["gate_passed"] == 0.0

    def test_shallow_rate_inversion_passes_za_but_fails_jc(self):
        """ZA gates inversions on depth; JC on count.

        ``rate_inversions`` counts any drop above ``_MONOTONE_TOL_MPA``
        (1e-3 MPa, ~1e-6 of sigma), so it fires on drops nobody can see.
        That made it uninformative on Zerilli-Armstrong, where the
        operator accepted run 001 carrying 19 inversions 1.578 MPa deep
        while rejecting runs whose inversions start at 2.5 MPa.  The ZA
        profile therefore judges depth; the JC profile still judges the
        count, where every accepted run reads exactly zero.

        A faintly folding rate branch gives a real but shallow
        inversion: JC must reject it on the count, ZA must accept it
        because the depth stays under its ceiling.

        The wiggle amplitude is tuned so the branch just folds.  The gate
        sweeps the network's whole trained rate box (here the full
        normalised axis), so at 0.029 there is no inversion at all and
        from 0.031 the fold is deep enough for ZA to reject it as well.
        At 0.030 (13 inversions, 0.0012 MPa deep, ``f_rate_fall``
        0.0007) the only failing criterion is the one this test is about.
        Retune here if the gate's rate span changes again.
        """
        net = _network(f_rate=_Wiggly(1.0, 0.5, 0.030, 20.0))
        jc = evaluate_surface_gate(net, _dataset(),
                                   profile=JC_SURFACE_PROFILE)
        za = evaluate_surface_gate(net, _dataset(),
                                   profile=ZA_SURFACE_PROFILE)
        assert jc["rate_inversions"] > 0, "test needs a real inversion"
        assert jc["max_inversion_depth_mpa"] > 0.0
        assert jc["f_rate_fall"] <= 0.01, "fold must not trip f_rate_fall"
        # the measurement is profile-independent; only the verdict moves
        assert za["rate_inversions"] == jc["rate_inversions"]
        assert za["max_inversion_depth_mpa"] == jc["max_inversion_depth_mpa"]
        assert jc["gate_passed"] == 0.0, "JC gates on the count"
        assert za["gate_passed"] == 1.0, "ZA gates on the depth"

    def test_za_profile_does_not_gate_delta_rate_order(self):
        """delta_rate_order is reported for ZA but cannot block.

        Its accepted ranges are disjoint between models — ZA
        0.0380-0.1402 against JC 0.0000-0.0066 — and no threshold orders
        the operator's ZA verdicts: run 048 was rejected at 0.0621 while
        010 was accepted at 0.1287.  So the ZA profile reports it and
        stops there.
        """
        assert JC_SURFACE_PROFILE.gate_delta_rate_order is True
        assert ZA_SURFACE_PROFILE.gate_delta_rate_order is False
        assert (ZA_SURFACE_PROFILE.delta_rate_order_max
                == JC_SURFACE_PROFILE.delta_rate_order_max), (
            "the threshold is unchanged — only whether it gates"
        )

    def test_profile_defaults_to_jc_and_resolves_by_model(self):
        """Unknown models fall back to the stricter profile."""
        assert profile_for_model("JohnsonCook") is JC_SURFACE_PROFILE
        assert profile_for_model("ZerilliArmstrong") is ZA_SURFACE_PROFILE
        assert profile_for_model(
            "https://dynamat.utep.edu/ontology#ZerilliArmstrong"
        ) is ZA_SURFACE_PROFILE
        assert profile_for_model(None) is JC_SURFACE_PROFILE
        assert profile_for_model("MTS") is JC_SURFACE_PROFILE

    def test_profile_resolves_a_constitutive_model_descriptor(self):
        """A registry descriptor resolves, not just its local name.

        ``ConstitutiveModel`` has no ``name`` field, so resolving via
        ``str()`` alone stringified the whole dataclass repr and handed
        back the JC profile for every descriptor — including ZA.  The
        call site passes a descriptor, and the fallback is a valid
        profile rather than an error, so nothing surfaced: all 37
        ZAPINN_SS316 runs exported 2026-08-14 carry JC verdicts.
        """
        assert profile_for_model(JOHNSON_COOK) is JC_SURFACE_PROFILE
        assert profile_for_model(ZERILLI_ARMSTRONG_FCC) is ZA_SURFACE_PROFILE
        assert profile_for_model(ZERILLI_ARMSTRONG_BCC) is ZA_SURFACE_PROFILE

    def test_profile_is_per_family_not_per_crystal_structure(self):
        """Both ZA branches share the ZA profile.

        The thresholds describe the surface physics of the
        Zerilli-Armstrong FORM, which the FCC and BCC branches share;
        the registry ``key`` distinguishes them (``zerilli_armstrong_fcc``
        / ``_bcc``) and neither spelling may fall through to JC.
        """
        assert ZERILLI_ARMSTRONG_FCC.family == ZERILLI_ARMSTRONG_BCC.family
        for model in (ZERILLI_ARMSTRONG_FCC, ZERILLI_ARMSTRONG_BCC):
            assert profile_for_model(model.key) is ZA_SURFACE_PROFILE
            assert profile_for_model(model.family) is ZA_SURFACE_PROFILE
            assert profile_for_model(model.abbrev) is ZA_SURFACE_PROFILE

    def test_f_temp_rebound_ceiling_separates_the_reviewed_runs(self):
        """The 0.0165 ceiling is the midpoint of a measured window.

        Accepted maximum across all 34 operator-accepted runs in both
        models is 0.01403 (JC 006); the mildest rejection is 0.01943
        (JC 421).  Pins both sides so a future edit cannot quietly move
        the ceiling past either population.
        """
        from dynamat.models.calibration.pinn.assessment.surface_gate import (
            _F_TEMP_REBOUND_MAX,
        )
        assert 0.01403 < _F_TEMP_REBOUND_MAX < 0.01943


# ----------------------------------------------------------------------
# Ontology <-> code profile sync
# ----------------------------------------------------------------------

class TestDeltaKneeShare:
    """δ that lives in the elastic-plastic knee fails; δ across the plastic range passes.

    The stub traces sweep strain 0.005-0.4, so the knee band
    (0.005-0.01) is 1.3% of the window: an evenly travelling δ reads
    ~0.013.
    """

    def test_separable_network_scores_zero(self):
        result = evaluate_surface_gate(_network(), _dataset())
        assert result["delta_knee_share"] == 0.0

    def test_linear_strain_correction_passes(self):
        result = evaluate_surface_gate(
            _network(coupling=_StrainCoupling(0.0, 0.5)), _dataset(),
        )
        assert result["delta_knee_share"] == pytest.approx(0.0127, abs=0.003)
        assert result["gate_passed"] == 1.0

    def test_knee_patch_fails_on_this_criterion_alone(self):
        """The 063/016 shape: invisible to the 0.02-floored mesh."""
        result = evaluate_surface_gate(
            _network(coupling=_KneeCoupling(1.0)), _dataset(),
        )
        assert result["delta_knee_share"] > 0.9
        assert result["delta_dominance"] < 0.01, "mesh must not see the patch"
        assert result["gate_passed"] == 0.0
        # every other gated criterion passes
        clean = evaluate_surface_gate(_network(), _dataset())
        for key in ("rate_inversions", "f_rate_fall", "delta_strain_reversal",
                    "delta_band_crossings", "delta_rate_order"):
            assert result[key] == pytest.approx(clean[key], abs=1e-3), key

    def test_negligible_coupling_is_not_judged(self):
        """A knee-shaped δ below 1% of median stress has no shape to judge."""
        result = evaluate_surface_gate(
            _network(coupling=_KneeCoupling(1e-4)), _dataset(),
        )
        assert result["delta_knee_share"] == 0.0

    def test_window_starting_above_the_knee_scores_zero(self):
        def late(rate):
            t = _test_stub(rate)
            t.strain = np.linspace(0.02, 0.4, len(t.strain))
            return t
        result = evaluate_surface_gate(
            _network(coupling=_KneeCoupling(1.0)),
            _dataset(late(1000.0), late(4000.0)),
        )
        assert result["delta_knee_share"] == 0.0


class TestNegligibilityFloors:
    """Shape criteria normalised by a near-zero quantity must not judge noise."""

    def test_negligible_delta_is_not_judged_for_reversal(self):
        """The arch that fails Guard F, scaled below 1% of stress.

        Al7075-T6 elastic-cap seed 63 failed strain reversal at 0.347 on
        a ~2 MPa coupling (0.3% of stress): the reversal is normalised by
        delta's own peak, so a numerically flat coupling's noise read as
        a turning point.
        """
        big = evaluate_surface_gate(
            _network(coupling=_ArchCoupling(0.5, 0.4)), _dataset(),
        )
        tiny = evaluate_surface_gate(
            _network(coupling=_ArchCoupling(0.5e-4, 0.4)), _dataset(),
        )
        assert big["delta_strain_reversal"] > 0.05
        assert tiny["delta_strain_reversal"] == 0.0
        assert tiny["delta_band_crossings"] == 0.0
        assert tiny["gate_passed"] == 1.0

    def test_negligible_delta_is_not_judged_for_rate_order(self):
        """Guard C's falling coupling, shrunk below 1% of stress, passes.

        JC profile 2026-11-25.  Until then 1% of stress only floored
        the ratio's denominator, so this coupling (peak 0.7% of
        stress) still failed, reading 0.064 against the 0.015
        ceiling.  On the Al7075-T6
        cap-off campaign the same reading failed 14 near-separable runs
        whose couplings peaked below 1% of stress, while reversal and
        crossings already skipped them.
        """
        big = evaluate_surface_gate(
            _network(coupling=_RateCoupling(0.8, -0.5)), _dataset(),
        )
        tiny = evaluate_surface_gate(
            _network(coupling=_RateCoupling(0.02, -0.02)), _dataset(),
        )
        assert big["delta_rate_order"] > 0.015
        assert big["gate_passed"] == 0.0
        assert tiny["delta_dominance"] < 0.01, "coupling must be negligible"
        assert tiny["delta_rate_order"] == 0.0
        assert tiny["gate_passed"] == 1.0

    def test_rate_order_skip_sits_at_the_shared_line(self):
        """Not judged at or below 1% of median stress; judged on delta's own peak above it.

        Read off :func:`_delta_shape` directly so the line is exact: a
        flat 100 MPa surface, and a coupling whose |delta| falls one
        tenth of its peak per rate step.
        """
        from dynamat.models.calibration.pinn.assessment.surface_gate import (
            _DELTA_NEGLIGIBLE_FRAC,
            _delta_shape,
        )
        assert _DELTA_NEGLIGIBLE_FRAC == 0.01
        strains = np.linspace(0.02, 0.3, 4)
        log_rates = np.log(np.geomspace(100.0, 4000.0, 5))
        sigma = np.full((4, 5), 100.0)
        falling = np.tile(1.0 - 0.1 * np.arange(5), (4, 1))   # peak 1, steps -0.1

        def rate_order(peak_mpa):
            return _delta_shape(
                peak_mpa * falling, sigma, sigma, log_rates, strains,
            )[2]

        assert rate_order(0.5) == 0.0      # was 0.05 / 1.0 = 0.05 under the floor
        assert rate_order(1.0) == 0.0      # at the line: not judged
        assert rate_order(1.2) == pytest.approx(0.1)   # own peak, not the floor
        assert rate_order(50.0) == pytest.approx(0.1)  # size-invariant above it

    def test_flat_flow_curve_does_not_gate_strain_share(self):
        """No hardening, nothing to attribute: Al7075-T6's flat flow.

        A near-flat ``f_eps`` with a small strain coupling: sigma's net
        strain rise is ~1% of stress (Al7075-T6: -7.5..+7.7%), so the
        backbone-over-sigma ratio is two small numbers and comes out
        far from [0, 1].  The share is still reported but not gated.
        """
        result = evaluate_surface_gate(
            _network(f_eps=(3.0, 0.02), coupling=_StrainCoupling(0.0, 0.1)),
            _dataset(),
        )
        assert result["backbone_strain_share"] < 0.5, "old rule would fail it"
        assert result["gate_passed"] == 1.0

    def test_real_hardening_is_still_gated(self):
        """Guard E's run-005 shape still fails: its rise is far above the floor."""
        result = evaluate_surface_gate(
            _network(f_eps=(3.0, 0.1), coupling=_StrainCoupling(0.0, 4.0)),
            _dataset(),
        )
        assert result["backbone_strain_share"] < 0.5
        assert result["gate_passed"] == 0.0


class _Head(nn.Module):
    """Analytic head stub: the stub traces' data law plus an offset.

    ``offset`` maps a test's rate to MPa added to the data law; rates
    not listed sit on the data.  ``below`` restricts the offset to
    strains under that value, ``tail`` to the last fraction of the
    trace's strain span.
    """

    def __init__(self, offset=None, below=None, tail=None):
        super().__init__()
        self.offset = dict(offset or {})
        self.below = below
        self.tail = tail

    def forward(self, eps, edot, tstar):
        out = _data_law(eps)
        for rate, mpa in self.offset.items():
            hit = torch.isclose(edot, torch.tensor(rate, dtype=edot.dtype))
            if self.below is not None:
                hit = hit & (eps < self.below)
            if self.tail is not None:
                hit = hit & (eps > 0.4 - self.tail * (0.4 - 0.005))
            out = out + mpa * hit.to(out.dtype)
        return out


def _data_law(eps):
    """Observed stress of the forward-bias stub traces, 500-700 MPa."""
    return 500.0 + 500.0 * eps


def _observed(rate: float):
    """A stub trace carrying observed stress, for the forward-bias criterion."""
    t = _test_stub(rate)
    t.stress = _data_law(torch.tensor(t.strain)).numpy()
    return t


def _observed_dataset(*rates):
    return _dataset(*(_observed(r) for r in (rates or (1000.0, 4000.0))))


class TestForwardBias:
    """A head off the data at most rates fails; a head on it, or off at one, passes.

    The stub data runs 502-700 MPa over strain 0.005-0.4, so on the
    0.02-floored span the median observed stress is ~605 MPa and the
    10% tolerance ~60 MPa.
    """

    def test_without_a_head_the_criterion_is_not_measured(self):
        result = evaluate_surface_gate(_network(), _observed_dataset())
        assert np.isnan(result["forward_bias_share"])
        assert np.isnan(result["forward_bias_mpa"])
        assert result["gate_passed"] == 1.0

    def test_head_on_the_data_passes(self):
        result = evaluate_surface_gate(
            _network(), _observed_dataset(), parameter_layer=_Head(),
        )
        assert result["forward_bias_share"] == 0.0
        assert result["forward_bias_mpa"] == pytest.approx(0.0, abs=1e-3)
        assert result["gate_passed"] == 1.0

    def test_head_under_the_data_everywhere_fails_on_this_criterion_alone(self):
        """The corner collapse: shape clean, head ~100 MPa low at every rate."""
        rates = (1000.0, 2000.0, 4000.0)
        result = evaluate_surface_gate(
            _network(), _observed_dataset(*rates),
            parameter_layer=_Head({r: -100.0 for r in rates}),
        )
        assert result["forward_bias_share"] == 1.0
        assert result["forward_bias_mpa"] == pytest.approx(-100.0, abs=1e-3)
        assert result["gate_passed"] == 0.0
        clean = evaluate_surface_gate(_network(), _observed_dataset(*rates))
        for key in _GATE_KEYS:
            if key.startswith("forward_bias") or key == "gate_passed":
                continue
            assert result[key] == pytest.approx(
                clean[key], abs=1e-9, nan_ok=True,
            ), key

    def test_over_prediction_fails_too(self):
        rates = (1000.0, 2000.0, 4000.0)
        result = evaluate_surface_gate(
            _network(), _observed_dataset(*rates),
            parameter_layer=_Head({r: 100.0 for r in rates}),
        )
        assert result["forward_bias_share"] == 1.0
        assert result["gate_passed"] == 0.0

    def test_one_test_off_is_scatter_not_a_bias(self):
        result = evaluate_surface_gate(
            _network(), _observed_dataset(1000.0, 2000.0, 4000.0),
            parameter_layer=_Head({4000.0: -150.0}),
        )
        assert result["forward_bias_share"] == pytest.approx(1 / 3)
        assert result["gate_passed"] == 1.0

    def test_offset_within_tolerance_passes(self):
        """A 40 MPa offset is a correction the coupling term can carry."""
        rates = (1000.0, 2000.0, 4000.0)
        result = evaluate_surface_gate(
            _network(), _observed_dataset(*rates),
            parameter_layer=_Head({r: -40.0 for r in rates}),
        )
        assert result["forward_bias_share"] == 0.0
        assert result["forward_bias_mpa"] == pytest.approx(-40.0, abs=1e-3)
        assert result["gate_passed"] == 1.0

    def test_points_below_the_mesh_floor_are_not_read(self):
        """The toe (below 0.02) is the gate mesh's blind band; so is the head's."""
        rates = (1000.0, 4000.0)
        result = evaluate_surface_gate(
            _network(), _observed_dataset(*rates),
            parameter_layer=_Head({r: -300.0 for r in rates}, below=0.02),
        )
        assert result["forward_bias_share"] == 0.0

    def test_a_ragged_trace_end_does_not_decide(self):
        """Per-test median: the last 20% of a trace far off moves nothing."""
        rates = (1000.0, 4000.0)
        result = evaluate_surface_gate(
            _network(), _observed_dataset(*rates),
            parameter_layer=_Head({r: -300.0 for r in rates}, tail=0.2),
        )
        assert result["forward_bias_share"] == 0.0


#: Thermal properties the forward solver needs (Al7075-T6's).  The stub
#: datasets above carry none, so every other test reads ``solver_*`` NaN.
_THERMAL = {
    "density": 2810.0, "specific_heat": 960.0,
    "melting_point": 908.0, "T_room": 293.0,
}

#: Last strain of the solver comparison's early band on the stub traces:
#: the first third of the gate span, 0.02 (mesh floor) to 0.4.
_EARLY_END = 0.02 + (0.4 - 0.02) / 3.0

_SOLVER_KEYS = (
    "solver_rmse_mpa", "solver_fast_rmse_ratio",
    "solver_early_rate_trend", "solver_late_rate_trend",
)


def _t_flat_network() -> SeparableNetwork:
    """A clean surface whose ``f_temp`` is flat.

    The solver integrates its own adiabatic heating, which no stub trace
    reproduces; with a flat thermal branch the heating cannot move the
    curve, so the solver's prediction is exactly the network at T* = 0.
    """
    return _network(f_temp=(1.0, 0.0))


def _solver_dataset(net, rates, *, offset=0.0, early_bump=None):
    """Traces whose observed stress is what the solver should predict.

    ``offset`` (MPa) is added to every point; ``early_bump`` maps a rate
    to MPa added at strains up to :data:`_EARLY_END` only.  A positive
    value puts the data *above* the solver.
    """
    tests = []
    for rate in rates:
        trace = _test_stub(rate)
        n = trace.strain.size
        with torch.no_grad():
            sigma = net(
                torch.tensor(trace.strain, dtype=torch.float32),
                torch.full((n,), rate, dtype=torch.float32),
                torch.zeros(n, dtype=torch.float32),
            ).numpy().astype(np.float64).reshape(-1)
        sigma = sigma + offset
        if early_bump and rate in early_bump:
            sigma = sigma + early_bump[rate] * (trace.strain <= _EARLY_END)
        trace.stress = sigma
        tests.append(trace)
    dataset = _dataset(*tests)
    for name, value in _THERMAL.items():
        setattr(dataset, name, value)
    return dataset


def _observed_median(dataset) -> float:
    """Median observed stress on the 0.02-floored span, as the gate reads it."""
    return float(np.median(np.concatenate(
        [t.stress[t.strain >= 0.02] for t in dataset.tests],
    )))


class TestSolverRateFidelity:
    """The forward-solver readings: report-only, banded by strain, trended on rate.

    Three tests at 1000, 2000 and 4000 /s sit evenly in ``ln(rate)``, so
    a least-squares trend across them is exactly the fastest test's
    band bias minus the slowest's.
    """

    RATES = (1000.0, 2000.0, 4000.0)

    def test_without_thermal_properties_nothing_is_measured(self):
        result = evaluate_surface_gate(_network(), _observed_dataset())
        for key in _SOLVER_KEYS:
            assert np.isnan(result[key]), key
        assert result["gate_passed"] == 1.0

    def test_data_on_the_solver_reads_zero(self):
        net = _t_flat_network()
        result = evaluate_surface_gate(net, _solver_dataset(net, self.RATES))
        assert result["solver_rmse_mpa"] == pytest.approx(0.0, abs=1e-3)
        assert result["solver_early_rate_trend"] == pytest.approx(0.0, abs=1e-4)
        assert result["solver_late_rate_trend"] == pytest.approx(0.0, abs=1e-4)

    def test_a_uniform_miss_has_rmse_but_no_rate_trend(self):
        """Off by the same amount at every rate: an offset, not a rate defect."""
        net = _t_flat_network()
        result = evaluate_surface_gate(
            net, _solver_dataset(net, self.RATES, offset=-0.5),
        )
        assert result["solver_rmse_mpa"] == pytest.approx(0.5, abs=1e-3)
        assert result["solver_fast_rmse_ratio"] == pytest.approx(1.0, abs=1e-2)
        assert result["solver_early_rate_trend"] == pytest.approx(0.0, abs=1e-4)
        assert result["solver_late_rate_trend"] == pytest.approx(0.0, abs=1e-4)

    def test_fast_test_above_the_solver_early_reads_a_negative_early_trend(self):
        """The Al7075-T6 pattern: the solver falls short at high rate, early in strain."""
        net = _t_flat_network()
        dataset = _solver_dataset(net, self.RATES, early_bump={4000.0: 0.6})
        result = evaluate_surface_gate(net, dataset)
        assert result["solver_early_rate_trend"] == pytest.approx(
            -0.6 / _observed_median(dataset), rel=1e-2,
        )
        assert result["solver_late_rate_trend"] == pytest.approx(0.0, abs=1e-4)
        assert result["solver_fast_rmse_ratio"] > 10.0

    def test_report_only_the_verdict_and_every_gated_value_are_unchanged(self):
        net = _t_flat_network()
        clean = evaluate_surface_gate(net, _solver_dataset(net, self.RATES))
        short = evaluate_surface_gate(
            net, _solver_dataset(net, self.RATES, early_bump={4000.0: 2.0}),
        )
        assert short["solver_early_rate_trend"] < -0.3
        for key in _GATE_KEYS:
            if key in _SOLVER_KEYS:
                continue
            assert short[key] == pytest.approx(
                clean[key], abs=1e-9, nan_ok=True,
            ), key

    def test_a_failed_solve_reads_nan_and_keeps_the_verdict(self, monkeypatch):
        from dynamat.models.calibration.pinn.forward import solver

        net = _t_flat_network()
        dataset = _solver_dataset(net, self.RATES)
        verdict = evaluate_surface_gate(net, dataset)["gate_passed"]

        def _diverge(*_args, **_kwargs):
            raise RuntimeError("solver diverged")

        monkeypatch.setattr(solver, "constitutive_predict_multi", _diverge)
        result = evaluate_surface_gate(net, dataset)
        for key in _SOLVER_KEYS:
            assert np.isnan(result[key]), key
        assert result["gate_passed"] == verdict

    def test_a_test_ending_inside_the_early_band_is_left_out_of_the_late_fit(self):
        net = _t_flat_network()
        dataset = _solver_dataset(net, self.RATES, early_bump={4000.0: 0.6})
        short = _solver_dataset(net, (1500.0,)).tests[0]
        short.w_point = (short.strain <= 0.1).astype(float)
        dataset.tests.append(short)
        result = evaluate_surface_gate(net, dataset)
        assert np.isfinite(result["solver_late_rate_trend"])
        assert result["solver_late_rate_trend"] == pytest.approx(0.0, abs=1e-4)


class TestOntologyProfileSync:
    """The ontology individuals mirror the in-code profiles exactly.

    Code is the executable source of truth (the trainer never reads
    the TTL); the ``dyn:SurfacePhysicalityProfile`` individuals in
    ``jc/za_calibration_individuals.ttl`` are the citable record cards
    point at via ``dyn:usedSurfaceProfile``.  Two representations of
    one set of thresholds is drift waiting to happen — this class is
    the pin that turns divergence into a test failure.  A threshold
    change must touch code, the corresponding individual (as a NEW
    version, superseding the old) and this suite together.
    """

    _DYN = "https://dynamat.utep.edu/ontology#"
    _PROFILES = {"JC": JC_SURFACE_PROFILE, "ZA": ZA_SURFACE_PROFILE}
    _MODEL_LOCAL = {"JC": "JohnsonCook", "ZA": "ZerilliArmstrong"}

    @pytest.fixture(scope="class")
    def graph(self):
        """Both individuals files in one graph, as the manager loads them."""
        from pathlib import Path

        from rdflib import Graph

        import dynamat

        base = Path(dynamat.__file__).parent / "ontology" / "class_individuals"
        g = Graph()
        g.parse(base / "jc_calibration_individuals.ttl", format="turtle")
        g.parse(base / "za_calibration_individuals.ttl", format="turtle")
        return g

    def _individual(self, graph, profile):
        from rdflib import URIRef

        prefixed = profile_individual_uri(profile.name, profile.version)
        assert prefixed.startswith("dyn:")
        subject = URIRef(self._DYN + prefixed.split(":", 1)[1])
        assert (subject, None, None) in graph, (
            f"no individual {prefixed} in the ontology — the URI rule "
            "and the TTL have diverged"
        )
        return subject

    def _value(self, graph, subject, local):
        from rdflib import URIRef

        return graph.value(subject, URIRef(self._DYN + local))

    @pytest.mark.parametrize("name", ["JC", "ZA"])
    def test_individual_exists_under_the_derived_uri(self, graph, name):
        """``profile_individual_uri`` resolves to a real individual."""
        self._individual(graph, self._PROFILES[name])

    @pytest.mark.parametrize("name", ["JC", "ZA"])
    def test_uri_names_its_profile(self, graph, name):
        """``profile_from_individual_uri`` reverses the naming rule."""
        profile = self._PROFILES[name]
        subject = self._individual(graph, profile)
        expected = (profile.name, profile.version)
        assert profile_from_individual_uri(str(subject)) == expected
        assert profile_from_individual_uri(
            profile_individual_uri(*expected)) == expected

    def test_every_profile_individual_names_its_version(self, graph):
        """Every stored profile individual, not only the current ones."""
        from rdflib import URIRef

        version = URIRef(self._DYN + "hasProfileVersion")
        subjects = set(graph.subjects(version, None))
        assert len(subjects) >= 2
        for subject in subjects:
            named = profile_from_individual_uri(str(subject))
            assert named is not None, subject
            assert named[1] == str(graph.value(subject, version))

    @pytest.mark.parametrize("uri", [
        "dyn:RMSEMetric", "https://dynamat.utep.edu/ontology#SS316",
        "dyn:SurfaceProfile_2026_08_14", "dyn:JCSurfaceProfile_",
    ])
    def test_other_uris_name_no_profile(self, uri):
        assert profile_from_individual_uri(uri) is None

    @pytest.mark.parametrize("name", ["JC", "ZA"])
    def test_version_matches(self, graph, name):
        profile = self._PROFILES[name]
        s = self._individual(graph, profile)
        assert str(self._value(graph, s, "hasProfileVersion")) == profile.version

    @pytest.mark.parametrize("name", ["JC", "ZA"])
    def test_thresholds_match(self, graph, name):
        profile = self._PROFILES[name]
        s = self._individual(graph, profile)
        assert float(self._value(graph, s, "hasFTempReboundMax")) == (
            pytest.approx(profile.f_temp_rebound_max)
        )
        assert float(self._value(graph, s, "hasDeltaRateOrderMax")) == (
            pytest.approx(profile.delta_rate_order_max)
        )
        assert bool(self._value(graph, s, "gatesDeltaRateOrder").toPython()) is (
            profile.gate_delta_rate_order
        )

    @pytest.mark.parametrize("name", ["JC", "ZA"])
    def test_inversion_depth_presence_mirrors_the_dataclass(self, graph, name):
        """The property is present exactly when the code gates on depth.

        Absence IS the JC zero-count rule, so an individual that grows
        the property (or loses it) silently changes which criterion the
        record claims was applied.
        """
        profile = self._PROFILES[name]
        s = self._individual(graph, profile)
        depth = self._value(graph, s, "hasMaxInversionDepthFraction")
        if profile.max_inversion_depth_frac is None:
            assert depth is None
        else:
            assert float(depth) == pytest.approx(profile.max_inversion_depth_frac)

    @pytest.mark.parametrize("name", ["JC", "ZA"])
    def test_applies_to_the_right_constitutive_model(self, graph, name):
        from rdflib import URIRef

        s = self._individual(graph, self._PROFILES[name])
        assert self._value(graph, s, "appliesToConstitutiveModel") == (
            URIRef(self._DYN + self._MODEL_LOCAL[name])
        )

    def test_early_f_temp_inversion_is_resolved_by_the_tstar_sweep(self):
        """The T* sweep must be fine enough to land inside an early bump.

        Pins the 2026-08-14 change of ``_GATE_TSTARS`` from 16 to 256.
        A thermal branch that softens overall but inverts briefly near
        ``T* = 0`` scored exactly ``0.0`` on the old grid: the rise sat
        between the first two samples.  SS316 run 421 read 0.00000 at 16
        levels and 0.01943 once resolved, and was an operator rejection
        the gate saw as perfectly monotone.

        The stub's T* range tops out at 0.08, so 16 levels step 0.0053 at
        a time; the bump is 0.0006 wide at T* = 0.004, narrow enough to
        fall between the first two samples.  It reads exactly 0.0 at both
        16 and 32 levels and 0.53 from 64 upward, so this fails if the
        sweep is ever coarsened back toward the old value.

        Asserting a *positive* rebound rather than a specific value keeps
        the test about resolution: it does not re-pin the threshold,
        which this change deliberately left alone.
        """
        bump = _EarlyBump(slope=0.3, amp=0.03, centre=0.004, width=0.0006)
        result = evaluate_surface_gate(
            _network(f_temp=bump), _dataset(),
        )
        assert result["f_temp_ratio"] <= 1.0, "endpoints must still pass"
        assert result["f_temp_rebound"] > 0.0, (
            "early inversion invisible — T* sweep too coarse to sample it"
        )

    def test_delta_that_turns_around_on_strain_fails(self):
        """Guard F — δ must not reverse direction against strain.

        The arch rises then falls, which the nonlinearity criterion
        cannot single out: it measures departure from a straight line
        and so scores a smooth *monotone* bend the same way.  Here the
        arch's amplitude is small enough that nonlinearity stays
        comfortably inside its own ceiling and only the reversal
        criterion objects.
        """
        result = evaluate_surface_gate(
            _network(coupling=_ArchCoupling(0.5, 0.4)), _dataset(),
        )
        assert result["delta_strain_reversal"] > 0.05
        assert result["delta_nonlinearity"] <= 0.03
        assert result["delta_dominance"] <= 1.0
        assert result["rate_inversions"] == 0.0
        assert result["gate_passed"] == 0.0

    def test_crossing_delta_bands_fail_while_rate_ordering_passes(self):
        """Guard G — the per-rate δ curves must not cross each other.

        ``|δ|`` grows with rate at every strain, so the rate-ordering
        criterion — which reads one adjacent step at a time on the
        magnitude — is satisfied throughout.  What it cannot see is
        the *signed* gap between two rate levels changing sign along
        strain, which is what the operator reads off the δ plot as
        bands crossing.
        """
        result = evaluate_surface_gate(
            _network(coupling=_CrossingCoupling(0.5, 0.4)), _dataset(),
        )
        assert result["delta_band_crossings"] > 0.0
        assert result["delta_rate_order"] <= 0.015
        assert result["delta_strain_reversal"] <= 0.05
        assert result["delta_nonlinearity"] <= 0.03
        assert result["rate_inversions"] == 0.0
        assert result["gate_passed"] == 0.0

    def test_near_touching_bands_are_not_a_crossing(self):
        """The 2%-of-peak clearance is what run 160 turned on.

        The operator described its bands as reaching each other
        without crossing and did not reject it on that basis, so a
        pair that grazes must not count.

        Moving the pivot below the strain floor keeps the fan shape —
        the bands still converge, and at the low-strain end their gaps
        close to well under the tolerance — while the gap never
        changes sign.  Note the tolerance is a fraction of ``max|δ|``,
        so simply shrinking the coupling would *not* test this: the
        criterion is deliberately scale-free.
        """
        result = evaluate_surface_gate(
            _network(coupling=_CrossingCoupling(0.5, 0.0)), _dataset(),
        )
        assert result["delta_band_crossings"] == 0.0
        assert result["gate_passed"] == 1.0

    def test_delta_swing_reported_but_never_gated(self):
        """Swing is magnitude-only: a modest coupling still passes.

        The gated coupling criteria are its *role* (dominance,
        attribution) and its *shape* (nonlinearity, ordering), not how
        far it travels.  The slope is kept well under the backbone's
        own rate rise so the run passes attribution — a coupling that
        travels far enough to take over the rate response is a
        different failure, pinned by
        :meth:`test_flat_rate_branch_fails_attribution_while_spread_stays_live`.
        """
        result = evaluate_surface_gate(
            _network(coupling=_RateCoupling(0.0, 0.2)), _dataset(),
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
        assert result["delta_rate_order"] > 0.015
        assert result["rate_inversions"] == 0.0
        assert result["delta_dominance"] <= 1.0
        assert result["delta_nonlinearity"] <= 0.03
        assert result["gate_passed"] == 0.0

    def test_rate_order_scales_by_delta_not_by_stress(self):
        """The reading is delta's SHAPE, so it is size-invariant.

        Two couplings with identical shape but a 10x amplitude ratio
        must score the same.  Under the pre-2026-08-11 normalisation
        (worst fall / median stress) the larger one scored 10x worse,
        which let a small thoroughly-broken coupling — SS316 run 007,
        12% of its own peak — read cleaner than a large well-ordered
        one.
        """
        small = evaluate_surface_gate(
            _network(coupling=_RateCoupling(0.8, -0.5)), _dataset(),
        )
        large = evaluate_surface_gate(
            _network(coupling=_RateCoupling(8.0, -5.0)), _dataset(),
        )
        # rel tolerance is float32 network precision, not slack in the
        # invariant: the two readings agree to ~2e-6 relative.
        assert large["delta_rate_order"] == pytest.approx(
            small["delta_rate_order"], rel=1e-4,
        )

    def test_ordering_is_judged_on_magnitude_not_sign(self):
        """A negative delta growing MORE negative is correcting harder.

        Signed monotonicity would read this as a violation; the
        criterion is |delta|, so it passes.
        """
        result = evaluate_surface_gate(
            _network(coupling=_RateCoupling(-0.2, -0.3)), _dataset(),
        )
        assert result["delta_rate_order"] == 0.0

    def test_flat_rate_branch_fails_attribution_while_spread_stays_live(self):
        """Guard D — the backbone must carry the rate response (run 006).

        The rate branch is nearly dead but the coupling supplies the
        rate rise, so the surface is monotone *and* the spread reads
        healthy: the spread criterion is measured on sigma, which
        already contains delta, so it cannot see which term produced
        the response.  Attribution has to be read off the
        decomposition, which is why this criterion exists.
        """
        # Coupling slope sized to stay under the backbone median so
        # dominance keeps its own gate: this test must fail on the
        # attribution axis alone.
        result = evaluate_surface_gate(
            _network(f_rate=(1.0, 0.01), coupling=_RateCoupling(0.0, 1.0)),
            _dataset(),
        )
        assert result["backbone_rate_share"] < 0.5
        # Everything the earlier criteria can see still looks clean.
        assert result["rate_inversions"] == 0.0
        assert result["rate_spread_frac"] >= 0.02
        assert result["f_eps_monotone"] == 1.0
        assert result["delta_dominance"] <= 1.0
        assert result["delta_nonlinearity"] <= 0.03
        assert result["delta_rate_order"] <= 0.015
        assert result["gate_passed"] == 0.0

    def test_flat_strain_branch_fails_attribution_while_f_eps_monotone(self):
        """Guard E — the backbone must carry the hardening (run 005).

        ``f_eps`` still *rises*, so the monotonicity criterion passes;
        it just does not rise enough to BE the hardening, which the
        coupling supplies instead.  That gap is exactly what
        monotonicity cannot express.
        """
        result = evaluate_surface_gate(
            _network(f_eps=(3.0, 0.1), coupling=_StrainCoupling(0.0, 4.0)),
            _dataset(),
        )
        assert result["backbone_strain_share"] < 0.5
        assert result["f_eps_monotone"] == 1.0
        assert result["rate_inversions"] == 0.0
        assert result["delta_dominance"] <= 1.0
        assert result["gate_passed"] == 0.0

    def test_attribution_above_one_is_accepted(self):
        """A delta OPPOSING the backbone leaves a share above 1.

        The backbone is then over-carrying and delta trims it back —
        physically fine, and the reason the criterion is one-sided.
        SS316 runs 002 and 007 both read ~1.05 on the rate axis.
        """
        # Negative and growing in magnitude with rate: delta opposes the
        # backbone's rise while |delta| still orders with rate, so the
        # rate-ordering guard stays at zero and only attribution moves.
        result = evaluate_surface_gate(
            _network(coupling=_RateCoupling(-0.3, -0.05)), _dataset(),
        )
        assert result["backbone_rate_share"] > 1.0
        assert result["gate_passed"] == 1.0

    def test_pure_separable_network_scores_zero_on_every_guard(self):
        """No coupling means the backbone carries everything."""
        result = evaluate_surface_gate(_network(), _dataset())
        assert result["delta_dominance"] == 0.0
        assert result["delta_nonlinearity"] == 0.0
        assert result["delta_rate_order"] == 0.0
        assert result["backbone_rate_share"] >= 1.0
        assert result["backbone_strain_share"] >= 1.0
        assert result["gate_passed"] == 1.0

    @staticmethod
    def _rates_swept(monkeypatch, rate_box):
        """Rates the gate's branch sweep receives for a given trained box.

        Each trace ramps in from 50/s inside its loading window, so the
        pooled in-window minimum is 50/s while the sustained floor (the
        slowest test's median) is 1000/s.  A test with an empty window
        rides along and must not poison the floor.
        """
        import dynamat.models.calibration.pinn.assessment.surface_gate as sg

        def ramped(rate):
            t = _test_stub(rate)
            t.strain_rate = np.full(len(t.strain), rate)
            t.strain_rate[:4] = np.linspace(50.0, rate, 4)
            return t

        seen = {}
        real = sg.branch_profiles

        def spy(network, strains, rates, tstars):
            seen["rates"] = np.asarray(rates)
            return real(network, strains, rates, tstars)

        monkeypatch.setattr(sg, "branch_profiles", spy)
        net = _network(rate_box=rate_box)
        result = evaluate_surface_gate(
            net,
            _dataset(ramped(1000.0), ramped(4000.0),
                     _test_stub(10.0, windowed=False)),
        )
        return seen["rates"], result

    def test_rate_mesh_spans_sustained_floor_not_ramp_tail(self, monkeypatch):
        """A default-box run is judged from the sustained floor, not 50/s."""
        rates, result = self._rates_swept(monkeypatch, (1000.0, 4000.0))
        assert rates.min() == pytest.approx(1000.0, rel=1e-6)
        assert rates.max() == pytest.approx(4000.0, rel=1e-6)
        assert result["gate_passed"] == 1.0

    def test_widened_box_is_judged_over_its_full_span(self, monkeypatch):
        """An operator-widened rate box is certified down to its own floor.

        The run trained (and the latch probed) over 200-4000/s; a gate
        starting at the 1000/s sustained floor would miss a branch that
        folds between 200 and 1000/s — the Al7075-T6 campaign's defect.
        """
        rates, _ = self._rates_swept(monkeypatch, (200.0, 4000.0))
        assert rates.min() == pytest.approx(200.0, rel=1e-6)
        assert rates.max() == pytest.approx(4000.0, rel=1e-6)

    def test_legacy_clamped_box_falls_back_to_sustained(self, monkeypatch):
        """A pre-2026-08-06 box clamped at 1/s is a ramp artefact, not a choice."""
        rates, _ = self._rates_swept(monkeypatch, (1.0, 4000.0))
        assert rates.min() == pytest.approx(1000.0, rel=1e-6)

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

    def _calib_test(self, rate: float, test_id: str, head=None):
        """One trace.  With ``head``, the observed stress is what it predicts.

        :class:`ModelAssessor` hands its parameter layer to the gate, and
        these tests pass the network as its own head, so a trace the
        forward-bias criterion should accept must sit on the network.
        """
        from dynamat.ontology.query.calibration_experiment_loader import (
            TestData,
        )
        n = 30
        strain = np.linspace(0.005, 0.4, n)
        T_star = np.linspace(0.0, 0.08, n)
        stress = np.linspace(100.0, 600.0, n)
        if head is not None:
            with torch.no_grad():
                stress = head(
                    torch.tensor(strain, dtype=torch.float32),
                    torch.full((n,), rate, dtype=torch.float32),
                    torch.tensor(T_star, dtype=torch.float32),
                ).numpy().astype(np.float64).reshape(-1)
        return TestData(
            test_uri=f"u/{test_id}", specimen_uri=f"u/s/{test_id}",
            test_id=test_id, specimen_id=f"S-{test_id}",
            time=np.linspace(0.0, 1e-4, n),
            stress=stress,
            strain=strain,
            strain_rate=np.full(n, rate),
            T_star=T_star,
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
                self._calib_test(1000.0, "T1", head=net),
                self._calib_test(4000.0, "T2", head=net),
            ],
            "elastic_modulus": None,
        })()
        result = ModelAssessor(net, net, dataset, tmp_path).assess()
        for key in _GATE_KEYS:
            assert f"surface_{key}" in result["summary"], key
        assert result["summary"]["surface_forward_bias_share"] == 0.0
        assert result["summary"]["surface_gate_passed"] == 1.0

    def test_assessor_hands_its_head_to_the_gate(self, tmp_path):
        """A head off the data fails the gate through the assessor."""
        from dynamat.models.calibration.pinn.assessment import ModelAssessor
        net = _network()
        dataset = type("_DS", (), {
            "tests": [
                self._calib_test(1000.0, "T1", head=_Head()),
                self._calib_test(4000.0, "T2", head=_Head()),
            ],
            "elastic_modulus": None,
        })()
        head = _Head({1000.0: -150.0, 4000.0: -150.0})
        summary = ModelAssessor(net, head, dataset, tmp_path).assess()["summary"]
        assert summary["surface_forward_bias_share"] == 1.0
        assert summary["surface_gate_passed"] == 0.0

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
# DQV threading — writer and reader maps agree on the twelve URIs
# ============================================================================

_SURFACE_URIS = (
    "dyn:SurfaceRateInversionMetric",
    "dyn:SurfaceInversionDepthMetric",
    "dyn:SurfaceRateSpreadMetric",
    "dyn:SurfaceFEpsMonotoneMetric",
    "dyn:SurfaceFRateMonotoneMetric",
    "dyn:SurfaceFTempDirectionMetric",
    "dyn:SurfaceFTempReboundMetric",
    "dyn:SurfaceDeltaSwingMetric",
    "dyn:SurfaceDeltaDominanceMetric",
    "dyn:SurfaceDeltaNonlinearityMetric",
    "dyn:SurfaceDeltaRateOrderMetric",
    "dyn:SurfaceDeltaStrainReversalMetric",
    "dyn:SurfaceDeltaBandCrossingMetric",
    "dyn:SurfaceDeltaKneeShareMetric",
    "dyn:SurfaceBackboneRateShareMetric",
    "dyn:SurfaceBackboneStrainShareMetric",
    "dyn:SurfaceForwardBiasShareMetric",
    "dyn:SurfaceForwardBiasMetric",
    "dyn:SurfaceSolverRMSEMetric",
    "dyn:SurfaceSolverFastRMSERatioMetric",
    "dyn:SurfaceSolverEarlyRateTrendMetric",
    "dyn:SurfaceSolverLateRateTrendMetric",
    "dyn:SurfaceGateMetric",
)


class TestDqvThreading:

    def test_writers_emit_every_surface_metric(self):
        from dynamat.models.calibration.io.quality_metrics import quality_measurements
        summary = {
            "surface_rate_inversions": 0.0,
            "surface_max_inversion_depth_mpa": 0.0,
            "surface_rate_spread_frac": 0.11,
            "surface_f_eps_monotone": 1.0,
            "surface_f_rate_fall": 0.0,
            "surface_f_temp_ratio": 0.98,
            "surface_f_temp_rebound": 0.0,
            "surface_delta_swing_mpa": 3.2,
            "surface_delta_dominance": 0.14,
            "surface_delta_nonlinearity": 0.001,
            "surface_delta_rate_order": 0.0005,
            "surface_delta_strain_reversal": 0.002,
            "surface_delta_band_crossings": 0.0,
            "surface_delta_knee_share": 0.02,
            "surface_backbone_rate_share": 0.91,
            "surface_backbone_strain_share": 0.90,
            "surface_forward_bias_share": 0.0,
            "surface_forward_bias_mpa": 12.0,
            "surface_solver_rmse_mpa": 16.2,
            "surface_solver_fast_rmse_ratio": 1.59,
            "surface_solver_early_rate_trend": -0.072,
            "surface_solver_late_rate_trend": 0.022,
            "surface_gate_passed": 1.0,
        }
        uris = {m["metric_uri"] for m in quality_measurements(summary)}
        assert set(_SURFACE_URIS) <= uris

    def test_writers_skip_absent_gate(self):
        """A pre-gate summary emits no surface measurement at all."""
        from dynamat.models.calibration.io.quality_metrics import quality_measurements
        uris = {m["metric_uri"] for m in quality_measurements({"RMSE_median": 50.0})}
        assert not (set(_SURFACE_URIS) & uris)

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
