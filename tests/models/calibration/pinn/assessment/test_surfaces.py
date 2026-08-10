"""Tests for models.calibration.pinn.assessment.surfaces.

Two behaviours are under test, both added 2026-08-07 to stop the OOD
surface tabs presenting extrapolation as signal.

**Binned rate slices.**  ``sigma_vs_eps.csv`` used to take five
log-spaced rates across the grid range, landing on values like 218 /
471 / 1018 /s that correspond to nothing — not a test, not a MAT_224
load curve.  The slices now sit on the same 500 /s lattice the MAT_224
export sweeps, binned over the campaign's *sustained* span with the
low edge rounded down and the high edge rounded up.  That rounding is
what puts the first and last slice outside the data, by construction:
the SS316 sustained span ``[980.5, 3077.0]`` /s becomes ``500 … 3500``
/s.  Both end slices are extrapolations and the consumer marks them.

**The domain sidecar.**  A surface CSV alone cannot say which of its
slices the campaign supported — the reader would need the dataset, and
a run reopened without one loses the distinction silently.
``surface_domain.json`` records the network's input ``box``, the
campaign's ``support``, their ``supported`` intersection, and which
checkpoint stage the CSVs describe.

Validates that:
- ``binned_rates`` implements floor/ceil rounding onto the lattice,
  floors at one step, and rejects a non-positive step.
- The binned slices reach ``sigma_vs_eps.csv`` as its column set, and
  ``rate_step=None`` restores the log-spaced behaviour.
- The sidecar records all three spans, that ``supported`` is the
  intersection, and that stage / epoch round-trip.
- A network with no normalization box still yields a sidecar driven by
  the support span alone.
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.assessment.surfaces import (  # noqa: E402
    EnsembleSurfaceGenerator,
    SurfaceGenerator,
    binned_rates,
)
from dynamat.models.constitutive import JOHNSON_COOK  # noqa: E402
from dynamat.models.constitutive.base import ModelContext  # noqa: E402
from dynamat.models.calibration.pinn.core.network import (  # noqa: E402
    SeparableNetwork,
)
from dynamat.models.calibration.pinn.core.parameter_layer import (  # noqa: E402
    ParameterLayer,
)
from dynamat.models.constitutive import ParameterBounds  # noqa: E402


#: The 22-test SS316 campaign, run JCPINN_SS316_003 — the numbers the
#: marking rules were derived against.
_SS316_SUPPORT = {
    "eps": (0.002001, 0.4097),
    "rate": (980.5, 3077.0),
    "tstar": (0.000064, 0.07994),
}
_SS316_BOX_RATE = (964.67, 4743.5)


@pytest.fixture
def parts():
    """A (network, parameter_layer) pair scaled over the SS316 box."""
    net = SeparableNetwork(branch_dims=(4, 4), coupling_dims=None)
    net.set_normalization(
        eps_range=_SS316_SUPPORT["eps"],
        edot_range=_SS316_BOX_RATE,
        Tstar_range=_SS316_SUPPORT["tstar"],
    )
    net.eval()
    layer = ParameterLayer(ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    }), edot_ref=2000.0)
    layer.eval()
    return net, layer


# ----------------------------------------------------------------------
# binned_rates
# ----------------------------------------------------------------------

class TestBinnedRates:

    def test_ss316_support_reproduces_the_mat224_grid(self):
        """The lattice the MAT_224 export sweeps, to the value.

        ``forward_predictions_page`` computes rate_lo = floor(min/500)
        * 500 and rate_hi = ceil(max/500) * 500 over the per-test mean
        rates.  Feeding this the same span must produce the same list,
        or the σ-vs-ε tab and the deliverable disagree about which
        rates exist.
        """
        assert binned_rates(980.5, 3077.0) == [
            500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0,
        ]

    def test_rounding_pushes_both_ends_outside_the_span(self):
        """The first and last slice are extrapolations by construction."""
        lo, hi = 980.5, 3077.0
        rates = binned_rates(lo, hi)
        assert rates[0] < lo
        assert rates[-1] > hi
        assert all(lo <= r <= hi for r in rates[1:-1])

    def test_exact_multiples_are_not_widened(self):
        span = binned_rates(1000.0, 3000.0)
        assert span[0] == 1000.0 and span[-1] == 3000.0

    def test_floored_at_one_step(self):
        """A sub-step span still yields a usable slice.

        The rate axis is log-scaled, so a lattice reaching zero has no
        meaning.  A quasi-static campaign collapses onto a single
        500 /s slice, which the consumer then marks as entirely
        extrapolated — degenerate but renderable, and honest.
        """
        assert binned_rates(20.0, 300.0) == [500.0]

    def test_custom_step(self):
        rates = binned_rates(980.5, 2100.0, 250.0)
        assert rates[0] == 750.0 and rates[-1] == 2250.0
        assert all(
            b - a == pytest.approx(250.0)
            for a, b in zip(rates, rates[1:])
        )

    @pytest.mark.parametrize("step", [0.0, -500.0])
    def test_non_positive_step_raises(self, step):
        with pytest.raises(ValueError, match="step must be positive"):
            binned_rates(980.5, 3077.0, step)


# ----------------------------------------------------------------------
# sigma_vs_eps rate slices
# ----------------------------------------------------------------------

class TestRateSlices:

    def _rate_columns(self, path):
        with open(path, newline="") as f:
            header = next(csv.reader(f))
        return sorted(
            float(c.removeprefix("sigma_nn_"))
            for c in header if c.startswith("sigma_nn_")
        )

    def test_slices_come_from_the_support_not_the_grid(self, parts, tmp_path):
        """Binning follows the support span, not the wider grid range.

        The grid deliberately overshoots so the tab can show the
        extrapolated shoulders; binning over it would invent slices at
        rates nothing supports and no export tabulates.
        """
        net, layer = parts
        sg = SurfaceGenerator(
            net, layer, tmp_path, "cpu", support=_SS316_SUPPORT,
        )
        sg.generate_all(
            eps_range=(0.0, 0.41),
            edot_range=(218.0, 4743.5),   # grid, wider than support
            Tstar_range=(0.0, 0.08),
        )
        assert self._rate_columns(tmp_path / "surfaces" / "sigma_vs_eps.csv") == [
            500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0,
        ]

    def test_no_support_falls_back_to_the_grid_range(self, parts, tmp_path):
        net, layer = parts
        sg = SurfaceGenerator(net, layer, tmp_path, "cpu")
        sg.generate_all(
            eps_range=(0.0, 0.41), edot_range=(980.5, 3077.0),
            Tstar_range=(0.0, 0.08),
        )
        assert self._rate_columns(tmp_path / "surfaces" / "sigma_vs_eps.csv") == [
            500.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0,
        ]

    def test_rate_step_none_restores_log_spacing(self, parts, tmp_path):
        """The historical five log-spaced slices remain reachable."""
        net, layer = parts
        sg = SurfaceGenerator(
            net, layer, tmp_path, "cpu", support=_SS316_SUPPORT,
        )
        sg.generate_all(
            eps_range=(0.0, 0.41), edot_range=(218.0, 4743.5),
            Tstar_range=(0.0, 0.08), rate_step=None,
        )
        rates = self._rate_columns(tmp_path / "surfaces" / "sigma_vs_eps.csv")
        assert len(rates) == 5
        assert rates[0] == pytest.approx(218.0, rel=1e-3)
        assert rates[-1] == pytest.approx(4743.5, rel=1e-3)
        # Log-spaced, so the ratios are constant — that is what makes
        # the values land on 218 / 471 / 1018 rather than a lattice.
        ratios = [b / a for a, b in zip(rates, rates[1:])]
        assert all(r == pytest.approx(ratios[0], rel=1e-3) for r in ratios)


# ----------------------------------------------------------------------
# surface_domain.json
# ----------------------------------------------------------------------

class TestDomainSidecar:

    def _write(self, parts, tmp_path, **kwargs):
        net, layer = parts
        sg = SurfaceGenerator(
            net, layer, tmp_path, "cpu",
            support=kwargs.pop("support", _SS316_SUPPORT),
            stage=kwargs.pop("stage", "best_clean"),
            epoch=kwargs.pop("epoch", 7092),
        )
        sg.write_domain(
            eps_range=(0.0, 0.41), edot_range=(218.0, 4743.5),
            Tstar_range=(0.0, 0.08), Tstar_ref=0.04, **kwargs,
        )
        with open(tmp_path / "surfaces" / "surface_domain.json") as f:
            return json.load(f)

    def test_generate_all_writes_it(self, parts, tmp_path):
        net, layer = parts
        SurfaceGenerator(net, layer, tmp_path, "cpu").generate_all(
            eps_range=(0.0, 0.41), edot_range=(980.5, 3077.0),
            Tstar_range=(0.0, 0.08),
        )
        assert (tmp_path / "surfaces" / "surface_domain.json").exists()

    def test_records_stage_and_epoch(self, parts, tmp_path):
        payload = self._write(parts, tmp_path)
        assert payload["stage"] == "best_clean"
        assert payload["epoch"] == 7092

    def test_box_comes_from_the_network(self, parts, tmp_path):
        payload = self._write(parts, tmp_path)
        lo, hi = payload["box"]["rate"]
        assert lo == pytest.approx(_SS316_BOX_RATE[0], rel=1e-4)
        assert hi == pytest.approx(_SS316_BOX_RATE[1], rel=1e-4)

    def test_supported_is_the_intersection(self, parts, tmp_path):
        """Both constraints bind, and on different edges.

        The rate floor comes from the support (980.5 > the box's
        964.67) and the ceiling from the support too (3077.0 < the
        box's 4743.5) — the box is wider on both sides here, which is
        exactly why a box-only rule would leave a 3500 /s slice
        unmarked.
        """
        payload = self._write(parts, tmp_path)
        lo, hi = payload["supported"]["rate"]
        assert lo == pytest.approx(980.5, rel=1e-4)
        assert hi == pytest.approx(3077.0, rel=1e-4)

    def test_supported_takes_the_box_edge_when_it_binds(self, parts, tmp_path):
        """A support span wider than the box is clipped to the box."""
        payload = self._write(
            parts, tmp_path,
            support={**_SS316_SUPPORT, "rate": (100.0, 9000.0)},
        )
        lo, hi = payload["supported"]["rate"]
        assert lo == pytest.approx(_SS316_BOX_RATE[0], rel=1e-4)
        assert hi == pytest.approx(_SS316_BOX_RATE[1], rel=1e-4)

    def test_no_support_leaves_the_box_alone(self, parts, tmp_path):
        payload = self._write(parts, tmp_path, support=None)
        assert payload["support"] is None
        assert payload["supported"]["rate"] == payload["box"]["rate"]

    def test_unnormalized_network_still_writes_a_sidecar(self, tmp_path):
        """No box is not a failure — the support span alone still marks.

        ``SeparableNetwork.get_normalization`` raises until
        ``set_normalization`` runs.  A caller holding such a network
        (a hand-built one in a test, a checkpoint whose buffers went
        missing) should still get a usable sidecar rather than an
        exception out of a diagnostic writer.
        """
        net = SeparableNetwork(branch_dims=(4, 4), coupling_dims=None)
        layer = ParameterLayer(ParameterBounds(bounds={
            "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
            "C": (0.001, 0.1), "m": (0.5, 2.0),
        }), edot_ref=2000.0)
        sg = SurfaceGenerator(
            net, layer, tmp_path, "cpu", support=_SS316_SUPPORT,
        )
        sg.write_domain(
            eps_range=(0.0, 0.41), edot_range=(218.0, 4743.5),
            Tstar_range=(0.0, 0.08),
        )
        with open(tmp_path / "surfaces" / "surface_domain.json") as f:
            payload = json.load(f)
        assert payload["box"] is None
        assert payload["supported"]["rate"] == pytest.approx(
            [980.5, 3077.0], rel=1e-4,
        )

    def test_grid_and_rate_step_recorded(self, parts, tmp_path):
        payload = self._write(parts, tmp_path)
        assert payload["grid"]["rate"] == [218.0, 4743.5]
        assert payload["rate_step"] == 500.0
        assert payload["tstar_ref"] == pytest.approx(0.04)


# ----------------------------------------------------------------------
# EnsembleSurfaceGenerator
# ----------------------------------------------------------------------

class _LinearNet:
    """Stand-in member network: σ = offset + 10·ε + 0.001·ε̇ + 5·T*.

    Linear in every input so the pointwise median across members is
    exactly the middle member's plane, and every partial derivative is
    a known constant — which is what lets the aggregation be asserted
    to the value instead of "looks plausible".  Differentiable, so the
    sensitivity path exercises real autograd.
    """

    def __init__(self, offset, box=None):
        self.offset = float(offset)
        self.box = box

    def eval(self):
        return self

    def __call__(self, eps, edot, Ts):
        return self.offset + 10.0 * eps + 0.001 * edot + 5.0 * Ts

    def get_normalization(self):
        if self.box is None:
            raise RuntimeError("no box")
        return self.box


#: Consensus vector + context for the analytic side of the ensemble
#: surfaces.  m pinned at 1.0 — the campaign convention.
_CONSENSUS = {"A": 300.0, "B": 100.0, "n": 0.5, "C": 0.01, "m": 1.0}
_CTX = ModelContext(edot_ref=2000.0)


class TestEnsembleSurfaceGenerator:

    _GRID = dict(
        eps_range=(0.0, 0.4), edot_range=(1000.0, 3000.0),
        Tstar_range=(0.0, 0.08),
    )

    def _members(self):
        """Three members whose pointwise median is the offset-200 plane."""
        boxes = [
            ((0.0, 0.40), (900.0, 4500.0), (0.0, 0.080)),
            ((0.001, 0.41), (1000.0, 4700.0), (0.0, 0.090)),
            ((0.0005, 0.42), (950.0, 4600.0), (0.0, 0.085)),
        ]
        return [
            _LinearNet(offset, box)
            for offset, box in zip((100.0, 200.0, 300.0), boxes)
        ]

    def _generate(self, tmp_path, networks=None, **over):
        gen = EnsembleSurfaceGenerator(
            networks if networks is not None else self._members(),
            _CONSENSUS, JOHNSON_COOK, tmp_path, ctx=_CTX,
            stage=over.pop("stage", "best_clean"),
            **over,
        )
        gen.generate_all(**self._GRID)
        return tmp_path / "surfaces"

    def test_empty_member_list_raises(self, tmp_path):
        with pytest.raises(ValueError, match="at least one member"):
            EnsembleSurfaceGenerator([], _CONSENSUS, JOHNSON_COOK, tmp_path)

    def test_writes_the_same_file_set_as_the_single_generator(self, tmp_path):
        surf = self._generate(tmp_path)
        for name in (
            "sigma_vs_eps.csv", "sigma_vs_edot.csv",
            "residual_surface.csv", "sensitivity.csv",
            "surface_domain.json",
        ):
            assert (surf / name).exists(), name

    def test_nn_columns_are_the_pointwise_median(self, tmp_path):
        """The NN surface is the median plane, not any single member.

        With member offsets 100 / 200 / 300 and shared slopes, the
        per-point median is exactly the offset-200 plane — so every
        ``sigma_nn`` value in the residual grid must reproduce it.
        """
        surf = self._generate(tmp_path)
        tstar_ref = 0.04  # midpoint of the T* range
        with open(surf / "residual_surface.csv", newline="") as f:
            for row in csv.DictReader(f):
                eps = float(row["strain"])
                edot = float(row["strain_rate"])
                expected = 200.0 + 10.0 * eps + 0.001 * edot + 5.0 * tstar_ref
                assert float(row["sigma_nn"]) == pytest.approx(
                    expected, rel=1e-4,
                )

    def test_model_column_is_the_consensus_vector_no_nn(self, tmp_path):
        """``sigma_jc`` re-evaluates ``stress_np`` at the consensus θ."""
        surf = self._generate(tmp_path)
        with open(surf / "residual_surface.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        eps = np.array([float(r["strain"]) for r in rows])
        edot = np.array([float(r["strain_rate"]) for r in rows])
        expected = JOHNSON_COOK.stress_np(
            _CONSENSUS, eps, edot, np.full_like(eps, 0.04), _CTX,
        )
        got = np.array([float(r["sigma_jc"]) for r in rows])
        np.testing.assert_allclose(got, expected, rtol=1e-4)

    def test_residual_is_median_nn_minus_consensus_model(self, tmp_path):
        surf = self._generate(tmp_path)
        with open(surf / "residual_surface.csv", newline="") as f:
            for row in csv.DictReader(f):
                assert float(row["residual"]) == pytest.approx(
                    float(row["sigma_nn"]) - float(row["sigma_jc"]),
                    abs=1e-6,
                )

    def test_sidecar_box_is_the_member_intersection(self, tmp_path):
        """Per axis: max of the lows, min of the highs."""
        surf = self._generate(tmp_path)
        with open(surf / "surface_domain.json") as f:
            payload = json.load(f)
        assert payload["box"]["eps"] == pytest.approx([0.001, 0.40])
        assert payload["box"]["rate"] == pytest.approx([1000.0, 4500.0])
        assert payload["box"]["tstar"] == pytest.approx([0.0, 0.080])

    def test_sidecar_carries_ensemble_size_and_stage(self, tmp_path):
        surf = self._generate(tmp_path)
        with open(surf / "surface_domain.json") as f:
            payload = json.load(f)
        assert payload["ensemble_size"] == 3
        assert payload["stage"] == "best_clean"

    def test_sensitivity_partials_are_the_member_median(self, tmp_path):
        """Known slopes: ∂σ/∂ε = 10, ∂σ/∂ε̇ = 0.001, ∂σ/∂T* = 5.

        Every member shares them, so their median must reproduce them
        exactly — and the model partials must NOT equal them (they
        come from the consensus analytic surface, a different shape).
        """
        surf = self._generate(tmp_path)
        with open(surf / "sensitivity.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows, "sensitivity.csv is empty"
        for row in rows:
            assert float(row["dsigma_deps_nn"]) == pytest.approx(10.0, rel=1e-4)
            assert float(row["dsigma_dedot_nn"]) == pytest.approx(0.001, rel=1e-3)
            assert float(row["dsigma_dTstar_nn"]) == pytest.approx(5.0, rel=1e-4)
        # JC hardening slope B·n·ε^(n−1) is strain-dependent — a
        # constant 10 would mean the NN hook leaked into the model side.
        eps_slopes = {float(r["dsigma_deps_jc"]) for r in rows}
        assert len(eps_slopes) > 1

    def test_real_member_networks_go_through_end_to_end(self, tmp_path):
        """Three real SeparableNetworks (distinct seeds) also work.

        The stubs pin the math; this pins the integration — real
        members exercise ``get_normalization`` buffers and the actual
        forward signature.
        """
        networks = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            net = SeparableNetwork(branch_dims=(4, 4), coupling_dims=None)
            net.set_normalization(
                eps_range=_SS316_SUPPORT["eps"],
                edot_range=_SS316_BOX_RATE,
                Tstar_range=_SS316_SUPPORT["tstar"],
            )
            networks.append(net)
        surf = self._generate(
            tmp_path, networks=networks, support=_SS316_SUPPORT,
        )
        with open(surf / "surface_domain.json") as f:
            payload = json.load(f)
        assert payload["ensemble_size"] == 3
        # Identical boxes intersect to themselves.
        assert payload["box"]["rate"] == pytest.approx(
            list(_SS316_BOX_RATE), rel=1e-4,
        )


# ----------------------------------------------------------------------
# The marked region is where NN and the analytic surface diverge
# ----------------------------------------------------------------------

class TestMarkingTracksDivergence:

    def test_sub_support_rates_reach_the_edot_csv(self, parts, tmp_path):
        """σ-vs-ε̇ still samples below the floor — that is the point.

        The tab exists to show extrapolation behaviour, so the grid
        must reach into the unsupported shoulder; the consumer shades
        it rather than the generator omitting it.  On SS316 roughly
        half the 50-point rate axis sits below the sustained floor.
        """
        net, layer = parts
        sg = SurfaceGenerator(
            net, layer, tmp_path, "cpu", support=_SS316_SUPPORT,
        )
        sg.generate_all(
            eps_range=(0.0, 0.41), edot_range=(218.0, 4743.5),
            Tstar_range=(0.0, 0.08),
        )
        with open(tmp_path / "surfaces" / "sigma_vs_edot.csv", newline="") as f:
            rates = [float(r["strain_rate"]) for r in csv.DictReader(f)]
        below = [r for r in rates if r < _SS316_SUPPORT["rate"][0]]
        assert len(below) > 0.3 * len(rates)
        assert min(rates) == pytest.approx(218.0, rel=1e-3)

    def test_heatmap_grid_spans_both_shoulders(self, parts, tmp_path):
        """The residual grid reaches below the support on both axes.

        Strain as well as rate: the low-strain shoulder was never
        shaded before this change, and it is where the elastic-capped
        residual is least constrained.
        """
        net, layer = parts
        sg = SurfaceGenerator(
            net, layer, tmp_path, "cpu", support=_SS316_SUPPORT,
        )
        sg.generate_all(
            eps_range=(0.0, 0.41), edot_range=(218.0, 4743.5),
            Tstar_range=(0.0, 0.08),
        )
        with open(tmp_path / "surfaces" / "residual_surface.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        eps = np.array([float(r["strain"]) for r in rows])
        rate = np.array([float(r["strain_rate"]) for r in rows])
        assert eps.min() < _SS316_SUPPORT["eps"][0]
        assert rate.min() < _SS316_SUPPORT["rate"][0]
        assert rate.max() > _SS316_SUPPORT["rate"][1]
