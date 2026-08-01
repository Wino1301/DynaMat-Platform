"""Tests for dynamat.models.calibration.pinn.core.network.

``SeparableNetwork`` normalizes ``(ε, ε̇, T*)`` into ~[0,1] before the
three 1D branches see it, storing the box as the ``_input_min`` /
``_input_range`` buffers with the rate axis in ``ln`` space.

Scope here is the normalization box and its accessors — the branches,
coupling head and activation-stat hooks are exercised elsewhere
(``test__grad_utils``, the trainer tests).

Validates that:
- ``get_normalization`` round-trips ``set_normalization`` for a plain
  box, including the ``ln``/``exp`` transform on the rate axis.
- The documented clamps are visible through the getter rather than
  silently applied: a sub-1.0 rate floor reads back as ``1.0`` (the
  ``log(max(edot, 1.0))`` guard) and a zero-width axis reads back with
  the ``1e-8`` range floor instead of collapsing.
- Both ``forward`` and ``get_normalization`` raise ``RuntimeError``
  before ``set_normalization`` has been called, rather than returning
  a silently wrong box or dividing by ``None``.
- The box survives a ``state_dict`` round-trip, which is what
  ``load_constitutive_model`` relies on when it seeds dummy ranges and
  lets ``load_state_dict`` overwrite them.
- The getter reports the effective box after clamping, so a caller
  that sweeps ``get_normalization()`` never leaves the domain the
  branches were scaled against.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.network import (  # noqa: E402
    SeparableNetwork,
)


_EPS_RANGE = (0.0, 0.45)
_EDOT_RANGE = (500.0, 5000.0)
_TSTAR_RANGE = (0.0, 0.08)


@pytest.fixture
def net() -> SeparableNetwork:
    """A default-arch network with a plain, non-degenerate box set."""
    n = SeparableNetwork()
    n.set_normalization(_EPS_RANGE, _EDOT_RANGE, _TSTAR_RANGE)
    return n


class TestGetNormalization:
    """``get_normalization`` as the inverse of ``set_normalization``."""

    def test_round_trips_the_box(self, net):
        eps, edot, tstar = net.get_normalization()
        assert eps == pytest.approx(_EPS_RANGE)
        assert tstar == pytest.approx(_TSTAR_RANGE)
        # Rate axis survives the ln -> exp transform; float32 buffers
        # make this lossy well above double precision.
        assert edot == pytest.approx(_EDOT_RANGE, rel=1e-5)

    def test_rate_axis_is_stored_in_log_space(self, net):
        """The raw buffer is ln(rate) — the getter is what exponentiates."""
        raw_min = float(net._input_min[1])
        assert raw_min == pytest.approx(math.log(_EDOT_RANGE[0]), rel=1e-6)
        assert net.get_normalization()[1][0] == pytest.approx(
            math.exp(raw_min), rel=1e-6
        )

    def test_shape_is_three_min_max_pairs(self, net):
        box = net.get_normalization()
        assert len(box) == 3
        assert all(len(axis) == 2 for axis in box)
        assert all(isinstance(v, float) for axis in box for v in axis)


class TestClampsAreVisible:
    """The getter reports the *effective* box, not the requested one."""

    def test_sub_unit_rate_floor_reads_back_as_one(self):
        """``_compute_norm_buffers`` clamps the rate floor to 1.0 /s.

        Checkpoints trained before the sustained-rate envelope landed
        carry a floor at or below 1.0; the getter must surface the
        clamped value so a caller sweeping the box does not believe it
        covers rates the network never normalized against.
        """
        n = SeparableNetwork()
        n.set_normalization(_EPS_RANGE, (0.01, 5000.0), _TSTAR_RANGE)
        assert n.get_normalization()[1][0] == pytest.approx(1.0, rel=1e-6)

    def test_zero_width_axis_reads_back_with_the_range_floor(self):
        """A degenerate axis gets a 1e-8 width rather than collapsing.

        The recovered width is only order-1e-8, not exactly it: the
        buffers are float32, so ``hi = lo + 1e-8`` at ``lo = 0.05``
        lands on the neighbouring representable value.  What matters
        is that the axis stays non-degenerate, so downstream division
        by the range cannot blow up.
        """
        n = SeparableNetwork()
        n.set_normalization(_EPS_RANGE, _EDOT_RANGE, (0.05, 0.05))
        lo, hi = n.get_normalization()[2]
        assert lo == pytest.approx(0.05)
        assert hi > lo
        assert 0.0 < hi - lo < 1e-7


class TestUnsetNormalization:
    """Both the getter and ``forward`` refuse an unnormalized network."""

    def test_get_normalization_raises(self):
        with pytest.raises(RuntimeError, match="set_normalization"):
            SeparableNetwork().get_normalization()

    def test_forward_raises(self):
        n = SeparableNetwork()
        one = torch.tensor([0.1])
        with pytest.raises(RuntimeError, match="set_normalization"):
            n(one, torch.tensor([1000.0]), torch.tensor([0.0]))


class TestStateDictRoundTrip:
    """What ``load_constitutive_model`` depends on when restoring a run."""

    def test_box_survives_state_dict_transfer(self, net):
        restored = SeparableNetwork()
        # Dummy ranges make the buffers tensor-typed so load_state_dict
        # can assign into them — the same dance checkpoint.py performs.
        restored.set_normalization((0.0, 1.0), (1.0, 10.0), (0.0, 1.0))
        restored.load_state_dict(net.state_dict())

        # pytest.approx does not descend into nested tuples — flatten.
        flat = [v for axis in restored.get_normalization() for v in axis]
        expected = [v for axis in net.get_normalization() for v in axis]
        assert flat == pytest.approx(expected, rel=1e-6)

    def test_dummy_box_is_fully_overwritten(self, net):
        """The placeholder must not leak into the restored domain."""
        restored = SeparableNetwork()
        restored.set_normalization((0.0, 1.0), (1.0, 10.0), (0.0, 1.0))
        dummy = restored.get_normalization()
        restored.load_state_dict(net.state_dict())

        assert restored.get_normalization() != dummy
        assert restored.get_normalization()[1][1] == pytest.approx(
            _EDOT_RANGE[1], rel=1e-5
        )
