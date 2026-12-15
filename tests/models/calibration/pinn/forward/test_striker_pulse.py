"""Tests for :class:`StrikerPulse`, the planned incident pulse."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from dynamat.models.calibration.pinn.forward.inputs import StrikerPulse

V, L, C = 20.0, 0.3, 5000.0
EPS, WIDTH = V / (2 * C), 2 * L / C   # 2e-3, 120 us
RAMPS = [(0.0, 0.0), (30e-6, 30e-6), (30e-6, 60e-6), (100e-6, 80e-6)]


def _sampled(rise, fall):
    pulse = StrikerPulse(V, L, C, rise_time=rise, fall_time=fall)
    t = np.linspace(-10e-6, pulse.duration + 10e-6, 20001)
    return pulse, t, np.array([pulse(x) for x in t])


@pytest.mark.parametrize("rise, fall", RAMPS)
class TestShape:
    def test_impulse_is_the_strikers_momentum(self, rise, fall):
        """The ramps stretch the pulse; they do not change its area."""
        _, t, eps = _sampled(rise, fall)
        area = np.sum((eps[1:] + eps[:-1]) / 2 * np.diff(t))
        assert area == pytest.approx(EPS * WIDTH, rel=1e-3)

    def test_width_at_half_height(self, rise, fall):
        _, t, eps = _sampled(rise, fall)
        above = t[eps >= 0.5 * EPS]
        assert above[-1] - above[0] == pytest.approx(WIDTH, rel=1e-3)

    def test_plateau_is_v_over_2c(self, rise, fall):
        _, _, eps = _sampled(rise, fall)
        assert eps.max() == pytest.approx(EPS)

    def test_zero_after_its_duration(self, rise, fall):
        pulse, _, _ = _sampled(rise, fall)
        assert pulse(pulse.duration * 1.0001) == 0.0


class TestRamps:
    def test_fall_defaults_to_the_rise(self):
        assert StrikerPulse(V, L, C, rise_time=20e-6).fall_time == 20e-6

    def test_ramps_longer_than_the_pulse_are_scaled_and_reported(self, caplog):
        with caplog.at_level(logging.WARNING):
            pulse = StrikerPulse(V, L, C, rise_time=200e-6, fall_time=100e-6)
        assert "scaling transitions" in caplog.text
        assert pulse.T_plateau == pytest.approx(0.0, abs=1e-12)
        assert pulse.rise_time == pytest.approx(2 * pulse.fall_time)
        assert (pulse.rise_time + pulse.fall_time) / 2 == pytest.approx(WIDTH)
