"""Unit tests for dynamat.mechanical.shpb.core.bar_echo.

``measure_echo_speed`` reads a bar's wave speed from the delay between
the two passes of one pulse at one gauge, ``c = 2 L / lag``.  The traces
here are built from a known speed, so every expected value is the one the
trace was made with, not a re-run of the function.

Validates that:
- The speed is recovered to a small fraction of one sample's worth, for a
  lag that is not a whole number of samples.
- Neither the echo's attenuation, the trace's baseline, its polarity nor
  its unit moves the value.
- The tensile reflection between the two passes (opposite sign) is not
  taken for the echo, whatever its size.
- The value follows the bar length given, and the uncertainty is the
  length's and one sample of timing in quadrature.
- ``EchoNotFound`` (a ``ValueError``) names the reason: a window outside
  the trace, a window without a pulse, a record that ends before the
  echo, no echo in the band, an echo whose shape is not the pulse's.
- A non-positive length, interval or reference speed is a plain
  ``ValueError``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dynamat.mechanical.shpb.core.bar_echo import (
    ECHO_SPEED_BAND,
    MIN_ECHO_CORRELATION,
    EchoNotFound,
    measure_echo_speed,
)

_DT = 50e-9                # s
_LENGTH = 1.8288           # m, the C350 transmission bar
_SPEED = 4921.3            # m/s the traces are made with
_START = 200e-6            # s, first pass
_DURATION, _RISE = 185e-6, 25e-6
_N = 30_000                # 1.5 ms
_WINDOW = (3_600, 8_400)   # 180-420 us: the first pass and a margin


def _pulse(t: np.ndarray, start: float, duration: float = _DURATION, rise: float = _RISE) -> np.ndarray:
    """A unit trapezoid with raised-cosine edges, sampled at any real start time."""
    up = np.clip((t - start) / rise, 0, 1)
    down = np.clip((start + duration - t) / rise, 0, 1)
    return 0.5 * (1 - np.cos(np.pi * np.minimum(up, down)))


def _trace(speed: float = _SPEED, echo: float = 0.9, tension: float = 0.95, n: int = _N,
           offset: float = 0.0, amplitude: float = -1.2, noise: float = 0.002) -> np.ndarray:
    """First pass, tensile reflection (half way) and echo of one pulse on a noisy baseline."""
    t = np.arange(n) * _DT
    lag = 2 * _LENGTH / speed
    shape = _pulse(t, _START) - tension * _pulse(t, _START + 0.5 * lag) + echo * _pulse(t, _START + lag)
    return offset + amplitude * shape + noise * np.random.default_rng(7).standard_normal(n)


def _measure(trace, window=_WINDOW, **kw):
    kw = {"bar_length": _LENGTH, "sampling_interval": _DT, "reference_speed": 4953.3, **kw}
    return measure_echo_speed(trace, window, **kw)


class TestValue:

    @pytest.mark.parametrize("speed", [4880.0, 4921.3, 4990.7])
    def test_recovers_the_speed_below_a_sample(self, speed):
        """One sample is 0.33 m/s here; the parabola through the peak does better."""
        echo = _measure(_trace(speed))
        one_sample = speed * _DT / (2 * _LENGTH / speed)
        assert echo.speed == pytest.approx(speed, abs=0.5 * one_sample)
        assert echo.lag == pytest.approx(2 * _LENGTH / speed, abs=0.5 * _DT)
        assert echo.correlation > 0.99

    @pytest.mark.parametrize("kw", [
        {"echo": 0.55}, {"offset": 0.4}, {"amplitude": 1.2}, {"amplitude": -6e-4, "noise": 1e-6},
    ], ids=["attenuated echo", "baseline offset", "other polarity", "strain units"])
    def test_what_does_not_move_it(self, kw):
        assert _measure(_trace(**kw)).speed == pytest.approx(_SPEED, abs=0.3)

    def test_the_tensile_reflection_is_not_the_echo(self):
        """Larger than the echo, of the opposite sign."""
        assert _measure(_trace(echo=0.5, tension=1.4)).speed == pytest.approx(_SPEED, abs=0.5)

    def test_scales_with_the_bar_length(self):
        """1 mm on this bar is 2.7 m/s: the length is the one systematic."""
        trace = _trace()
        assert (_measure(trace, bar_length=_LENGTH + 1e-3).speed - _measure(trace).speed
                == pytest.approx(_SPEED * 1e-3 / _LENGTH, abs=1e-3))


class TestUncertainty:

    def test_length_and_one_sample_in_quadrature(self):
        echo = _measure(_trace(), bar_length_unc=0.5e-3)
        assert echo.uncertainty == pytest.approx(
            echo.speed * math.hypot(0.5e-3 / _LENGTH, _DT / echo.lag), rel=1e-12)

    def test_timing_alone_by_default(self):
        echo = _measure(_trace())
        assert echo.uncertainty == pytest.approx(echo.speed * _DT / echo.lag, rel=1e-12)


class TestNoEcho:

    @pytest.mark.parametrize("window", [(-1, 100), (500, 500), (0, _N + 1)])
    def test_window_outside_the_trace(self, window):
        with pytest.raises(EchoNotFound, match="not inside"):
            _measure(_trace(), window)

    def test_window_without_a_pulse(self):
        with pytest.raises(EchoNotFound, match="no pulse"):
            _measure(np.zeros(_N))

    def test_the_record_ends_before_the_echo(self):
        with pytest.raises(EchoNotFound, match="before its echo"):
            _measure(_trace(n=12_000))

    def test_an_echo_outside_the_band_is_refused(self):
        """A bar far from its catalog speed: no value, not the band's edge."""
        with pytest.raises(EchoNotFound):
            _measure(_trace(_SPEED), reference_speed=_SPEED * (1 + 2 * ECHO_SPEED_BAND))

    def test_another_shape_is_not_the_pulses_echo(self):
        """The incident bar's case: its far end meets the momentum trap, and what returns is another pulse."""
        t = np.arange(_N) * _DT
        trace = _pulse(t, _START) + 0.5 * _pulse(t, _START + 2 * _LENGTH / _SPEED + 60e-6, 50e-6, 20e-6)
        with pytest.raises(EchoNotFound, match=f"edge|below {MIN_ECHO_CORRELATION}"):
            _measure(trace)

    def test_is_a_value_error(self):
        """Callers that skip a test on ValueError skip this one too."""
        assert issubclass(EchoNotFound, ValueError)


@pytest.mark.parametrize("name", ["bar_length", "sampling_interval", "reference_speed"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_non_positive_inputs(name, value):
    with pytest.raises(ValueError, match="positive") as caught:
        _measure(_trace(), **{name: value})
    assert not isinstance(caught.value, EchoNotFound)
