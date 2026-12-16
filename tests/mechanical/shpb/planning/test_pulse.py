"""Tests for dynamat.mechanical.shpb.planning.pulse: the travel of a planned ``StrikerPulse``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.planning import bar_end_travel
from dynamat.models.calibration.pinn.forward.inputs import StrikerPulse

C = 5000.0


def _pulse(velocity=20.0, length=0.4572, rise=30e-6, fall=50e-6, lead=40e-6):
    pulse = StrikerPulse(v_striker=velocity, L_striker=length, bar_wave_speed=C,
                         rise_time=rise, fall_time=fall)
    time = np.linspace(-lead, pulse.duration + lead, 20001)
    return time, np.array([pulse(t) for t in time])


class TestBarEndTravel:
    @pytest.mark.parametrize("rise, fall", [(30e-6, 50e-6), (5e-6, 5e-6), (100e-6, 150e-6)])
    def test_the_whole_pulse_moves_the_end_by_v_l_over_c(self, rise, fall):
        """The striker's momentum: a shaper moves the edges, not the area."""
        travel = bar_end_travel(*_pulse(rise=rise, fall=fall), C)
        assert travel.whole == pytest.approx(20.0 * 0.4572 / C, rel=1e-3)

    @pytest.mark.parametrize("fall", [5e-6, 50e-6, 150e-6])
    def test_up_to_the_fall(self, fall):
        """The plateau's end, plus the cosine fall down to 85 %."""
        travel = bar_end_travel(*_pulse(fall=fall), C)
        down = np.arccos(2 * 0.85 - 1) / np.pi          # share of the fall
        eps, width = 20.0 / (2 * C), 2 * 0.4572 / C
        expected = C * eps * (width - fall / 2 + fall * (
            down / 2 + np.sin(np.pi * down) / (2 * np.pi)))
        assert travel.to_fall == pytest.approx(expected, rel=1e-3)

    def test_either_sign_and_no_pulse(self):
        time, strain = _pulse()
        assert bar_end_travel(time, -strain, C) == bar_end_travel(time, strain, C)
        assert bar_end_travel(time, np.zeros_like(time), C) is None

    def test_recorded_signal(self, ss316_0040_processed_parquet):
        """SS316-0040: the lab set the trap 2.50 mm from the bar end."""
        frame = pd.read_parquet(ss316_0040_processed_parquet,
                                columns=["time_windowed", "incident_windowed"])
        travel = bar_end_travel(frame.time_windowed.to_numpy() * 1e-3,
                                frame.incident_windowed.to_numpy(), 4924.0)
        assert travel.to_fall == pytest.approx(2.50e-3, rel=0.05)
        assert travel.to_fall < travel.whole < 31.6 * 0.4572 / 4924.0
