"""Tests for dynamat.mechanical.shpb.planning.pulse.

The measured numbers must give back the planned pulse they go into, so the
round trip runs through the solver's own ``StrikerPulse``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.planning import (
    bar_end_travel, measure_incident_pulse, trap_closed, trap_share,
)
from dynamat.models.calibration.pinn.forward.inputs import StrikerPulse

C = 5000.0


def _pulse(velocity=20.0, length=0.4572, rise=30e-6, fall=50e-6, lead=40e-6):
    pulse = StrikerPulse(v_striker=velocity, L_striker=length, bar_wave_speed=C,
                         rise_time=rise, fall_time=fall)
    time = np.linspace(-lead, pulse.duration + lead, 20001)
    return time, np.array([pulse(t) for t in time])


class TestMeasureIncidentPulse:
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_gives_back_a_generated_pulse(self, sign):
        time, strain = _pulse()
        measured = measure_incident_pulse(time, sign * strain)
        assert measured.strain == pytest.approx(20.0 / (2 * C), rel=1e-6)
        assert measured.rise_time == pytest.approx(30e-6, rel=0.01)
        assert measured.fall_time == pytest.approx(50e-6, rel=0.01)

    def test_overshoot_does_not_raise_the_plateau(self):
        time, strain = _pulse(rise=5e-6, fall=5e-6)
        spike = 0.3 * strain.max() * np.exp(-((time - 10e-6) / 3e-6) ** 2)
        assert measure_incident_pulse(time, strain + spike).strain == pytest.approx(
            strain.max(), rel=1e-3)

    def test_missing_samples_are_skipped(self):
        time, strain = _pulse()
        padded = np.append(strain, [np.nan] * 5)
        measured = measure_incident_pulse(np.append(time, [np.nan] * 5), padded)
        assert measured == measure_incident_pulse(time, strain)

    @pytest.mark.parametrize("strain", [np.zeros(50), np.full(50, np.nan), np.array([])])
    def test_no_pulse(self, strain):
        assert measure_incident_pulse(np.arange(strain.size) * 1e-6, strain) is None

    def test_recorded_signal(self, ss316_0040_processed_parquet):
        """SS316-0040: 18 in striker at 75 psi, about 32 m/s."""
        frame = pd.read_parquet(ss316_0040_processed_parquet,
                                columns=["time_windowed", "incident_windowed"])
        measured = measure_incident_pulse(
            frame.time_windowed.to_numpy() * 1e-3, frame.incident_windowed.to_numpy())
        assert 2 * 4924.0 * measured.strain == pytest.approx(31.6, abs=0.3)
        assert 10e-6 < measured.rise_time < measured.fall_time < 120e-6


class TestTrapShare:
    @pytest.mark.parametrize("trap, share", [
        (None, 1.0),
        ("dyn:MomentumTrap_TailoredGap", 1.0),
        ("dyn:MomentumTrap_Full", 2 / 3),
        ("https://dynamat.utep.edu/ontology#MomentumTrap_Full", 2 / 3),
    ])
    def test_share(self, trap, share):
        assert trap_share(trap) == pytest.approx(share)
        assert trap_closed(trap) is (share < 1.0)

    def test_the_closed_trap_is_in_the_ontology(self, ontology_manager):
        """The rule keys on an individual's name: a rename must show here."""
        traps = [str(uri) for uri in ontology_manager.get_all_individuals("dyn:MomentumTrap")]
        assert sorted({trap_share(uri) for uri in traps}) == pytest.approx([2 / 3, 1.0])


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
