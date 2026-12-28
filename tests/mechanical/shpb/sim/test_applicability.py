"""Tests for the check of a simulation's loading signal against its card's ranges.

The deck imposes a deformation velocity; the card was trained on strain
rate.  ``kinematic_history`` turns one into the other, ``boundary_warnings``
checks a processed file's signal (with its T*) by the shared rule, and
``deck_comment`` writes what the deck's ``$`` header says.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.planning import catalog as catalog_mod
from dynamat.mechanical.shpb.sim.applicability import (
    boundary_warnings,
    deck_comment,
    kinematic_history,
)
from dynamat.models.calibration.io.applicability import ApplicabilityRanges

#: The SS316 Ensemble 004 card's ranges (2026-12-27).
_SS316 = ApplicabilityRanges(
    strain=(0.002000946, 0.4096731),
    strain_rate=(218.3141, 4743.475),
    tstar=(6.368e-05, 0.0799448),
)
_HEIGHT_MM = 6.5
_MELTING_POINT_K = 1648.0


def _processed(tmp_path, velocity, *, atr_end=None, name="X_SHPBTest_processed.csv"):
    """A processed file with a trapezoid pulse: rise 20 us, plateau to 150 us, fall 20 us."""
    time_ms = np.linspace(-0.01, 0.2, 421)
    t_us = time_ms * 1e3
    shape = np.clip(np.minimum(t_us / 20.0, (170.0 - t_us) / 20.0), 0.0, 1.0)
    frame = {
        "time_windowed": time_ms,
        "deformation_velocity": velocity * shape,
        "true_stress_1w": 500.0 * shape,
    }
    if atr_end is not None:
        frame["adiabatic_temp_rise_1w"] = atr_end * np.clip(t_us / 150.0, 0.0, 1.0)
    path = tmp_path / name
    pd.DataFrame(frame).to_csv(path, index=False)
    return path


@pytest.fixture
def melting_point(monkeypatch):
    """The material's melting point, without a catalog."""
    monkeypatch.setattr(
        catalog_mod, "read_si",
        lambda om, uri, *names: {"hasMeltingPoint": _MELTING_POINT_K})


class TestKinematicHistory:

    def test_constant_velocity(self):
        time_s = np.linspace(0.0, 100e-6, 1001)
        strain, rate = kinematic_history(time_s, np.full_like(time_s, 10.0), 6.5e-3)
        length = 6.5e-3 - 10.0 * time_s
        np.testing.assert_allclose(strain, np.log(6.5e-3 / length), rtol=1e-9)
        np.testing.assert_allclose(rate, 10.0 / length, rtol=1e-9)
        assert rate[0] == pytest.approx(1538.5, rel=1e-4)

    def test_the_sign_does_not_matter(self):
        time_s = np.linspace(0.0, 50e-6, 11)
        forward = kinematic_history(time_s, np.full_like(time_s, 10.0), 6.5e-3)
        backward = kinematic_history(time_s, np.full_like(time_s, -10.0), 6.5e-3)
        np.testing.assert_allclose(forward, backward)

    def test_no_length_left_is_nan(self):
        time_s = np.linspace(0.0, 1e-3, 11)
        strain, rate = kinematic_history(time_s, np.full_like(time_s, 10.0), 6.5e-3)
        assert np.isfinite(strain[:6]).all()
        assert np.isnan(strain[7:]).all() and np.isnan(rate[7:]).all()


class TestBoundaryWarnings:

    def test_a_test_inside_the_card_is_quiet(self, tmp_path, ontology_manager, melting_point):
        path = _processed(tmp_path, 10.0, atr_end=60.0)
        assert boundary_warnings(ontology_manager, _SS316, path, _HEIGHT_MM, "dyn:X") == ()

    def test_a_fast_signal_says_so(self, tmp_path, ontology_manager):
        path = _processed(tmp_path, 40.0)
        warnings = boundary_warnings(ontology_manager, _SS316, path, _HEIGHT_MM, "dyn:X")
        assert [w.split(" reaches")[0] for w in warnings] == ["The strain", "The strain rate"]
        assert "above the card's range of 218.3-4743 /s" in warnings[1]

    def test_tstar_from_the_files_temperature_rise(
        self, tmp_path, ontology_manager, melting_point,
    ):
        # 271 K over a 1648 K melting point and the loader's 293 K room: T* 0.2.
        path = _processed(tmp_path, 10.0, atr_end=271.0)
        warnings = boundary_warnings(ontology_manager, _SS316, path, _HEIGHT_MM, "dyn:X")
        assert len(warnings) == 1 and warnings[0].startswith("T* reaches 0.2 on")

    def test_without_a_melting_point_tstar_is_unchecked(
        self, tmp_path, ontology_manager, monkeypatch,
    ):
        monkeypatch.setattr(
            catalog_mod, "read_si", lambda om, uri, *names: {"hasMeltingPoint": None})
        path = _processed(tmp_path, 10.0, atr_end=271.0)
        assert boundary_warnings(ontology_manager, _SS316, path, _HEIGHT_MM, "dyn:X") == ()

    def test_nothing_to_check_against(self, tmp_path, ontology_manager):
        path = _processed(tmp_path, 40.0)
        assert boundary_warnings(ontology_manager, None, path, _HEIGHT_MM, "dyn:X") == ()
        assert boundary_warnings(
            ontology_manager, ApplicabilityRanges(), path, _HEIGHT_MM, "dyn:X") == ()
        assert boundary_warnings(ontology_manager, _SS316, path, None, "dyn:X") == ()

    def test_an_unreadable_file_warns_nothing(self, tmp_path, ontology_manager, caplog):
        missing = tmp_path / "missing_SHPBTest_processed.csv"
        assert boundary_warnings(ontology_manager, _SS316, missing, _HEIGHT_MM, "dyn:X") == ()
        assert "Could not check" in caplog.text


class TestDeckComment:

    def test_names_the_card_and_its_ranges(self):
        text = deck_comment("JCPINN_SS316_Ensemble_004", "dyn:Card", _SS316)
        lines = text.split("\n")
        assert lines[0] == " Material card: JCPINN_SS316_Ensemble_004"
        assert lines[1] == "   dyn:Card"
        assert " ".join(line.strip() for line in lines[2:4]) == (
            f"Trained over: {_SS316.describe()}")
        assert lines[4] == " The loading signal stays within them."
        assert all(len("$" + line) <= 80 for line in lines)

    def test_warnings_wrap_to_the_keyword_line(self):
        warning = ("The strain rate reaches 9800 /s on 85% of the loading window, "
                   "above the card's range of 218.3-4743 /s.")
        text = deck_comment("JCPINN_SS316_Ensemble_004", "dyn:Card", _SS316, (warning,))
        lines = text.split("\n")
        assert lines[4] == " Outside the card's ranges:"
        assert " ".join(line.strip() for line in lines[5:]) == warning
        assert all(len("$" + line) <= 80 for line in lines)

    def test_a_card_without_ranges_says_so(self):
        text = deck_comment("ZAPINN_SS316_001", None, None)
        assert text.split("\n") == [
            " Material card: ZAPINN_SS316_001",
            " Trained over: the card states no applicability ranges",
        ]

    def test_no_card_no_header(self):
        assert deck_comment(None, None, _SS316) is None
