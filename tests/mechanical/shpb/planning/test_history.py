"""Tests for dynamat.mechanical.shpb.planning.history.

A small data tree is written to disk: records in the writer's layout, and
processed signals made with ``StrikerPulse`` at a known velocity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.planning import LaunchHistory, MissingCatalogValue
from dynamat.mechanical.shpb.planning import history as history_module
from dynamat.models.calibration.pinn.forward.inputs import StrikerPulse

DYN = "https://dynamat.utep.edu/ontology#"
PSI = 6894.757293168361

_RECORD = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:{name} a dyn:SHPBCompression ;
    dyn:hasIncidentBar dyn:PT_IncidentBar ;
{extra}    dyn:hasStrikerBar dyn:{striker} ;
    dyn:hasStrikerLaunchPressure [ a qudt:QuantityValue ;
            qudt:numericValue "{pressure}"^^xsd:double ;
            qudt:unit unit:{unit} ] ;
    dyn:hasTestDate "2026-10-01"^^xsd:date .
"""


def _signal(velocity: float) -> pd.DataFrame:
    pulse = StrikerPulse(v_striker=velocity, L_striker=0.4572, bar_wave_speed=5000.0)
    time = np.linspace(-20e-6, pulse.duration + 20e-6, 4001)
    return pd.DataFrame({
        "time_windowed": time * 1e3,
        "incident_windowed": [-pulse(t) for t in time],
        "transmitted_windowed": 0.0,
    })


class Tree:
    """Writes one specimen folder per shot."""

    def __init__(self, root):
        self.root = root

    def add(self, name, striker="PT_Striker18", pressure=30.0, unit="PSI",
            velocity=20.0, extra="", suffix=".parquet"):
        folder = self.root / name
        (folder / "processed").mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.ttl").write_text(_RECORD.format(
            name=name, striker=striker, pressure=pressure, unit=unit, extra=extra),
            encoding="utf-8")
        path = folder / "processed" / f"{name}_processed{suffix}"
        if velocity is not None:
            frame = _signal(velocity)
            frame.to_parquet(path) if suffix == ".parquet" else frame.to_csv(path, index=False)
        return path


@pytest.fixture
def tree(tmp_path):
    return Tree(tmp_path / "specimens")


@pytest.fixture
def history(planner_catalog, tree):
    return LaunchHistory(planner_catalog, [tree.root])


def _ids(shots):
    return sorted(s.test_id for s in shots)


class TestShots:
    def test_reads_a_shot_in_si(self, tree, history):
        tree.add("T1", extra="    dyn:hasPulseShaper dyn:PT_Shaper ;\n")
        shot, = history.family("dyn:PT_Striker18")
        assert shot.test_id == "T1" and shot.date == "2026-10-01"
        assert shot.striker == DYN + "PT_Striker18" and shot.shaper == DYN + "PT_Shaper"
        assert shot.pressure == pytest.approx(30.0 * PSI, rel=1e-6)
        assert shot.striker_length == pytest.approx(0.4572)
        assert shot.velocity == pytest.approx(20.0, rel=1e-3)
        assert shot.rise_time == pytest.approx(30e-6, rel=0.02)

    def test_pressure_in_its_own_unit(self, tree, history):
        tree.add("T1", pressure=0.2, unit="MegaPA")
        assert history.family("dyn:PT_Striker18")[0].pressure == pytest.approx(2e5)

    def test_closed_trap_gives_the_strikers_velocity(self, tree, history):
        """The bar gets two thirds: a 20 m/s pulse is a 30 m/s striker."""
        tree.add("T1", extra="    dyn:hasMomentumTrap dyn:MomentumTrap_Full ;\n")
        tree.add("T2", extra="    dyn:hasMomentumTrap dyn:MomentumTrap_TailoredGap ;\n")
        velocity = {s.test_id: s.velocity for s in history.family("dyn:PT_Striker18")}
        assert velocity == pytest.approx({"T1": 30.0, "T2": 20.0}, rel=1e-3)

    def test_csv_signal(self, tree, history):
        tree.add("T1", suffix=".csv")
        assert history.family("dyn:PT_Striker18")[0].velocity == pytest.approx(20.0, rel=1e-3)

    def test_records_without_a_shot(self, tree, history):
        tree.add("Good")
        tree.add("SetupOnly", velocity=None)
        tree.add("NoPressure", pressure=0.0)
        tree.add("Unreadable").write_bytes(b"not a parquet file")
        assert _ids(history.family("dyn:PT_Striker18")) == ["Good"]


class TestFamily:
    def test_same_material_and_diameter(self, tree, history):
        for name, striker in (("Long", "PT_Striker18"), ("Short", "PT_Striker12"),
                              ("Thin", "PT_StrikerThin"), ("Other", "PT_StrikerOther"),
                              ("Bare", "PT_StrikerBare"), ("Unknown", "PT_NoSuchStriker")):
            tree.add(name, striker=striker)
        assert _ids(history.family("dyn:PT_Striker18")) == ["Long", "Short"]
        assert _ids(history.family(DYN + "PT_Striker12")) == ["Long", "Short"]
        assert _ids(history.family("dyn:PT_StrikerThin")) == ["Thin"]

    def test_incomplete_striker(self, history):
        with pytest.raises(MissingCatalogValue, match="hasOriginalDiameter"):
            history.family("dyn:PT_StrikerBare")


class TestRefresh:
    def test_signals_are_read_once_and_again_when_changed(self, tree, history, monkeypatch):
        measured = []
        original = history_module.measure_incident_pulse
        monkeypatch.setattr(history_module, "measure_incident_pulse",
                            lambda t, e: measured.append(1) or original(t, e))
        tree.add("T1")
        tree.add("T2")
        history.family("dyn:PT_Striker18")
        history.family("dyn:PT_Striker18")
        assert len(measured) == 2
        _signal(25.0).head(3990).to_parquet(tree.root / "T2" / "processed" / "T2_processed.parquet")
        velocity = {s.test_id: s.velocity for s in history.family("dyn:PT_Striker18")}
        assert velocity == pytest.approx({"T1": 20.0, "T2": 25.0}, rel=1e-3)
        assert len(measured) == 3


def test_frozen_record(planner_catalog, ss316_0040_dir, tmp_path):
    """A real record's facts are found: only its catalog entries are not here."""
    index = history_module.MeasuredTestIndex(history_module._LAUNCH_PREDICATES)
    (path, graph), = index.files([ss316_0040_dir.parent]).items()
    history = LaunchHistory(planner_catalog, [])
    test = next(graph.subjects(history_module.RDF.type, history_module.DYN.SHPBCompression))
    shot = history._shot(path, graph, test, "striker", 0.4572, 4924.0)
    assert shot.test_id == "DYNML_SS316_0040_SHPBTest"
    assert shot.pressure == pytest.approx(75.0 * PSI, rel=1e-3)
    assert shot.velocity == pytest.approx(31.6, abs=0.3)
