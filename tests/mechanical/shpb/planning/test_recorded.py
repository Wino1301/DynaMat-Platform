"""Tests for dynamat.mechanical.shpb.planning.recorded, .setup and .specimens.

The "measurements" are simulated shots of a known material fired by a known
gun, written to disk as records, specimens and processed signals.  With that
material every method must find them back; with a softer one the errors must
have the right sign.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from dynamat.mechanical.shpb.planning import (
    METHODS, LaunchCurve, LaunchHistory, MissingCatalogValue, PulseRamps,
    ShotSetup, compare_test, comparison_table, flow_stress, list_specimens,
    prepare_setup, read_bar, read_specimen,
)
from dynamat.models.calibration.pinn.forward.inputs import SpecimenGeometry
from dynamat.models.constitutive import PowerLaw

DYN = "https://dynamat.utep.edu/ontology#"
PSI = 6894.757293168361
LENGTH, RAMPS = 0.4572, PulseRamps(30e-6, 40e-6)
GUN = LaunchCurve(scale=1.0e-3, offset=3.0e4, striker_length=LENGTH, spread=0.0,
                  pressure_range=(0.0, 1e6), n_shots=0, basis="striker")

_PREFIXES = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

"""


def _qv(value: float, unit: str) -> str:
    return (f'[ a qudt:QuantityValue ; qudt:numericValue "{value}"^^xsd:double ; '
            f'qudt:unit unit:{unit} ]')


def _write_specimen(folder, name, material="PT_NoCard", size=None):
    size = size or (f"    dyn:hasOriginalHeight {_qv(6.35, 'MilliM')} ;\n"
                    f"    dyn:hasOriginalDiameter {_qv(6.35, 'MilliM')} ;\n")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_specimen.ttl").write_text(
        f"{_PREFIXES}dyn:{name} a dyn:Specimen ;\n{size}"
        f"    dyn:hasMaterial dyn:{material} ;\n"
        f'    dyn:hasSpecimenID "{name.replace("_", "-")}"^^xsd:string .\n',
        encoding="utf-8")


def _write_test(folder, name, pressure, response, *, striker="PT_Striker18", extra=""):
    pressure = "" if pressure is None else (
        f"    dyn:hasStrikerLaunchPressure {_qv(pressure / PSI, 'PSI')} ;\n")
    (folder / f"{name}_SHPBTest.ttl").write_text(
        f"{_PREFIXES}dyn:{name}_SHPBTest a dyn:SHPBCompression ;\n"
        f"    dyn:hasIncidentBar dyn:PT_IncidentBar ;\n{pressure}{extra}"
        f"    dyn:hasStrikerBar dyn:{striker} ;\n"
        f'    dyn:hasTestDate "2026-10-01"^^xsd:date ;\n'
        f"    dyn:performedOn dyn:{name} .\n", encoding="utf-8")
    (folder / "processed").mkdir(exist_ok=True)
    if response is not None:
        pd.DataFrame({
            "time_windowed": response.time * 1e3,
            "incident_windowed": -response.incident,
            "true_strain_3w": response.strain,
            "true_strain_rate_3w": response.strain_rate,
            "true_stress_1w": response.stress,
        }).to_parquet(folder / "processed" / f"{name}_SHPBTest_processed.parquet")


@pytest.fixture
def campaign(planner_catalog, tmp_path):
    """Ten shots of ``PT_NoCard`` at 20 to 65 psi, and their history."""
    om, root = planner_catalog, tmp_path / "specimens"
    material, law = flow_stress(om, "dyn:PT_NoCard")
    setup = ShotSetup(
        bar=read_bar(om, "dyn:PT_IncidentBar"), striker_length=LENGTH,
        specimen=SpecimenGeometry(6.35e-3, math.pi * 3.175e-3 ** 2),
        material=material, source=law, ramps=RAMPS, launch=GUN)
    for i in range(10):
        name, pressure = f"PT_S{i:02d}", (20.0 + 5.0 * i) * PSI
        _write_specimen(root / name, name)
        _write_test(root / name, name, pressure,
                    setup.respond(GUN.velocity(pressure), n_eval=2000))
    return om, LaunchHistory(om, [root]), root


def _tests(om, history, root):
    return history.tests([s.uri for s in list_specimens(om, "dyn:PT_NoCard", [root])])


class TestSpecimens:
    def test_of_one_material_by_id(self, planner_catalog, tmp_path):
        for name, material in (("PT_B", "PT_NoCard"), ("PT_A", "PT_NoCard"),
                               ("PT_C", "PT_Sample")):
            _write_specimen(tmp_path / name, name, material)
        found = list_specimens(planner_catalog, "dyn:PT_NoCard", [tmp_path])
        assert [s.specimen_id for s in found] == ["PT-A", "PT-B"]
        assert found[0].uri == DYN + "PT_A"

    def test_area_from_the_cross_section_else_the_diameter(self, planner_catalog, tmp_path):
        height = f"    dyn:hasOriginalHeight {_qv(0.25, 'IN')} ;\n"
        area = f"    dyn:hasOriginalCrossSection {_qv(40.0, 'MilliM2')} ;\n"
        diameter = f"    dyn:hasOriginalDiameter {_qv(6.35, 'MilliM')} ;\n"
        _write_specimen(tmp_path / "PT_A", "PT_A", size=height + area + diameter)
        _write_specimen(tmp_path / "PT_B", "PT_B", size=height + diameter)
        _write_specimen(tmp_path / "PT_C", "PT_C", size=area)
        a, b = (read_specimen(planner_catalog, DYN + n, [tmp_path]) for n in ("PT_A", "PT_B"))
        assert (a.height, a.area) == pytest.approx((6.35e-3, 40e-6))
        assert b.area == pytest.approx(math.pi * 3.175e-3 ** 2)
        with pytest.raises(MissingCatalogValue, match="hasOriginalHeight"):
            read_specimen(planner_catalog, DYN + "PT_C", [tmp_path])


class TestRecordedTests:
    def test_what_a_test_was_fired_with(self, campaign):
        om, history, root = campaign
        tests = _tests(om, history, root)
        assert len(tests) == 10
        first = tests[0]
        assert first.test_id == "PT_S00_SHPBTest" and first.specimen == DYN + "PT_S00"
        assert first.striker == DYN + "PT_Striker18" and first.shaper is None
        assert first.pressure == pytest.approx(20.0 * PSI, rel=1e-6)

    def test_only_analysed_tests_of_the_specimens(self, campaign):
        om, history, root = campaign
        _write_specimen(root / "PT_Setup", "PT_Setup")
        _write_test(root / "PT_Setup", "PT_Setup", 1e5, None)
        assert len(_tests(om, history, root)) == 10
        assert [t.specimen for t in history.tests([DYN + "PT_S03"])] == [DYN + "PT_S03"]


class TestCompare:
    def test_the_true_law_finds_the_test_back(self, campaign):
        om, history, root = campaign
        material, law = flow_stress(om, "dyn:PT_NoCard")
        test = _tests(om, history, root)[5]
        result = compare_test(om, history, test, material, law, specimen_roots=[root])
        assert set(result.predictions) == set(METHODS) and not result.skipped
        for method in METHODS:
            assert result.stress_error(method) == pytest.approx(0.0, abs=0.01), method
        assert result.strain_error("measured_pulse") == pytest.approx(0.0, abs=0.01)
        # The gun is learned from the other nine shots, the pulse reduced to ramps.
        assert result.strain_error("from_pressure") == pytest.approx(0.0, abs=0.02)
        assert result.shot.velocity == pytest.approx(GUN.velocity(test.pressure), rel=0.01)
        assert result.velocity == pytest.approx(GUN.velocity(test.pressure), rel=0.01)
        assert result.strain_error("direct") is result.strain_error("constant_rate") is None

    def test_a_soft_law_reads_low_in_stress_and_high_in_strain(self, campaign):
        om, history, root = campaign
        material, law = flow_stress(om, "dyn:PT_NoCard")
        soft = PowerLaw(0.7 * law.yield_strength, 0.7 * law.hardening_constant,
                        law.hardening_exponent)
        result = compare_test(om, history, _tests(om, history, root)[5], material, soft,
                              specimen_roots=[root])
        assert result.stress_error("direct") == pytest.approx(-0.3, abs=0.01)
        assert result.strain_error("measured_pulse") > 0.1
        assert result.stress_error("measured_pulse") < 0.0

    def test_only_the_methods_asked_for(self, campaign):
        om, history, root = campaign
        material, law = flow_stress(om, "dyn:PT_NoCard")
        result = compare_test(om, history, _tests(om, history, root)[0], material, law,
                              methods=["direct"], specimen_roots=[root])
        assert set(result.predictions) == {"direct"} and result.shot is None
        assert result.stress_error("measured_pulse") is None

    def test_a_method_that_cannot_run_says_why(self, campaign):
        om, history, root = campaign
        material, law = flow_stress(om, "dyn:PT_NoCard")
        measured = pd.read_parquet(
            root / "PT_S00" / "processed" / "PT_S00_SHPBTest_processed.parquet")
        for name, pressure, extra in (
            ("PT_NoPsi", None, ""),
            ("PT_NewShaper", 2e5, "    dyn:hasPulseShaper dyn:PT_Unused ;\n"),
        ):
            _write_specimen(root / name, name)
            _write_test(root / name, name, pressure, None, extra=extra)
            measured.to_parquet(root / name / "processed" / f"{name}_SHPBTest_processed.parquet")
        om.bump_disk_reload_count()
        by_id = {t.test_id: t for t in _tests(om, history, root)}
        for name, reason in (("PT_NoPsi", "no launch pressure"),
                             ("PT_NewShaper", "No recorded shot used this pulse shaper")):
            result = compare_test(om, history, by_id[f"{name}_SHPBTest"], material, law,
                                  specimen_roots=[root])
            assert reason in result.skipped["from_pressure"]
            assert "measured_pulse" in result.predictions

    def test_a_file_without_the_windowed_signals(self, campaign):
        om, history, root = campaign
        material, law = flow_stress(om, "dyn:PT_NoCard")
        test = _tests(om, history, root)[0]
        pd.DataFrame({"time": [0.0], "incident": [0.0]}).to_parquet(test.processed)
        with pytest.raises(ValueError, match="analyse the test again"):
            compare_test(om, history, test, material, law, specimen_roots=[root])

    def test_table(self, campaign):
        om, history, root = campaign
        material, law = flow_stress(om, "dyn:PT_NoCard")
        tests = _tests(om, history, root)[:2]
        table = comparison_table(om, [
            compare_test(om, history, tests[0], material, law, specimen_roots=[root]),
            compare_test(om, history, tests[1], material, law, ["direct"], [root])])
        assert list(table.test) == ["PT_S00_SHPBTest", "PT_S01_SHPBTest"]
        assert table.launch_pressure_psi.tolist() == pytest.approx([20.0, 25.0], rel=1e-4)
        assert abs(table.measured_pulse_strain_error_pct[0]) < 1.0
        assert np.isnan(table.measured_pulse_strain_error_pct[1])
        assert "direct_strain_error_pct" not in table


class TestPrepareSetup:
    def _prepare(self, om, history, **changes):
        material, law = flow_stress(om, "dyn:PT_NoCard")
        return prepare_setup(om, history, **{
            "bar": "dyn:PT_IncidentBar", "striker": "dyn:PT_Striker18",
            "specimen": SpecimenGeometry(6.35e-3, 3.2e-5),
            "material": material, "source": law, **changes})

    def test_from_the_recorded_shots(self, campaign):
        om, history, _ = campaign
        setup = self._prepare(om, history)
        assert setup.striker_length == pytest.approx(LENGTH)
        assert setup.launch.velocity(40.0 * PSI) == pytest.approx(
            GUN.velocity(40.0 * PSI), rel=0.01)
        assert setup.ramps.rise_time == pytest.approx(RAMPS.rise_time, rel=0.05)
        assert setup.ramps.n_shots == 10
        assert setup.bar_yield == pytest.approx(415e6) and setup.pulse_share == 1.0

    def test_prefixed_shaper(self, campaign):
        om, history, root = campaign
        _write_specimen(root / "PT_Shaped", "PT_Shaped")
        _write_test(root / "PT_Shaped", "PT_Shaped", 2e5, None,
                    extra="    dyn:hasPulseShaper dyn:PT_Shaper ;\n")
        pd.read_parquet(
            root / "PT_S00" / "processed" / "PT_S00_SHPBTest_processed.parquet",
        ).to_parquet(root / "PT_Shaped" / "processed" / "PT_Shaped_SHPBTest_processed.parquet")
        assert self._prepare(om, history, shaper="dyn:PT_Shaper").ramps.n_shots == 1

    def test_leaves_a_test_out(self, campaign):
        om, history, _ = campaign
        assert self._prepare(om, history, without="PT_S00_SHPBTest").ramps.n_shots == 9

    def test_typed_ramps_and_closed_trap(self, campaign):
        om, history, _ = campaign
        typed = PulseRamps(10e-6, 12e-6)
        setup = self._prepare(om, history, shaper="dyn:PT_Unused", ramps=typed,
                              trap="dyn:MomentumTrap_Full")
        assert setup.ramps is typed and setup.pulse_share == pytest.approx(2 / 3)

    def test_mismatched_striker(self, campaign):
        om, history, _ = campaign
        with pytest.raises(ValueError, match="differ in material or diameter"):
            self._prepare(om, history, striker="dyn:PT_StrikerThin")
