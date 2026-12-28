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
from shpb_planner_fixtures import (
    GUN, LENGTH, PSI, RAMPS, quantity, write_specimen, write_test,
)

from dynamat.mechanical.shpb.planning import (
    METHODS, MissingCatalogValue, PulseRamps, compare_test, comparison_table,
    ShotSetup, flow_stress, list_specimens, prepare_setup, read_bar,
    read_recorded_shot, read_specimen,
)
from dynamat.models.calibration.io.applicability import ApplicabilityRanges
from dynamat.models.calibration.pinn.forward.inputs import SpecimenGeometry
from dynamat.models.constitutive import PowerLaw

DYN = "https://dynamat.utep.edu/ontology#"


def _tests(om, history, root):
    return history.tests([s.uri for s in list_specimens(om, "dyn:PT_NoCard", [root])])


class TestSpecimens:
    def test_of_one_material_by_id(self, planner_catalog, tmp_path):
        for name, material in (("PT_B", "PT_NoCard"), ("PT_A", "PT_NoCard"),
                               ("PT_C", "PT_Sample")):
            write_specimen(tmp_path / name, name, material)
        found = list_specimens(planner_catalog, "dyn:PT_NoCard", [tmp_path])
        assert [s.specimen_id for s in found] == ["PT-A", "PT-B"]
        assert found[0].uri == DYN + "PT_A"

    def test_area_from_the_cross_section_else_the_diameter(self, planner_catalog, tmp_path):
        height = f"    dyn:hasOriginalHeight {quantity(0.25, 'IN')} ;\n"
        area = f"    dyn:hasOriginalCrossSection {quantity(40.0, 'MilliM2')} ;\n"
        diameter = f"    dyn:hasOriginalDiameter {quantity(6.35, 'MilliM')} ;\n"
        write_specimen(tmp_path / "PT_A", "PT_A", size=height + area + diameter)
        write_specimen(tmp_path / "PT_B", "PT_B", size=height + diameter)
        write_specimen(tmp_path / "PT_C", "PT_C", size=area)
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
        write_specimen(root / "PT_Setup", "PT_Setup")
        write_test(root / "PT_Setup", "PT_Setup", 1e5, None)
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
            write_specimen(root / name, name)
            write_test(root / name, name, pressure, None, extra=extra)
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

    def test_a_test_outside_the_card_says_so(self, campaign):
        """``warnings`` holds where the test leaves the card's ranges (2026-12-27)."""
        om, history, root = campaign
        material, law = flow_stress(om, "dyn:PT_NoCard")
        test = _tests(om, history, root)[5]
        rate = float(np.median(_measured_rate(om, test)))

        def compare(ranges):
            return compare_test(om, history, test, material, law, ["direct"], [root], ranges=ranges)

        assert compare(None).warnings == ()
        assert compare(ApplicabilityRanges(strain_rate=(0.5 * rate, 2.0 * rate))).warnings == ()
        (warning,) = compare(ApplicabilityRanges(strain_rate=(0.05 * rate, 0.1 * rate))).warnings
        assert warning.startswith("The strain rate reaches") and "above the card's range" in warning

    def test_tstar_comes_from_the_files_temperature_rise(self, campaign):
        """T* is the loader's, from ``adiabatic_temp_rise_1w``; a file without it leaves T* unchecked."""
        from dynamat.models.calibration.pinn.forward.inputs import MaterialProperties

        om, history, root = campaign
        _material, law = flow_stress(om, "dyn:PT_NoCard")
        material = MaterialProperties(density=7944.0, specific_heat=500.0, melting_point=1648.0)
        test = _tests(om, history, root)[5]
        ranges = ApplicabilityRanges(tstar=(0.0, 0.05))
        assert compare_test(om, history, test, material, law, ["direct"], [root],
                            ranges=ranges).warnings == ()
        frame = pd.read_parquet(test.processed)
        frame["adiabatic_temp_rise_1w"] = 271.0  # T* = 271 / (1648 - 293) = 0.2
        frame.to_parquet(test.processed)
        (warning,) = compare_test(om, history, test, material, law, ["direct"], [root],
                                  ranges=ranges).warnings
        assert warning.startswith("T* reaches 0.2 on 100% of the loading window")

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


class TestRecordedShot:
    def test_a_fired_shot_reads_as_its_plan(self, campaign):
        om, history, root = campaign
        test = _tests(om, history, root)[5]
        shot = read_recorded_shot(om, test, [root])
        velocity = GUN.velocity(test.pressure)
        bar = read_bar(om, test.bar)
        assert shot.pressure == test.pressure and not shot.warnings
        assert shot.velocity == pytest.approx(velocity, rel=0.01)
        # As a plan's: share rho c V / 2, and the same force on the specimen.
        assert shot.incident_stress == pytest.approx(
            0.5 * bar.density * bar.wave_speed * velocity, rel=0.01)
        assert shot.applied_stress / shot.incident_stress == pytest.approx(
            71.25 / (math.pi * 3.175 ** 2), rel=1e-3)
        stored = pd.read_parquet(test.processed)
        assert shot.peak_strain == pytest.approx(stored.true_strain_3w.max())
        assert shot.peak_stress == pytest.approx(stored.true_stress_1w.max())
        # Positive-compressive, the solver's sign, whatever the file's.
        response = shot.response
        assert response.incident.max() > 0.0 and response.transmitted.max() > 0.0
        assert response.reflected.min() < 0.0 < -response.reflected.min()
        assert shot.bar_stress(response.incident).max() == pytest.approx(
            shot.incident_stress, rel=0.01)

    def test_without_a_pressure_or_a_pulse(self, campaign):
        om, history, root = campaign
        source = root / "PT_S00" / "processed" / "PT_S00_SHPBTest_processed.parquet"
        for name, pressure, frame in (
            ("PT_NoPsi", None, pd.read_parquet(source)),
            ("PT_Flat", 2e5, pd.read_parquet(source).assign(incident_windowed=0.0)),
        ):
            write_specimen(root / name, name)
            write_test(root / name, name, pressure, None)
            frame.to_parquet(root / name / "processed" / f"{name}_SHPBTest_processed.parquet")
        om.bump_disk_reload_count()
        by_id = {t.test_id: t for t in _tests(om, history, root)}
        no_psi = read_recorded_shot(om, by_id["PT_NoPsi_SHPBTest"], [root])
        assert no_psi.pressure is None and no_psi.velocity > 0.0
        assert no_psi.warnings == ("The record has no launch pressure.",)
        flat = read_recorded_shot(om, by_id["PT_Flat_SHPBTest"], [root])
        assert flat.velocity is flat.incident_stress is flat.applied_stress is None
        assert "no plateau" in flat.warnings[0]

    def test_the_trap_gap_on_record_and_the_bar_end_travel(self, campaign):
        """The gap in its own unit; the fired pulse moves the end as planned."""
        om, history, root = campaign
        source = root / "PT_S05" / "processed" / "PT_S05_SHPBTest_processed.parquet"
        gap = "    dyn:hasMomentumTrapTailoredDistance " + quantity(1850.0, "MicroM") + " ;\n"
        write_specimen(root / "PT_Gap", "PT_Gap")
        write_test(root / "PT_Gap", "PT_Gap", 45.0 * PSI, None, extra=gap)
        pd.read_parquet(source).to_parquet(
            root / "PT_Gap" / "processed" / "PT_Gap_SHPBTest_processed.parquet")
        om.bump_disk_reload_count()
        by_id = {t.test_id: t for t in _tests(om, history, root)}
        assert by_id["PT_S05_SHPBTest"].trap_gap is None
        shot = read_recorded_shot(om, by_id["PT_Gap_SHPBTest"], [root])
        assert shot.trap_gap == pytest.approx(1.85e-3)
        material, law = flow_stress(om, "dyn:PT_NoCard")
        planned = ShotSetup(
            bar=read_bar(om, "dyn:PT_IncidentBar"), striker_length=LENGTH,
            specimen=SpecimenGeometry(6.35e-3, math.pi * 3.175e-3 ** 2),
            material=material, source=law, ramps=RAMPS,
        ).travel(GUN.velocity(45.0 * PSI))
        assert shot.travel.to_fall == pytest.approx(planned.to_fall, rel=0.01)
        assert shot.travel.whole == pytest.approx(planned.whole, rel=0.01)

    def test_read_up_to_the_response_end(self, campaign):
        """The measurement stops at the operator's end; the loading is read whole."""
        om, history, root = campaign
        source = root / "PT_S05" / "processed" / "PT_S05_SHPBTest_processed.parquet"
        time = pd.read_parquet(source)["time_windowed"].to_numpy() * 1e-3
        end = time.size // 2
        # A node of its own, as the record writer lays the alignment out.
        align = "dyn:PT_End_SHPBTest_alignment"
        write_specimen(root / "PT_End", "PT_End")
        write_test(root / "PT_End", "PT_End", 45.0 * PSI, None,
                   extra=f"    dyn:hasAlignmentParams {align} ;\n")
        record = root / "PT_End" / "PT_End_SHPBTest.ttl"
        record.write_text(record.read_text(encoding="utf-8") + (
            f"\n{align} a dyn:AlignmentParams ;\n"
            f"    dyn:hasResponseEndIndex {end} .\n"), encoding="utf-8")
        pd.read_parquet(source).to_parquet(
            root / "PT_End" / "processed" / "PT_End_SHPBTest_processed.parquet")
        om.bump_disk_reload_count()
        by_id = {t.test_id: t for t in _tests(om, history, root)}
        whole, cut = by_id["PT_S05_SHPBTest"], by_id["PT_End_SHPBTest"]
        assert (whole.response_end, cut.response_end) == (None, end)

        shot, full = (read_recorded_shot(om, t, [root]) for t in (cut, whole))
        response = shot.response
        series = (response.time, response.strain, response.strain_rate, response.stress,
                  response.incident, response.reflected, response.transmitted)
        assert {len(s) for s in series} == {np.count_nonzero(time[:end] >= 0.0)}
        assert response.time[-1] == pytest.approx(time[end - 1])
        assert shot.peak_strain < full.peak_strain
        assert (shot.velocity, shot.travel) == (full.velocity, full.travel)

        material, law = flow_stress(om, "dyn:PT_NoCard")
        solved = compare_test(om, history, cut, material, law, methods=("measured_pulse",),
                              specimen_roots=[root]).predictions["measured_pulse"]
        assert solved.time[-1] == pytest.approx(response.time[-1], rel=1e-6)

    def test_a_file_without_the_bar_pulses(self, campaign):
        om, history, root = campaign
        test = _tests(om, history, root)[0]
        pd.read_parquet(test.processed).drop(columns="reflected_windowed").to_parquet(
            test.processed)
        with pytest.raises(ValueError, match="analyse the test again"):
            read_recorded_shot(om, test, [root])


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
        write_specimen(root / "PT_Shaped", "PT_Shaped")
        write_test(root / "PT_Shaped", "PT_Shaped", 2e5, None,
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


def _measured_rate(om, test):
    from dynamat.mechanical.shpb.planning.recorded import read_measured
    return read_measured(om, test).strain_rate
