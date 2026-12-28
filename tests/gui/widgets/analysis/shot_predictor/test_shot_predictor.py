"""Tests for the Shot Predictor tab (material bar, both pages, refresh).

The records are simulated shots of ``dyn:PT_NoCard`` by a known gun
(``tests/shpb_planner_fixtures.py``), so the tab must find them back.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox
from rdflib import Graph, Literal, URIRef
from shpb_planner_fixtures import GUN, PSI, choose, write_specimen, write_test

import dynamat.config as config_mod
from dynamat.gui.widgets.analysis.shot_predictor import material_bar as bar_module
from dynamat.gui.widgets.analysis.shot_predictor.display import (
    describe_error, fill_combo, number_item,
)
from dynamat.gui.widgets.analysis.shot_predictor.plan_page import _COLUMNS
from dynamat.gui.widgets.analysis.shot_predictor.tests_page import _HEADERS, _NOTES
from dynamat.mechanical.shpb.planning import MissingCatalogValue
from dynamat.models.calibration.io.applicability import ApplicabilityRanges

#: A card trained far below the campaign's rates: every shot of it leaves it.
_SLOW_CARD = ApplicabilityRanges(strain_rate=(1.0, 2.0))

DYN = "https://dynamat.utep.edu/ontology#"


def _cell(table, row: int, title: str, columns) -> str:
    return table.item(row, list(columns).index(title)).text()


def _planned(tab, title: str, row: int = 0) -> float:
    return float(_cell(tab.plan_page.table, row, title, [c[0] for c in _COLUMNS]))


def _predict(tab, finish, start: str, value: float) -> None:
    page = tab.plan_page
    page.start_combo.setCurrentIndex(page.start_combo.findText(start))
    page.value_spin.setValue(value)
    page.predict()
    finish(tab.runner)


class TestDisplay:
    def test_a_missing_value_is_named_as_in_the_catalog_editor(self, planner_catalog):
        error = MissingCatalogValue("dyn:PT_Steel", ("hasDensity", "hasSpecificHeat"))
        names = [str(planner_catalog.graph.value(
            URIRef(DYN + p), URIRef("https://dynamat.utep.edu/ontology/gui#hasDisplayName")))
            for p in error.properties]
        assert describe_error(planner_catalog, error) == (
            f"PT_Steel has no {names[0]}, {names[1]} on record.")
        assert names[0].startswith("Density")

    def test_other_errors(self, planner_catalog):
        assert describe_error(planner_catalog, ValueError("no velocity")) == "No velocity."
        assert "KeyError" in describe_error(planner_catalog, KeyError("x"))

    def test_numbers_sort_as_numbers(self, qtbot):
        assert number_item(9.0) < number_item(10.0)
        assert number_item(None).text() == number_item(float("nan")).text() == "—"
        assert number_item(3.21, 1, sign=True).text() == "+3.2"

    def test_fill_combo_keeps_the_choice(self, qtbot):
        combo, fired = QComboBox(), []
        combo.currentIndexChanged.connect(fired.append)
        assert not fill_combo(combo, [("A", "a"), ("B", "b")])
        combo.setCurrentIndex(1)
        fired.clear()
        assert fill_combo(combo, [("New", "n"), ("A", "a"), ("B", "b")])
        assert combo.currentData() == "b" and not fired
        assert not fill_combo(combo, [("A", "a")])


class TestMaterialBar:
    def test_power_law_without_a_run(self, tab):
        choice = tab.material_bar.choice()
        assert choice.run is None and choice.name == "Catalog power law (Literature)"
        assert "300 + 1000" in tab.material_bar.law_label.text()
        assert "all three from Literature" in tab.material_bar.law_label.text()
        assert not tab.material_bar.network_check.isEnabled()

    def test_one_entry_per_power_law(self, tab, finish):
        """A lab's K and n beside the catalog's: both offered, each solved as named."""
        om, bar = tab._om, tab.material_bar
        lab = Graph().parse(format="turtle", data=(
            "@prefix dc: <http://purl.org/dc/terms/> .\n"
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
            "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            "dyn:PT_NoCard dyn:hasHardeningConstant [ a qudt:QuantityValue ; "
            'dc:source "Experimental" ; dc:bibliographicCitation "Lab fit" ; '
            "qudt:numericValue 800.0 ; qudt:unit unit:MegaPA ] ;\n"
            "    dyn:hasHardeningExponent [ a qudt:QuantityValue ; "
            'dc:source "Experimental" ; dc:bibliographicCitation "Lab fit" ; '
            "qudt:numericValue 0.4 ; qudt:unit unit:UNITLESS ] .\n"))
        for triple in lab:
            om.graph.add(triple)
        try:
            bar.reload()
            finish(tab.runner)
            texts = [bar.flow_combo.itemText(i) for i in range(bar.flow_combo.count())]
            assert texts == ["Catalog power law: Lab fit", "Catalog power law: Literature"]
            assert bar.choice().name == "Catalog power law (Literature)"   # kept
            bar.flow_combo.setCurrentIndex(0)
            assert ("K and n from Lab fit; yield strength from Literature"
                    in bar.law_label.text())
            choice = bar.choice()
            assert choice.name == "Catalog power law (Lab fit)"
            law = choice.resolve(om)[1]
            assert (law.yield_strength, law.hardening_constant) == pytest.approx((300.0, 800.0))
            bar.reload()
            finish(tab.runner)
            assert bar.choice() == choice
        finally:
            for triple in lab:
                om.graph.remove(triple)

    def test_missing_values_are_named(self, tab, finish):
        choose(tab.material_bar.material_combo, "PT_Steel")
        finish(tab.runner)
        assert "Hardening Constant" in tab.material_bar.law_label.text()

    def test_runs_come_active_first_and_the_pick_is_remembered(
        self, tab, finish, monkeypatch,
    ):
        def run(name, **changes):
            return SimpleNamespace(**{
                "run_name": name, "run_dir": name, "model_label": "JC", "n_seeds": 1,
                "is_active": False, "is_ensemble": False, "timestamp": "2026-01-01",
                "metrics": {"CCC": 0.95}, "param_units": {"A": "MPa"},
                "jc_params": {"A": 300.0}, "reference_strain_rate": 1.0,
                "applicability": None, **changes})

        runs = [run("old"), run("new", timestamp="2026-02-01"),
                run("mean", is_ensemble=True, n_seeds=8), run("chosen", is_active=True)]
        bar = tab.material_bar
        monkeypatch.setattr(bar._queries, "list_runs_for_material", lambda _m: runs)
        monkeypatch.setattr(bar_module, "network_checkpoint", _only_new_has_a_network)
        choose(bar.material_combo, "PT_Sample")
        finish(tab.runner)
        names = [getattr(bar.flow_combo.itemData(i), "run_name", None)
                 for i in range(bar.flow_combo.count())]
        assert names == ["chosen", "mean", "new", "old", None]
        assert bar.choice().run.run_name == "chosen"
        assert not bar.network_check.isEnabled()

        # Every ensemble offers one: its median member's, found when solving.
        bar.flow_combo.setCurrentIndex(1)
        assert bar.network_check.isEnabled()
        bar.network_check.setChecked(True)
        assert bar.choice().network and bar.choice().name == "mean (network)"
        assert "median member" in bar.law_label.text()

        bar.flow_combo.setCurrentIndex(2)
        assert bar.choice().network and bar.choice().name == "new (network)"
        bar.flow_combo.setCurrentIndex(3)
        assert not bar.network_check.isEnabled() and not bar.choice().network

        bar.flow_combo.setCurrentIndex(2)
        choose(bar.material_combo, "PT_NoCard")
        choose(bar.material_combo, "PT_Sample")
        finish(tab.runner)
        assert bar.choice().run.run_name == "new"

    def test_the_network_is_the_one_the_run_names(self, monkeypatch):
        """``resolve`` loads the checkpoint :func:`network_checkpoint` names,
        with the card's model and context, and reads it inside its box."""
        from dynamat.models.calibration.pinn.forward import checkpoint as checkpoint_module
        from dynamat.models.calibration.pinn.forward.solver import NetworkStress

        law = SimpleNamespace(model="JC", ctx="context")
        box = ((0.0, 0.5), (10.0, 5000.0), (0.0, 0.5))
        network = SimpleNamespace(get_normalization=lambda: box)
        loaded = []
        monkeypatch.setattr(bar_module, "flow_stress",
                            lambda _om, _m, _run, _reference: ("steel", law))
        monkeypatch.setattr(bar_module, "network_checkpoint", _only_new_has_a_network)
        monkeypatch.setattr(
            checkpoint_module, "load_constitutive_model",
            lambda path, **kwargs: loaded.append((path, kwargs)) or (network, None))
        run = SimpleNamespace(run_name="new", run_dir="new", is_ensemble=False)

        assert bar_module.FlowChoice("dyn:X", run).resolve(None) == ("steel", law)
        assert not loaded
        material, source = bar_module.FlowChoice("dyn:X", run, network=True).resolve(None)
        assert material == "steel" and isinstance(source, NetworkStress)
        assert source.box == box
        assert loaded == [("new.pt", {"model": "JC", "ctx": "context"})]


class TestCardRanges:
    """Both pages check against the ranges of the run's card (2026-12-27)."""

    def test_a_choice_carries_its_runs_ranges(self):
        run = SimpleNamespace(applicability=_SLOW_CARD)
        assert bar_module.FlowChoice("dyn:X", run).ranges is _SLOW_CARD
        assert bar_module.FlowChoice("dyn:X", run, network=True).ranges is _SLOW_CARD
        assert bar_module.FlowChoice("dyn:X").ranges is None

    def test_a_plan_off_the_card_says_so(self, tab, finish, monkeypatch):
        monkeypatch.setattr(bar_module.FlowChoice, "ranges", property(lambda self: _SLOW_CARD))
        _predict(tab, finish, "Launch pressure", 40.0)
        notes = _cell(tab.plan_page.table, 0, "Notes", [c[0] for c in _COLUMNS])
        assert "The strain rate reaches" in notes and "card's range of 1-2 /s" in notes

    def test_a_test_off_the_card_says_so(self, tab, finish, monkeypatch):
        monkeypatch.setattr(bar_module.FlowChoice, "ranges", property(lambda self: _SLOW_CARD))
        page = tab.tests_page
        page.method_checks["from_pressure"].setChecked(False)
        page.compare(page.tests()[:1])
        finish(tab.runner)
        notes = _cell(page.table, 0, "Notes", _HEADERS)
        assert notes.startswith("The strain rate reaches") and "card's range of 1-2 /s" in notes

    def test_the_description_names_the_ranges(self, tab):
        run = SimpleNamespace(
            jc_params={"A": 300.0}, param_units={"A": "MPa"}, reference_strain_rate=1700.0,
            applicability=_SLOW_CARD, is_ensemble=False)
        tab.material_bar.flow_combo.addItem("card", run)
        assert "Trained over strain rate 1-2 /s" in tab.material_bar._describe(run)


def _only_new_has_a_network(run_dir, *, is_ensemble):
    """Stand-in for ``network_checkpoint``: run "new" has one."""
    if run_dir == "new":
        return "new.pt"
    raise ValueError(f"{run_dir} has no trained network.")


class TestPlanPage:
    def test_only_matching_strikers(self, tab):
        combo = tab.plan_page.striker_combo
        offered = {combo.itemData(i) for i in range(combo.count())}
        assert offered == {DYN + "PT_Striker18", DYN + "PT_Striker12"}

    def test_the_form_is_filled_from_the_recorded_shots(self, tab):
        page = tab.plan_page
        assert page.rise_spin.value() == pytest.approx(30.0, rel=0.05)
        assert page.fall_spin.value() == pytest.approx(40.0, rel=0.05)
        assert "10 recorded shots, 20 to 65 psi" in page.launch_label.text()

    def test_every_start_gives_the_same_shot(self, tab, finish):
        _predict(tab, finish, "Launch pressure", 40.0)
        velocity = _planned(tab, "Velocity (m/s)")
        assert velocity == pytest.approx(GUN.velocity(40.0 * PSI), abs=0.2)
        incident = _planned(tab, "Incident (MPa)")
        applied = _planned(tab, "Applied (MPa)")
        assert applied / incident == pytest.approx(71.25 / (math.pi * 3.175 ** 2), rel=0.01)
        for start, title in (
            ("Striker velocity", "Velocity (m/s)"),
            ("Incident stress (in the bar)", "Incident (MPa)"),
            ("Applied specimen stress", "Applied (MPa)"),
            ("Peak true strain", "True strain (%)"),
            ("Peak engineering strain", "Eng. strain (%)"),
        ):
            _predict(tab, finish, start, _planned(tab, title))
            row = tab.plan_page.table.rowCount() - 1
            assert _planned(tab, "Pressure (psi)", row) == pytest.approx(40.0, abs=0.5), start

    def test_rows_keep_their_plan_when_sorted(self, tab, finish):
        page = tab.plan_page
        for pressure in (60.0, 30.0):
            _predict(tab, finish, "Launch pressure", pressure)
        column = [c[0] for c in _COLUMNS].index("Velocity (m/s)")
        page.table.sortByColumn(column, Qt.SortOrder.AscendingOrder)
        page.table.selectRow(0)
        plan, = page.selected_plans()
        assert plan.number == 2
        assert f"{plan.shot.velocity:.1f}" == page.table.item(0, column).text()
        page.table.selectAll()
        assert len(page.plots.plots[0]._traces) == 2
        page.table.selectRow(0)
        page._remove_selected()
        assert page.table.rowCount() == 1

    def test_what_is_missing_is_said(self, tab, finish):
        page = tab.plan_page
        page.rise_spin.setValue(0.0)
        page.predict()
        assert tab.problem_label.text() == "Enter the rise and fall times of the pulse."
        page.rise_spin.setValue(30.0)
        page.predict()
        assert tab.problem_label.text() == ""
        finish(tab.runner)
        tab.material_bar.material_combo.setCurrentIndex(0)
        page.predict()
        assert "Select a material" in tab.problem_label.text()

    def test_a_shot_that_cannot_be_planned_says_why(self, tab, finish):
        _predict(tab, finish, "Peak true strain", 300.0)
        assert "100 m/s" in tab.problem_label.text()
        assert tab.plan_page.table.rowCount() == 0

    def test_size_from_a_recorded_specimen(self, tab):
        page = tab.plan_page
        page.height_spin.setValue(1.0)
        page.diameter_spin.setValue(1.0)
        choose(page.specimen_combo, "PT_S03")
        assert (page.height_spin.value(), page.diameter_spin.value()) == (6.35, 6.35)

    def test_a_recorded_test_beside_its_plan(self, tab, finish):
        page = tab.plan_page
        assert not page.recorded_button.isEnabled()         # typed values
        _predict(tab, finish, "Launch pressure", 45.0)
        choose(page.specimen_combo, "PT_S05")
        assert page.recorded_button.isEnabled()
        page.recorded_button.click()
        finish(tab.runner)
        assert page.table.rowCount() == 2
        plan, recorded = page.selected_plans()              # joined the selection
        assert not plan.recorded and recorded.recorded and recorded.number == 2
        titles = [c[0] for c in _COLUMNS]
        assert _cell(page.table, 1, "Flow stress", titles) == "Measured, PT_S05"
        assert _cell(page.table, 1, "Pulse shaper", titles) == "None"
        assert _cell(page.table, 1, "Specimen (mm)", titles) == "6.35 x 6.35"
        assert _cell(page.table, 1, "Gap set (mm)", titles) == "—"     # not on record
        # The gun and the law are the campaign's, so the plan is the shot.
        for title in ("Pressure (psi)", "Velocity (m/s)", "Incident (MPa)",
                      "True strain (%)", "Specimen stress (MPa)", "Trap gap (mm)",
                      "Bar end travel (mm)"):
            assert _planned(tab, title, 1) == pytest.approx(
                _planned(tab, title, 0), rel=0.02), title
        curves, pulses, rates = (plot._traces for plot in page.plots.plots)
        assert (len(curves), len(pulses), len(rates)) == (2, 6, 2)

        page.recorded_button.click()                        # already there
        finish(tab.runner)
        assert page.table.rowCount() == 2

    def test_start_from_a_trap_gap(self, tab, finish):
        page = tab.plan_page
        _predict(tab, finish, "Momentum trap gap", 1.85)
        assert page.value_spin.decimals() == 2
        assert _planned(tab, "Trap gap (mm)") == _planned(tab, "Gap set (mm)") == 1.85
        assert _planned(tab, "Bar end travel (mm)") > 1.85
        _predict(tab, finish, "Striker velocity", 20.0)
        titles = [c[0] for c in _COLUMNS]
        row = page.table.currentRow()
        assert _cell(page.table, row, "Gap set (mm)", titles) == "—"
        assert float(_cell(page.table, row, "Trap gap (mm)", titles)) > 0.0

    def test_a_closed_trap_has_no_gap_to_start_from(self, tab, finish):
        page = tab.plan_page
        choose(page.trap_combo, "MomentumTrap_Full")
        _predict(tab, finish, "Momentum trap gap", 1.85)
        assert "no gap to start from" in tab.problem_label.text()
        assert page.table.rowCount() == 0

    def test_a_recorded_test_that_cannot_be_read_says_why(self, tab, finish):
        page = tab.plan_page
        choose(page.specimen_combo, "PT_S02")
        test, = page._tests[DYN + "PT_S02"]
        pd.DataFrame({"time": [0.0]}).to_parquet(test.processed)
        page.recorded_button.click()
        finish(tab.runner)
        assert "analyse the test again" in tab.problem_label.text()
        assert page.table.rowCount() == 0


@pytest.fixture
def controlled(tab):
    """Flag the campaign's material as export controlled."""
    flag = (URIRef(DYN + "PT_NoCard"), URIRef(DYN + "isExportControlled"), Literal(True))
    tab._om.graph.add(flag)
    yield
    tab._om.graph.remove(flag)


class TestExportWarning:
    """Every plot names the controlled material it shows, for its data export."""

    def test_planned_and_recorded_rows(self, tab, finish, controlled):
        page = tab.plan_page
        names = page.plots.plots[0].controlled_materials
        assert names() == []                            # nothing plotted
        _predict(tab, finish, "Launch pressure", 40.0)
        assert names() == ["PT_NoCard"]
        choose(page.specimen_combo, page.specimen_combo.itemData(1).rsplit("#", 1)[-1])
        page.recorded_button.click()
        finish(tab.runner)
        assert len(page.selected_plans()) == 2
        assert names() == ["PT_NoCard"]

    def test_recorded_tests_page(self, tab, finish, controlled):
        page = tab.tests_page
        names = page.plots.plots[0].controlled_materials
        assert names() == []
        page.compare(page.tests()[:1])
        finish(tab.runner)
        assert names() == ["PT_NoCard"]


class TestTestsPage:
    def test_compare_all(self, tab, finish):
        page = tab.tests_page
        assert page.table.rowCount() == 10
        page.compare(page.tests())
        finish(tab.runner)
        for row in range(10):
            for title in _HEADERS[:_NOTES]:
                if "error" in title:
                    assert abs(float(_cell(page.table, row, title, _HEADERS))) < 2.5, title
        assert page.summary_label.text().startswith("10 tests predicted with Catalog power law")
        page.table.selectRow(4)
        assert len(page.plots.plots[0]._traces) == 5

    def test_a_result_lands_in_its_row_whatever_the_order(self, tab, finish):
        page = tab.tests_page
        page.table.sortByColumn(2, Qt.SortOrder.DescendingOrder)
        page.table.selectRow(0)
        test, = page.selected_tests()
        assert test.pressure == pytest.approx(65.0 * PSI, rel=1e-4)
        page.compare([test])
        finish(tab.runner)
        velocity = float(_cell(page.table, 0, "Velocity (m/s)", _HEADERS))
        assert velocity == pytest.approx(GUN.velocity(65.0 * PSI), rel=0.01)
        assert _cell(page.table, 1, "Velocity (m/s)", _HEADERS) == "—"

    def test_only_the_checked_methods(self, tab, finish):
        page = tab.tests_page
        for method, check in page.method_checks.items():
            check.setChecked(method == "direct")
        page.compare(page.tests()[:1])
        finish(tab.runner)
        assert list(page._compared()[0].predictions) == ["direct"]
        page.method_checks["direct"].setChecked(False)
        page.compare(page.tests()[:1])
        assert "at least one way" in tab.problem_label.text()

    def test_an_unreadable_file_is_a_note(self, tab, finish):
        page = tab.tests_page
        test = page.tests()[0]
        pd.DataFrame({"time": [0.0]}).to_parquet(test.processed)
        page.compare([test])
        finish(tab.runner)
        assert "analyse the test again" in _cell(page.table, 0, "Notes", _HEADERS)
        assert "1 could not be read" in page.summary_label.text()

    def test_another_flow_stress_drops_the_results(self, tab, finish):
        page = tab.tests_page
        page.compare(page.tests()[:2])
        finish(tab.runner)
        tab.material_bar.flow_changed.emit()
        assert not page._compared()
        assert _cell(page.table, 0, "Velocity (m/s)", _HEADERS) == "—"

    def test_a_running_comparison_stops_with_its_flow_stress(self, tab, finish):
        page = tab.tests_page
        page.compare(page.tests())
        tab.material_bar.flow_changed.emit()
        finish(tab.runner)
        assert not page._results
        assert page.summary_label.text() == "10 analysed tests of this material"

    def test_export(self, tab, finish, tmp_path, monkeypatch):
        page = tab.tests_page
        page.compare(page.tests()[:2])
        finish(tab.runner)
        page.export(tmp_path / "out.csv")
        table = pd.read_csv(tmp_path / "out.csv")
        assert list(table.test) == ["PT_S00_SHPBTest", "PT_S01_SHPBTest"]
        assert set(table.material) == {"PT_NoCard"}
        assert set(table.flow_stress) == {"Catalog power law (Literature)"}

    def test_export_controlled_stays_out_of_the_synced_tree(
        self, tab, finish, tmp_path, monkeypatch,
    ):
        page, synced = tab.tests_page, tmp_path / "synced"
        synced.mkdir()
        monkeypatch.setattr(config_mod.config, "USER_DATA_DIR", synced)
        page.compare(page.tests()[:1])
        finish(tab.runner)
        flag = (URIRef(DYN + "PT_NoCard"), URIRef(DYN + "isExportControlled"), Literal(True))
        tab._om.graph.add(flag)
        try:
            page.export(synced / "out.csv")
            assert "export-controlled" in tab.problem_label.text()
            assert not (synced / "out.csv").exists()
            page.export(tmp_path / "out.csv")
            assert (tmp_path / "out.csv").exists()
        finally:
            tab._om.graph.remove(flag)


class TestRefresh:
    def test_new_records_appear_and_choices_stay(self, tab, finish, campaign):
        _, _, root = campaign
        page = tab.plan_page
        page.rise_spin.setValue(12.0)
        tab.show()
        finish(tab.runner)
        tab.hide()
        write_specimen(root / "PT_New", "PT_New")
        measured = pd.read_parquet(
            root / "PT_S00" / "processed" / "PT_S00_SHPBTest_processed.parquet")
        write_test(root / "PT_New", "PT_New", 20.0 * PSI, None)
        measured.to_parquet(root / "PT_New" / "processed" / "PT_New_SHPBTest_processed.parquet")
        tab._om.bump_disk_reload_count()
        tab.show()
        finish(tab.runner)
        assert tab.tests_page.table.rowCount() == 11
        assert "11 recorded shots" in page.launch_label.text()
        assert page.striker_combo.currentData() == DYN + "PT_Striker18"
        assert tab.material_bar.material == DYN + "PT_NoCard"
        assert page.rise_spin.value() == 12.0

    def test_showing_it_again_reads_nothing(self, tab):
        tab.show()
        tab.hide()
        tab.show()
        assert not tab.runner.is_busy
