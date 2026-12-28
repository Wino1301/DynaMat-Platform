"""
Integration test: the SHPB wizard's export and the Qt-free writer write the same record.

The wizard's ``ExportPage`` delegates to
:func:`dynamat.mechanical.shpb.io.record_writer.write_test_bundle`, with the
page graphs its pages recorded; the headless SHPB service calls the same
writer and lets it build the page graphs itself.  This module pins that
the same analysis state gives isomorphic records both ways (timestamps
aside), and that the record passes the real gate.

Workflow:
  1. Replay the frozen ``DYNML-SS316-0040`` test (its raw CSV, stored
     windows and shifts) through :mod:`dynamat.mechanical.shpb.pipeline`
     into a headless ``AnalysisState``; copy it into the wizard's
     ``SHPBAnalysisState``.  The elastic case: the state the headless
     service builds for a synthetic bar-on-bar shot (its analysis stage,
     dry run), captured where it calls the writer.
  2. GUI: each wizard page records its ``_build_page_graph``; the export
     page's ``_export_test`` writes the bundle (dialogs and hub push
     stubbed).
  3. Headless: the same state through ``write_test_bundle``.
  4. Compare the two TTLs without the creation / analysis / file
     timestamps; check the gate passed.
  5. The same with operator values (2026-10-19): operator windows,
     pulse points, threshold and a shift over the computed ones; both
     routes write the same computed / operator pairs.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` and its sub-instances; ``dyn:hasCreatedDate`` /
  ``dyn:hasAnalysisTimestamp`` (the only triples allowed to differ, with
  the time in the name and end of the ``dyn:SHPBAnalysisActivity`` and on
  the certificate)
- ``dyn:ElasticTest`` / ``dyn:GaugeCalibrationCertificate`` /
  ``dyn:hasMeasuredWaveSpeed`` -- the elastic record

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb.pages` -- the GUI path
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- the writer

Fixtures used:
  - ``service_data_tree`` / ``service_ontology_manager`` (conftest) with
    the SHPB catalog; ``qtbot``.
"""

from __future__ import annotations

import copy
import dataclasses
import shutil
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QMessageBox
from rdflib import Graph, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic
from rdflib.namespace import PROV, RDF

DYN = "https://dynamat.utep.edu/ontology#"
USER = DYN + "User_SvcTester"   # conftest.CATALOG_TTL
FIXTURE_SPECIMEN = "DYNML-SS316-0040"
FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / FIXTURE_SPECIMEN
TEST_ID = "DYNML_SS316_0040_SHPBTest"
DYN_RUN = URIRef(DYN + "TheAnalysisRun")


def seed_fixture_specimen(specimens_dir: Path) -> Path:
    """Copy the fixture's specimen record (only) into *specimens_dir*; return its folder."""
    folder = specimens_dir / FIXTURE_SPECIMEN
    folder.mkdir(parents=True, exist_ok=True)
    source = FIXTURE_DIR / f"{FIXTURE_SPECIMEN}_specimen.ttl"
    (folder / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return folder
_VOLATILE = {URIRef(DYN + p) for p in ("hasCreatedDate", "hasAnalysisTimestamp", "hasModifiedDate")}
_VOLATILE |= {PROV.endedAtTime, PROV.generatedAtTime}


def replayed_state(om):
    """A headless state replaying the fixture test (stored windows and shifts)."""
    from dynamat.mechanical.shpb import pipeline as P
    from dynamat.mechanical.shpb.io import TestTTLLoader, resolve_equipment
    from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader
    from dynamat.mechanical.shpb.io.record_setup import (
        TEST_PLACEHOLDER, apply_pulse_uncertainties, compute_pulse_characteristics,
        stamp_computed_pulse_values,
    )
    from dynamat.mechanical.shpb.pipeline import load_specimen_data

    state = P.AnalysisState()
    TestTTLLoader(qudt_manager=om.qudt_manager, ontology_graph=om.graph).load(FIXTURE_DIR / f"{TEST_ID}.ttl", state)
    state.loaded_test_ttl = None
    state._loaded_from_previous = False
    state.csv_file_path = FIXTURE_DIR / "raw" / f"{TEST_ID}_raw.csv"
    state.specimen_id = FIXTURE_SPECIMEN
    state.specimen_uri = DYN + "DYNML_SS316_0040"
    state.specimen_data = load_specimen_data(state.specimen_uri, om)
    state.equipment_form_data[DYN + "hasTestID"] = TEST_ID
    state.equipment_form_data[DYN + "performedOn"] = state.specimen_uri
    # Catalog equipment reads, as the equipment page (no specimen-tree parse).
    state.equipment_properties = resolve_equipment(
        equipment_form_data=state.equipment_form_data, gauge_mapping=state.gauge_mapping,
        specimen_loader=SpecimenLoader(om))
    state.pulse_windows = P.effective_windows(state)
    P.segment_pulses(state, P.SPECIMEN_PULSES)
    P.apply_stored_shifts(state)
    # The five pulse values as the equipment form's rules compute them over
    # this (synthetic) catalog, then the page's uncertainties and stamp.
    from dynamat.ontology.input_contract import get_cached_contract

    outcome = get_cached_contract(om).rule_evaluator.evaluate(
        DYN + "SHPBCompression", state.equipment_form_data)
    for target, calc in outcome.calculations.items():
        if calc.status == "computed":
            state.equipment_form_data[target] = {
                "value": calc.value, "unit": calc.unit, "uncertainty": calc.uncertainty or None,
                "pattern": "quantity_value"}
    state.pulse_characteristics = compute_pulse_characteristics(
        state.equipment_properties, state.equipment_form_data, state.sampling_interval, om)
    apply_pulse_uncertainties(state.equipment_form_data, state.pulse_characteristics)
    # What the equipment page does on Next (the fixture predates the stamp).
    stamp_computed_pulse_values(state.equipment_form_data, DYN + TEST_PLACEHOLDER)
    P.calculate(state, om)
    P.evaluate_metrics(state, om)
    state.export_form_data = {}
    return state


def _as_wizard_state(headless):
    from dynamat.gui.widgets.analysis.shpb.state import SHPBAnalysisState

    gui = SHPBAnalysisState()
    for f in dataclasses.fields(gui):
        if hasattr(headless, f.name):
            setattr(gui, f.name, copy.deepcopy(getattr(headless, f.name)))
    return gui


def _without_volatile(path: Path) -> Graph:
    g = Graph()
    g.parse(str(path), format="turtle")
    # The analysis run is named after its time: one name for both records.
    run, = g.subjects(RDF.type, URIRef(DYN + "SHPBAnalysisActivity"))
    compared = Graph()
    for s, p, o in g:
        if p not in _VOLATILE:
            compared.add((DYN_RUN if s == run else s, p, DYN_RUN if o == run else o))
    return compared


@pytest.fixture(scope="module")
def om(service_ontology_manager):
    return service_ontology_manager


@pytest.fixture(scope="module")
def specimen_folder(service_data_tree, om):
    import dynamat.config as _cfg

    return seed_fixture_specimen(_cfg.config.SPECIMENS_DIR)


def _reset(folder: Path) -> None:
    for item in folder.iterdir():
        if item.name.endswith("_specimen.ttl"):
            continue
        shutil.rmtree(item) if item.is_dir() else item.unlink()
    seed_fixture_specimen(folder.parent)


def _wizard_export(gui, om, qtbot, monkeypatch) -> None:
    """Every page records its contribution, the export page writes (dialogs and push stubbed)."""
    from dynamat.gui.widgets.analysis.shpb.pages import (
        AlignmentPage, EquipmentPage, ExportPage, PulseDetectionPage, RawDataPage,
        ResultsPage, SegmentationPage,
    )
    from dynamat.gui.widgets.analysis.shpb.pages import export_page as export_mod
    from dynamat.gui.widgets.validation_results_dialog import ValidationResultsDialog

    for key, cls in (("raw_data", RawDataPage), ("equipment", EquipmentPage),
                     ("pulse_detection", PulseDetectionPage), ("segmentation", SegmentationPage),
                     ("alignment", AlignmentPage), ("results", ResultsPage)):
        page = cls(state=gui, ontology_manager=om)
        qtbot.addWidget(page)
        graph = page._build_page_graph()
        assert graph is not None, key
        page._record_page_graph(graph, page_key=key)
    export = ExportPage(state=gui, ontology_manager=om)
    qtbot.addWidget(export)
    export._record_page_graph(export._build_page_graph(), page_key="export")
    monkeypatch.setattr(export, "get_current_user", lambda: USER)
    monkeypatch.setattr(export, "show_error", lambda *a, **k: pytest.fail(f"export error {a}"))
    monkeypatch.setattr(export, "show_warning", lambda *a, **k: None)
    monkeypatch.setattr(export_mod, "push_saved_paths", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(ValidationResultsDialog, "exec", lambda self: 0)
    assert export._export_test() is True


def _assert_isomorphic(gui_graph: Graph, io_graph: Graph) -> None:
    _, only_gui, only_io = graph_diff(to_isomorphic(gui_graph), to_isomorphic(io_graph))
    assert isomorphic(gui_graph, io_graph), (sorted(map(str, only_gui))[:10], sorted(map(str, only_io))[:10])


def test_wizard_export_equals_the_writer(om, specimen_folder, qtbot, monkeypatch):
    from dynamat.mechanical.shpb.io import write_test_bundle

    headless = replayed_state(om)
    gui = _as_wizard_state(headless)

    # -- GUI: every page records its contribution, the export page writes.
    _wizard_export(gui, om, qtbot, monkeypatch)
    gui_ttl = specimen_folder / f"{TEST_ID}.ttl"
    gui_graph = _without_volatile(gui_ttl)
    gui_files = sorted(p.relative_to(specimen_folder).as_posix()
                       for p in specimen_folder.rglob("*") if p.is_file())
    specimen_link = (specimen_folder / f"{FIXTURE_SPECIMEN}_specimen.ttl").read_text(encoding="utf-8")
    assert f"dyn:{TEST_ID}" in specimen_link

    # -- Headless: the same state, the writer builds the page graphs itself.
    _reset(specimen_folder)
    result = write_test_bundle(headless, ontology_manager=om, user=USER, is_new=True)
    assert result.ok, [v.message for v in result.report.errors] if result.report else result.errors
    assert result.linked_specimen
    io_graph = _without_volatile(result.ttl_path)
    io_files = sorted(p.relative_to(specimen_folder).as_posix()
                      for p in specimen_folder.rglob("*") if p.is_file())

    _assert_isomorphic(gui_graph, io_graph)
    # The record keeps its metrics and nothing that judges the test (2026-12-28).
    predicates = {str(p).rpartition("#")[2] for p in gui_graph.predicates()}
    assert "hasQualityMeasurement" in predicates
    assert not predicates & {"hasQualityAnnotation", "hasCriticalFailure",
                             "isAssessmentOverridden", "hasOverrideReason", "hasBody"}
    assert gui_files == io_files
    _reset(specimen_folder)


def test_wizard_export_equals_the_writer_searched(om, specimen_folder, qtbot, monkeypatch):
    """A searched alignment: the requested box and region, the search, its passes and chosen run.

    The wizard's alignment page records the headless writer's
    ``alignment_graph`` (schema 2026-10-16), so the two routes write the
    same search section.
    """
    from dynamat.mechanical.shpb.core.pulse_alignment import EnsembleAlignment, SearchPass
    from dynamat.mechanical.shpb.io import shift_search as SS
    from dynamat.mechanical.shpb.io import write_test_bundle

    _reset(specimen_folder)
    headless = replayed_state(om)
    p1 = SearchPass((800, 1200), (-3300, -2800), (1, 2, 3, 4, 5),
                    ((1000, -3066), (1002, -3060), (998, -3070), (1001, -3066), (1000, -3065)))
    p2 = SearchPass((900, 1100), (-3166, -2966), (6, 7, 8, 9, 10),
                    ((1001, -3066), (1000, -3066), (999, -3067), (1000, -3065), (1002, -3066)))
    result = EnsembleAlignment(1000, -3066, 7, (900, 1100), (-3166, -2966), (p1, p2))
    headless.shift_search = SS.from_ensemble(result, ensemble=True, fitness=0.8, is_elastic=False,
                                             front_index=headless.shift_search.front_index)
    headless.alignment_form_data.update({SS.TRANSMITTED_SHIFT: SS.box_dict(800, 1200),
                                         SS.REFLECTED_SHIFT: SS.box_dict(-3300, -2800),
                                         SS.SHIFT_SEARCH_REGION: SS.REGION_INDIVIDUALS["toe"]})
    gui = _as_wizard_state(headless)

    _wizard_export(gui, om, qtbot, monkeypatch)
    gui_graph = _without_volatile(specimen_folder / f"{TEST_ID}.ttl")
    _reset(specimen_folder)
    written = write_test_bundle(headless, ontology_manager=om, user=USER, is_new=True)
    assert written.ok, [v.message for v in written.report.errors] if written.report else written.errors
    io_graph = _without_volatile(written.ttl_path)
    _reset(specimen_folder)

    test, activity = URIRef(DYN + TEST_ID), URIRef(DYN + f"{TEST_ID}_shift_search")
    assert (test, URIRef(DYN + "hasShiftSearch"), activity) in io_graph
    assert (activity, URIRef(DYN + "hasChosenShiftRun"), URIRef(DYN + f"{TEST_ID}_shift_search_run")) in io_graph
    assert len(set(io_graph.objects(activity, URIRef(DYN + "hasShiftSearchPass")))) == 2
    _assert_isomorphic(gui_graph, io_graph)


def test_wizard_export_equals_the_writer_with_operator_values(om, specimen_folder, qtbot, monkeypatch):
    """An override record (2026-10-19): both routes write the same computed / operator pairs.

    The operator's windows over the detector's, the incident pulse points
    (14200 over the striker's 2L/C), the t = 0 threshold (0.1 over 0.08)
    and the transmitted shift (1010 over the searched 1000): each stored
    twice, the operator's ``prov:wasDerivedFrom`` the computed value.
    """
    from dynamat.mechanical.shpb.core.pulse_alignment import EnsembleAlignment, SearchPass
    from dynamat.mechanical.shpb.io import operator_values as OV
    from dynamat.mechanical.shpb.io import shift_search as SS
    from dynamat.mechanical.shpb.io import write_test_bundle

    _reset(specimen_folder)
    headless = replayed_state(om)
    p1 = SearchPass((800, 1200), (-3300, -2800), (1, 2, 3, 4, 5),
                    ((1000, -3066), (1002, -3060), (998, -3070), (1001, -3066), (1000, -3065)))
    p2 = SearchPass((900, 1100), (-3166, -2966), (6, 7, 8, 9, 10),
                    ((1001, -3066), (1000, -3066), (999, -3067), (1000, -3065), (1002, -3066)))
    search = SS.from_ensemble(EnsembleAlignment(1000, -3066, 7, (900, 1100), (-3166, -2966), (p1, p2)),
                              ensemble=True, fitness=0.8, is_elastic=False,
                              front_index=headless.shift_search.front_index)
    headless.shift_search = SS.with_overrides(search, 1010, None, is_elastic=False)
    headless.alignment_form_data.update({SS.TRANSMITTED_SHIFT: SS.box_dict(800, 1200),
                                         SS.REFLECTED_SHIFT: SS.box_dict(-3300, -2800),
                                         SS.SHIFT_SEARCH_REGION: SS.REGION_INDIVIDUALS["toe"],
                                         OV.FRONT_THRESHOLD: 0.1})
    headless.user_windows = dict(headless.pulse_windows)
    headless.computed_windows = {p: (s - 10, e - 10) for p, (s, e) in headless.pulse_windows.items()}
    headless.detection_form_data["incident"][OV.PULSE_POINTS] = 14200
    headless.detection_form_data["reflected"][OV.K_TRIALS] = "1500,1000,500"
    gui = _as_wizard_state(headless)

    _wizard_export(gui, om, qtbot, monkeypatch)
    gui_graph = _without_volatile(specimen_folder / f"{TEST_ID}.ttl")
    _reset(specimen_folder)
    written = write_test_bundle(headless, ontology_manager=om, user=USER, is_new=True)
    assert written.ok, [v.message for v in written.report.errors] if written.report else written.errors
    io_graph = _without_volatile(written.ttl_path)
    _reset(specimen_folder)

    test = URIRef(DYN + TEST_ID)
    derived = URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")
    assert len(list(io_graph.objects(test, URIRef(DYN + "hasTransmittedShift")))) == 2
    assert len(list(io_graph.objects(test, URIRef(DYN + "hasReflectedShift")))) == 1
    incident = io_graph.value(test, URIRef(DYN + "hasIncidentDetectionParams"))
    pair = OV.read_setting(io_graph, incident, OV.PULSE_POINTS)
    assert pair.user == 14200 and pair.computed == headless.pulse_characteristics["pulse_points"]
    assert OV.read_window(io_graph, incident).user == headless.pulse_windows["incident"]
    reflected = io_graph.value(test, URIRef(DYN + "hasReflectedDetectionParams"))
    assert OV.read_setting(io_graph, reflected, OV.K_TRIALS).user == "1500,1000,500"
    alignment = io_graph.value(test, URIRef(DYN + "hasAlignmentParams"))
    assert OV.read_setting(io_graph, alignment, OV.FRONT_THRESHOLD).user == 0.1
    assert len(list(io_graph.subject_objects(derived))) >= 1 + 3 + 1 + 1   # shift, windows, points, threshold
    _assert_isomorphic(gui_graph, io_graph)


# ----------------------------------------------------------------------
# Elastic (bar-on-bar) test
# ----------------------------------------------------------------------

_ELASTIC_CONDITIONS = {
    "hasTestType": "ElasticTest",
    "hasTestDate": "2026-04-11",
    "hasStrikerBar": "StrikerBar_SC350_18in_0375in",
    "hasIncidentBar": "IncidentBar_SC350_8ft_0375in",
    "hasTransmissionBar": "TransmissionBar_SC350_6ft_0375in",
    "hasStrikerVelocity": {"value": 20.0, "uncertainty": 0.01},
    "hasLubricationCondition": "Lubrication_Both",
}


def _bar_on_bar_csv(path: Path) -> Path:
    """Incident and transmitted pulses where the conftest catalog geometry puts them."""
    import numpy as np
    import pandas as pd

    dt, c, n = 12.5e-9, 4953.321, 130000
    lag, pulse = int(round(2.1336 / c / dt)), int(round(0.9144 / c / dt))
    ramp = np.linspace(0, 1, 800)

    def shaped(start, amplitude):
        x = np.zeros(n)
        x[start:start + pulse] = amplitude
        x[start:start + 800] *= ramp
        x[start + pulse - 800:start + pulse] *= ramp[::-1]
        return x

    rng = np.random.default_rng(5)
    pd.DataFrame({"time": np.arange(n) * dt * 1e3,
                  "incident": shaped(30000, -1.0) + 0.002 * rng.standard_normal(n),
                  "transmitted": shaped(30000 + lag, -0.98) + 0.002 * rng.standard_normal(n),
                  }).to_csv(path, index=False)
    return path


def elastic_state(om, csv: Path):
    """The state the headless service hands the writer for a bar-on-bar shot (dry run)."""
    from dynamat.mechanical.shpb.io import record_writer
    from dynamat.services.shpb_tests import RawInput, save_shpb_test

    captured = []
    real = record_writer.write_test_bundle

    def capture(state, **kwargs):
        captured.append(copy.deepcopy(state))
        return real(state, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(record_writer, "write_test_bundle", capture)
        result = save_shpb_test(
            _ELASTIC_CONDITIONS, USER, stage="analysis", mode="create", ontology_manager=om,
            raw=RawInput(csv=csv, gauges={"incident": "dyn:StrainGauge_SHPB_001",
                                          "transmitted": "dyn:StrainGauge_SHPB_002"}),
            run_search_checks=False)
    assert result.ok and result.is_elastic, (result.errors, [v.message for v in result.gate_violations])
    return captured[0]


def test_wizard_export_equals_the_writer_elastic(om, service_data_tree, qtbot, monkeypatch, tmp_path):
    import dynamat.config as _cfg
    from dynamat.mechanical.shpb.io import write_test_bundle

    root = _cfg.config.ELASTIC_DIR
    headless = elastic_state(om, _bar_on_bar_csv(tmp_path / "shot.csv"))
    folder = root / headless.test_id
    assert headless.is_elastic and not folder.exists()
    gui = _as_wizard_state(headless)

    _wizard_export(gui, om, qtbot, monkeypatch)
    gui_graph = _without_volatile(folder / f"{headless.test_id}.ttl")
    gui_files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    shutil.rmtree(folder)

    result = write_test_bundle(headless, ontology_manager=om, user=USER, is_new=True)
    assert result.ok, [v.message for v in result.report.errors] if result.report else result.errors
    io_graph = _without_volatile(result.ttl_path)
    io_files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    shutil.rmtree(folder)

    test = URIRef(DYN + headless.test_id)
    assert (test, URIRef(DYN + "hasCalibrationCertificate"), None) in io_graph
    assert (test, URIRef(DYN + "hasMeasuredWaveSpeed"), None) not in io_graph   # only on a dyn:isEchoUnusable bar
    _assert_isomorphic(gui_graph, io_graph)
    assert gui_files == io_files


def test_dry_run_writes_nothing(om, specimen_folder):
    from dynamat.mechanical.shpb.io import write_test_bundle

    before = sorted(p.name for p in specimen_folder.rglob("*"))
    result = write_test_bundle(replayed_state(om), ontology_manager=om, user=USER, dry_run=True)
    assert result.report is not None and result.report.conforms
    assert not result.written
    assert sorted(p.name for p in specimen_folder.rglob("*")) == before
