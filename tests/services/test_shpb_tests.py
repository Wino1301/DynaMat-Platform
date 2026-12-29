"""
Tests for :mod:`dynamat.services.shpb_tests`: the headless SHPB test save.

A temp data tree (``service_data_tree``) holds the synthetic SHPB catalog
and the frozen ``DYNML-SS316-0040`` specimen; its stored test supplies the
lab-log conditions, the raw CSV and the operator's windows and shifts.

Validates that:
- the setup stage derives the five pulse characteristics (stamped
  ``Computed``), the test ID and the test type, passes the setup-stage
  gate, writes nothing on a dry run, and on apply writes the record,
  links the specimen and leaves a record ``incomplete_records`` reports;
- a setup save refuses what the service sets or derives (stamps, a
  different ``dyn:hasUser`` / ``dyn:hasTestID``, a disagreeing pulse
  value, ``dyn:hasMeasuredWaveSpeed``), an elastic test type on a
  specimen, no user, an unknown specimen, an existing record on create;
- a setup edit keeps the creation stamps;
- k-trials are an operator value pair too: the session-lent and a
  stored legacy list are the operator's, beside the computed default;
- the analysis stage with the operator's windows and shifts (2026-10-19)
  still detects and searches: the record keeps the computed windows and
  shifts and the operator's beside them (``dc:source "User"``,
  ``prov:wasDerivedFrom`` the computed value), applies the operator's,
  runs the checks and writes their diagnostics and the run dashboard
  (row file, ``runs.csv``, ``run_data.json`` with both strain gauges,
  ``index.html``); a dry run writes nothing to the data tree; operator
  values equal to the computed ones are stored once, as computed;
- a searched analysis reports pass 2's spread and member agreement on the
  result and the dashboard summary (E, peak stress), and records the
  search (schema 2026-10-16): the requested box and its region on
  ``dyn:AlignmentParams``, the shifts on the test (``Computed``,
  ``prov:wasGeneratedBy`` the ``dyn:ShiftSearchActivity``, the pass-2
  spread as uncertainty), the activity's passes and chosen run; no
  deprecated property is written;
- a box is a corridor (lower < upper; a pinned box is refused);
- a saved search, re-analysed unchanged, replays with one seeded search on
  its last pass's box and the chosen seed and keeps its record;
- with no windows and shifts it detects (``Computed``) and searches the
  region centred on the geometric shift pair (``Computed``, seed kept);
- an analysis edit of an analysed record (the fixture's stored operator
  analysis, a legacy record: unsourced windows, shifts and pulse points
  are the operator's) starts from its stored choices: the stored
  operator windows, shifts and pulse points 15383 stay in effect over
  the recomputed computed values (14768, the stubbed search's pair),
  segmentation threshold 0.001 is kept, the seeded search gets the
  stored region and seed; ``drop_overrides`` discards the stored
  operator values; a caller's choice still wins over the stored one;
- replay or search on an edit is ``pipeline.search_mode``'s rule (the
  wizard's alignment page applies it too): the stored box given again
  (``{"hasTransmittedShift": {"lower_bound", "upper_bound"}}``), the t = 0
  threshold or a seed on a record that stores none replay; a changed
  weight or k-linear runs the ensemble on the stored box, not widened; a
  changed box is the caller's (``given``), not widened;
- an applied analysis edit keeps the setup record's creation stamps,
  writes the bundle files and passes the full gate; a setup edit of the
  analysed record is refused;
- repeated setup and analysis saves in one process leave ``om.graph``
  the size it was and never parse the specimen tree into it (the gate
  types the specimen from its own record);
- an alignment output (a deprecated result property) given as an
  analysis choice is refused, the deprecated search-bound keys with the
  replacement named; a 0 weight (minimum 0) is not filled by default; the
  service's analysis forms keep zeros (``keep_zeros``), so a given (or
  stored) 0 FBC weight is searched and written as 0, as on the wizard's
  form since audit D2;
- an elastic (bar-on-bar) test: the setup stage allocates the dated
  ``ELASTIC_SHPB_<date>_<NNNN>`` ID, derives the type, names no
  specimen and passes the setup gate (dry run writes nothing; the next
  create gets the next number); it refuses a specimen, a missing date, a
  different ID, an edit without an ID; the analysis detects two pulses,
  searches one shift, writes the certificate and the measured wave
  speed, runs the bar-on-bar checks, and never triggers the consensus on
  a dry run (an applied write does); operator windows / one shift equal
  to the computed ones are stored as computed only; a reflected window,
  choice or shift is refused;
- ``tools/migrations/backfill_measurement_windows.py`` (H49) on the
  fixture's pre-2026-12-28 record: indices only where the replay
  reproduces the stored value, the same ones a re-analysis writes, every
  other byte kept, a second run adds nothing.

Ontology Terms
--------------
- ``dyn:SHPBCompression``, ``dyn:SHPBCompressionSetupShape``
- ``dyn:hasPulseWindow`` / ``dyn:hasPulsePoints`` / ``dyn:hasFrontThreshold``
  (operator value pairs); ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift``
  (box and result), ``dyn:ShiftSearchActivity`` / ``dyn:ShiftSearchPass`` /
  ``dyn:ShiftSearchRun``; the legacy fixture's ``dyn:hasTransmittedSearchMin`` ...
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` / ``dyn:hasModifiedBy``

Fixtures used:
  - ``service_data_tree`` / ``service_ontology_manager`` (conftest).
"""

from __future__ import annotations

import difflib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import PROV, RDF, XSD

DYN = "https://dynamat.utep.edu/ontology#"
QUDT = "http://qudt.org/schema/qudt/"
USER = DYN + "User_SvcTester"
#: The operator the fixture's analysed record names.
STORED_OPERATOR = DYN + "User_ErwinCazares"
SPECIMEN = "DYNML-SS316-0040"
TEST_ID = "DYNML_SS316_0040_SHPBTest"
FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / SPECIMEN
RAW_CSV = FIXTURE_DIR / "raw" / f"{TEST_ID}_raw.csv"
STORED_WINDOWS = {"incident": (31868, 47250), "transmitted": (73817, 89199),
                  "reflected": (68672, 84054)}
#: The operator's detection thresholds for this record (the ontology default,
#: 6000 / 4000 / 2000, finds a single tensile candidate, the wrong one).
OPERATOR_K_TRIALS = {"incident": "5000,2000,1000", "transmitted": "1500,1000,800",
                     "reflected": "1500,1000,500"}
STORED_SHIFTS = (1000, -3066)

#: The fixture test's conditions as a lab log gives them.
CONDITIONS = {
    "performedOn": SPECIMEN,
    "hasTestDate": "2025-05-29",
    "hasStrikerBar": "StrikerBar_SC350_18in_0375in",
    "hasIncidentBar": "IncidentBar_SC350_8ft_0375in",
    "hasTransmissionBar": "TransmissionBar_SC350_6ft_0375in",
    "hasStrikerVelocity": {"value": 21.69, "uncertainty": 0.01},
    "hasStrikerLaunchPressure": {"value": 75, "unit": "unit:PSI", "uncertainty": 1},
    "hasBarrelOffset": {"value": 0.75, "unit": "unit:IN"},
    "hasPulseShaper": "PulseShaper_CU101_3mm_381um",
    "hasLubricationCondition": "Lubrication_Both",
}


@pytest.fixture(scope="module")
def om(service_ontology_manager):
    return service_ontology_manager


@pytest.fixture
def folder(service_data_tree):
    """A fresh copy of the fixture specimen (record only) in the temp tree."""
    import dynamat.config as _cfg

    target = _cfg.config.SPECIMENS_DIR / SPECIMEN
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    source = FIXTURE_DIR / f"{SPECIMEN}_specimen.ttl"
    (target / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    yield target
    shutil.rmtree(target, ignore_errors=True)


def _save(om, conditions=None, **kwargs):
    from dynamat.services.shpb_tests import save_shpb_test

    kwargs.setdefault("user", USER)
    return save_shpb_test(dict(CONDITIONS if conditions is None else conditions),
                          ontology_manager=om, **kwargs)


def _raw():
    from dynamat.services.shpb_tests import RawInput

    return RawInput(csv=RAW_CSV, gauges={"incident": "dyn:StrainGauge_SHPB_001",
                                          "transmitted": "dyn:StrainGauge_SHPB_002"})


def _one_search(bounds_t, bounds_r, seed, shifts):
    """What a stubbed ``pipeline.search_shifts`` returns: one seeded member on the box."""
    from dynamat.mechanical.shpb.core.pulse_alignment import EnsembleAlignment, SearchPass

    one = SearchPass(tuple(bounds_t), tuple(bounds_r), (seed,), (tuple(shifts),))
    return EnsembleAlignment(shifts[0], shifts[1], seed, tuple(bounds_t), tuple(bounds_r), (one,))


def _stub_search(calls, record):
    """A ``pipeline.search_shifts`` stand-in: records its call, sets ``state.shift_search``, applies (900, -3050)."""
    from dynamat.mechanical.shpb import pipeline as P
    from dynamat.mechanical.shpb.io.shift_search import from_ensemble

    def search(state, *, bounds_t, bounds_r, seed, dt_ms=None, ensemble=True, widen=False):
        calls.append(record(state, tuple(bounds_t), tuple(bounds_r), seed, ensemble, widen))
        result = _one_search(bounds_t, bounds_r, seed, (900, -3050))
        state.shift_search = from_ensemble(result, ensemble=ensemble, fitness=0.5, front_index=None,
                                           is_elastic=state.is_elastic)
        P.apply_stored_shifts(state)
        return result

    return search


_DEPRECATED = ("hasTransmittedShiftValue", "hasReflectedShiftValue", "hasTransmittedSearchMin",
               "hasTransmittedSearchMax", "hasReflectedSearchMin", "hasReflectedSearchMax",
               "hasAlignmentSeed", "hasShiftSource")


def _pair(graph, node, prop):
    """``(computed, operator's)`` of one operator value pair on *node* (io.operator_values)."""
    from dynamat.mechanical.shpb.io import operator_values as OV

    if prop == "window":
        pair = OV.read_window(graph, node)
    else:
        pair = OV.read_setting(graph, node, DYN + prop)
    return pair.computed, pair.user


def _velocities(graph) -> dict[str, list[float]]:
    """The test's striker velocities, by value role."""
    found: dict[str, list[float]] = {}
    for node in graph.objects(URIRef(DYN + TEST_ID), URIRef(DYN + "hasStrikerVelocity")):
        (role,) = [str(cls).split("#")[-1] for cls in graph.objects(node, RDF.type) if str(cls).startswith(DYN)]
        found.setdefault(role, []).append(graph.value(node, URIRef(QUDT + "numericValue")).toPython())
    return found


def _shift_pair(graph, prop):
    """``{source: value}`` of one shift on the test, and the operator QV's derivation target's source."""
    dc_source = URIRef("http://purl.org/dc/terms/source")
    numeric = URIRef("http://qudt.org/schema/qudt/numericValue")
    values = {str(graph.value(v, dc_source)): v for v in graph.objects(URIRef(DYN + TEST_ID), URIRef(DYN + prop))}
    out = {source: graph.value(v, numeric).toPython() for source, v in values.items()}
    if "User" in values:
        derived = graph.value(values["User"], URIRef("http://www.w3.org/ns/prov#wasDerivedFrom"))
        out["derived_from"] = str(graph.value(derived, dc_source))
    return out


def _no_deprecated(graph) -> bool:
    return not any((None, URIRef(DYN + p), None) in graph for p in _DEPRECATED)


def _files(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def _messages(result) -> list[str]:
    return list(result.errors) + [str(v.message) for v in result.gate_violations]


# ============================================================================
# Setup stage
# ============================================================================

class TestSetup:
    def test_dry_run_derives_and_writes_nothing(self, om, folder):
        before = _files(folder)
        result = _save(om)
        assert result.ok, _messages(result)
        assert not result.written and _files(folder) == before
        assert result.test_id == TEST_ID
        derived = {k.rsplit("#", 1)[-1] for k in result.derived}
        assert {"hasPulseDuration", "hasPulseLength", "hasPulseSpeed", "hasPulseStrainAmplitude",
                "hasPulseStressAmplitude", "hasTestID", "hasTestType"} <= derived
        duration = result.values[DYN + "hasPulseDuration"]
        assert duration["source"] == "Computed"
        assert duration["value"] == pytest.approx(0.184603, rel=1e-5)
        strain = result.values[DYN + "hasPulseStrainAmplitude"]   # carries the velocity's uncertainty
        assert strain["source"] == "Computed" and strain["uncertainty"] > 0
        # Held as the form's spinbox holds them (round_calculated; audit D3).
        from dynamat.ontology.core.precision import round_calculated
        for prop in ("hasPulseDuration", "hasPulseLength", "hasPulseSpeed", "hasPulseStrainAmplitude",
                     "hasPulseStressAmplitude"):
            value = result.values[DYN + prop]["value"]
            assert value == round_calculated(value), prop
        assert result.values[DYN + "hasBarrelOffset"]["unit"].endswith("IN")

    def test_apply_writes_links_and_is_incomplete(self, om, folder):
        from dynamat.ontology.record_stages import incomplete_records

        result = _save(om, dry_run=False)
        assert result.ok and result.written, _messages(result)
        assert result.ttl_path == folder / f"{TEST_ID}.ttl"
        assert _files(folder) == sorted([f"{SPECIMEN}_specimen.ttl", f"{TEST_ID}.ttl"])
        assert f"dyn:{TEST_ID}" in (folder / f"{SPECIMEN}_specimen.ttl").read_text(encoding="utf-8")
        graph = Graph().parse(result.ttl_path, format="turtle")
        test = URIRef(DYN + TEST_ID)
        assert (test, URIRef(DYN + "hasUser"), URIRef(USER)) in graph
        assert (test, URIRef(DYN + "hasCreatedBy"), URIRef(USER)) in graph
        assert str(test) in incomplete_records(graph, om.graph)

        again = _save(om, dry_run=False)
        assert any("already exists" in e for e in again.errors)

    @pytest.mark.parametrize("extra, fragment", [
        ({"hasCreatedBy": USER}, "provenance stamp"),
        ({"hasUser": "dyn:User_Someone"}, "dyn:hasUser is the saving user"),
        ({"hasTestID": "OTHER_SHPBTest"}, "dyn:hasTestID is derived"),
        ({"hasPulseDuration": 0.5}, "hasPulseDuration"),
        ({"hasMeasuredWaveSpeed": 4950}, "written by the analysis"),
        ({"hasTestType": "ElasticTest"}, "has no specimen"),
        ({"hasSurfaceRoughness": 1}, "is not a SHPB test form field"),
        ({"hasLubrication": True}, "dyn:hasLubrication is not a SHPB test form field"),  # off the form 2026-12-16
    ])
    def test_refusals(self, om, folder, extra, fragment):
        result = _save(om, {**CONDITIONS, **extra})
        assert not result.ok
        assert any(fragment in m for m in _messages(result)), _messages(result)

    def test_agreeing_derived_value_is_accepted(self, om, folder):
        assert _save(om, {**CONDITIONS, "hasPulseLength": 914.4}).ok

    def test_needs_user_and_specimen(self, om, folder):
        assert any("No user" in e for e in _save(om, user="").errors)
        assert any("not a known dyn:User" in e for e in _save(om, user="dyn:Nobody").errors)
        missing = _save(om, {**CONDITIONS, "performedOn": "DYNML-SS316-9999"})
        assert any("No specimen record" in e for e in missing.errors)
        assert any("performedOn" in e for e in _save(om, {"hasTestDate": "2025-05-29"}).errors)

    def test_edit_keeps_creation_stamps(self, om, folder):
        first = _save(om, dry_run=False)
        assert first.ok, _messages(first)
        created = Graph().parse(first.ttl_path, format="turtle").value(
            URIRef(DYN + TEST_ID), URIRef(DYN + "hasCreatedDate"))
        edit = _save(om, {"performedOn": SPECIMEN,
                          "hasStrikerLaunchPressure": {"value": 80, "unit": "unit:PSI"}},
                     mode="edit", dry_run=False)
        assert edit.ok, _messages(edit)
        graph = Graph().parse(edit.ttl_path, format="turtle")
        test = URIRef(DYN + TEST_ID)
        assert graph.value(test, URIRef(DYN + "hasCreatedDate")) == created
        assert graph.value(test, URIRef(DYN + "hasModifiedBy")) == URIRef(USER)
        # stored conditions kept, the supplied one replaced
        assert graph.value(test, URIRef(DYN + "hasStrikerBar")) == URIRef(DYN + "StrikerBar_SC350_18in_0375in")
        pressure = graph.value(test, URIRef(DYN + "hasStrikerLaunchPressure"))
        assert graph.value(pressure, URIRef("http://qudt.org/schema/qudt/numericValue")).toPython() == 80


# ============================================================================
# Analysis stage
# ============================================================================

@pytest.fixture
def setup_record(om, folder):
    result = _save(om, dry_run=False)
    assert result.ok, _messages(result)
    return folder


@pytest.fixture
def analysed_record(folder):
    """The fixture specimen with its stored, operator-analysed test record (TTL only)."""
    source = FIXTURE_DIR / f"{TEST_ID}.ttl"
    (folder / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return folder


class TestAnalysis:
    def test_operator_windows_and_shifts(self, om, setup_record, tmp_path, monkeypatch):
        """The operator's windows and shifts over the computed ones (2026-10-19).

        The search is stubbed (it returns 900 / -3050 on the box it is
        given); detection runs for real with the ontology defaults.  The
        record keeps both values of each shift and window that differs.
        """
        from dynamat.mechanical.shpb import pipeline as P

        calls = []
        monkeypatch.setattr(P, "search_shifts", _stub_search(calls, lambda state, *rest: rest))
        before = _files(setup_record)
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       windows=STORED_WINDOWS, shifts=STORED_SHIFTS, report_dir=tmp_path,
                       run_search_checks=False)
        assert result.ok, _messages(result)
        assert _files(setup_record) == before                    # dry run
        assert calls                                              # the search ran for the computed shifts
        assert (result.window_source, result.shift_source) == ("User", "User")
        assert result.windows == STORED_WINDOWS and result.shifts == STORED_SHIFTS
        assert result.computed_shifts == (900, -3050)
        assert result.checks is not None and result.checks.results
        assert result.diagnostics and all(p.exists() for p in result.diagnostics.values())
        assert {"row", "csv", "data", "index"} <= set(result.diagnostics)
        assert result.elapsed_s > 0 and result.summary["peak_stress_mpa"] > 0
        assert (result.summary["incident_gauge"], result.summary["transmission_gauge"]) == (
            "StrainGauge_SHPB_001", "StrainGauge_SHPB_002")
        data = json.loads(result.diagnostics["data"].read_text(encoding="utf-8"))
        test = next(t for t in data["tests"] if t["id"] == TEST_ID)
        assert test["gauges"] == {"incident": "StrainGauge_SHPB_001", "transmission": "StrainGauge_SHPB_002"}
        assert TEST_ID in result.diagnostics["index"].read_text(encoding="utf-8")
        graph = result.record.graph
        test, align = URIRef(DYN + TEST_ID), URIRef(DYN + f"{TEST_ID}_alignment")
        dc_source = URIRef("http://purl.org/dc/terms/source")
        numeric = URIRef("http://qudt.org/schema/qudt/numericValue")
        assert (dc_source, numeric, align) and graph.value(test, URIRef(DYN + "hasShiftSearch")) is not None
        for prop, value, computed in (("hasTransmittedShift", 1000, 900), ("hasReflectedShift", -3066, -3050)):
            assert _shift_pair(graph, prop) == {"Computed": computed, "User": value, "derived_from": "Computed"}
        assert graph.value(test, URIRef(DYN + "hasFrontIndex")) is not None
        assert _no_deprecated(graph)
        assert result.shift_search["applied_sources"] == ["User", "User"]
        detect = URIRef(DYN + f"{TEST_ID}_incident_detect")
        computed_window, user_window = _pair(graph, detect, "window")
        assert user_window == STORED_WINDOWS["incident"] and computed_window == result.computed_windows["incident"]
        assert graph.value(detect, URIRef(DYN + "hasWindowSource")) is None       # deprecated, not written

    def test_detect_and_search(self, om, setup_record):
        """A new analysis searches around the v2 rules' pair, not the geometry.

        StrainGauge_SHPB_002's catalog distance puts the geometric T ~6000
        samples late (the operator's T is 1000, the geometric 7150): from
        the geometric box the ensemble asked even after one widening
        (R7).  The toe rung's box holds the fitness's optimum: no widening,
        no ask, both shifts within the operator's p90 scatter (425 T).
        """
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       analysis={p: {"hasKTrials": k} for p, k in OPERATOR_K_TRIALS.items()},
                       seed=3, run_search_checks=False)
        assert result.ok, _messages(result)
        assert result.search_region == "toe" and not result.alignment_search["widened"]
        assert result.detection_source == {p: "given" for p in ("incident", "transmitted", "reflected")}
        assert (result.window_source, result.shift_source) == ("Computed", "Computed")
        assert result.expected_shifts is not None
        first = result.alignment_search["passes"][0]
        c_t, c_r = result.search_centre
        assert (first["bounds_t"], first["bounds_r"]) == ([c_t - 500, c_t + 500], [c_r - 500, c_r + 500])
        assert len(result.alignment_search["passes"]) == 2 and 3 <= result.seed <= 12
        # pass 2's spread and agreement: reported on the result and recorded on the search
        assert result.ensemble_spread == tuple(result.alignment_search["passes"][1]["spread"])
        agree, members = result.member_agreement
        assert members == 5 and 1 <= agree <= 5
        graph, test = result.record.graph, URIRef(DYN + TEST_ID)
        assert _no_deprecated(graph)
        activity = graph.value(test, URIRef(DYN + "hasShiftSearch"))
        assert activity == URIRef(DYN + f"{TEST_ID}_shift_search")
        assert graph.value(activity, URIRef(DYN + "hasShiftSearchMethod")) == URIRef(DYN + "SeededDEEnsemble")
        assert graph.value(activity, URIRef(DYN + "hasUser")) == URIRef(USER)
        assert graph.value(activity, URIRef(DYN + "hasCreatedBy")) == URIRef(USER)
        align = graph.value(test, URIRef(DYN + "hasAlignmentParams"))
        assert graph.value(activity, URIRef("http://www.w3.org/ns/prov#used")) == align
        assert graph.value(align, URIRef(DYN + "hasShiftSearchRegion")) == URIRef(DYN + "ToeSearchRegion")
        record = result.shift_search
        assert record["method"] == "SeededDEEnsemble" and record["seed"] == result.seed
        assert record["passes"][0]["bounds_t"] == first["bounds_t"] and record["passes"][0]["first_seed"] == 3
        assert record["passes"][-1]["agreeing"] == agree
        uncertainty = URIRef("http://qudt.org/schema/qudt/standardUncertainty")
        shift_t = graph.value(test, URIRef(DYN + "hasTransmittedShift"))
        assert graph.value(shift_t, uncertainty).toPython() == pytest.approx(result.ensemble_spread[0], rel=1e-5)
        assert graph.value(shift_t, URIRef("http://www.w3.org/ns/prov#wasGeneratedBy")) == activity
        assert abs(result.shifts[0] - STORED_SHIFTS[0]) <= 425 and abs(result.shifts[1] - STORED_SHIFTS[1]) <= 425
        by = {c.number: c for c in result.checks.results}
        assert by[7].key == "S" and by[8].key == "E"
        # the t = 0 descriptor: the operator's 0.08 and the candidates' toe strains, never a failure
        assert by[11].status in ("pass", "warn")
        descriptor = result.checks.facts["front_threshold"]
        assert descriptor["chosen"] == pytest.approx(0.08) and len(descriptor["candidates"]) == 10
        for pulse, (start, _) in result.windows.items():
            # same wave as the operator's window (a quarter pulse; the pulse length differs)
            assert abs(start - STORED_WINDOWS[pulse][0]) < 4000, (pulse, result.windows)

    def test_detection_takes_the_session_records_modal_parameters(self, om, setup_record):
        """A record of the same session (date, bars, gauges) lends its detection parameters.

        The neighbour is the fixture's operator-analysed record under
        another specimen ID: its per-pulse k-trials (the operator's) lie
        over the ontology default, which picks the wrong reflected wave on
        this record; the record being analysed has no stored detection.
        """
        import dynamat.config as _cfg

        neighbour_dir = _cfg.config.SPECIMENS_DIR / "DYNML-SS316-0041"
        neighbour_dir.mkdir(parents=True, exist_ok=True)
        text = (FIXTURE_DIR / f"{TEST_ID}.ttl").read_text(encoding="utf-8")
        (neighbour_dir / "DYNML_SS316_0041_SHPBTest.ttl").write_text(
            text.replace("DYNML_SS316_0040", "DYNML_SS316_0041").replace("DYNML-SS316-0040", "DYNML-SS316-0041"),
            encoding="utf-8")
        try:
            result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                           shifts=STORED_SHIFTS, run_search_checks=False)
            assert result.ok, _messages(result)
            assert result.detection_source == {p: "session (1)" for p in ("incident", "transmitted", "reflected")}
            graph, test = result.record.graph, URIRef(DYN + TEST_ID)
            reflected = graph.value(test, URIRef(DYN + "hasReflectedDetectionParams"))
            # the session-lent list is an operator value beside the computed default (2026-10-19)
            assert _pair(graph, reflected, "hasKTrials") == ("6000,4000,2000", "1500,1000,500")
            for pulse, (start, _) in result.windows.items():
                assert abs(start - STORED_WINDOWS[pulse][0]) < 4000, (pulse, result.windows)
            other = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                          shifts=STORED_SHIFTS, run_search_checks=False,
                          analysis={"reflected": {"hasKTrials": "2500,1000"}})
            assert other.detection_source["reflected"] == "given"
        finally:
            shutil.rmtree(neighbour_dir, ignore_errors=True)

    def test_apply_keeps_stamps_and_passes_the_full_gate(self, om, setup_record):
        test = URIRef(DYN + TEST_ID)
        created = Graph().parse(setup_record / f"{TEST_ID}.ttl", format="turtle").value(
            test, URIRef(DYN + "hasCreatedDate"))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       windows=STORED_WINDOWS, shifts=STORED_SHIFTS, dry_run=False,
                       run_search_checks=False)
        assert result.ok and result.written, _messages(result)
        files = _files(setup_record)
        assert f"raw/{TEST_ID}_raw.csv" in files and f"processed/{TEST_ID}_processed.csv" in files
        graph = Graph().parse(result.ttl_path, format="turtle")
        assert graph.value(test, URIRef(DYN + "hasCreatedDate")) == created
        assert graph.value(test, URIRef(DYN + "hasModifiedBy")) == URIRef(USER)
        # the analysis is a run of its own, which made the two processed files
        run = graph.value(test, URIRef(DYN + "hasAnalysis"))
        when = graph.value(test, URIRef(DYN + "hasAnalysisTimestamp")).toPython()
        assert run == URIRef(f"{test}_Analysis_{when:%Y%m%dT%H%M%S}")
        assert (run, RDF.type, URIRef(DYN + "SHPBAnalysisActivity")) in graph
        assert {str(graph.value(f, URIRef(DYN + "hasFilePath"))) for f in graph.subjects(PROV.wasGeneratedBy, run)
                } == {f"processed/{TEST_ID}_processed.csv", f"processed/{TEST_ID}_processed.parquet"}
        assert set(graph.objects(run, PROV.used)) == {URIRef(f"{test}_raw_csv")}
        assert _velocities(graph) == {"MeasuredValue": [21.69], "DeterminedValue": [pytest.approx(31.8, abs=0.3)]}

        # A re-analysis starts from the stored record: the gate's reading is its
        # condition (the amplitudes follow it), the pulse's is determined again.
        again = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      run_search_checks=False)
        assert again.ok, _messages(again)
        assert _velocities(again.record.graph) == {
            role: [pytest.approx(value)] for role, (value,) in _velocities(graph).items()}
        amplitude, numeric = URIRef(DYN + "hasPulseStrainAmplitude"), URIRef(QUDT + "numericValue")
        assert again.record.graph.value(again.record.graph.value(test, amplitude), numeric) == graph.value(
            graph.value(test, amplitude), numeric)

        refused = _save(om, mode="edit")
        assert any("is analysed" in e for e in refused.errors)

    def test_files_are_checksummed_and_regenerate_to_the_same_bytes(self, om, setup_record, monkeypatch,
                                                                    tmp_path):
        """Also after the catalog's wave speed moved: the record's own is used.

        The recording has more decimals than the stored raw CSV keeps, as
        an oscilloscope's does.
        """
        import numpy as np
        import pandas as pd

        from dynamat.mechanical.shpb import regenerate as R
        from dynamat.mechanical.shpb.io import equipment_resolver
        from dynamat.ontology import payload_checksum as PC

        def resolve(shift):
            def resolved(**kwargs):
                equipment = equipment_resolver.resolve_equipment(**kwargs)
                equipment["incident_bar"]["wave_speed"] += shift
                return equipment
            return resolved

        recording = pd.read_csv(RAW_CSV)
        noise = np.random.default_rng(0).uniform(-4e-7, 4e-7, (len(recording), 2))
        recording[["incident", "transmitted"]] += noise
        recording.to_csv(tmp_path / "scope.csv", index=False, float_format="%.9f")
        raw_input = replace(_raw(), csv=tmp_path / "scope.csv")

        # A catalog value with more digits than rdflib writes.
        monkeypatch.setattr("dynamat.mechanical.shpb.io.resolve_equipment", resolve(0.000459570298))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=raw_input,
                       windows=STORED_WINDOWS, shifts=STORED_SHIFTS, dry_run=False, run_search_checks=False)
        assert result.written, _messages(result)
        graph = Graph().parse(result.ttl_path, format="turtle")
        paths = {kind: setup_record / where for kind, where in (
            ("raw_csv", f"raw/{TEST_ID}_raw.csv"),
            ("processed_csv", f"processed/{TEST_ID}_processed.csv"),
            ("processed_parquet", f"processed/{TEST_ID}_processed.parquet"))}
        linked = set(graph.objects(URIRef(DYN + TEST_ID), URIRef(DYN + "hasAnalysisFile")))
        nodes = {DYN + f"{TEST_ID}_raw_csv": paths["raw_csv"],
                 **{DYN + PC.processed_file_name(TEST_ID, kind, PC.digest_file(paths[f"processed_{kind}"])):
                    paths[f"processed_{kind}"] for kind in ("csv", "parquet")}}
        assert linked == {URIRef(uri) for uri in nodes}
        for uri, path in nodes.items():
            assert PC.read_checksums(graph, URIRef(uri)) == {PC.digest_file(path)}
        # every series of the processed files points at both, by their versioned names
        assert not {str(o) for o in graph.objects(None, URIRef(DYN + "hasDataFile"))} - set(nodes)

        speeds = list(graph.objects(URIRef(DYN + TEST_ID), URIRef(DYN + "hasPulseSpeed")))
        assert len(speeds) == 1
        speed = graph.value(speeds[0], URIRef("http://qudt.org/schema/qudt/numericValue")).toPython()
        assert f"{speed:.10f}".endswith("3214595703")

        csv = paths["processed_csv"].read_bytes()
        shutil.rmtree(setup_record / "processed")
        monkeypatch.setattr(R, "resolve_equipment", resolve(-30.0))
        again = R.regenerate_specimen(SPECIMEN, om, apply=True, specimens_dir=setup_record.parent)
        assert again.ok and len(again.written) == 2, again.skipped
        assert (again.raw_status, again.csv_status) == (PC.SAME, PC.SAME)
        assert not again.wave_speed_from_catalog
        assert paths["processed_csv"].read_bytes() == csv

        # Neither a changed raw file nor a record without a speed stops it; both are said.
        raw = paths["raw_csv"]
        raw.write_bytes(raw.read_bytes().replace(b"\r\n", b"\n"))
        ttl = Path(result.ttl_path)
        ttl.write_text(ttl.read_text(encoding="utf-8").replace("dyn:hasPulseSpeed", "dyn:wasPulseSpeed"),
                       encoding="utf-8")
        again = R.regenerate_specimen(SPECIMEN, om, specimens_dir=setup_record.parent, force=True)
        assert again.ok and again.wave_speed_from_catalog
        assert (again.raw_status, again.csv_status) == (PC.DIFFERS, PC.DIFFERS)

    def test_a_version_a_run_read_outlives_the_next_analysis(self, om, setup_record, tmp_path, monkeypatch):
        """Analysed, read by a saved run, analysed again with another shift."""
        from kept_analysis_helpers import save_run

        from dynamat.config import config
        from dynamat.mechanical.shpb import regenerate as R
        from dynamat.ontology import kept_analyses, payload_checksum as PC

        monkeypatch.setattr(config, "resolve_specimen_dir", lambda _id: setup_record)

        def analyse(shifts):
            result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                           windows=STORED_WINDOWS, shifts=shifts, dry_run=False, run_search_checks=False)
            assert result.written, _messages(result)
            csv = setup_record / "processed" / f"{TEST_ID}_processed.csv"
            digest = PC.digest_file(csv)
            return DYN + PC.processed_file_name(TEST_ID, "csv", digest), digest

        old, digest = analyse(STORED_SHIFTS)
        kept, = kept_analyses.keep_run_inputs(save_run(tmp_path, {old: digest})).folders
        stored = {path: path.read_bytes() for path in kept.rglob("*") if path.is_file()}
        new, current = analyse(tuple(shift + 5 for shift in STORED_SHIFTS))
        assert new != old

        assert {path: path.read_bytes() for path in stored} == stored
        graph = Graph().parse(setup_record / f"{TEST_ID}.ttl", format="turtle")
        path = setup_record / str(graph.value(URIRef(old), URIRef(DYN + "hasFilePath")))
        assert path.is_relative_to(kept) and PC.digest_file(path) == digest
        test = URIRef(DYN + TEST_ID)
        assert URIRef(old) not in set(graph.objects(test, URIRef(DYN + "hasAnalysisFile")))
        assert URIRef(new) in set(graph.objects(test, URIRef(DYN + "hasAnalysisFile")))
        assert len(set(graph.subjects(RDF.type, URIRef(DYN + "SHPBAnalysisActivity")))) == 2
        # the record with its history obeys the same rules, and rebuilds the current file
        from dynamat.ontology.input_contract import get_cached_contract

        report = get_cached_contract(om).validate_graph(graph, scope_subjects={old})
        assert report.conforms, report.violations
        again = R.regenerate_specimen(SPECIMEN, om, specimens_dir=setup_record.parent, force=True)
        assert again.csv_status == PC.SAME

    def test_alignment_output_is_not_a_choice(self, om, setup_record):
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       analysis={"alignment": {"hasTransmittedShiftValue": 1000}})
        assert any("hasTransmittedShiftValue is not a alignment form field" in e for e in result.errors)

    def test_deprecated_box_keys_name_the_replacement(self, om, setup_record):
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       analysis={"alignment": {"hasTransmittedSearchMin": -300, "hasTransmittedSearchMax": 0}})
        assert sum('"hasTransmittedShift": {"lower_bound"' in e for e in result.errors) == 2, result.errors

    def test_a_box_above_its_upper_bound_is_refused(self, om, setup_record):
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       analysis={"alignment": {"hasTransmittedShift": {"lower_bound": 5, "upper_bound": 0}}})
        assert any("is not below upper bound" in e for e in result.errors), result.errors
        pinned = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       analysis={"alignment": {"hasTransmittedShift": {"lower_bound": 5, "upper_bound": 5}}})
        assert any("pass shifts=" in e for e in pinned.errors), pinned.errors

    def test_zero_is_unfilled_only_at_the_spinbox_minimum(self, om):
        from dynamat.services._form_values import FormValues, evaluator_for

        form = FormValues(om, evaluator_for(om), DYN + "AlignmentParams", label="alignment",
                          errors=[], warnings=[])
        values = form.normalise({"hasRampMatchWeight": 0.0, "hasToeWeight": 0.5})
        assert values == {DYN + "hasToeWeight": 0.5}

    def test_analysis_forms_keep_zeros(self, om):
        """``keep_zeros``: a 0 weight is a choice (the SHPB service's analysis forms)."""
        from dynamat.services._form_values import FormValues, evaluator_for

        form = FormValues(om, evaluator_for(om), DYN + "AlignmentParams", label="alignment",
                          errors=[], warnings=[], keep_zeros=True)
        assert form.normalise({"hasFBCWeight": 0, "hasRampMatchWeight": 0.0}) == {
            DYN + "hasFBCWeight": 0.0, DYN + "hasRampMatchWeight": 0.0}

    def test_a_given_zero_weight_is_searched_and_written(self, om, analysed_record, monkeypatch):
        """A 0 FBC weight is searched with 0 (it was dropped, so the default 0.035 ran)."""
        from dynamat.mechanical.shpb import pipeline as P

        weights = []
        monkeypatch.setattr(P, "search_shifts", _stub_search(
            weights, lambda state, *_: P.alignment_weights(state.alignment_form_data)))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       run_search_checks=False, analysis={"alignment": {"hasFBCWeight": 0}})
        assert not result.errors, result.errors
        assert weights and weights[0]["fbc"] == 0.0
        alignment = result.record.graph.value(URIRef(DYN + TEST_ID), URIRef(DYN + "hasAlignmentParams"))
        assert result.record.graph.value(alignment, URIRef(DYN + "hasFBCWeight")).toPython() == 0.0

    def test_reanalysis_starts_from_the_stored_choices(self, om, analysed_record, monkeypatch):
        """An edit of an analysed record re-runs the operator's detection and seeded search.

        The fixture's stored choices differ from the ontology defaults:
        segmentation threshold 0.001 (default 0.01), pulse points 15383
        (the striker gives 14768), per-pulse k-trials, search bounds
        [800, 1000] / [-3100, -3000]; its stored shifts are outputs and
        are not carried.  The seeded search itself is stubbed (it records
        the region and seed it is given; ``test_detect_and_search`` runs
        the real one); detection and segmentation run for real.
        """
        from dynamat.mechanical.shpb import pipeline as P

        calls = []
        monkeypatch.setattr(P, "search_shifts", _stub_search(
            calls, lambda state, bt, br, seed, ensemble, widen: (bt, br, seed, ensemble)))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       run_search_checks=False)
        assert not result.errors, result.errors
        # stored region, one seeded search (the replay); legacy record: default seed
        assert calls == [((800, 1000), (-3100, -3000), 1, False)]
        assert result.search_region == "stored"
        # the legacy record's unsourced shifts are the operator's: kept over the recomputed ones
        assert result.stored_shifts == STORED_SHIFTS and result.shifts == STORED_SHIFTS
        assert result.computed_shifts == (900, -3050)
        assert result.search_bounds == ((800, 1000), (-3100, -3000))
        # the legacy unsourced windows equal the recomputed ones: stored once, as computed
        assert result.shift_source == "User" and result.window_source == "Computed"
        assert result.windows == STORED_WINDOWS == result.computed_windows
        graph, test = result.record.graph, URIRef(DYN + TEST_ID)
        segmentation = graph.value(test, URIRef(DYN + "hasSegmentationParams"))
        # every plain setting of the old record: the operator's beside the default, or computed when equal
        assert _pair(graph, segmentation, "hasSegmentThreshold") == (pytest.approx(0.01), pytest.approx(0.001))
        assert _pair(graph, segmentation, "hasSegmentSignTolerance") == (0.0, None)
        incident = graph.value(test, URIRef(DYN + "hasIncidentDetectionParams"))
        # the stored 15383 is the operator's; the computed 2L/C is recorded beside it
        assert _pair(graph, incident, "hasPulsePoints") == (14768, 15383)
        # the stored (legacy) list is the operator's, beside the computed default
        assert _pair(graph, incident, "hasKTrials") == ("6000,4000,2000", "5000.0,2000.0,1000.0")
        assert _pair(graph, incident, "hasMinSeparation") == (12000, 11814)
        assert _pair(graph, incident, "hasDetectionLowerBound") == (10000, None)
        assert _pair(graph, incident, "hasDetectionUpperBound") == (115000, 50000)
        reflected = graph.value(test, URIRef(DYN + "hasReflectedDetectionParams"))
        for name, individual in (("hasDetectionPolarity", "TensilePolarity"), ("hasSelectionMetric", "MedianMetric")):
            # the individual itself: no source, so no pair
            assert list(graph.objects(reflected, URIRef(DYN + name))) == [URIRef(DYN + individual)]
        alignment = graph.value(test, URIRef(DYN + "hasAlignmentParams"))
        # the stored 0.08 equals the computed threshold: stored once, as computed
        assert _pair(graph, alignment, "hasFrontThreshold") == (pytest.approx(0.08), None)
        for prop in ("hasTransmittedShift", "hasReflectedShift"):
            assert _shift_pair(graph, prop)["derived_from"] == "Computed"
        # The legacy record's box becomes the requested box; the replay is one seeded search.
        assert result.stored_seed is None and _no_deprecated(graph)
        assert result.shift_search["method"] == "SingleSeededSearch"
        assert result.shift_search["passes"][0]["bounds_t"] == [800, 1000]
        lower = URIRef("http://qudt.org/schema/qudt/lowerBound")
        box_t = graph.value(alignment, URIRef(DYN + "hasTransmittedShift"))
        assert graph.value(box_t, lower).toPython() == 800.0
        assert graph.value(alignment, URIRef(DYN + "hasShiftSearchRegion")) is None   # unknown for a legacy box
        # A legacy record replays with the fitness it was aligned with: its own
        # four weights, the timing terms (absent then) at 0, not the defaults.
        weights = P.alignment_weights({str(prop): value.toPython()
                                       for prop, value in graph.predicate_objects(alignment)
                                       if isinstance(value, Literal)})
        assert weights == {"fbc": 0.35, "ccc": 0.25, "srcv": 0.25, "nrmse": 0.15,
                           "ramp": 0.0, "linearity": 0.0, "toe": 0.0, "timing": 0.0}
        assert graph.value(alignment, URIRef(DYN + "hasToeWeight")) is not None   # written out

    @pytest.mark.parametrize("alignment, seed, ensemble", [
        ({}, None, False),                                                  # the replay
        ({"hasTransmittedShift": {"lower_bound": 800, "upper_bound": 1000}}, None, False),   # the stored box
        ({"hasFrontThreshold": 0.12}, None, False),                         # not a search input
        ({}, 7, False),                       # no stored seed (legacy): the given one runs the replay
        ({"hasToeWeight": 0.5}, None, True),
        ({"hasKLinear": 0.3}, None, True),
    ])
    def test_replay_or_search_is_the_rule_the_wizard_applies(
        self, om, analysed_record, monkeypatch, alignment, seed, ensemble,
    ):
        """``pipeline.search_mode`` decides, as on the wizard's alignment page.

        Unchanged search inputs (the stored values given again, the t = 0
        threshold) replay; a changed weight or k-linear runs the ensemble
        on the stored box, not widened (the record's box: a bound hit is
        an ask).
        """
        from dynamat.mechanical.shpb import pipeline as P

        calls = []
        monkeypatch.setattr(P, "search_shifts", _stub_search(
            calls, lambda state, bt, br, seed, ensemble, widen: (bt, br, seed, ensemble, widen)))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       run_search_checks=False, analysis={"alignment": alignment}, seed=seed)
        assert not result.errors, result.errors
        assert calls == [((800, 1000), (-3100, -3000), seed or 1, ensemble, False)]
        assert result.search_region == "stored"

    def test_a_changed_box_is_the_callers_and_never_widens(self, om, analysed_record, monkeypatch):
        from dynamat.mechanical.shpb import pipeline as P

        calls = []
        monkeypatch.setattr(P, "search_shifts", _stub_search(
            calls, lambda state, bt, br, seed, ensemble, widen: (bt, br, ensemble, widen)))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       run_search_checks=False,
                       analysis={"alignment": {"hasTransmittedShift": {"lower_bound": 700, "upper_bound": 1100}}})
        assert not result.errors, result.errors
        assert calls == [((700, 1100), (-3100, -3000), True, False)]
        assert result.search_region == "given"
        graph, test = result.record.graph, URIRef(DYN + TEST_ID)
        alignment = graph.value(test, URIRef(DYN + "hasAlignmentParams"))
        assert graph.value(alignment, URIRef(DYN + "hasShiftSearchRegion")) == URIRef(DYN + "GivenSearchRegion")

    def test_realign_aligns_with_the_current_method(self, om, analysed_record, monkeypatch):
        """``realign=True`` drops the stored alignment inputs; the operator values stay.

        The stored record's threshold is raised to 0.12 (the ontology
        default is 0.08): an operator value, kept over the computed 0.08;
        its search region and
        weights give way to a new analysis's (the region around the v2 pair, the
        ontology's weights and seed).  The detection is still the stored one.
        """
        from dynamat.mechanical.shpb import pipeline as P
        from dynamat.mechanical.shpb.core.pulse_alignment import DEFAULT_WEIGHTS

        ttl = analysed_record / f"{TEST_ID}.ttl"
        text = ttl.read_text(encoding="utf-8")
        assert text.count("dyn:hasFrontThreshold 8e-02") == 1
        ttl.write_text(text.replace("dyn:hasFrontThreshold 8e-02", "dyn:hasFrontThreshold 1.2e-01"),
                       encoding="utf-8")
        calls = []
        monkeypatch.setattr(P, "search_shifts", _stub_search(
            calls, lambda state, bt, br, seed, ensemble, widen: (
                bt, br, seed, P.alignment_weights(state.alignment_form_data), ensemble, widen)))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       run_search_checks=False, realign=True)
        assert not result.errors, result.errors
        (bounds_t, bounds_r, seed, weights, ensemble, widen), = calls
        assert (bounds_t, bounds_r) != ((800, 1000), (-3100, -3000))      # not the stored region
        assert ensemble and widen and result.search_region == "toe"
        assert seed == 1 and weights == DEFAULT_WEIGHTS
        assert result.windows == STORED_WINDOWS                            # detection kept
        graph, test = result.record.graph, URIRef(DYN + TEST_ID)
        alignment = graph.value(test, URIRef(DYN + "hasAlignmentParams"))
        assert _pair(graph, alignment, "hasFrontThreshold") == (pytest.approx(0.08), pytest.approx(0.12))
        assert result.shifts == STORED_SHIFTS and result.computed_shifts == (900, -3050)   # operator's kept

    def test_drop_overrides_keeps_the_computed_values_only(self, om, analysed_record, monkeypatch):
        """``drop_overrides=True``: the stored operator values give way to the computed ones."""
        from dynamat.mechanical.shpb import pipeline as P

        monkeypatch.setattr(P, "search_shifts", _stub_search([], lambda state, *rest: rest))
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       run_search_checks=False, drop_overrides=True,
                       analysis={p: {"hasKTrials": k} for p, k in OPERATOR_K_TRIALS.items()})
        assert not result.errors, result.errors
        assert (result.window_source, result.shift_source) == ("Computed", "Computed")
        assert result.shifts == (900, -3050) and result.windows == result.computed_windows
        graph, test = result.record.graph, URIRef(DYN + TEST_ID)
        incident = graph.value(test, URIRef(DYN + "hasIncidentDetectionParams"))
        assert _pair(graph, incident, "hasPulsePoints") == (14768, None)
        assert _pair(graph, incident, "window")[1] is None
        assert set(_shift_pair(graph, "hasTransmittedShift")) == {"Computed"}

    def test_a_reanalysed_override_record_keeps_its_operator_values(self, om, analysed_record, monkeypatch):
        """Write an override record, re-analyse it: the operator values stay, the computed ones are recomputed."""
        from dynamat.mechanical.shpb import pipeline as P

        monkeypatch.setattr(P, "search_shifts", _stub_search([], lambda state, *rest: rest))
        first = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      run_search_checks=False, dry_run=False, shifts=(1010, -3066),
                      analysis={"alignment": {"hasFrontThreshold": 0.1}})
        assert first.ok, _messages(first)
        again = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      run_search_checks=False)
        assert not again.errors, again.errors
        # the record's operator stays; the person analysing is on the run
        saved, test = again.record.graph, URIRef(DYN + TEST_ID)
        assert set(saved.objects(test, URIRef(DYN + "hasUser"))) == {URIRef(STORED_OPERATOR)}
        assert saved.value(saved.value(test, URIRef(DYN + "hasAnalysis")), URIRef(DYN + "hasUser")) == URIRef(USER)
        assert again.shifts == (1010, -3066) and again.computed_shifts == (900, -3050)
        assert again.windows == first.windows
        graph, test = again.record.graph, URIRef(DYN + TEST_ID)
        alignment = graph.value(test, URIRef(DYN + "hasAlignmentParams"))
        assert _pair(graph, alignment, "hasFrontThreshold") == (pytest.approx(0.08), pytest.approx(0.1))
        assert _shift_pair(graph, "hasTransmittedShift") == {"Computed": 900, "User": 1010,
                                                             "derived_from": "Computed"}
        # stating the computed value accepts it: the operator's is dropped
        accepted = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                         run_search_checks=False, shifts=(900, -3050),
                         analysis={"alignment": {"hasFrontThreshold": 0.08}})
        assert not accepted.errors, accepted.errors
        graph = accepted.record.graph
        assert set(_shift_pair(graph, "hasTransmittedShift")) == {"Computed"}
        alignment = graph.value(URIRef(DYN + TEST_ID), URIRef(DYN + "hasAlignmentParams"))
        assert _pair(graph, alignment, "hasFrontThreshold") == (pytest.approx(0.08), None)

    def test_a_saved_search_replays_and_keeps_its_record(self, om, setup_record, monkeypatch):
        """Write the new schema, read it back, replay it exactly (one seeded search), keep the evidence."""
        from dynamat.mechanical.shpb import pipeline as P

        first = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      analysis={p: {"hasKTrials": k} for p, k in OPERATOR_K_TRIALS.items()},
                      seed=3, run_search_checks=False, dry_run=False)
        assert first.ok and first.written, _messages(first)
        stored = Graph().parse(first.ttl_path, format="turtle")
        assert _no_deprecated(stored)
        real, calls = P.search_shifts, []

        def spy(state, **kwargs):
            calls.append((kwargs["bounds_t"], kwargs["bounds_r"], kwargs["seed"], kwargs["ensemble"]))
            return real(state, **kwargs)

        monkeypatch.setattr(P, "search_shifts", spy)
        again = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      run_search_checks=False)
        assert again.ok, _messages(again)
        last = first.shift_search["passes"][-1]
        assert calls == [(tuple(last["bounds_t"]), tuple(last["bounds_r"]), first.seed, False)]
        assert again.shifts == first.shifts and again.stored_shifts == first.shifts
        assert again.stored_seed == first.seed and again.search_region == "stored"
        assert again.shift_search == first.shift_search                  # the ensemble's record, kept
        assert again.windows == first.windows

    def test_a_caller_choice_wins_over_the_stored_one(self, om, analysed_record):
        result = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                       windows=STORED_WINDOWS, shifts=STORED_SHIFTS, run_search_checks=False,
                       analysis={"segmentation": {"hasSegmentThreshold": 0.01},
                                 "incident": {"hasPulsePoints": 14000, "hasDetectionLowerBound": 0}})
        assert not result.errors, result.errors
        graph, test = result.record.graph, URIRef(DYN + TEST_ID)
        segmentation = graph.value(test, URIRef(DYN + "hasSegmentationParams"))
        assert _pair(graph, segmentation, "hasSegmentThreshold") == (pytest.approx(0.01), None)   # the default again
        incident = graph.value(test, URIRef(DYN + "hasIncidentDetectionParams"))
        assert _pair(graph, incident, "hasPulsePoints") == (14768, 14000)
        assert _pair(graph, incident, "hasDetectionLowerBound") == (10000, 0)      # a given 0 is a value
        transmitted = graph.value(test, URIRef(DYN + "hasTransmittedDetectionParams"))
        assert _pair(graph, transmitted, "hasPulsePoints") == (14768, 15383)   # stored operator value

    def test_needs_raw_and_existing_record_for_edit(self, om, folder):
        assert any("raw signal" in e for e in _save(om, stage="analysis").errors)
        missing = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw())
        assert any("No test record to edit" in e for e in missing.errors)


class TestResponseEnd:
    """The operator's response end (``dyn:hasResponseEndIndex``, 2026-12-10) through the service.

    Given, it is written with the segment length it was set in and the
    summary reads up to it; a re-analysis carries it (``realign`` too),
    ``drop_overrides`` drops it, ``0`` clears it; an alignment in another
    segment length clears it with a warning, shifts other than the stored
    ones warn, an end before t = 0 is an error; ``analysis_choices``
    reports it.
    """

    END = DYN + "hasResponseEndIndex"

    @staticmethod
    def _stored(result):
        from dynamat.mechanical.shpb.io import operator_values as OV

        graph, test = result.record.graph, URIRef(DYN + TEST_ID)
        align = graph.value(test, URIRef(DYN + "hasAlignmentParams"))
        end = graph.value(align, URIRef(DYN + "hasResponseEndIndex"))
        frame = graph.value(align, URIRef(DYN + "hasCenteredSegmentPoints"))
        segmentation = graph.value(test, URIRef(DYN + "hasSegmentationParams"))
        points = OV.read_setting(graph, segmentation, OV.SEGMENT_POINTS).effective
        return (None if end is None else end.toPython()), frame.toPython(), int(points)

    def _first(self, om, monkeypatch, end=15000):
        from dynamat.mechanical.shpb import pipeline as P

        monkeypatch.setattr(P, "search_shifts", _stub_search([], lambda state, *rest: rest))
        first = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      run_search_checks=False, dry_run=False,
                      analysis={"alignment": {"hasResponseEndIndex": end}})
        assert first.ok, _messages(first)
        return first

    def _again(self, om, **kwargs):
        return _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                     run_search_checks=False, **kwargs)

    def test_given_is_written_in_its_frame_and_read_up_to(self, om, analysed_record, monkeypatch):
        first = self._first(om, monkeypatch)
        assert first.response_end == 15000 and first.summary["response_end"] == 15000
        end, frame, points = self._stored(first)
        assert end == 15000 and frame == points
        assert not any("response end" in w.lower() for w in first.warnings)

    def test_carried_by_a_reanalysis_and_by_realign(self, om, analysed_record, monkeypatch):
        self._first(om, monkeypatch)
        again = self._again(om)
        assert not again.errors, again.errors
        assert again.response_end == 15000 and self._stored(again)[0] == 15000
        assert not any("response end" in w.lower() or "shifts changed" in w for w in again.warnings)
        assert self._again(om, realign=True).response_end == 15000

    def test_dropped_by_drop_overrides_and_cleared_by_zero(self, om, analysed_record, monkeypatch):
        self._first(om, monkeypatch)
        dropped = self._again(om, drop_overrides=True)
        assert not dropped.errors and dropped.response_end is None and self._stored(dropped)[0] is None
        cleared = self._again(om, analysis={"alignment": {"hasResponseEndIndex": 0}})
        assert not cleared.errors and cleared.response_end is None and self._stored(cleared)[0] is None

    def test_another_segment_length_clears_it_with_a_warning(self, om, analysed_record, monkeypatch):
        first = self._first(om, monkeypatch)
        points = self._stored(first)[2]
        again = self._again(om, analysis={"segmentation": {"hasSegmentPoints": points - 1000}})
        assert not again.errors, again.errors
        assert again.response_end is None
        assert any("another segment" in w for w in again.warnings), again.warnings

    def test_moved_shifts_warn(self, om, analysed_record, monkeypatch):
        self._first(om, monkeypatch)
        again = self._again(om, shifts=(1010, -3066))
        assert again.response_end == 15000
        assert any("shifts changed" in w for w in again.warnings), again.warnings

    def test_an_end_before_t0_is_an_error(self, om, analysed_record, monkeypatch):
        from dynamat.mechanical.shpb import pipeline as P

        monkeypatch.setattr(P, "search_shifts", _stub_search([], lambda state, *rest: rest))
        result = self._again(om, analysis={"alignment": {"hasResponseEndIndex": 10}})
        assert any("before t = 0" in e for e in result.errors), result.errors

    def test_analysis_choices_report_it(self, om, analysed_record, monkeypatch):
        from dynamat.services.shpb_tests import analysis_choices

        self._first(om, monkeypatch)
        choices = analysis_choices(analysed_record / f"{TEST_ID}.ttl")
        assert choices["alignment"]["hasResponseEndIndex"] == 15000


class TestStrikerVelocityBackfill:
    """``tools/migrations/backfill_striker_velocity.py`` on the fixture's record, written before 2026-12-15."""

    @pytest.fixture
    def tool(self, monkeypatch):
        import importlib

        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools" / "migrations"))
        return importlib.import_module("backfill_striker_velocity")

    @pytest.fixture
    def stored(self, analysed_record):
        """The record with its raw CSV, in CRLF."""
        (analysed_record / "raw").mkdir()
        shutil.copy(RAW_CSV, analysed_record / "raw" / RAW_CSV.name)
        ttl = analysed_record / f"{TEST_ID}.ttl"
        text = ttl.read_text(encoding="utf-8").replace("\r\n", "\n")
        ttl.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        return ttl

    def _plan(self, tool, om, ttl, **kwargs):
        from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

        return tool.plan_record(ttl.parents[1], ttl, om, SpecimenLoader(om), **kwargs)

    def test_states_what_a_re_export_states_and_once(self, om, tool, stored):
        before = stored.read_bytes()
        plan = self._plan(tool, om, stored)
        assert (plan.status, plan.reason) == ("add", "")
        assert stored.read_bytes() == before                                  # a plan writes nothing
        assert plan.gate == pytest.approx(21.69) and plan.ratio == pytest.approx(1.46, abs=0.02)

        assert tool.apply([plan]) == 1
        after = stored.read_bytes()
        body = before[before.index(b"\r\n\r\n"):]
        assert body.rstrip(b"\r\n") in after and b"\n" not in after.replace(b"\r\n", b"")
        assert b"@prefix prov:" in after and b"@prefix prov:" not in before   # the legacy record bound none
        graph = Graph().parse(stored, format="turtle")
        node = next(n for n in graph.objects(URIRef(DYN + TEST_ID), URIRef(DYN + "hasStrikerVelocity"))
                    if (n, RDF.type, URIRef(DYN + "DeterminedValue")) in graph)
        assert graph.value(node, URIRef("http://www.w3.org/ns/prov#wasGeneratedBy")) == URIRef(DYN + TEST_ID)
        assert self._plan(tool, om, stored).status == "present"

        again = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      run_search_checks=False)
        assert again.ok, _messages(again)
        assert _velocities(again.record.graph)["DeterminedValue"] == [pytest.approx(plan.velocity, rel=1e-5)]

    def test_left_out(self, om, tool, stored):
        plan = self._plan(tool, om, stored, skip=frozenset({TEST_ID}))
        assert (plan.status, plan.reason) == ("skip", "left out (--skip)")

    def test_a_setup_record_has_no_pulse(self, om, tool, setup_record):
        plan = self._plan(tool, om, setup_record / f"{TEST_ID}.ttl")
        assert (plan.status, plan.reason) == ("skip", "not analysed (setup record)")


def _indices(graph) -> dict[str, tuple[int, int]]:
    """``{metric name: (start, end)}`` of the trust card's measurements that state their samples."""
    dqv = "http://www.w3.org/ns/dqv#"
    card = graph.value(URIRef(DYN + TEST_ID), URIRef(DYN + "hasScienceTrustCard"))
    found = {}
    for m in graph.objects(card, URIRef(dqv + "hasQualityMeasurement")):
        start = graph.value(m, URIRef(DYN + "hasStartIndex"))
        if start is not None:
            name = str(graph.value(m, URIRef(dqv + "isMeasurementOf"))).rsplit("#Metric_", 1)[-1]
            found[name] = (int(start), int(graph.value(m, URIRef(DYN + "hasEndIndex"))))
    return found


class TestMeasurementWindowsBackfill:
    """``tools/migrations/backfill_measurement_windows.py`` on the fixture's record, written before 2026-12-28 (H49)."""

    @pytest.fixture
    def tool(self, monkeypatch):
        import importlib

        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools" / "migrations"))
        return importlib.import_module("backfill_measurement_windows")

    @pytest.fixture
    def stored(self, analysed_record):
        """The record with its raw CSV, in CRLF."""
        (analysed_record / "raw").mkdir()
        shutil.copy(RAW_CSV, analysed_record / "raw" / RAW_CSV.name)
        ttl = analysed_record / f"{TEST_ID}.ttl"
        text = ttl.read_text(encoding="utf-8").replace("\r\n", "\n")
        ttl.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        return ttl

    def _plan(self, tool, om, ttl, **kwargs):
        from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

        return tool.plan_record(ttl.parents[1], ttl, om, SpecimenLoader(om), **kwargs)

    def test_indices_where_the_value_reproduces_as_a_re_analysis_writes_them(self, om, tool, stored):
        import pandas as pd

        before = stored.read_bytes()
        stored_graph = Graph().parse(stored, format="turtle")
        assert not _indices(stored_graph)
        plan = self._plan(tool, om, stored)
        assert plan.status == "add" and stored.read_bytes() == before        # a plan writes nothing
        # the fixture is an older copy of 0040: 14 of its values are not today's
        assert (plan.added, len(plan.differ), plan.no_signal) == (20, 14, 6)
        assert {"E_bal", "FBC_Plateau", "SCD", "BQI_offset", "SNR_trs"} <= set(_indices(
            Graph().parse(data=plan.text, format="turtle")))
        assert {"T_eq", "DSI", "TailTruncation"} <= set(plan.differ)

        assert tool.apply([plan]) == 1
        after = stored.read_bytes()
        assert b"\n" not in after.replace(b"\r\n", b"")                       # CRLF kept
        removed = [line for line in difflib.ndiff(before.decode().splitlines(), after.decode().splitlines())
                   if line.startswith("- ")]
        # a block that ended on its value gains " ;" there: no other line changes
        assert all(line.rstrip().endswith("]") or line.rstrip().endswith("],") for line in removed)
        graph = Graph().parse(stored, format="turtle")
        assert len(graph) == len(stored_graph) + 2 * plan.added
        migrated = _indices(graph)
        assert len(migrated) == plan.added
        card = graph.value(URIRef(DYN + TEST_ID), URIRef(DYN + "hasScienceTrustCard"))
        science = (int(graph.value(card, URIRef(DYN + "hasScienceWindowStart"))),
                   int(graph.value(card, URIRef(DYN + "hasScienceWindowEnd"))))
        assert science == (6988, 17756)
        assert migrated["FBC_Plateau"] == migrated["CCC"] == science          # the card's science window
        start, end = migrated["E_bal"]                                        # the pulse window holds it
        assert start < science[0] and end >= science[1]
        assert migrated["SCD"] == migrated["FSR_inc"] == (0, len(pd.read_csv(RAW_CSV)))  # the raw record
        assert self._plan(tool, om, stored).status == "present"               # a second run adds nothing

        again = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                      run_search_checks=False)
        assert again.ok, _messages(again)
        written = _indices(again.record.graph)
        assert {name: written[name] for name in migrated} == migrated

    def test_left_out(self, om, tool, stored):
        plan = self._plan(tool, om, stored, skip=frozenset({TEST_ID}))
        assert (plan.status, plan.reason) == ("skip", "--skip")

    def test_a_setup_record_has_no_card(self, om, tool, setup_record):
        plan = self._plan(tool, om, setup_record / f"{TEST_ID}.ttl")
        assert (plan.status, plan.reason) == ("skip", "no trust card")

    def test_two_measurements_of_one_metric_are_refused(self, tool):
        text = """@prefix dqv: <http://www.w3.org/ns/dqv#> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .

dyn:Card dqv:hasQualityMeasurement [ a dqv:QualityMeasurement ;
            dqv:isMeasurementOf dyn:Metric_E_bal ;
            dqv:value 1.1e0 ],
        [ a dqv:QualityMeasurement ;
            dqv:isMeasurementOf dyn:Metric_E_bal ;
            dqv:value 1.2e0 ] .
"""
        with pytest.raises(ValueError, match="two measurements of E_bal"):
            tool.insert_windows(text, URIRef(DYN + "Card"), {"E_bal": (0, 10)})

    def test_one_line_block(self, tool):
        text = ("@prefix dqv: <http://www.w3.org/ns/dqv#> .\n@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n\n"
                "dyn:Card dqv:hasQualityMeasurement [ a dqv:QualityMeasurement ; "
                "dqv:isMeasurementOf dyn:Metric_E_bal ; dqv:value 1.1e0 ] .\n")
        out = tool.insert_windows(text, URIRef(DYN + "Card"), {"E_bal": (4802, 19002)})
        assert "dqv:value 1.1e0 ; dyn:hasEndIndex 19002 ; dyn:hasStartIndex 4802 ]" in out

    @pytest.mark.parametrize("stored_value, replay, same", [
        (1.125671, 1.1256713, True),        # 7 significant digits
        (1.125671, 1.125675, False),
        (0.0, 0.0, True),
        (float("nan"), float("nan"), False),
    ])
    def test_agrees_to_the_stored_digits(self, tool, stored_value, replay, same):
        assert tool.agrees(stored_value, replay) is same


class TestOntologyGraphUntouched:
    """A save reads its own specimen record, never the specimen tree, and writes nothing to ``om.graph``.

    Until 2026-10-15 every save parsed the whole specimen tree into the
    shared graph (``SpecimenLoader.load_specimen_files`` in
    ``_SHPBSave._equipment``): +200k triples on the first save, +63k on
    each further one (re-parsed blank nodes are new nodes), and the gate,
    whose shapes graph copied it, slowed with each save.  The equipment
    is catalog data the graph already holds; the gate types
    ``dyn:performedOn`` from the specimen's own record.
    """

    @pytest.fixture
    def no_tree_parse(self, monkeypatch):
        from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

        def refuse(*_a, **_kw):
            raise AssertionError("the save parsed the specimen tree into the ontology graph")

        monkeypatch.setattr(SpecimenLoader, "load_specimen_files", refuse)

    def test_repeated_saves_leave_the_graph_as_it_was(self, om, setup_record, no_tree_parse):
        before = len(om.graph)
        for _ in range(2):
            setup = _save(om, mode="edit")
            assert setup.ok, _messages(setup)
            analysis = _save(om, {"performedOn": SPECIMEN}, stage="analysis", mode="edit", raw=_raw(),
                             windows=STORED_WINDOWS, shifts=STORED_SHIFTS, run_search_checks=False)
            assert analysis.ok, _messages(analysis)
            assert len(om.graph) == before
        # the specimen is typed for the gate from its record, not from om.graph
        assert (URIRef(DYN + SPECIMEN.replace("-", "_")), None, None) not in om.graph


# ============================================================================
# Elastic (bar-on-bar) tests
# ============================================================================

ELASTIC_DATE = "2026-04-11"
ELASTIC_ID = "ELASTIC_SHPB_20260411_0001"
ELASTIC_CONDITIONS = {
    "hasTestType": "ElasticTest",
    "hasTestDate": ELASTIC_DATE,
    "hasStrikerBar": "StrikerBar_SC350_18in_0375in",
    "hasIncidentBar": "IncidentBar_SC350_8ft_0375in",
    "hasTransmissionBar": "TransmissionBar_SC350_6ft_0375in",
    "hasStrikerVelocity": {"value": 20.0, "uncertainty": 0.01},
    "hasStrikerLaunchPressure": {"value": 40, "unit": "unit:PSI", "uncertainty": 0.01},
    "hasLubricationCondition": "Lubrication_Both",
}
_C = 4953.321                         # conftest C350 wave speed (m/s)
_DT_S = 12.5e-9
_LAG = int(round((1.2192 + 0.9144) / _C / _DT_S))       # SG001 + SG002 distances
_PULSE = int(round(2 * 0.4572 / _C / _DT_S))            # 18 in striker


@pytest.fixture(scope="module")
def elastic_csv(tmp_path_factory) -> Path:
    """A bar-on-bar shot: incident and transmitted pulses where the catalog geometry puts them."""
    import numpy as np
    import pandas as pd

    def trapezoid(n, start, length, rise, amplitude):
        x = np.zeros(n)
        x[start:start + rise] = np.linspace(0, 1, rise)
        x[start + rise:start + length - rise] = 1.0
        x[start + length - rise:start + length] = np.linspace(1, 0, rise)
        return amplitude * x

    n = 130000
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({
        "time": np.arange(n) * _DT_S * 1e3,                                         # ms
        "incident": trapezoid(n, 30000, _PULSE, 800, -1.0) + 0.002 * rng.standard_normal(n),
        "transmitted": trapezoid(n, 30000 + _LAG, _PULSE, 800, -0.98) + 0.002 * rng.standard_normal(n),
    })
    path = tmp_path_factory.mktemp("elastic-raw") / "bar_on_bar.csv"
    frame.to_csv(path, index=False)
    return path


_ECHO_SPEED = 4921.3                  # m/s, the transmission bar's (1828.8 mm) in echo_csv


@pytest.fixture(scope="module")
def echo_csv(elastic_csv, tmp_path_factory) -> Path:
    """The bar-on-bar shot recorded long enough for the transmitted pulse's free-end echo."""
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(elastic_csv)
    n, n_old = 160000, len(frame)
    rng = np.random.default_rng(4)
    pad = {name: 0.002 * rng.standard_normal(n - n_old) for name in ("incident", "transmitted")}
    frame = pd.DataFrame({"time": np.arange(n) * _DT_S * 1e3,
                          **{name: np.concatenate([frame[name].to_numpy(), pad[name]]) for name in pad}})
    samples = np.arange(n)
    pulse = np.clip(np.minimum(samples - (30000 + _LAG), 30000 + _LAG + _PULSE - samples) / 800, 0, 1)
    lag = 2 * 1.8288 / _ECHO_SPEED / _DT_S
    frame["transmitted"] += -0.9 * np.interp(samples - lag, samples, pulse, left=0.0, right=0.0)
    path = tmp_path_factory.mktemp("echo-raw") / "bar_on_bar_echo.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def elastic_dir(service_data_tree):
    import dynamat.config as _cfg

    root = _cfg.config.ELASTIC_DIR
    for child in root.iterdir():
        shutil.rmtree(child)
    yield root
    for child in root.iterdir():
        shutil.rmtree(child)


def _elastic_raw(csv: Path):
    from dynamat.services.shpb_tests import RawInput

    return RawInput(csv=csv, gauges={"incident": "dyn:StrainGauge_SHPB_001",
                                      "transmitted": "dyn:StrainGauge_SHPB_002"})


@pytest.fixture
def elastic_setup(om, elastic_dir):
    result = _save(om, ELASTIC_CONDITIONS, dry_run=False)
    assert result.ok and result.test_id == ELASTIC_ID, _messages(result)
    return elastic_dir / ELASTIC_ID


class TestElasticSetup:
    def test_dry_run_allocates_and_writes_nothing(self, om, elastic_dir):
        result = _save(om, ELASTIC_CONDITIONS)
        assert result.ok, _messages(result)
        assert result.is_elastic and result.test_id == ELASTIC_ID and result.specimen_id is None
        assert result.ttl_path == elastic_dir / ELASTIC_ID / f"{ELASTIC_ID}.ttl"
        assert not result.written and list(elastic_dir.iterdir()) == []
        assert result.values[DYN + "hasTestType"] == DYN + "ElasticTest"     # supplied, not derived
        assert result.derived[DYN + "hasTestID"] == ELASTIC_ID
        assert result.values[DYN + "hasPulseDuration"]["source"] == "Computed"
        assert DYN + "performedOn" not in result.values

    def test_apply_writes_without_a_specimen_and_numbers_on(self, om, elastic_setup):
        from dynamat.ontology.record_stages import incomplete_records

        graph = Graph().parse(elastic_setup / f"{ELASTIC_ID}.ttl", format="turtle")
        test = URIRef(DYN + ELASTIC_ID)
        assert (test, URIRef(DYN + "hasTestType"), URIRef(DYN + "ElasticTest")) in graph
        assert (test, URIRef(DYN + "performedOn"), None) not in graph
        assert (test, URIRef(DYN + "hasCreatedBy"), URIRef(USER)) in graph
        assert str(test) in incomplete_records(graph, om.graph)
        assert _save(om, ELASTIC_CONDITIONS).test_id == "ELASTIC_SHPB_20260411_0002"

    @pytest.mark.parametrize("change, fragment", [
        ({"performedOn": SPECIMEN}, "has no specimen"),
        ({"hasTestDate": None}, "ID is dated"),
        ({"hasTestID": "ELASTIC_SHPB_20260411_0007"}, "allocated for the test date"),
        ({"hasTestType": "SpecimenTest", "hasTestID": ELASTIC_ID}, "is not dyn:ElasticTest"),
    ])
    def test_refusals(self, om, elastic_dir, change, fragment):
        conditions = {k: v for k, v in {**ELASTIC_CONDITIONS, **change}.items() if v is not None}
        result = _save(om, conditions)
        assert not result.ok and any(fragment in m for m in _messages(result)), _messages(result)

    def test_edit_names_the_record(self, om, elastic_setup):
        refused = _save(om, {"hasTestType": "ElasticTest"}, mode="edit")
        assert any("names its record" in e for e in refused.errors)
        edit = _save(om, {"hasTestID": ELASTIC_ID, "hasStrikerLaunchPressure": {"value": 45, "unit": "unit:PSI"}},
                     mode="edit", dry_run=False)
        assert edit.ok and edit.is_elastic, _messages(edit)
        graph = Graph().parse(edit.ttl_path, format="turtle")
        assert graph.value(URIRef(DYN + ELASTIC_ID), URIRef(DYN + "hasModifiedBy")) == URIRef(USER)


class TestElasticAnalysis:
    def test_detect_search_certificate_no_consensus_on_dry_run(self, om, elastic_setup, elastic_csv,
                                                              tmp_path, monkeypatch):
        from dynamat.mechanical.shpb.io import record_writer

        monkeypatch.setattr(record_writer, "trigger_consensus",
                            lambda *a, **k: pytest.fail("consensus triggered on a dry run"))
        before = sorted(p.name for p in elastic_setup.rglob("*"))
        result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit",
                       raw=_elastic_raw(elastic_csv), report_dir=tmp_path)
        assert result.ok, _messages(result)
        assert sorted(p.name for p in elastic_setup.rglob("*")) == before        # dry run
        assert set(result.windows) == {"incident", "transmitted"}
        assert (result.window_source, result.shift_source) == ("Computed", "Computed")
        assert result.expected_shifts[1] == 0.0 and result.shifts[1] == 0
        assert abs(result.shifts[0] - result.expected_shifts[0]) < 100
        assert result.search_bounds[1] == (0, 0)                          # no reflected shift to search
        by = {c.number: c for c in result.checks.results}
        assert "transmitted" in by[2].title and by[2].status == "pass"
        assert by[9].key == "transmission_coefficient" and by[9].status == "pass"
        assert by[1].status == "pass" and result.checks.facts["shift_replay"][0] == result.shifts[0]
        assert by[7].status == by[8].status == "n/a"          # the v2 rules are three-pulse rules
        assert result.alignment_search is not None and result.search_region in ("toe", "geometric")
        graph = result.record.graph
        test = URIRef(DYN + ELASTIC_ID)
        cert = URIRef(DYN + f"CalCert_{ELASTIC_ID}")
        assert (test, URIRef(DYN + "hasCalibrationCertificate"), cert) in graph
        # PROV-O: a dateTime, the time of the analysis that computed the TC.
        generated = graph.value(cert, URIRef("http://www.w3.org/ns/prov#generatedAtTime"))
        assert str(generated.datatype).endswith("#dateTime")
        assert str(generated) == str(graph.value(test, URIRef(DYN + "hasAnalysisTimestamp")))
        assert (test, URIRef(DYN + "hasMeasuredWaveSpeed"), None) not in graph   # only on a dyn:isEchoUnusable bar
        assert (test, URIRef(DYN + "hasPulseRiseTime"), None) in graph
        assert (test, URIRef(DYN + "hasReflectedDetectionParams"), None) not in graph
        assert (None, URIRef(DYN + "hasReflectedShift"), None) not in graph      # one shift, one box
        assert (test, URIRef(DYN + "hasTransmittedShift"), None) in graph and _no_deprecated(graph)
        assert all(p.exists() for p in result.diagnostics.values())
        row = json.loads(result.diagnostics["row"].read_text(encoding="utf-8"))
        assert row["is_elastic"] and row["test_id"] == ELASTIC_ID and row["member_agreement"][1] == 5

    def test_user_windows_and_one_shift(self, om, elastic_setup, elastic_csv):
        first = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit",
                      raw=_elastic_raw(elastic_csv), run_search_checks=False)
        assert first.ok, _messages(first)
        result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit",
                       raw=_elastic_raw(elastic_csv), windows=first.windows, shifts=(first.shifts[0],),
                       run_search_checks=False)
        assert result.ok, _messages(result)
        # the operator's values equal the computed ones: stored once, as computed
        assert (result.window_source, result.shift_source) == ("Computed", "Computed")
        assert result.shifts == (first.shifts[0], 0) and result.computed_shifts == (first.shifts[0], 0)
        graph = result.record.graph
        dc_source = URIRef("http://purl.org/dc/terms/source")
        for value in graph.objects(URIRef(DYN + ELASTIC_ID), URIRef(DYN + "hasTransmittedShift")):
            assert str(graph.value(value, dc_source)) == "Computed"

    @pytest.mark.parametrize("kwargs, fragment", [
        ({"shifts": (5, 3)}, "one shift"),
        ({"windows": {"incident": (1, 2), "transmitted": (3, 4), "reflected": (5, 6)}}, "does not have"),
        ({"analysis": {"reflected": {"hasKTrials": "1000"}}}, "no reflected pulse"),
        ({"analysis": {"alignment": {"hasResponseEndIndex": 5000}}}, "no specimen response"),
    ])
    def test_reflected_inputs_refused(self, om, elastic_setup, elastic_csv, kwargs, fragment):
        result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit",
                       raw=_elastic_raw(elastic_csv), run_search_checks=False, **kwargs)
        assert not result.ok and any(fragment in e for e in result.errors), result.errors

    def test_apply_writes_the_bundle_and_runs_the_consensus(self, om, elastic_setup, elastic_csv,
                                                            monkeypatch):
        from dynamat.mechanical.shpb.io import record_writer

        calls = []
        monkeypatch.setattr(record_writer, "trigger_consensus",
                            lambda state, om_, user: calls.append((state, user)) or [])
        test = URIRef(DYN + ELASTIC_ID)
        created = Graph().parse(elastic_setup / f"{ELASTIC_ID}.ttl", format="turtle").value(
            test, URIRef(DYN + "hasCreatedDate"))
        result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit",
                       raw=_elastic_raw(elastic_csv), dry_run=False, run_search_checks=False)
        assert result.ok and result.written, _messages(result)
        assert not result.warnings or not any("linked" in w for w in result.warnings)
        files = sorted(p.relative_to(elastic_setup).as_posix() for p in elastic_setup.rglob("*") if p.is_file())
        assert f"raw/{ELASTIC_ID}_raw.csv" in files and f"processed/{ELASTIC_ID}_processed.csv" in files
        graph = Graph().parse(result.ttl_path, format="turtle")
        assert graph.value(test, URIRef(DYN + "hasCreatedDate")) == created
        assert (test, URIRef(DYN + "hasCalibrationCertificate"), None) in graph
        (state, user), = calls
        assert state.is_elastic and user == USER

    def test_the_bars_echo_speed_is_written_and_replaced(self, om, elastic_setup, echo_csv, monkeypatch):
        """Through the real gate: the record states it on the bar without making the bar its own."""
        from rdflib.namespace import Namespace

        from dynamat.mechanical.shpb.io import record_writer

        monkeypatch.setattr(record_writer, "trigger_consensus", lambda *a, **k: [])
        qudt, prov = Namespace("http://qudt.org/schema/qudt/"), Namespace("http://www.w3.org/ns/prov#")
        bar = URIRef(DYN + ELASTIC_CONDITIONS["hasTransmissionBar"])
        for _ in range(2):                                   # the second save loads the first one's record
            result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit",
                           raw=_elastic_raw(echo_csv), dry_run=False, run_search_checks=False)
            assert result.ok and result.written, _messages(result)
            graph = Graph().parse(result.ttl_path, format="turtle")
            nodes = list(graph.objects(bar, URIRef(DYN + "hasEchoSpeed")))
            assert len(nodes) == 1
            assert float(graph.value(nodes[0], qudt.numericValue)) == pytest.approx(_ECHO_SPEED, abs=0.5)
            assert graph.value(nodes[0], prov.wasGeneratedBy) == URIRef(DYN + ELASTIC_ID)
            assert (bar, RDF.type, None) not in graph

    def test_consensus_exclusions_are_kept_by_a_reanalysis(self, om, elastic_setup, elastic_csv, monkeypatch):
        """They are the test's: a re-analysis that does not name them keeps them, and False clears one."""
        from dynamat.mechanical.shpb.io import record_writer

        monkeypatch.setattr(record_writer, "trigger_consensus", lambda *a, **k: [])
        test = URIRef(DYN + ELASTIC_ID)

        def save(export=None):
            result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit", dry_run=False,
                           raw=_elastic_raw(elastic_csv), run_search_checks=False,
                           analysis={"export": export} if export else None)
            assert result.ok and result.written, _messages(result)
            graph = Graph().parse(result.ttl_path, format="turtle")
            return [None if v is None else v.toPython() for v in (graph.value(test, URIRef(DYN + p)) for p in (
                "isExcludedFromEchoSpeedConsensus", "isExcludedFromRiseTimeConsensus",
                "hasConsensusExclusionReason"))]

        assert save() == [None, None, None]
        assert save({"isExcludedFromEchoSpeedConsensus": True, "hasConsensusExclusionReason": " trial shot "}) \
            == [True, None, "trial shot"]
        assert save() == [True, None, "trial shot"]
        assert not save({"isExcludedFromEchoSpeedConsensus": False})[0]


# ============================================================================
# Test conditions added 2026-11-20 and the optional laser gate channel
# ============================================================================

DCS_CONDITIONS = {
    **ELASTIC_CONDITIONS,
    "hasLubricationCondition": "Lubrication_StrikerSide",
    "hasPulseShaper": "PulseShaper_CU101_3mm_381um",
    "hasPulseShaperFinalDiameter": {"value": 0.141, "unit": "unit:IN"},
    "hasPulseShaperFinalThickness": {"value": 0.011, "unit": "unit:IN"},
    "hasLaserGateDistance": {"value": 0.25, "unit": "unit:IN"},
    "hasStopperDistance": {"value": 3.0, "unit": "unit:MilliM"},
}
NEW_CONDITION_MM = {"hasPulseShaperFinalDiameter": 3.5814, "hasPulseShaperFinalThickness": 0.2794,
                    "hasLaserGateDistance": 6.35, "hasStopperDistance": 3.0}


@pytest.fixture(scope="module")
def laser_csv(elastic_csv, tmp_path_factory) -> Path:
    """The bar-on-bar shot plus a laser gate column (beam blocked before the incident pulse)."""
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(elastic_csv)
    laser = np.full(len(frame), 2.2)
    laser[20000:28000] = 0.0
    frame["laser_pd"] = laser
    path = tmp_path_factory.mktemp("laser-raw") / "bar_on_bar_laser.csv"
    frame.to_csv(path, index=False)
    return path


def _condition_mm(graph, test, local):
    from rdflib.namespace import Namespace

    qudt = Namespace("http://qudt.org/schema/qudt/")
    node = graph.value(test, URIRef(DYN + local))
    assert graph.value(node, qudt.unit) == URIRef("http://qudt.org/vocab/unit/MilliM")
    return float(graph.value(node, qudt.numericValue))


class TestNewConditionsAndLaserChannel:
    def test_conditions_are_written_in_mm_and_kept_on_reanalysis(self, om, elastic_dir, elastic_csv):
        setup = _save(om, DCS_CONDITIONS, dry_run=False)
        assert setup.ok, _messages(setup)
        test = URIRef(DYN + setup.test_id)
        graph = Graph().parse(setup.ttl_path, format="turtle")
        assert graph.value(test, URIRef(DYN + "hasLubricationCondition")) == URIRef(DYN + "Lubrication_StrikerSide")
        for local, mm in NEW_CONDITION_MM.items():
            assert _condition_mm(graph, test, local) == pytest.approx(mm)
        analysed = _save(om, {"hasTestID": setup.test_id}, stage="analysis", mode="edit",
                         raw=_elastic_raw(elastic_csv), dry_run=False, run_search_checks=False)
        assert analysed.ok, _messages(analysed)
        graph = Graph().parse(analysed.ttl_path, format="turtle")
        assert graph.value(test, URIRef(DYN + "hasLubricationCondition")) == URIRef(DYN + "Lubrication_StrikerSide")
        for local, mm in NEW_CONDITION_MM.items():
            assert _condition_mm(graph, test, local) == pytest.approx(mm)

    def test_laser_channel_is_stored_described_and_reloaded(self, om, elastic_setup, laser_csv, monkeypatch):
        import pandas as pd
        from dynamat.mechanical.shpb.io import record_writer
        from dynamat.mechanical.shpb.io.ttl_loader import TestTTLLoader
        from dynamat.services.shpb_tests import RawInput

        monkeypatch.setattr(record_writer, "trigger_consensus", lambda *a, **k: [])
        raw = RawInput(csv=laser_csv, columns={"laser": "laser_pd"},
                       gauges={"incident": "dyn:StrainGauge_SHPB_001",
                               "transmitted": "dyn:StrainGauge_SHPB_002"})
        result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit", raw=raw,
                       dry_run=False, run_search_checks=False)
        assert result.ok, _messages(result)                     # the gate passes without measuredBy
        stored = pd.read_csv(elastic_setup / "raw" / f"{ELASTIC_ID}_raw.csv")
        assert list(stored.columns) == ["time", "incident", "transmitted", "laser"]
        assert stored["laser"].min() == 0.0 and stored["laser"].max() == pytest.approx(2.2)
        graph = Graph().parse(result.ttl_path, format="turtle")
        laser = [s for s in graph.subjects(URIRef(DYN + "hasSeriesType"), URIRef(DYN + "LaserGateSignal"))]
        assert len(laser) == 1
        assert (laser[0], URIRef(DYN + "measuredBy"), None) not in graph
        assert str(graph.value(laser[0], URIRef(DYN + "hasColumnName"))) == "laser_pd"

        class _State:
            pass

        state = _State()
        TestTTLLoader(om.qudt_manager, ontology_graph=om.graph).load(result.ttl_path, state)
        assert state.column_mapping.get("laser") == "laser_pd"

    def test_a_three_column_file_stores_no_laser_signal(self, om, elastic_setup, elastic_csv, monkeypatch):
        from dynamat.mechanical.shpb.io import record_writer

        monkeypatch.setattr(record_writer, "trigger_consensus", lambda *a, **k: [])
        result = _save(om, {"hasTestID": ELASTIC_ID}, stage="analysis", mode="edit",
                       raw=_elastic_raw(elastic_csv), dry_run=False, run_search_checks=False)
        assert result.ok, _messages(result)
        graph = Graph().parse(result.ttl_path, format="turtle")
        assert (None, URIRef(DYN + "hasSeriesType"), URIRef(DYN + "LaserGateSignal")) not in graph


class TestRawSignalInstrumentRule:
    """``dyn:RawSignalShape``: every raw signal names its instrument, except the laser gate channel."""

    def _conforms(self, series_type: str, measured_by: bool) -> bool:
        from dynamat.ontology.validation import SHACLValidator

        g = Graph()
        sig = URIRef(DYN + "SigX")
        rdf_type = URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
        g.add((sig, rdf_type, URIRef(DYN + "RawSignal")))
        g.add((sig, URIRef(DYN + "hasSeriesType"), URIRef(DYN + series_type)))
        if measured_by:
            gauge = URIRef(DYN + "GaugeX")
            g.add((gauge, rdf_type, URIRef(DYN + "MeasurementEquipment")))
            g.add((sig, URIRef(DYN + "measuredBy"), gauge))
        report = SHACLValidator().validate(g)
        # hasSamplingInterval is left out on purpose; only the instrument rule (sh:or) is read
        return not any("must conform to one or more shapes" in v.message for v in report.violations)

    def test_rule(self):
        assert self._conforms("IncidentPulse", measured_by=True)
        assert not self._conforms("IncidentPulse", measured_by=False)
        assert self._conforms("LaserGateSignal", measured_by=False)
