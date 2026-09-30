"""Tests for ``tools/migrations/migrate_provenance_stamps.py``.

Pins the contract of the H8 migration over a synthetic data tree shaped
like the real one: the operator rename (R1) touches only IRI-valued
``dyn:hasOperator`` on simulation / model-generation activities and never
the comparison-operator string on a measurement-criterion blank node; every
activity ends up with ``dyn:hasUser`` (R2); every stamp-scope record ends up
with ``dyn:hasCreatedBy`` (R3), ``dyn:hasCreatedDate`` (R4, derived in the
documented order with its datatype kept, file mtime as the listed last
resort) and ``dyn:hasAppVersion`` (R5, from the version timeline); exempt
classes and blank nodes are never stamped; existing stamps are never
overwritten; untouched bytes (CRLF included) survive; the dry run writes
nothing; a second run plans nothing; and a failed graph check leaves the
file alone and exits 1.

The class hierarchy comes from the real ontology, loaded once per module.
"""

from __future__ import annotations

import difflib
import importlib.util
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import XSD

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "tools" / "migrations" / "migrate_provenance_stamps.py"
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
PROV = Namespace("http://www.w3.org/ns/prov#")
USER = DYN.User_Backfill

_PREFIXES = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
    "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
)

# Legacy SHPB test: operator stored, no creator/date/version; a processed
# data series (exempt) beside it.
_SHPB_TEST = _PREFIXES + (
    "dyn:T1_SHPBTest a dyn:SHPBCompression ;\n"
    "    dyn:hasAnalysisTimestamp \"2026-01-14\"^^xsd:date ;\n"
    "    dyn:hasModifiedDate \"2026-05-01T10:00:00\"^^xsd:dateTime ;\n"
    "    dyn:hasTestDate \"2025-12-01\"^^xsd:date ;\n"
    "    dyn:hasUser dyn:User_A .\n"
    "\n"
    "dyn:T1_SHPBTest_stress a dyn:ProcessedData ;\n"
    "    dyn:hasColumnIndex 3 .\n"
)

# Simulation run: exempt result, stamped activity storing the operator as
# dyn:hasOperator, and a measurement criterion whose dyn:hasOperator is a
# comparison string.
_SIM_RUN = _PREFIXES + (
    "dyn:S1_Result a dyn:SHPBSimulationResult ;\n"
    "    prov:wasGeneratedBy dyn:S1 .\n"
    "\n"
    "dyn:S1 a dyn:SHPBSimulationActivity ;\n"
    "    prov:endedAtTime \"2026-08-28T16:19:05.250758\"^^xsd:dateTime ;\n"
    "    prov:startedAtTime \"2026-08-28T16:18:49.444695\"^^xsd:dateTime ;\n"
    "    dyn:hasCreatedBy dyn:User_A ;\n"
    "    dyn:hasCreatedDate \"2026-08-28T16:19:05.250758\"^^xsd:dateTime ;\n"
    "    dyn:hasMeasurementCriterion [ dyn:hasOperator \">=\" ;\n"
    "            dyn:hasThreshold 1e+00 ] ;\n"
    "    dyn:hasOperator dyn:User_A .\n"
)

# Legacy calibration run: activity (startedAtTime only) and card in two files.
_CALIB_ACTIVITY = _PREFIXES + (
    "dyn:C1_Activity a owl:NamedIndividual,\n"
    "        dyn:JCCalibrationActivity ;\n"
    "    prov:generated dyn:C1_Card ;\n"
    "    prov:startedAtTime \"2026-08-11T10:34:33.674249\"^^xsd:dateTime ;\n"
    "    dyn:hasCalibrationConfig [ a dyn:CalibrationConfig ;\n"
    "            dyn:hasForwardEvalPoints 200 ] .\n"
)
_CALIB_CARD = _PREFIXES + (
    "dyn:C1_Card a owl:NamedIndividual,\n"
    "        dyn:JCParameterCard ;\n"
    "    prov:wasGeneratedBy dyn:C1_Activity ;\n"
    "    dyn:forMaterial dyn:SS316 .\n"
)

# Current-style ZA activity: fully stamped, no operator.
_ZA_ACTIVITY = _PREFIXES + (
    "dyn:Z1_Activity a owl:NamedIndividual,\n"
    "        dyn:ZACalibrationActivity ;\n"
    "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
    "    dyn:hasCreatedBy dyn:User_B ;\n"
    "    dyn:hasCreatedDate \"2026-08-20T09:00:00\"^^xsd:dateTime .\n"
)

# Hand-made catalogue: an unstamped material, a stamped one, users and a lab.
_MATERIALS = _PREFIXES + (
    "dyn:M1 a owl:NamedIndividual,\n"
    "        dyn:Metal ;\n"
    "    rdfs:label \"M1\"@en .\n"
    "\n"
    "dyn:M2 a owl:NamedIndividual,\n"
    "        dyn:Metal ;\n"
    "    rdfs:label \"M2\"@en ;\n"
    "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
    "    dyn:hasCreatedBy dyn:User_B ;\n"
    "    dyn:hasCreatedDate \"2026-06-18T12:19:14.695290\"^^xsd:dateTime .\n"
)
_USERS = _PREFIXES + (
    "dyn:User_A a owl:NamedIndividual, dyn:User ;\n"
    "    rdfs:label \"A\" .\n"
    "\n"
    "dyn:User_B a owl:NamedIndividual, dyn:User ;\n"
    "    rdfs:label \"B\" .\n"
    "\n"
    "dyn:User_Backfill a owl:NamedIndividual, dyn:User ;\n"
    "    rdfs:label \"Backfill\" .\n"
    "\n"
    "dyn:Lab a owl:NamedIndividual, dyn:Laboratory ;\n"
    "    rdfs:label \"Lab\" .\n"
)

# Model generation: stamped activity with dyn:hasOperator; the generated
# instance carries no timestamp of its own.
_MODELGEN = _PREFIXES + (
    "dyn:MG_Model a dyn:MonolithicManufacturingInstance ;\n"
    "    prov:wasGeneratedBy dyn:MG_Gen ;\n"
    "    dyn:hasModelShape dyn:CylindricalShape .\n"
    "\n"
    "dyn:MG_Gen a dyn:ModelGenerationActivity ;\n"
    "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
    "    dyn:hasCreatedBy dyn:User_A ;\n"
    "    dyn:hasCreatedDate \"2026-08-07T17:07:43.978529+00:00\"^^xsd:dateTime ;\n"
    "    dyn:hasOperator dyn:User_A .\n"
)

# Bounds derivation: created date only.
_BOUNDS = _PREFIXES + (
    "dyn:B1_Derivation a owl:NamedIndividual,\n"
    "        dyn:BoundsDerivationActivity ;\n"
    "    prov:generated dyn:B1_Bounds ;\n"
    "    dyn:hasCreatedDate \"2026-08-06T16:40:34.354356\"^^xsd:dateTime ;\n"
    "    dyn:hasMethod dyn:UnboundedFit .\n"
)

_TREE = {
    "specimens/T1/T1_SHPBTest.ttl": _SHPB_TEST,
    "specimens/T1/T1_SimRun_001/T1_SimRun_001.ttl": _SIM_RUN,
    "calibration/SS316/C1/C1_calibration_activity.ttl": _CALIB_ACTIVITY,
    "calibration/SS316/C1/C1_parameter_card.ttl": _CALIB_CARD,
    "calibration/SS316/Z1/Z1_calibration_activity.ttl": _ZA_ACTIVITY,
    "individuals/material_individuals.ttl": _MATERIALS,
    "individuals/user_individuals.ttl": _USERS,
    "batches/MG/MG_ModelGen.ttl": _MODELGEN,
    "calibration/SS316/bounds/B1_derivation_activity.ttl": _BOUNDS,
}
# The catalogue's mtime, so the R4 fallback and its R5 mapping are known.
_MTIME = datetime(2026, 3, 2, 12, 0, 0).timestamp()


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("migrate_provenance_stamps", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def classes(mig):
    return mig.load_class_index(mig.default_ontology_dir())


def _write(root: Path, rel: str, text: str, nl: str = "\n") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\n", nl).encode("utf-8"))
    return path


def _tree(root: Path, nl: str = "\n", files: dict[str, str] | None = None) -> dict[str, Path]:
    paths = {rel: _write(root, rel, text, nl) for rel, text in (files or _TREE).items()}
    for path in paths.values():
        os.utime(path, (_MTIME, _MTIME))
    return paths


def _run(mig, classes, root: Path, *, apply: bool, **kw):
    return mig.run([root], user=USER, apply=apply, classes=classes, **kw)


def _changes(outcome, subject=None, rule=None):
    return [
        c for r in outcome.results for c in r.changes
        if (subject is None or c.subject == subject) and (rule is None or c.rule == rule)
    ]


def _graph(path: Path) -> Graph:
    graph = Graph()
    graph.parse(data=path.read_bytes().decode("utf-8"), format="turtle")
    return graph


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def test_r1_renames_activity_operator_not_criterion_string(mig, classes, tmp_path):
    paths = _tree(tmp_path)
    outcome = _run(mig, classes, tmp_path, apply=True)
    assert not [r.problems for r in outcome.results if r.problems]
    r1 = _changes(outcome, rule="R1")
    assert sorted((c.subject, c.obj) for c in r1) == [
        (DYN.MG_Gen, DYN.User_A), (DYN.S1, DYN.User_A),
    ]
    sim = _graph(paths["specimens/T1/T1_SimRun_001/T1_SimRun_001.ttl"])
    assert (DYN.S1, DYN.hasOperator, None) not in sim
    assert list(sim.objects(DYN.S1, DYN.hasUser)) == [DYN.User_A]
    criterion = sim.value(DYN.S1, DYN.hasMeasurementCriterion)
    assert isinstance(criterion, BNode)
    assert sim.value(criterion, DYN.hasOperator) == Literal(">=")


def test_r1_is_a_one_token_rewrite(mig, classes, tmp_path):
    paths = _tree(tmp_path)
    _run(mig, classes, tmp_path, apply=True)
    new = paths["specimens/T1/T1_SimRun_001/T1_SimRun_001.ttl"].read_text("utf-8")
    old_lines = _SIM_RUN.splitlines()
    new_lines = new.splitlines()
    removed = [l for l in difflib.ndiff(old_lines, new_lines) if l.startswith("- ")]
    added = [l for l in difflib.ndiff(old_lines, new_lines) if l.startswith("+ ")]
    assert removed == ["-     dyn:hasOperator dyn:User_A ."]
    # R1 rename + R5 version (the activity has creator and date).
    assert added == [
        '+     dyn:hasAppVersion "0.1.0"^^xsd:string ;',
        "+     dyn:hasUser dyn:User_A .",
    ]
    assert '[ dyn:hasOperator ">=" ;' in new


def test_r2_operator_on_every_activity(mig, classes, tmp_path):
    _tree(tmp_path)
    outcome = _run(mig, classes, tmp_path, apply=False)
    r2 = {c.subject: (c.obj, c.source) for c in _changes(outcome, rule="R2")}
    assert r2 == {
        DYN.C1_Activity: (USER, "--user"),
        DYN.Z1_Activity: (DYN.User_B, "copied dyn:hasCreatedBy"),
        DYN.B1_Derivation: (USER, "--user"),
    }


def test_r3_creator_copies_single_user_else_backfill_user(mig, classes, tmp_path):
    _tree(tmp_path)
    outcome = _run(mig, classes, tmp_path, apply=False)
    r3 = {c.subject: (c.obj, c.source) for c in _changes(outcome, rule="R3")}
    assert r3 == {
        DYN.T1_SHPBTest: (DYN.User_A, "copied dyn:hasUser"),
        DYN.C1_Activity: (USER, "--user"),
        DYN.C1_Card: (USER, "--user"),
        DYN.M1: (USER, "--user"),
        DYN.MG_Model: (USER, "--user"),
        DYN.B1_Derivation: (USER, "--user"),
    }


def test_r4_dates_keep_their_datatype_and_follow_the_order(mig, classes, tmp_path):
    _tree(tmp_path)
    outcome = _run(mig, classes, tmp_path, apply=False)
    r4 = {c.subject: (c.obj, c.source) for c in _changes(outcome, rule="R4")}
    # The analysis timestamp (xsd:date here) beats the test date and the
    # modified date (xsd:dateTime).
    assert r4[DYN.T1_SHPBTest] == (
        Literal("2026-01-14", datatype=XSD.date), "dyn:hasAnalysisTimestamp",
    )
    assert r4[DYN.C1_Activity] == (
        Literal("2026-08-11T10:34:33.674249", datatype=XSD.dateTime), "prov:startedAtTime",
    )
    # The card takes its generating activity's (derived) date, in another file.
    assert r4[DYN.C1_Card] == (
        Literal("2026-08-11T10:34:33.674249", datatype=XSD.dateTime), "generating activity",
    )
    # The generated model takes the activity's stored date, timezone and all.
    assert r4[DYN.MG_Model] == (
        Literal("2026-08-07T17:07:43.978529+00:00", datatype=XSD.dateTime),
        "generating activity",
    )
    assert r4[DYN.M1] == (Literal("2026-03-02", datatype=XSD.date), "file mtime")
    assert set(r4) == {DYN.T1_SHPBTest, DYN.C1_Activity, DYN.C1_Card, DYN.MG_Model, DYN.M1}


def test_r4_prefers_start_time_over_end_time_over_test_date(mig, classes, tmp_path):
    text = _PREFIXES + (
        "dyn:X1 a dyn:SHPBCompression ;\n"
        "    prov:endedAtTime \"2026-04-02T11:00:00\"^^xsd:dateTime ;\n"
        "    dyn:hasDate \"2026-01-01\"^^xsd:date ;\n"
        "    dyn:hasTestDate \"2026-04-01\"^^xsd:date ;\n"
        "    dyn:hasUser dyn:User_A .\n"
        "\n"
        "dyn:X2 a dyn:SHPBCompression ;\n"
        "    dyn:hasDate \"2026-01-01\"^^xsd:date ;\n"
        "    dyn:hasModifiedDate \"2026-05-01T08:00:00\"^^xsd:dateTime ;\n"
        "    dyn:hasUser dyn:User_A .\n"
    )
    _tree(tmp_path, files={"specimens/X/X.ttl": text, "individuals/u.ttl": _USERS})
    outcome = _run(mig, classes, tmp_path, apply=False)
    r4 = {c.subject: (c.obj, c.source) for c in _changes(outcome, rule="R4")}
    assert r4[DYN.X1] == (
        Literal("2026-04-02T11:00:00", datatype=XSD.dateTime), "prov:endedAtTime",
    )
    assert r4[DYN.X2] == (Literal("2026-01-01", datatype=XSD.date), "dyn:hasDate")


# Two legacy tests: one analysed in the "2.0.0" era long after the physical
# test (which predates the platform), one with no analysis timestamp.
_LEGACY_PAIR = _PREFIXES + (
    "dyn:L1_SHPBTest a dyn:SHPBCompression ;\n"
    "    dyn:hasAnalysisTimestamp \"2026-01-15T09:30:00\"^^xsd:dateTime ;\n"
    "    dyn:hasTestDate \"2025-04-05\"^^xsd:date ;\n"
    "    dyn:hasUser dyn:User_A .\n"
    "\n"
    "dyn:L2_SHPBTest a dyn:SHPBCompression ;\n"
    "    dyn:hasTestDate \"2026-04-10\"^^xsd:date ;\n"
    "    dyn:hasUser dyn:User_A .\n"
)


def test_r4_analysis_timestamp_beats_test_date(mig, classes, tmp_path):
    _tree(tmp_path, files={"specimens/L/L.ttl": _LEGACY_PAIR, "individuals/u.ttl": _USERS})
    outcome = _run(mig, classes, tmp_path, apply=False)
    r4 = {c.subject: (c.obj, c.source) for c in _changes(outcome, rule="R4")}
    assert r4[DYN.L1_SHPBTest] == (
        Literal("2026-01-15T09:30:00", datatype=XSD.dateTime), "dyn:hasAnalysisTimestamp",
    )
    # No analysis timestamp: the test date is the next fallback.
    assert r4[DYN.L2_SHPBTest] == (
        Literal("2026-04-10", datatype=XSD.date), "dyn:hasTestDate",
    )


def test_r5_version_follows_the_analysis_timestamp(mig, classes, tmp_path):
    _tree(tmp_path, files={"specimens/L/L.ttl": _LEGACY_PAIR, "individuals/u.ttl": _USERS})
    outcome = _run(mig, classes, tmp_path, apply=False)
    r5 = {c.subject: str(c.obj) for c in _changes(outcome, rule="R5")}
    # Analysed 2026-01-15 -> "2.0.0"; the 2025-04-05 test date would have
    # predated the timeline and mapped to "0.1.0".
    assert r5 == {DYN.L1_SHPBTest: "2.0.0", DYN.L2_SHPBTest: "0.1.0"}
    assert not [f for r in outcome.results for f in r.version_flags]


def test_r5_versions_follow_the_created_date(mig, classes, tmp_path):
    _tree(tmp_path)
    outcome = _run(mig, classes, tmp_path, apply=False)
    r5 = {c.subject: str(c.obj) for c in _changes(outcome, rule="R5")}
    assert r5 == {
        DYN.T1_SHPBTest: "2.0.0",   # analysed 2026-01-14: Config.VERSION "2.0.0"
        DYN.S1: "0.1.0",
        DYN.C1_Activity: "0.1.0",
        DYN.C1_Card: "0.1.0",
        DYN.M1: "0.1.0",            # file mtime 2026-03-02
        DYN.MG_Model: "0.1.0",
        DYN.B1_Derivation: "0.1.0",
    }
    for change in _changes(outcome, rule="R5"):
        assert change.obj.datatype == XSD.string


# Bounds cards: a versioned card beside the derivation activity that
# generated it (sibling file, same card folder), and a legacy catalogue card.
_BOUNDS_CARD = _PREFIXES + (
    "dyn:B1_Bounds a owl:NamedIndividual,\n"
    "        dyn:JCParameterBounds ;\n"
    "    prov:wasGeneratedBy dyn:B1_Derivation ;\n"
    "    dyn:forMaterial dyn:SS316 .\n"
)
_LEGACY_BOUNDS = _PREFIXES + (
    "dyn:SS316_ZABounds a owl:NamedIndividual,\n"
    "        dyn:ZAParameterBounds ;\n"
    "    dyn:forMaterial dyn:SS316 .\n"
)
_BOUNDS_TREE = {
    "calibration/SS316/bounds/B1/B1_derivation_activity.ttl": _BOUNDS,
    "calibration/SS316/bounds/B1/B1_bounds_card.ttl": _BOUNDS_CARD,
    "individuals/za_parameter_bounds_individuals.ttl": _LEGACY_BOUNDS,
    "individuals/user_individuals.ttl": _USERS,
}


def test_versioned_bounds_card_dated_from_its_derivation_activity(mig, classes, tmp_path):
    paths = _tree(tmp_path, files=_BOUNDS_TREE)
    outcome = _run(mig, classes, tmp_path, apply=True)
    assert not [r.problems for r in outcome.results if r.problems]
    card = {c.rule: (c.obj, c.source) for c in _changes(outcome, subject=DYN.B1_Bounds)}
    assert card == {
        "R3": (USER, "--user"),
        "R4": (
            Literal("2026-08-06T16:40:34.354356", datatype=XSD.dateTime),
            "generating activity",
        ),
        "R5": (Literal("0.1.0", datatype=XSD.string), "0.1.0"),
    }
    graph = _graph(paths["calibration/SS316/bounds/B1/B1_bounds_card.ttl"])
    assert graph.value(DYN.B1_Bounds, DYN.hasCreatedDate).datatype == XSD.dateTime
    assert (DYN.B1_Bounds, DYN.hasUser, None) not in graph  # a card, not an activity


def test_legacy_bounds_card_dated_from_file_mtime(mig, classes, tmp_path, capsys):
    _tree(tmp_path, files=_BOUNDS_TREE)
    outcome = _run(mig, classes, tmp_path, apply=False)
    card = {c.rule: (c.obj, c.source) for c in _changes(outcome, subject=DYN.SS316_ZABounds)}
    assert card["R4"] == (Literal("2026-03-02", datatype=XSD.date), "file mtime")
    assert card["R3"] == (USER, "--user")
    assert str(card["R5"][0]) == "0.1.0"
    mig.main([str(tmp_path), "--user", "dyn:User_Backfill"])
    out = capsys.readouterr().out
    assert (
        "individuals/za_parameter_bounds_individuals.ttl  dyn:SS316_ZABounds  2026-03-02"
        in out.split("Date from file mtime", 1)[1]
    )


_ZA_OVERRIDE = "individuals/za_parameter_bounds_individuals.ttl=2026-08-03"


def test_mtime_override_replaces_the_fallback_date(mig, classes, tmp_path, capsys):
    paths = _tree(tmp_path, files=_BOUNDS_TREE)
    overrides = [
        mig.parse_mtime_override("individuals=2026-01-20"),
        mig.parse_mtime_override(_ZA_OVERRIDE),  # longer match wins
    ]
    outcome = _run(mig, classes, tmp_path, apply=True, mtime_overrides=overrides)
    card = {c.rule: (c.obj, c.source) for c in _changes(outcome, subject=DYN.SS316_ZABounds)}
    assert card["R4"] == (Literal("2026-08-03", datatype=XSD.date), "mtime override")
    assert str(card["R5"][0]) == "0.1.0"
    graph = _graph(paths["individuals/za_parameter_bounds_individuals.ttl"])
    assert graph.value(DYN.SS316_ZABounds, DYN.hasCreatedDate) == Literal(
        "2026-08-03", datatype=XSD.date
    )

    _tree(tmp_path / "again", files=_BOUNDS_TREE)
    code = mig.main([
        str(tmp_path / "again"), "--user", "dyn:User_Backfill",
        "--mtime-date-override", _ZA_OVERRIDE,
    ])
    assert code == 0
    section = capsys.readouterr().out.split("Date from file mtime", 1)[1]
    assert "1 dated by --mtime-date-override (marked), 0 by the file's modification date" in section
    assert (
        "individuals/za_parameter_bounds_individuals.ttl  dyn:SS316_ZABounds  2026-08-03"
        f"  [override {_ZA_OVERRIDE}]"
    ) in section


def test_mtime_override_leaves_non_fallback_records_alone(mig, classes, tmp_path):
    files = dict(_TREE, **_BOUNDS_TREE)
    _tree(tmp_path, files=files)
    overrides = [
        mig.parse_mtime_override("calibration=2026-01-20"),
        mig.parse_mtime_override("specimens=2026-01-20"),
    ]
    outcome = _run(mig, classes, tmp_path, apply=False, mtime_overrides=overrides)
    r4 = {c.subject: (c.obj, c.source) for c in _changes(outcome, rule="R4")}
    # Dated by their own timestamp or by an activity: unaffected.
    assert r4[DYN.B1_Bounds][1] == "generating activity"
    assert r4[DYN.C1_Card][1] == "generating activity"
    assert r4[DYN.C1_Activity][1] == "prov:startedAtTime"
    assert r4[DYN.T1_SHPBTest][1] == "dyn:hasAnalysisTimestamp"
    # Fallback records outside the overridden folders keep the file mtime.
    assert r4[DYN.M1] == (Literal("2026-03-02", datatype=XSD.date), "file mtime")
    assert r4[DYN.SS316_ZABounds][1] == "file mtime"
    assert not [o for r in outcome.results for _, _, o in r.mtime_dates if o is not None]


@pytest.mark.parametrize(
    "value",
    [
        "individuals/za_parameter_bounds_individuals.ttl=2026-13-01",
        "individuals/za_parameter_bounds_individuals.ttl=03/08/2026",
        "individuals/za_parameter_bounds_individuals.ttl",
        "=2026-08-03",
    ],
)
def test_malformed_mtime_override_is_rejected(mig, tmp_path, capsys, value):
    _tree(tmp_path, files=_BOUNDS_TREE)
    with pytest.raises(SystemExit) as excinfo:
        mig.main([str(tmp_path), "--user", "dyn:User_Backfill", "--mtime-date-override", value])
    assert excinfo.value.code == 2
    assert "--mtime-date-override" in capsys.readouterr().err


def test_unmatched_mtime_override_is_rejected(mig, tmp_path, capsys):
    paths = _tree(tmp_path, files=_BOUNDS_TREE)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    code = mig.main([
        str(tmp_path), "--user", "dyn:User_Backfill", "--apply",
        "--mtime-date-override", _ZA_OVERRIDE,
        "--mtime-date-override", "individuals/no_such_file.ttl=2026-08-03",
    ])
    assert code == 2
    err = capsys.readouterr().err
    assert "matches no scanned file: individuals/no_such_file.ttl=2026-08-03" in err
    assert {rel: p.read_bytes() for rel, p in paths.items()} == before


def test_exempt_classes_and_blank_nodes_never_stamped(mig, classes, tmp_path):
    paths = _tree(tmp_path)
    outcome = _run(mig, classes, tmp_path, apply=True)
    stamped = {c.subject for c in _changes(outcome)}
    for exempt in (DYN.T1_SHPBTest_stress, DYN.S1_Result, DYN.User_A, DYN.User_B,
                   DYN.User_Backfill, DYN.Lab):
        assert exempt not in stamped
    assert not any(isinstance(s, BNode) for s in stamped)
    calib = _graph(paths["calibration/SS316/C1/C1_calibration_activity.ttl"])
    config = calib.value(DYN.C1_Activity, DYN.hasCalibrationConfig)
    assert (config, DYN.hasCreatedBy, None) not in calib
    assert (config, DYN.hasUser, None) not in calib


def test_existing_stamps_are_not_overwritten(mig, classes, tmp_path):
    paths = _tree(tmp_path)
    outcome = _run(mig, classes, tmp_path, apply=True)
    assert not _changes(outcome, subject=DYN.M2)
    assert {c.rule for c in _changes(outcome, subject=DYN.Z1_Activity)} == {"R2"}
    za = _graph(paths["calibration/SS316/Z1/Z1_calibration_activity.ttl"])
    assert list(za.objects(DYN.Z1_Activity, DYN.hasCreatedBy)) == [DYN.User_B]
    assert len(list(za.objects(DYN.Z1_Activity, DYN.hasCreatedDate))) == 1
    sim = _graph(paths["specimens/T1/T1_SimRun_001/T1_SimRun_001.ttl"])
    assert len(list(sim.objects(DYN.S1, DYN.hasCreatedDate))) == 1


def test_stamp_in_another_file_counts_as_present(mig, classes, tmp_path):
    extra = _PREFIXES + "dyn:M1 dyn:hasCreatedBy dyn:User_A .\n"
    files = dict(_TREE, **{"individuals/extra.ttl": extra})
    _tree(tmp_path, files=files)
    outcome = _run(mig, classes, tmp_path, apply=False)
    assert {c.rule for c in _changes(outcome, subject=DYN.M1)} == {"R4", "R5"}


# ---------------------------------------------------------------------------
# Bytes, idempotence, dry run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_line_endings_and_untouched_bytes_preserved(mig, classes, tmp_path, nl):
    paths = _tree(tmp_path, nl=nl)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    _run(mig, classes, tmp_path, apply=True)
    for rel, path in paths.items():
        new = path.read_bytes()
        if nl == "\r\n":
            assert new.count(b"\n") == new.count(b"\r\n"), rel
        else:
            assert b"\r" not in new, rel
        old_lines = before[rel].decode("utf-8").split(nl)
        new_lines = new.decode("utf-8").split(nl)
        removed = [l for l in difflib.ndiff(old_lines, new_lines) if l.startswith("- ")]
        # Only the R1 operator line and a line that gained " ;" may change.
        for line in removed:
            assert "dyn:hasOperator dyn:User_A" in line or line.rstrip().endswith(" ."), (rel, line)


def test_second_run_plans_nothing(mig, classes, tmp_path):
    _tree(tmp_path)
    first = _run(mig, classes, tmp_path, apply=True)
    assert sum(r.written for r in first.results) == 8
    second = _run(mig, classes, tmp_path, apply=False)
    assert not _changes(second)
    assert not [r for r in second.results if r.problems]


def test_dry_run_writes_nothing(mig, classes, tmp_path, capsys):
    paths = _tree(tmp_path)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    code = mig.main([str(tmp_path), "--user", "dyn:User_Backfill"])
    assert code == 0
    assert {rel: p.read_bytes() for rel, p in paths.items()} == before
    out = capsys.readouterr().out
    assert "Mode: DRY-RUN" in out
    assert "Dry run complete" in out


def test_mtime_dates_are_listed(mig, classes, tmp_path, capsys):
    _tree(tmp_path)
    mig.main([str(tmp_path), "--user", "dyn:User_Backfill"])
    out = capsys.readouterr().out
    section = out.split("Date from file mtime -- review these (1 record(s)):", 1)[1]
    assert "individuals/material_individuals.ttl  dyn:M1  2026-03-02" in section


def test_backfill_user_is_required(mig, tmp_path):
    with pytest.raises(SystemExit):
        mig.main([str(tmp_path)])


@pytest.mark.parametrize(
    "arg, expected",
    [
        ("dyn:Local", DYN.Local),
        ("dyn:User_ErwinCazares", DYN.User_ErwinCazares),
        ("https://dynamat.utep.edu/ontology#User_X", DYN.User_X),
        ("<https://example.org/u>", URIRef("https://example.org/u")),
    ],
)
def test_parse_user(mig, arg, expected):
    assert mig.parse_user(arg) == expected


def test_parse_user_rejects_bare_names(mig):
    with pytest.raises(ValueError):
        mig.parse_user("ErwinCazares")


# ---------------------------------------------------------------------------
# Prefixes, layouts, failures
# ---------------------------------------------------------------------------


def test_missing_xsd_prefix_is_added(mig, classes, tmp_path):
    text = (
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "\n"
        "dyn:M9 a dyn:Metal ;\n"
        "    rdfs:label \"M9\" .\n"
    )
    paths = _tree(tmp_path, files={"individuals/m.ttl": text, "individuals/u.ttl": _USERS})
    outcome = _run(mig, classes, tmp_path, apply=True)
    assert [r.prefixes_added for r in outcome.results if r.changes] == [["xsd"]]
    new = paths["individuals/m.ttl"].read_text("utf-8")
    assert new.startswith(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    )
    graph = _graph(paths["individuals/m.ttl"])
    assert graph.value(DYN.M9, DYN.hasCreatedDate).datatype == XSD.date


def test_dyn_namespace_under_another_label_is_reused(mig, classes, tmp_path):
    text = (
        "@prefix d: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix dyn: <https://example.org/other#> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        "\n"
        "d:M9 a d:Metal ;\n"
        "    dyn:note \"x\" .\n"
    )
    paths = _tree(tmp_path, files={"individuals/m.ttl": text, "individuals/u.ttl": _USERS})
    outcome = _run(mig, classes, tmp_path, apply=True)
    assert not [r.problems for r in outcome.results if r.problems]
    new = paths["individuals/m.ttl"].read_text("utf-8")
    assert (
        "    d:hasCreatedBy d:User_Backfill ;\n"
        "    d:hasCreatedDate \"2026-03-02\"^^xsd:date ;\n"
        "    dyn:note"
    ) in new
    assert [r.prefixes_added for r in outcome.results if r.changes] == [[]]


def test_dyn_label_bound_elsewhere_writes_full_iris(mig, classes, tmp_path):
    dyn = "https://dynamat.utep.edu/ontology#"
    text = (
        "@prefix dyn: <https://example.org/other#> .\n"
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
        "\n"
        f"<{dyn}M9> a <{dyn}Metal> ;\n"
        "    dyn:note \"x\" .\n"
    )
    paths = _tree(tmp_path, files={"individuals/m.ttl": text, "individuals/u.ttl": _USERS})
    outcome = _run(mig, classes, tmp_path, apply=True)
    assert not [r.problems for r in outcome.results if r.problems]
    new = paths["individuals/m.ttl"].read_text("utf-8")
    assert f"    <{dyn}hasCreatedBy> <{dyn}User_Backfill> ;\n" in new
    assert "@prefix dyn: <https://example.org/other#> ." in new
    assert new.count("@prefix") == 2


def test_single_line_statement_gets_appended_lines(mig, classes, tmp_path):
    text = _PREFIXES + "dyn:M9 a dyn:Metal .\n"
    paths = _tree(tmp_path, files={"individuals/m.ttl": text, "individuals/u.ttl": _USERS})
    _run(mig, classes, tmp_path, apply=True)
    new = paths["individuals/m.ttl"].read_text("utf-8")
    assert new.endswith(
        "dyn:M9 a dyn:Metal ;\n"
        "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
        "    dyn:hasCreatedBy dyn:User_Backfill ;\n"
        "    dyn:hasCreatedDate \"2026-03-02\"^^xsd:date .\n"
    )


def test_operator_conflicting_with_stored_user_fails(mig, classes, tmp_path):
    text = _PREFIXES + (
        "dyn:S9 a dyn:SHPBSimulationActivity ;\n"
        "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
        "    dyn:hasCreatedBy dyn:User_A ;\n"
        "    dyn:hasCreatedDate \"2026-08-28\"^^xsd:date ;\n"
        "    dyn:hasOperator dyn:User_A ;\n"
        "    dyn:hasUser dyn:User_B .\n"
    )
    paths = _tree(tmp_path, files={"specimens/S9.ttl": text, "individuals/u.ttl": _USERS})
    before = paths["specimens/S9.ttl"].read_bytes()
    code = mig.main([str(tmp_path), "--user", "dyn:User_Backfill", "--apply"])
    assert code == 1
    assert paths["specimens/S9.ttl"].read_bytes() == before


def test_literal_operator_on_activity_is_left_alone(mig, classes, tmp_path):
    text = _PREFIXES + (
        "dyn:S9 a dyn:SHPBSimulationActivity ;\n"
        "    dyn:hasAppVersion \"0.1.0\"^^xsd:string ;\n"
        "    dyn:hasCreatedBy dyn:User_A ;\n"
        "    dyn:hasCreatedDate \"2026-08-28\"^^xsd:date ;\n"
        "    dyn:hasOperator \"<\" .\n"
    )
    paths = _tree(tmp_path, files={"specimens/S9.ttl": text, "individuals/u.ttl": _USERS})
    outcome = _run(mig, classes, tmp_path, apply=True)
    # R2 still gives the activity an operator, copied from its creator.
    assert [(c.rule, c.obj) for c in _changes(outcome)] == [("R2", DYN.User_A)]
    graph = _graph(paths["specimens/S9.ttl"])
    assert graph.value(DYN.S9, DYN.hasOperator) == Literal("<")
    assert any("non-IRI" in n for r in outcome.results for n in r.notes)


def test_failed_graph_check_leaves_file_untouched(mig, classes, tmp_path, monkeypatch, capsys):
    paths = _tree(tmp_path)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    real_term = mig._Spelling.term

    def wrong_term(self, node):
        if isinstance(node, URIRef) and node == USER:
            return "dyn:Somebody_Else"
        return real_term(self, node)

    monkeypatch.setattr(mig._Spelling, "term", wrong_term)
    code = mig.main([str(tmp_path), "--user", "dyn:User_Backfill", "--apply"])
    assert code == 1
    out = capsys.readouterr().out
    assert "Unhandled / failed files" in out
    assert "graph check" in out
    # Files that planned the backfill user were refused; nothing else broke.
    refused = paths["calibration/SS316/C1/C1_parameter_card.ttl"]
    assert refused.read_bytes() == before["calibration/SS316/C1/C1_parameter_card.ttl"]


def test_exclude_prefix_is_honoured(mig, classes, tmp_path):
    paths = _tree(tmp_path)
    before = paths["individuals/material_individuals.ttl"].read_bytes()
    outcome = _run(mig, classes, tmp_path, apply=True, excludes=["individuals"])
    assert paths["individuals/material_individuals.ttl"].read_bytes() == before
    assert outcome.scanned[tmp_path]["<excluded>"] == 2
    assert not _changes(outcome, subject=DYN.M1)


# ---------------------------------------------------------------------------
# Version timeline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lexical, datatype, version, flag",
    [
        ("2025-04-05", XSD.date, "0.1.0", "predates"),
        ("2025-08-01", XSD.date, "0.1.0", ""),
        ("2025-11-19T09:00:00", XSD.dateTime, "2.0.0", ""),
        ("2026-01-14", XSD.date, "2.0.0", ""),
        ("2026-02-06T10:00:00", XSD.dateTime, "2.0.0", "boundary"),
        ("2026-02-06T19:00:00-07:00", XSD.dateTime, "0.1.0", "boundary"),
        ("2026-08-28T16:19:05.250758", XSD.dateTime, "0.1.0", ""),
    ],
)
def test_version_timeline_mapping(mig, lexical, datatype, version, flag):
    assert mig.version_for(Literal(lexical, datatype=datatype)) == (version, flag)


def test_version_timeline_is_ordered(mig):
    starts = [start for start, _, _ in mig._VERSION_TIMELINE]
    assert starts == sorted(starts)
    assert [v for _, v, _ in mig._VERSION_TIMELINE] == ["0.1.0", "2.0.0", "0.1.0"]
