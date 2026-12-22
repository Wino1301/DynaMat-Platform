"""
Tests for :mod:`dynamat.services.shpb_cli` -- the ``dynamat shpb`` command.

Pins the tool contract on the temp data tree of ``conftest.py`` and the
frozen ``DYNML-SS316-0040`` record: ``setup`` reads a CSV (unit headers,
uncertainty columns), is a dry run by default and writes with
``--apply``; a second create of the same test exits 1; ``analyze`` edits
an existing record, takes ``--windows`` / ``--shifts`` (printed as
``User``), prints the acceptance checks and writes their diagnostics and
the run dashboard (row file, ``index.html``, ``run_data.json``,
``runs.csv``, ``report.json`` with the ``--report-title``) to
``--report-dir`` without touching the data tree; the title is saved
before the service runs; malformed arguments (a title without a report
directory among them)
exit 2; ``dynamat shpb ...`` reaches this CLI before the GUI parser.
Elastic bar-on-bar tests: ``setup --elastic`` allocates the dated ID
(no specimen column) and writes under the elastic root; ``analyze
ELASTIC_SHPB_...`` takes two windows and one shift (printed ``User``,
no reflected shift), exits 1 for an elastic test never set up and 2 for
three windows.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` -- the record written
- ``dyn:hasWindowSource`` / ``dyn:hasShiftSource`` -- printed sources
"""

from __future__ import annotations

import io
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from dynamat.services import shpb_cli
from dynamat.services import specimens as specimens_module

USER = "dyn:User_SvcTester"   # conftest.CATALOG_TTL
SPECIMEN = "DYNML-SS316-0040"
TEST_ID = "DYNML_SS316_0040_SHPBTest"
FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / SPECIMEN
RAW_CSV = FIXTURE_DIR / "raw" / f"{TEST_ID}_raw.csv"

_LOG_CSV = (
    "performedOn,hasTestDate,hasStrikerBar,hasIncidentBar,hasTransmissionBar,"
    "hasStrikerVelocity,hasStrikerVelocity.uncertainty,hasStrikerLaunchPressure [unit:PSI],"
    "hasBarrelOffset [unit:IN],hasPulseShaper,hasLubricationCondition\n"
    f"{SPECIMEN},2025-05-29,StrikerBar_SC350_18in_0375in,IncidentBar_SC350_8ft_0375in,"
    "TransmissionBar_SC350_6ft_0375in,21.69,0.01,75,0.75,PulseShaper_CU101_3mm_381um,Lubrication_Both\n"
)


@pytest.fixture(autouse=True)
def service_om(service_ontology_manager, monkeypatch):
    """The CLI loads no ontology of its own: it uses the temp tree's manager."""
    monkeypatch.setattr(specimens_module, "_DEFAULT_ONTOLOGY_MANAGER", service_ontology_manager)
    return service_ontology_manager


@pytest.fixture
def folder(service_data_tree):
    import dynamat.config as _cfg

    target = _cfg.config.SPECIMENS_DIR / SPECIMEN
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    source = FIXTURE_DIR / f"{SPECIMEN}_specimen.ttl"
    (target / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    yield target
    shutil.rmtree(target, ignore_errors=True)


@pytest.fixture
def log_csv(tmp_path) -> Path:
    path = tmp_path / "log.csv"
    path.write_text(_LOG_CSV, encoding="utf-8")
    return path


def _run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = shpb_cli.main(list(argv), out=out)
    return code, out.getvalue()


def _files(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


class TestSetup:
    def test_dry_run_then_apply(self, folder, log_csv):
        code, text = _run("setup", "--from", str(log_csv), "--user", USER)
        assert code == 0, text
        assert "DRY RUN" in text and f"OK  {TEST_ID}  would write" in text
        assert "derived: dyn:hasPulseDuration = 0.184603" in text and "(Computed)" in text
        assert _files(folder) == [f"{SPECIMEN}_specimen.ttl"]

        code, text = _run("setup", "--from", str(log_csv), "--user", USER, "--apply")
        assert code == 0, text
        assert f"{TEST_ID}.ttl" in _files(folder)

        code, text = _run("setup", "--from", str(log_csv), "--user", USER)
        assert code == 1 and "already exists" in text

    def test_unreadable_file(self, tmp_path):
        code, text = _run("setup", "--from", str(tmp_path / "log.xlsx"), "--user", USER)
        assert code == 2 and "Cannot read" in text


class TestAnalyze:
    def test_dry_run_with_operator_windows_and_shifts(self, folder, log_csv, tmp_path):
        assert _run("setup", "--from", str(log_csv), "--user", USER, "--apply")[0] == 0
        before = _files(folder)
        reports = tmp_path / "reports"
        code, text = _run(
            "analyze", TEST_ID, "--raw", str(RAW_CSV), "--user", USER,
            "--gauges", "dyn:StrainGauge_SHPB_001,dyn:StrainGauge_SHPB_002",
            "--windows", "31868:47250,73817:89199,68672:84054", "--shifts", "1000,-3066",
            "--report-dir", str(reports), "--report-title", "Landing check", "--no-search-checks",
        )
        assert code == 0, text
        assert "SHPB analysis (edit) [DRY RUN]" in text
        # the operator's window and shifts, the computed ones beside them (2026-10-19)
        assert re.search(r"window incident\s+31868 - 47250\s+\(User; .*computed \d+ - \d+\)", text), text
        shifts_line = text.split("shifts                T")[1].splitlines()[0]
        assert "(User)" in shifts_line and "computed T" in shifts_line
        assert "acceptance checks:" in text and "1. " in text
        names = sorted(p.name for p in reports.iterdir())
        assert names == sorted([
            f"{TEST_ID}_checks.json", f"{TEST_ID}_checks.png",      # the checks
            f"{TEST_ID}_row.json",                                  # the dashboard row
            "index.html", "report.json", "run_data.json", "runs.csv",   # the directory's dashboard
        ])
        assert f"diagnostics (index): {reports / 'index.html'}" in text
        data = json.loads((reports / "run_data.json").read_text(encoding="utf-8"))
        assert data["run"]["title"] == "Landing check" and data["tests"][0]["id"] == TEST_ID
        assert data["tests"][0]["gauges"] == {"incident": "StrainGauge_SHPB_001",
                                              "transmission": "StrainGauge_SHPB_002"}
        assert _files(folder) == before

    @pytest.mark.parametrize("extra, fragment", [
        (("--shifts", "1000"), "--shifts takes 2 integers"),
        (("--windows", "1:2,3:4"), "--windows takes"),
        (("--gauges", "dyn:StrainGauge_SHPB_001"), "--gauges takes"),
        (("--columns", "time"), "expected KEY=VALUE"),
        (("--report-title", "x"), "need --report-dir"),
    ])
    def test_bad_arguments(self, folder, extra, fragment):
        code, text = _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, *extra)
        assert code == 2 and fragment in text

    def test_the_report_title_is_saved_before_the_service_runs(self, folder, monkeypatch, tmp_path):
        from dynamat.services import shpb_tests

        seen = {}

        def save(conditions, user, **kwargs):
            seen.update(json.loads((Path(kwargs["report_dir"]) / "report.json").read_text(encoding="utf-8")))
            return shpb_tests.SHPBSaveResult(test_id=TEST_ID, specimen_id=SPECIMEN, stage="analysis",
                                             mode=kwargs["mode"], dry_run=True)

        monkeypatch.setattr(shpb_tests, "save_shpb_test", save)
        _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--report-dir", str(tmp_path),
             "--report-title", "Session 12", "--report-subtitle", "six shots")
        assert (seen["title"], seen["subtitle"]) == ("Session 12", "six shots")
        seen.clear()
        _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--report-dir", str(tmp_path))
        assert seen["title"] == "Session 12"                        # kept without the flag

    def test_realign_reaches_the_service(self, folder, monkeypatch):
        from dynamat.services import shpb_tests

        seen = {}

        def save(conditions, user, **kwargs):
            seen.update(kwargs)
            return shpb_tests.SHPBSaveResult(test_id=TEST_ID, specimen_id=SPECIMEN, stage="analysis",
                                             mode=kwargs["mode"], dry_run=True)

        monkeypatch.setattr(shpb_tests, "save_shpb_test", save)
        _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--realign")
        assert seen["realign"] is True
        _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER)
        assert seen["realign"] is False
        assert seen["drop_overrides"] is False
        _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--drop-overrides")
        assert seen["drop_overrides"] is True

    def test_response_end_reaches_the_service_as_an_alignment_choice(self, folder, monkeypatch, tmp_path):
        """``--response-end N`` is ``analysis["alignment"]["hasResponseEndIndex"]`` (0 clears; 2026-12-10)."""
        from dynamat.services import shpb_tests

        seen = {}

        def save(conditions, user, **kwargs):
            seen.update(kwargs)
            return shpb_tests.SHPBSaveResult(test_id=TEST_ID, specimen_id=SPECIMEN, stage="analysis",
                                             mode=kwargs["mode"], dry_run=True, shifts=(1000, -3066),
                                             response_end=15000)

        monkeypatch.setattr(shpb_tests, "save_shpb_test", save)
        code, text = _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--response-end", "15000")
        assert seen["analysis"] == {"alignment": {"hasResponseEndIndex": 15000}}
        assert "response end          sample 15000" in text
        choices = tmp_path / "choices.json"
        choices.write_text(json.dumps({"alignment": {"hasFrontThreshold": 0.1}}), encoding="utf-8")
        _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--choices", str(choices),
             "--response-end", "0")
        assert seen["analysis"] == {"alignment": {"hasFrontThreshold": 0.1, "hasResponseEndIndex": 0}}
        choices.write_text(json.dumps({"alignment": {"hasResponseEndIndex": 9000}}), encoding="utf-8")
        code, text = _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--choices", str(choices),
                          "--response-end", "100")
        assert code == 2 and "both given" in text
        code, text = _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--response-end", "-1")
        assert code == 2 and ">= 0" in text

    def test_the_choices_file_carries_the_operators_windows_and_shifts(self, folder, monkeypatch, tmp_path):
        """``"windows"`` / ``"shifts"`` in the choices file are ``--windows`` / ``--shifts`` (2026-10-19)."""
        from dynamat.services import shpb_tests

        seen = {}

        def save(conditions, user, **kwargs):
            seen.update(kwargs)
            return shpb_tests.SHPBSaveResult(test_id=TEST_ID, specimen_id=SPECIMEN, stage="analysis",
                                             mode=kwargs["mode"], dry_run=True)

        monkeypatch.setattr(shpb_tests, "save_shpb_test", save)
        choices = tmp_path / "choices.json"
        choices.write_text(json.dumps({
            "incident": {"hasPulsePoints": 14200},
            "windows": {"incident": [31868, 47250], "transmitted": [73817, 89199], "reflected": [68672, 84054]},
            "shifts": [1000, -3066]}), encoding="utf-8")
        _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--choices", str(choices))
        assert seen["windows"]["reflected"] == (68672, 84054) and seen["shifts"] == (1000, -3066)
        assert seen["analysis"] == {"incident": {"hasPulsePoints": 14200}}
        code, text = _run("analyze", SPECIMEN, "--raw", str(RAW_CSV), "--user", USER, "--choices", str(choices),
                          "--shifts", "1000,-3066")
        assert code == 2 and "both given" in text

    def test_choices_reads_a_stored_records_operator_values(self, tmp_path):
        """``dynamat shpb choices``: the values a (legacy) record applied, as a --choices file."""
        out = tmp_path / "choices.json"
        code, text = _run("choices", str(RAW_CSV.parents[1] / f"{TEST_ID}.ttl"), "--out", str(out))
        assert code == 0, text
        choices = json.loads(out.read_text(encoding="utf-8"))
        assert choices["windows"]["incident"] == [31868, 47250] and choices["shifts"] == [1000, -3066]
        assert choices["incident"] == {
            "hasPulsePoints": 15383, "hasKTrials": "5000.0,2000.0,1000.0",
            "hasMinSeparation": 11814, "hasDetectionLowerBound": 10000, "hasDetectionUpperBound": 50000}
        assert choices["alignment"] == {"hasFrontThreshold": 0.08}
        assert choices["segmentation"] == {"hasSegmentPoints": 25000, "hasSegmentThreshold": 0.001}
        code, text = _run("choices", str(tmp_path / "missing.ttl"))
        assert code == 2

    def test_specimen_id_from_a_test_id(self):
        assert shpb_cli._specimen_id("dyn:DYNML_SS316_0040_SHPBTest") == SPECIMEN
        assert shpb_cli._specimen_id(SPECIMEN) == SPECIMEN


_ELASTIC_LOG_CSV = (
    "hasTestDate,hasStrikerBar,hasIncidentBar,hasTransmissionBar,hasStrikerVelocity,"
    "hasStrikerLaunchPressure [unit:PSI],hasLubricationCondition\n"
    "2026-04-11,StrikerBar_SC350_18in_0375in,IncidentBar_SC350_8ft_0375in,"
    "TransmissionBar_SC350_6ft_0375in,20.0,40,Lubrication_Both\n"
)
ELASTIC_ID = "ELASTIC_SHPB_20260411_0001"


@pytest.fixture
def elastic_root(service_data_tree):
    import dynamat.config as _cfg

    root = _cfg.config.ELASTIC_DIR
    for child in root.iterdir():
        shutil.rmtree(child)
    yield root
    for child in root.iterdir():
        shutil.rmtree(child)


@pytest.fixture(scope="module")
def elastic_raw(tmp_path_factory) -> Path:
    """A bar-on-bar shot over the conftest catalog geometry (SG001 + SG002, 18 in striker)."""
    import numpy as np
    import pandas as pd

    dt, c = 12.5e-9, 4953.321
    lag, pulse, n = int(round(2.1336 / c / dt)), int(round(0.9144 / c / dt)), 130000
    x = np.zeros(n)
    x[30000:30000 + pulse] = -1.0
    y = np.zeros(n)
    y[30000 + lag:30000 + lag + pulse] = -0.98
    ramp = np.linspace(0, 1, 800)
    for arr in (x, y):
        start = int(np.flatnonzero(arr)[0])
        arr[start:start + 800] *= ramp
        arr[start + pulse - 800:start + pulse] *= ramp[::-1]
    rng = np.random.default_rng(4)
    path = tmp_path_factory.mktemp("elastic-cli") / "shot.csv"
    pd.DataFrame({"time": np.arange(n) * dt * 1e3, "incident": x + 0.002 * rng.standard_normal(n),
                  "transmitted": y + 0.002 * rng.standard_normal(n)}).to_csv(path, index=False)
    return path


class TestElastic:
    def test_setup_then_analyze_with_operator_windows_and_shift(self, elastic_root, elastic_raw, tmp_path):
        log = tmp_path / "bar_on_bar.csv"
        log.write_text(_ELASTIC_LOG_CSV, encoding="utf-8")
        code, text = _run("setup", "--from", str(log), "--user", USER, "--elastic")
        assert code == 0, text
        assert "SHPB elastic setup (create) [DRY RUN]" in text and f"OK  {ELASTIC_ID}  would write" in text
        assert list(elastic_root.iterdir()) == []
        assert _run("setup", "--from", str(log), "--user", USER, "--elastic", "--apply")[0] == 0
        assert (elastic_root / ELASTIC_ID / f"{ELASTIC_ID}.ttl").exists()

        before = _files(elastic_root)
        code, text = _run(
            "analyze", ELASTIC_ID, "--raw", str(elastic_raw), "--user", USER,
            "--gauges", "dyn:StrainGauge_SHPB_001,dyn:StrainGauge_SHPB_002",
            "--windows", "30000:44768,64459:79227", "--shifts", "0",
            "--report-dir", str(tmp_path / "reports"), "--no-search-checks",
        )
        assert code == 0, text
        assert "SHPB elastic analysis (edit) [DRY RUN]" in text
        assert re.search(r"window transmitted\s+64459 - 79227\s+\((User|Computed)", text), text
        shifts_line = text.split("shifts                T")[1].splitlines()[0]
        assert re.search(r"\((User|Computed)\)", shifts_line) and " R " not in shifts_line
        assert "window reflected" not in text
        assert _files(elastic_root) == before

    def test_analyze_needs_a_setup_record(self, elastic_root, elastic_raw):
        code, text = _run("analyze", ELASTIC_ID, "--raw", str(elastic_raw), "--user", USER)
        assert code == 1 and "setup --elastic" in text

    @pytest.mark.parametrize("extra, fragment", [
        (("--windows", "1:2,3:4,5:6"), "--windows takes I0:I1,T0:T1"),
        (("--shifts", "10,-5"), "--shifts takes 1 integers"),
    ])
    def test_elastic_argument_shapes(self, elastic_root, elastic_raw, extra, fragment):
        code, text = _run("analyze", ELASTIC_ID, "--raw", str(elastic_raw), "--user", USER, *extra)
        assert code == 2 and fragment in text

    def test_elastic_id(self):
        assert shpb_cli._elastic_id(f"dyn:{ELASTIC_ID}") == ELASTIC_ID
        assert shpb_cli._elastic_id(SPECIMEN) is None


def test_entry_point_dispatches_shpb(monkeypatch):
    """``dynamat shpb ...`` reaches the SHPB CLI before the GUI parser."""
    import dynamat.__main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(shpb_cli, "main", lambda argv: seen.append(list(argv)) or 0)
    monkeypatch.setattr(sys, "argv", ["dynamat", "shpb", "setup", "--from", "x.csv"])
    assert entry.main() == 0
    assert seen == [["setup", "--from", "x.csv"]]
