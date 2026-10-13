"""
Tests for :mod:`dynamat.services.cli` -- the ``dynamat specimen`` command.

Pins the tool contract: dry run by default (nothing written), ``--apply``
writes, per-row results printed, exit code non-zero on any row error,
CSV measurement columns (unit headers, ``.uncertainty`` columns), and the
export -> update round trip.  Runs on the temporary data tree of
``conftest.py``; the service's process-wide ontology manager is pointed
at that tree's manager.
"""

from __future__ import annotations

import io
import json
import sys

import pytest

from dynamat.services import cli
from dynamat.services import specimens as specimens_module

DYN = "https://dynamat.utep.edu/ontology#"
USER = "dyn:User_SvcTester"   # conftest.CATALOG_TTL


@pytest.fixture(autouse=True)
def service_om(service_ontology_manager, monkeypatch):
    """The CLI loads no ontology of its own: it uses the temp tree's manager."""
    monkeypatch.setattr(specimens_module, "_DEFAULT_ONTOLOGY_MANAGER", service_ontology_manager)
    return service_ontology_manager


def _run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = cli.main(list(argv), out=out)
    return code, out.getvalue()


_CSV = (
    "hasMaterial,hasSpecimenRole,hasShape,hasOriginalDiameter [unit:MilliM],"
    "hasOriginalDiameter.uncertainty,hasOriginalHeight,hasDescription\n"
    "dyn:SvcAlloy,dyn:TestSpecimen,dyn:CylindricalShape,6.35,0.01,6.5,first row\n"
    "SvcAlloy,TestSpecimen;CharacterizationSpecimen,CylindricalShape,12.7,,13,\n"
)


class TestReadRecords:
    def test_csv_measurement_columns(self, tmp_path):
        path = tmp_path / "rows.csv"
        path.write_text(_CSV, encoding="utf-8")
        first, second = cli.read_records(path)
        assert first["hasOriginalDiameter"] == {"value": "6.35", "unit": "unit:MilliM",
                                                "uncertainty": "0.01"}
        assert first["hasOriginalHeight"] == "6.5"
        assert second["hasSpecimenRole"] == "TestSpecimen;CharacterizationSpecimen"
        assert "hasDescription" not in second

    def test_json_object_or_list(self, tmp_path):
        path = tmp_path / "one.json"
        path.write_text(json.dumps({"dyn:hasShape": "dyn:CubicShape"}), encoding="utf-8")
        assert cli.read_records(path) == [{"dyn:hasShape": "dyn:CubicShape"}]

    def test_other_extension_is_refused(self, tmp_path):
        path = tmp_path / "rows.xlsx"
        path.write_bytes(b"")
        with pytest.raises(ValueError):
            cli.read_records(path)


class TestCreate:
    def test_dry_run_writes_nothing(self, tmp_path, specimens_dir):
        path = tmp_path / "rows.csv"
        path.write_text(_CSV, encoding="utf-8")
        before = sorted(p.name for p in specimens_dir.iterdir())

        code, text = _run("create", "--from", str(path), "--user", USER)

        assert code == 0, text
        assert "DRY RUN" in text and "would write" in text
        assert "derived: dyn:hasOriginalCrossSection = 31.66922 unit:MilliM2" in text
        assert "Done: 2 ok, 0 with errors (dry run: no files written)" in text
        assert sorted(p.name for p in specimens_dir.iterdir()) == before

    def test_apply_allocates_ids_in_turn(self, tmp_path, specimens_dir):
        rows = [
            {"hasMaterial": "SvcAlloy", "hasSpecimenRole": "TestSpecimen",
             "hasShape": "CubicShape", "hasOriginalLength": 5.0},
            {"hasMaterial": "SvcAlloy", "hasSpecimenRole": "TestSpecimen",
             "hasShape": "CubicShape", "hasOriginalLength": 6.0},
        ]
        path = tmp_path / "rows.json"
        path.write_text(json.dumps(rows), encoding="utf-8")

        code, text = _run("create", "--from", str(path), "--user", USER, "--apply")

        assert code == 0, text
        written = [line.split()[2] for line in text.splitlines() if "] OK" in line]
        assert len(written) == 2 and written[0] != written[1]
        for specimen_id in written:
            assert (specimens_dir / specimen_id / f"{specimen_id}_specimen.ttl").exists()
        assert "hub claim: local" in text

    def test_a_row_error_fails_the_run(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps([
            {"hasMaterial": "SvcAlloy", "hasSpecimenRole": "TestSpecimen",
             "hasShape": "CylindricalShape", "hasOriginalDiameter": 6.35,
             "hasOriginalHeight": 6.5, "hasOriginalCrossSection": 99.0},
        ]), encoding="utf-8")

        code, text = _run("create", "--from", str(path), "--user", USER, "--apply")

        assert code == 1
        assert "[1/1] ERROR" in text and "error:" in text and "does not match" in text

    def test_unreadable_file_is_a_usage_error(self, tmp_path):
        code, text = _run("create", "--from", str(tmp_path / "missing.json"), "--user", USER)
        assert code == 2 and "Cannot read" in text


class TestExportUpdate:
    def test_round_trip(self, tmp_path):
        source = tmp_path / "one.json"
        source.write_text(json.dumps({
            "hasSpecimenID": "DYNML-SVCA-0601", "hasMaterial": "SvcAlloy",
            "hasSpecimenRole": "TestSpecimen", "hasShape": "CubicShape",
            "hasOriginalLength": 5.0,
        }), encoding="utf-8")
        assert _run("create", "--from", str(source), "--user", USER, "--apply")[0] == 0

        exported = tmp_path / "export.json"
        code, text = _run("export", "DYNML-SVCA-0601", "--out", str(exported))
        assert code == 0, text
        values = json.loads(exported.read_text(encoding="utf-8"))
        assert values["dyn:hasOriginalLength"]["value"] == 5.0
        values["dyn:hasOriginalLength"]["value"] = 7.0
        exported.write_text(json.dumps(values), encoding="utf-8")

        code, text = _run("update", "--from", str(exported), "--user", USER)
        assert code == 0, text
        assert "derived: dyn:hasOriginalCrossSection = 49 unit:MilliM2" in text

    def test_export_of_unknown_specimen(self):
        code, text = _run("export", "DYNML-SVCA-9999")
        assert code == 1 and "No specimen record" in text


def test_entry_point_dispatches_specimen(monkeypatch):
    """``dynamat specimen ...`` reaches the service CLI before the GUI parser."""
    import dynamat.__main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda argv: seen.append(list(argv)) or 0)
    monkeypatch.setattr(sys, "argv", ["dynamat", "specimen", "export", "DYNML-X-0001"])
    assert entry.main() == 0
    assert seen == [["export", "DYNML-X-0001"]]
