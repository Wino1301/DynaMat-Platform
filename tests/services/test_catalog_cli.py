"""
Tests for :mod:`dynamat.services.catalog_cli` -- the ``dynamat catalog`` command.

Pins the tool contract, as for ``dynamat specimen``: dry run by default
(nothing written), ``--apply`` writes, per-row results printed, a
non-zero exit code on any row error, the CSV columns (unit headers and
the ``.uncertainty`` / ``.source`` / ``.citation`` / ``.lower_bound`` /
``.upper_bound`` / ``.lang`` sub-columns), a later row seeing an earlier
row's entry on an applied run, and the export -> update round trip.
Also pins that the specimen command's CSV reading is unchanged by the
shared reader's new sub-keys.  Runs on the temporary data tree of
``conftest.py``.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import textwrap

import pytest

import dynamat.config as _cfg
from dynamat.services import catalog_cli, cli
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
    code = catalog_cli.main(list(argv), out=out)
    return code, out.getvalue()


_GAUGES = (
    "rdfs:label,rdfs:label.lang,hasGaugeFactor,hasGaugeFactor.uncertainty,hasGaugeFactor.source,"
    "hasGaugeFactor.citation,hasGaugeResistance [unit:OHM],hasGaugeResistance.source,"
    "hasDistanceFromSpecimen [unit:IN],hasDistanceFromSpecimen.source\n"
    "CLI gauge A,,2.06,0.01,Literature,HBM datasheet,120,Literature,48,User\n"
    "Galga B,es,2.1,,User,,350,User,36,User\n"
)


class TestReadRecords:
    def test_catalog_columns(self, tmp_path):
        path = tmp_path / "gauges.csv"
        path.write_text(_GAUGES, encoding="utf-8")
        first, second = catalog_cli.read_catalog_records(path)
        assert first["rdfs:label"] == "CLI gauge A"
        assert first["hasGaugeFactor"] == {"value": "2.06", "uncertainty": "0.01",
                                           "source": "Literature", "citation": "HBM datasheet"}
        assert first["hasGaugeResistance"] == {"value": "120", "unit": "unit:OHM",
                                               "source": "Literature"}
        assert second["rdfs:label"] == {"text": "Galga B", "lang": "es"}

    def test_bounds_columns(self, tmp_path):
        path = tmp_path / "bounds.csv"
        path.write_text("hasTargetMaterial,hasJCYieldStrength.lower_bound,"
                        "hasJCYieldStrength.upper_bound,hasJCYieldStrength.unit\n"
                        "dyn:SvcAlloy,100,500,unit:MegaPA\n", encoding="utf-8")
        (row,) = catalog_cli.read_catalog_records(path)
        assert row["hasJCYieldStrength"] == {"lower_bound": "100", "upper_bound": "500",
                                             "unit": "unit:MegaPA"}

    def test_specimen_reader_ignores_catalog_sub_columns(self, tmp_path):
        path = tmp_path / "specimens.csv"
        path.write_text("hasOriginalDiameter,hasOriginalDiameter.uncertainty,"
                        "hasOriginalDiameter.source\n6.35,0.01,User\n", encoding="utf-8")
        (row,) = cli.read_records(path)
        assert row["hasOriginalDiameter"] == {"value": "6.35", "uncertainty": "0.01"}
        assert row["hasOriginalDiameter.source"] == "User"   # not folded: an unknown field


class TestCreate:
    def test_dry_run_writes_nothing(self, tmp_path):
        path = tmp_path / "gauges.csv"
        path.write_text(_GAUGES, encoding="utf-8")
        code, text = _run("create", "--from", str(path), "--class", "dyn:StrainGauge",
                          "--user", USER, "--ttl")
        assert code == 0, text
        assert "DRY RUN" in text and "would write" in text
        assert "dyn:StrainGauge_CLI_gauge_A" in text and "dyn:StrainGauge_Galga_B" in text
        assert "HBM datasheet" in text                # the --ttl dump
        assert not (_cfg.config.USER_INDIVIDUALS_DIR / "strain_gauge_individuals.ttl").exists()

    def test_row_error_sets_the_exit_code(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("rdfs:label,hasGaugeFactor\nNo source gauge,2.0\n", encoding="utf-8")
        code, text = _run("create", "--from", str(path), "--class", "dyn:StrainGauge",
                          "--user", USER)
        assert code == 1
        assert "Source category is required" in text

    def test_apply_then_a_later_row_sees_the_entry(self, tmp_path, service_om):
        path = tmp_path / "chain.json"
        path.write_text(json.dumps([
            {"rdf:type": "dyn:SteelAlloy", "rdfs:label": "CLI steel", "hasMaterialCode": "CLIST",
             "hasMaterialName": "CLI steel"},
            {"rdf:type": "dyn:StrikerBar", "rdfs:label": "CLI striker", "hasMaterial": "dyn:CLIST",
             "hasOriginalLength": {"value": 304.8, "source": "User"},
             "hasOriginalDiameter": {"value": 9.525, "source": "User"}},
            {"rdf:type": "dyn:SteelAlloy", "hasMaterialCode": "CLIST"},
        ]), encoding="utf-8")
        code, text = _run("create", "--from", str(path), "--user", USER, "--apply")
        assert code == 1, text                         # row 3 duplicates row 1
        assert "wrote" in text
        assert "dyn:StrikerBar_CLIST_12in_0375in" in text   # the code read from row 1
        assert "already exists" in text
        assert (_cfg.config.USER_INDIVIDUALS_DIR / "bar_individuals.ttl").exists()
        service_om.reload_ontology()


class TestExportUpdate:
    def test_round_trip(self, tmp_path, service_om):
        source = tmp_path / "pg.json"
        source.write_text(json.dumps({
            "rdf:type": "dyn:PulseShaperDisc", "rdfs:label": "CLI shaper",
            "hasMaterial": "dyn:SS316",
            "hasOriginalDiameter": {"value": 3, "unit": "unit:MilliM", "source": "Literature"},
            "hasThickness": {"value": 0.508, "unit": "unit:MilliM", "source": "Literature"},
        }), encoding="utf-8")
        code, text = _run("create", "--from", str(source), "--user", USER, "--apply")
        assert code == 0, text
        service_om.reload_ontology()

        exported = tmp_path / "export.json"
        code, text = _run("export", "dyn:PulseShaper_SS316_3mm_508um", "--out", str(exported))
        assert code == 0, text
        values = json.loads(exported.read_text(encoding="utf-8"))
        assert values["uri"] == "dyn:PulseShaper_SS316_3mm_508um"
        values["dyn:hasRiseTime"] = {"value": 12.5, "unit": "unit:MicroSEC", "source": "User"}
        exported.write_text(json.dumps(values), encoding="utf-8")

        code, text = _run("update", "--from", str(exported), "--user", USER, "--apply")
        assert code == 0, text
        assert "wrote" in text
        service_om.reload_ontology()
        again = catalog_cli.main(["export", "dyn:PulseShaper_SS316_3mm_508um"],
                                 out=(buffer := io.StringIO()))
        assert again == 0
        assert json.loads(buffer.getvalue())["dyn:hasRiseTime"]["value"] == 12.5

    def test_export_unknown(self):
        code, text = _run("export", "dyn:NoSuchThing")
        assert code == 1 and "not a catalog individual" in text


def test_fields_lists_classes_and_a_class():
    code, text = _run("fields")
    assert code == 0 and "dyn:Material  (rdf:type one of:" in text and "dyn:SurfaceFinish" in text
    code, text = _run("fields", "dyn:Bar")
    assert code == 0
    assert "dyn:hasOriginalCrossSection" in text and "derived by the form rules" in text
    assert _run("fields", "dyn:Specimen")[0] == 1


def test_import_loads_no_qt():
    probe = textwrap.dedent("""
        import sys
        from dynamat.services.catalog_cli import main
        assert "PyQt6" not in sys.modules, sorted(m for m in sys.modules if "PyQt" in m)
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


def test_entry_point_dispatches_catalog(monkeypatch):
    """``dynamat catalog ...`` reaches the catalog CLI before the GUI parser."""
    import dynamat.__main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(catalog_cli, "main", lambda argv: seen.append(list(argv)) or 0)
    monkeypatch.setattr(sys, "argv", ["dynamat", "catalog", "export", "dyn:SS316"])
    assert entry.main() == 0
    assert seen == [["export", "dyn:SS316"]]
