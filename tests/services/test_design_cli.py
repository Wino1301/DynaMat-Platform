"""
Tests for :mod:`dynamat.services.design_cli` -- the ``dynamat design`` command.

Pins the tool contract, as for ``dynamat catalog``: dry run by default
(nothing written), ``--apply`` writes, per-row results printed, a
non-zero exit code on any row error (a bad name, an existing name: the
CLI never overwrites), the CSV ``name`` column with a unit header, the
export -> update round trip, and ``fields``.  Runs on the temporary data
tree of ``conftest.py``.
"""

from __future__ import annotations

import io
import json

import pytest

from dynamat.services import design_cli
from dynamat.services import specimens as specimens_module

USER = "dyn:User_SvcTester"   # conftest.CATALOG_TTL

_CSV = (
    "name,hasLatticeType,hasPhaseDescription,hasCellLengthA [unit:MilliM],"
    "hasCellLengthB,hasCellLengthC,hasTPMSIsoOffset\n"
    "{name},dyn:GyroidLattice,dyn:SvcPhases,1.5,1.5,1.5,0.5\n"
)


@pytest.fixture(autouse=True)
def service_om(service_ontology_manager, monkeypatch):
    """The CLI loads no ontology of its own: it uses the temp tree's manager."""
    monkeypatch.setattr(specimens_module, "_DEFAULT_ONTOLOGY_MANAGER", service_ontology_manager)
    return service_ontology_manager


@pytest.fixture
def designs_dir(service_data_tree):
    return service_data_tree / "data" / "lattice_designs"


def _run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = design_cli.main(list(argv), out=out)
    return code, out.getvalue()


def _csv(tmp_path, name: str):
    path = tmp_path / "designs.csv"
    path.write_text(_CSV.format(name=name), encoding="utf-8")
    return str(path)


def test_dry_run_then_apply(tmp_path, designs_dir):
    source = _csv(tmp_path, "Cli_01")
    code, out = _run("create", "--from", source, "--class", "dyn:LatticeDesign", "--user", USER)
    assert code == 0, out
    assert "DRY RUN" in out and "would write" in out
    assert not (designs_dir / "Cli_01.ttl").exists()
    code, out = _run("create", "--from", source, "--class", "dyn:LatticeDesign", "--user", USER,
                     "--apply")
    assert code == 0, out
    assert "wrote" in out and (designs_dir / "Cli_01.ttl").exists()
    # The CLI never overwrites: a second create of the name is an error.
    code, out = _run("create", "--from", source, "--class", "dyn:LatticeDesign", "--user", USER,
                     "--apply")
    assert code == 1 and "already exists" in out


def test_bad_name_exits_1(tmp_path, designs_dir):
    code, out = _run("create", "--from", _csv(tmp_path, "bad name"), "--class",
                     "dyn:LatticeDesign", "--user", USER, "--apply")
    assert code == 1 and "error: Design name 'bad name'" in out


def test_export_then_update(tmp_path, designs_dir):
    _run("create", "--from", _csv(tmp_path, "Cli_02"), "--class", "dyn:LatticeDesign",
         "--user", USER, "--apply")
    target = tmp_path / "cli_02.json"
    code, out = _run("export", "Cli_02", "--out", str(target))
    assert code == 0, out
    values = json.loads(target.read_text(encoding="utf-8"))
    assert values["name"] == "Cli_02" and values["rdf:type"] == "dyn:LatticeDesign"
    assert values["dyn:hasCellLengthA"]["value"] == 1.5
    values["dyn:hasTPMSIsoOffset"] = 0.25
    target.write_text(json.dumps(values), encoding="utf-8")
    code, out = _run("update", "--from", str(target), "--user", USER, "--apply")
    assert code == 0, out
    assert "0.25" in (designs_dir / "Cli_02.ttl").read_text(encoding="utf-8")


def test_export_missing_exits_1():
    code, out = _run("export", "No_Such_Design")
    assert code == 1 and "No design 'No_Such_Design'" in out


def test_fields():
    code, out = _run("fields")
    assert code == 0 and "dyn:LatticeDesign" in out and "dyn:MonolithicDesign" in out
    code, out = _run("fields", "dyn:LatticeDesign")
    assert code == 0
    assert "dyn:hasLatticeType" in out
    assert "populated by the form rules" in out
    code, out = _run("fields", "dyn:Material")
    assert code == 1
