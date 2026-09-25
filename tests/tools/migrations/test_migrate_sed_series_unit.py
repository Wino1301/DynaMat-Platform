"""Tests for ``tools/migrations/migrate_sed_series_unit.py``.

Pins the tag-only contract: a ``dyn:StrainEnergyDensity`` series tagged
``unit:MegaPA`` is retagged ``unit:MegaJ-PER-M3`` by a one-token text edit
(line endings and every other byte preserved), a stress series tagged
``unit:MegaPA`` is left alone, the dry run writes nothing, and a file the
tool cannot edit unambiguously is reported and left untouched.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from rdflib import BNode, Graph, Namespace

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "tools" / "migrations" / "migrate_sed_series_unit.py"
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
UNIT = Namespace("http://qudt.org/vocab/unit/")

# Two series, both tagged MegaPA; only the SED one may change.  A blank
# node exercises the isomorphism half of the graph check.  CRLF on
# purpose: 97 of the 141 real files are CRLF.
_TTL = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
    "dyn:T_stress_1w a dyn:DataSeries ;\n"
    "    dyn:hasQuantityKind qkdv:ForcePerArea ;\n"
    "    dyn:hasSeriesType dyn:Stress ;\n"
    "    dyn:hasSeriesUnit unit:MegaPA .\n"
    "\n"
    "dyn:T_strain_energy_density_1w a dyn:DataSeries ;\n"
    "    dyn:hasQuantityKind qkdv:EnergyDensity ;\n"
    "    dyn:hasSeriesType dyn:StrainEnergyDensity ;\n"
    "    dyn:hasSeriesUnit unit:MegaPA .\n"
    "\n"
    "dyn:T dyn:hasOriginalLength [ a qudt:QuantityValue ;\n"
    "            qudt:numericValue \"10.0\"^^xsd:double ;\n"
    "            qudt:unit unit:MilliM ] .\n"
).replace("\n", "\r\n")

_SED_LINE_OLD = b"    dyn:hasSeriesUnit unit:MegaPA .\r\n\r\ndyn:T dyn:"
_SED_LINE_NEW = b"    dyn:hasSeriesUnit unit:MegaJ-PER-M3 .\r\n\r\ndyn:T dyn:"


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("migrate_sed_series_unit", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture
def ttl(tmp_path: Path) -> Path:
    path = tmp_path / "specimens" / "S" / "S_SHPBTest.ttl"
    path.parent.mkdir(parents=True)
    path.write_bytes(_TTL.encode("utf-8"))
    return path


def _expected_bytes() -> bytes:
    original = _TTL.encode("utf-8")
    assert original.count(_SED_LINE_OLD) == 1
    return original.replace(_SED_LINE_OLD, _SED_LINE_NEW)


def _ground(path: Path) -> set[tuple]:
    g = Graph().parse(path, format="turtle")
    return {t for t in g if not any(isinstance(x, BNode) for x in t)}


def test_dry_run_plans_one_token_and_writes_nothing(mig, ttl: Path):
    scanned, results = mig.run([ttl.parents[2]], apply=False)

    assert scanned == 1
    [result] = results
    assert result.problems == []
    assert result.targets == [DYN.T_strain_energy_density_1w]
    assert result.new_bytes == _expected_bytes()
    assert result.removed == {(DYN.T_strain_energy_density_1w, DYN.hasSeriesUnit, UNIT.MegaPA)}
    assert result.added == {
        (DYN.T_strain_energy_density_1w, DYN.hasSeriesUnit, UNIT["MegaJ-PER-M3"])
    }
    assert result.written is False
    assert ttl.read_bytes() == _TTL.encode("utf-8")


def test_apply_rewrites_only_the_sed_tag(mig, ttl: Path):
    before = _ground(ttl)

    _, [result] = mig.run([ttl.parents[2]], apply=True)

    assert result.problems == []
    assert result.written is True
    assert ttl.read_bytes() == _expected_bytes()
    assert before ^ _ground(ttl) == {
        (DYN.T_strain_energy_density_1w, DYN.hasSeriesUnit, UNIT.MegaPA),
        (DYN.T_strain_energy_density_1w, DYN.hasSeriesUnit, UNIT["MegaJ-PER-M3"]),
    }
    # The stress series keeps its MegaPA tag.
    assert (DYN.T_stress_1w, DYN.hasSeriesUnit, UNIT.MegaPA) in _ground(ttl)
    # Idempotent: a second run finds nothing.
    assert mig.run([ttl.parents[2]], apply=True) == (1, [])


def test_ambiguous_block_is_reported_and_not_written(mig, ttl: Path):
    # The same subject split over two blocks: valid Turtle, but the tool
    # cannot pick the block holding the tag, so it must refuse.
    text = _TTL + (
        "\r\ndyn:T_strain_energy_density_1w dyn:hasColumnIndex 3 .\r\n"
    )
    ttl.write_bytes(text.encode("utf-8"))

    exit_code = mig.main(["--apply", "--dir", str(ttl.parents[2])])

    assert exit_code == 1
    assert ttl.read_bytes() == text.encode("utf-8")
