"""Tests for dynamat.ontology.consensus.measured_tests.

The consensus runs after every saved test, over every test ever saved.
Until 2026-12-08 it parsed every file of the elastic and specimen trees
each time (16 s a pass on 650 files, two passes when the count triggered
an update), so an export got slower with every test added.

Validates that:
- ``read_tests`` gives the facts a full parse gives, whatever the file's
  layout: the test's own statement alone when that is enough, the whole
  file when a fact may sit outside it (a bar's material, a value node
  described elsewhere, a second statement, a base IRI, another layout, a
  blank line inside a literal).
- rdflib's own layout takes the short path: that is what makes it fast.
- A file without a test (a specimen record, whose
  ``dyn:hasSHPBCompressionTest`` contains the class name) is not parsed.
- ``MeasuredTestIndex`` reads a file once, again when it changed, picks up
  a new file, forgets a deleted one, and survives an unreadable one.
- A caller's own predicates replace the consensus's, and ``files`` says
  which file each graph came from (the shot planner needs both).
- Through ``ConsensusRunner``: count then run reads each file once, and a
  re-analysed test's new value is the one aggregated.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from rdflib import RDF, Graph, Namespace, URIRef
from rdflib.compare import isomorphic

from dynamat.config import config
from dynamat.ontology.consensus import ConsensusRunner, consensus_runner, measured_tests
from dynamat.ontology.consensus.measured_tests import (
    CONSENSUS_PREDICATES, MeasuredTestIndex, read_tests,
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")

_PREFIXES = """@prefix dc: <http://purl.org/dc/terms/> .
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

"""
_RISE = """[ a qudt:QuantityValue ;
            dc:source "Computed"^^xsd:string ;
            qudt:numericValue "{value}"^^xsd:double ;
            qudt:standardUncertainty "0.5"^^xsd:double ]"""
_SERIES = """dyn:T1_incident a dyn:RawSignal ;
    dyn:hasColumnName "incident" .

"""


def _test_ttl(value: float = 21.0, name: str = "T1", rise: str | None = None, extra: str = "") -> str:
    """A test statement in rdflib's layout."""
    return (
        f"dyn:{name} a dyn:SHPBCompression ;\n"
        f"    dyn:hasIncidentBar dyn:Bar ;\n"
        f"    dyn:hasPulseRiseTime {rise or _RISE.format(value=value)} ;\n"
        f"    dyn:hasPulseShaper dyn:Shaper ;\n"
        f"{extra}"
        f"    dyn:hasTestID \"{name}\" .\n\n"
    )


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _rise_times(graphs) -> list[float]:
    return sorted(
        float(g.value(qv, QUDT.numericValue))
        for g in graphs for qv in g.objects(None, DYN.hasPulseRiseTime)
    )


@pytest.fixture
def parsed_whole(monkeypatch) -> list[Path]:
    """The files ``read_tests`` parsed whole."""
    calls: list[Path] = []
    original = Graph.parse

    def spy(self, source=None, *args, **kwargs):
        if source is not None:
            calls.append(Path(source))
        return original(self, source, *args, **kwargs)

    monkeypatch.setattr(Graph, "parse", spy)
    return calls


# ============================================================================
# read_tests
# ============================================================================

_SHORT_PATH = {
    "rdflib layout": _PREFIXES + _SERIES + _test_ttl() + _SERIES.replace("T1_incident", "T1_transmitted"),
    "last statement of the file": _PREFIXES + _SERIES + _test_ttl().rstrip("\n") + "\n",
    "two tests": _PREFIXES + _test_ttl() + _test_ttl(33.0, "T2"),
    "subject is a prefix of another": _PREFIXES + _SERIES + _test_ttl(),
    "literal rise time (pre-QuantityValue record)": _PREFIXES + _test_ttl(rise="1.5225e-02"),
}

_WHOLE_FILE = {
    "bar's material in the file": (
        _PREFIXES + "dyn:Bar dyn:hasMaterial dyn:C350 .\n\n" + _test_ttl()),
    "value in a labelled node": (
        _PREFIXES + "_:b0 a qudt:QuantityValue ;\n    qudt:numericValue 21.0 .\n\n" + _test_ttl(rise="_:b0")),
    "launch pressure in a labelled node": (
        _PREFIXES + "_:b1 a qudt:QuantityValue ;\n    qudt:numericValue 30.0 .\n\n"
        + _test_ttl(extra="    dyn:hasStrikerLaunchPressure _:b1 ;\n")),
    "value in a named node": (
        _PREFIXES + "dyn:Rise qudt:numericValue 21.0 .\n\n" + _test_ttl(rise="dyn:Rise")),
    "second statement about the test": (
        _PREFIXES + _test_ttl() + "dyn:T1 dyn:hasIncidentStrainGauge dyn:SG1 .\n\n"),
    "base IRI": (
        "@base <https://dynamat.utep.edu/ontology#> .\n" + _PREFIXES
        + _test_ttl().replace("dyn:hasIncidentBar dyn:Bar", "dyn:hasIncidentBar <#Bar>")),
    "type not first": (
        _PREFIXES + "dyn:T1 dyn:hasPulseShaper dyn:Shaper ;\n    a dyn:SHPBCompression ;\n"
        f"    dyn:hasPulseRiseTime {_RISE.format(value=21.0)} .\n"),
    "statement end inside a literal": (
        _PREFIXES + _test_ttl(extra="").replace(
            "    dyn:hasIncidentBar", '    dyn:hasDescription """first .\n\nsecond""" ;\n    dyn:hasIncidentBar')),
}


class TestReadTests:

    @pytest.mark.parametrize("text", [*_SHORT_PATH.values(), *_WHOLE_FILE.values()],
                             ids=[*_SHORT_PATH, *_WHOLE_FILE])
    def test_same_facts_as_a_full_parse(self, tmp_path, text):
        path = _write(tmp_path / "t.ttl", text)
        full = measured_tests._read_facts(
            Graph().parse(path, format="turtle"), CONSENSUS_PREDICATES)
        assert len(full) >= 4
        assert isomorphic(read_tests(path), full)

    @pytest.mark.parametrize("text", _SHORT_PATH.values(), ids=_SHORT_PATH)
    def test_statement_alone_when_enough(self, tmp_path, parsed_whole, text):
        read_tests(_write(tmp_path / "t.ttl", text))
        assert parsed_whole == []

    @pytest.mark.parametrize("text", _WHOLE_FILE.values(), ids=_WHOLE_FILE)
    def test_whole_file_when_a_fact_may_sit_elsewhere(self, tmp_path, parsed_whole, text):
        path = _write(tmp_path / "t.ttl", text)
        read_tests(path)
        assert parsed_whole == [path]

    def test_rdflib_serialised_file_takes_the_short_path(self, tmp_path, parsed_whole):
        """The record writer saves through rdflib: its layout is the one that must be fast."""
        g = Graph().parse(data=_SHORT_PATH["rdflib layout"], format="turtle")
        path = tmp_path / "t.ttl"
        g.serialize(path, format="turtle")
        assert _rise_times([read_tests(path)]) == [21.0]
        assert parsed_whole == []

    def test_keeps_only_what_the_consensus_reads(self, tmp_path):
        facts = read_tests(_write(tmp_path / "t.ttl", _SHORT_PATH["rdflib layout"]))
        assert (DYN.T1, DYN.hasIncidentBar, DYN.Bar) in facts
        assert (DYN.T1, DYN.hasTestID, None) not in facts
        assert (DYN.T1_incident, None, None) not in facts

    def test_specimen_record_is_not_parsed(self, tmp_path, monkeypatch):
        path = _write(tmp_path / "s.ttl", _PREFIXES + "dyn:S1 a dyn:Specimen ;\n"
                                                      "    dyn:hasSHPBCompressionTest dyn:T1 .\n")
        monkeypatch.setattr(Graph, "parse", lambda *_a, **_k: pytest.fail("a specimen record was parsed"))
        assert len(read_tests(path)) == 0


# ============================================================================
# MeasuredTestIndex
# ============================================================================

@pytest.fixture
def reads(monkeypatch) -> list[str]:
    """Names of the files read, in order."""
    names: list[str] = []
    original = measured_tests.read_tests
    monkeypatch.setattr(measured_tests, "read_tests", lambda p, *a: names.append(p.name) or original(p, *a))
    return names


class TestMeasuredTestIndex:

    @pytest.fixture
    def root(self, tmp_path):
        root = tmp_path / "elastic"
        for i, value in enumerate((20.0, 21.0, 22.0)):
            _write(root / f"E{i}" / f"e{i}.ttl", _PREFIXES + _test_ttl(value, f"E{i}"))
        return root

    def test_unchanged_files_are_read_once(self, root, reads):
        index = MeasuredTestIndex()
        first = index.tests([root])
        assert reads == ["e0.ttl", "e1.ttl", "e2.ttl"]
        assert index.tests([root]) == first
        assert len(reads) == 3

    def test_a_changed_file_is_read_again_alone(self, root, reads):
        index = MeasuredTestIndex()
        index.tests([root])
        reads.clear()
        path = _write(root / "E1" / "e1.ttl", _PREFIXES + _test_ttl(99.0, "E1"))
        # Same size: the modification time alone must tell.
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
        assert _rise_times(index.tests([root])) == [20.0, 22.0, 99.0]
        assert reads == ["e1.ttl"]

    def test_new_and_deleted_files(self, root, reads):
        index = MeasuredTestIndex()
        index.tests([root])
        reads.clear()
        _write(root / "E9" / "e9.ttl", _PREFIXES + _test_ttl(30.0, "E9"))
        (root / "E0" / "e0.ttl").unlink()
        assert _rise_times(index.tests([root])) == [21.0, 22.0, 30.0]
        assert reads == ["e9.ttl"]
        assert {p.name for p in index._files} == {"e1.ttl", "e2.ttl", "e9.ttl"}

    def test_a_scan_of_one_root_keeps_the_others(self, root, tmp_path, reads):
        """The wave speed scans the elastics only; the rise time every root."""
        specimens = tmp_path / "specimens"
        _write(specimens / "S1" / "s1.ttl", _PREFIXES + _test_ttl(40.0, "S1"))
        index = MeasuredTestIndex()
        index.tests([root, specimens])
        index.tests([root])
        reads.clear()
        assert len(index.tests([root, specimens])) == 4
        assert reads == []

    def test_unreadable_file_is_skipped_until_it_changes(self, root, reads):
        path = _write(root / "E5" / "e5.ttl", "dyn:T a dyn:SHPBCompression ; broken")
        index = MeasuredTestIndex()
        assert len(index.tests([root])) == 3
        index.tests([root])
        assert reads.count("e5.ttl") == 1
        _write(path, _PREFIXES + _test_ttl(50.0, "E5"))
        assert _rise_times(index.tests([root])) == [20.0, 21.0, 22.0, 50.0]

    def test_files_names_where_each_graph_came_from(self, root):
        _write(root / "S1" / "specimen.ttl", _PREFIXES + "dyn:S1 a dyn:Specimen .\n")
        files = MeasuredTestIndex().files([root])
        assert [path.name for path in files] == ["e0.ttl", "e1.ttl", "e2.ttl"]
        assert _rise_times([files[root / "E1" / "e1.ttl"]]) == [21.0]

    def test_a_callers_own_predicates(self, root):
        graph = MeasuredTestIndex(frozenset({DYN.hasTestID})).tests([root])[0]
        assert {p for p in graph.predicates(DYN.E0)} == {RDF.type, DYN.hasTestID}

    def test_missing_root_and_loose_files(self, root, tmp_path):
        _write(root / "loose.ttl", _PREFIXES + _test_ttl(1.0, "Loose"))
        assert len(MeasuredTestIndex().tests([tmp_path / "absent", root])) == 3


# ============================================================================
# Through the runner
# ============================================================================

class TestRunnerReadsEachFileOnce:

    @pytest.fixture
    def tree(self, tmp_path, monkeypatch):
        dirs = {name: tmp_path / name for name in
                ("ELASTIC_DIR", "SPECIMENS_DIR", "RESTRICTED_SPECIMENS_DIR",
                 "USER_INDIVIDUALS_DIR", "RESTRICTED_INDIVIDUALS_DIR")}
        for name, path in dirs.items():
            path.mkdir()
            monkeypatch.setattr(config, name, path)
        monkeypatch.setattr(config, "MIN_CONSENSUS_TESTS", 3)
        monkeypatch.setattr(consensus_runner, "_TESTS", MeasuredTestIndex())
        for i, value in enumerate((20.0, 21.0, 22.0)):
            _write(dirs["SPECIMENS_DIR"] / f"S{i}" / f"s{i}.ttl", _PREFIXES + _test_ttl(value, f"S{i}"))
        _write(dirs["USER_INDIVIDUALS_DIR"] / "pulse_shaper_individuals.ttl",
               _PREFIXES + "dyn:Shaper a dyn:PulseShaper .\n")
        return dirs

    def test_count_then_run_then_a_reanalysis(self, tree, reads, ontology_manager):
        """The post-write trigger: a new runner each time, count then run."""
        shaper, bar = str(DYN.Shaper), str(DYN.Bar)

        def trigger() -> float:
            runner = ConsensusRunner(ontology_manager)
            assert runner.count_tests(shaper, "hasRiseTime", bar) == 3
            assert runner.run(shaper, "hasRiseTime", bar) is True
            g = Graph().parse(tree["USER_INDIVIDUALS_DIR"] / "pulse_shaper_individuals.ttl")
            return float(g.value(g.value(URIRef(shaper), DYN.hasRiseTime), QUDT.numericValue))

        assert trigger() == pytest.approx(21.0)
        assert reads == ["s0.ttl", "s1.ttl", "s2.ttl"]

        _write(tree["SPECIMENS_DIR"] / "S2" / "s2.ttl", _PREFIXES + _test_ttl(250.0, "S2"))
        assert trigger() == pytest.approx((20.0 + 21.0 + 250.0) / 3)
        assert reads[3:] == ["s2.ttl"]
