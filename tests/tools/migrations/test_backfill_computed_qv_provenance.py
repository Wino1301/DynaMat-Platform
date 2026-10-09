"""Tests for ``tools/migrations/backfill_computed_qv_provenance.py``.

Pins the contract of the H9 backfill over a synthetic data tree shaped
like the real one: every QuantityValue blank node under the seven computed
pulse predicates of a ``dyn:SHPBCompression`` test, and under
``dyn:hasSamplingInterval`` of a ``dyn:RawSignal``, gains
``prov:wasGeneratedBy`` the test (the owning test, through
``dyn:hasDataSeries``, for a signal) and ``dc:source
"Computed"^^xsd:string`` -- the typed literal, which is what
``dyn:ComputedQuantityValueShape`` checks; a node already carrying
``prov:wasGeneratedBy`` is left alone; a different stored ``dc:source`` is
kept and listed; literal pulse values and signals without exactly one
owning test are skipped and listed; untouched bytes (CRLF included)
survive; missing prefixes are added; the dry run writes nothing; a second
run plans nothing; and a failed graph check leaves the file alone and
exits 1.
"""

from __future__ import annotations

import difflib
import importlib.util
import sys
from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "tools" / "migrations" / "backfill_computed_qv_provenance.py"
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
PROV = Namespace("http://www.w3.org/ns/prov#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
DC_SOURCE = URIRef("http://purl.org/dc/terms/source")
COMPUTED = Literal("Computed", datatype=XSD.string)

_PULSE = (
    "hasPulseDuration", "hasPulseLength", "hasPulseSpeed",
    "hasPulseStrainAmplitude", "hasPulseStressAmplitude",
    "hasPulseRiseTime", "hasMeasuredWaveSpeed",
)

# Stored files declare neither dc: nor prov: (199 of 203 test files).
_PREFIXES = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
)


def _qv(pred: str, value: str, extra: str = "") -> str:
    """A pulse/sampling value in the writer's inline-block layout."""
    return (
        f"    dyn:{pred} [ a qudt:QuantityValue ;\n"
        f"{extra}"
        "            qudt:hasQuantityKind qkdv:Time ;\n"
        f"            qudt:numericValue \"{value}\"^^xsd:double ;\n"
        "            qudt:unit unit:MilliSEC ]"
    )


# A test carrying all seven pulse values, and its two raw signals.
_TEST = _PREFIXES + (
    "dyn:T1_SHPBTest a dyn:SHPBCompression ;\n"
    "    dyn:hasDataSeries dyn:T1_SHPBTest_incident,\n"
    "        dyn:T1_SHPBTest_time ;\n"
    + " ;\n".join(_qv(p, f"{n}.5") for n, p in enumerate(_PULSE, 1))
    + " ;\n    dyn:hasTestDate \"2026-01-14\"^^xsd:date .\n"
    "\n"
    "dyn:T1_SHPBTest_incident a dyn:DataSeries,\n"
    "        dyn:RawSignal ;\n"
    "    dyn:hasColumnIndex 1 ;\n"
    + _qv("hasSamplingInterval", "0.0125") + " ;\n"
    "    dyn:hasSeriesUnit unit:V .\n"
    "\n"
    "dyn:T1_SHPBTest_time a dyn:RawSignal ;\n"
    + _qv("hasSamplingInterval", "0.0125") + " .\n"
)

# A test the new writer already stamped (left alone), whose raw signal is
# not stamped yet (the raw-data page stamp is newer).
_STAMPED = (
    "@prefix dc: <http://purl.org/dc/terms/> .\n"
    "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
    + _PREFIXES
    + "dyn:T2_SHPBTest a dyn:SHPBCompression ;\n"
    "    dyn:hasDataSeries dyn:T2_SHPBTest_time ;\n"
    "    dyn:hasPulseDuration [ a qudt:QuantityValue ;\n"
    "            dc:source \"Computed\"^^xsd:string ;\n"
    "            qudt:numericValue \"0.18\"^^xsd:double ;\n"
    "            qudt:unit unit:MilliSEC ;\n"
    "            prov:wasGeneratedBy dyn:T2_SHPBTest ] .\n"
    "\n"
    "dyn:T2_SHPBTest_time a dyn:RawSignal ;\n"
    + _qv("hasSamplingInterval", "0.0125") + " .\n"
)

# Legacy test: pulse values as bare literals (nothing to stamp).
_LITERAL = _PREFIXES + (
    "dyn:T3_SHPBTest a dyn:SHPBCompression ;\n"
    "    dyn:hasPulseDuration 1.846034e-01 ;\n"
    "    dyn:hasPulseLength 9.144e+02 .\n"
)

_TREE = {
    "specimens/T1/T1_SHPBTest.ttl": _TEST,
    "specimens/T2/T2_SHPBTest.ttl": _STAMPED,
    "specimens/T3/T3_SHPBTest.ttl": _LITERAL,
}


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("backfill_computed_qv_provenance", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(root: Path, rel: str, text: str, nl: str = "\n") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\n", nl).encode("utf-8"))
    return path


def _tree(root: Path, nl: str = "\n", files: dict[str, str] | None = None) -> dict[str, Path]:
    return {rel: _write(root, rel, text, nl) for rel, text in (files or _TREE).items()}


def _run(mig, root: Path, *, apply: bool, **kw):
    return mig.run([root], apply=apply, **kw)


def _stamps(outcome):
    return [s for r in outcome.results for s in r.stamps]


def _graph(path: Path) -> Graph:
    graph = Graph()
    graph.parse(data=path.read_bytes().decode("utf-8"), format="turtle")
    return graph


# ---------------------------------------------------------------------------
# What gets stamped
# ---------------------------------------------------------------------------


def test_apply_stamps_seven_pulse_values_and_sampling_intervals(mig, tmp_path):
    paths = _tree(tmp_path)
    outcome = _run(mig, tmp_path, apply=True)
    assert not [r.problems for r in outcome.results if r.problems]
    graph = _graph(paths["specimens/T1/T1_SHPBTest.ttl"])
    test = DYN.T1_SHPBTest
    for local in _PULSE:
        node = graph.value(test, DYN[local])
        assert isinstance(node, BNode), local
        assert list(graph.objects(node, PROV.wasGeneratedBy)) == [test], local
        assert list(graph.objects(node, DC_SOURCE)) == [COMPUTED], local
    for signal in (DYN.T1_SHPBTest_incident, DYN.T1_SHPBTest_time):
        node = graph.value(signal, DYN.hasSamplingInterval)
        assert list(graph.objects(node, PROV.wasGeneratedBy)) == [test]
        assert list(graph.objects(node, DC_SOURCE)) == [COMPUTED]
    by_pred = sorted(str(s.predicate).split("#")[1] for s in _stamps(outcome))
    # T1: seven pulse + two signals; T2: its one unstamped signal.
    assert by_pred == sorted(list(_PULSE) + ["hasSamplingInterval"] * 3)


def test_dc_source_is_the_typed_literal(mig, tmp_path):
    """The shape checks sh:hasValue "Computed"^^xsd:string; plain fails it."""
    paths = _tree(tmp_path)
    _run(mig, tmp_path, apply=True)
    path = paths["specimens/T1/T1_SHPBTest.ttl"]
    text = path.read_text("utf-8")
    assert text.count('dc:source "Computed"^^xsd:string ;') == 9
    assert 'dc:source "Computed" ' not in text
    values = set(_graph(path).objects(None, DC_SOURCE))
    assert values == {COMPUTED}
    assert Literal("Computed") not in values


def test_plain_computed_source_is_not_taken_as_the_stamp(mig, tmp_path):
    text = _PREFIXES.replace(
        "@prefix dyn:", "@prefix dc: <http://purl.org/dc/terms/> .\n@prefix dyn:"
    ) + (
        "dyn:X a dyn:SHPBCompression ;\n"
        + _qv("hasPulseDuration", "1.0", '            dc:source "Computed" ;\n')
        + " .\n"
    )
    _tree(tmp_path, files={"specimens/X/X.ttl": text})
    outcome = _run(mig, tmp_path, apply=False)
    [stamp] = _stamps(outcome)
    assert stamp.add_source is False  # never a second dc:source
    [result] = outcome.results
    assert result.kept_sources == [(DYN.X, DYN.hasPulseDuration, Literal("Computed"))]


def test_text_matches_the_writer_layout(mig, tmp_path):
    paths = _tree(tmp_path)
    _run(mig, tmp_path, apply=True)
    text = paths["specimens/T1/T1_SHPBTest.ttl"].read_text("utf-8")
    assert (
        "    dyn:hasPulseDuration [ a qudt:QuantityValue ;\n"
        "            dc:source \"Computed\"^^xsd:string ;\n"
        "            qudt:hasQuantityKind qkdv:Time ;\n"
        "            qudt:numericValue \"1.5\"^^xsd:double ;\n"
        "            qudt:unit unit:MilliSEC ;\n"
        "            prov:wasGeneratedBy dyn:T1_SHPBTest ] ;\n"
    ) in text


def test_one_line_block_stays_on_one_line(mig, tmp_path):
    text = _PREFIXES + (
        "dyn:X a dyn:SHPBCompression ;\n"
        "    dyn:hasPulseLength [ a qudt:QuantityValue ; qudt:numericValue 1.0 ] .\n"
    )
    paths = _tree(tmp_path, files={"specimens/X/X.ttl": text})
    _run(mig, tmp_path, apply=True)
    new = paths["specimens/X/X.ttl"].read_text("utf-8")
    assert (
        "    dyn:hasPulseLength [ a qudt:QuantityValue ; "
        "dc:source \"Computed\"^^xsd:string ; qudt:numericValue 1.0 ; "
        "prov:wasGeneratedBy dyn:X ] .\n"
    ) in new


# ---------------------------------------------------------------------------
# What is left alone
# ---------------------------------------------------------------------------


def test_node_with_activity_is_left_alone(mig, tmp_path):
    paths = _tree(tmp_path)
    before = paths["specimens/T2/T2_SHPBTest.ttl"].read_text("utf-8")
    outcome = _run(mig, tmp_path, apply=True)
    after = paths["specimens/T2/T2_SHPBTest.ttl"].read_text("utf-8")
    block = before[before.index("    dyn:hasPulseDuration"):before.index("] .") + 3]
    assert block in after
    [result] = [r for r in outcome.results if r.path == paths["specimens/T2/T2_SHPBTest.ttl"]]
    assert result.already == {DYN.hasPulseDuration: 1}
    assert [s.predicate for s in result.stamps] == [DYN.hasSamplingInterval]


def test_activity_without_source_is_still_left_alone(mig, tmp_path):
    text = _PREFIXES.replace(
        "@prefix dyn:", "@prefix prov: <http://www.w3.org/ns/prov#> .\n@prefix dyn:"
    ) + (
        "dyn:X a dyn:SHPBCompression ;\n"
        + _qv("hasPulseSpeed", "1.0", "            prov:wasGeneratedBy dyn:Other ;\n")
        + " .\n"
    )
    paths = _tree(tmp_path, files={"specimens/X/X.ttl": text})
    before = paths["specimens/X/X.ttl"].read_bytes()
    outcome = _run(mig, tmp_path, apply=True)
    assert paths["specimens/X/X.ttl"].read_bytes() == before
    assert not _stamps(outcome)


def test_different_dc_source_is_kept_and_reported(mig, tmp_path, capsys):
    text = _PREFIXES.replace(
        "@prefix dyn:", "@prefix dc: <http://purl.org/dc/terms/> .\n@prefix dyn:"
    ) + (
        "dyn:X a dyn:SHPBCompression ;\n"
        + _qv("hasPulseStressAmplitude", "1.0",
              '            dc:source "Literature"^^xsd:string ;\n')
        + " .\n"
    )
    paths = _tree(tmp_path, files={"specimens/X/X.ttl": text})
    code = mig.main([str(tmp_path), "--apply"])
    assert code == 0
    graph = _graph(paths["specimens/X/X.ttl"])
    node = graph.value(DYN.X, DYN.hasPulseStressAmplitude)
    assert list(graph.objects(node, DC_SOURCE)) == [Literal("Literature", datatype=XSD.string)]
    assert list(graph.objects(node, PROV.wasGeneratedBy)) == [DYN.X]
    out = capsys.readouterr().out
    assert 'Stored dc:source kept (not "Computed") (1):' in out
    assert "dyn:X hasPulseStressAmplitude: " in out


def test_literal_pulse_values_are_listed_not_stamped(mig, tmp_path, capsys):
    paths = _tree(tmp_path)
    before = paths["specimens/T3/T3_SHPBTest.ttl"].read_bytes()
    code = mig.main([str(tmp_path), "--apply"])
    assert code == 0
    assert paths["specimens/T3/T3_SHPBTest.ttl"].read_bytes() == before
    out = capsys.readouterr().out
    assert "Not stamped -- value is not a QuantityValue blank node (2):" in out
    assert "dyn:T3_SHPBTest  [literal] hasPulseDuration, hasPulseLength" in out


def test_signal_without_owning_test_is_skipped_and_reported(mig, tmp_path, capsys):
    text = _PREFIXES + (
        "dyn:Orphan_time a dyn:RawSignal ;\n"
        + _qv("hasSamplingInterval", "0.0125") + " .\n"
        "\n"
        "dyn:A_SHPBTest a dyn:SHPBCompression ;\n"
        "    dyn:hasDataSeries dyn:Shared_time .\n"
        "\n"
        "dyn:B_SHPBTest a dyn:SHPBCompression ;\n"
        "    dyn:hasDataSeries dyn:Shared_time .\n"
        "\n"
        "dyn:Shared_time a dyn:RawSignal ;\n"
        + _qv("hasSamplingInterval", "0.0125") + " .\n"
    )
    paths = _tree(tmp_path, files={"specimens/X/X.ttl": text})
    before = paths["specimens/X/X.ttl"].read_bytes()
    code = mig.main([str(tmp_path), "--apply"])
    assert code == 0
    assert paths["specimens/X/X.ttl"].read_bytes() == before
    out = capsys.readouterr().out
    assert "Raw signals skipped -- owning test not resolved (2):" in out
    assert "dyn:Orphan_time: no dyn:SHPBCompression lists it under dyn:hasDataSeries" in out
    assert "dyn:Shared_time: several owning tests: dyn:A_SHPBTest, dyn:B_SHPBTest" in out


def test_signal_owner_resolves_across_files(mig, tmp_path):
    files = {
        "specimens/Y/Y_test.ttl": _PREFIXES + (
            "dyn:Y_SHPBTest a dyn:SHPBCompression ;\n"
            "    dyn:hasDataSeries dyn:Y_time .\n"
        ),
        "specimens/Y/Y_series.ttl": _PREFIXES + (
            "dyn:Y_time a dyn:RawSignal ;\n"
            + _qv("hasSamplingInterval", "0.0125") + " .\n"
        ),
    }
    paths = _tree(tmp_path, files=files)
    _run(mig, tmp_path, apply=True)
    graph = _graph(paths["specimens/Y/Y_series.ttl"])
    node = graph.value(DYN.Y_time, DYN.hasSamplingInterval)
    assert graph.value(node, PROV.wasGeneratedBy) == DYN.Y_SHPBTest


# ---------------------------------------------------------------------------
# Text and graph invariants
# ---------------------------------------------------------------------------


def test_missing_prefixes_are_added_in_alphabetical_position(mig, tmp_path):
    paths = _tree(tmp_path)
    outcome = _run(mig, tmp_path, apply=True)
    text = paths["specimens/T1/T1_SHPBTest.ttl"].read_text("utf-8")
    assert text.startswith(
        "@prefix dc: <http://purl.org/dc/terms/> .\n"
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
        "@prefix qkdv: "
    )
    [result] = [r for r in outcome.results if r.path == paths["specimens/T1/T1_SHPBTest.ttl"]]
    assert result.prefixes_added == ["dc", "prov"]
    # T2 already declares both.
    [t2] = [r for r in outcome.results if r.path == paths["specimens/T2/T2_SHPBTest.ttl"]]
    assert t2.prefixes_added == []


def test_dc_label_bound_elsewhere_writes_the_full_iri(mig, tmp_path):
    text = (
        "@prefix dc: <http://purl.org/dc/elements/1.1/> .\n" + _PREFIXES
        + "dyn:X a dyn:SHPBCompression ;\n" + _qv("hasPulseLength", "1.0") + " .\n"
    )
    paths = _tree(tmp_path, files={"specimens/X/X.ttl": text})
    _run(mig, tmp_path, apply=True)
    new = paths["specimens/X/X.ttl"].read_text("utf-8")
    assert '<http://purl.org/dc/terms/source> "Computed"^^xsd:string ;' in new
    graph = _graph(paths["specimens/X/X.ttl"])
    assert graph.value(graph.value(DYN.X, DYN.hasPulseLength), DC_SOURCE) == COMPUTED


@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_line_endings_and_untouched_bytes_preserved(mig, tmp_path, nl):
    paths = _tree(tmp_path, nl=nl)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    _run(mig, tmp_path, apply=True)
    for rel, path in paths.items():
        new = path.read_bytes()
        if nl == "\r\n":
            assert new.count(b"\n") == new.count(b"\r\n"), rel
        else:
            assert b"\r" not in new, rel
        old_lines = before[rel].decode("utf-8").split(nl)
        new_lines = new.decode("utf-8").split(nl)
        diff = list(difflib.ndiff(old_lines, new_lines))
        removed = [l[2:] for l in diff if l.startswith("- ")]
        added = [l[2:] for l in diff if l.startswith("+ ")]
        # Only a block's last line changes: "X ] ;" becomes "X ;", its
        # " ]" moving after the new prov line.  Everything else is an
        # inserted line.
        reopened = set()
        for line in removed:
            assert line.endswith(" ] ;") or line.endswith(" ] ."), (rel, line)
            reopened.add(line[: -len(" ] ;")] + " ;")
        assert reopened <= set(added), rel
        for line in added:
            assert (
                line.startswith("@prefix ")
                or "dc:source \"Computed\"^^xsd:string ;" in line
                or "prov:wasGeneratedBy dyn:" in line
                or line in reopened
            ), (rel, line)


def test_graph_gains_exactly_two_triples_per_node(mig, tmp_path):
    paths = _tree(tmp_path)
    path = paths["specimens/T1/T1_SHPBTest.ttl"]
    before = _graph(path)
    _run(mig, tmp_path, apply=True)
    after = _graph(path)
    assert len(after) == len(before) + 2 * 9

    def plain(graph):
        return {t for t in graph if not isinstance(t[0], BNode) and not isinstance(t[2], BNode)}

    assert plain(after) == plain(before)
    for node in set(after.subjects(RDF.type, QUDT.QuantityValue)):
        # a, quantity kind, numeric value, unit + the two stamps.
        assert len(list(after.predicate_objects(node))) == 6


def test_check_graphs_rejects_a_misplaced_stamp(mig, tmp_path):
    paths = _tree(tmp_path)
    path = paths["specimens/T1/T1_SHPBTest.ttl"]
    graph = _graph(path)
    ctx = mig.Context()
    ctx.add_scan(mig._scan_graph(graph))
    result = mig.plan_graph(graph, path, ctx)
    wrong = Graph()
    for triple in graph:
        wrong.add(triple)
    # Every stamp lands on the first node: same triple count, wrong shape.
    first = result.stamps[0].node
    for stamp in result.stamps:
        for _, pred, obj in stamp.triples():
            wrong.add((first, pred, obj))
    assert mig._check_graphs(graph, wrong, result)


def test_failed_graph_check_leaves_file_untouched(mig, tmp_path, monkeypatch, capsys):
    paths = _tree(tmp_path)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    real_term = mig._Spelling.term

    def wrong_term(self, node):
        if node == URIRef(DYN.T1_SHPBTest):
            return "dyn:Somebody_Else"
        return real_term(self, node)

    monkeypatch.setattr(mig._Spelling, "term", wrong_term)
    code = mig.main([str(tmp_path), "--apply"])
    assert code == 1
    out = capsys.readouterr().out
    assert "Unhandled / failed files (1)" in out
    assert "graph check" in out
    assert paths["specimens/T1/T1_SHPBTest.ttl"].read_bytes() == before["specimens/T1/T1_SHPBTest.ttl"]
    # The other files were unaffected by the bad spelling.
    assert paths["specimens/T2/T2_SHPBTest.ttl"].read_bytes() != before["specimens/T2/T2_SHPBTest.ttl"]


def test_labelled_blank_node_is_an_unhandled_layout(mig, tmp_path):
    text = _PREFIXES + (
        "dyn:X a dyn:SHPBCompression ;\n"
        "    dyn:hasPulseLength _:q .\n"
        "\n"
        "_:q a qudt:QuantityValue ;\n"
        "    qudt:numericValue 1.0 .\n"
    )
    paths = _tree(tmp_path, files={"specimens/X/X.ttl": text})
    before = paths["specimens/X/X.ttl"].read_bytes()
    outcome = _run(mig, tmp_path, apply=True)
    [result] = outcome.results
    assert any("unhandled layout" in p for p in result.problems)
    assert paths["specimens/X/X.ttl"].read_bytes() == before


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------


def test_dry_run_writes_nothing(mig, tmp_path, capsys):
    paths = _tree(tmp_path)
    before = {rel: p.read_bytes() for rel, p in paths.items()}
    code = mig.main([str(tmp_path)])
    assert code == 0
    assert {rel: p.read_bytes() for rel, p in paths.items()} == before
    out = capsys.readouterr().out
    assert "Mode: DRY-RUN" in out
    assert "Nodes stamped:          10" in out
    assert "Triples added:          20" in out
    assert "Dry run complete" in out


def test_second_run_plans_nothing(mig, tmp_path, capsys):
    _tree(tmp_path)
    first = _run(mig, tmp_path, apply=True)
    assert sum(r.written for r in first.results) == 2
    second = _run(mig, tmp_path, apply=False)
    assert not _stamps(second)
    assert not [r for r in second.results if r.problems]
    assert sum(sum(r.already.values()) for r in second.results) == 11
    mig.main([str(tmp_path)])
    assert "Nodes stamped:          0" in capsys.readouterr().out


def test_exclude_prefix_is_honoured(mig, tmp_path):
    paths = _tree(tmp_path)
    before = paths["specimens/T1/T1_SHPBTest.ttl"].read_bytes()
    outcome = _run(mig, tmp_path, apply=True, excludes=["specimens/T1"])
    assert paths["specimens/T1/T1_SHPBTest.ttl"].read_bytes() == before
    assert outcome.scanned[tmp_path]["excluded"] == 1
    assert {s.subject for s in _stamps(outcome)} == {DYN.T2_SHPBTest_time}
