"""Unit tests for dynamat.ontology.tree_validation.

The data-tree SHACL pass behind ``dynamat --validate`` is exercised
against **synthetic shapes** served through a stand-in manager (an
object with a ``graph`` attribute, which is all
:func:`validate_data_tree` reads), so each test controls exactly which
result fires and where it must be attributed. The real-ontology cases
(a typed corridor missing ``qudt:upperBound``; a cross-file
``dyn:forMaterial`` reference) live in ``tests/test_main.py`` beside the
CLI dispatch they exercise.

Validates that:
- A URI focus node is attributed to the file that states it, with a
  prefixed display label.
- A blank-node focus node is attributed to the file it was parsed from
  and labelled with its parent property and URI subject; a node reached
  both by ``sh:targetClass`` and by an ``sh:node`` detail counts once.
- A subject stated in two files is attributed to the file holding the
  offending predicate, and a missing-property result to the file that
  types the subject.
- A result that maps to no scanned file lands in ``unattributed`` and is
  printed, not dropped.
- A file that fails to parse is reported as a parse error, fails the
  report, and does not stop the other files being validated.
- An empty tree yields a conforming report and the "No TTL files found"
  text; a missing root raises ``FileNotFoundError``.
- Files are chunked per record folder: ``sh:class`` on a reference into
  another chunk resolves through the tree-wide ``rdf:type`` index, while
  a whole-graph SPARQL constraint only sees its own record.
- ``_chunk_key`` / ``_material_group`` follow the collection layout.
- ``group_summary`` groups by top-level folder and by specimen material
  code (falling back to the folder name), most violations first.
- ``format_report`` collapses identical messages on one file into a
  counted line with three sample focus nodes, and prints the footer and
  verdict.
- ``_sparql_prepared_query_cache`` memoises parsing, leaves results
  unchanged, and restores rdflib's ``SPARQLProcessor.query`` on exit.
- A record that stopped at a stage shape (``dyn:replacesShape``) keeps
  its full-shape violations and is labelled incomplete in the report and
  its text; one that holds a later stage's output is not.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD
from rdflib.plugins.sparql.processor import SPARQLProcessor

from dynamat.ontology.input_contract import (
    InputContract,
    ValidationReport,
    ValidationViolation,
)
from dynamat.ontology.tree_validation import (
    TreeValidationReport,
    _chunk_key,
    _material_group,
    _sparql_prepared_query_cache,
    format_report,
    validate_data_tree,
)

SH = Namespace("http://www.w3.org/ns/shacl#")
EX = Namespace("http://example.org/test#")

_PREFIXES = (
    "@prefix ex: <http://example.org/test#> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
)

_NAME_MESSAGE = "Widget must have a name"
_QV_MESSAGE = "QV needs a value"
_SIZE_MESSAGE = "Size must be an integer"
_CLASS_MESSAGE = "partOf must point at an Assembly"
_INTERVAL_MESSAGE = "Series on the same equipment must share an interval"


def _property(g: Graph, shape: URIRef, **terms) -> None:
    """Attach one property shape with the given sh:* terms to ``shape``."""
    prop = BNode()
    g.add((shape, SH.property, prop))
    for key, value in terms.items():
        g.add((prop, SH[key], value))


@pytest.fixture
def manager() -> SimpleNamespace:
    """Stand-in manager whose graph holds the synthetic shapes.

    ``ex:WidgetShape`` (target ``ex:Widget``): ``ex:name`` required,
    ``ex:size`` an integer, ``ex:partOf`` of class ``ex:Assembly``,
    ``ex:measure`` conforming to ``ex:QVShape``. ``ex:QVShape`` (target
    ``ex:QV``) requires ``ex:value``. ``ex:SeriesShape`` (target
    ``ex:Series``) is a whole-graph SPARQL rule modelled on
    ``dyn:EquipmentSamplingIntervalConstraint``.
    """
    g = Graph()
    g.bind("sh", SH)
    g.bind("ex", EX)

    widget = EX.WidgetShape
    g.add((widget, RDF.type, SH.NodeShape))
    g.add((widget, SH.targetClass, EX.Widget))
    _property(g, widget, path=EX.name, minCount=Literal(1), message=Literal(_NAME_MESSAGE))
    _property(g, widget, path=EX.size, datatype=XSD.integer, message=Literal(_SIZE_MESSAGE))
    _property(g, widget, path=EX.partOf, **{"class": EX.Assembly}, message=Literal(_CLASS_MESSAGE))
    _property(g, widget, path=EX.measure, node=EX.QVShape)

    qv = EX.QVShape
    g.add((qv, RDF.type, SH.NodeShape))
    g.add((qv, SH.targetClass, EX.QV))
    _property(g, qv, path=EX.value, minCount=Literal(1), message=Literal(_QV_MESSAGE))

    series = EX.SeriesShape
    g.add((series, RDF.type, SH.NodeShape))
    g.add((series, SH.targetClass, EX.Series))
    constraint = BNode()
    g.add((series, SH.sparql, constraint))
    g.add((constraint, RDF.type, SH.SPARQLConstraint))
    g.add((constraint, SH.message, Literal(_INTERVAL_MESSAGE)))
    g.add((constraint, SH.select, Literal(
        "PREFIX ex: <http://example.org/test#>\n"
        "SELECT ?this WHERE {\n"
        "  ?this ex:equipment ?eq ; ex:interval ?a .\n"
        "  ?other ex:equipment ?eq ; ex:interval ?b .\n"
        "  FILTER(?this != ?other && ?a != ?b)\n"
        "}"
    )))
    return SimpleNamespace(graph=g)


def _write(path: Path, body: str) -> Path:
    """Write a Turtle file (with the ``ex:`` / ``xsd:`` prefixes) under ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_PREFIXES + body, encoding="utf-8")
    return path


def _entry(report: TreeValidationReport, path: Path):
    """The FileValidationResult for ``path``."""
    return next(f for f in report.files if f.path == path)


# ============================================================================
# Attribution
# ============================================================================

class TestAttribution:

    def test_uri_focus_attributed_to_its_file(self, tmp_path, manager):
        a = _write(tmp_path / "a.ttl", "ex:w1 a ex:Widget .\n")
        b = _write(tmp_path / "b.ttl", 'ex:w2 a ex:Widget ; ex:name "ok" .\n')

        report = validate_data_tree([tmp_path], manager)

        assert [v.message for v in _entry(report, a).errors] == [_NAME_MESSAGE]
        assert _entry(report, b).violations == []
        assert report.labels[str(EX.w1)] == "ex:w1"
        assert not report.conforms

    def test_bnode_focus_attributed_and_labelled_by_parent(self, tmp_path, manager):
        a = _write(tmp_path / "a.ttl", 'ex:w1 a ex:Widget ; ex:name "n" ; ex:measure [ a ex:QV ] .\n')

        report = validate_data_tree([tmp_path], manager)

        bnode_results = [v for v in report.results if v.message == _QV_MESSAGE]
        # Reached by sh:targetClass ex:QV and as the sh:node detail under
        # ex:measure; the tree report keeps one.
        assert len(bnode_results) == 1
        focus = bnode_results[0].focus_node
        assert report.labels[focus] == "[] under ex:measure of ex:w1"
        assert bnode_results[0] in _entry(report, a).violations

    def test_multi_file_subject_narrowed_to_owning_file(self, tmp_path, manager):
        typed = _write(tmp_path / "typed.ttl", "ex:w1 a ex:Widget .\n")
        backlink = _write(tmp_path / "backlink.ttl", 'ex:w1 ex:size "big" .\n')

        report = validate_data_tree([tmp_path], manager)

        # ex:size is held by backlink.ttl; the missing ex:name belongs to
        # the file that types the subject.
        assert [v.message for v in _entry(report, backlink).errors] == [_SIZE_MESSAGE]
        assert [v.message for v in _entry(report, typed).errors] == [_NAME_MESSAGE]

    def test_unmapped_result_goes_to_unattributed(self, tmp_path, manager, monkeypatch):
        _write(tmp_path / "a.ttl", 'ex:w1 a ex:Widget ; ex:name "n" .\n')
        ghost = ValidationViolation(
            severity="Violation", focus_node=str(EX.ghost), path=None, message="ghost result",
        )

        def _fake_validate(self, data_graph, **kwargs):
            return ValidationReport(conforms=False, violations=[ghost])

        monkeypatch.setattr(InputContract, "validate_graph", _fake_validate)
        report = validate_data_tree([tmp_path], manager)

        assert report.unattributed == [ghost]
        assert all(not f.violations for f in report.files)
        text = format_report(report)
        assert "Unattributed" in text
        assert "ghost result" in text
        assert "Unattributed results:   1" in text


# ============================================================================
# Parse errors, empty trees, missing roots
# ============================================================================

class TestParseAndRoots:

    def test_parse_error_reported_and_others_still_validated(self, tmp_path, manager):
        bad = tmp_path / "bad.ttl"
        bad.write_text("this is not turtle {", encoding="utf-8")
        good = _write(tmp_path / "good.ttl", "ex:w1 a ex:Widget .\n")

        report = validate_data_tree([tmp_path], manager)

        assert _entry(report, bad).parse_error is not None
        assert _entry(report, bad).failed
        assert [v.message for v in _entry(report, good).errors] == [_NAME_MESSAGE]
        assert report.parse_errors == [_entry(report, bad)]
        assert not report.conforms
        text = format_report(report)
        assert "[Parse error]" in text
        assert "Parse errors:           1" in text

    def test_parse_error_alone_fails(self, tmp_path, manager):
        (tmp_path / "bad.ttl").write_text("not turtle", encoding="utf-8")

        report = validate_data_tree([tmp_path], manager)

        assert report.violation_count == 0
        assert not report.conforms
        assert format_report(report).endswith("Result: FAIL")

    def test_empty_tree_conforms(self, tmp_path, manager):
        report = validate_data_tree([tmp_path], manager)

        assert report.files_scanned == 0
        assert report.conforms
        assert format_report(report).startswith("No TTL files found under:")

    def test_missing_root_raises(self, tmp_path, manager):
        with pytest.raises(FileNotFoundError):
            validate_data_tree([tmp_path / "absent"], manager)

    def test_file_root_and_overlapping_roots_scan_once(self, tmp_path, manager):
        a = _write(tmp_path / "a.ttl", "ex:w1 a ex:Widget .\n")

        report = validate_data_tree([tmp_path, a], manager)

        assert report.files_scanned == 1
        assert report.violation_count == 1


# ============================================================================
# Chunking
# ============================================================================

class TestChunking:

    def test_chunk_key_follows_collection_layout(self, tmp_path):
        spec = tmp_path / "specimens" / "DYNML-AB1-0001"
        assert _chunk_key(spec / "x_specimen.ttl") == spec
        assert _chunk_key(spec / "x_SimRun_001" / "run.ttl") == spec
        cal = tmp_path / "calibration" / "SS316"
        assert _chunk_key(cal / "single_seed" / "RUN_001" / "card.ttl") == cal
        lattice = tmp_path / "lattice_designs"
        assert _chunk_key(lattice / "design.ttl") == lattice
        assert _chunk_key(tmp_path / "individuals" / "m.ttl") == tmp_path / "individuals"

    def test_cross_chunk_sh_class_resolves_through_type_index(self, tmp_path, manager):
        widget = _write(
            tmp_path / "specimens" / "DYNML-AB1-0001" / "w.ttl",
            'ex:w1 a ex:Widget ; ex:name "n" ; ex:partOf ex:asm1 .\n',
        )
        _write(tmp_path / "specimens" / "DYNML-CD2-0002" / "asm.ttl", "ex:asm1 a ex:Assembly .\n")

        report = validate_data_tree([tmp_path], manager)
        assert report.chunk_count == 2
        assert _entry(report, widget).violations == []

        # Control: without the defining file the reference is unresolved.
        alone = validate_data_tree([widget], manager)
        assert [v.message for v in alone.results] == [_CLASS_MESSAGE]

    def test_whole_graph_sparql_sees_one_record(self, tmp_path, manager):
        for folder, interval in (("DYNML-AB1-0001", 1), ("DYNML-AB1-0002", 2)):
            _write(
                tmp_path / "specimens" / folder / "series.ttl",
                f"ex:s_{interval} a ex:Series ; ex:equipment ex:scope ; ex:interval {interval} .\n",
            )

        report = validate_data_tree([tmp_path], manager)
        assert report.violation_count == 0

        # Same record: the rule fires on both series.
        same = tmp_path / "same"
        _write(
            same / "specimens" / "DYNML-AB1-0003" / "series.ttl",
            "ex:s_a a ex:Series ; ex:equipment ex:scope ; ex:interval 1 .\n"
            "ex:s_b a ex:Series ; ex:equipment ex:scope ; ex:interval 2 .\n",
        )
        clash = validate_data_tree([same], manager)
        assert sorted(v.message for v in clash.results) == [_INTERVAL_MESSAGE] * 2


# ============================================================================
# Grouping + formatting
# ============================================================================

class TestGroupingAndFormat:

    def test_material_group_parses_specimen_folder(self, tmp_path):
        assert _material_group(tmp_path / "specimens" / "DYNML-SS316A356-0075" / "t.ttl") == "SS316A356"
        assert _material_group(tmp_path / "specimens" / "DYNML-Al6061-T6-0001" / "t.ttl") == "Al6061-T6"
        assert _material_group(tmp_path / "specimens" / "legacy_folder" / "t.ttl") == "legacy_folder"
        assert _material_group(tmp_path / "calibration" / "SS316" / "c.ttl") is None

    def test_group_summary_by_folder_and_material(self, tmp_path, manager):
        _write(tmp_path / "specimens" / "DYNML-AB1-0001" / "a.ttl", "ex:a1 a ex:Widget .\nex:a2 a ex:Widget .\n")
        _write(tmp_path / "specimens" / "DYNML-CD2-0001" / "c.ttl", "ex:c1 a ex:Widget .\n")
        _write(tmp_path / "specimens" / "odd_folder" / "o.ttl", 'ex:o1 a ex:Widget ; ex:name "n" .\n')
        _write(tmp_path / "individuals" / "i.ttl", "ex:i1 a ex:Widget .\n")

        report = validate_data_tree([tmp_path], manager)
        groups = report.group_summary()

        folders = [(g.label, g.files, g.files_with_violations, g.violations) for g in groups if g.kind == "folder"]
        assert folders == [("specimens", 3, 2, 3), ("individuals", 1, 1, 1)]
        materials = [(g.label, g.violations) for g in groups if g.kind == "material"]
        assert materials == [("AB1", 2), ("CD2", 1), ("odd_folder", 0)]
        top = next(g for g in groups if g.label == "AB1").top_messages
        assert top == [(_NAME_MESSAGE, 2)]

        text = format_report(report)
        assert "By top-level folder" in text
        assert "By specimen material" in text
        assert f"top: (2) {_NAME_MESSAGE}" in text

    def test_identical_messages_collapse_with_focus_sample(self, tmp_path, manager):
        body = "".join(f"ex:w{i} a ex:Widget .\n" for i in range(5))
        _write(tmp_path / "many.ttl", body)

        text = format_report(validate_data_tree([tmp_path], manager))

        per_file = text.split("By top-level folder")[0]
        assert f"  [Violation] (x5) {_NAME_MESSAGE}" in per_file
        assert per_file.count(_NAME_MESSAGE) == 1
        assert "path: ex:name" in text
        assert "; and 2 more" in text

    def test_footer_and_verdict(self, tmp_path, manager):
        _write(tmp_path / "a.ttl", "ex:w1 a ex:Widget .\n")
        _write(tmp_path / "b.ttl", 'ex:w2 a ex:Widget ; ex:name "n" .\n')

        text = format_report(validate_data_tree([tmp_path], manager))

        assert "Files scanned:          2" in text
        assert "Files with violations:  1" in text
        assert "Violations:             1" in text
        assert "SHACL passes (records): 1" in text
        assert text.endswith("Result: FAIL")

    def test_conforming_tree_passes(self, tmp_path, manager):
        _write(tmp_path / "a.ttl", 'ex:w1 a ex:Widget ; ex:name "n" .\n')

        report = validate_data_tree([tmp_path], manager)

        assert report.conforms
        assert format_report(report).endswith("Result: PASS")


# ============================================================================
# Records saved at an earlier stage
# ============================================================================

class TestIncompleteStage:
    """A stage shape is never active here; its records are labelled, not excused."""

    @staticmethod
    def _add_draft_stage(manager) -> None:
        g = manager.graph
        stage = EX.WidgetDraftShape
        g.add((stage, RDF.type, SH.NodeShape))
        g.add((stage, URIRef("https://dynamat.utep.edu/ontology#replacesShape"), EX.WidgetShape))
        g.add((stage, RDFS.label, Literal("widget draft stage")))
        _property(g, stage, path=EX.partOf, maxCount=Literal(0))

    def test_stage_record_labelled_and_still_reported(self, tmp_path, manager):
        self._add_draft_stage(manager)
        path = _write(tmp_path / "w.ttl", "ex:w1 a ex:Widget .\n")

        report = validate_data_tree([tmp_path], manager)

        entry = _entry(report, path)
        assert entry.stage == "widget draft stage"
        assert [v.message for v in entry.errors] == [_NAME_MESSAGE]
        assert report.incomplete_files == [entry]
        text = format_report(report)
        assert "[Incomplete] saved at the widget draft stage" in text
        assert "Incomplete records:     1 (saved at an earlier stage)" in text
        assert text.endswith("Result: FAIL")

    def test_record_with_a_later_output_is_not_labelled(self, tmp_path, manager):
        self._add_draft_stage(manager)
        path = _write(
            tmp_path / "w.ttl", "ex:w1 a ex:Widget ; ex:partOf ex:a1 .\nex:a1 a ex:Assembly .\n",
        )

        report = validate_data_tree([tmp_path], manager)

        assert _entry(report, path).stage is None
        assert report.incomplete_files == []


# ============================================================================
# SPARQL parse cache
# ============================================================================

class TestSparqlPreparedQueryCache:

    def test_restores_processor_and_memoises(self):
        original = SPARQLProcessor.query
        g = Graph()
        g.add((EX.a, EX.p, Literal(1)))
        g.add((EX.b, EX.p, Literal(2)))
        text = "SELECT ?o WHERE { ?s <http://example.org/test#p> ?o }"
        expected = {
            node: [row.o for row in g.query(text, initBindings={"s": node})]
            for node in (EX.a, EX.b)
        }

        with _sparql_prepared_query_cache() as cache:
            assert SPARQLProcessor.query is not original
            got = {
                node: [row.o for row in g.query(text, initBindings={"s": node})]
                for node in (EX.a, EX.b)
            }
            assert len(cache) == 1

        assert got == expected
        assert SPARQLProcessor.query is original

    def test_restores_on_exception(self):
        original = SPARQLProcessor.query
        with pytest.raises(RuntimeError):
            with _sparql_prepared_query_cache():
                raise RuntimeError("boom")
        assert SPARQLProcessor.query is original
